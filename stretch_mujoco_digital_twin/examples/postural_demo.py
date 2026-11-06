"""Postural assessment demo for therapy support with children with cerebral palsy.

The robot looks for a person with YOLOv8-pose, measures how flexed each joint is,
ranks which body region looks most tense, and backs away proportionally as the
closest body part gets nearer than SAFE_DISTANCE. It never drives toward the person.

The "tension" score is a posture indicator (sustained flexion / tilt relative to a
relaxed range), not a measurement of muscle tone or a clinical diagnosis.

Sources:
    robot   Head camera RGB + depth (simulator or real Stretch). Joint angles in 3D.
    webcam  PC webcam, to try the metrics on a real person. Joint angles in 2D and
            distance estimated from body size; the simulated robot still retreats.

Usage:
    uv run --extra postural examples/postural_demo.py
    uv run --extra postural examples/postural_demo.py --source webcam

In the simulator the child mannequin starts 1.5 m in front of the robot. Click away
from the MuJoCo window, press T to enter object mode and hold A to bring the child
closer (D moves it away). Press T again to return to robot control.

Keys (in the OpenCV window): Q/Esc quit, B save baseline, C clear baseline,
E enable/disable autonomous base motion.
"""

import argparse
import csv
import importlib.util
import math
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from stretch_tools import (
    HEAD_CAMERA,
    IS_STRETCH_ENV,
    NormVelController,
    RobotTransforms,
    StateController,
    TeleopProvider,
    close_cameras,
)

try:
    import stretch_body.robot as robot
except ImportError:
    import stretch_mujoco_api.robot as robot


REPO_ROOT = Path(__file__).resolve().parents[1]

# --- CONTROL AND SAFETY PARAMETERS ---
SAFE_DISTANCE = 1.0  # Closest body part must stay farther than this from the base (m)
KP_AVOIDANCE = 1.2  # Normalized backward speed per metre inside SAFE_DISTANCE
KP_ROTATION = 0.8  # Normalized turn speed per radian of bearing error
ROTATION_DEADBAND = math.radians(5)
LOST_TIMEOUT = 0.5  # Stop the base if the person is not seen for this long (s)
DEPTH_FALLBACK_TIME = 3.0  # After losing the person, keep avoiding the nearest depth point (s)
ARM_STIMULUS_AMPLITUDE = 0.05  # Gentle lift motion of the held object (m)
ARM_STIMULUS_FREQ = 0.4  # Slow frequency (Hz) to avoid visual overstimulation
# Steeper views (person seen from above) make pose detection fail
HEAD_TILT_LIMITS = (math.radians(-30), math.radians(0))

# --- POSE PARAMETERS ---
# A low detection threshold plus a minimum of confident keypoints, at a larger
# inference size, detected the sim mannequin in 34/36 test views vs 31/36 with defaults.
DETECTION_CONFIDENCE = 0.10
INFERENCE_SIZE = 960
MIN_KEYPOINTS = 8
KEYPOINT_CONFIDENCE = 0.5
DEPTH_OUTLIER = 0.45  # Keypoint depths this far from the torso are background hits (m)
SMOOTHING = 0.3  # Exponential moving average weight of the newest sample
LOG_PERIOD = 0.5  # Seconds between CSV rows

# Webcam distance estimation (pinhole model from body size)
WEBCAM_HFOV = math.radians(60)
BODY_SIZE = {  # (shoulder width, shoulder-to-hip length) in metres
    "child": (0.28, 0.33),
    "adult": (0.40, 0.50),
}

# COCO keypoint indices
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI = 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KNE, R_KNE, L_ANK, R_ANK = 11, 12, 13, 14, 15, 16
SKELETON = [
    (L_SHO, R_SHO), (L_SHO, L_ELB), (L_ELB, L_WRI), (R_SHO, R_ELB), (R_ELB, R_WRI),
    (L_SHO, L_HIP), (R_SHO, R_HIP), (L_HIP, R_HIP), (L_HIP, L_KNE), (L_KNE, L_ANK),
    (R_HIP, R_KNE), (R_KNE, R_ANK), (L_EAR, L_EYE), (L_EYE, NOSE), (NOSE, R_EYE),
    (R_EYE, R_EAR),
]

# Joint metrics: key, label, (a, vertex, b), kind, relaxed limit, maximum (degrees).
# "flex" reports 180 - interior angle (0 = fully extended); "angle" the interior angle.
JOINT_METRICS = [
    ("codo_izq", "Codo izq", (L_SHO, L_ELB, L_WRI), "flex", 30, 150),
    ("codo_der", "Codo der", (R_SHO, R_ELB, R_WRI), "flex", 30, 150),
    ("hombro_izq", "Hombro izq", (L_HIP, L_SHO, L_ELB), "angle", 30, 150),
    ("hombro_der", "Hombro der", (R_HIP, R_SHO, R_ELB), "angle", 30, 150),
    ("cadera_izq", "Cadera izq", (L_SHO, L_HIP, L_KNE), "flex", 20, 120),
    ("cadera_der", "Cadera der", (R_SHO, R_HIP, R_KNE), "flex", 20, 120),
    ("rodilla_izq", "Rodilla izq", (L_HIP, L_KNE, L_ANK), "flex", 15, 130),
    ("rodilla_der", "Rodilla der", (R_HIP, R_KNE, R_ANK), "flex", 15, 130),
]
# Alignment metrics (always measured in the image plane): key, label, relaxed, maximum.
ALIGNMENT_METRICS = [
    ("tronco_lateral", "Tronco lateral", 5, 30),
    ("hombros_desnivel", "Desnivel hombros", 3, 20),
    ("cabeza_lateral", "Cabeza lateral", 8, 35),
]
LIMITS = {key: (relaxed, maximum) for key, _, _, _, relaxed, maximum in JOINT_METRICS}
LIMITS.update({key: (relaxed, maximum) for key, _, relaxed, maximum in ALIGNMENT_METRICS})
LABELS = {m[0]: m[1] for m in JOINT_METRICS + ALIGNMENT_METRICS}
VERTEX = {key: points[1] for key, _, points, _, _, _ in JOINT_METRICS}
PAIRS = [("codo", "Codos"), ("hombro", "Hombros"), ("cadera", "Caderas"), ("rodilla", "Rodillas")]


# ----------------------------------------------------------------------------
# Pose detection and metrics
# ----------------------------------------------------------------------------
def detect_pose(model, frame):
    """Return (17x2 keypoints, 17 confidences, bbox) of the largest person, or None."""
    results = model(frame, verbose=False, conf=DETECTION_CONFIDENCE, imgsz=INFERENCE_SIZE)[0]
    if results.keypoints is None or len(results.boxes) == 0:
        return None
    boxes = results.boxes.xyxy.cpu().numpy()
    enough = (results.keypoints.conf.cpu().numpy() >= KEYPOINT_CONFIDENCE).sum(axis=1) >= MIN_KEYPOINTS
    if not enough.any():
        return None
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    i = int(np.argmax(np.where(enough, areas, -1)))
    keypoints = results.keypoints.xy[i].cpu().numpy()
    confidence = results.keypoints.conf[i].cpu().numpy()
    return keypoints, confidence, boxes[i]


def interior_angle(a, vertex, b):
    u, v = np.asarray(a) - vertex, np.asarray(b) - vertex
    norm = np.linalg.norm(u) * np.linalg.norm(v)
    if norm < 1e-9:
        return None
    return math.degrees(math.acos(np.clip(np.dot(u, v) / norm, -1.0, 1.0)))


def line_tilt(left, right):
    """Absolute angle (deg) between the left-right line and the image horizontal."""
    dx, dy = right[0] - left[0], right[1] - left[1]
    return abs(math.degrees(math.atan2(dy, abs(dx) + 1e-9)))


def compute_metrics(keypoints, valid, points3d=None):
    """Return {metric: degrees}. Uses 3D points for joints when available."""
    metrics = {}
    for key, _, (a, v, b), kind, _, _ in JOINT_METRICS:
        if not (valid[a] and valid[v] and valid[b]):
            continue
        source = points3d if points3d is not None else keypoints
        angle = interior_angle(source[a], source[v], source[b])
        if angle is not None:
            metrics[key] = 180.0 - angle if kind == "flex" else angle

    if valid[L_SHO] and valid[R_SHO]:
        shoulder_tilt = line_tilt(keypoints[L_SHO], keypoints[R_SHO])
        metrics["hombros_desnivel"] = shoulder_tilt
        if valid[L_HIP] and valid[R_HIP]:
            mid_sho = (keypoints[L_SHO] + keypoints[R_SHO]) / 2
            mid_hip = (keypoints[L_HIP] + keypoints[R_HIP]) / 2
            dx, dy = mid_sho - mid_hip
            metrics["tronco_lateral"] = abs(math.degrees(math.atan2(dx, -dy)))
        for left, right in ((L_EAR, R_EAR), (L_EYE, R_EYE)):
            if valid[left] and valid[right]:
                metrics["cabeza_lateral"] = abs(
                    line_tilt(keypoints[left], keypoints[right]) - shoulder_tilt
                )
                break
    return metrics


def tension_score(key, value):
    """0-100 score: 0 inside the relaxed range, 100 at the maximum."""
    relaxed, maximum = LIMITS[key]
    return 100.0 * float(np.clip((value - relaxed) / (maximum - relaxed), 0.0, 1.0))


class MetricFilter:
    """Exponential smoothing that forgets metrics not seen for a while."""

    def __init__(self, alpha=SMOOTHING, timeout=1.0):
        self.alpha = alpha
        self.timeout = timeout
        self.values = {}
        self.seen = {}

    def update(self, metrics):
        now = time.monotonic()
        for key, value in metrics.items():
            previous = self.values.get(key)
            self.values[key] = (
                value if previous is None else previous + self.alpha * (value - previous)
            )
            self.seen[key] = now
        for key in [k for k, t in self.seen.items() if now - t > self.timeout]:
            del self.values[key], self.seen[key]
        return dict(self.values)


# ----------------------------------------------------------------------------
# Distance estimation
# ----------------------------------------------------------------------------
def keypoint_depth(pixel, depth_frame, reference=None, radius=3):
    """Median depth (m) around an RGB pixel, ignoring samples far from `reference`.

    Keypoints on limbs often sit on the silhouette edge, so part of the window is
    background; keeping only samples near the torso depth keeps the body pixels.
    """
    x_norm, y_norm = HEAD_CAMERA.pixel_to_normalized(pixel)
    K = HEAD_CAMERA.depth_camera_matrix
    u, v = int(x_norm * K[0, 0] + K[0, 2]), int(y_norm * K[1, 1] + K[1, 2])
    height, width = depth_frame.shape[:2]
    region = depth_frame[
        max(0, v - radius) : min(height, v + radius + 1),
        max(0, u - radius) : min(width, u + radius + 1),
    ].astype(float) * HEAD_CAMERA.depth_scale
    samples = region[np.isfinite(region) & (region > 0)]
    if reference is not None:
        samples = samples[np.abs(samples - reference) < DEPTH_OUTLIER]
    return float(np.median(samples)) if samples.size else None


def deproject_keypoints(keypoints, valid, depth_frame):
    """Return 17x3 points in the head image frame (NaN rows invalid)."""
    torso = [
        keypoint_depth(keypoints[i], depth_frame)
        for i in (L_SHO, R_SHO, L_HIP, R_HIP)
        if valid[i]
    ]
    torso = [d for d in torso if d is not None]
    if not torso:
        return None
    torso_depth = float(np.median(torso))
    points = np.full((len(keypoints), 3), np.nan)
    for i in np.flatnonzero(valid):
        d = keypoint_depth(keypoints[i], depth_frame, torso_depth, radius=6)
        if d is None:
            d = torso_depth
        x, y = HEAD_CAMERA.pixel_to_normalized(keypoints[i])
        points[i] = (x * d, y * d, d)
    return points


def nearest_depth_point(depth_frame, camera_T, stride=4):
    """Closest horizontal distance (m) of anything in front of the base and above the floor."""
    K = HEAD_CAMERA.depth_camera_matrix
    vs, us = np.mgrid[0 : depth_frame.shape[0] : stride, 0 : depth_frame.shape[1] : stride]
    d = depth_frame[vs, us].astype(float) * HEAD_CAMERA.depth_scale
    keep = np.isfinite(d) & (d > 0.1) & (d < 4.0)
    if not keep.any():
        return None
    us, vs, d = us[keep], vs[keep], d[keep]
    points = np.stack(
        [(us - K[0, 2]) / K[0, 0] * d, (vs - K[1, 2]) / K[1, 1] * d, d, np.ones_like(d)]
    )
    base = (camera_T @ points)[:3]
    ahead = (base[0] > 0.2) & (base[2] > 0.15) & (base[2] < 1.8)
    if not ahead.any():
        return None
    return float(np.min(np.hypot(base[0, ahead], base[1, ahead])))


def body_in_base_frame(points, camera_T):
    """Return (closest horizontal distance, torso bearing) in the base frame."""
    valid = np.all(np.isfinite(points), axis=1)
    homogeneous = np.c_[points[valid], np.ones(valid.sum())]
    base = (camera_T @ homogeneous.T).T[:, :3]
    closest = float(np.min(np.hypot(base[:, 0], base[:, 1])))
    center = base.mean(axis=0)
    return closest, math.atan2(center[1], center[0])


def webcam_distance(keypoints, valid, frame_width, size):
    """Conservative pinhole distance estimate from shoulder width and torso length."""
    focal = (frame_width / 2) / math.tan(WEBCAM_HFOV / 2)
    shoulder_m, torso_m = BODY_SIZE[size]
    estimates = []
    if valid[L_SHO] and valid[R_SHO]:
        width = np.linalg.norm(keypoints[L_SHO] - keypoints[R_SHO])
        if width > 5:
            estimates.append(focal * shoulder_m / width)
        if valid[L_HIP] and valid[R_HIP]:
            length = np.linalg.norm(
                (keypoints[L_SHO] + keypoints[R_SHO]) / 2
                - (keypoints[L_HIP] + keypoints[R_HIP]) / 2
            )
            if length > 5:
                estimates.append(focal * torso_m / length)
    # Turning sideways shrinks the shoulders; the smaller estimate is the safer one
    return min(estimates) if estimates else None


# ----------------------------------------------------------------------------
# Drawing
# ----------------------------------------------------------------------------
def score_color(score):
    """Green (0) -> yellow (50) -> red (100), BGR."""
    t = np.clip(score / 100.0, 0.0, 1.0)
    return (0, int(255 * min(1.0, 2 * (1 - t))), int(255 * min(1.0, 2 * t)))


def draw_skeleton(frame, keypoints, valid, scores, scale):
    pts = (keypoints * scale).astype(int)
    for a, b in SKELETON:
        if valid[a] and valid[b]:
            cv2.line(frame, tuple(pts[a]), tuple(pts[b]), (255, 200, 0), 2)
    vertex_scores = {VERTEX[k]: s for k, s in scores.items() if k in VERTEX}
    for i in np.flatnonzero(valid):
        score = vertex_scores.get(i)
        color = (255, 255, 255) if score is None else score_color(score)
        cv2.circle(frame, tuple(pts[i]), 7 if score is not None else 4, color, -1)


def draw_panel(height, metrics, scores, baseline, status, distance, mode):
    panel = np.full((max(height, 470), 400, 3), 30, np.uint8)
    put = lambda text, y, color=(230, 230, 230), size=0.5, bold=1: cv2.putText(
        panel, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, bold, cv2.LINE_AA
    )
    status_text, status_color = status
    put(status_text, 26, status_color, 0.6, 2)
    put(f"Distancia minima: {distance:.2f} m" if distance else "Distancia: --", 50)
    put(f"Angulos: {mode}" + ("   | Linea base: SI" if baseline else ""), 72, (170, 170, 170), 0.45)

    y = 104
    header = "Metrica           grados  tension" + ("   dif base" if baseline else "")
    put(header, y, (170, 170, 170), 0.42)
    y += 8
    for key in [m[0] for m in JOINT_METRICS + ALIGNMENT_METRICS]:
        y += 24
        if key not in metrics:
            put(f"{LABELS[key]:<17} --", y, (110, 110, 110), 0.45)
            continue
        score = scores[key]
        put(f"{LABELS[key]:<17} {metrics[key]:5.0f}", y, size=0.45)
        cv2.rectangle(panel, (215, y - 12), (215 + 100, y), (70, 70, 70), -1)
        cv2.rectangle(panel, (215, y - 12), (215 + int(score), y), score_color(score), -1)
        if baseline and key in baseline:
            delta = metrics[key] - baseline[key]
            cv2.putText(panel, f"{delta:+.0f}", (330, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (230, 230, 230), 1, cv2.LINE_AA)

    y += 34
    tense = most_tense(scores)
    if tense:
        put(f"Zona mas tensa: {LABELS[tense]} ({scores[tense]:.0f}%)", y,
            score_color(scores[tense]), 0.55, 2)
    elif metrics:
        put("Postura dentro de rangos relajados", y, (0, 200, 0), 0.55, 2)
    asym = largest_asymmetry(metrics)
    if asym:
        put(f"Mayor asimetria: {asym[0]} ({asym[1]:.0f} grados)", y + 24, size=0.45)
    put("Indicador orientativo, no diagnostico clinico", panel.shape[0] - 12,
        (120, 120, 120), 0.4)
    return panel


def most_tense(scores):
    if not scores:
        return None
    key = max(scores, key=scores.get)
    return key if scores[key] > 0 else None


def largest_asymmetry(metrics):
    best = None
    for prefix, label in PAIRS:
        left, right = metrics.get(f"{prefix}_izq"), metrics.get(f"{prefix}_der")
        if left is not None and right is not None:
            diff = abs(left - right)
            if best is None or diff > best[1]:
                best = (label, diff)
    return best


# ----------------------------------------------------------------------------
# Robot setup
# ----------------------------------------------------------------------------
def make_robot(scene):
    if IS_STRETCH_ENV or scene == "config":
        return robot.Robot()
    mesh = REPO_ROOT / "stretch_mujoco/models/assets/custom_objects/child_mannequin/model.obj"
    if not mesh.exists():
        spec = importlib.util.spec_from_file_location(
            "make_child_mannequin", Path(__file__).with_name("make_child_mannequin.py")
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.main()
    spec = importlib.util.spec_from_file_location("_postural_sim_config", REPO_ROOT / "sim_config.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    config = module._POSTURAL
    config._config_dir = REPO_ROOT
    return robot.Robot(config)


class CsvLogger:
    def __init__(self, enabled):
        self.writer = None
        self.last = 0.0
        if not enabled:
            return
        folder = REPO_ROOT / "postural_logs"
        folder.mkdir(exist_ok=True)
        path = folder / f"sesion_{datetime.now():%Y%m%d_%H%M%S}.csv"
        self.file = open(path, "w", newline="", encoding="utf-8")
        keys = [m[0] for m in JOINT_METRICS + ALIGNMENT_METRICS]
        self.keys = keys
        self.writer = csv.writer(self.file)
        self.writer.writerow(
            ["tiempo", "distancia_m", "zona_mas_tensa"]
            + keys + [f"{k}_tension" for k in keys]
        )
        print(f"Registrando metricas en {path}")

    def log(self, distance, metrics, scores):
        now = time.monotonic()
        if self.writer is None or not metrics or now - self.last < LOG_PERIOD:
            return
        self.last = now
        fmt = lambda d, k: f"{d[k]:.1f}" if k in d else ""
        self.writer.writerow(
            [datetime.now().isoformat(timespec="milliseconds"),
             f"{distance:.3f}" if distance else "", most_tense(scores) or ""]
            + [fmt(metrics, k) for k in self.keys]
            + [fmt(scores, k) for k in self.keys]
        )
        self.file.flush()

    def close(self):
        if self.writer is not None:
            self.file.close()


# ----------------------------------------------------------------------------
# Main loop
# ----------------------------------------------------------------------------
def run(args):
    model = YOLO(args.model)
    stretch = make_robot(args.scene or ("postural" if args.source == "robot" else "config"))
    if stretch.startup() is False:
        return
    stretch.enable_collision_mgmt()

    controller = NormVelController(stretch, safe_base_mode=True)
    teleop = TeleopProvider(robot=stretch)
    transforms = RobotTransforms(stretch) if args.source == "robot" else None

    # Arm deployed holding the stimulus object, head looking at the child
    arm_holding = StateController(
        stretch,
        {
            "arm_out": 0.2,
            "lift_up": 0.7,
            "wrist_pitch_up": 0.0,
            "wrist_roll_counterclockwise": 0.0,
            "wrist_yaw_counterclockwise": 0.0,
            "gripper_open": -10.0,  # Holding the object
            "head_pan_counterclockwise": 0.0,
            "head_tilt_up": math.radians(-25),
        },
    )
    arm_holding.tolerance["lift_up"] = 0.005  # Let the 5 cm stimulus actually move

    webcam = None
    if args.source == "webcam":
        webcam = cv2.VideoCapture(args.camera_index, cv2.CAP_DSHOW)
        if not webcam.isOpened():
            print(f"No se pudo abrir la webcam {args.camera_index}")
            stretch.stop()
            return

    window = "Stretch - Evaluacion postural"
    metric_filter = MetricFilter()
    logger = CsvLogger(not args.no_log)
    baseline = None
    base_enabled = not args.no_base
    last_seen = 0.0
    proximity_latched = False
    last_frame_ok = time.monotonic()
    start_time = time.monotonic()

    try:
        while True:
            if not IS_STRETCH_ENV and not stretch._sim.is_running():
                print("Se cerro el simulador; terminando.")
                break

            # Gentle stimulus: move the lift target, not the lift velocity
            elapsed = time.monotonic() - start_time
            arm_holding.desired_state["lift_up"] = 0.7 + ARM_STIMULUS_AMPLITUDE * math.sin(
                2 * math.pi * ARM_STIMULUS_FREQ * elapsed
            )

            if webcam is not None:
                success, rgb = webcam.read()
                depth = None
            else:
                success, rgb, depth = HEAD_CAMERA.get_frames()
            if not success:
                if time.monotonic() - last_frame_ok > 5.0:
                    print("Error: no llegan imagenes de la camara")
                    break
                controller.set_command(teleop.get_manual_override(arm_holding.get_command()))
                continue
            last_frame_ok = time.monotonic()

            command = arm_holding.get_command()
            distance = bearing = None
            depth_fallback = False
            mode = "2D"
            metrics, scores = {}, {}
            camera_T = transforms.get_cam_T(HEAD_CAMERA) if transforms else None
            pose = detect_pose(model, rgb)
            display_scale = 1.6 if webcam is None else 1.0
            display = cv2.resize(rgb, None, fx=display_scale, fy=display_scale)

            if pose is not None:
                keypoints, confidence, box = pose
                valid = confidence >= KEYPOINT_CONFIDENCE
                points3d = None
                if depth is not None:
                    points3d = deproject_keypoints(keypoints, valid, depth)
                if points3d is not None:
                    mode = "3D (profundidad)"
                    distance, bearing = body_in_base_frame(points3d, camera_T)
                elif webcam is not None:
                    distance = webcam_distance(keypoints, valid, rgb.shape[1], args.person)

                metrics = metric_filter.update(compute_metrics(keypoints, valid, points3d))
                scores = {k: tension_score(k, v) for k, v in metrics.items()}
                draw_skeleton(display, keypoints, valid, scores, display_scale)
                last_seen = time.monotonic()
                proximity_latched = False

                # Keep the whole body in view by tilting the head
                if webcam is None:
                    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
                    vertical, _ = HEAD_CAMERA.pixel_to_object_angles((cx, cy))
                    tilt = stretch.get_status()["head"]["head_tilt"]["pos"]
                    arm_holding.desired_state["head_tilt_up"] = float(
                        np.clip(tilt - 0.5 * math.radians(vertical), *HEAD_TILT_LIMITS)
                    )
            else:
                metric_filter.update({})
                # Person lost (e.g. too close to recognise): avoid the nearest depth point,
                # and once something is inside SAFE_DISTANCE keep doing so until it clears
                recent = time.monotonic() - last_seen < DEPTH_FALLBACK_TIME
                if depth is not None and (recent or proximity_latched):
                    distance = nearest_depth_point(depth, camera_T)
                    depth_fallback = distance is not None
                proximity_latched = depth_fallback and distance < SAFE_DISTANCE

            # --- Base: back away proportionally, never approach ---
            base_forward = base_turn = 0.0
            if distance is not None and distance < SAFE_DISTANCE:
                base_forward = -KP_AVOIDANCE * (SAFE_DISTANCE - distance)
                source = " por profundidad" if depth_fallback else ""
                status = (f"RETROCEDIENDO{source} ({distance:.2f} m)", (0, 0, 255))
            elif distance is not None:
                status = ("DISTANCIA SEGURA", (0, 200, 0))
            elif pose is not None:
                status = ("PERSONA SIN DISTANCIA", (0, 200, 255))
            else:
                status = ("SIN PERSONA", (160, 160, 160))
            if bearing is not None and abs(bearing) > ROTATION_DEADBAND:
                base_turn = KP_ROTATION * bearing
            if not depth_fallback and time.monotonic() - last_seen > LOST_TIMEOUT:
                base_forward = base_turn = 0.0
            if not base_enabled:
                base_forward = base_turn = 0.0
                status = ("BASE DETENIDA (E para activar)", (0, 200, 255))
            command["base_forward"] = base_forward
            command["base_counterclockwise"] = base_turn

            controller.set_command(teleop.get_manual_override(command))
            logger.log(distance, metrics, scores)

            panel = draw_panel(display.shape[0], metrics, scores, baseline, status, distance, mode)
            if panel.shape[0] > display.shape[0]:
                pad = panel.shape[0] - display.shape[0]
                display = cv2.copyMakeBorder(display, 0, pad, 0, 0, cv2.BORDER_CONSTANT)
            cv2.imshow(window, np.hstack([display, panel]))

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("b") and metrics:
                baseline = dict(metrics)
                print("Linea base guardada:", {k: round(v) for k, v in baseline.items()})
            elif key == ord("c"):
                baseline = None
            elif key == ord("e"):
                base_enabled = not base_enabled

    except KeyboardInterrupt:
        pass
    finally:
        logger.close()
        if webcam is not None:
            webcam.release()
        close_cameras()
        cv2.destroyAllWindows()
        stretch.stop()


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", choices=["robot", "webcam"], default="robot")
    parser.add_argument("--camera-index", type=int, default=0, help="Webcam index")
    parser.add_argument("--person", choices=list(BODY_SIZE), default="child",
                        help="Body size used to estimate webcam distance")
    parser.add_argument("--scene", choices=["postural", "config"],
                        help="Sim scene: child mannequin or CONFIG from sim_config.py")
    parser.add_argument("--model", default=str(REPO_ROOT / "yolov8n-pose.pt"),
                        help="YOLO pose weights (downloaded on first use)")
    parser.add_argument("--no-base", action="store_true", help="Start with base motion disabled")
    parser.add_argument("--no-log", action="store_true", help="Do not write the CSV log")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
