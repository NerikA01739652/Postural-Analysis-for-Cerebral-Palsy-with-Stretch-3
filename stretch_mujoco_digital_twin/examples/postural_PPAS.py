"""Asistente de observacion postural para apoyar evaluaciones PPAS.

El programa utiliza YOLOv8-Pose para detectar puntos corporales y registrar
indicadores geometricos observables. No diagnostica, no mide tono muscular y
no asigna automaticamente puntuaciones PPAS.

El profesional selecciona la posicion, la vista y registra manualmente las
puntuaciones PPAS. El robot permanece detenido durante la observacion.

Teclas en la ventana OpenCV:
    1 = supino | 2 = prono | 3 = sedestacion | 4 = bipedestacion
    E = vista frontal | R = vista sagital
    G = registrar puntuacion PPAS del profesional
    Q/Esc = terminar sesion

Uso desde la raiz del repositorio:
    uv run --extra postural examples/postural_PPAS.py
    uv run --extra postural examples/postural_PPAS.py --source webcam

Archivos generados en postural_logs/:
    observaciones_<sesion>.csv  mediciones periodicas
    resumen_<sesion>.csv        resumen por posicion e indicador
    ppas_<sesion>.csv           puntuaciones registradas por el profesional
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
    StateController,
    TeleopProvider,
    close_cameras,
)

try:
    import stretch_body.robot as robot
except ImportError:
    import stretch_mujoco_api.robot as robot


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name == "examples" else SCRIPT_DIR

# --- PARAMETROS DE DETECCION Y REGISTRO ---
DETECTION_CONFIDENCE = 0.10
INFERENCE_SIZE = 960 
MIN_KEYPOINTS = 8
KEYPOINT_CONFIDENCE = 0.5
DEPTH_OUTLIER = 0.45
SMOOTHING = 0.3
LOG_PERIOD = 2.0
# Seguimiento vertical de la persona con la camara
HEAD_TILT_LIMITS = (math.radians(-30), math.radians(0))
HEAD_TRACKING_GAIN = 0.5

# Indices de los 17 puntos del esqueleto COCO utilizados por YOLOv8-Pose.
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI = 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KNE, R_KNE, L_ANK, R_ANK = 11, 12, 13, 14, 15, 16
SKELETON = [
    (L_SHO, R_SHO), (L_SHO, L_ELB), (L_ELB, L_WRI),
    (R_SHO, R_ELB), (R_ELB, R_WRI), (L_SHO, L_HIP),
    (R_SHO, R_HIP), (L_HIP, R_HIP), (L_HIP, L_KNE),
    (L_KNE, L_ANK), (R_HIP, R_KNE), (R_KNE, R_ANK),
    (L_EAR, L_EYE), (L_EYE, NOSE), (NOSE, R_EYE), (R_EYE, R_EAR),
]

POSTURAL_POSITIONS = {
    ord("1"): "supino",
    ord("2"): "prono",
    ord("3"): "sedestacion",
    ord("4"): "bipedestacion",
}
POSITION_LABELS = {
    "supino": "Supino",
    "prono": "Prono",
    "sedestacion": "Sedestacion",
    "bipedestacion": "Bipedestacion",
}

# Estimaciones angulares descriptivas. No son umbrales clinicos ni puntuaciones PPAS.
# key, label, (punto_a, vertice, punto_b), tipo
JOINT_METRICS = [
    ("codo_izq", "Codo izq", (L_SHO, L_ELB, L_WRI), "flex"),
    ("codo_der", "Codo der", (R_SHO, R_ELB, R_WRI), "flex"),
    ("hombro_izq", "Hombro izq", (L_HIP, L_SHO, L_ELB), "angle"),
    ("hombro_der", "Hombro der", (R_HIP, R_SHO, R_ELB), "angle"),
    ("cadera_izq", "Cadera izq", (L_SHO, L_HIP, L_KNE), "flex"),
    ("cadera_der", "Cadera der", (R_SHO, R_HIP, R_KNE), "flex"),
    ("rodilla_izq", "Rodilla izq", (L_HIP, L_KNE, L_ANK), "flex"),
    ("rodilla_der", "Rodilla der", (R_HIP, R_KNE, R_ANK), "flex"),
]
LABELS = {item[0]: item[1] for item in JOINT_METRICS}
LABELS.update({
    "inclinacion_tronco": "Inclinacion tronco",
    "desnivel_hombros": "Desnivel hombros",
    "desnivel_pelvis": "Desnivel pelvis",
    "inclinacion_cabeza": "Inclinacion cabeza",
    "diferencia_codos": "Dif. codos",
    "diferencia_hombros": "Dif. hombros",
    "diferencia_caderas": "Dif. caderas",
    "diferencia_rodillas": "Dif. rodillas",
})
VERTEX = {key: points[1] for key, _, points, _ in JOINT_METRICS}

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


def keypoint_depth(pixel, depth_frame, reference=None, radius=3):
    """Obtiene la mediana de profundidad (m) alrededor de un punto de la imagen."""
    x_norm, y_norm = HEAD_CAMERA.pixel_to_normalized(pixel)
    K = HEAD_CAMERA.depth_camera_matrix
    u = int(x_norm * K[0, 0] + K[0, 2])
    v = int(y_norm * K[1, 1] + K[1, 2])
    height, width = depth_frame.shape[:2]
    region = depth_frame[
        max(0, v - radius):min(height, v + radius + 1),
        max(0, u - radius):min(width, u + radius + 1),
    ].astype(float) * HEAD_CAMERA.depth_scale
    samples = region[np.isfinite(region) & (region > 0)]
    if reference is not None:
        samples = samples[np.abs(samples - reference) < DEPTH_OUTLIER]
    return float(np.median(samples)) if samples.size else None


def deproject_keypoints(keypoints, valid, depth_frame):
    """Proyecta los 17 puntos a 3D en el marco de la cámara; NaN si no son válidos."""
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


def compute_metrics(keypoints, valid, points3d=None, view="frontal"):
    """Devuelve angulos observables; no interpreta tono muscular ni diagnostica."""
    metrics = {}
    source = points3d if points3d is not None else keypoints

    for key, _, (a, vertex, b), kind in JOINT_METRICS:
        if valid[a] and valid[vertex] and valid[b]:
            angle = interior_angle(source[a], source[vertex], source[b])
            if angle is not None:
                metrics[key] = 180.0 - angle if kind == "flex" else angle

    # Indicadores de alineacion en el plano de la imagen.
    # Para la vista frontal se estiman desniveles entre hombros y pelvis.
    if view == "frontal":
        if valid[L_SHO] and valid[R_SHO]:
            metrics["desnivel_hombros"] = line_tilt(keypoints[L_SHO], keypoints[R_SHO])
        if valid[L_HIP] and valid[R_HIP]:
            metrics["desnivel_pelvis"] = line_tilt(keypoints[L_HIP], keypoints[R_HIP])
        if valid[L_SHO] and valid[R_SHO] and valid[L_HIP] and valid[R_HIP]:
            mid_sho = (keypoints[L_SHO] + keypoints[R_SHO]) / 2
            mid_hip = (keypoints[L_HIP] + keypoints[R_HIP]) / 2
            dx, dy = mid_sho - mid_hip
            metrics["inclinacion_tronco"] = abs(math.degrees(math.atan2(dx, -dy)))
        # Diferencia de inclinacion entre la linea de los ojos/orejas y hombros.
        if valid[L_EAR] and valid[R_EAR] and valid[L_SHO] and valid[R_SHO]:
            head_tilt = line_tilt(keypoints[L_EAR], keypoints[R_EAR])
            shoulder_tilt = line_tilt(keypoints[L_SHO], keypoints[R_SHO])
            metrics["inclinacion_cabeza"] = abs(head_tilt - shoulder_tilt)

    elif view == "sagital":
        # En perfil, el desplazamiento horizontal entre centros de hombros y caderas
        # se muestra como inclinacion proyectada del tronco.
        if valid[L_SHO] and valid[R_SHO] and valid[L_HIP] and valid[R_HIP]:
            mid_sho = (keypoints[L_SHO] + keypoints[R_SHO]) / 2
            mid_hip = (keypoints[L_HIP] + keypoints[R_HIP]) / 2
            dx, dy = mid_sho - mid_hip
            metrics["inclinacion_tronco"] = abs(math.degrees(math.atan2(dx, -dy)))

    # Diferencias entre lados: indicadores descriptivos, no puntuaciones PPAS.
    for left_key, right_key, output_key in (
        ("codo_izq", "codo_der", "diferencia_codos"),
        ("hombro_izq", "hombro_der", "diferencia_hombros"),
        ("cadera_izq", "cadera_der", "diferencia_caderas"),
        ("rodilla_izq", "rodilla_der", "diferencia_rodillas"),
    ):
        if left_key in metrics and right_key in metrics:
            metrics[output_key] = abs(metrics[left_key] - metrics[right_key])

    return metrics


def detection_quality(confidence):
    """Resumen tecnico de deteccion; no representa calidad postural."""
    valid = confidence >= KEYPOINT_CONFIDENCE
    count = int(valid.sum())
    mean_conf = float(np.mean(confidence[valid])) if count else 0.0
    return {"puntos_detectados": count, "confianza_promedio": mean_conf}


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
# Drawing (presentacion recuperada de postural_demo, sin etiquetas de tension)
# ----------------------------------------------------------------------------
def score_color(score):
    """Gradiente verde-amarillo-rojo para visualizar magnitud, no severidad clinica."""
    t = float(np.clip(score / 100.0, 0.0, 1.0))
    return (0, int(255 * min(1.0, 2 * (1 - t))), int(255 * min(1.0, 2 * t)))


def visual_level(key, value):
    """Normalizacion solo grafica; no representa normalidad ni un umbral clinico."""
    if key.startswith("diferencia_"):
        upper = 90.0
    elif key in ("desnivel_hombros", "desnivel_pelvis", "inclinacion_tronco", "inclinacion_cabeza"):
        upper = 45.0
    else:
        upper = 180.0
    return float(np.clip(abs(value) / upper * 100.0, 0.0, 100.0))


def draw_skeleton(frame, keypoints, valid, metrics, scale):
    pts = (keypoints * scale).astype(int)
    for a, b in SKELETON:
        if valid[a] and valid[b]:
            cv2.line(frame, tuple(pts[a]), tuple(pts[b]), (255, 200, 0), 2)

    vertex_levels = {
        VERTEX[key]: visual_level(key, value)
        for key, value in metrics.items() if key in VERTEX
    }
    for i in np.flatnonzero(valid):
        level = vertex_levels.get(i)
        color = (255, 255, 255) if level is None else score_color(level)
        cv2.circle(frame, tuple(pts[i]), 7 if level is not None else 4, color, -1)


def draw_panel(height, metrics, position, view, status, quality, elapsed, ppas_prompt=None):
    panel = np.full((max(height, 780), 430, 3), 30, np.uint8)
    put = lambda text, y, color=(230, 230, 230), size=0.48, bold=1: cv2.putText(
        panel, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, bold, cv2.LINE_AA
    )
    status_text, status_color = status
    put("ASISTENTE DE OBSERVACION PPAS", 26, (100, 220, 255), 0.55, 2)
    put(f"Posicion: {POSITION_LABELS[position]}", 55)
    view_label = "FRONTAL" if view == "frontal" else "SAGITAL / PERFIL"
    put(f"VISTA SELECCIONADA: {view_label}", 82,
        (0, 220, 255) if view == "frontal" else (255, 190, 0), 0.52, 2)
    put("La tecla E/R no mueve la camara: reubicala fisicamente.", 105, (170, 170, 170), 0.36)
    put(f"Tiempo de sesion: {elapsed:5.1f} s", 132)
    put(status_text, 160, status_color, 0.48, 2)
    put(f"Puntos detectados: {quality['puntos_detectados']}/17", 190)
    put(f"Confianza promedio: {quality['confianza_promedio']:.2f}", 215)
    put("INDICADORES GEOMETRICOS (grados)", 250, (170, 200, 220), 0.44, 2)
    put("Barra/color: magnitud relativa, no criterio clinico", 272, (150, 150, 150), 0.34)

    y = 302
    ordered_keys = list(LABELS.keys())
    for key in ordered_keys:
        if key not in metrics:
            continue
        value = metrics[key]
        level = visual_level(key, value)
        put(f"{LABELS[key]:<21} {value:6.1f}", y, size=0.43)
        cv2.rectangle(panel, (270, y - 12), (370, y), (70, 70, 70), -1)
        cv2.rectangle(panel, (270, y - 12), (270 + int(level), y), score_color(level), -1)
        y += 23

    if ppas_prompt:
        cv2.rectangle(panel, (8, panel.shape[0] - 100), (422, panel.shape[0] - 28), (55, 55, 80), -1)
        put("REGISTRO PPAS", panel.shape[0] - 78, (100, 220, 255), 0.48, 2)
        put(ppas_prompt, panel.shape[0] - 53, (255, 255, 255), 0.43, 1)
        put("Q cancela/sale", panel.shape[0] - 8, (170, 170, 170), 0.34)
    else:
        put("Teclas: 1-4 posicion | E frontal | R sagital", panel.shape[0] - 62,
            (180, 180, 180), 0.36)
        put("G registrar PPAS | Q salir", panel.shape[0] - 40,
            (180, 180, 180), 0.38)
        put("Apoyo observacional; no es diagnostico", panel.shape[0] - 15,
            (120, 120, 120), 0.36)
    return panel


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
    """Guarda observaciones, resumenes temporales y puntuaciones PPAS manuales."""

    def __init__(self, enabled):
        self.enabled = enabled
        self.last = 0.0
        self.samples = []
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.folder = REPO_ROOT / "postural_logs"
        self.keys = list(LABELS.keys())
        self.observation_file = None
        self.observation_writer = None
        self.ppas_file = None
        self.ppas_writer = None

        if not enabled:
            print("Registro CSV desactivado.")
            return

        self.folder.mkdir(exist_ok=True)
        observation_path = self.folder / f"observaciones_{self.session_id}.csv"
        self.observation_file = open(observation_path, "w", newline="", encoding="utf-8")
        self.observation_writer = csv.writer(self.observation_file)
        self.observation_writer.writerow(
            ["session_id", "fecha_hora", "tiempo_sesion_s", "posicion", "vista",
             "puntos_detectados", "confianza_promedio"] + self.keys
        )

        ppas_path = self.folder / f"ppas_{self.session_id}.csv"
        self.ppas_file = open(ppas_path, "w", newline="", encoding="utf-8")
        self.ppas_writer = csv.writer(self.ppas_file)
        self.ppas_writer.writerow([
            "session_id", "fecha_hora", "posicion", "habilidad_postural_1_7",
            "calidad_frontal_0_6", "calidad_sagital_0_6", "soporte_utilizado", "observaciones"
        ])
        print(f"Observaciones: {observation_path}")
        print(f"Registro PPAS: {ppas_path}")

    def log(self, position, view, elapsed, metrics, quality):
        now = time.monotonic()
        if not self.observation_writer or now - self.last < LOG_PERIOD:
            return
        self.last = now
        row = [self.session_id, datetime.now().isoformat(timespec="milliseconds"),
               f"{elapsed:.2f}", position, view,
               quality["puntos_detectados"], f"{quality['confianza_promedio']:.3f}"]
        row += [f"{metrics[k]:.2f}" if k in metrics else "" for k in self.keys]
        self.observation_writer.writerow(row)
        self.observation_file.flush()
        for key, value in metrics.items():
            self.samples.append((position, view, key, float(value)))

    def log_ppas(self, position, ability, frontal, sagittal, support, notes):
        if not self.ppas_writer:
            return
        self.ppas_writer.writerow([
            self.session_id, datetime.now().isoformat(timespec="seconds"), position,
            ability, frontal, sagittal, support, notes
        ])
        self.ppas_file.flush()

    def close(self):
        if self.enabled:
            summary_path = self.folder / f"resumen_{self.session_id}.csv"
            with open(summary_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["posicion", "vista", "indicador", "muestras", "duracion_aprox_s",
                                 "promedio_grados", "minimo_grados", "maximo_grados",
                                 "desviacion_estandar_grados"])
                groups = {}
                for position, view, key, value in self.samples:
                    groups.setdefault((position, view, key), []).append(value)
                for (position, view, key), values in sorted(groups.items()):
                    writer.writerow([
                        position, view, key, len(values), f"{len(values) * LOG_PERIOD:.1f}",
                        f"{np.mean(values):.2f}", f"{np.min(values):.2f}",
                        f"{np.max(values):.2f}", f"{np.std(values):.2f}"
                    ])
            print(f"Resumen: {summary_path}")
        for f in (self.observation_file, self.ppas_file):
            if f:
                f.close()


def ppas_prompt(stage):
    prompts = {
        "ability": "Habilidad postural: pulsa 1 a 7",
        "frontal": "Calidad postural frontal: pulsa 0 a 6",
        "sagittal": "Calidad postural sagital: pulsa 0 a 6",
        "support": "Soporte: 0 ninguno | 1 manual | 2 cojines | 3 otro",
    }
    return prompts.get(stage, "")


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
    arm_stowed = StateController(stretch, {
        "arm_out": 0.0,
        "lift_up": 0.6,
        "wrist_pitch_up": 0.0,
        "wrist_roll_counterclockwise": 0.0,
        "wrist_yaw_counterclockwise": 0.0,
        "head_pan_counterclockwise": 0.0,
        "head_tilt_up": math.radians(0),
    })

    webcam = None
    if args.source == "webcam":
        webcam = cv2.VideoCapture(args.camera_index, cv2.CAP_DSHOW)
        if not webcam.isOpened():
            print(f"No se pudo abrir la webcam {args.camera_index}")
            stretch.stop()
            return

    window = "Stretch 3 - Asistente de observacion PPAS"
    metric_filter = MetricFilter()
    logger = CsvLogger(not args.no_log)
    position = "sedestacion"
    view = "frontal"
    start_time = time.monotonic()
    last_frame_ok = time.monotonic()
    ppas_stage = None
    ppas_values = {}
    running = True

    print("\nAsistente de observacion iniciado.")
    print("1-4: posicion | E: frontal | R: sagital | G: iniciar PPAS | Q/Esc: salir")
    print("Para PPAS, captura las puntuaciones y el soporte con las teclas numericas en la ventana.")
    print("La base no se desplaza automaticamente. El brazo solo se retrae al inicio; verifica que el area este libre.\n")

    try:
        while running:
            if not IS_STRETCH_ENV and not stretch._sim.is_running():
                print("Se cerro el simulador; terminando.")
                break

            if webcam is not None:
                success, rgb = webcam.read()
                depth = None
            else:
                success, rgb, depth = HEAD_CAMERA.get_frames()

            if not success:
                if time.monotonic() - last_frame_ok > 5.0:
                    print("Error: no llegan imagenes de la camara")
                    break
                safe_command = arm_stowed.get_command()
                safe_command["base_forward"] = 0.0
                safe_command["base_counterclockwise"] = 0.0
                controller.set_command(teleop.get_manual_override(safe_command))
                continue
            last_frame_ok = time.monotonic()

            command = arm_stowed.get_command()
            command["base_forward"] = 0.0
            command["base_counterclockwise"] = 0.0
            metrics = {}
            quality = {"puntos_detectados": 0, "confianza_promedio": 0.0}
            pose = detect_pose(model, rgb)
            display_scale = 1.6 if webcam is None else 1.0
            display = cv2.resize(rgb, None, fx=display_scale, fy=display_scale)

            if pose is not None:
                keypoints, confidence, box = pose
                valid = confidence >= KEYPOINT_CONFIDENCE
                points3d = deproject_keypoints(keypoints, valid, depth) if depth is not None else None
                metrics = metric_filter.update(compute_metrics(keypoints, valid, points3d, view))
                quality = detection_quality(confidence)
                draw_skeleton(display, keypoints, valid, metrics, display_scale)
                status = ("PERSONA DETECTADA", (0, 200, 0))
                    # Seguimiento vertical de la persona con la cabeza del Stretch
                if webcam is None:
                    cx = (box[0] + box[2]) / 2
                    cy = (box[1] + box[3]) / 2
                    # Error angular entre el centro de la imagen y la persona
                    vertical, _ = HEAD_CAMERA.pixel_to_object_angles((cx, cy))
                    # Posicion actual de inclinacion de la cabeza
                    current_tilt = stretch.get_status()["head"]["head_tilt"]["pos"]
                    # Ajustar inclinacion para centrar a la persona
                    arm_stowed.desired_state["head_tilt_up"] = float(
                        np.clip(
                            current_tilt - HEAD_TRACKING_GAIN * math.radians(vertical),
                            *HEAD_TILT_LIMITS
                        )
                    )
            else:
                metric_filter.update({})
                status = ("SIN DETECCION SUFICIENTE", (160, 160, 160))

            elapsed = time.monotonic() - start_time
            logger.log(position, view, elapsed, metrics, quality)
            controller.set_command(teleop.get_manual_override(command))

            prompt = ppas_prompt(ppas_stage) if ppas_stage else None
            panel = draw_panel(display.shape[0], metrics, position, view, status, quality, elapsed, prompt)
            if panel.shape[0] > display.shape[0]:
                display = cv2.copyMakeBorder(
                    display, 0, panel.shape[0] - display.shape[0], 0, 0, cv2.BORDER_CONSTANT
                )
            cv2.imshow(window, np.hstack([display, panel]))

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                running = False
                break

            # Registro PPAS sin input() de consola: la ventana sigue respondiendo
            # y Q/Esc siempre puede cancelar o cerrar la sesion.
            if ppas_stage is not None:
                if ord("0") <= key <= ord("9"):
                    number = key - ord("0")
                    limits = {"ability": (1, 7), "frontal": (0, 6), "sagittal": (0, 6), "support": (0, 3)}
                    minimum, maximum = limits[ppas_stage]
                    if minimum <= number <= maximum:
                        ppas_values[ppas_stage] = number
                        if ppas_stage == "ability":
                            ppas_stage = "frontal"
                        elif ppas_stage == "frontal":
                            ppas_stage = "sagittal"
                        elif ppas_stage == "sagittal":
                            ppas_stage = "support"
                        else:
                            supports = {0: "ninguno", 1: "manual", 2: "cojines", 3: "otro"}
                            support = supports[ppas_values["support"]]
                            logger.log_ppas(
                                position, ppas_values["ability"],
                                ppas_values["frontal"], ppas_values["sagittal"], support, ""
                            )
                            print("Registro PPAS guardado:", ppas_values, "soporte:", support)
                            ppas_stage = None
                            ppas_values = {}
                elif key in (8, ord("x"), ord("X")):
                    ppas_stage = None
                    ppas_values = {}
                    print("Registro PPAS cancelado.")
                continue

            if key in POSTURAL_POSITIONS:
                position = POSTURAL_POSITIONS[key]
                metric_filter = MetricFilter()
                print(f"Posicion seleccionada: {POSITION_LABELS[position]}")
            elif key in (ord("e"), ord("E")):
                view = "frontal"
                metric_filter = MetricFilter()
                print("Vista FRONTAL seleccionada. Coloca la camara fisicamente frente a la persona.")
            elif key in (ord("r"), ord("R")):
                view = "sagital"
                metric_filter = MetricFilter()
                print("Vista SAGITAL seleccionada. Coloca la camara fisicamente de perfil.")
            elif key in (ord("g"), ord("G")):
                ppas_stage = "ability"
                ppas_values = {}
                print("Registro PPAS: usa las teclas numericas indicadas en el panel; Q cancela/sale.")

    except KeyboardInterrupt:
        pass
    finally:
        # Limpieza protegida: un fallo al cerrar una camara no debe impedir
        # destruir la ventana ni detener el simulador.
        try:
            logger.close()
        except Exception as exc:
            print(f"Aviso al cerrar CSV: {exc}")
        if webcam is not None:
            try:
                webcam.release()
            except Exception:
                pass
        try:
            close_cameras()
        except Exception as exc:
            print(f"Aviso al cerrar camaras: {exc}")
        try:
            cv2.destroyAllWindows()
            cv2.waitKey(1)
        except Exception:
            pass
        try:
            stretch.stop()
        except Exception as exc:
            print(f"Aviso al detener Stretch: {exc}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", choices=["robot", "webcam"], default="robot")
    parser.add_argument("--camera-index", type=int, default=0, help="Indice de webcam")
    parser.add_argument("--scene", choices=["postural", "config"],
                        help="Escena de simulacion")
    parser.add_argument("--model", default=str(REPO_ROOT / "yolov8n-pose.pt"),
                        help="Pesos YOLOv8-Pose")
    parser.add_argument("--no-log", action="store_true", help="No guardar archivos CSV")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
