"""Generate a simple child mannequin mesh for testing postural_demo.py in simulation.

The figure is ~1.10 m tall, faces -x (toward a robot placed at the origin) and has
a flexed posture typical of spastic cerebral palsy: right elbow strongly flexed,
left elbow mildly flexed, hips and knees semi-flexed (crouch).

Writes model.obj + texture.png to
stretch_mujoco/models/assets/custom_objects/child_mannequin/.

Usage:
    uv run examples/make_child_mannequin.py
"""

from pathlib import Path

import cv2
import numpy as np
import trimesh

OUT_DIR = (
    Path(__file__).resolve().parents[1]
    / "stretch_mujoco/models/assets/custom_objects/child_mannequin"
)

# Texture atlas: one solid colour cell per material (BGR for OpenCV).
COLORS = {
    "skin": (140, 172, 224),
    "shirt": (200, 120, 60),
    "pants": (70, 50, 50),
    "hair": (30, 40, 60),
    "shoes": (30, 30, 30),
    "eyes": (20, 20, 20),
    "mouth": (80, 80, 170),
}
CELL = 16

# Key points (metres). Child faces -x, so its right side is +y.
P = {
    "head": (-0.03, 0.00, 0.99),
    "neck": (-0.02, 0.00, 0.88),
    "pelvis": (0.00, 0.00, 0.56),
    "r_shoulder": (-0.02, 0.14, 0.84),
    "l_shoulder": (-0.02, -0.14, 0.84),
    "r_elbow": (-0.02, 0.17, 0.63),
    "l_elbow": (-0.02, -0.17, 0.63),
    "r_wrist": (-0.13, 0.30, 0.68),  # strongly flexed (~100 deg)
    "l_wrist": (-0.08, -0.20, 0.44),  # mildly flexed (~25 deg)
    "r_hip": (0.00, 0.08, 0.55),
    "l_hip": (0.00, -0.08, 0.55),
    "r_knee": (-0.08, 0.09, 0.30),
    "l_knee": (-0.06, -0.09, 0.30),
    "r_ankle": (0.00, 0.09, 0.06),
    "l_ankle": (0.00, -0.09, 0.06),
}


def capsule(a, b, radius):
    a, b = np.asarray(a, float), np.asarray(b, float)
    axis = b - a
    length = np.linalg.norm(axis)
    mesh = trimesh.creation.capsule(height=length, radius=radius, count=[16, 16])
    # trimesh capsules are centred on the origin along +z
    align = trimesh.geometry.align_vectors([0, 0, 1], axis / length)
    mesh.apply_transform(align)
    mesh.apply_translation((a + b) / 2)
    return mesh


def sphere(center, radius, scale=(1.0, 1.0, 1.0)):
    mesh = trimesh.creation.icosphere(subdivisions=3, radius=radius)
    mesh.apply_scale(scale)
    mesh.apply_translation(center)
    return mesh


def build_parts():
    parts = []
    # Torso: wider than deep
    torso = capsule(P["pelvis"], P["neck"], 0.09)
    torso.apply_translation(-np.array(P["pelvis"]))
    torso.apply_scale((0.8, 1.45, 1.0))
    torso.apply_translation(P["pelvis"])
    parts.append((torso, "shirt"))
    hips = sphere(P["pelvis"], 0.11, (0.8, 1.2, 0.7))
    parts.append((hips, "pants"))
    parts.append((capsule(P["neck"], P["head"], 0.04), "skin"))

    head = P["head"]
    parts.append((sphere(head, 0.085, (1.0, 0.95, 1.1)), "skin"))
    parts.append((sphere(np.add(head, (0.02, 0, 0.035)), 0.082, (1.0, 1.0, 0.8)), "hair"))
    for side in (1, -1):
        parts.append((sphere(np.add(head, (-0.078, 0.03 * side, 0.01)), 0.012), "eyes"))
        parts.append((sphere(np.add(head, (0.0, 0.085 * side, 0.0)), 0.02), "skin"))  # ears
    parts.append((sphere(np.add(head, (-0.085, 0, -0.02)), 0.014), "skin"))  # nose
    parts.append((sphere(np.add(head, (-0.075, 0, -0.05)), 0.016, (0.5, 1.6, 0.5)), "mouth"))

    for s in ("r", "l"):
        parts.append((sphere(P[f"{s}_shoulder"], 0.05), "shirt"))
        parts.append((capsule(P[f"{s}_shoulder"], P[f"{s}_elbow"], 0.035), "shirt"))
        parts.append((capsule(P[f"{s}_elbow"], P[f"{s}_wrist"], 0.03), "skin"))
        parts.append((sphere(P[f"{s}_wrist"], 0.035, (1.0, 0.7, 1.2)), "skin"))
        parts.append((capsule(P[f"{s}_hip"], P[f"{s}_knee"], 0.05), "pants"))
        parts.append((capsule(P[f"{s}_knee"], P[f"{s}_ankle"], 0.04), "pants"))
        foot = sphere(np.add(P[f"{s}_ankle"], (-0.05, 0, -0.03)), 0.05, (1.6, 0.8, 0.5))
        parts.append((foot, "shoes"))
    return parts


def main():
    names = list(COLORS)
    texture = np.zeros((CELL, CELL * len(names), 3), np.uint8)
    for i, name in enumerate(names):
        texture[:, i * CELL : (i + 1) * CELL] = COLORS[name]

    vertices, uvs, faces = [], [], []
    for mesh, material in build_parts():
        i = names.index(material)
        u = (i + 0.5) / len(names)
        offset = len(vertices)
        vertices.extend(mesh.vertices.tolist())
        uvs.extend([(u, 0.5)] * len(mesh.vertices))
        faces.extend((mesh.faces + offset).tolist())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "model.obj", "w") as f:
        f.write("# Child mannequin for postural_demo.py\n")
        for v in vertices:
            f.write(f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}\n")
        for uv in uvs:
            f.write(f"vt {uv[0]:.5f} {uv[1]:.5f}\n")
        for a, b, c in faces:
            f.write(f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}\n")
    cv2.imwrite(str(OUT_DIR / "texture.png"), texture)
    print(f"Wrote {len(vertices)} vertices, {len(faces)} faces to {OUT_DIR}")


if __name__ == "__main__":
    main()
