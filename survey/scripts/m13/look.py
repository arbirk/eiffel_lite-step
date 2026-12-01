"""Render the model through a candidate camera over the photo (edges red, named corners magenta), to align by
eye before any refinement.  python look.py <model.ifc> ex ey ez tx ty tz fov roll [out.png]"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, r"c:\Users\arbir\projects\worktrees\lite-step-eiffel")
from tools.survey import PerspectiveCamera  # noqa: E402
from tools.survey.drone import Drone  # noqa: E402
from tools.survey.scene import Scene  # noqa: E402

HERE = Path(__file__).parent
photo = cv2.imread(str(HERE / "photo.jpg"))
H, W = photo.shape[:2]
p = [float(x) for x in sys.argv[2:10]]
out = sys.argv[10] if len(sys.argv) > 10 else "look.png"
S = 0.5
cam = PerspectiveCamera.look_at(p[:3], p[3:6], p[6], int(W * S), int(H * S), roll_deg=p[7])
drone = Drone(Scene.from_ifc(sys.argv[1], cache_dir=str(HERE / ".scene")))
hit = drone.render(cam).hit
edge = cv2.morphologyEx(hit.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
edge = cv2.resize(edge, (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
ov = (photo * 0.6).astype(np.uint8)
ov[edge] = (40, 40, 255)
full = PerspectiveCamera.look_at(p[:3], p[3:6], p[6], W, H, roll_deg=p[7])
marks = {"top": (0, 0, 300), "2SW": (-18.84, -18.84, 113.23), "2NE": (18.84, 18.84, 113.23), "2SE": (18.84, -18.84, 113.23),
         "1NE": (35.35, 35.35, 48.13), "1SW": (-35.35, -35.35, 48.13), "1SE": (35.35, -35.35, 48.13), "foot": (58.18, -58.18, 0)}
for name, X in marks.items():
    q = full.project([X])[0]
    if np.all(np.isfinite(q)):
        cv2.drawMarker(ov, (int(q[0]), int(q[1])), (255, 0, 255), cv2.MARKER_CROSS, 22, 2)
        cv2.putText(ov, name, (int(q[0]) + 8, int(q[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 255), 2)
cv2.imwrite(str(HERE / out), cv2.resize(ov, (W // 2, H // 2)))
print("ok", out)
