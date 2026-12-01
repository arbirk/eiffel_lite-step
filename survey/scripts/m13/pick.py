"""What the model has under given photo pixels, through the fitted camera (camera.json): element name and the
world point.  python pick.py <model.ifc> x,y [x,y ...]"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, r"c:\Users\arbir\projects\worktrees\lite-step-eiffel")
from tools.survey import PerspectiveCamera  # noqa: E402
from tools.survey.drone import Drone  # noqa: E402
from tools.survey.scene import Scene  # noqa: E402

HERE = Path(__file__).parent
cam = PerspectiveCamera.from_contract(json.load(open(HERE / "camera.json"))["camera"])
scene = Scene.from_ifc(sys.argv[1], cache_dir=str(HERE / ".scene"))
drone = Drone(scene)
fr = drone.render(cam)
for arg in sys.argv[2:]:
    x, y = (int(v) for v in arg.split(","))
    best = None
    for dy in range(-6, 7):  # nearest hit within 6 px: thin members
        for dx in range(-6, 7):
            xx, yy = x + dx, y + dy
            if 0 <= yy < fr.element.shape[0] and 0 <= xx < fr.element.shape[1] and fr.element[yy, xx] >= 0:
                d = dx * dx + dy * dy
                if best is None or d < best[0]:
                    best = (d, xx, yy)
    if best is None:
        print(f"{x},{y}: nothing")
        continue
    _, xx, yy = best
    el = scene.elements[int(fr.element[yy, xx])]
    o, dirs = cam.ray([[xx, yy]])
    pt = o + dirs[0] * float(fr.depth[yy, xx])
    chain = " < ".join(scene.elements[i].label for i in [int(fr.element[yy, xx]), *scene.ancestors(int(fr.element[yy, xx]))][:4])
    print(f"{x},{y}: {chain}  at {np.round(pt, 2).tolist()}")
