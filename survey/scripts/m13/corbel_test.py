"""Project the 1st floor girder's bay posts (the plates' bay) onto the photo's band: one corbel per bay?"""
import importlib.util, json, sys, cv2, numpy as np
sys.path.insert(0, r"c:\Users\arbir\projects\worktrees\lite-step-eiffel")
from tools.survey import PerspectiveCamera
spec = importlib.util.spec_from_file_location("m", r"c:\Users\arbir\projects\worktrees\lite-step-eiffel\examples\16_eiffel_tower.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
cam = PerspectiveCamera.from_contract(json.load(open("camera.json"))["camera"])
im = cv2.imread("photo.jpg"); half = m.FIRST_FLOOR_HALF; n = int(round(2 * half / 3.8825))
for u in [-half + 2 * half * k / n for k in range(n + 1)]:
    q = cam.project([(u, -m.outer_at(m.Z[6]), m.Z[6])])[0]
    if np.all(np.isfinite(q)) and 0 <= q[0] < 1400 and 0 <= q[1] < 1867:
        cv2.line(im, (int(q[0]), int(q[1]) - 60), (int(q[0]), int(q[1]) + 20), (255, 0, 255), 2)
cv2.imwrite("corbel_test.png", cv2.resize(im[540:820, 0:800], None, fx=1.4, fy=1.4))
