"""Project the SE pier south face's panel nodes (line ends, crossings) onto the photo through the fitted camera,
labelled, on zooms: so web bays can be counted between two nodes whose world distance is known."""
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, r"c:\Users\arbir\projects\worktrees\lite-step-eiffel")
from tools.survey import PerspectiveCamera  # noqa: E402

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location("m", r"c:\Users\arbir\projects\worktrees\lite-step-eiffel\examples\16_eiffel_tower.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
cam = PerspectiveCamera.from_contract(json.load(open(HERE / "camera.json"))["camera"])
photo = cv2.imread(str(HERE / "photo.jpg"))
b = m.bow_points(1, -1, "b", 12)  # inner x, outer y: the south face's inner edge
c = m.bow_points(1, -1, "c", 12)  # outer corner
nodes = {}
for k in range(12):
    nodes[f"b{k}"] = b[k]; nodes[f"c{k}"] = c[k]
    nodes[f"X{k}"] = tuple((b[k][i] + c[k + 1][i] + c[k][i] + b[k + 1][i]) / 4 for i in range(3))  # panel centre ~ crossing
out = photo.copy()
info = {}
for name, X in nodes.items():
    q = cam.project([X])[0]
    if not np.all(np.isfinite(q)):
        continue
    info[name] = [round(float(v), 1) for v in q]
    if 0 <= q[0] < photo.shape[1] and 0 <= q[1] < photo.shape[0]:
        cv2.drawMarker(out, (int(q[0]), int(q[1])), (255, 0, 255), cv2.MARKER_CROSS, 18, 2)
        cv2.putText(out, name, (int(q[0]) + 6, int(q[1]) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
cv2.imwrite(str(HERE / "nodes.png"), cv2.resize(out, (700, 933)))
cv2.imwrite(str(HERE / "nodes_zoom.png"), cv2.resize(out[700:1250, 500:1400], None, fx=1.0, fy=1.0))
json.dump(info, open(HERE / "nodes.json", "w"), indent=0)
for k in range(1, 5):
    print(k, "X", info.get(f"X{k}"), "b", info.get(f"b{k}"), "c", info.get(f"c{k}"),
          "diag len m", round(float(np.linalg.norm(np.subtract(b[k], c[k + 1]))), 2))
