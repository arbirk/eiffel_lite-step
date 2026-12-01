"""Refine the photo camera on OUTLINES: both masks closed (the lattice holes filled) and their boundaries against
the sky compared by chamfer. Starts from pnp_params.txt.  python refine_outline.py <model.ifc>
Writes camera.json, overlay.png (model outline red on the photo), agreement.png."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, r"c:\Users\arbir\projects\worktrees\lite-step-eiffel")
from tools.survey import PerspectiveCamera, refine  # noqa: E402
from tools.survey.drone import Drone  # noqa: E402
from tools.survey.overlay import agreement  # noqa: E402
from tools.survey.scene import Scene  # noqa: E402

HERE = Path(__file__).parent
EXCLUDE_BELOW = 1250
photo = cv2.imread(str(HERE / "photo.jpg"))
H, W = photo.shape[:2]
b, g, r = (photo[..., i].astype(int) for i in range(3))
iron = ~((b > 140) & (b > r + 35) & (b > g + 5))
iron[:60, 1050:] = False  # the watermark
drone = Drone(Scene.from_ifc(sys.argv[1], cache_dir=str(HERE / ".scene")))


def outline(mask, k):
    closed = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    e = cv2.morphologyEx(closed, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
    return e


def level(s):
    w, h = int(W * s), int(H * s)
    m = cv2.resize(iron.astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA) > 0
    k = max(3, int(31 * s) | 1)
    e = outline(m, k)
    e[int(EXCLUDE_BELOW * s):] = False
    return s, w, h, k, e, cv2.distanceTransform((~e).astype(np.uint8), cv2.DIST_L2, 3)


def cam_of(p, s):
    return PerspectiveCamera.look_at(p[:3], p[3:6], p[6], int(W * s), int(H * s), roll_deg=p[7])


def make_score(L):
    s, w, h, k, e_photo, dt_photo = L
    tau = 40 * s

    def score(p):
        hit = drone.render(cam_of(p, s)).hit
        e = outline(hit, k)
        e[int(EXCLUDE_BELOW * s):] = False
        if e.sum() < 20:
            return 9.0
        dt_m = cv2.distanceTransform((~e).astype(np.uint8), cv2.DIST_L2, 3)
        return float(np.minimum(dt_photo[e], tau).mean() + np.minimum(dt_m[e_photo], tau).mean()) / tau
    return score


p = [float(x) for x in (HERE / "pnp_params.txt").read_text().split()]
if "--search" in sys.argv:
    # The camera stands close to the SE pier: search eye positions near its masonry, any roll.
    rng = np.random.default_rng(13)
    sc = make_score(level(0.0625))
    cands = [(sc(p), p)]
    for _ in range(int(sys.argv[sys.argv.index("--search") + 1])):
        d, a = rng.uniform(3, 45), np.radians(rng.uniform(-120, 30))
        e = [62.5 + d * np.cos(a), -62.5 + d * np.sin(a), rng.uniform(-2.5, 0.5)]
        if 37 < e[0] < 63 and -63 < e[1] < -37:
            continue  # inside the masonry
        t = [rng.uniform(-30, 40), rng.uniform(-40, 30), rng.uniform(30, 260)]
        q = [*e, *t, rng.uniform(45, 100), rng.uniform(-45, 45)]
        cands.append((sc(q), q))
    cands.sort(key=lambda c: c[0])
    print("search best", [round(c[0], 3) for c in cands[:6]], flush=True)
    best = None
    for s0, q in cands[:8]:
        q2, s2 = refine(q, sc, steps=[4, 4, 1, 8, 8, 15, 5, 5], rounds=5)
        print("  cand", round(s0, 3), "->", round(s2, 3), np.round(q2, 1).tolist(), flush=True)
        if best is None or s2 < best[1]:
            best = (q2, s2)
    p = best[0]
for s, steps, rounds in ((0.125, [4, 4, 2, 6, 6, 8, 4, 4], 6), (0.25, [1.5, 1.5, 0.8, 3, 3, 4, 2, 2], 6), (0.5, [0.5, 0.5, 0.3, 1, 1, 1.5, 0.6, 0.6], 5)):
    sc = make_score(level(s))
    s0 = sc(p)
    p, s1 = refine(p, sc, steps=steps, rounds=rounds)
    print(f"scale {s}: {s0:.4f} -> {s1:.4f}", np.round(p, 2).tolist(), flush=True)

cam = cam_of(p, 1.0)
hit = drone.render(cam).hit
ov = photo.copy()
ov[outline(hit, 31)] = (40, 40, 255)
edge_in = cv2.morphologyEx(hit.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
ov[edge_in & ~outline(hit, 31)] = (0, 200, 255)
cv2.imwrite(str(HERE / "overlay.png"), ov)
h2 = hit.copy(); h2[EXCLUDE_BELOW:] = False
i2 = iron.copy(); i2[EXCLUDE_BELOW:] = False
a = agreement(i2, h2, tol_px=2.0)
cv2.imwrite(str(HERE / "agreement.png"), a.image)
json.dump({"params": [round(float(x), 4) for x in p], "camera": cam.to_contract(),
           "modelWithinPx": round(a.model_within_px, 4), "sourceWithinPx": round(a.source_within_px, 4)},
          open(HERE / "camera.json", "w"), indent=1)
print("within2 model", round(a.model_within_px, 3), "source", round(a.source_within_px, 3))
