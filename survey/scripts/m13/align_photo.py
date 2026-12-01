"""Fit the camera of the m13 photo (DSC04763, looking up the SE pier's outer corner): control points first
(PnP over the field of view), then a silhouette refinement against the model, sky vs iron. The masonry and
plants at the bottom are excluded from both masks (the model's plinth is a simplification).

    python align_photo.py <survey workdir> <model.ifc>
Writes camera.json, overlay.png, agreement.png beside itself."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, r"c:\Users\arbir\projects\worktrees\lite-step-eiffel")
from tools.survey import PerspectiveCamera, fit_perspective, refine  # noqa: E402
from tools.survey.drone import Drone  # noqa: E402
from tools.survey.scene import Scene  # noqa: E402

HERE = Path(__file__).parent
CP = [  # world (m) -> photo px, read on gridded zooms (grid_*.png)
    ((5.0, -5.0, 273.88), (588, 107)),        # shaft corner crossbow at the 3rd floor (SE)
    ((58.18, -58.18, 0.0), (565, 1345)),      # SE pier, outer corner crossbow at L0 (meets the masonry)
    ((34.125, -34.125, 48.13), (395, 745)),   # the same crossbow at L5, under the 1st floor band
    ((35.35, 35.35, 48.13), (766, 672)),      # 1st floor band, bottom of the far (NE) corner of the east face
    ((-18.84, -18.84, 113.23), (216, 509)),   # 2nd floor deck, SW corner
]
EXCLUDE_BELOW = 1250  # px: masonry and plants

photo = cv2.imread(str(HERE / "photo.jpg"))
H, W = photo.shape[:2]
b, g, r = (photo[..., i].astype(int) for i in range(3))
sky = (b > 140) & (b > r + 35) & (b > g + 5)
iron = ~sky
iron[EXCLUDE_BELOW:] = False
iron = cv2.morphologyEx(iron.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)).astype(bool)

world = np.array([w for w, _ in CP], float)
px = np.array([p for _, p in CP], float)
fit = fit_perspective(world, px, W, H, fov_range=(20.0, 110.0, 0.5))
print("pnp", round(fit.residual_px, 1), "px per point", [round(x, 1) for x in fit.per_point_px], "fov", fit.camera.fov_v_deg,
      "eye", np.round(fit.camera.position, 1), flush=True)

drone = Drone(Scene.from_ifc(sys.argv[2], cache_dir=str(HERE / ".scene")))
S = 0.25
w, h = int(W * S), int(H * S)
m_small = cv2.resize(iron.astype(np.uint8), (w, h), interpolation=cv2.INTER_AREA) > 0
dt_photo = cv2.distanceTransform((~m_small).astype(np.uint8), cv2.DIST_L2, 3)
cut = int(EXCLUDE_BELOW * S)


def cam_of(p, scale=S):
    e, t = np.array(p[:3]), np.array(p[3:6])
    c = PerspectiveCamera.look_at(e, t, p[6], int(W * scale), int(H * scale), roll_deg=p[7])
    return c


def score(p):
    hit = drone.render(cam_of(p)).hit.copy()
    hit[cut:] = False
    if not hit.any():
        return 9.0
    tau = 6.0
    dt_model = cv2.distanceTransform((~hit).astype(np.uint8), cv2.DIST_L2, 3)
    return float(np.minimum(dt_photo[hit], tau).mean() + np.minimum(dt_model[m_small], tau).mean()) / tau


# The PnP above is only a report: the correspondences are hand-read and inconsistent. What is certain is
# the setting: the camera stands near the ground just outside the SE pier, looking up at the tower. Search
# that space on the silhouette at a coarse scale, then refine the best.
rng = np.random.default_rng(13)
S_COARSE = 0.125
wc, hc = int(W * S_COARSE), int(H * S_COARSE)
m_c = cv2.resize(iron.astype(np.uint8), (wc, hc), interpolation=cv2.INTER_AREA) > 0
dt_c = cv2.distanceTransform((~m_c).astype(np.uint8), cv2.DIST_L2, 3)
cut_c = int(EXCLUDE_BELOW * S_COARSE)


def score_coarse(p):
    hit = drone.render(cam_of(p, S_COARSE)).hit.copy()
    hit[cut_c:] = False
    if hit.sum() < 50:
        return 9.0
    tau = 4.0
    dt_model = cv2.distanceTransform((~hit).astype(np.uint8), cv2.DIST_L2, 3)
    return float(np.minimum(dt_c[hit], tau).mean() + np.minimum(dt_model[m_c], tau).mean()) / tau


cands = []
for _ in range(600):
    r = rng.uniform(60, 100); a = np.radians(rng.uniform(-60, -30)); ez = rng.uniform(-3, 4)
    e = [r * np.cos(a), r * np.sin(a), ez]
    t = [rng.uniform(-15, 15), rng.uniform(-15, 15), rng.uniform(60, 220)]
    q = [*e, *t, rng.uniform(40, 95), rng.uniform(-45, 45)]
    cands.append((score_coarse(q), q))
cands.sort(key=lambda c: c[0])
print("coarse best", [round(c[0], 3) for c in cands[:5]], flush=True)
best = None
for sc, q in cands[:6]:
    q2, s2 = refine(q, score_coarse, steps=[3.0, 3.0, 1.5, 5.0, 5.0, 8.0, 4.0, 4.0], rounds=6)
    if best is None or s2 < best[1]:
        best = (q2, s2)
p0 = best[0]
s0 = score(p0)
p, s = refine(p0, score, steps=[1.0, 1.0, 0.5, 2.0, 2.0, 3.0, 1.0, 1.0], rounds=8)
print("silhouette", round(s0, 4), "->", round(s, 4), "params", np.round(p, 2).tolist(), flush=True)

cam = cam_of(p, 1.0)
proj = cam.project(world)
cp_err = np.hypot(*(proj - px).T)
full = drone.render(cam)
hit = full.hit
ov = photo.copy()
edge = cv2.morphologyEx(hit.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
ov[edge] = (40, 40, 230)
for (X, q), pr in zip(CP, proj):
    cv2.circle(ov, tuple(int(v) for v in q), 9, (60, 200, 60), 2)
    if np.all(np.isfinite(pr)):
        cv2.drawMarker(ov, tuple(int(round(v)) for v in pr), (230, 0, 230), cv2.MARKER_CROSS, 16, 2)
cv2.imwrite(str(HERE / "overlay.png"), ov)
agree = np.full_like(photo, 255)
agree[iron & hit] = (80, 170, 60); agree[hit & ~iron] = (40, 40, 220); agree[iron & ~hit] = (220, 120, 40)
agree[EXCLUDE_BELOW:] = (235, 235, 235)
cv2.imwrite(str(HERE / "agreement.png"), agree)
dt_full = cv2.distanceTransform((~iron).astype(np.uint8), cv2.DIST_L2, 3)
h2 = hit.copy(); h2[EXCLUDE_BELOW:] = False
within = float((dt_full[h2] <= 2).mean())
json.dump({"camera": cam.to_contract(), "params": [round(float(x), 4) for x in p], "pnpResidualPx": round(fit.residual_px, 2),
           "cpErrorPxAfter": [round(float(x), 1) if np.isfinite(x) else None for x in cp_err], "silhouette": [round(s0, 4), round(s, 4)],
           "modelPxWithin2px": round(within, 4),
           "controlPoints": [{"world": list(X), "px": list(q), "by": "surveyor"} for X, q in CP]},
          open(HERE / "camera.json", "w"), indent=1)
print("cp error after", np.round(cp_err, 1).tolist(), "within2", round(within, 3), flush=True)
