"""Align high-res Step 14 upper-tower photographs (2nd floor, 3rd floor, Campanile summit)
against v14 output.ifc using OpenCV solvePnP + telephoto focal-length refinement + Embree rendering.
"""

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.render_v14_showcase import ShadedRaycaster  # noqa: E402
from tools.survey.camera import PerspectiveCamera, basis  # noqa: E402
from tools.survey.scene import Scene  # noqa: E402


def solve_telephoto_pnp(world_pts, img_pts, w, h, az_seed=0.0, elev_min=-55.0, elev_max=-5.0, fov_min=2.5, fov_max=22.0):
    """Multi-start look_at optimizer over telephoto FoV, distance, azimuth & elevation (zero planar sign-flips)."""
    world = np.asarray(world_pts, dtype=np.float64)
    img = np.asarray(img_pts, dtype=np.float64)
    tgt0 = world.mean(axis=0)

    def make_cam(az, el, dist, fov, tx, ty, tz, roll=0.0, cx_off=0.0, cy_off=0.0):
        az_r, el_r = math.radians(az), math.radians(el)
        eye = (
            tx + dist * math.sin(az_r) * math.cos(el_r),
            ty - dist * math.cos(az_r) * math.cos(el_r),
            tz + dist * math.sin(el_r),
        )
        base = PerspectiveCamera.look_at(eye, (tx, ty, tz), float(fov), w, h, roll_deg=float(roll))
        return PerspectiveCamera(
            base.position, base.direction, base.up, base.fov_v_deg, w, h,
            principal_point=(w / 2.0 + float(cx_off), h / 2.0 + float(cy_off)),
        )

    best_loss, best_x = 1e18, None
    for az in np.linspace(az_seed - 15.0, az_seed + 15.0, 5):
        for el in np.linspace(elev_min, elev_max, 5):
            for dist in (150.0, 260.0, 420.0, 680.0):
                for fov in np.linspace(fov_min, fov_max, 7):
                    c = make_cam(az, el, dist, fov, tgt0[0], tgt0[1], tgt0[2])
                    p = c.project(world)
                    if np.any(np.isnan(p)):
                        continue
                    # Allow optimal translation in (tx, tz, cy_off) roughly by centering mean first
                    err = float(np.sum((p - img) ** 2))
                    if err < best_loss:
                        best_loss = err
                        best_x = np.array([az, el, dist, fov, tgt0[0], tgt0[1], tgt0[2], 0.0, 0.0, 0.0])

    def loss(x):
        az, el, dist, fov, tx, ty, tz, roll, cx_off, cy_off = x
        if dist < 40.0 or dist > 2000.0 or fov < 1.5 or fov > 40.0 or el > 5.0 or el < -75.0:
            return 1e12
        if abs(cx_off) > 0.25 * w or abs(cy_off) > 0.25 * h:
            return 1e12
        c = make_cam(az, el, dist, fov, tx, ty, tz, roll, cx_off, cy_off)
        p = c.project(world)
        if np.any(np.isnan(p)):
            return 1e12
        err = float(np.sum((p - img) ** 2))
        reg = 0.002 * (cx_off ** 2 + cy_off ** 2) + 0.5 * (roll ** 2)
        return err + reg

    res = minimize(loss, best_x, method="Powell", options={"maxfev": 1800, "ftol": 1e-2, "xtol": 1e-2})
    cam_opt = make_cam(*res.x)
    proj = cam_opt.project(world)
    rmse = float(np.sqrt(np.mean(np.sum((proj - img) ** 2, axis=1))))
    return cam_opt, rmse


PHOTOS = [
    {
        "file": "03_second_floor_shaft_upward.jpg",
        "out": "step14_photo_align_03_2nd_floor.png",
        "label": "2nd Floor Lattice, Corbels & Converging Shaft",
        "world": [
            [-19.160, -19.160, 98.33],   # L10 outer left
            [19.160, -19.160, 98.33],    # L10 outer right
            [-17.2134, -17.2134, 108.33],  # L11 outer left
            [17.2134, -17.2134, 108.33],   # L11 outer right
            [-6.3558, -17.2134, 108.33],   # L11 inner left
            [6.3558, -17.2134, 108.33],    # L11 inner right
            [-18.840, -18.840, 112.93],  # deck2 soffit left
            [18.840, -18.840, 112.93],   # deck2 soffit right
            [-15.752, -15.752, 113.23],  # L12 corner left
            [15.752, -15.752, 113.23],   # L12 corner right
            [-14.346, -14.346, 124.53],  # L13 corner left
            [14.346, -14.346, 124.53],   # L13 corner right
            [-4.450, -14.346, 124.53],   # L13 mid left
            [4.450, -14.346, 124.53],    # L13 mid right
        ],
        "px": [
            [382, 1055], [1535, 1055],
            [472, 760], [1444, 760],
            [782, 760], [1135, 760],
            [302, 588], [1622, 588],
            [502, 558], [1415, 558],
            [548, 224], [1370, 224],
            [828, 224], [1089, 224],
        ],
    },
    {
        "file": "05_third_floor_gallery_corbels.jpg",
        "out": "step14_photo_align_05_3rd_floor.png",
        "label": "Panel 29 Grid, 3rd Floor Corbels & Campanile Box",
        "world": [
            [-5.25579, -5.25579, 262.24],  # L28 outer left
            [5.25579, -5.25579, 262.24],   # L28 outer right
            [-5.000, -5.000, 271.37],      # shaft top left
            [5.000, -5.000, 271.37],       # shaft top right
            [-9.325, -9.325, 271.37],      # girder3 bottom left
            [9.325, -9.325, 271.37],       # girder3 bottom right
            [-9.325, -9.325, 273.88],      # deck3 top left
            [9.325, -9.325, 273.88],       # deck3 top right
            [-8.750, -8.750, 276.50],      # obs balcony roof left
            [8.750, -8.750, 276.50],       # obs balcony roof right
            [-5.850, -5.850, 280.50],      # campanile box top left
            [5.850, -5.850, 280.50],       # campanile box top right
        ],
        "px": [
            [696, 1142], [1235, 1142],
            [705, 768], [1224, 768],
            [538, 745], [1382, 745],
            [524, 622], [1390, 622],
            [594, 522], [1325, 522],
            [645, 290], [1270, 290],
        ],
    },
    {
        "file": "06_campanile_lantern_cupola_mast.jpg",
        "out": "step14_photo_align_06_summit.png",
        "label": "Oblique 3rd Floor, Panel 29, Campanile & Summit",
        "az_seed": 28.0,
        "fov_min": 4.0,
        "fov_max": 18.0,
        "world": [
            [5.25579, -5.25579, 262.24],   # near SE L28
            [-5.25579, -5.25579, 262.24],  # left SW L28
            [5.000, -5.000, 271.37],       # near SE shaft top under girder3
            [-5.000, -5.000, 271.37],      # left SW shaft top under girder3
            [9.325, -9.325, 271.37],       # near SE girder3 bottom
            [-9.325, -9.325, 271.37],      # left SW girder3 bottom
            [9.325, 9.325, 271.37],        # right NE girder3 bottom
            [9.325, -9.325, 273.88],       # near SE deck3 top
            [-9.325, -9.325, 273.88],      # left SW deck3 top
            [9.325, 9.325, 273.88],        # right NE deck3 top
            [0.0, 0.0, 285.5],             # dome apex / lantern base
        ],
        "px": [
            [1015, 1935], [495, 1955],
            [1075, 1525], [455, 1545],
            [1124, 1345], [255, 1485], [1365, 1470],
            [1124, 1218], [285, 1350], [1355, 1340],
            [880, 995],
        ],
    },
]


def main():
    cache_dir = ROOT / ".scene_cache"
    cache_dir.mkdir(exist_ok=True)
    scene14 = Scene.from_ifc(ROOT / "models" / "v14.ifc", cache_dir=cache_dir)
    caster = ShadedRaycaster(scene14)
    fig_dir = ROOT / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    metrics = []

    for item in PHOTOS:
        p_path = ROOT / "reference" / "step14_upper_photos" / item["file"]
        bgr = cv2.imread(str(p_path))
        h, w = bgr.shape[:2]
        cam, rmse = solve_telephoto_pnp(
            item["world"], item["px"], w, h,
            az_seed=item.get("az_seed", 0.0),
            fov_min=item.get("fov_min", 2.5),
            fov_max=item.get("fov_max", 22.0),
        )
        rgb_model, hit = caster.render(cam)
        bgr_model = cv2.cvtColor(rgb_model, cv2.COLOR_RGB2BGR)

        # Crisp cyan silhouette edges overlaid onto original photograph
        edges = cv2.Canny((hit.astype(np.uint8) * 255), 50, 150)
        edges = cv2.dilate(edges, np.ones((3, 3), np.uint8))
        overlay = bgr.copy()
        overlay[edges > 0] = (255, 240, 0)  # bright cyan-yellow outline in BGR
        # Also blend 22% warm tint where model hits
        tint = overlay.astype(np.float32)
        tint[hit] = 0.78 * tint[hit] + 0.22 * np.array([220, 160, 60], np.float32)
        overlay = np.clip(tint, 0, 255).astype(np.uint8)

        # Panel height scaled cleanly to 960 px max
        target_h = 840
        target_w = int(round(w * target_h / h))
        p1 = cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
        p2 = cv2.resize(bgr_model, (target_w, target_h), interpolation=cv2.INTER_AREA)
        p3 = cv2.resize(overlay, (target_w, target_h), interpolation=cv2.INTER_AREA)

        for pan, title in ((p1, "Real Photograph"), (p2, f"v14 Shaded Render (FoV {cam.fov_v_deg:.1f} deg)"),
                           (p3, f"Silhouette Overlay (PnP RMSE {rmse:.1f} px)")):
            cv2.rectangle(pan, (8, 8), (8 + len(title) * 9 + 18, 36), (25, 25, 25), -1)
            cv2.putText(pan, title, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (245, 245, 240), 1, cv2.LINE_AA)

        triptych = np.hstack([p1, p2, p3])
        out_path = fig_dir / item["out"]
        cv2.imwrite(str(out_path), triptych)
        metrics.append({
            "file": item["file"],
            "out": item["out"],
            "fov_v_deg": round(cam.fov_v_deg, 2),
            "eye": [round(v, 2) for v in cam.position],
            "rmse_px": round(rmse, 2),
            "coverage_px_pct": round(100.0 * float(hit.mean()), 1),
        })
        print(f"aligned {item['file']}: fov={cam.fov_v_deg:.2f} deg, rmse={rmse:.2f} px -> {out_path}")

    (ROOT / "reports" / "v14_photo_alignments.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
