"""Sky-openness score across v12, v13, and v14 on the m13 lower/mid/shaft perspective shots."""
import json
import sys
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.survey import PerspectiveCamera  # noqa: E402
from tools.survey.drone import Drone  # noqa: E402
from tools.survey.scene import Scene  # noqa: E402

PARTS = {
    "face-lattice": [560, 680, 1400, 1250],
    "first-band": [0, 540, 800, 820],
    "second": [150, 400, 720, 600],
    "shaft": [330, 30, 680, 420],
    "full-photo": [0, 0, 1400, 1300],
}


def main():
    cams = json.loads((ROOT / "survey" / "cameras.json").read_text(encoding="utf-8"))["cameras"]
    m13_cam = next(c["camera"] for c in cams if c["source"] == "m13-photo")
    cam = PerspectiveCamera.from_contract(m13_cam)
    photo = cv2.imread(str(ROOT / "survey" / "sources" / "m13-photo.jpg"))
    h, w = photo.shape[:2]
    PARTS["full-photo"] = [0, 0, w, h]
    b, g, r = (photo[..., i].astype(int) for i in range(3))
    sky = (b > 140) & (b > r + 35) & (b > g + 5)
    dt_sky = cv2.distanceTransform((~sky).astype(np.uint8), cv2.DIST_L2, 3)

    out = json.loads((ROOT / "reference" / "diagnostics" / "v13_m13_open_score.json").read_text(encoding="utf-8"))
    cache_dir = ROOT / ".scene_cache"
    cache_dir.mkdir(exist_ok=True)
    for v in ("v12", "v14"):
        scene = Scene.from_ifc(ROOT / "models" / f"{v}.ifc", cache_dir=cache_dir)
        hit = Drone(scene).render(cam).hit
        open_ = ~hit
        dt_open = cv2.distanceTransform((~open_).astype(np.uint8), cv2.DIST_L2, 3)
        for name, (x0, y0, x1, y1) in PARTS.items():
            sl = (slice(y0, min(y1, h)), slice(x0, min(x1, w)))
            o, s = open_[sl], sky[sl]
            prec = float((dt_sky[sl][o] <= 2).mean()) if o.any() else 0.0
            rec = float((dt_open[sl][s] <= 2).mean()) if s.any() else 0.0
            f = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            out.setdefault(name, {})[v] = {
                "open_precision": round(prec, 3),
                "open_recall": round(rec, 3),
                "F": round(f, 3),
                "sky_share_photo": round(float(s.mean()), 3),
                "open_share_model": round(float(o.mean()), 3),
            }
    out_path = ROOT / "reports" / "v14_open_score.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
