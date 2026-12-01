"""Sky through the structure: how well a model's open pixels match the photo's sky, per partial, at 2 px.
The minions' iron score cannot see a lattice (the photo is near-solid iron behind a pier face); the holes can."""
import json, sys, cv2, numpy as np
sys.path.insert(0, r"c:\Users\arbir\projects\worktrees\lite-step-eiffel")
from tools.survey import PerspectiveCamera
from tools.survey.drone import Drone
from tools.survey.scene import Scene
cam = PerspectiveCamera.from_contract(json.load(open("camera.json"))["camera"])
photo = cv2.imread("photo.jpg")
b, g, r = (photo[..., i].astype(int) for i in range(3))
sky = (b > 140) & (b > r + 35) & (b > g + 5)
PARTS = {"face-lattice": [560, 680, 1400, 1250], "first-band": [0, 540, 800, 820], "second": [150, 400, 720, 600], "shaft": [330, 30, 680, 420]}
dt_sky = cv2.distanceTransform((~sky).astype(np.uint8), cv2.DIST_L2, 3)
out = {}
for v in sys.argv[1:]:
    hit = Drone(Scene.from_ifc(rf"..\models\{v}.ifc", cache_dir=".scene")).render(cam).hit
    open_ = ~hit
    dt_open = cv2.distanceTransform((~open_).astype(np.uint8), cv2.DIST_L2, 3)
    for name, (x0, y0, x1, y1) in PARTS.items():
        sl = (slice(y0, y1), slice(x0, x1))
        o, s = open_[sl], sky[sl]
        prec = float((dt_sky[sl][o] <= 2).mean()) if o.any() else 0.0   # model's openings that are sky
        rec = float((dt_open[sl][s] <= 2).mean()) if s.any() else 0.0    # photo's sky the model leaves open
        f = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out.setdefault(name, {})[v] = {"open_precision": round(prec, 3), "open_recall": round(rec, 3), "F": round(f, 3),
                                       "sky_share_photo": round(float(s.mean()), 3), "open_share_model": round(float(o.mean()), 3)}
print(json.dumps(out, indent=1))
json.dump(out, open("open_score.json", "w"), indent=1)
