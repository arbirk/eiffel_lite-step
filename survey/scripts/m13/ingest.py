"""The Surveyor takes the m13 photo into the Eiffel survey (survey-lib/survey, contract survey 1.2): the source,
its frozen camera (registration on v12, with its evidence), its ink, the partials as shots, the log, the
questions, and the brief for Gróa (brief.md)."""
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).parent
S = HERE.parent / "survey-lib" / "survey"
NOW = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
SID = "m13-photo"
EXCLUDE_BELOW = 1260  # masonry and plants: not iron, and the model's plinth is a simplification


def load(name, key):
    d = json.loads((S / name).read_text(encoding="utf-8"))
    d["version"] = "1.2"
    return d, d[key]


def save(name, d):
    (S / name).write_text(json.dumps(d, indent=1) + "\n", encoding="utf-8")


# the source
dest = S / "sources" / f"{SID}.jpg"
shutil.copyfile(HERE / "photo.jpg", dest)
sha = hashlib.sha256(dest.read_bytes()).hexdigest()
sources, srcs = load("sources.json", "sources")
srcs[:] = [s for s in srcs if not s["id"].startswith("m13-")]
srcs.append({"id": SID, "file": f"sources/{SID}.jpg", "sha256": sha, "kind": "photo", "convention": "shaded",
             "title": "Looking up the SE pier from the south, beside its masonry (DSC04763)",
             "origin": "infrastructure/specs/eiffel_tower_m13_DSC04763_lrg.jpg, given by the person for iteration 13",
             "excludePx": [[0, EXCLUDE_BELOW, 1400, 1867], [1050, 0, 1400, 60]],
             "addedBy": "person", "addedAt": NOW})
save("sources.json", sources)

# the camera: registration on v12 (control points read on gridded zooms, then an outline refinement)
fit = json.loads((HERE / "camera.json").read_text(encoding="utf-8"))
cams, cl = load("cameras.json", "cameras")
cl[:] = [c for c in cl if c["source"] != SID]
cp = [((0, 0, 300), (593, 58)), ((-18.84, -18.84, 113.23), (216, 509)), ((35.35, -35.35, 48.13), (766, 672)),
      ((19.125, -34.125, 48.13), (395, 745)), ((5, -5, 273.88), (588, 107))]
shutil.copyfile(HERE / "overlay.png", S / "sources" / f"{SID}.fit-v1.png")
cl.append({"source": SID, "version": 1, "camera": fit["camera"], "method": "registration", "modelVersion": 12,
           "controlPoints": [{"px": list(map(float, q)), "world": list(map(float, w)), "by": "surveyor"} for w, q in cp],
           "residualMm": 0, "gate": "passed", "frozenAt": NOW,
           "reason": ("PnP on 5 points (the top, 2nd floor SW, 1st floor SE, crossbow b at L5, 3rd floor), then an "
                      "outline refinement (closed masks, sky boundaries): 92 % of the photo's outline within 2 px of "
                      "v12's. Two earlier label sets were wrong (see log)."),
           "overlay": f"sources/{SID}.fit-v1.png",
           "agreement": {"tolPx": 2, "modelWithinPx": fit["modelWithinPx"], "sourceWithinPx": fit["sourceWithinPx"]}})
save("cameras.json", cams)

# the ink: iron against sky (class 1 = structure)
photo = cv2.imread(str(dest))
b, g, r = (photo[..., i].astype(int) for i in range(3))
iron = ~((b > 140) & (b > r + 35) & (b > g + 5))
iron[EXCLUDE_BELOW:] = False
iron[:60, 1050:] = False
cv2.imwrite(str(S / "ink" / f"{SID}.png"), iron.astype(np.uint8))

# the partials: one shot per detail
PARTS = [
    ("all", [0, 0, 1400, EXCLUDE_BELOW], "the whole view above the masonry"),
    ("face-lattice", [560, 680, 1400, 1250], "SE pier, south face: lattice diagonals, crossbars and mid-struts, panels 1-4"),
    ("corner-bow", [360, 720, 640, 1250], "crossbow b (inner x, outer y): riveted plate box"),
    ("arch", [0, 840, 460, 1250], "the decorative arch's band and foot beside the pier"),
    ("first-band", [0, 540, 800, 820], "1st floor band: girder with arched openings, cornice, corbels, gallery"),
    ("second", [150, 400, 720, 600], "2nd floor band and gallery"),
    ("shaft", [330, 30, 680, 420], "upper shaft and the 3rd floor"),
]
shots, sl = load("shots.json", "shots")
sl[:] = [s for s in sl if not s["id"].startswith("m13-")]
for name, box, purpose in PARTS:
    # a perspective shot covers its whole picture; the partial is its region (inspect.load_shots)
    x0, y0, x1, y1 = box
    sl.append({"id": f"m13-{name}", "source": SID, "cameraVersion": 1, "cropPx": [0, 0, 1400, 1867],
               "regionPx": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], "purpose": purpose})
save("shots.json", shots)

# the log: what was decided, with the scripts that support it
log = S / "log.jsonl"
entries = [
    {"kind": "source", "text": "Took in the m13 photo, looking up the SE pier from the south beside its masonry.", "refs": [SID]},
    {"kind": "refit", "text": ("Camera fitted by registration on v12. Lesson: two label sets were wrong before this one "
                               "(the pier's inner crossbow read as its outer corner; the 1st floor's SE corner as NE). "
                               "modelPxWithin2px stayed 0.97-0.99 for those wrong poses; the photo-outline agreement "
                               "separated them (0.53, 0.61 wrong; 0.92 right). A person's two clicks would have saved five attempts."),
     "refs": [SID, "camera v1"], "script": "scripts/m13/refine_outline.py", "output": f"sources/{SID}.fit-v1.png"},
    {"kind": "decision", "text": ("The pier faces' diagonals, crossbars and mid-struts are lattice girders, not solid bars: "
                                  "two chords about 0.6 m apart (the plates' 0.6-0.65) with a web of a vertical post and "
                                  "one diagonal per bay (N pattern), bay about 0.8 m (0.75-0.9: 6 bays over 91 px on the "
                                  "panel 2-3 mid-strut, 11.3 m between projected panel centres). Single source."),
     "refs": [f"m13-face-lattice"], "script": "scripts/m13/nodes.py"},
    {"kind": "decision", "text": ("Where a panel's diagonals, mid-bar and mid-strut cross (union-jack panels 1-4), a square "
                                  "gusset plate with a quatrefoil cut-out. The projected panel-2 centre lands 40 px from it."),
     "refs": ["m13-face-lattice"], "script": "scripts/m13/nodes.py"},
    {"kind": "decision", "text": ("1st floor band: one corbel per girder bay (18 per face, the plates' bay). The photo puts "
                                  "them at the bay centres, but the camera's error there is about half a bay: asked."),
     "refs": ["m13-first-band"], "script": "scripts/m13/corbel_test.py"},
]
with log.open("a", encoding="utf-8") as f:
    for e in entries:
        f.write(json.dumps({"at": NOW, "by": "surveyor", **e}) + "\n")

# the question the person can answer cheaply
q = {"version": "1.0", "id": "q-confirm-m13-corbels", "kind": "confirm", "blocking": False, "askedAt": NOW,
     "question": ("On the 1st floor band, does each corbel stand above a vertical of the girder below, or halfway "
                  "between two? The photo says halfway; the camera is not sure enough to tell."),
     "source": SID}
(S / "questions").mkdir(exist_ok=True)
(S / "questions" / f"{q['id']}.json").write_text(json.dumps(q, indent=1) + "\n", encoding="utf-8")

# the scripts behind the decisions, kept with the survey
(S / "scripts" / "m13").mkdir(parents=True, exist_ok=True)
for f in ("align_photo.py", "refine_outline.py", "look.py", "pick.py", "nodes.py", "ingest.py"):
    shutil.copyfile(HERE / f, S / "scripts" / "m13" / f)
print("ingested", SID, sha[:12], "shots", len(PARTS))
