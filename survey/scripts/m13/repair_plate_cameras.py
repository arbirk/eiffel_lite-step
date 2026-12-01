"""One-off: make the 306 converted plate cameras valid survey 1.2 (2026-11-25). They were written as
registrations without control points, which 1.2 refuses. What they really were:
- PL. II (fig2) tiles: fitted to the plate's labelled panel lines (fig2_fit.json levels) -> method labels.
- fig1/fig7/fig9a/fig9b tiles: registered on v10 from a hand-set first guess (register_figs.py, figfits.json
  init) -> registration with that first guess as the seed camera, shifted to the tile."""
import json
from pathlib import Path

E = Path(__file__).resolve().parent.parent
S = E / "survey-lib" / "survey"
fits = json.load(open(E / "figfits.json", encoding="utf-8"))
cams = json.load(open(S / "cameras.json", encoding="utf-8"))
fixed = {"labels": 0, "seeded": 0}
for c in cams["cameras"]:
    if c["method"] != "registration" or "controlPoints" in c or "seed" in c:
        continue
    fig = c["source"].split("-")[0]
    if fig == "fig2":
        c["method"] = "labels"
        c.pop("modelVersion", None)
        c["reason"] = "fitted to PL. II's labelled panel lines L0..L30 (fig2_fit.json), converted 2026-11-24"
        fixed["labels"] += 1
        continue
    f = fits[fig]
    s0, k0, ax0, c0 = f["init"]
    cam = c["camera"]
    dx, dy = f["ax"] - cam["axPx"], f["c"] - cam["cPx"]  # the tile's offset in its figure, in px
    c["seed"] = {**cam, "pxPerM": float(s0), "k": float(k0), "axPx": float(ax0 - dx), "cPx": float(c0 - dy)}
    c["reason"] = f"registered on v10 from a hand-set first guess (register_figs.py, mean {f['cost_px']:.2f} px)"
    fixed["seeded"] += 1
cams["version"] = "1.2"
(S / "cameras.json").write_text(json.dumps(cams, indent=1) + "\n", encoding="utf-8")
print(fixed)
