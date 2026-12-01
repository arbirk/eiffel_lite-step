# Step 14 Workflow — Completing High Detail All the Way Up the Eiffel Tower

This repository (`c:\Users\arbir\workspace\modelling-trials\trial_00_eiffel_tower`) is a clean `ginnung-tech/lite-step` checkout (`main`, including PR #75 `tools/survey` hardening) pre-staged with all 13 iterations (`models/v1.ifc`–`v13.ifc`), the `v13` baseline (`output.py` + `output.ifc`), the full imported `survey/` corpus (`307` sources, `313` shots, `rounds/12` and `rounds/15..18`), original Eiffel dimensioned plates, and newly curated Step 14 upper-tower photographs.

---

## 1. Organized Asset Layout

| Path | Contents | Role in Step 14 |
|---|---|---|
| `output.py`, `output.ifc` | Copy of `models/v13.py` & `models/v13.ifc` (`10,664` elements, `1.59M` tris) | Active Step 13 starting baseline (`--check` verified exit 0) |
| `models/` | Complete archive: `v1.ifc`–`v13.ifc`, `v12.py`, `v13.py`, `output.ifc`, `styles/lite-step.css` | Immutable provenance history of Iterations 1–13 |
| `survey/` | `sources.json` (307), `cameras.json`, `shots.json` (313), `ink/`, `questions/`, `scripts/m13/`, `rounds/` | Standard Heimdal survey database ready for Round 19+ |
| `reference/plates/` | `p17` (PL. I), `p18` (PL. II), `p22` (PL. III), `p23` (Fig 8: Panels 7–14 & 2nd Fl), `p24` (PL. VII: Panels 15–29 & Campanile), `p29`–`p34` (1:50 details & Campanile section/diagonal), `NOTES_eiffel2.md`, `figspec.json`, `figfits.json`, `thesis_text.txt` | Primary dimensioned CAD/plate ground truth for upper levels |
| `reference/diagnostics/` | Historical visual comparisons (`v12_foot_fix.png`, `v12_screenshot_align_overlay.png`, `v13_compare_face_lattice.png`, `v13_m13_pnp_montage.png`, `v13_m13_open_score.json`) | Reference for metric behavior (`inkWeightedF1` vs `open_score`) |
| `reference/step14_upper_photos/` | 7 high-res Wikimedia Commons upper-tower photos & cross-section (`01`–`07`) + `manifest.json` + `contact_sheet.jpg` | Real-photo verification targets for 2nd Fl -> Summit |
| `reports/` | `eiffel_13_steps_report.md` & `figures/` | Full quantitative chronicle of Iterations 1–13 |

---

## 2. Standard Lite-STEP / Heimdal Commands

Activate `.venv` (`c:\Users\arbir\workspace\modelling-trials\trial_00_eiffel_tower\.venv\Scripts\python.exe`):

```powershell
# 1. Lint & fast dry-run compile check
.\.venv\Scripts\ruff.exe check --select F output.py
.\.venv\Scripts\python.exe output.py --check

# 2. Full IFC compile & geometry/review audit
.\.venv\Scripts\python.exe output.py
.\.venv\Scripts\python.exe -m tools.review output.ifc

# 3. Take new Step 14 upper-tower photos into survey/ (after aligning PnP cameras on v13)
.\.venv\Scripts\python.exe -m tools.survey add reference\step14_upper_photos\05_third_floor_gallery_corbels.jpg --kind photo
.\.venv\Scripts\python.exe -m tools.survey add reference\step14_upper_photos\06_campanile_lantern_cupola_mast.jpg --kind photo

# 4. Run Minion spatial diff round (Round 19+) on targeted shots (always --workers 2 on Windows)
.\.venv\Scripts\python.exe -m tools.survey inspect --workers 2 --shots fig9a-all fig9b-all m13-second m13-shaft

# 5. Sky-openness audit on photo shots (complements standard ink F1 where silhouettes saturate)
.\.venv\Scripts\python.exe survey\scripts\m13\open_score.py
```

---

## 3. Step 14 Engineering Scope ("Completing High Detail All the Way Up")

In `v13` (`output.py`), open-lattice truss work and gallery corbels were applied **only** to the four lower piers (`L0–L12` via `lattice=True`) and the 1st-floor gallery band (`L5–L6`). Everything above the 2nd floor (`build_shaft`, `L12–L30`) and much of the 2nd/3rd floor and campanile remains solid box-section envelopes or simplified chords:

### A. Performance Prerequisite (Resolve `v13` Sweep/CSG Bottleneck First!)
- `v13` generated **`10,664` elements / `1,592,951` triangles (`34.45 MB`)** because each `lattice_member()` creates a high-segment zig-zag `Sweep` triggering **`csg width 102`** warnings on every pier diagonal/bar (making `tools.survey inspect` jump from `23.88 s` on v12 to **`958.59 s`** on v13!).
- In addition, `arch_*` intrados/extrados trigger **`csg width 306` (`103` segments)**.
- **Step 14 Fix:** Before scaling open latticework up the entire `304 m` shaft, convert `lattice_member()`, `arch_*` curved rings, and repeated corbels into **clean watertight `Mesh` trusses or reusable `Product` occurrences / short 2-point `Box`/`Sweep` segments** (`csg width == 0`), keeping the fully-detailed tower around **`~200k–450k` triangles** and `< 30 s` inspection time!

### B. Vertical Progression Roadmap (From 2nd Floor `113.2 m` -> Top `304.0 m`)
1. **Pier Panels L6–L11 vs Upper Shaft Panels L12–L30 (`build_shaft`)**:
   - Inspect `reference/plates/p23_f0_Fig8_panels_7_14_2nd_floor.png` and `p24_f0_PL_VII_panels_15_29_campanile.png`.
   - Enable open `lattice_member` (4-angle N-truss + gusset plates) across **all shaft panels `L12–L30`** (`face_*`, diagonals, horizontal `bar_*`, mid-struts, and upper gussets — scaled cleanly by actual plate sizes `Treillis 45x45x5` vs `Corn. 90x90x12`).
   - Replace solid `800 mm` `bow_a..d`, `bow_corner_*`, and `bow_mid_*` box sweeps with true **4-chord battened/laced box crossbows** (`p29_f0` & `p30_f0` details), tapering section width toward the summit.
2. **Pier Face Fill Density (`open_score.py` Balance)**:
   - Round 18 `open_score` (`reference/diagnostics/v13_m13_open_score.json`) showed v13's open pier lattice opened `29.2%` sky vs `11.0%` in `m13-photo` because the real pier interior holds **internal spiral/diagonal stairs, lift tracks, intermediate horizontal struts (`Entretoise intérieure A/B`), wire safety screens on bottom bays, and larger gussets**. Add those structural interiors so `open_share_model` matches `11%` naturally!
3. **2nd Floor Platform & Bands (`Z ≈ 103–115 m`, `L10–L12`)**:
   - Using `01_second_floor_platform_lattice.jpg`, `02_second_floor_structure_arch.jpg`, and `p23_f0`: add cantilevered floor **corbels**, perimeter **stanchions & gallery railings**, `mid_cross` **open lattice X-bracing**, and upper-deck enclosure framing.
4. **3rd Floor Platform, Corbels & Spandrel Lattice (`Z = 271.4–273.9 m`, `L29–L30`)**:
   - Using `05_third_floor_gallery_corbels.jpg`, `p32_f0_third_floor_corbels_detail.png`, and `p24_f0`: upgrade `girder3_*` from 2 bare chords into a **full N/X-braced perimeter spandrel girder**, replace the 2 corner-only corbels per face with a **full perimeter array of cantilevered curved brackets**, and add gallery **stanchions, handrails, and glazed observation windows**.
5. **Campanile, Lantern, Dome, Cupola & Pinnacle (`Z = 273.9–304.0 m`)**:
   - Using `06_campanile_lantern_cupola_mast.jpg`, `07_summit_cross_section_plate.jpg`, `p33_f0`, and `p34_f0`:
     - Model the internal **central spiral staircase cylinder (`Escalier du Campanile`)**,
     - Convert `CAMPANILE` semicircular diagonal arches (`R=7.436 / 6.135`) into **laced box trusses** (`p34_f0`),
     - Detail the lower balustrade balcony, **lantern glazing & inclined/vertical struts (`Sablière`)**, hemispherical **ribbed dome**, **upper cupola (`334 m` platform)**, and **lattice mast + lightning rod**.

### C. Verification Gates for Step 14 Sign-Off
1. `ruff check --select F output.py` -> 0 errors (and resolve/document unused baseline DSL imports if needed).
2. `output.py --check` & `python -m tools.review output.ifc` -> **`csg width <= 10`** (no width-102/306 sweeps!) and **`0 open error groups`**.
3. Register & align the Step 14 upper-tower photos (`reference/step14_upper_photos/01..06`) in `survey/cameras.json` (passing agreement & vertical-scale checks).
4. Run Round 19+ via `tools.survey inspect --workers 2` across all `313+` plate + upper-photo shots AND verify `open_score.py` on both lower piers (`~11%`) and upper shaft (`~63%`).
