# Eiffel Tower Lite-STEP Evolution — 13-Step Iteration Report (`v1`–`v13`) & Step 14 Setup

**Workspace:** `c:\Users\arbir\workspace\modelling-trials\trial_00_eiffel_tower`
**Source Archive:** `C:\Users\arbir\workspace\eiffel2` (`models/v1.ifc`–`v13.ifc`, `v12.py`, `v13.py`, `diff/v1..v12`, `survey-lib/survey`, `m13/`)
**Step 14 Guide:** [STEP_14_WORKFLOW.md](../STEP_14_WORKFLOW.md)

---

## 1. Executive Summary

The Eiffel Tower (`eiffel2`) benchmark pioneered the **Minion / Heimdal closed-loop visual verification workflow** for Lite-STEP (`IFC4X3`), growing from an initial 1-view wireframe check (`v1`, `F1 = 0.5797`, `1.76 MB`, `2,230` IFC entities) to a **`10,664`-element, `34.45 MB` (`1,592,951`-triangle)** high-detail structural BIM (`v13`) verified against **`306` calibrated drawing plate shots (`inkWeightedF1 = 0.7996`)** and **perspective camera-aligned real photographs (`m13`, `F1 = 0.965–0.983` silhouette; sky-openness audit via `open_score.py`)**.

![Eiffel Tower v1-v13 Metrics Progression](figures/eiffel_v1_v13_metrics_progression.png)

Across 13 iterations, the workflow revealed and solved fundamental metrology challenges in architectural reconstruction:
1. **Anisotropic scale calibration (`k`)** on scanned plates (`k = 0.9482` on Fig 2, `k = 0.905` on Fig 7).
2. **Noise-free ink extraction** (`min_stroke_px` dropping `< 3 m` text/hatching, `ink_close_m` closing shaded plates, `exclude_px` masking inset detail boxes).
3. **Multi-shot consensus (`v7+`)** aggregating shift vectors across tiled shots (`agreed_shifts`).
4. **Perspective outline-agreement gating (`m13`)**: bidirectional photo-outline agreement cleanly separated false PnP poses (`0.53`, `0.61`) from the true pose (`0.92` within `2 px`), even where model-inside-ink precision was `0.97–0.99`.
5. **Sky-transparency metrics (`open_score.py`)**: measuring open sky fraction exposed both `v13`'s open-lattice recall jump (`0.784 -> 0.899`) and the remaining interior density gap (`29.2%` model open sky vs `11.0%` photo sky on pier faces).

---

## 2. Version-by-Version Iteration Chronicle (`v1`–`v13`)

| Version | IFC Size (MB) | Total IFC Entities | Key Geometry & Code Additions / Fixes | Eval Shots | Mean F1 | Ink-Weighted F1 |
|---|---:|---:|---|---:|---:|---:|
| **`v1`** | 1.76 | 2,230 | Core frame: 4 piers (`a,b,c,d` continuous crossbows `L0–L12`), upper shaft (`L12–L30`), 1st/2nd/3rd solid girder boxes & decks, basic arch ring & campanile | 1 (`fig2`) | 0.5797 | 0.5797 |
| **`v2`** | 1.85 | 2,918 | Segmented crossbows per panel (`seg_00..`; `+688` entities) + `correct.py` fix (`PIER[5]` width `W: 16.00 -> 15.00 m`, `0.975 m` correction) | 1 (`fig2`) | **0.6865** | **0.6865** |
| **`v3`** | 1.85 | 2,918 | Parameter alignment & **tiled `Fig 2` expansion (`1 -> 38` shots)** with isotropic pixel resampling (`k = 0.9482`) | 38 | **0.7145** | **0.7179** |
| **`v4`** | 3.26 | 4,846 | Replaced solid girder boxes with **open `lattice_girder`** trusses (`first_girder`, `band_10`, `band_11`: `post`, `x1`, `x2`) + **radial `rib_*` inside `arch_*`** (`+1,928` entities) | 38 | 0.7158 | 0.7175 |
| **`v5`** | 3.95 | 4,878 | Added missing inter-pier center-bay X-bracing (`_lo_c` panels `L12–L18`) & trimmed overhanging arch ribs (`Fig 2: 0.712 -> 0.723`); added **Fig 1 (`44` shots)** | 82 | 0.6905 | 0.6989 |
| **`v6`** | 4.38 | 5,646 | Upgraded pier panels `P1–P5` to **Union Jack bracing** (`midbar` + `midstrut`, `+768` members) + added **Fig 7 (`PL. III`, `105` shots)** with `k`-stretch calibration & `ink_close_m` | 187 | 0.6551 | **0.7968** |
| **`v7`** | 4.36 | 5,582 | Converted **Panel 5** to 2×2 **small grid crosses** (`g00a..g11b`, `-64` net entities) + introduced **`consensus.json`** multi-shot shift voting | 187 | 0.6555 | 0.7972 |
| **`v8`** | 4.12 | 5,647 | Added **spandrel `post_01..11`** between decorative arch & arc beam + added **4 `IfcFooting` masonry plinths (`25.334 m`)** (`Fig 7: 0.588 -> 0.593`) | 187 | 0.6593 | 0.7980 |
| **`v9`** | 4.48 | 5,871 | Refined decorative **compound arch curve & full `rib_01..30` radial web** (**`Fig 7: 0.593 -> 0.622`**) | 187 | 0.6771 | **0.8190** |
| **`v10`** | 4.47 | 5,895 | Completed outer end bays of `first_girder` + expanded survey to **`fig9a` (`57` shots, `F1=0.839`)** & **`fig9b` (`62` shots, `F1=0.580`)** | **306** | 0.6852 | 0.7993 |
| **`v11`** | 4.80 | 6,060 | Detailed **3rd floor (`girder3_*` chords + curved corner corbels)** & **Campanile (`box_*` lattice + 8 meridian ribs + 8 horizontal rings)** (`fig9b: 0.580 -> 0.588`) | 306 | 0.6874 | 0.7982 |
| **`v12`** | 4.86 | 6,148 | Aligned **`person_screenshot_12.png`** via 3D PnP (`survey/v12/`); added **arch `pedestal_*` profiles** (`collar`, `capital`, `socle`, `base`: 40 `IfcColumn`s) & vertical `foot_l`/`foot_r` shafts onto plinths | 306 | **0.6910** | **0.7996** |
| **`v13`** | **34.45** | **10,664** | Aligned **`m13-photo` (`DSC04763`)** via 5-pt PnP + outline gating; upgraded **lower piers (`L0–L12`)** diagonals/bars/mid-struts to **N-truss `lattice_member`s (`0.8 m` bay) + 64 `IfcPlate` gussets**; added **1st-floor curved `corbel_*` + stanchions + gallery rail** | 7 (`m13`) | *(m13 R18)* | **0.9651** |

---

## 3. Visual Diagnostics & Step 14 Asset Overview

- Arch foot fix & screenshot PnP (`v12`): [v12_foot_fix.png](../reference/diagnostics/v12_foot_fix.png), [v12_screenshot_align_overlay.png](../reference/diagnostics/v12_screenshot_align_overlay.png)
- `m13` photo alignment & pier lattice comparison (`v13`): [v13_m13_pnp_montage.png](../reference/diagnostics/v13_m13_pnp_montage.png), [v13_compare_face_lattice.png](../reference/diagnostics/v13_compare_face_lattice.png)
- Plates & Step 14 upper-tower photo corpus: [eiffel_plates_overview.png](figures/eiffel_plates_overview.png), [contact_sheet.jpg](../reference/step14_upper_photos/contact_sheet.jpg)
- Full Step 14 execution playbook: [STEP_14_WORKFLOW.md](../STEP_14_WORKFLOW.md)
