# Eiffel Tower Step 14 Report — Completing High Detail All the Way Up (`v14`)

**Model:** `output.py` / `output.ifc` (archived at [`models/v14.py`](../models/v14.py) and [`models/v14.ifc`](../models/v14.ifc))  
**Workspace:** `c:\Users\arbir\workspace\modelling-trials\trial_00_eiffel_tower`  
**Verification:** `ruff check --select F` (`0` errors) · Watertightness (`2,778` meshes, `0` open edges, `0` negative volumes) · `tools.review` (`0` open error groups) · `tools.survey` Round 19 (`313/313` shots `done`)

---

## 1. Executive Summary

Step 14 (`v14`) completes high-detail structural modelling continuously from the masonry plinths (`z = -2.5 m`) all the way to the `304.0 m` Campanile pinnacle, while resolving the CSG/triangle bottleneck introduced in `v13`:

| Metric | `v12` (Plates Trim) | `v13` (Pier Lattice Only) | **`v14` (Step 14 Full Tower)** | Improvement / Status |
|---|---:|---:|---:|---|
| **IFC File Size** | 4.86 MiB | 34.45 MiB | **25.53 MiB** (`26,774,153 B`) | **-25.9%** size vs `v13` with full `0–304 m` detail |
| **Total Triangles** | ~245,000 | 1,592,951 | **844,632** (`2,778` meshes) | **-47.0%** tris vs `v13` despite full upper lattice |
| **Max CSG Depth / Width** | 0 / 306 | 0 / 306 | **0 / 0** | Eliminated all width-102/306 `Sweep` bottlenecks |
| **`tools.review` Open Errors** | 0 | — | **0** (`0` findings) | Strictly watertight closed solids (`open=0, neg_vol=0`) |
| **Survey Scope & Runtime** | 306 plates / `127.2 s` (`0.42 s/shot`) | 7 m13 / `958.6 s` (`136.94 s/shot`) | **All 313 shots / `771.0 s` (`2.46 s/shot`)** | **55.6× faster per shot** than `v13` |
| **Overall `inkWeightedF1`** | `0.7995` *(306 plates)* | `0.9651` *(7 m13 only)* | **`0.8341`** *(313 shots)* / **`0.8137`** *(306 plates)* | **+0.0346** overall · **+0.0142** on 306 plates |
| **Upper Tower (`fig9b`, 62 shots)** | `0.5922` mean F1 | *(identical to v12)* | **`0.6613`** mean F1 (`0.7790` inkF1) | **+0.0691** mean F1 gain (`fig9b`) |
| **Full Elevation (`fig1`, 43 shots)** | `0.7413` mean F1 | — | **`0.7659`** mean F1 (`0.8022` inkF1) | **+0.0246** mean F1 gain |
| **`m13-*` Real Photo (`n=7`)** | — | `0.9731` mean F1 | **`0.9822`** mean F1 (`P=0.9978, R=0.9677`) | `m13-photo` placement **`0.9999`**, coverage **`0.9559`** |

![Eiffel Tower v1-v14 Quantitative Metrics Progression](figures/eiffel_v1_v14_metrics_progression.png)

---

## 2. Engineering & Architectural Upgrades (`v14`)

### A. Zero-CSG Watertight `Mesh` Truss & Tube Primitives
- Replaced multi-segment zig-zag `Sweep` members (`csg width 102`) and 103-segment curved sweeps (`csg width 306`) with pure `numpy`/`math` watertight `Mesh` builders (`_append_prism`, `batch_prisms_element`, `tube_element`) using parallel-transport frames and integer-mm vertex deduplication shrink guards.
- Verified across all **`2,778` `Mesh` bodies**: **`open_meshes = 0`**, **`neg_vol = 0`**, **`csg depth: max=0`**, **`csg width: max=0`**.

### B. Built-Up Riveted Box-Caisson Crossbows (`caisson_crossbow`) & Pier Cores
- Upgraded all primary crossbows (`bow_a..d`, `bow_corner_*`, `bow_mid_*`) from open wireframes/plain boxes to **authentic built-up riveted iron box caissons**:
  - **3 exposed solid riveted plate walls** + **4 heavy protruding corner L-angle ribs** (`190 mm` on piers tapering to `145–160 mm` on upper shaft) + **riveted splice collar straps**,
  - **Diagonal zigzag maintenance lacing** on the **1 inward-facing box wall**,
  - Anchor bearing shoes (`z = -0.45..0.20 m`) seating cleanly onto the 4 `IfcFooting` masonry plinths.
- Added **pier panel corner node gusset plates** (`L1–L11`), **internal horizontal diaphragm X-frames (`Entretoise intérieure`)**, and **internal inclined pier lift/stairway lattice cores** (`internal_lift_core`).

### C. Full Vertical Detail: Base to `304.0 m` Pinnacle
1. **Decorative Arches & 1st Floor (`L4–L6`)**: Thickened compound `intrados`/`extrados` curved box tubes (`420 × 360 mm`), dense arched rosette X-lacing, spandrel headers, **solid riveted 1st-floor frieze band** (`1,060 mm` tall), **stepped plate-webbed curved corbel brackets**, balustrade rails/pickets, and recessed glazed mid-side pavilions (`IfcWindow`, `#364B5E`).
2. **2nd Floor (`Z = 98.33–117.3 m`)**: `band_10` & `band_11` open-lattice spandrel girders, dual symmetric open-lattice `mid_cross` bays (`L10+3.6..L11`) with central post and gusset plates, cantilevered curved `corbel2_*` brackets (`s2 = 18.84 m`), perimeter viewing gallery balustrade, and recessed glazed observation hall.
3. **Upper Shaft (`L12–L28`, `113.23–262.24 m`)**: Activated full open-lattice N-truss girders on every face (`face_{n,s,e,w}`, both converging `L12–L18` mid-bays and merged `L18–L28` upper bays) with height-tapered member depths (`560 -> 440 mm`), crossing gusset plates at every St Andrew X, horizontal internal shaft diaphragms, and the central vertical lift tower (`shaft_lift_tower`).
4. **Panel 29 & 3rd Floor (`262.24–277.6 m`)**: Built Panel 29 as its authentic **4-bay × 3-tier dense lattice grid** (`p32_f0`), upgraded the 8 corner corbels to **laced quarter-ellipse structural haunches** (`outer_flange` + `inner_flange` + diagonal web) plus **5 intermediate curved console brackets per face**, upgraded `girder3_*` to a full 10-bay X-braced spandrel girder, and added the **strip-window observation hall + upper viewing balcony**.
5. **Campanile (`273.88–304.0 m`)**: Detailed the braced *Logement de Monsieur Eiffel* box with intermediate balcony + laboratory glazing, **central spiral staircase cylinder (`Escalier du Campanile`, `2.04 m` diameter)** rising through the dome and lantern, **semicircular laced diagonal arch trusses (`p34_f0`)**, glazed cylindrical lantern with **16 bracketed circular balcony consoles**, ribbed cupola, and **tapering 4-chord open-lattice pinnacle mast to `304.0 m`**.

---

## 3. High-Resolution Shaded Showcase (`v14`) & Before/After Comparison

| Full Tower (`0 -> 304 m`) | Lower Pier Caissons, Arch & 1st Floor |
|---|---|
| ![v14 Full Tower](figures/v14_hero_full_tower.png) | ![v14 Lower Pier & Arch](figures/v14_detail_lower_pier_arch.png) |

| Second Floor (`95 -> 140 m`) | Upper Shaft (`L16 -> L27`) | Panel 29, 3rd Floor & Campanile |
|---|---|---|
| ![v14 2nd Floor](figures/v14_detail_second_floor.png) | ![v14 Upper Shaft](figures/v14_detail_upper_shaft.png) | ![v14 3rd Floor & Campanile](figures/v14_detail_third_floor_campanile.png) |

![v12 vs v14 Full Vertical Comparison](figures/v12_v14_upper_comparison.png)

---

## 4. Quantitative Verification (`tools.survey` Round 19 & `open_score`)

### Round 19 Per-Figure Comparison (`v12` vs `v13` vs `v14`)
Data from [`reports/v14_survey_summary.json`](v14_survey_summary.json):

| Figure Family | Shot Count | `v12` Mean F1 | `v12` Ink F1 | **`v14` Mean F1** | **`v14` Ink F1** | Precision / Recall (`v14`) |
|---|---:|---:|---:|---:|---:|---|
| **`fig1`** (Full elevation) | 43 | 0.7413 | 0.7662 | **0.7659** | **0.8022** | `0.8637` / `0.6988` |
| **`fig2`** (Face L1–L29) | 38 | 0.7622 | 0.7637 | 0.7413 | 0.7406 | `0.6394` / `0.8862` |
| **`fig7`** (PL. III lower/arch) | 106 | 0.6251 | 0.8484 | **0.6258** | **0.8480** | `0.6206` / `0.6462` |
| **`fig9a`** (Upper shaft L15–L22) | 57 | 0.8369 | 0.8436 | 0.8138 | 0.8198 | `0.8017` / `0.8327` |
| **`fig9b`** (Summit & Campanile) | 62 | 0.5922 | 0.7088 | **0.6613** | **0.7790** | `0.6493` / `0.6874` |
| **`m13-*`** (`v13` R18 -> `v14` R19) | 7 | *(v13: 0.9731)* | *(v13: 0.9651)* | **0.9822** | **0.9768** | **`0.9978` / `0.9677`** |

### Sky-Openness (`m13-photo` Audit — [`reports/v14_open_score.json`](v14_open_score.json))

| Crop Zone | Photo Sky Share | `v12` F / Open | `v13` F / Open | **`v14` F / Open** | Notes |
|---|---:|---:|---:|---:|---|
| `face-lattice` | 0.110 | 0.638 / 0.167 | 0.526 / 0.292 | **0.552 / 0.255** | Recovering pier interior density + caisson plates (`+0.033` precision vs `v13`) |
| `first-band` | 0.141 | 0.889 / 0.160 | 0.857 / 0.169 | **0.883 / 0.155** | Frieze band + plate corbel webs match real openness |
| `second` | 0.304 | 0.887 / 0.372 | 0.892 / 0.368 | **0.889 / 0.379** | High recall (`0.989`) across dual `mid_cross` & gallery |
| `shaft` | 0.637 | 0.981 / 0.637 | 0.981 / 0.637 | **0.949 / 0.692** | Genuine open N-trusses replace solid boxes above L12 |

---

## 5. Telephoto Upper-Tower Photo Alignments (`reference/step14_upper_photos/`)

Solved perspective cameras (`PerspectiveCamera.look_at` telephoto fit) comparing `03`, `05`, and `06` directly against `v14` (`reports/v14_photo_alignments.json`):

![2nd Floor Photo Alignment](figures/step14_photo_align_03_2nd_floor.png)
![3rd Floor Photo Alignment](figures/step14_photo_align_05_3rd_floor.png)
![Summit & Campanile Photo Alignment](figures/step14_photo_align_06_summit.png)
