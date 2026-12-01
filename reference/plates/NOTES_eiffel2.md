# Eiffel tower, round 2 — working notes (2026-11-24)

Ask (arbirk): code the tower locally in a FRESH lite-step clone; build 50-200 camera-aligned
screenshots from the drawings and models in `infrastructure/specs/tesi.pdf`; a minion diffs each model
version against each aligned shot; implement findings; repeat until the reported differences are very
small. Aim: learn to perfect the minion visual-inspection workflow; target a 99% quality IFC of the tower
(excluding ribbons). Minion code may be adapted.

## Places

- Work dir (gitignored, durable): `infrastructure/orchestration/playwright-artefacts/eiffel2/`
  - `src/` raw PDF images + `text.txt`; `figs/` strips stacked per figure (native res); `pages/` 300dpi page crops; `read/` zooms
- Lite-STEP clone: `worktrees/lite-step-eiffel` (fresh clone of ginnung-tech/lite-step, main ee9ff7f)
- Tools venv (pymupdf, opencv, playwright): scratchpad `render-venv`; `crop.py SRC OUT x0 y0 x1 y1 [scale]`
- Compile + drone: `syn-worker:main` image (ifcopenshell, open3d); mount code with PYTHONPATH

## Datums (Fig 1/2, Eiffel's plates)

- Absolute levels: ground at tower centre +33.50; support centres ("centres des sommiers") +36.00.
- Model z = 0 at the SUPPORT CENTRES (+36.00). Ground at centre is z = -2.50.
- 1st floor +91.13 -> z 55.13; 2nd floor +149.23 -> z 113.23; 3rd floor +309.63 -> z 273.63;
  housing of Mr Eiffel +312.21; platform/lantern +326.715/+329.63; cupola +332.33; upper floor +334.015.
  Fig 1: intermediate floor +228.43 (z 192.43). Fig1 top of flag ~ +336.

## Fig 2 (p18_f0.png, 1575x2964): elevation of one FACE, panels 1-29

Alignment (first fit): axis x = 725.5 px; L0 (support centres, z=0) y = 2916; scale ~9.41 px/m.
Panel lines found by row ink: L1 2877, L2 2775, L3 2669, L4 2566, L5 2463, L6 2397 (1st floor),
L10 band 1960-1995, L13 1743, L14 1644, L16 1448, ~L20 1077, ~L22 912.

Panel heights (m), bottom up: base zone 4.13 (L0->L1); 1-4: 11.00; 5: 7.00 (-> L6 = 55.13 = 1st floor);
6,7,8: 11.00; 9: 10.20; 10: 10.00; 11: 4.90 (-> L12 = 113.23 = 2nd floor);
12: 11.300; 13: 10.700; 14: 10.600; 15: 10.500; 16: 10.400 (or 10.500?); 17: 10.000; 18: 10.000;
19: 9.50359; 20: 9.03615; 21: 8.59654; 22: 8.13334; 23: 7.63810; 24: 7.20027; 25: 6.88318;
26: 6.51702; 27: 6.16588; 28: 5.83364; 29: 11.23 (to 3rd floor; set so L30 = 273.63).
Sum 12..28 = 149.01 (+-0.1) -> L29 = 262.24; 3rd floor 273.63 -> panel 29 = 11.39 (label 11.23: check).

Widths in the face elevation, at panel lines (pier width W between crossbow axes / inner gap G between
facing piers' inner crossbow axes); total T = G + 2W:
- L0/L1 region: G 82.287 (at which line? measure), W 15.00 (Fig 7: 15.000)
- G 71.427, 60.868, 48.809 (L4? check), 38.25 at successive lines; W 15.00, 15.00, 15.00, 16.00
- L6 (1st fl): W 15.70, G 32.6952 | L7: 14.10 / 27.10 | L8: 13.15 / 22.65 | L9: 12.20 / 18.80
- L10: 11.32 / 15.68 | L11: 10.8576 / 12.7116 | L12 (2nd fl): 10.412 / 10.680 (T 31.504)
- L13: 8.8871, 3.3922, T 28.6?15 | L14: 9.400?, 7.00, T 25.800 | L15: 5.1372, 2.2314, T 23.600
- L16: 9.15323, 3.39564, T 21.600 | L17: T 20.0?, 9.47474? | L18: 9.00 = T/2, T 18.000
- From L18 up: one shaft, 8 crossbows (4 corners + 4 mid-sides), T / T/2:
  L19 17.400 | L20 16.46244 | L21 15.6754 | L22 14.73778 | L23 13.96216 | L24 13.17052 | L25 12.41016
  | L26 11.8073 | L27 11.13544 | L28 10.51158 | L29 ~10.0
- Panels 1-3: crossbow length 12.3116 per 11 m -> lean 5.4295 m per panel per side (82.287 - 71.427 = 10.860 ✓).
  The 60.868 / 48.809 readings break equal lean: MEASURE from ink.

## Structure (thesis + Fig 3)

- Each pier = 4 crossbows (a, b, c, d) on a square (15 m at the base) = 16 crossbows; from panel 12 the
  inner ones merge -> 12; from panel 17 -> 8 (corners + mid-sides of one shaft).
- Crossbows are lattice box columns; panels braced by St Andrew crosses (lattice bars) + horizontal crossbars.
- Fig 7 (p22): panels 1-6 detail, member sections (Corn. 80x80x10 ...), arch radii 36.4066 / 40.38373 /
  44.5258, 1st floor girder ("Poutre du 1er Etage", 800x12), arc beam ("Poutre de l'Arc"), decorative arc.
- Upper part: rectangular platform, criss-cross bars, semicircular; dome + pole on top.
- "Ribbons" excluded (decorative).

## Plan

1. sources.json: every aligned shot = crop of a figure + camera (ortho for elevations/plans; PnP for the
   thesis's CAD screenshots) + fit residuals. Target 50-200 shots.
2. Minion diff (syn-worker worktree): ortho camera; render the model at the shot's camera; compare model
   pixels with drawing ink (tolerance in px); per element: support fraction + best shift (mm); unexplained
   ink regions (world boxes); F-score; then the model words the findings for the builder.
3. Model: `worktrees/lite-step-eiffel/examples/eiffel_tower.py`, dimension tables at the top.
4. Loop: compile -> diff all shots -> fix the largest findings -> repeat; log scores per version.

## State (v3, 2026-11-24)

- Model: `worktrees/lite-step-eiffel/examples/16_eiffel_tower.py` (branch feat/eiffel-tower). Loop: `sh loop.sh vN [shot ids]`
  (compile in syn-worker:main, make_shots, `python -m minion.drawing`); `correct.py DIFF.json` -> table corrections.
- Minion code: `worktrees/syn-worker-drawing-diff` (feat/minion-drawing-diff): `minion/drawing.py` (OrthoView, Shot,
  diff_shot, word), drone.rays honours `ortho_rays`.
- FINDING 1: Fig 2 is horizontally compressed: x px/m = 0.9482 * y px/m (39 labelled crossbow positions,
  residual mostly < 0.35 m). make_shots resamples it to square pixels. Without this the minion asked to move every
  crossbow 6% inward. Every figure needs its own x/y scale in the camera fit.
- FINDING 2: annotation pollutes the metric: ink components < 3 m (glyphs, dashes, hatching) are dropped.
- Corrections applied: L5 pier width 15.00 (read 16.00).
- v3: 38 Fig-2 shots, mean F 0.71 (P 0.66, R 0.79).
- Open (from overlays): lattice girders (1st floor L5-L6, arc beam L4-L5, 2nd floor bands L10, L11-L12) are solid
  boxes; inter-pier X brace L10-L11 missing; panel 29 corbels + lattice; campanile; L1/L2 bars ~0.7 m low;
  L30 bar +2 m; more figures (Fig 1, 7, 8, 9, plans, top) not yet shots.

## State (v6)

- Registration (minion.drawing.model_points + register; driver register_figs.py, specs figspec.json, fits figfits.json):
  fig1 s 9.11 k 0.985 (0.75 px); fig7 s 41.91 k 0.897 (3.7 px). Fig 7 has insets (Fig 5, Fig 6, panels 7-9 strip):
  `exclude_px` boxes. Shaded plates: `ink_close_m` (fig1 0.6, fig7 0.25).
- Pier panels are "Union Jack" (PL. III): line crossbars + mid crossbar + X + mid-strut. Widths BOW 800, BRACE 600, BAR 550.
- Shots: 187 (fig1 44, fig2 38, fig7 105). v6: F fig1 0.736, fig2 0.752, fig7 0.586; ink-weighted 0.797.
- Next: inspect fig7 overlays (girder/arc beam/arch detail), masonry plinths, Fig 8 (p23, panels 7-14),
  Fig 9 (p24, PL VII panels 15-29 + campanile; two sub-figures), plans (Fig 3, sections), top floor (p33/34).
