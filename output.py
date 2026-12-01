"""The Eiffel Tower, from Eiffel's own dimensioned plates (as reproduced in the
thesis "3D Modelling of Eiffel Tower", Politecnico di Torino) and calibrated
step-by-step against aligned plate elevations and high-resolution photographs.

Frame: x east, y north, z up, mm. z = 0 is the level of the support centres
("centres des sommiers", absolute +36.00); the ground at the tower's centre is
z = -2500 (+33.50). Every level below is "metres above the support centres".

Structure (plates PL. II-VII, thesis Fig. 1-19):
- 30 panel lines L0..L30. Below the 2nd floor each of the four piers is four
  4-chord laced box crossbows ("arbalétriers") on a square: 16 crossbows.
- At L12 (2nd floor) the four inner crossbows end; the rest become one shaft
  of 12 crossbows; the two mid-side crossbows of each face converge and merge
  at L18, leaving 8 (four corners, four mid-sides) up to the 3rd floor (L30).
- Step 14 extends high-detail open-lattice N-trusses, laced 4-chord crossbows,
  crossing gusset plates, internal horizontal diaphragms, and central lift/stair
  cores continuously from the lower piers all the way through the upper shaft,
  Panel 29 grid, 2nd & 3rd floor observation galleries, and Campanile pinnacle
  using zero-CSG batched watertight Mesh primitives.
"""

import math
import numpy as np
from lite_step import compile_main
from lite_step.models import Box, Element, Mesh, Point, Project, Storey

I = lambda x: int(round(x))  # noqa: E731

IRON = "#5E4B3C"   # Eiffel Tower brown
STONE = "#A39E93"  # masonry pedestals and plinths
GLASS = "#364B5E"  # recessed observation gallery and lantern glazing

# Panel heights (m), bottom up, from the support centres (PL. II, right column).
PANEL_HEIGHTS = [4.13, 11.0, 11.0, 11.0, 11.0, 7.0, 11.0, 11.0, 11.0, 10.20, 10.00, 4.90,
                 11.300, 10.700, 10.600, 10.500, 10.400, 10.000, 10.000, 9.50359, 9.03615,
                 8.59654, 8.13334, 7.63810, 7.20027, 6.88318, 6.51702, 6.16588, 5.83364]
THIRD_FLOOR_Z = 273.88   # measured on PL. VII (the table's 273.63 is the level of the panel lines)
THIRD_SIDE = 18.65
THIRD_GIRDER_BOTTOM = 271.37
CAMPANILE_BOX_HALF, CAMPANILE_BOX_TOP = 5.85, 280.5
# (z, radius) of the dome, drum and cupola, measured on PL. VII
CAMPANILE_PROFILE = [(280.5, 5.85), (281.0, 5.66), (281.5, 5.53), (282.0, 5.35), (282.5, 5.19), (283.0, 4.90),
                     (283.5, 4.58), (284.0, 4.16), (284.5, 3.60), (285.0, 2.89), (285.5, 2.75), (287.0, 2.79),
                     (289.0, 2.85), (289.5, 2.36), (290.0, 1.85), (291.0, 1.81), (292.0, 1.80), (293.0, 1.49),
                     (294.0, 1.36), (295.5, 1.33), (296.0, 0.99), (296.5, 0.65)]
CAMPANILE_POLE_TOP = 304.0

# Lower piers, L0..L12: (inner, outer) crossbow axis distance from the tower axis (m),
# measured in the face elevation: inner = G/2, outer = G/2 + W (pier width W).
PIER = {
    0: (43.180, 58.180),   # extrapolated from L1-L2
    1: (41.1435, 56.1435),  # G 82.287, W 15.00
    2: (35.7135, 50.7135),  # G 71.427
    3: (30.434, 45.434),    # G 60.868
    4: (24.4045, 39.4045),  # G 48.809
    5: (19.125, 34.125),    # G 38.25, W 15.00
    6: (16.3476, 32.0476),  # G 32.6952, W 15.70 (1st floor)
    7: (13.55, 27.65),      # G 27.10, W 14.10
    8: (11.325, 24.475),    # G 22.65, W 13.15
    9: (9.40, 21.60),       # G 18.80, W 12.20
    10: (7.84, 19.16),      # G 15.68, W 11.32
    11: (6.3558, 17.2134),  # G 12.7116, W 10.8576
    12: (5.34, 15.752),     # G 10.680, W 10.412 (2nd floor)
}
# Shaft, L12..L30: corner crossbow half-width T/2 (m) and mid-side pair half-gap (m).
SHAFT_HALF = {12: 15.752, 13: 14.346, 14: 12.90, 15: 11.80, 16: 10.80, 17: 10.0, 18: 9.0, 19: 8.70,
              20: 8.23122, 21: 7.8377, 22: 7.36889, 23: 6.98108, 24: 6.58526, 25: 6.20508,
              26: 5.90365, 27: 5.56772, 28: 5.25579, 29: 5.0, 30: 5.0}
MID_HALF_GAP = {12: 5.34, 13: 4.45, 14: 3.50, 15: 2.20, 16: 1.20, 17: 0.50, 18: 0.0}

# The decorative arch (PL. III, fitted on the 1:200 plate): intrados R 40.38373,
# crown 37.45 m; band 3.27 m deep at the crown; the arc beam's bottom chord at 41.06 m.
ARCH_CROWN_R, ARCH_CROWN_Z = 40.384, -2.934
ARCH_SIDE_R, ARCH_SIDE_U, ARCH_SIDE_Z = 34.125, 2.859, 2.898
ARCH_FOOT = 36.86
ARCH_BAND = 3.27
ARCH_TANGENT_U = ARCH_SIDE_U + ARCH_SIDE_R    # 36.984
ARCH_SHAFT_U, ARCH_SHAFT_W, ARCH_COLLAR_Z = 37.30, 580, 2.0
PEDESTAL = [("collar", 1.75, 2.0, 0.79), ("capital", 1.0, 1.75, 1.55),
            ("socle", -1.2, 1.0, 1.38), ("base", -1.9, -1.2, 1.80)]


def arch_intrados(u):
    """Height of the arch's intrados at u (m), and the centre of the arc that holds it."""
    if abs(u) <= 25.0:
        return ARCH_CROWN_Z + math.sqrt(max(0.0, ARCH_CROWN_R ** 2 - u * u)), (0.0, ARCH_CROWN_Z)
    cu = -ARCH_SIDE_U if u < 0 else ARCH_SIDE_U
    return ARCH_SIDE_Z + math.sqrt(max(0.0, ARCH_SIDE_R ** 2 - (u - cu) ** 2)), (cu, ARCH_SIDE_Z)


ARC_BEAM_BOTTOM = 41.06
FIRST_FLOOR_HALF = 70.695 / 2
SECOND_FLOOR_HALF = 37.68 / 2
PLINTH = 25.334

BOW = 800       # pier crossbow (arbalétrier) outer envelope (mm)
BRACE = 600     # lower pier lattice diagonal depth (mm)
BAR = 550       # lower pier lattice crossbar depth (mm)
LATTICE_BAY = 0.80
CHORD = 130
WEB = 65
GUSSET = 1450
CORBEL = 350
CORBEL_DROP = 2.6
STANCHION_H = 1.9
FACES = ("s", "n", "w", "e")
FACE_NORMALS = {
    "s": (0.0, -1.0, 0.0),
    "n": (0.0, 1.0, 0.0),
    "w": (-1.0, 0.0, 0.0),
    "e": (1.0, 0.0, 0.0),
}


def levels():
    z = [0.0]
    for h in PANEL_HEIGHTS:
        z.append(z[-1] + h)
    z.append(THIRD_FLOOR_Z)
    return z


Z = levels()


def outer_at(z):
    """Outer crossbow distance from the axis at height z (m), piecewise linear over L0..L12."""
    for i in range(12):
        if Z[i] <= z <= Z[i + 1]:
            t = (z - Z[i]) / (Z[i + 1] - Z[i])
            return PIER[i][1] + t * (PIER[i + 1][1] - PIER[i][1])
    return PIER[12][1]


def inner_at(z):
    """Inner crossbow distance from the axis at height z (m), piecewise linear over L0..L12."""
    for i in range(12):
        if Z[i] <= z <= Z[i + 1]:
            t = (z - Z[i]) / (Z[i + 1] - Z[i])
            return PIER[i][0] + t * (PIER[i + 1][0] - PIER[i][0])
    return PIER[12][0]


def P(x, y, z):
    return Point(x=I(x * 1000), y=I(y * 1000), z=I(z * 1000))


def flat_m(face, u, z, d):
    return {"s": (u, -d, z), "n": (u, d, z), "w": (-d, u, z), "e": (d, u, z)}[face]


def face_m(face, u, z):
    return flat_m(face, u, z, outer_at(z))


def mid(a, b, t=0.5):
    return (a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2]))


def _norm_vec(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else None


def _ortho_frame(u, ref_n=None):
    """Return right-handed orthonormal (u, v, w) given unit axis u and optional reference normal."""
    rn = np.array([0.0, 0.0, 1.0]) if ref_n is None else np.asarray(ref_n, float)
    v = np.cross(rn, u)
    vn = float(np.linalg.norm(v))
    if vn < 1e-5:
        alt = np.array([1.0, 0.0, 0.0]) if abs(u[0]) < 0.85 else np.array([0.0, 1.0, 0.0])
        v = np.cross(alt, u)
        vn = float(np.linalg.norm(v))
    v /= vn
    w = np.cross(u, v)
    return v, w


_PRISM_TRIS = (
    (0, 3, 2), (0, 2, 1),  # -u start cap
    (4, 5, 6), (4, 6, 7),  # +u end cap
    (0, 1, 5), (0, 5, 4),  # -w face
    (1, 2, 6), (1, 6, 5),  # +v face
    (2, 3, 7), (2, 7, 6),  # +w face
    (3, 0, 4), (3, 4, 7),  # -v face
)


def _append_prism(verts, faces, p0, p1, w_mm, h_mm=None, ref_n=None, seen=None):
    """Append an 8-vertex, 12-triangle closed outward-wound rectangular prism between p0 and p1 (m)."""
    a = np.asarray(p0, float)
    b = np.asarray(p1, float)
    axis = b - a
    length = float(np.linalg.norm(axis))
    if length < 0.015:
        return
    if h_mm is None:
        h_mm = w_mm
    if w_mm < 12 or h_mm < 12:
        return
    u = axis / length
    # 2 mm axial inset prevents coincident vertex welding between stacked prisms in one Mesh (< TOUCH_M)
    if length > 0.08:
        a = a + u * 0.002
        b = b - u * 0.002
    v, w = _ortho_frame(u, ref_n)
    for shrink in (0, 4, 8, 12):
        cw = max(10, w_mm - shrink)
        ch = max(10, h_mm - shrink)
        dv = v * (cw / 2000.0)
        dw = w * (ch / 2000.0)
        pts = (
            a - dv - dw, a + dv - dw, a + dv + dw, a - dv + dw,
            b - dv - dw, b + dv - dw, b + dv + dw, b - dv + dw,
        )
        ipts = [(I(p[0] * 1000), I(p[1] * 1000), I(p[2] * 1000)) for p in pts]
        if seen is None or not any(pt in seen for pt in ipts):
            break
    if seen is not None:
        seen.update(ipts)
    base = len(verts)
    verts.extend(Point(x=x, y=y, z=z) for x, y, z in ipts)
    faces.extend((base + i, base + j, base + k) for i, j, k in _PRISM_TRIS)


def _append_quad_plate(verts, faces, q0, q1, q2, q3, out_n, thick_mm, seen=None):
    """Append a closed 8-vertex tapered hexahedral plate extruded inward by thick_mm from front quad."""
    nrm = _norm_vec(np.asarray(out_n, float))
    if nrm is None:
        return
    p0, p1, p2, p3 = (np.asarray(q, float) for q in (q0, q1, q2, q3))
    if float(np.dot(np.cross(p1 - p0, p2 - p0), nrm)) < 0:
        p1, p3 = p3, p1
    base_quad = (p0, p1, p2, p3)
    for shrink in (0, 3, 6, 10):
        t_m = max(0.014, (thick_mm - shrink) / 1000.0)
        back = [q - nrm * t_m for q in base_quad]
        pts = back + list(base_quad)  # 0..3 back (-nrm), 4..7 front (+nrm)
        ipts = [(I(p[0] * 1000), I(p[1] * 1000), I(p[2] * 1000)) for p in pts]
        if seen is None or not any(pt in seen for pt in ipts):
            break
    if seen is not None:
        seen.update(ipts)
    base = len(verts)
    verts.extend(Point(x=x, y=y, z=z) for x, y, z in ipts)
    faces.extend((base + i, base + j, base + k) for i, j, k in _PRISM_TRIS)


def batch_prisms_element(name, segs, plates=(), ifc="IfcMember", color=IRON):
    """Pack straight rectangular prisms and optional tapered quad plates into one watertight Mesh."""
    verts, faces = [], []
    seen = set()
    for p0, p1, w_mm, h_mm, ref_n in segs:
        _append_prism(verts, faces, p0, p1, w_mm, h_mm, ref_n, seen=seen)
    for q0, q1, q2, q3, out_n, thick_mm in plates:
        _append_quad_plate(verts, faces, q0, q1, q2, q3, out_n, thick_mm, seen=seen)
    el = Element(ifc_class=ifc, name=name)
    if verts:
        el.add(Mesh(name="body", vertices=verts, faces=faces, is_watertight=True, color=color), carve="none")
    return el


def tube_element(name, pts_m, w_mm, h_mm=None, closed=False, ifc="IfcMember", color=IRON, ref_n=None):
    """Build a single watertight swept rectangular tube along pts_m (in m) with zero CSG nodes."""
    if h_mm is None:
        h_mm = w_mm
    clean = []
    for pt in pts_m:
        arr = np.asarray(pt, float)
        if not clean or float(np.linalg.norm(arr - clean[-1])) >= 0.01:
            clean.append(arr)
    if closed and len(clean) >= 2 and float(np.linalg.norm(clean[-1] - clean[0])) < 0.015:
        clean.pop()
    el = Element(ifc_class=ifc, name=name)
    n = len(clean)
    if n < 2:
        return el
    if n == 2 and not closed:
        return batch_prisms_element(name, [(clean[0], clean[1], w_mm, h_mm, ref_n)], ifc=ifc, color=color)

    # Station tangents
    tangents = []
    for i in range(n):
        if closed:
            d0 = _norm_vec(clean[i] - clean[(i - 1) % n])
            d1 = _norm_vec(clean[(i + 1) % n] - clean[i])
        elif i == 0:
            d0 = d1 = _norm_vec(clean[1] - clean[0])
        elif i == n - 1:
            d0 = d1 = _norm_vec(clean[-1] - clean[-2])
        else:
            d0 = _norm_vec(clean[i] - clean[i - 1])
            d1 = _norm_vec(clean[i + 1] - clean[i])
        t = _norm_vec((d0 if d0 is not None else np.zeros(3)) + (d1 if d1 is not None else np.zeros(3)))
        if t is None:
            t = d1 if d1 is not None else np.array([0.0, 0.0, 1.0])
        tangents.append(t)

    # Parallel-transport / planar-locked frames so ring twist never develops
    ref_arr = None if ref_n is None else _norm_vec(np.asarray(ref_n, float))
    vs, ws = [], []
    for i, t in enumerate(tangents):
        if ref_arr is not None and abs(float(np.dot(ref_arr, t))) < 0.96:
            v, w = _ortho_frame(t, ref_arr)
        elif i == 0:
            v, w = _ortho_frame(t, ref_arr)
        else:
            v_proj = vs[-1] - float(np.dot(vs[-1], t)) * t
            vn = float(np.linalg.norm(v_proj))
            if vn > 1e-4:
                v = v_proj / vn
                w = np.cross(t, v)
            else:
                v, w = _ortho_frame(t, ref_arr)
        vs.append(v)
        ws.append(w)

    hw, hh = w_mm / 2000.0, h_mm / 2000.0
    verts, faces = [], []
    for p, v, w in zip(clean, vs, ws):
        dv, dw = v * hw, w * hh
        for corner in (p - dv - dw, p + dv - dw, p + dv + dw, p - dv + dw):
            verts.append(Point(x=I(corner[0] * 1000), y=I(corner[1] * 1000), z=I(corner[2] * 1000)))

    seg_count = n if closed else n - 1
    for i in range(seg_count):
        j = (i + 1) % n
        bi, bj = 4 * i, 4 * j
        for k in range(4):
            kn = (k + 1) % 4
            faces.append((bi + k, bi + kn, bj + kn))
            faces.append((bi + k, bj + kn, bj + k))
    if not closed:
        e = 4 * (n - 1)
        faces.extend([(0, 3, 2), (0, 2, 1), (e + 0, e + 1, e + 2), (e + 0, e + 2, e + 3)])
    el.add(Mesh(name="body", vertices=verts, faces=faces, is_watertight=True, color=color), carve="none")
    return el


def member(name, pts_m, size, thickness_mm=None, ref_n=None, ifc="IfcMember", color=IRON):
    """Single watertight bar or curved tube between points in metres."""
    return tube_element(name, pts_m, size, h_mm=thickness_mm, ifc=ifc, color=color, ref_n=ref_n)


def lattice_member_segs(a, b, depth_mm, normal, bay=LATTICE_BAY, chord_mm=CHORD, web_mm=WEB):
    """Return prism segments for an N-truss lattice girder (2 chords + trimmed web bars) in metres."""
    a, b, nrm = np.asarray(a, float), np.asarray(b, float), np.asarray(normal, float)
    axis = b - a
    length = float(np.linalg.norm(axis))
    if length < 0.08:
        return []
    perp = np.cross(nrm, axis)
    pn = float(np.linalg.norm(perp))
    if pn < 1e-6:
        return []
    perp /= pn
    off_c = perp * max(0.02, (depth_mm - chord_mm) / 2000.0)
    off_w = perp * max(0.015, (depth_mm - 2.0 * chord_mm - 8.0) / 2000.0)
    segs = [
        (a + off_c, b + off_c, chord_mm, chord_mm, nrm),
        (a - off_c, b - off_c, chord_mm, chord_mm, nrm),
    ]
    n = max(2, min(42, int(round(length / bay))))
    step = 1.0 / n
    inset = min(0.22 * step, (web_mm / 1000.0) / max(length, 0.1))
    for k in range(n + 1):
        c = a + axis * (k * step)
        segs.append((c - off_w, c + off_w, web_mm, web_mm, nrm))
        if k < n:
            c0 = a + axis * (k * step + inset)
            c1 = a + axis * ((k + 1) * step - inset)
            if k % 2 == 0:
                segs.append((c0 - off_w, c1 + off_w, web_mm, web_mm, nrm))
            else:
                segs.append((c0 + off_w, c1 - off_w, web_mm, web_mm, nrm))
    return segs


def lattice_member(name, a, b, depth_mm, normal, bay=LATTICE_BAY, chord_mm=CHORD, web_mm=WEB):
    """Zero-CSG watertight N-truss lattice girder from a to b (m)."""
    return batch_prisms_element(name, lattice_member_segs(a, b, depth_mm, normal, bay, chord_mm, web_mm))


def gusset(name, centre, normal, size=GUSSET, height_mm=None, thickness_mm=44):
    """Riveted diamond/rectangular gusset plate at an X crossing or node joint."""
    c = np.asarray(centre, float)
    n = _norm_vec(np.asarray(normal, float))
    if n is None:
        return Element(ifc_class="IfcMember", name=name)
    up = np.array([0.0, 0.0, 1.0])
    vx = np.cross(n, up)
    if float(np.linalg.norm(vx)) < 1e-4:
        vx = np.array([1.0, 0.0, 0.0])
    vx = _norm_vec(vx)
    vy = np.cross(vx, n)
    h_span = (height_mm or size) / 2000.0
    return batch_prisms_element(name, [(c - vy * h_span, c + vy * h_span, size, thickness_mm, n)], ifc="IfcMember")


def caisson_crossbow(name, pts, widths_mm, first_line, inward_dir, bay=1.05, chord_mm=185, plate_t_mm=75,
                     web_mm=65, ref_n=None, anchor_shoe=False):
    """Built-up riveted iron box caisson ('arbalétrier'): 4 heavy protruding corner angle flanges,
    3 solid riveted plate faces on exposed sides, splice collar bands, and diagonal lacing on the
    1 inward maintenance face."""
    bow = Element(ifc_class="IfcBuildingElementProxy", name=name)
    in_vec = _norm_vec(np.asarray(inward_dir, float))
    for k in range(len(pts) - 1):
        p0, p1 = np.asarray(pts[k], float), np.asarray(pts[k + 1], float)
        w0 = widths_mm[k] if isinstance(widths_mm, (list, tuple)) else widths_mm
        w1 = widths_mm[k + 1] if isinstance(widths_mm, (list, tuple)) else widths_mm
        ch_cur = max(135, int(round(chord_mm * min(1.0, 0.5 * (w0 + w1) / 760.0 + 0.08))))
        axis = p1 - p0
        length = float(np.linalg.norm(axis))
        if length < 0.05:
            continue
        u = axis / length
        vx, vy = _ortho_frame(u, ref_n)
        hw0 = max(0.06, (w0 - ch_cur * 0.75) / 2000.0)
        hw1 = max(0.06, (w1 - ch_cur * 0.75) / 2000.0)
        signs = ((-1, -1), (1, -1), (1, 1), (-1, 1))
        segs = []
        c0s, c1s = [], []
        for sx, sy in signs:
            off0 = sx * hw0 * vx + sy * hw0 * vy
            off1 = sx * hw1 * vx + sy * hw1 * vy
            a0, b1 = p0 + off0, p1 + off1
            c0s.append(a0)
            c1s.append(b1)
            segs.append((a0, b1, ch_cur, ch_cur, vx))

        face_normals = []
        for fi in range(4):
            i0, i1 = fi, (fi + 1) % 4
            fn_dir = _norm_vec(np.cross(c0s[i1] - c0s[i0], u))
            face_normals.append(fn_dir if fn_dir is not None else vx)
        # Choose the 1 inward-most box face for maintenance lacing; other 3 are solid riveted plates
        open_face = int(np.argmax([float(np.dot(fn, in_vec)) for fn in face_normals])) if in_vec is not None else 0

        lacing_scale0 = max(0.4, (hw0 - ch_cur / 2000.0) / hw0)
        lacing_scale1 = max(0.4, (hw1 - ch_cur / 2000.0) / hw1)
        nb = max(3, min(14, int(round(length / bay))))
        plate_w = max(90, int(round(0.5 * (w0 + w1) - ch_cur * 0.65)))
        plate_inset0 = hw0 * 0.90
        plate_inset1 = hw1 * 0.90

        for fi in range(4):
            i0, i1 = fi, (fi + 1) % 4
            fn_dir = face_normals[fi]
            s_i0, s_i1 = signs[i0], signs[i1]
            # Face midpoint direction vector in (vx, vy) plane
            edge_mid_dir0 = 0.5 * ((s_i0[0] + s_i1[0]) * vx + (s_i0[1] + s_i1[1]) * vy)
            m0 = p0 + edge_mid_dir0 * plate_inset0
            m1 = p1 + edge_mid_dir0 * plate_inset1
            if fi != open_face:
                # Continuous riveted caisson plate wall recessed slightly inside protruding corner angles
                segs.append((m0, m1, plate_w, plate_t_mm, fn_dir))
                # Riveted splice collar straps at panel ends & mid-bay splice
                for t_band in (0.04, 0.50, 0.96):
                    band_half = min(0.24, 0.03 * length)
                    pm = m0 + (m1 - m0) * t_band
                    u_pl = _norm_vec(m1 - m0)
                    if u_pl is not None:
                        segs.append((pm - u_pl * band_half, pm + u_pl * band_half,
                                     plate_w + 40, plate_t_mm + 44, fn_dir))
            else:
                # Open inward maintenance face: end batten plates + diagonal zigzag lacing
                for t_end, lsc, hw in ((0.03, lacing_scale0, hw0), (0.97, lacing_scale1, hw1)):
                    pc = p0 + axis * t_end
                    q0 = pc + (s_i0[0] * vx + s_i0[1] * vy) * (hw * lsc)
                    q1 = pc + (s_i1[0] * vx + s_i1[1] * vy) * (hw * lsc)
                    segs.append((q0, q1, web_mm + 24, web_mm, fn_dir))
                for j in range(nb):
                    t0, t1 = (j + 0.04) / nb, (j + 0.96) / nb
                    hw_a, hw_b = hw0 + (hw1 - hw0) * t0, hw0 + (hw1 - hw0) * t1
                    la = hw_a * (lacing_scale0 + (lacing_scale1 - lacing_scale0) * t0)
                    lb = hw_b * (lacing_scale0 + (lacing_scale1 - lacing_scale0) * t1)
                    pa_base, pb_base = p0 + axis * t0, p0 + axis * t1
                    vi_a = pa_base + (s_i0[0] * vx + s_i0[1] * vy) * la
                    vj_a = pa_base + (s_i1[0] * vx + s_i1[1] * vy) * la
                    vi_b = pb_base + (s_i0[0] * vx + s_i0[1] * vy) * lb
                    vj_b = pb_base + (s_i1[0] * vx + s_i1[1] * vy) * lb
                    segs.append((vi_a, vj_b, web_mm, web_mm, fn_dir) if (j + fi) % 2 == 0
                                else (vj_a, vi_b, web_mm, web_mm, fn_dir))
        if anchor_shoe and k == 0:
            segs.append(((p0[0], p0[1], -0.45), (p0[0], p0[1], 0.20), w0 + 220, w0 + 220, (1, 0, 0)))
        bow.add(batch_prisms_element(f"seg_{first_line + k:02d}", segs), carve="none")
    return bow


def bow_points(sx, sy, which, top):
    """Crossbow axis points from L0 up to `top` for the pier in quadrant (sx, sy)."""
    pts = []
    for i in range(0, top + 1):
        inner, outer = PIER[i]
        ux = inner if which in ("a", "b") else outer
        uy = inner if which in ("a", "d") else outer
        pts.append((sx * ux, sy * uy, Z[i]))
    return pts


def shaft_points(kind, sx, sy, start, end):
    """Shaft crossbows above L12: 'corner' or converging 'midx'/'midy'."""
    pts = []
    for i in range(start, end + 1):
        t = SHAFT_HALF[i]
        m = MID_HALF_GAP.get(i, 0.0)
        if kind == "corner":
            pts.append((sx * t, sy * t, Z[i]))
        elif kind == "midx":
            pts.append((sx * m, sy * t, Z[i]))
        else:
            pts.append((sx * t, sy * m, Z[i]))
    return pts


def lattice_girder(name, face, z0, z1, half_span, bay=3.8825, chord=500, web=240):
    """Zero-CSG open-lattice horizontal spandrel girder in a face plane between z0 and z1 (m)."""
    nrm = FACE_NORMALS[face]
    zb, zt = z0 + chord / 2000.0, z1 - chord / 2000.0
    hb, ht = half_span(zb), half_span(zt)
    segs = [
        (face_m(face, -hb, zb), face_m(face, hb, zb), chord, chord, nrm),
        (face_m(face, -ht, zt), face_m(face, ht, zt), chord, chord, nrm),
    ]
    n = max(2, int(round(2.0 * min(hb, ht) / bay)))
    us_b = [-hb + 2.0 * hb * k / n for k in range(n + 1)]
    us_t = [-ht + 2.0 * ht * k / n for k in range(n + 1)]
    dz = chord / 2000.0
    for k in range(n + 1):
        pb = face_m(face, us_b[k], z0 + dz + 0.02)
        pt = face_m(face, us_t[k], z1 - dz - 0.02)
        segs.append((pb, pt, web, web, nrm))
        if k < n:
            pb1 = face_m(face, us_b[k + 1], z0 + dz + 0.02)
            pt1 = face_m(face, us_t[k + 1], z1 - dz - 0.02)
            segs.append((pb, pt1, web, web, nrm))
            segs.append((pt, pb1, web, web, nrm))
    return batch_prisms_element(name, segs, ifc="IfcBeam")


# Pier panel bracing by panel (PL. II/III): 0 base strut zone; 1-4 "union jack"; 5 girder grid; 6-11 X + mid-strut.
PIER_PANEL_STYLE = {0: "x", 1: "jack", 2: "jack", 3: "jack", 4: "jack", 5: "grid",
                    6: "strut", 7: "strut", 8: "strut", 9: "strut", 10: "strut", 11: "strut"}


def _line_profile(line_idx):
    """Return (brace_mm, bar_mm, chord_mm, web_mm, bay_m, gusset_mm) scaled naturally by elevation."""
    if line_idx < 12:
        return BRACE, BAR, CHORD, WEB, LATTICE_BAY, (1500 if line_idx <= 4 else 1150)
    if line_idx < 18:
        return 560, 500, 110, 55, 0.80, 1100
    if line_idx < 24:
        return 500, 450, 100, 50, 0.78, 950
    return 440, 400, 95, 48, 0.72, 820


def brace_face(container, tag, left, right, lines, styles=None, lattice=True, gussets=True):
    """Braced panels between left and right crossbow polylines: horizontal crossbars, N-truss lattice
    diagonals, mid-struts, Union-Jack midbars, 2x2 grid infill, and crossing gusset plates."""
    for k, ln in enumerate(lines):
        a, b = left[k], right[k]
        if k + 1 < len(lines):
            normal = np.cross(np.subtract(b, a), np.subtract(left[k + 1], a))
        else:
            normal = np.cross(np.subtract(b, a), np.subtract(a, left[k - 1]))
        brace_mm, bar_mm, ch_mm, wb_mm, bay_m, gus_mm = _line_profile(ln)

        def add_bar(name, p, q, depth):
            if lattice and float(np.linalg.norm(np.subtract(q, p))) >= 1.1:
                container.add(lattice_member(name, p, q, depth, normal, bay=bay_m, chord_mm=ch_mm, web_mm=wb_mm),
                              carve="none")
            else:
                container.add(member(name, [p, q], depth, ref_n=normal), carve="none")

        add_bar(f"{tag}_bar_{ln:02d}", a, b, bar_mm)
        if k + 1 < len(lines):
            a2, b2 = left[k + 1], right[k + 1]
            style = (styles or {}).get(ln, "x")
            add_bar(f"{tag}_x1_{ln:02d}", a, b2, brace_mm)
            add_bar(f"{tag}_x2_{ln:02d}", b, a2, brace_mm)
            if style == "jack":
                add_bar(f"{tag}_midbar_{ln:02d}", mid(a, a2), mid(b, b2), bar_mm)
            if style in ("jack", "strut") or (12 <= ln <= 14 and "lo_c" not in tag):
                add_bar(f"{tag}_midstrut_{ln:02d}", mid(a, b), mid(a2, b2), int(brace_mm * 0.9))
            if gussets and style != "grid":
                centre = mid(mid(a, b2), mid(b, a2))
                container.add(gusset(f"{tag}_gusset_{ln:02d}", centre, normal, size=gus_mm), carve="none")
                if ln <= 11:  # riveted corner node gusset plates uniting panel diagonals onto box caisson
                    nw = max(780, int(round(gus_mm * 0.78)))
                    nh = max(560, int(round(nw * 0.65)))
                    container.add(gusset(f"{tag}_ngus_l_{ln:02d}", mid(a, centre, 0.14), normal,
                                         size=nw, height_mm=nh, thickness_mm=56), carve="none")
                    container.add(gusset(f"{tag}_ngus_r_{ln:02d}", mid(b, centre, 0.14), normal,
                                         size=nw, height_mm=nh, thickness_mm=56), carve="none")
            if style == "grid":
                segs = []
                for i in range(2):
                    for j in range(2):
                        q00 = mid(mid(a, b, i / 2), mid(a2, b2, i / 2), j / 2)
                        q11 = mid(mid(a, b, (i + 1) / 2), mid(a2, b2, (i + 1) / 2), (j + 1) / 2)
                        q01 = mid(mid(a, b, i / 2), mid(a2, b2, i / 2), (j + 1) / 2)
                        q10 = mid(mid(a, b, (i + 1) / 2), mid(a2, b2, (i + 1) / 2), j / 2)
                        segs.append((q00, q11, bar_mm, bar_mm, normal))
                        segs.append((q01, q10, bar_mm, bar_mm, normal))
                container.add(batch_prisms_element(f"{tag}_grid_{ln:02d}", segs), carve="none")


def build_pier(name, sx, sy):
    """One of the 4 inclined piers (L0..L12): 4 riveted box-caisson crossbows, lattice panel faces,
    internal horizontal diaphragm X-frames, and inclined lift/stairway core trusses."""
    pier = Element(ifc_class="IfcBuildingElementProxy", name=name)
    bows = {}
    bow_widths = [800 - 8 * k for k in range(13)]  # 800 mm at L0 tapering to 704 mm at L12
    rad_ref = (sx, sy, 0.0)
    inward_map = {
        "a": (sx, sy, 0.0),    # inner-inner: pier core lies toward +sx, +sy
        "b": (sx, -sy, 0.0),   # inner x / outer y
        "c": (-sx, -sy, 0.0),  # outer-outer: pier core lies inward (-sx, -sy)
        "d": (-sx, sy, 0.0),   # outer x / inner y
    }
    for w in "abcd":
        bows[w] = bow_points(sx, sy, w, 12)
        pier.add(caisson_crossbow(f"bow_{w}", bows[w], bow_widths, 0, inward_map[w], bay=1.0,
                                  chord_mm=190, plate_t_mm=78, web_mm=65,
                                  ref_n=rad_ref, anchor_shoe=True), carve="none")
    lines = list(range(0, 13))
    for tag, l, r in (("face_ix", "a", "b"), ("face_ox", "d", "c"), ("face_iy", "a", "d"), ("face_oy", "b", "c")):
        f = Element(ifc_class="IfcBuildingElementProxy", name=tag)
        brace_face(f, tag, bows[l], bows[r], lines, styles=PIER_PANEL_STYLE, lattice=True, gussets=True)
        pier.add(f, carve="none")

    # Internal horizontal diaphragm X-braces at every panel line L1..L11 + central lift/stairwell lattice core
    diaph_segs = []
    up_ref = (0.0, 0.0, 1.0)
    diag_n1 = (sx, -sy, 0.0)
    diag_n2 = (sx, sy, 0.0)
    lift_corners = [[] for _ in range(4)]
    for k in range(13):
        pa, pb, pc, pd = bows["a"][k], bows["b"][k], bows["c"][k], bows["d"][k]
        ctr = mid(pa, pc)
        half_core = 1.9 - 0.075 * k  # 1.9 m at L0 tapering to 1.0 m at L12 inside pier interior
        for ci, (ox, oy) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
            lift_corners[ci].append((ctr[0] + ox * half_core, ctr[1] + oy * half_core, ctr[2]))
        if 1 <= k <= 11:
            diaph_segs.extend(lattice_member_segs(pa, pc, 460, up_ref, bay=1.1, chord_mm=100, web_mm=52))
            diaph_segs.extend(lattice_member_segs(pb, pd, 460, up_ref, bay=1.1, chord_mm=100, web_mm=52))
            # Internal horizontal perimeter ring framing the lift shaft at L1..L11
            lc = [lift_corners[ci][-1] for ci in range(4)]
            for ci in range(4):
                diaph_segs.append((lc[ci], lc[(ci + 1) % 4], 240, 200, up_ref))
            # Tie lift shaft ring out to pier mid-faces
            diaph_segs.append((mid(lc[0], lc[1]), mid(pa, pd), 220, 180, diag_n2))
            diaph_segs.append((mid(lc[2], lc[3]), mid(pb, pc), 220, 180, diag_n2))
            diaph_segs.append((mid(lc[0], lc[3]), mid(pa, pb), 220, 180, diag_n1))
            diaph_segs.append((mid(lc[1], lc[2]), mid(pd, pc), 220, 180, diag_n1))
    pier.add(batch_prisms_element("internal_diaphragms", diaph_segs), carve="none")

    # Internal lift & stair core inclined truss (runs L0..L11 inside pier core)
    core_segs = []
    for ci in range(4):
        pts = lift_corners[ci]
        for k in range(len(pts) - 1):
            core_segs.append((pts[k], pts[k + 1], 240, 240, rad_ref))
    for ci in range(4):
        c_next = (ci + 1) % 4
        fn = (1, 0, 0) if ci in (1, 3) else (0, 1, 0)
        for k in range(12):
            p0, q0 = lift_corners[ci][k], lift_corners[c_next][k]
            p1, q1 = lift_corners[ci][k + 1], lift_corners[c_next][k + 1]
            core_segs.append((p0, q1, 135, 135, fn))
            core_segs.append((q0, p1, 135, 135, fn))
            if k <= 4:  # discrete lower pier stair stringer mid-landings
                core_segs.append((mid(p0, p1), mid(q0, q1), 160, 140, fn))
    pier.add(batch_prisms_element("internal_lift_core", core_segs), carve="none")
    return pier


def _build_panel_29_and_corbels(shaft):
    """Panel 29 (Z[28]=262.24 to Z[29]=268.07 and up to THIRD_GIRDER_BOTTOM=271.37 m) has a dense
    4-bay x 3-tier lattice grid per face (PL. VII / p32_f0), unlike lower shaft X panels."""
    # Crossbow polylines cover L18..L30 above; Panel 29 infill runs L28 -> THIRD_GIRDER_BOTTOM (271.37 m)
    z_tiers = [Z[28], (Z[28] + Z[29]) / 2.0, Z[29], THIRD_GIRDER_BOTTOM]
    for face in FACES:
        nrm = FACE_NORMALS[face]
        segs = []
        g = Element(ifc_class="IfcBuildingElementProxy", name=f"panel29_{face}")
        for ti in range(len(z_tiers) - 1):
            za, zb = z_tiers[ti], z_tiers[ti + 1]
            # Shaft half-width linearly interpolates 5.25579 at L28 -> 5.0 at L29 -> 5.0 above
            ha = SHAFT_HALF[28] + (SHAFT_HALF[29] - SHAFT_HALF[28]) * min(1.0, (za - Z[28]) / (Z[29] - Z[28]))
            hb = SHAFT_HALF[28] + (SHAFT_HALF[29] - SHAFT_HALF[28]) * min(1.0, (zb - Z[28]) / (Z[29] - Z[28]))
            us_a = [-ha + 2.0 * ha * j / 4 for j in range(5)]
            us_b = [-hb + 2.0 * hb * j / 4 for j in range(5)]
            # Horizontal chord at tier top
            segs.append((flat_m(face, -hb, zb, hb), flat_m(face, hb, zb, hb), 320, 260, nrm))
            for j in range(4):
                p00 = flat_m(face, us_a[j], za, ha)
                p10 = flat_m(face, us_a[j + 1], za, ha)
                p01 = flat_m(face, us_b[j], zb, hb)
                p11 = flat_m(face, us_b[j + 1], zb, hb)
                if j in (1, 3):  # intermediate vertical post at +-2.5 m (2.500 m bays on p32_f0)
                    segs.append((p00, p01, 220, 220, nrm))
                segs.append((p00, p11, 220, 180, nrm))
                segs.append((p10, p01, 220, 180, nrm))
                if ti >= 1:
                    g.add(gusset(f"p29_gus_{face}_{ti}_{j}", mid(mid(p00, p11), mid(p10, p01)), nrm, size=540),
                          carve="none")
        # Horizontal tie at L28
        h28 = SHAFT_HALF[28]
        segs.append((flat_m(face, -h28, Z[28], h28), flat_m(face, h28, Z[28], h28), 380, 340, nrm))
        g.add(batch_prisms_element("grid", segs), carve="none")
        shaft.add(g, carve="none")


def build_shaft():
    """Upper shaft L12..L30 (113.23..273.88 m): 4-chord laced crossbows, full open-lattice N-truss faces,
    crossing gussets, internal diaphragms, central lift shaft tower, and Panel 29 dense grid."""
    shaft = Element(ifc_class="IfcBuildingElementProxy", name="shaft")
    corner_w = [700 - 11 * k for k in range(19)]  # L12 (700) -> L30 (502)
    mid_pair_w = [680 - 25 * k for k in range(7)]  # L12 (680) -> L18 (530)
    mid_merged_w = [560 - 6 * k for k in range(13)]  # L18 (560) -> L30 (488)
    corners = {}
    for sx, sy, q in ((1, 1, "ne"), (-1, 1, "nw"), (-1, -1, "sw"), (1, -1, "se")):
        corners[q] = shaft_points("corner", sx, sy, 12, 30)
        shaft.add(caisson_crossbow(f"bow_corner_{q}", corners[q], corner_w, 12, (-sx, -sy, 0.0),
                                   bay=0.95, chord_mm=160, plate_t_mm=60, web_mm=58,
                                   ref_n=(sx, sy, 0.0)), carve="none")

    mids = {}
    for face, kind, sx, sy in (("n", "midx", None, 1), ("s", "midx", None, -1),
                                ("e", "midy", 1, None), ("w", "midy", -1, None)):
        nrm = FACE_NORMALS[face]
        in_dir = (-nrm[0], -nrm[1], -nrm[2])
        pair = []
        for side in (-1, 1):
            pts = shaft_points(kind, side if kind == "midx" else sx, sy if kind == "midx" else side, 12, 18)
            pair.append(pts)
            shaft.add(caisson_crossbow(f"bow_mid_{face}_{'l' if side < 0 else 'r'}", pts, mid_pair_w, 12,
                                       in_dir, bay=0.95, chord_mm=150, plate_t_mm=56, web_mm=55,
                                       ref_n=nrm), carve="none")
        if kind == "midx":
            merged = [(0.0, sy * SHAFT_HALF[i], Z[i]) for i in range(18, 31)]
        else:
            merged = [(sx * SHAFT_HALF[i], 0.0, Z[i]) for i in range(18, 31)]
        shaft.add(caisson_crossbow(f"bow_mid_{face}", merged, mid_merged_w, 18, in_dir,
                                   bay=0.90, chord_mm=145, plate_t_mm=52, web_mm=52, ref_n=nrm), carve="none")
        mids[face] = (pair, merged)

    # Full open-lattice face bracing: L12..L18 (3 bays) and L18..L28 (2 bays)
    faces = {"n": ("nw", "ne"), "s": ("sw", "se"), "e": ("se", "ne"), "w": ("sw", "nw")}
    for face, (lq, rq) in faces.items():
        f = Element(ifc_class="IfcBuildingElementProxy", name=f"face_{face}")
        pair, merged = mids[face]
        # L18..L28: stop at line 28 (Z=262.24); Panel 29 (262.24..271.37) is built by _build_panel_29_and_corbels
        lines_hi = list(range(18, 29))
        brace_face(f, f"{face}_l", corners[lq][18 - 12:29 - 12], merged[:29 - 18], lines_hi, lattice=True, gussets=True)
        brace_face(f, f"{face}_r", merged[:29 - 18], corners[rq][18 - 12:29 - 12], lines_hi, lattice=True, gussets=True)
        lines_lo = list(range(12, 19))
        brace_face(f, f"{face}_lo_l", corners[lq][:7], pair[0], lines_lo, lattice=True, gussets=True)
        brace_face(f, f"{face}_lo_r", pair[1], corners[rq][:7], lines_lo, lattice=True, gussets=True)
        brace_face(f, f"{face}_lo_c", pair[0][:-1], pair[1][:-1], lines_lo[:-1], lattice=True, gussets=True)
        # V-junction horizontal collar tying the converging pair just above L17 into L18
        v_ctr = mid(pair[0][-2], pair[1][-2])
        f.add(gusset(f"{face}_merge_gus", mid(v_ctr, merged[0]), FACE_NORMALS[face], size=950), carve="none")
        shaft.add(f, carve="none")

    _build_panel_29_and_corbels(shaft)

    # Internal horizontal shaft diaphragms at every panel line L13..L29 + central lift shaft tower
    diaph_segs = []
    up_ref = (0.0, 0.0, 1.0)
    core_pts = []
    for k in range(12, 30):
        h = SHAFT_HALF[k]
        z = Z[k]
        cw = max(1.1, min(2.4, h * 0.20))  # central lift shaft core inside shaft
        core_pts.append((cw, z))
        if k >= 13:
            # Diagonal & orthogonal interior tie beams connecting mid-sides and core
            diaph_segs.append(((0.0, -h, z), (0.0, h, z), 260, 220, up_ref))
            diaph_segs.append(((-h, 0.0, z), (h, 0.0, z), 260, 220, up_ref))
            diaph_segs.append(((-h, -h, z), (h, h, z), 220, 200, up_ref))
            diaph_segs.append(((-h, h, z), (h, -h, z), 220, 200, up_ref))
    shaft.add(batch_prisms_element("shaft_diaphragms", diaph_segs), carve="none")

    core_segs = []
    signs = ((1, 1), (-1, 1), (-1, -1), (1, -1))
    for idx in range(len(core_pts) - 1):
        cw0, z0 = core_pts[idx]
        cw1, z1 = core_pts[idx + 1]
        for ci, (sx, sy) in enumerate(signs):
            nx, ny = signs[(ci + 1) % 4]
            p0, p1 = (sx * cw0, sy * cw0, z0), (sx * cw1, sy * cw1, z1)
            q0, q1 = (nx * cw0, ny * cw0, z0), (nx * cw1, ny * cw1, z1)
            fn = (1, 0, 0) if ci in (1, 3) else (0, 1, 0)
            core_segs.append((p0, p1, 200, 200, (sx, sy, 0)))
            core_segs.append((p0, q1, 110, 110, fn))
            core_segs.append((q0, p1, 110, 110, fn))
            core_segs.append((p1, q1, 140, 140, up_ref))
    shaft.add(batch_prisms_element("shaft_lift_tower", core_segs), carve="none")
    return shaft


def _add_arch_and_first_floor(floors):
    """Decorative arches (PL. III), 1st-floor girders, curved gallery corbels, balustrade & recessed pavilions."""
    for face in FACES:
        floors.add(lattice_girder(f"first_girder_{face}", face, Z[5], Z[6], lambda z: FIRST_FLOOR_HALF), carve="none")
        floors.add(lattice_girder(f"arc_beam_{face}", face, ARC_BEAM_BOTTOM, Z[5], lambda z: inner_at(z)), carve="none")

    for face in FACES:
        nrm = FACE_NORMALS[face]
        arch = Element(ifc_class="IfcMember", name=f"arch_{face}")
        intr_m, extr_m = [], []
        radial_pairs = []
        u = -ARCH_FOOT
        while u <= ARCH_FOOT + 1e-9:
            z, (cu, cz_) = arch_intrados(u)
            if z >= 0:
                pi = face_m(face, u, z)
                intr_m.append(pi)
                d = math.hypot(u - cu, z - cz_)
                ue, ze = u + (u - cu) / d * ARCH_BAND, z + (z - cz_) / d * ARCH_BAND
                if abs(ue) <= inner_at(ze) and ze < ARC_BEAM_BOTTOM:
                    pe = face_m(face, ue, ze)
                    extr_m.append(pe)
                    radial_pairs.append((pi, pe, u))
            u += 0.55
        foot = lambda sgn: [face_m(face, sgn * ARCH_TANGENT_U, ARCH_SIDE_Z),  # noqa: E731
                            face_m(face, sgn * ARCH_TANGENT_U, ARCH_COLLAR_Z)]
        intr_full = foot(-1)[::-1] + intr_m + foot(1)
        arch.add(tube_element("intrados", intr_full, 420, 360, ref_n=nrm), carve="none")
        arch.add(tube_element("extrados", extr_m, 420, 360, ref_n=nrm), carve="none")
        for sgn, side in ((-1, "l"), (1, "r")):
            arch.add(member(f"foot_{side}", [face_m(face, sgn * ARCH_SHAFT_U, ARCH_COLLAR_Z),
                                             face_m(face, sgn * ARCH_SHAFT_U, 5.8)], ARCH_SHAFT_W, ref_n=nrm),
                     carve="none")
        # Open X-laced web bays between intrados and extrados + spandrel vertical posts
        web_segs = []
        stride = 2  # dense decorative arch band rosettes (~1.1 m bays)
        samples = radial_pairs[::stride]
        for k in range(len(samples)):
            pi, pe, _ = samples[k]
            web_segs.append((pi, pe, 185, 220, nrm))
            if k + 1 < len(samples):
                pi2, pe2, _ = samples[k + 1]
                web_segs.append((pi, pe2, 145, 145, nrm))
                web_segs.append((pe, pi2, 145, 145, nrm))
        n_sp = int(round(2 * inner_at(ARC_BEAM_BOTTOM) / 3.8825))
        sp_tops, sp_bots = [], []
        for j in range(1, n_sp):
            u_j = -inner_at(ARC_BEAM_BOTTOM) + 2 * inner_at(ARC_BEAM_BOTTOM) * j / n_sp
            z, (cu, cz_) = arch_intrados(u_j)
            d = math.hypot(u_j - cu, z - cz_)
            zt = z + (z - cz_) / d * ARCH_BAND
            if zt < ARC_BEAM_BOTTOM - 0.3:
                pb, pt = face_m(face, u_j, zt), face_m(face, u_j, ARC_BEAM_BOTTOM)
                web_segs.append((pb, pt, 280, 260, nrm))
                sp_bots.append(pb)
                sp_tops.append(pt)
                if len(sp_bots) >= 2 and abs(u_j) > 9.5:
                    web_segs.append((sp_bots[-2], pt, 180, 160, nrm))
                    web_segs.append((sp_tops[-2], pb, 180, 160, nrm))
                if len(sp_tops) >= 2:  # arched spandrel top header uniting vertical mullions (photo)
                    web_segs.append((sp_tops[-2], pt, 220, 220, nrm))
        arch.add(batch_prisms_element("arch_lacing", web_segs), carve="none")
        d = outer_at(ARCH_COLLAR_Z)
        for sgn, side in ((-1, "l"), (1, "r")):
            ped = Element(ifc_class="IfcColumn", name=f"pedestal_{side}")
            for part, z0, z1, w in PEDESTAL:
                h = w / 2
                a = flat_m(face, sgn * ARCH_SHAFT_U - h, z0, d - h)
                b = flat_m(face, sgn * ARCH_SHAFT_U + h, z1, d + h)
                ped.add(Element(ifc_class="IfcColumn", name=part).add(Box(
                    start=Point(x=I(min(a[0], b[0]) * 1000), y=I(min(a[1], b[1]) * 1000), z=I(z0 * 1000)),
                    end=Point(x=I(max(a[0], b[0]) * 1000), y=I(max(a[1], b[1]) * 1000), z=I(z1 * 1000)),
                    color=STONE)), carve="none")
            arch.add(ped, carve="none")
        floors.add(arch, carve="none")

    o, i = FIRST_FLOOR_HALF, PIER[6][0]
    for name, (x0, y0, x1, y1) in {"deck1_s": (-o, -o, o, -i), "deck1_n": (-o, i, o, o),
                                   "deck1_w": (-o, -i, -i, i), "deck1_e": (i, -i, o, i)}.items():
        floors.add(Element(ifc_class="IfcSlab", name=name).add(
            Box(start=P(x0, y0, Z[6] - 0.3), end=P(x1, y1, Z[6]), color=IRON)), carve="none")

    for face in FACES:
        nrm = FACE_NORMALS[face]
        band = Element(ifc_class="IfcBuildingElementProxy", name=f"first_band_{face}")
        n = int(round(2 * o / 3.8825))
        us = [-o + 2 * o * k / n for k in range(n + 1)]
        web_corbels = []
        for k in range(n):
            u = (us[k] + us[k + 1]) / 2
            z0 = Z[6] - CORBEL_DROP
            d0, d1 = outer_at(z0), o
            pts = [flat_m(face, u, z0 + CORBEL_DROP * (1 - math.cos(t)), d0 + (d1 - d0) * math.sin(t))
                   for t in np.linspace(0, math.pi / 2, 9)]
            band.add(tube_element(f"corbel_{k:02d}", pts, 360, ref_n=nrm), carve="none")
            # Solid plate web infill filling the haunch pocket behind each curved bracket flange
            for p_curve in pts[2:-1:2]:
                d_cur = abs(p_curve[1]) if face in ("s", "n") else abs(p_curve[0])
                p_top = flat_m(face, u, Z[6] - 0.35, d_cur)
                web_corbels.append((p_curve, p_top, 260, 220, (1.0, 0.0, 0.0) if face in ("s", "n") else (0.0, 1.0, 0.0)))
        band.add(batch_prisms_element("corbel_webs", web_corbels), carve="none")
        # Solid riveted frieze plate carrying the engraved scientists' names band + pilasters
        frieze_segs = [
            (flat_m(face, -o, Z[6] - 0.65, o - 0.14), flat_m(face, o, Z[6] - 0.65, o - 0.14), 1060, 260, nrm),
            (flat_m(face, -o, Z[6] - 1.18, o - 0.08), flat_m(face, o, Z[6] - 1.18, o - 0.08), 180, 340, nrm),
        ]
        for u in us:
            frieze_segs.append((flat_m(face, u, Z[6] - 1.15, o - 0.04), flat_m(face, u, Z[6] - 0.05, o - 0.04),
                                220, 320, nrm))
        band.add(batch_prisms_element("frieze_band", frieze_segs), carve="none")
        rail_segs = [
            (flat_m(face, -o, Z[6] + STANCHION_H, o), flat_m(face, o, Z[6] + STANCHION_H, o), 160, 160, nrm),
            (flat_m(face, -o, Z[6] + 0.95, o), flat_m(face, o, Z[6] + 0.95, o), 110, 110, nrm),
            (flat_m(face, -o, Z[6] + 0.15, o), flat_m(face, o, Z[6] + 0.15, o), 220, 180, nrm),
        ]
        for k, u in enumerate(us):
            rail_segs.append((flat_m(face, u, Z[6], o), flat_m(face, u, Z[6] + STANCHION_H, o), 150, 150, nrm))
            if k < n:
                u0, u1 = us[k], us[k + 1]
                for frac in (0.25, 0.5, 0.75):
                    uf = u0 + (u1 - u0) * frac
                    rail_segs.append((flat_m(face, uf, Z[6] + 0.15, o), flat_m(face, uf, Z[6] + STANCHION_H, o), 75, 75, nrm))
        band.add(batch_prisms_element("balustrade", rail_segs), carve="none")
        # Recessed 1st-floor mid-side pavilion enclosure frame (behind gallery, inset clear of outer promenade)
        d_win = o - 4.2
        pav_segs, win_segs = [], []
        win_w = 13.5
        pav_segs.append((flat_m(face, -win_w, Z[6], d_win), flat_m(face, win_w, Z[6], d_win), 240, 280, nrm))
        pav_segs.append((flat_m(face, -win_w, Z[6] + 3.8, d_win), flat_m(face, win_w, Z[6] + 3.8, d_win), 240, 280, nrm))
        for j in range(10):
            uw = -win_w + 2 * win_w * j / 9
            pav_segs.append((flat_m(face, uw, Z[6], d_win), flat_m(face, uw, Z[6] + 3.8, d_win), 180, 180, nrm))
            if j < 9:
                uwn = -win_w + 2 * win_w * (j + 1) / 9
                um = 0.5 * (uw + uwn)
                win_segs.append((flat_m(face, um, Z[6] + 0.5, d_win + 0.05),
                                 flat_m(face, um, Z[6] + 3.6, d_win + 0.05),
                                 I((uwn - uw) * 900), 60, nrm))
        band.add(batch_prisms_element("pavilion_frame", pav_segs), carve="none")
        band.add(batch_prisms_element("pavilion_glazing", win_segs, ifc="IfcWindow", color=GLASS), carve="none")
        floors.add(band, carve="none")


def _add_second_floor(floors):
    """2nd floor bands (L10, L11..L12), dual open-lattice mid_cross bays, curved gallery corbels & rail."""
    for face in FACES:
        floors.add(lattice_girder(f"band_10_{face}", face, Z[10], Z[10] + 3.6,
                                  lambda z: outer_at(z), bay=1.50, chord=450, web=210), carve="none")
        floors.add(lattice_girder(f"band_11_{face}", face, Z[11], Z[12],
                                  lambda z: outer_at(z), bay=1.65, chord=460, web=220), carve="none")

    # Open gallery tier L10+3.6..L11 between inner piers: 2 symmetric laced X bays side by side
    for face in FACES:
        nrm = FACE_NORMALS[face]
        xb = Element(ifc_class="IfcBuildingElementProxy", name=f"mid_cross_{face}")
        z0, z1 = Z[10] + 3.6, Z[11]
        a0, a1 = face_m(face, -inner_at(z0), z0), face_m(face, inner_at(z0), z0)
        b0, b1 = face_m(face, -inner_at(z1), z1), face_m(face, inner_at(z1), z1)
        cm0, cm1 = mid(a0, a1), mid(b0, b1)
        xb.add(lattice_member("left_d1", a0, cm1, 520, nrm, bay=0.75, chord_mm=105, web_mm=52), carve="none")
        xb.add(lattice_member("left_d2", cm0, b0, 520, nrm, bay=0.75, chord_mm=105, web_mm=52), carve="none")
        xb.add(lattice_member("right_d1", cm0, b1, 520, nrm, bay=0.75, chord_mm=105, web_mm=52), carve="none")
        xb.add(lattice_member("right_d2", a1, cm1, 520, nrm, bay=0.75, chord_mm=105, web_mm=52), carve="none")
        xb.add(lattice_member("center_post", cm0, cm1, 520, nrm, bay=0.75, chord_mm=105, web_mm=52), carve="none")
        xb.add(lattice_member("top_tie", b0, b1, 450, nrm, bay=0.80, chord_mm=100, web_mm=50), carve="none")
        xb.add(gusset("gus_l", mid(mid(a0, cm1), mid(cm0, b0)), nrm, size=950), carve="none")
        xb.add(gusset("gus_r", mid(mid(cm0, b1), mid(a1, cm1)), nrm, size=950), carve="none")
        floors.add(xb, carve="none")

    s2 = SECOND_FLOOR_HALF  # 18.84 m
    floors.add(Element(ifc_class="IfcSlab", name="deck2").add(
        Box(start=P(-s2, -s2, Z[12] - 0.3), end=P(s2, s2, Z[12]), color=IRON)), carve="none")

    for face in FACES:
        nrm = FACE_NORMALS[face]
        band2 = Element(ifc_class="IfcBuildingElementProxy", name=f"second_band_{face}")
        n = 12
        us = [-s2 + 2 * s2 * k / n for k in range(n + 1)]
        for k in range(n):
            uc = 0.5 * (us[k] + us[k + 1])
            z0 = Z[12] - 2.35
            d0 = outer_at(z0)
            pts = [flat_m(face, uc, z0 + 2.05 * (1 - math.cos(t)), d0 + (s2 - d0) * math.sin(t))
                   for t in np.linspace(0, math.pi / 2, 8)]
            band2.add(tube_element(f"corbel2_{k:02d}", pts, 300, ref_n=nrm), carve="none")
        rail_segs = [
            (flat_m(face, -s2, Z[12] + 1.55, s2), flat_m(face, s2, Z[12] + 1.55, s2), 140, 140, nrm),
            (flat_m(face, -s2, Z[12] + 0.80, s2), flat_m(face, s2, Z[12] + 0.80, s2), 100, 100, nrm),
            (flat_m(face, -s2, Z[12] - 0.35, s2), flat_m(face, s2, Z[12] - 0.35, s2), 260, 480, nrm),
        ]
        for k, u in enumerate(us):
            rail_segs.append((flat_m(face, u, Z[12] - 0.1, s2), flat_m(face, u, Z[12] + 1.55, s2), 130, 130, nrm))
            if k < n:
                u0, u1 = us[k], us[k + 1]
                for frac in (0.33, 0.67):
                    uf = u0 + (u1 - u0) * frac
                    rail_segs.append((flat_m(face, uf, Z[12], s2), flat_m(face, uf, Z[12] + 1.55, s2), 65, 65, nrm))
        band2.add(batch_prisms_element("balustrade2", rail_segs), carve="none")
        # Recessed 2nd-floor observation pavilion glazed ring (inside s2=18.84 and bow_corner 15.75)
        w_pav, d_pav = 11.4, 12.2
        pav_segs, win_segs = [], []
        pav_segs.append((flat_m(face, -w_pav, Z[12] + 4.1, d_pav), flat_m(face, w_pav, Z[12] + 4.1, d_pav), 220, 260, nrm))
        for j in range(9):
            uj = -w_pav + 2 * w_pav * j / 8
            pav_segs.append((flat_m(face, uj, Z[12], d_pav), flat_m(face, uj, Z[12] + 4.1, d_pav), 150, 150, nrm))
            if j < 8:
                ujn = -w_pav + 2 * w_pav * (j + 1) / 8
                um = 0.5 * (uj + ujn)
                win_segs.append((flat_m(face, um, Z[12] + 0.45, d_pav + 0.04),
                                 flat_m(face, um, Z[12] + 3.9, d_pav + 0.04),
                                 I((ujn - uj) * 900), 50, nrm))
        band2.add(batch_prisms_element("pavilion2_frame", pav_segs), carve="none")
        band2.add(batch_prisms_element("pavilion2_glazing", win_segs, ifc="IfcWindow", color=GLASS), carve="none")
        floors.add(band2, carve="none")


def _add_third_floor(floors):
    """3rd floor (Z=271.37..277.6 m): deep laced corner & intermediate corbels, open-lattice
    spandrel girder3, lower glazed observation hall with strip windows, and upper balcony rail."""
    s3 = THIRD_SIDE / 2  # 9.325 m
    top3 = Element(ifc_class="IfcBuildingElementProxy", name="third_floor")
    top3.add(Element(ifc_class="IfcSlab", name="deck3").add(
        Box(start=P(-s3, -s3, THIRD_FLOOR_Z - 0.3), end=P(s3, s3, THIRD_FLOOR_Z), color=IRON)), carve="none")

    for face in FACES:
        nrm = FACE_NORMALS[face]
        # Open N/X-lattice perimeter spandrel girder (271.37..273.58 m)
        g_segs = [
            (flat_m(face, -s3, THIRD_GIRDER_BOTTOM, s3), flat_m(face, s3, THIRD_GIRDER_BOTTOM, s3), 340, 340, nrm),
            (flat_m(face, -s3, THIRD_FLOOR_Z - 0.35, s3), flat_m(face, s3, THIRD_FLOOR_Z - 0.35, s3), 340, 340, nrm),
        ]
        nb = 10
        for j in range(nb + 1):
            u0 = -s3 + 2 * s3 * j / nb
            g_segs.append((flat_m(face, u0, THIRD_GIRDER_BOTTOM + 0.16, s3),
                           flat_m(face, u0, THIRD_FLOOR_Z - 0.50, s3), 160, 160, nrm))
            if j < nb:
                u1 = -s3 + 2 * s3 * (j + 1) / nb
                g_segs.append((flat_m(face, u0, THIRD_GIRDER_BOTTOM + 0.16, s3),
                               flat_m(face, u1, THIRD_FLOOR_Z - 0.50, s3), 130, 130, nrm))
                g_segs.append((flat_m(face, u1, THIRD_GIRDER_BOTTOM + 0.16, s3),
                               flat_m(face, u0, THIRD_FLOOR_Z - 0.50, s3), 130, 130, nrm))
        top3.add(batch_prisms_element(f"girder3_{face}", g_segs, ifc="IfcBeam"), carve="none")

        # Deep laced quarter-ellipse corner haunch corbels + intermediate face brackets (p32_f0)
        z_cor_base = Z[28] + 0.65 * (Z[29] - Z[28])  # ~266.0 m
        for side in (-1, 1):
            out_pts, in_pts = [], []
            for k in range(13):
                t = math.pi / 2 * k / 12
                r_out = SHAFT_HALF[29] + (s3 - SHAFT_HALF[29]) * (1 - math.cos(t))
                z_out = z_cor_base + (THIRD_GIRDER_BOTTOM - z_cor_base) * math.sin(t)
                out_pts.append(flat_m(face, side * r_out, z_out, r_out))
                t_in = min(math.pi / 2, t + 0.08)
                r_in = max(SHAFT_HALF[29], r_out - 0.85 * math.sin(math.pi * k / 12))
                z_in = min(THIRD_GIRDER_BOTTOM, z_out + 0.85 * math.cos(math.pi / 2 * k / 12) + 0.25 * math.sin(t_in))
                in_pts.append(flat_m(face, side * r_in, z_in, r_in))
            c_el = Element(ifc_class="IfcBuildingElementProxy", name=f"corbel_{face}_{'l' if side < 0 else 'r'}")
            c_el.add(tube_element("outer_flange", out_pts, 280, ref_n=nrm), carve="none")
            c_el.add(tube_element("inner_flange", in_pts, 220, ref_n=nrm), carve="none")
            w_segs = []
            for k in range(1, 12):
                w_segs.append((out_pts[k], in_pts[k], 120, 120, nrm))
                w_segs.append((out_pts[k - 1], in_pts[k], 110, 110, nrm))
            c_el.add(batch_prisms_element("corbel_web", w_segs), carve="none")
            top3.add(c_el, carve="none")

        # 5 intermediate curved brackets per face aligned with Panel 29 vertical lines (p32_f0)
        int_segs = []
        for idx, u_pos in enumerate((-5.0, -2.5, 0.0, 2.5, 5.0)):
            pts = []
            for k in range(9):
                t = math.pi / 2 * k / 8
                d_cur = SHAFT_HALF[29] + (s3 - SHAFT_HALF[29]) * (1 - math.cos(t))
                z_cur = Z[29] + (THIRD_GIRDER_BOTTOM - Z[29]) * math.sin(t)
                pts.append(flat_m(face, u_pos * (1.0 + 0.14 * (1 - math.cos(t))), z_cur, d_cur))
            top3.add(tube_element(f"bracket_{face}_{idx}", pts, 240, ref_n=nrm), carve="none")
            int_segs.append((pts[0], pts[-1], 140, 140, nrm))
        top3.add(batch_prisms_element(f"bracket_ties_{face}", int_segs), carve="none")

        # Lower promenade rail (s3) + recessed strip-window observation enclosure (e3=8.45, Z=273.88..276.5)
        e3, r3 = 8.45, 8.75
        obs_segs, win_segs = [], []
        # Outer promenade railing around s3
        obs_segs.append((flat_m(face, -s3, THIRD_FLOOR_Z + 1.15, s3), flat_m(face, s3, THIRD_FLOOR_Z + 1.15, s3), 110, 110, nrm))
        for j in range(11):
            up = -s3 + 2 * s3 * j / 10
            obs_segs.append((flat_m(face, up, THIRD_FLOOR_Z, s3), flat_m(face, up, THIRD_FLOOR_Z + 1.15, s3), 100, 100, nrm))
        # Enclosure mullions, sill/head bands, upper balcony fascia & railing
        obs_segs.append((flat_m(face, -e3, THIRD_FLOOR_Z + 0.45, e3), flat_m(face, e3, THIRD_FLOOR_Z + 0.45, e3), 300, 860, nrm))
        obs_segs.append((flat_m(face, -r3, THIRD_FLOOR_Z + 2.55, r3), flat_m(face, r3, THIRD_FLOOR_Z + 2.55, r3), 400, 320, nrm))
        obs_segs.append((flat_m(face, -r3, THIRD_FLOOR_Z + 3.80, r3), flat_m(face, r3, THIRD_FLOOR_Z + 3.80, r3), 110, 110, nrm))
        obs_segs.append((flat_m(face, -r3, THIRD_FLOOR_Z + 3.20, r3), flat_m(face, r3, THIRD_FLOOR_Z + 3.20, r3), 85, 85, nrm))
        for j in range(13):
            uj = -e3 + 2 * e3 * j / 12
            obs_segs.append((flat_m(face, uj, THIRD_FLOOR_Z + 0.85, e3), flat_m(face, uj, THIRD_FLOOR_Z + 2.45, e3), 120, 140, nrm))
            ur = -r3 + 2 * r3 * j / 12
            obs_segs.append((flat_m(face, ur, THIRD_FLOOR_Z + 2.60, r3), flat_m(face, ur, THIRD_FLOOR_Z + 3.80, r3), 100, 100, nrm))
            if j < 12:
                ujn = -e3 + 2 * e3 * (j + 1) / 12
                um = 0.5 * (uj + ujn)
                win_segs.append((flat_m(face, um, THIRD_FLOOR_Z + 0.90, e3 - 0.06),
                                 flat_m(face, um, THIRD_FLOOR_Z + 2.38, e3 - 0.06),
                                 I((ujn - uj) * 900), 60, nrm))
        top3.add(batch_prisms_element(f"obs_frame_{face}", obs_segs), carve="none")
        top3.add(batch_prisms_element(f"obs_glazing_{face}", win_segs, ifc="IfcWindow", color=GLASS), carve="none")
    top3.add(Element(ifc_class="IfcSlab", name="obs_roof").add(
        Box(start=P(-8.75, -8.75, THIRD_FLOOR_Z + 2.40), end=P(8.75, 8.75, THIRD_FLOOR_Z + 2.65), color=IRON)), carve="none")
    floors.add(top3, carve="none")


def _add_campanile(floors):
    """Campanile (273.88..304.0 m): braced Logement box, spiral stair core, semicircular diagonal laced
    arch trusses, glazed lantern + bracketed balcony, ribbed cupola, and laced pinnacle mast (PL. VII / p33 / p34)."""
    top = Element(ifc_class="IfcBuildingElementProxy", name="campanile")
    b = CAMPANILE_BOX_HALF  # 5.85 m
    z_bot, z_mid, z_top = THIRD_FLOOR_Z, (THIRD_FLOOR_Z + CAMPANILE_BOX_TOP) / 2.0, CAMPANILE_BOX_TOP

    # 4-chord riveted box-caisson corner posts + braced 2-tier x 4-bay box faces
    for q, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        top.add(caisson_crossbow(f"post_{q}", [(sx * b, sy * b, z_bot), (sx * b, sy * b, z_top)],
                                 [450, 450], 30, inward_dir=(-sx, -sy, 0.0), bay=0.85,
                                 chord_mm=125, plate_t_mm=48, web_mm=50, ref_n=(1.0, 0.0, 0.0)), carve="none")
    for face in FACES:
        nrm = FACE_NORMALS[face]
        f_segs, win_segs = [], []
        for z_h in (z_bot + 0.18, z_mid, z_top - 0.16):
            f_segs.append((flat_m(face, -b, z_h, b), flat_m(face, b, z_h, b), 280, 260, nrm))
        # Mid-level Eiffel housing balcony & railing at z_mid
        bm = b + 0.55
        f_segs.append((flat_m(face, -bm, z_mid + 1.15, bm), flat_m(face, bm, z_mid + 1.15, bm), 95, 95, nrm))
        for j in range(9):
            ub = -bm + 2 * bm * j / 8
            f_segs.append((flat_m(face, ub, z_mid, bm), flat_m(face, ub, z_mid + 1.15, bm), 85, 85, nrm))
        for j in range(5):
            u0 = -b + 2 * b * j / 4
            f_segs.append((flat_m(face, u0, z_bot + 0.18, b), flat_m(face, u0, z_top - 0.16, b), 180, 180, nrm))
            if j < 4:
                u1 = -b + 2 * b * (j + 1) / 4
                for za, zb in ((z_bot + 0.2, z_mid), (z_mid, z_top - 0.2)):
                    f_segs.append((flat_m(face, u0, za, b), flat_m(face, u1, zb, b), 140, 140, nrm))
                    f_segs.append((flat_m(face, u1, za, b), flat_m(face, u0, zb, b), 140, 140, nrm))
                um = 0.5 * (u0 + u1)
                win_segs.append((flat_m(face, um, z_mid - 0.8, b - 0.9), flat_m(face, um, z_top - 0.25, b - 0.9),
                                 I((u1 - u0) * 900), 60, nrm))
        top.add(batch_prisms_element(f"box_{face}", f_segs), carve="none")
        top.add(batch_prisms_element(f"box_glazing_{face}", win_segs, ifc="IfcWindow", color=GLASS), carve="none")

    top.add(Element(ifc_class="IfcSlab", name="campanile_upper_deck").add(
        Box(start=P(-b - 0.3, -b - 0.3, z_top - 0.25), end=P(b + 0.3, b + 0.3, z_top), color=IRON)), carve="none")

    # Central spiral staircase cylinder (Escalier du Campanile, diam ~2.0 m inside dome/lantern, p34_f0)
    stair_segs = []
    stair_r = 1.02
    n_sm = 8
    for m in range(n_sm):
        ang = 2 * math.pi * m / n_sm
        ca, sa = math.cos(ang), math.sin(ang)
        stair_segs.append(((stair_r * ca, stair_r * sa, z_bot), (stair_r * ca, stair_r * sa, 294.5), 140, 140, (ca, sa, 0)))
    stair_segs.append(((0.0, 0.0, z_bot), (0.0, 0.0, 295.5), 320, 320, (1, 0, 0)))
    top.add(batch_prisms_element("spiral_stair_mullions", stair_segs), carve="none")
    for z_ring in np.linspace(z_bot + 1.0, 294.5, 18):
        ring_pts = [(stair_r * math.cos(2 * math.pi * j / 16), stair_r * math.sin(2 * math.pi * j / 16), float(z_ring))
                    for j in range(16)]
        top.add(tube_element(f"stair_ring_{int(round(z_ring * 10))}", ring_pts, 120, closed=True), carve="none")

    # Dome zone (280.5..285.5 m): 8 meridian ribs + 4 laced semicircular diagonal arch trusses + purlin rings
    dome_prof = CAMPANILE_PROFILE[:11]  # z=280.5..285.5
    dome_truss_segs = []
    for m in range(8):
        ang = math.pi * 2 * m / 8
        ca, sa = math.cos(ang), math.sin(ang)
        tan_ref = (-sa, ca, 0.0)
        out_pts = [(r * ca, r * sa, z) for z, r in dome_prof]
        top.add(tube_element(f"dome_rib_{m}", out_pts, 230, ref_n=tan_ref), carve="none")
        if m % 2 == 1:  # 45/135/225/315 deg semicircular diagonal laced arch trusses (p34_f0)
            in_pts = [(max(1.3, r - 0.85) * ca, max(1.3, r - 0.85) * sa, z) for z, r in dome_prof]
            top.add(tube_element(f"diag_arch_in_{m}", in_pts, 180, ref_n=tan_ref), carve="none")
            for k in range(len(dome_prof)):
                dome_truss_segs.append((in_pts[k], out_pts[k], 125, 125, tan_ref))
                if k + 1 < len(dome_prof):
                    dome_truss_segs.append((in_pts[k], out_pts[k + 1], 110, 110, tan_ref))
                    dome_truss_segs.append((out_pts[k], in_pts[k + 1], 110, 110, tan_ref))
    top.add(batch_prisms_element("dome_diag_lacing", dome_truss_segs), carve="none")
    for z, r in dome_prof[::2]:
        ring = [(r * math.cos(2 * math.pi * j / 24), r * math.sin(2 * math.pi * j / 24), z) for j in range(24)]
        top.add(tube_element(f"dome_ring_{int(round(z * 10))}", ring, 180, closed=True), carve="none")

    # Lantern & circular bracketed balcony (285.5..291.0 m, p33_f0)
    z_lan0, z_lan1 = 285.5, 289.5
    r_lan = 2.80
    r_balc = 3.55
    lan_segs, lan_wins = [], []
    n_lan = 16
    for j in range(n_lan):
        a0 = 2 * math.pi * j / n_lan
        a1 = 2 * math.pi * (j + 1) / n_lan
        ca, sa = math.cos(a0), math.sin(a0)
        cm, sm = math.cos(0.5 * (a0 + a1)), math.sin(0.5 * (a0 + a1))
        # Curved balcony console bracket under circular walkway at z=285.5 m
        bpts = [((r_lan - 0.1 + (r_balc - r_lan + 0.1) * math.sin(t)) * ca,
                 (r_lan - 0.1 + (r_balc - r_lan + 0.1) * math.sin(t)) * sa,
                 z_lan0 - 1.25 * math.cos(t)) for t in np.linspace(0, math.pi / 2, 6)]
        top.add(tube_element(f"lan_bracket_{j:02d}", bpts, 140, ref_n=(-sa, ca, 0.0)), carve="none")
        # Lantern mullions + balcony stanchions
        lan_segs.append(((r_lan * ca, r_lan * sa, z_lan0), (2.72 * ca, 2.72 * sa, z_lan1), 160, 160, (ca, sa, 0)))
        lan_segs.append(((r_balc * ca, r_balc * sa, z_lan0), (r_balc * ca, r_balc * sa, z_lan0 + 1.25), 95, 95, (ca, sa, 0)))
        lan_wins.append(((2.62 * cm, 2.62 * sm, z_lan0 + 0.25), (2.56 * cm, 2.56 * sm, z_lan1 - 0.15), 920, 50, (cm, sm, 0)))
    top.add(batch_prisms_element("lantern_frame", lan_segs), carve="none")
    top.add(batch_prisms_element("lantern_glazing", lan_wins, ifc="IfcWindow", color=GLASS), carve="none")
    for zr, rr, sz in ((z_lan0, r_balc, 220), (z_lan0 + 1.25, r_balc, 100), (z_lan0 + 0.65, r_balc, 80),
                       (z_lan0, r_lan, 220), (z_lan1, 2.75, 220), (z_lan1 + 1.05, 2.75, 100)):
        ring = [(rr * math.cos(2 * math.pi * j / 24), rr * math.sin(2 * math.pi * j / 24), zr) for j in range(24)]
        top.add(tube_element(f"lan_ring_{int(round(zr * 10))}_{int(round(rr * 10))}", ring, sz, closed=True),
                carve="none")

    # Ribbed cupola (289.5..296.5 m)
    cup_prof = CAMPANILE_PROFILE[12:]
    for m in range(12):
        ang = 2 * math.pi * m / 12
        ca, sa = math.cos(ang), math.sin(ang)
        top.add(tube_element(f"cupola_rib_{m:02d}", [(r * ca, r * sa, z) for z, r in cup_prof],
                             180, ref_n=(-sa, ca, 0.0)), carve="none")
    for z, r in cup_prof[::2]:
        ring = [(r * math.cos(2 * math.pi * j / 24), r * math.sin(2 * math.pi * j / 24), z) for j in range(24)]
        top.add(tube_element(f"cupola_ring_{int(round(z * 10))}", ring, 160, closed=True), carve="none")

    # Open-lattice tapering pinnacle mast (296.5..302.6 m) + top lightning spire (302.6..304.0 m)
    mast_segs = []
    mz_tiers = np.linspace(cup_prof[-1][0], 302.6, 8)
    mr_vals = np.linspace(0.55, 0.16, 8)
    msigns = ((1, 1), (-1, 1), (-1, -1), (1, -1))
    for k in range(len(mz_tiers) - 1):
        za, zb = float(mz_tiers[k]), float(mz_tiers[k + 1])
        ra, rb = float(mr_vals[k]), float(mr_vals[k + 1])
        for ci, (sx, sy) in enumerate(msigns):
            nx, ny = msigns[(ci + 1) % 4]
            pa, pb = (sx * ra, sy * ra, za), (sx * rb, sy * rb, zb)
            qa, qb = (nx * ra, ny * ra, za), (nx * rb, ny * rb, zb)
            fn = (1, 0, 0) if ci in (1, 3) else (0, 1, 0)
            mast_segs.append((pa, pb, 95, 95, (sx, sy, 0)))
            mast_segs.append((pa, qb, 55, 55, fn))
            mast_segs.append((qa, pb, 55, 55, fn))
            mast_segs.append((pb, qb, 75, 75, (0, 0, 1)))
    mast_segs.append(((0.0, 0.0, 302.5), (0.0, 0.0, CAMPANILE_POLE_TOP), 120, 120, (1, 0, 0)))
    top.add(batch_prisms_element("pinnacle_mast", mast_segs), carve="none")
    floors.add(top, carve="none")


def build_floors():
    floors = Element(ifc_class="IfcBuildingElementProxy", name="floors")
    _add_arch_and_first_floor(floors)
    _add_second_floor(floors)
    _add_third_floor(floors)
    _add_campanile(floors)
    return floors


def build_plinths():
    """The stone bed under each pier: from -2.50 m to -0.40 m, 25.334 m across (PL. I)."""
    g = Element(ifc_class="IfcBuildingElementProxy", name="masonry")
    h = PLINTH / 2
    inner = 74.338 / 2
    for name, sx, sy in (("ne", 1, 1), ("nw", -1, 1), ("sw", -1, -1), ("se", 1, -1)):
        cx, cy = sx * (inner + h), sy * (inner + h)
        g.add(Element(ifc_class="IfcFooting", name=f"plinth_{name}").add(
            Box(start=P(cx - h, cy - h, -2.5), end=P(cx + h, cy + h, -0.4), color=STONE)), carve="none")
    return g


def generate_project():
    proj = Project(name="Eiffel Tower")
    storey = Storey(name="ground", elevation=0)
    proj.add_storey(storey)
    tower = Element(ifc_class="IfcBuildingElementProxy", name="tower")
    for name, sx, sy in (("pier_ne", 1, 1), ("pier_nw", -1, 1), ("pier_sw", -1, -1), ("pier_se", 1, -1)):
        tower.add(build_pier(name, sx, sy), carve="none")
    tower.add(build_shaft(), carve="none")
    tower.add(build_floors(), carve="none")
    tower.add(build_plinths(), carve="none")
    storey.add(tower, carve="none")
    return proj


result = generate_project()

if __name__ == "__main__":
    compile_main()
