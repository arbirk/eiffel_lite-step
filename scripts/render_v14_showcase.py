"""Render high-resolution Embree shaded showcase views of the Eiffel Tower v14 (and v12/v13/v14
upper-tower comparisons + v1..v14 metrics progression dashboard).
"""

import json
import math
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.survey.camera import PerspectiveCamera  # noqa: E402
from tools.survey.drone import rays as build_rays  # noqa: E402
from tools.survey.scene import Scene  # noqa: E402


class ShadedRaycaster:
    """Fast CPU Embree shaded raycaster over a cached Scene with per-element material coloring."""

    def __init__(self, scene: Scene):
        from embreex import rtcore_scene as rtcs
        from embreex.mesh_construction import TriangleMesh

        self.scene = scene
        self._rt = rtcs.EmbreeScene()
        tris = np.ascontiguousarray(scene.vertices[scene.triangles], dtype=np.float32)
        TriangleMesh(self._rt, tris)
        e1 = tris[:, 1] - tris[:, 0]
        e2 = tris[:, 2] - tris[:, 0]
        nrm = np.cross(e1, e2).astype(np.float32)
        ln = np.linalg.norm(nrm, axis=1, keepdims=True)
        self.tri_normals = np.divide(nrm, np.maximum(ln, 1e-8))

        # Per-element RGB albedo [0..1]
        albedos = np.zeros((len(scene.elements), 3), dtype=np.float32)
        is_glass = np.zeros(len(scene.elements), dtype=bool)
        for i, el in enumerate(scene.elements):
            nm = (el.name or "").lower()
            ic = (el.ifc_class or "").lower()
            if "plinth" in nm or "pedestal" in nm or ic == "ifcfooting" or ic == "ifccolumn":
                albedos[i] = (0.64, 0.62, 0.57)  # weathered limestone #A39E93
            elif "glazing" in nm or ic == "ifcwindow":
                albedos[i] = (0.20, 0.30, 0.39)  # dark architectural glazing #364B5E
                is_glass[i] = True
            else:
                albedos[i] = (0.39, 0.31, 0.25)  # Eiffel brown bronze #5E4B3C slightly warm-lit
        self.tri_albedo = albedos[scene.tri_element]
        self.tri_glass = is_glass[scene.tri_element]

    def render(self, cam: PerspectiveCamera, sky_top=(0.76, 0.85, 0.94), sky_bot=(0.94, 0.96, 0.98)):
        """Return (RGB uint8 image (H, W, 3), hit bool mask (H, W))."""
        r = build_rays(cam)
        h, w = cam.image_h, cam.image_w
        flat = r.reshape(-1, 6)
        prim = np.full(len(flat), -1, dtype=np.int64)
        chunk = 1 << 20
        for i in range(0, len(flat), chunk):
            part = flat[i:i + chunk]
            res = self._rt.run(np.ascontiguousarray(part[:, :3]), np.ascontiguousarray(part[:, 3:]), output=1)
            prim[i:i + len(part)] = res["primID"]

        hit_flat = prim >= 0
        # Sky vertical gradient background
        yv = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        bg = (1.0 - yv)[:, :, None] * np.array(sky_top, np.float32) + yv[:, :, None] * np.array(sky_bot, np.float32)
        img = np.broadcast_to(bg, (h, w, 3)).copy().reshape(-1, 3)

        if np.any(hit_flat):
            pid = prim[hit_flat]
            dirs = flat[hit_flat, 3:]
            normals = self.tri_normals[pid]
            # Flip normal toward incoming ray if two-sided thin surface hit from back
            ndv = np.sum(normals * (-dirs), axis=1, keepdims=True)
            normals = np.where(ndv < 0, -normals, normals)
            ndv = np.abs(ndv)

            sun = np.array([-0.52, -0.64, 0.56], dtype=np.float32)
            sun /= np.linalg.norm(sun)
            fill = np.array([0.48, 0.58, 0.65], dtype=np.float32)
            fill /= np.linalg.norm(fill)

            nd_sun = np.clip(normals @ sun, 0.0, 1.0)[:, None]
            nd_fill = np.clip(normals @ fill, 0.0, 1.0)[:, None]
            sky_up = (0.5 + 0.5 * normals[:, 2:3]) * 0.25 + 0.18
            fresnel = (0.72 + 0.28 * np.clip(ndv, 0.0, 1.0))

            alb = self.tri_albedo[pid]
            shaded = alb * (
                sky_up * np.array([0.85, 0.90, 0.98], np.float32)
                + nd_sun * np.array([1.28, 1.18, 1.02], np.float32)
                + nd_fill * np.array([0.36, 0.42, 0.52], np.float32)
            ) * fresnel

            # Subtle specular highlight on glazing panes
            if np.any(self.tri_glass[pid]):
                hv = sun - dirs
                hv /= np.maximum(np.linalg.norm(hv, axis=1, keepdims=True), 1e-6)
                spec = np.clip(np.sum(normals * hv, axis=1), 0.0, 1.0) ** 28
                gmask = self.tri_glass[pid]
                shaded[gmask] += spec[gmask, None] * np.array([0.55, 0.65, 0.78], np.float32)

            img[hit_flat] = np.clip(shaded, 0.0, 1.0)

        rgb = (np.clip(img.reshape(h, w, 3), 0.0, 1.0) * 255.0).astype(np.uint8)
        return rgb, hit_flat.reshape(h, w)


def make_lookat_camera(eye, target, fovy_deg, w, h):
    """Build a PerspectiveCamera looking cleanly from eye -> target with vertical FoV."""
    return PerspectiveCamera.look_at(eye, target, fovy_deg, w, h)


def render_aa(caster: ShadedRaycaster, eye, target, fovy_deg, w, h, scale=2):
    """2x supersampled Embree shaded render downsampled with LANCZOS4/AREA."""
    cam = make_lookat_camera(eye, target, fovy_deg, w * scale, h * scale)
    rgb, _ = caster.render(cam)
    if scale > 1:
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
    return rgb


def save_rgb(path: Path, rgb: np.ndarray, label: str | None = None):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if label:
        cv2.rectangle(bgr, (14, 14), (14 + len(label) * 12 + 24, 54), (35, 32, 30), -1)
        cv2.putText(bgr, label, (26, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (245, 245, 240), 2, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), bgr)
    print("saved", path)


def build_metrics_chart(out_path: Path):
    """Render updated v1..v14 quantitative metrics progression dashboard chart."""
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=160)
    fig.patch.set_facecolor("#F9FAFB")

    summary_p = ROOT / "reports" / "v14_survey_summary.json"
    s = json.loads(summary_p.read_text(encoding="utf-8"))
    r12 = s["r12_v12"]
    r18 = s["r18_v13"]
    r19 = s["r19_v14"]

    v12_ink = r12["plates_ink_f1"]
    v14_plates_ink = r19["plates_ink_f1"]
    v14_all_ink = r19["inkWeightedF1"]
    v12_9b = r12["families"]["fig9b"]["mean_f1"]
    v14_9b = r19["families"]["fig9b"]["mean_f1"]

    versions = ["v1\nMassing", "v3\nFig2 Fit", "v6\nUnionJack", "v9\nArch+Ink", "v12\nPlates", "v14 (Step 14)\nAll 313 Shots"]
    plate_ink_f1 = [0.5797, 0.7179, 0.7968, 0.8190, v12_ink, v14_plates_ink]
    fig9b_f1 = [None, None, None, None, v12_9b, v14_9b]

    ax = axes[0, 0]
    x = np.arange(len(versions))
    ax.plot(x, plate_ink_f1, "-o", lw=2.6, ms=7, color="#1F4E79", label=f"306-Plate inkWeightedF1 (v14: {v14_plates_ink:.4f})")
    ax.plot([4, 5], [v12_9b, v14_9b], "--s", lw=2.4, ms=7.5, color="#C0504D", label=f"Upper Tower fig9b Mean F1 ({v12_9b:.4f} -> {v14_9b:.4f})")
    ax.scatter([5], [v14_all_ink], s=85, zorder=5, color="#2E7D32", marker="D", label=f"Full 313-Shot inkWeightedF1 ({v14_all_ink:.4f})")
    ax.set_xticks(x)
    ax.set_xticklabels(versions, fontsize=8.5)
    ax.set_ylim(0.50, 0.90)
    ax.set_title("Silhouette Fidelity Across Iterations (v1 -> v14)", fontweight="bold")
    ax.set_ylabel("F1 / inkWeightedF1 Score")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)

    # Panel 2: Geometry & CSG Efficiency (v12 vs v13 vs v14)
    ax = axes[0, 1]
    models_lbl = ["v12\n(Solid Sweeps)", "v13\n(Zig-Zag Sweeps)", "v14 (Step 14)\n(Zero-CSG Caissons)"]
    tris_k = [245, 1593, 845]
    ifc_mb = [4.86, 34.45, 25.53]
    b1 = ax.bar(np.arange(3) - 0.18, tris_k, width=0.34, color=["#6C8EAD", "#D9534F", "#2E7D32"], label="Triangles (k)")
    ax2 = ax.twinx()
    b2 = ax2.bar(np.arange(3) + 0.18, ifc_mb, width=0.34, color=["#B0C4DE", "#F2A09B", "#81C784"], label="IFC Size (MiB)")
    ax.set_xticks(range(3))
    ax.set_xticklabels(models_lbl, fontsize=9)
    ax.set_ylim(0, 2080)
    ax.set_ylabel("Triangle Count (thousands)")
    ax2.set_ylim(0, 45)
    ax2.set_ylabel("IFC File Size (MiB)")
    ax.set_title("Full-Height Detail Efficiency & Zero-CSG Reduction", fontweight="bold")
    for bar, val in zip(b1, tris_k):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 28, f"{val}k", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for bar, val in zip(b2, ifc_mb):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.7, f"{val:.1f}M", ha="center", va="bottom", fontsize=8.5)
    ax.annotate("v13: CSG width=306 (Lower only)\nv14: CSG width=0 (L0 -> 304 m!)", xy=(2, 875), xytext=(-0.42, 1790),
                fontsize=8.3, zorder=6, bbox=dict(boxstyle="round,pad=0.35", fc="#FFF8E1", ec="#F9A825"),
                arrowprops=dict(arrowstyle="->", color="#2E7D32", lw=1.4))
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 3: Per-Shot Survey Inspection Speed (v12 vs v13 vs v14)
    ax = axes[1, 0]
    per_shot = [r12["durationS"] / r12["shotCount"], r18["durationS"] / r18["shotCount"], r19["durationS"] / r19["shotCount"]]
    colors_rt = ["#6C8EAD", "#D9534F", "#2E7D32"]
    bars = ax.bar(models_lbl, per_shot, color=colors_rt, width=0.45)
    ax.set_ylabel("Seconds per Survey Shot (s/shot)")
    ax.set_title("Per-Shot Survey Speed (v13 CSG Bottleneck vs v14)", fontweight="bold")
    for bar, rt, tot, sc in zip(bars, per_shot, (r12["durationS"], r18["durationS"], r19["durationS"]), (r12["shotCount"], r18["shotCount"], r19["shotCount"])):
        ax.text(bar.get_x() + bar.get_width() / 2, rt + 2.5, f"{rt:.2f} s/shot\n({sc} shots / {tot:.0f}s)", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_ylim(0, max(per_shot) * 1.18)
    ax.grid(True, axis="y", alpha=0.3)

    # Panel 4: m13 Photo Sky-Openness F-Score (v12 vs v13 vs v14)
    ax = axes[1, 1]
    open_p = ROOT / "reports" / "v14_open_score.json"
    od = json.loads(open_p.read_text(encoding="utf-8"))
    parts = ["face-lattice", "first-band", "second", "shaft"]
    f_v12 = [od[p]["v12"]["F"] for p in parts]
    f_v13 = [od[p]["v13"]["F"] for p in parts]
    f_v14 = [od[p]["v14"]["F"] for p in parts]
    px = np.arange(len(parts))
    w_bar = 0.25
    ax.bar(px - w_bar, f_v12, width=w_bar, color="#8FAADC", label="v12 (Solid Shaft)")
    ax.bar(px, f_v13, width=w_bar, color="#E07A5F", label="v13 (Pier Lattice Only)")
    ax.bar(px + w_bar, f_v14, width=w_bar, color="#2E7D32", label="v14 (Caisson + Full Lattice)")
    ax.set_xticks(px)
    ax.set_xticklabels(["Lower Pier\nLattice", "1st Floor\nBand", "2nd Floor\nGallery", "Upper\nShaft"], fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Sky-Openness F-Score (2 px)")
    ax.set_title("Transparency Match vs Real Photo (m13-photo)", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle("Eiffel Tower Lite-STEP Modelling — Iterations v1–v14 Quantitative Progression", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), dpi=160)
    plt.close(fig)
    print("saved", out_path)


def main():
    cache_dir = ROOT / ".scene_cache"
    cache_dir.mkdir(exist_ok=True)
    fig_dir = ROOT / "reports" / "figures"

    scene14 = Scene.from_ifc(ROOT / "models" / "v14.ifc", cache_dir=cache_dir)
    c14 = ShadedRaycaster(scene14)

    # 1. Hero full tower (oblique SW elevation showing full 0..304 m detail + plinths with breathing room)
    hero = render_aa(c14, (-325, -325, 132), (0, 0, 146), 47.0, 1100, 1500, scale=2)
    save_rgb(fig_dir / "v14_hero_full_tower.png", hero, "v14 Full Tower (0 -> 304 m)")

    # 2. Detail closeup: Lower Pier Caissons, Open Lattice, Decorative Arch & 1st Floor Frieze
    pier_arch = render_aa(c14, (78, -92, 16), (12, -22, 36), 46.0, 1400, 1080, scale=2)
    save_rgb(fig_dir / "v14_detail_lower_pier_arch.png", pier_arch, "v14 Pier Caissons, Arch & 1st Floor Frieze")

    # 3. Detail closeup: 2nd Floor (band_10, dual mid_cross, corbels, balustrade, pavilion, L12-L15)
    fl2 = render_aa(c14, (54, -74, 100), (0, -10, 115), 34.0, 1400, 1050, scale=2)
    save_rgb(fig_dir / "v14_detail_second_floor.png", fl2, "v14 Second Floor & Shaft Transition (95 -> 140 m)")

    # 4. Detail closeup: Upper Shaft (L16-L27 open N-truss lattice, caissons, gussets & lift tower)
    shaft_hi = render_aa(c14, (36, -46, 175), (0, -2, 200), 34.0, 1200, 1400, scale=2)
    save_rgb(fig_dir / "v14_detail_upper_shaft.png", shaft_hi, "v14 Upper Shaft N-Truss Lattice & Gussets (L16-L27)")

    # 5. Detail closeup: Panel 29 (4x3 grid), 3rd Floor Corbels/Strip Windows & Campanile + Mast
    top_hi = render_aa(c14, (34, -44, 272), (0, 0, 282), 36.0, 1200, 1500, scale=2)
    save_rgb(fig_dir / "v14_detail_third_floor_campanile.png", top_hi, "v14 Panel 29, 3rd Floor & Campanile (262 -> 304 m)")

    # 6. Side-by-side comparison: v12 (v13 identical above L12) vs v14 across Lower Pier, 2nd Floor, Upper Shaft & 3rd Floor/Campanile
    scene12 = Scene.from_ifc(ROOT / "models" / "v12.ifc", cache_dir=cache_dir)
    c12 = ShadedRaycaster(scene12)

    views = [
        ("Lower Pier & Arch", (72, -88, 18), (12, -22, 34), 44.0),
        ("2nd Floor & Transition", (48, -66, 102), (0, -8, 114), 34.0),
        ("Upper Shaft (L16-L24)", (34, -44, 178), (0, -2, 198), 32.0),
        ("3rd Floor & Campanile", (32, -42, 274), (0, 0, 283), 36.0),
    ]
    rows = []
    for idx_v, (title, eye, tgt, fov) in enumerate(views):
        cols = []
        v_left_lbl = "v12 (Solid Sweeps)" if idx_v == 0 else "v12 / v13 (Solid Upper)"
        for tag, caster in ((v_left_lbl, c12), ("v14 (Step 14 Caisson+Lattice)", c14)):
            im = render_aa(caster, eye, tgt, fov, 720, 520, scale=2)
            bgr = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
            lbl = f"{tag} - {title}"
            cv2.rectangle(bgr, (8, 8), (8 + len(lbl) * 10 + 16, 36), (30, 28, 26), -1)
            cv2.putText(bgr, lbl, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (245, 245, 240), 1, cv2.LINE_AA)
            cols.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        rows.append(np.hstack(cols))
    comp = np.vstack(rows)
    save_rgb(fig_dir / "v12_v14_upper_comparison.png", comp)

    # 7. Quantitative metrics dashboard
    build_metrics_chart(fig_dir / "eiffel_v1_v14_metrics_progression.png")


if __name__ == "__main__":
    main()
