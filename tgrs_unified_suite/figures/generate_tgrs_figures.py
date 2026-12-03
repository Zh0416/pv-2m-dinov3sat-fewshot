from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pvfs.io import read_json

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "figure.dpi": 300,
    }
)


def _error_overlay(rgb: np.ndarray, gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """TP=Green, FP=Red, FN=Blue translucent overlay on RGB image."""
    base = rgb.astype(np.float32) / 255.0
    out = base.copy()
    gt_b = gt > 0
    pr_b = pred > 0
    tp = gt_b & pr_b
    fp = (~gt_b) & pr_b
    fn = gt_b & (~pr_b)
    alpha = 0.55
    out[tp] = (1.0 - alpha) * base[tp] + alpha * np.array([0.05, 0.85, 0.25])
    out[fp] = (1.0 - alpha) * base[fp] + alpha * np.array([0.95, 0.15, 0.15])
    out[fn] = (1.0 - alpha) * base[fn] + alpha * np.array([0.15, 0.45, 0.98])
    return np.clip(out, 0.0, 1.0)


def plot_fig2_normal_profiles(
    pv08_profile_json: Path | None,
    pv01_profile_json: Path | None,
    out_path: Path,
) -> Path | None:
    """Fig. 2 (Right): Real normal-profile energy curves (PBDC e_bnd vs Undirected Gradient)."""
    items = []
    if pv01_profile_json and pv01_profile_json.is_file():
        items.append(("PV01 (0.1 m UAV, Strong Panel Seams)", read_json(pv01_profile_json)))
    if pv08_profile_json and pv08_profile_json.is_file():
        items.append(("PV08 (0.8 m Satellite, Blurry Edge)", read_json(pv08_profile_json)))
    if not items:
        return None

    fig, axes = plt.subplots(1, len(items), figsize=(6.2 * len(items), 3.6), dpi=300)
    if len(items) == 1:
        axes = [axes]
    for ax, (title, d) in zip(axes, items):
        x = np.array(d["d_grid"], dtype=np.float32)
        ax.plot(x, d["e_undir_mean"], "--", color="#d62728", lw=1.8, label="Undirected Gradient ($g_{undir}$)")
        ax.plot(x, d["e_bnd_mean"], "-", color="#1f77b4", lw=2.2, label="PBDC Evidence ($e_{bnd}$)")
        ax.axvline(0.0, color="gray", ls=":", lw=1.0, label="Coarse Boundary ($d=0$)")
        ax.set_title(title)
        ax.set_xlabel("Normal Offset $d$ (px)")
        ax.set_ylabel("Boundary Evidence")
        ax.grid(alpha=0.25)
        ax.legend(frameon=True, loc="best")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig3_stepwise_ablation(step2_summary_json: Path, out_path: Path) -> Path:
    """Fig. 3 (Top): Single-factor stepwise ablation curves (S0 -> S7) for K=1, 3, 5."""
    s = read_json(step2_summary_json)
    stages = [
        ("S0_B0_32_Base", "S0\nBase"),
        ("S1_DualScale_64", "S1\n+64px"),
        ("S2_MidFusion", "S2\n+Mid"),
        ("S3_CoreBank", "S3\n+Core"),
        ("S4_SupportCalib_M1", "S4\n+Calib"),
        ("S5_M2_GIIR", "S5\n+GIIR"),
        ("S6_M3A_Aff", "S6\n+Aff"),
        ("S7_Full_CorePV", "S7\n+PBDC"),
    ]
    xs = np.arange(len(stages))
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0), dpi=300)
    colors = {"1": "#ff7f0e", "3": "#2ca02c", "5": "#1f77b4"}
    markers = {"1": "o", "3": "s", "5": "^"}

    for ax, metric, ylabel in (
        (axes[0], "dice", "Site-Macro Dice"),
        (axes[1], "boundary_f1", "Site-Macro Boundary F1@2px"),
    ):
        for k in ("1", "3", "5"):
            ys = [s["methods"][st][k]["macro"][metric] for st, _ in stages]
            ax.plot(xs, ys, marker=markers[k], color=colors[k], lw=2.0, label=f"{k}-shot")
        ax.set_xticks(xs)
        ax.set_xticklabels([lbl for _, lbl in stages], fontsize=8)
        ax.set_ylabel(ylabel)
        ax.set_title(f"PV08 Single-Factor Stepwise Ablation ({ylabel})")
        ax.grid(alpha=0.25)
        ax.legend(frameon=True)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig4_same_input_postproc(case_npz_files: list[Path], crf_label: str, out_path: Path) -> Path | None:
    """Fig. 4: Same-input (P_res) boundary refinement visual comparison grid."""
    if not case_npz_files:
        return None
    cols = [
        ("rgb", "RGB"),
        ("m_s5", "Raw ($P_{res}$)"),
        ("m_morph", "Morphology"),
        ("m_guided", "Guided Filter"),
        ("m_crf", crf_label.replace("_", " ")),
        ("m_grabcut", "GrabCut"),
        ("m_deform", "DeformGrad"),
        ("m_s7", "PBDC (Ours)"),
    ]
    n_rows = min(3, len(case_npz_files))
    fig, axes = plt.subplots(n_rows, len(cols), figsize=(2.2 * len(cols), 2.3 * n_rows), dpi=300)
    if n_rows == 1:
        axes = axes[None, :]
    for r_i, npz_p in enumerate(case_npz_files[:n_rows]):
        d = np.load(npz_p)
        rgb, gt = d["rgb"], d["gt"]
        for c_i, (key, title) in enumerate(cols):
            if key == "rgb":
                axes[r_i, c_i].imshow(rgb)
            else:
                axes[r_i, c_i].imshow(_error_overlay(rgb, gt, d[key]))
            if r_i == 0:
                axes[r_i, c_i].set_title(title, fontsize=9)
            axes[r_i, c_i].axis("off")
    fig.tight_layout(pad=0.3)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig6_scene_breakdown(ext_summaries: dict[str, Path], out_path: Path) -> Path | None:
    """Fig. 6: Fine-grained per-scene / per-rooftop K=5 Dice breakdown across PV01, PV03, PV08."""
    valid = [(k, read_json(p)) for k, p in ext_summaries.items() if p.is_file()]
    if not valid:
        return None

    fig, axes = plt.subplots(1, len(valid), figsize=(5.2 * len(valid), 3.8), dpi=300)
    if len(valid) == 1:
        axes = [axes]
    show_models = [
        ("A0_B0_32_Ref", "A0", "#7f7f7f"),
        ("SegFormer_MiTB2_FT", "SegFormer-FT", "#ff7f0e"),
        ("DINOv3SAT_ConvHead_FT", "DINOv3-FT", "#2ca02c"),
        ("Matcher_DINOv3SAT_SAM_ViTL", "Matcher", "#9467bd"),
        ("CorePV_Full_S7", "CorePV (Ours)", "#1f77b4"),
    ]
    for ax, (sub, s) in zip(axes, valid):
        avail = [(mk, lbl, col) for mk, lbl, col in show_models if mk in s["methods"] and "5" in s["methods"][mk]]
        if not avail:
            continue
        scenes = sorted(s["methods"][avail[0][0]]["5"]["scenes"].keys())
        x = np.arange(len(scenes))
        w = 0.8 / max(1, len(avail))
        for i, (mk, lbl, col) in enumerate(avail):
            vals = [s["methods"][mk]["5"]["scenes"][sc]["dice"] for sc in scenes]
            ax.bar(x + (i - (len(avail) - 1) / 2.0) * w, vals, width=w, label=lbl, color=col)
        ax.set_xticks(x)
        ax.set_xticklabels(scenes, rotation=20, ha="right", fontsize=8)
        ax.set_ylim(0.0, 1.02)
        ax.set_ylabel("Site-Macro Dice (K=5)")
        ax.set_title(f"{sub} Per-Scene Breakdown")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=True, fontsize=7)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig_a1_sensitivity(step6_summary_json: Path, out_path: Path) -> Path | None:
    """Appendix Fig. A1: 6-hyperparameter sensitivity curves on unified 4-layer PV08."""
    if not step6_summary_json.is_file():
        return None
    s = read_json(step6_summary_json)
    sweeps = s["sweeps"]
    params = list(sweeps.keys())
    fig, axes = plt.subplots(2, 3, figsize=(12.0, 6.4), dpi=300)
    axes_flat = axes.ravel()
    for ax, param in zip(axes_flat, params):
        rows = sweeps[param]
        xs = [r["value"] for r in rows]
        dice = [r["dice"] for r in rows]
        bf1 = [r["boundary_f1"] for r in rows]
        ax.plot(xs, dice, "o-", color="#1f77b4", lw=2.0, label="Dice")
        ax.plot(xs, bf1, "s--", color="#d62728", lw=1.8, label="BF1@2px")
        ax.set_title(param)
        ax.grid(alpha=0.25)
        ax.legend(frameon=True, fontsize=8)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate IEEE TGRS publication figures from Steps 2-6 outputs.")
    parser.add_argument("--step2-dir", type=Path, required=True)
    parser.add_argument("--pv01-rooftop-dir", type=Path, default=None)
    parser.add_argument("--pv03-ground-dir", type=Path, default=None)
    parser.add_argument("--pv03-rooftop-dir", type=Path, default=None)
    parser.add_argument("--pv08-ground-dir", type=Path, default=None)
    parser.add_argument("--step6-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/tgrs_figures"))
    args = parser.parse_args()

    s2_json = args.step2_dir / "step2_pv08_ablation_summary.json"
    if s2_json.is_file():
        s2 = read_json(s2_json)
        plot_fig3_stepwise_ablation(s2_json, args.out_dir / "fig3_stepwise_ablation.png")
        case_files = sorted((args.step2_dir / "fig_assets").glob("pv08_case_*.npz"))
        plot_fig4_same_input_postproc(
            case_files, s2["meta"]["table3_crf_label"], args.out_dir / "fig4_same_input_postproc.png"
        )
        plot_fig2_normal_profiles(
            args.step2_dir / "fig_assets" / "fig2_pv08_normal_profile.json",
            (args.pv01_rooftop_dir / "fig2_pv01_normal_profile.json") if args.pv01_rooftop_dir else None,
            args.out_dir / "fig2_normal_profiles.png",
        )

    ext_map = {}
    if args.pv01_rooftop_dir:
        ext_map["PV01_Rooftop"] = args.pv01_rooftop_dir / "pv01_rooftop_ext_all_summary.json"
    if args.pv03_ground_dir:
        ext_map["PV03_Ground"] = args.pv03_ground_dir / "pv03_ground_ext_batch1_summary.json"
    if args.pv03_rooftop_dir:
        ext_map["PV03_Rooftop"] = args.pv03_rooftop_dir / "pv03_rooftop_ext_all_summary.json"
    if args.pv08_ground_dir:
        ext_map["PV08_Ground"] = args.pv08_ground_dir / "pv08_ground_ext_all_summary.json"
    if ext_map:
        plot_fig6_scene_breakdown(ext_map, args.out_dir / "fig6_scene_breakdown.png")

    if args.step6_dir:
        plot_fig_a1_sensitivity(args.step6_dir / "step6_sensitivity_summary.json", args.out_dir / "fig_a1_sensitivity.png")


if __name__ == "__main__":
    main()
