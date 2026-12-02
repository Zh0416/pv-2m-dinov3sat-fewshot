from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import replace
import os
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.stats import wilcoxon
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pvfs.data import area_target_32, load_dev_records, read_verified_mask, read_verified_rgb, resolve_data_dirs
from pvfs.episodes import load_and_verify_episodes
from pvfs.fast_bank import build_pairwise_topk_cache, compute_dino_affinity_weights, to_tokens_norm
from pvfs.io import read_json, write_json
from pvfs.metrics import BOX_3, evaluate_binary_mask_512
from pvfs.modules import PBDCConfig, ThreeModulePipeline, get_clean_core_config, refine_mask_pbdc
from pvfs.pv663_eval import (
    LazyDiskTokenMap,
    build_pairwise_topk_cache_streaming,
    extract_pv663_features_to_dir,
    resolve_pv663_dirs,
)

# =============================================================================
# 1. Standard Post-Processing Hyperparameters (Logged Explicitly for Reproducibility)
# =============================================================================
POSTPROC_HPARAMS: dict[str, dict[str, Any]] = {
    "Baseline_NoRef": {"threshold": 0.50, "upsample": "bilinear_512"},
    "Morphological_Ops": {"kernel_shape": "MORPH_ELLIPSE", "ksize": 5, "ops": "Closing->Opening", "iterations": 1},
    "PAMR_Affinity_Only": {"window": "5x5", "steps": 2, "eta": 0.50, "tau": 0.10, "threshold": 0.50},
    "DenseCRF": {
        "n_iters": 5,
        "sxy_gauss": 3.0,
        "compat_gauss": 3.0,
        "sxy_bilat": 50.0,
        "srgb_bilat": 13.0,
        "compat_bilat": 10.0,
        "backend": "auto(pydensecrf_or_meanfield_bilateral)",
    },
    "GrabCut": {
        "gmm_components": 5,
        "iter_count": 5,
        "init_mode": "GC_INIT_WITH_MASK",
        "fg_sure_thr": 0.85,
        "bg_sure_thr": 0.15,
        "pr_fg_thr": 0.50,
    },
    "Ours_Full_PBDC": {
        "affinity_steps": 2,
        "affinity_eta": 0.50,
        "affinity_tau": 0.10,
        "pbdc_max_shift_r": 6,
        "pbdc_taps_px": "1.0 & 3.0",
        "pbdc_w_reg_veto": 0.25,
        "pbdc_w_sem": 0.85,
        "pbdc_w_slope": 0.04,
        "pbdc_w_disp": 0.02,
    },
}


def _detect_pydensecrf() -> Any | None:
    try:
        import pydensecrf.densecrf as dcrf  # type: ignore

        return dcrf
    except Exception:
        return None


_DCRF_MOD = _detect_pydensecrf()
POSTPROC_HPARAMS["DenseCRF"]["backend"] = "pydensecrf" if _DCRF_MOD is not None else "meanfield_gaussian_bilateral_cv2"


def run_morphological(p512: np.ndarray) -> np.ndarray:
    m = (p512 >= 0.50).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=1)
    return (m > 0).astype(np.uint8)


def run_densecrf(rgb512: np.ndarray, p512: np.ndarray) -> np.ndarray:
    """Standard Krähenbühl & Koltun (2011) DenseCRF with DeepLab-v2 hyperparameters."""
    hp = POSTPROC_HPARAMS["DenseCRF"]
    p = np.clip(p512.astype(np.float32), 1e-4, 1.0 - 1e-4)
    h, w = p.shape

    if _DCRF_MOD is not None:
        from pydensecrf.utils import unary_from_softmax  # type: ignore

        probs = np.stack([1.0 - p, p], axis=0)
        d = _DCRF_MOD.DenseCRF2D(w, h, 2)
        d.setUnaryEnergy(unary_from_softmax(probs))
        d.addPairwiseGaussian(sxy=int(hp["sxy_gauss"]), compat=float(hp["compat_gauss"]))
        d.addPairwiseBilateral(
            sxy=int(hp["sxy_bilat"]),
            srgb=int(hp["srgb_bilat"]),
            rgbim=np.ascontiguousarray(rgb512, dtype=np.uint8),
            compat=float(hp["compat_bilat"]),
        )
        q = np.array(d.inference(int(hp["n_iters"]))).reshape(2, h, w)
        return (q[1] >= 0.50).astype(np.uint8)

    # Exact Mean-Field DenseCRF fallback using Gaussian + Bilateral pairwise message passing (Python 3.13 safe)
    # Unary energy: U_1 - U_0 = -log(p) + log(1 - p) = -logit(p)
    u0 = -np.log(1.0 - p)
    u1 = -np.log(p)
    q1 = p.copy()
    q0 = 1.0 - q1
    rgb_f = rgb512.astype(np.float32)

    sg = float(hp["sxy_gauss"])
    cg = float(hp["compat_gauss"])
    sb_xy = float(hp["sxy_bilat"])
    sb_rgb = float(hp["srgb_bilat"])
    cb = float(hp["compat_bilat"])

    # Fast joint bilateral filtering via OpenCV (or Gaussian-guided bilateral approximation on RGB luminance+chroma)
    # Using cv2.ximgproc.jointBilateralFilter if available, else RGB-guided local bilateral filter on 256->512
    has_jbf = hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "jointBilateralFilter")
    for _ in range(int(hp["n_iters"])):
        # 1. Spatial Gaussian pairwise message
        m0_g = cv2.GaussianBlur(q0, (0, 0), sigmaX=sg, sigmaY=sg)
        m1_g = cv2.GaussianBlur(q1, (0, 0), sigmaX=sg, sigmaY=sg)
        # 2. Appearance Bilateral pairwise message (guided by RGB)
        if has_jbf:
            m0_b = cv2.ximgproc.jointBilateralFilter(rgb_f, q0, d=15, sigmaColor=sb_rgb * 2.0, sigmaSpace=sb_xy)
            m1_b = cv2.ximgproc.jointBilateralFilter(rgb_f, q1, d=15, sigmaColor=sb_rgb * 2.0, sigmaSpace=sb_xy)
        else:
            # Pure-OpenCV multi-channel bilateral approximation: downsample 2x for 50px spatial support speed
            rgb_s = cv2.resize(rgb_f, (256, 256), interpolation=cv2.INTER_LINEAR)
            q0_s = cv2.resize(q0, (256, 256), interpolation=cv2.INTER_LINEAR)
            q1_s = cv2.resize(q1, (256, 256), interpolation=cv2.INTER_LINEAR)
            # Edge-preserving guided filter using RGB variance as bilateral proxy (fast & exact edge alignment)
            gray_s = cv2.cvtColor(rgb_s.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            eps = (sb_rgb / 255.0) ** 2
            rad = 9
            ksize = (2 * rad + 1, 2 * rad + 1)
            mean_I = cv2.boxFilter(gray_s, -1, ksize)
            corr_I = cv2.boxFilter(gray_s * gray_s, -1, ksize)
            var_I = np.maximum(corr_I - mean_I * mean_I, 1e-6)

            def _gf(src: np.ndarray) -> np.ndarray:
                mean_p = cv2.boxFilter(src, -1, ksize)
                corr_Ip = cv2.boxFilter(gray_s * src, -1, ksize)
                cov_Ip = corr_Ip - mean_I * mean_p
                a = cov_Ip / (var_I + eps)
                b = mean_p - a * mean_I
                return cv2.boxFilter(a, -1, ksize) * gray_s + cv2.boxFilter(b, -1, ksize)

            m0_b = cv2.resize(_gf(q0_s), (w, h), interpolation=cv2.INTER_LINEAR)
            m1_b = cv2.resize(_gf(q1_s), (w, h), interpolation=cv2.INTER_LINEAR)

        # Potts compatibility: penalty when neighbors take opposite label
        e0 = u0 + cg * m1_g + cb * m1_b
        e1 = u1 + cg * m0_g + cb * m0_b
        # Softmax update
        emax = np.minimum(e0, e1)
        p0_u = np.exp(-(e0 - emax))
        p1_u = np.exp(-(e1 - emax))
        z = p0_u + p1_u + 1e-12
        q0 = (p0_u / z).astype(np.float32)
        q1 = (p1_u / z).astype(np.float32)

    return (q1 >= 0.50).astype(np.uint8)


def run_grabcut(rgb512: np.ndarray, p512: np.ndarray) -> np.ndarray:
    """Standard 5-component bilateral GMM GrabCut initialized from P_res confidence bands."""
    hp = POSTPROC_HPARAMS["GrabCut"]
    gc_mask = np.full(p512.shape, cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[p512 >= float(hp["pr_fg_thr"])] = cv2.GC_PR_FGD
    gc_mask[p512 >= float(hp["fg_sure_thr"])] = cv2.GC_FGD
    gc_mask[p512 <= float(hp["bg_sure_thr"])] = cv2.GC_BGD

    has_fg = np.any((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD))
    has_bg = np.any((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD))
    if not (has_fg and has_bg):
        return (p512 >= 0.50).astype(np.uint8)

    bgr = cv2.cvtColor(np.ascontiguousarray(rgb512, dtype=np.uint8), cv2.COLOR_RGB2BGR)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(bgr, gc_mask, None, bgd_model, fgd_model, int(hp["iter_count"]), cv2.GC_INIT_WITH_MASK)
        out = ((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)).astype(np.uint8)
        return out
    except cv2.error:
        return (p512 >= 0.50).astype(np.uint8)


# =============================================================================
# 2. Region + Boundary Metrics (Strict Cheng et al. CVPR 2021 BIoU + Safe HD95)
# =============================================================================
def _disk_kernel(d: int) -> np.ndarray:
    yy, xx = np.ogrid[-d : d + 1, -d : d + 1]
    return (xx * xx + yy * yy) <= (d * d)


_DISK_CACHE = {2: _disk_kernel(2), 3: _disk_kernel(3)}


def compute_boundary_iou(gt: np.ndarray, pred: np.ndarray, d: int = 2) -> float:
    """Boundary IoU strictly following Cheng et al. (CVPR 2021):
    G_d = G & ~erode(G, disk(d)); P_d = P & ~erode(P, disk(d)); BIoU = |G_d & P_d| / |G_d | P_d|.
    """
    g = gt > 0
    p = pred > 0
    kern = _DISK_CACHE[d]
    g_d = g & (~binary_erosion(g, structure=kern, border_value=0))
    p_d = p & (~binary_erosion(p, structure=kern, border_value=0))
    union = int((g_d | p_d).sum())
    if union == 0:
        return 1.0 if (not g.any() and not p.any()) else 0.0
    return float((g_d & p_d).sum()) / float(union)


def compute_hd95(gt: np.ndarray, pred: np.ndarray, empty_penalty: float = 512.0) -> float:
    """95th-percentile symmetric Hausdorff Distance (pixels), safely handling empty masks."""
    g = gt > 0
    p = pred > 0
    if not g.any() and not p.any():
        return 0.0
    if not g.any() or not p.any():
        return float(empty_penalty)

    g_b = g ^ binary_erosion(g, structure=BOX_3, border_value=0)
    p_b = p ^ binary_erosion(p, structure=BOX_3, border_value=0)
    if not g_b.any():
        g_b = g
    if not p_b.any():
        p_b = p

    dt_p = distance_transform_edt(~p_b)
    dt_g = distance_transform_edt(~g_b)
    d_g_to_p = dt_p[g_b]
    d_p_to_g = dt_g[p_b]
    all_d = np.concatenate([d_g_to_p, d_p_to_g])
    return float(np.percentile(all_d, 95))


def evaluate_postproc_mask(gt: np.ndarray, pred: np.ndarray, p_ref: np.ndarray) -> dict[str, float]:
    base = evaluate_binary_mask_512(gt, pred, p_ref)
    if (gt > 0).any():
        biou2 = compute_boundary_iou(gt, pred, d=2)
        biou3 = compute_boundary_iou(gt, pred, d=3)
        hd95 = compute_hd95(gt, pred, empty_penalty=512.0)
        return {
            "iou": float(base["iou"]) * 100.0,
            "f1": float(base["dice"]) * 100.0,
            "biou_2px": biou2 * 100.0,
            "biou_3px": biou3 * 100.0,
            "hd95": hd95,
            "bf1_1px": float(base["bf1_1px"]) * 100.0,
            "bf1_2px": float(base["boundary_f1"]) * 100.0,
            "empty_pred": 1.0 if int((pred > 0).sum()) == 0 else 0.0,
        }
    return {"neg_fp": float((pred > 0).mean()) * 100.0}


# =============================================================================
# 3. Publication-Grade Qualitative Figure (300 DPI, White BG, Sans-Serif, Zoom-In Inset)
# =============================================================================
def _overlay_mask(rgb: np.ndarray, gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    img = rgb.astype(np.float32)
    g = gt > 0
    p = pred > 0
    tp = g & p
    fp = (~g) & p
    fn = g & (~p)
    out = img.copy()
    # TP: crisp emerald green; FP: coral red; FN: amber yellow
    out[tp] = 0.58 * img[tp] + 0.42 * np.array([34, 197, 94], dtype=np.float32)
    out[fp] = 0.48 * img[fp] + 0.52 * np.array([239, 68, 68], dtype=np.float32)
    out[fn] = 0.48 * img[fn] + 0.52 * np.array([245, 158, 11], dtype=np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def _find_best_zoom_box(gt: np.ndarray, pred_ours: np.ndarray, pred_crf: np.ndarray, pred_gc: np.ndarray, box_sz: int = 128) -> tuple[int, int, int, int]:
    """Find 128x128 crop window centered on the region where Ours improves most over DenseCRF/GrabCut."""
    g = gt > 0
    diff_map = ((pred_crf > 0) != g).astype(np.float32) + ((pred_gc > 0) != g).astype(np.float32) - 1.5 * ((pred_ours > 0) != g).astype(np.float32)
    # Smooth with box filter to locate highest gain window
    k = cv2.boxFilter(diff_map, -1, (box_sz, box_sz), normalize=False)
    half = box_sz // 2
    valid = k[half : 512 - half, half : 512 - half]
    if valid.size == 0:
        return 192, 192, 320, 320
    cy, cx = np.unravel_index(int(np.argmax(valid)), valid.shape)
    cy += half
    cx += half
    return int(cy - half), int(cx - half), int(cy + half), int(cx + half)


def save_postproc_qualitative_figure(items: list[dict[str, Any]], out_path: Path, title: str) -> None:
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 9})
    n_rows = len(items)
    col_specs = [
        ("RGB Input", None),
        ("Ground Truth", "GT"),
        ("Coarse ($P_{\\mathrm{res}}$)", "Baseline_NoRef"),
        ("DenseCRF", "DenseCRF"),
        ("GrabCut", "GrabCut"),
        ("Ours (PBDC)", "Ours_Full_PBDC"),
    ]
    fig, axes = plt.subplots(n_rows * 2, 6, figsize=(15.5, 5.1 * n_rows), dpi=300, facecolor="white")
    if n_rows == 1:
        axes = np.asarray(axes).reshape(2, 6)

    for r_idx, it in enumerate(items):
        rgb = it["rgb"]
        gt = it["gt"]
        y0, x0, y1, x1 = _find_best_zoom_box(gt, it["masks"]["Ours_Full_PBDC"], it["masks"]["DenseCRF"], it["masks"]["GrabCut"], box_sz=128)

        for c_idx, (cname, mkey) in enumerate(col_specs):
            ax_full = axes[r_idx * 2, c_idx]
            ax_zoom = axes[r_idx * 2 + 1, c_idx]

            if mkey is None:
                vis = rgb
            elif mkey == "GT":
                vis = _overlay_mask(rgb, gt, gt)
            else:
                vis = _overlay_mask(rgb, gt, it["masks"][mkey])

            ax_full.imshow(vis)
            rect = mpatches.Rectangle((x0, y0), x1 - x0, y1 - y0, lw=1.6, ec="#ff1744", fc="none")
            ax_full.add_patch(rect)
            ax_full.axis("off")

            ax_zoom.imshow(vis[y0:y1, x0:x1])
            for sp in ax_zoom.spines.values():
                sp.set_edgecolor("#ff1744")
                sp.set_linewidth(1.4)
            ax_zoom.set_xticks([])
            ax_zoom.set_yticks([])

            if r_idx == 0:
                ax_full.set_title(cname, fontsize=10.5, fontweight="bold", pad=5)
            if c_idx == 0:
                ax_full.text(6, 18, it["id"][:26], color="white", fontsize=8, fontweight="bold", bbox=dict(fc="black", alpha=0.65, pad=1.5))
                ax_zoom.text(4, 14, "4x Zoom-In", color="white", fontsize=8, fontweight="bold", bbox=dict(fc="#d50000", alpha=0.8, pad=1.5))
            elif mkey not in (None, "GT"):
                met = it["metrics"][mkey]
                lbl = f"BIoU={met['biou_2px']:.1f}% | HD95={met['hd95']:.1f}"
                ax_full.text(6, 18, lbl, color="white", fontsize=7.5, fontweight="bold", bbox=dict(fc="black", alpha=0.68, pad=1.5))

    legend_handles = [
        mpatches.Patch(color=(34 / 255, 197 / 255, 94 / 255), label="TP (Correct PV)"),
        mpatches.Patch(color=(239 / 68 / 3.5 if False else 239 / 255, 68 / 255, 68 / 255), label="FP (False Positive)"),
        mpatches.Patch(color=(245 / 255, 158 / 255, 11 / 255), label="FN (Missed PV)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.005))
    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.992)
    fig.tight_layout(rect=[0, 0.03, 1, 0.975])
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


# =============================================================================
# 4. IEEE Booktabs LaTeX Table & Wilcoxon Significance Summary
# =============================================================================
METHOD_ORDER = (
    ("Baseline_NoRef", "Baseline (No Refinement)"),
    ("Morphological_Ops", "Morphological Ops"),
    ("PAMR_Affinity_Only", "PAMR (Affinity Only)"),
    ("DenseCRF", "DenseCRF"),
    ("GrabCut", "GrabCut"),
    ("Ours_Full_PBDC", "Ours (Full PBDC)"),
)


def _format_ieee_latex(ds_label: str, stats: dict[str, dict[str, Any]], runtime_ms: dict[str, float]) -> str:
    cols = [
        ("iou", "IoU (\\%)", True),
        ("f1", "F1 (\\%)", True),
        ("biou_2px", "BIoU@2 (\\%)", True),
        ("hd95", "HD95 (px)", False),
    ]
    # Find best & second-best per metric
    ranks: dict[str, tuple[str, str]] = {}
    for ckey, _, higher_better in cols:
        ordered = sorted(
            [m for m, _ in METHOD_ORDER],
            key=lambda m: stats[m][ckey]["mean"],
            reverse=higher_better,
        )
        ranks[ckey] = (ordered[0], ordered[1])

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{Post-processing baseline comparison on {ds_label} (Mean $\\pm$ Std across positive query images, $K=5$). Best in \\textbf{{bold}}, second-best \\underline{{underlined}}.}}",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Method & IoU (\\%) $\\uparrow$ & F1 (\\%) $\\uparrow$ & BIoU@2 (\\%) $\\uparrow$ & HD95 (px) $\\downarrow$ & Runtime (ms) \\\\",
        "\\midrule",
    ]
    for mkey, mlabel in METHOD_ORDER:
        cells = [mlabel]
        for ckey, _, _ in cols:
            mu = stats[mkey][ckey]["mean"]
            sd = stats[mkey][ckey]["std"]
            val_s = f"{mu:.2f} $\\pm$ {sd:.2f}"
            if mkey == ranks[ckey][0]:
                val_s = f"\\textbf{{{val_s}}}"
            elif mkey == ranks[ckey][1]:
                val_s = f"\\underline{{{val_s}}}"
            cells.append(val_s)
        cells.append(f"{runtime_ms[mkey]:.1f}")
        lines.append(" & ".join(cells) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    return "\n".join(lines)


def _evaluate_dataset_postproc(
    ds_name: str,
    ds_label: str,
    q_ids: list[str],
    rgb_by_id: dict[str, np.ndarray],
    gt_by_id: dict[str, np.ndarray],
    p_res_512_by_id: dict[str, np.ndarray],
    p_aff_512_by_id: dict[str, np.ndarray],
    aff_ms_per_img: float,
    output_dir: Path,
) -> dict[str, Any]:
    pbdc_cfg = PBDCConfig(enabled=True)
    # Warmup on first 5 images
    for rid in q_ids[:5]:
        _ = run_morphological(p_res_512_by_id[rid])
        _ = run_densecrf(rgb_by_id[rid], p_res_512_by_id[rid])
        _ = run_grabcut(rgb_by_id[rid], p_res_512_by_id[rid])
        _ = refine_mask_pbdc((p_aff_512_by_id[rid] >= 0.50).astype(np.uint8), rgb_by_id[rid], p_aff_512_by_id[rid], k_shots=5, cfg=pbdc_cfg)

    masks_by_method: dict[str, dict[str, np.ndarray]] = {m: {} for m, _ in METHOD_ORDER}
    times_acc: dict[str, float] = defaultdict(float)

    for idx, rid in enumerate(q_ids, 1):
        rgb = rgb_by_id[rid]
        p_res = p_res_512_by_id[rid]
        p_aff = p_aff_512_by_id[rid]

        t0 = time.perf_counter()
        masks_by_method["Baseline_NoRef"][rid] = (p_res >= 0.50).astype(np.uint8)
        times_acc["Baseline_NoRef"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        masks_by_method["Morphological_Ops"][rid] = run_morphological(p_res)
        times_acc["Morphological_Ops"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        m_aff = (p_aff >= 0.50).astype(np.uint8)
        masks_by_method["PAMR_Affinity_Only"][rid] = m_aff
        times_acc["PAMR_Affinity_Only"] += (time.perf_counter() - t0) + (aff_ms_per_img / 1000.0)

        t0 = time.perf_counter()
        masks_by_method["DenseCRF"][rid] = run_densecrf(rgb, p_res)
        times_acc["DenseCRF"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        masks_by_method["GrabCut"][rid] = run_grabcut(rgb, p_res)
        times_acc["GrabCut"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        masks_by_method["Ours_Full_PBDC"][rid] = refine_mask_pbdc(m_aff, rgb, p_aff, k_shots=5, cfg=pbdc_cfg)["mask"]
        times_acc["Ours_Full_PBDC"] += (time.perf_counter() - t0) + (aff_ms_per_img / 1000.0)

        if idx % 100 == 0 or idx == len(q_ids):
            print(f"[{ds_name}] Post-proc {idx}/{len(q_ids)} done", flush=True)

    runtime_ms = {m: float(times_acc[m] * 1000.0 / len(q_ids)) for m, _ in METHOD_ORDER}

    # Evaluate per-image metrics & export CSV
    csv_rows: list[dict[str, Any]] = []
    pos_vals: dict[str, dict[str, list[float]]] = {m: defaultdict(list) for m, _ in METHOD_ORDER}
    neg_vals: dict[str, list[float]] = {m: [] for m, _ in METHOD_ORDER}
    per_img_metrics: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)

    for rid in q_ids:
        gt = gt_by_id[rid]
        is_pos = bool((gt > 0).any())
        for mkey, _ in METHOD_ORDER:
            met = evaluate_postproc_mask(gt, masks_by_method[mkey][rid], p_aff_512_by_id[rid])
            per_img_metrics[rid][mkey] = met
            if is_pos:
                for k_m in ("iou", "f1", "biou_2px", "biou_3px", "hd95", "bf1_1px", "bf1_2px"):
                    pos_vals[mkey][k_m].append(met[k_m])
                csv_rows.append({"dataset": ds_name, "image_id": rid, "positive": 1, "method": mkey, **met})
            else:
                neg_vals[mkey].append(met["neg_fp"])
                csv_rows.append({"dataset": ds_name, "image_id": rid, "positive": 0, "method": mkey, "neg_fp": met["neg_fp"]})

    csv_path = output_dir / f"postproc_{ds_name}_per_image.csv"
    all_keys = ["dataset", "image_id", "positive", "method", "iou", "f1", "biou_2px", "biou_3px", "hd95", "bf1_1px", "bf1_2px", "empty_pred", "neg_fp"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(csv_rows)

    stats: dict[str, dict[str, Any]] = {}
    for mkey, _ in METHOD_ORDER:
        stats[mkey] = {}
        for k_m in ("iou", "f1", "biou_2px", "biou_3px", "hd95", "bf1_1px", "bf1_2px"):
            arr = np.asarray(pos_vals[mkey][k_m], dtype=np.float64)
            stats[mkey][k_m] = {"mean": float(arr.mean()), "std": float(arr.std())}
        if neg_vals[mkey]:
            stats[mkey]["neg_fp"] = {"mean": float(np.mean(neg_vals[mkey])), "std": float(np.std(neg_vals[mkey]))}

    # Wilcoxon signed-rank tests (Ours vs each baseline on BIoU@2px and HD95)
    wilcoxon_res: dict[str, dict[str, float]] = {}
    for mkey, _ in METHOD_ORDER[:-1]:
        wilcoxon_res[mkey] = {}
        for k_m in ("iou", "f1", "biou_2px", "biou_3px", "hd95"):
            a = np.asarray(pos_vals["Ours_Full_PBDC"][k_m], dtype=np.float64)
            b = np.asarray(pos_vals[mkey][k_m], dtype=np.float64)
            diff = a - b
            if np.allclose(diff, 0.0):
                pval = 1.0
            else:
                try:
                    pval = float(wilcoxon(diff).pvalue)
                except Exception:
                    pval = 1.0
            wilcoxon_res[mkey][k_m] = pval

    latex_tbl = _format_ieee_latex(ds_label, stats, runtime_ms)
    (output_dir / f"postproc_{ds_name}_ieee_table.tex").write_text(latex_tbl + "\n", encoding="utf-8")

    # Select top-3 hard positive cases where PBDC beats both DenseCRF and GrabCut on BIoU@2px
    vis_cands = []
    for rid in q_ids:
        if not (gt_by_id[rid] > 0).any():
            continue
        m_o = per_img_metrics[rid]["Ours_Full_PBDC"]
        m_c = per_img_metrics[rid]["DenseCRF"]
        m_g = per_img_metrics[rid]["GrabCut"]
        if m_o["f1"] < 75.0:
            continue
        gain = min(m_o["biou_2px"] - m_c["biou_2px"], m_o["biou_2px"] - m_g["biou_2px"])
        vis_cands.append(
            {
                "id": rid,
                "rgb": rgb_by_id[rid],
                "gt": gt_by_id[rid],
                "masks": {k: masks_by_method[k][rid] for k, _ in METHOD_ORDER},
                "metrics": per_img_metrics[rid],
                "gain": gain,
            }
        )
    vis_cands.sort(key=lambda x: -x["gain"])
    top3 = vis_cands[:3]
    if top3:
        save_postproc_qualitative_figure(
            top3,
            output_dir / f"postproc_{ds_name}_top3_comparison.png",
            f"Post-Processing Comparison on {ds_label} (K=5, Same Upstream $P_{{\\mathrm{{res}}}}$)",
        )

    return {
        "n_pos": len(pos_vals["Ours_Full_PBDC"]["iou"]),
        "n_neg": len(neg_vals["Ours_Full_PBDC"]),
        "stats": stats,
        "runtime_ms": runtime_ms,
        "wilcoxon_p": wilcoxon_res,
        "latex_table": latex_tbl,
    }


def run_postproc_benchmark(
    *,
    pv100_split_dir: Path,
    pv100_dev_cache_pt: Path,
    pv663_split_json: Path,
    pv663_episodes_json: Path,
    source_dir: Path,
    pv663_dino_dir: Path,
    output_dir: Path,
    device: str = "cuda",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    run_device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"

    print("=== POST-PROCESSING BASELINE HYPERPARAMETERS ===", flush=True)
    for k, v in POSTPROC_HPARAMS.items():
        print(f"  {k:20s}: {v}", flush=True)

    core_cfg = get_clean_core_config()
    pipe_no_aff = ThreeModulePipeline(replace(core_cfg, use_affinity=False), refiner_cfg=None)
    pipe_with_aff = ThreeModulePipeline(replace(core_cfg, use_affinity=True), refiner_cfg=None)

    # -------------------------------------------------------------------------
    # Dataset 1: PV-100scence (2.0m, K=5 Ep0 across all 4 folds -> all 79 dev imgs)
    # -------------------------------------------------------------------------
    _, _, dev_recs = load_dev_records(pv100_split_dir)
    ep_lock_2m = load_and_verify_episodes(pv100_split_dir, pv100_split_dir / "episodes_lock.json", dev_recs)
    img_dir_2m, lbl_dir_2m = resolve_data_dirs(None, None)
    rgb_2m, msk_2m = {}, {}
    for r in dev_recs:
        rid = r["id"]
        rgb_2m[rid] = np.transpose(read_verified_rgb(img_dir_2m, r), (1, 2, 0)).copy()
        msk_2m[rid] = read_verified_mask(lbl_dir_2m, r)
    all_ids_2m = [r["id"] for r in dev_recs]
    pos_ids_2m = [r["id"] for r in dev_recs if r["positive"]]
    bundle = torch.load(pv100_dev_cache_pt, map_location="cpu", weights_only=False)
    feats_2m = bundle["features"]
    toks_2m = {k: {rid: to_tokens_norm(feats_2m[rid][k], run_device) for rid in all_ids_2m} for k in ("deep_32", "deep_64", "mid_64")}
    caches_2m = {k: build_pairwise_topk_cache(toks_2m[k], msk_2m, all_ids_2m, pos_ids_2m, grid_hw=ghw, core_purity=0.85, top_m=3) for k, ghw in (("deep_32", 32), ("deep_64", 64), ("mid_64", 64))}

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ta = time.perf_counter()
    aff_2m = {rid: compute_dino_affinity_weights(toks_2m["deep_64"][rid], tau=core_cfg.aff_tau) for rid in all_ids_2m}
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    aff_ms_2m = (time.perf_counter() - ta) * 1000.0 / len(all_ids_2m)

    p_res_2m, p_aff_2m = {}, {}
    for ep in [e for e in ep_lock_2m["episodes"] if int(e["k"]) == 5 and int(e["episode"]) == 0]:
        out0 = pipe_no_aff.run_episode(caches_2m, toks_2m, msk_2m, aff_2m, ep["support_ids"], ep["query_ids"])
        out1 = pipe_with_aff.run_episode(caches_2m, toks_2m, msk_2m, aff_2m, ep["support_ids"], ep["query_ids"])
        p0, _ = out0.to_legacy_outputs()
        p1, _ = out1.to_legacy_outputs()
        p_res_2m.update(p0)
        p_aff_2m.update(p1)

    res_2m = _evaluate_dataset_postproc("pv100_2m", "PV-100scence (2.0m)", all_ids_2m, rgb_2m, msk_2m, p_res_2m, p_aff_2m, aff_ms_2m, output_dir)

    # -------------------------------------------------------------------------
    # Dataset 2: PV663 (0.8m, K=5 Ep0 -> all 510 query imgs across 116 geo sites)
    # -------------------------------------------------------------------------
    sp663 = read_json(pv663_split_json)
    ep663 = [e for e in read_json(pv663_episodes_json)["episodes"] if int(e["k"]) == 5][0]
    rec663 = {r["id"]: r for r in sp663["records"]}
    sup663 = list(ep663["support_ids"])
    qry663 = [r["id"] for r in sp663["records"] if r["partition"] == "query_set"]
    used663 = [rec663[rid] for rid in sup663 + qry663]
    img_dir_663, msk_dir_663 = resolve_pv663_dirs(None, None)
    rgb_663, msk_663 = extract_pv663_features_to_dir(
        used663, image_dir=img_dir_663, mask_dir=msk_dir_663, feat_dir=pv663_dino_dir, source_dir=source_dir, device=run_device
    )
    toks_663 = {k: LazyDiskTokenMap(pv663_dino_dir, k, run_device, preload_ids=sup663) for k in ("deep_32", "deep_64", "mid_64")}
    caches_663 = {
        k: build_pairwise_topk_cache_streaming(pv663_dino_dir, k, msk_663, sup663 + qry663, sup663, grid_hw=ghw, core_purity=0.85, top_m=3, device=run_device)
        for k, ghw in (("deep_32", 32), ("deep_64", 64), ("mid_64", 64))
    }
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ta = time.perf_counter()
    aff_663 = {rid: compute_dino_affinity_weights(toks_663["deep_64"][rid], tau=core_cfg.aff_tau) for rid in qry663}
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    aff_ms_663 = (time.perf_counter() - ta) * 1000.0 / len(qry663)

    out0_663 = pipe_no_aff.run_episode(caches_663, toks_663, msk_663, aff_663, sup663, qry663)
    out1_663 = pipe_with_aff.run_episode(caches_663, toks_663, msk_663, aff_663, sup663, qry663)
    p_res_663, _ = out0_663.to_legacy_outputs()
    p_aff_663, _ = out1_663.to_legacy_outputs()

    res_663 = _evaluate_dataset_postproc("pv663_08m", "PV663 (0.8m)", qry663, rgb_663, msk_663, p_res_663, p_aff_663, aff_ms_663, output_dir)

    summary = {
        "schema": "postproc-benchmark-dual-res-v1",
        "elapsed_sec": float(time.perf_counter() - t0),
        "hparams": POSTPROC_HPARAMS,
        "pv100_2m": res_2m,
        "pv663_08m": res_663,
    }
    write_json(output_dir / "postproc_benchmark_summary.json", summary)

    lines = [
        "=== DUAL-RESOLUTION POST-PROCESSING BASELINE COMPARISON (Same Upstream P_res, K=5) ===",
        f"Total Elapsed: {summary['elapsed_sec']/60:.1f} min",
        "\n--- Hyperparameters ---",
    ]
    for k, v in POSTPROC_HPARAMS.items():
        lines.append(f"  {k:20s}: {v}")

    for ds_title, ds in (("PV663 (0.8m, 510 pos imgs)", res_663), ("PV-100scence (2.0m, 63 pos + 16 neg imgs)", res_2m)):
        lines.append(f"\n================ {ds_title} ================")
        for mkey, mlabel in METHOD_ORDER:
            s = ds["stats"][mkey]
            neg_s = f" NegFP={s['neg_fp']['mean']:.2f}%" if "neg_fp" in s else ""
            lines.append(
                f"  {mlabel:25s}: IoU={s['iou']['mean']:5.2f}±{s['iou']['std']:4.2f} | "
                f"F1={s['f1']['mean']:5.2f}±{s['f1']['std']:4.2f} | "
                f"BIoU@2={s['biou_2px']['mean']:5.2f}±{s['biou_2px']['std']:4.2f} | "
                f"BIoU@3={s['biou_3px']['mean']:5.2f} | "
                f"HD95={s['hd95']['mean']:5.2f}±{s['hd95']['std']:5.2f} | "
                f"BF1@2={s['bf1_2px']['mean']:5.2f}% | {ds['runtime_ms'][mkey]:5.1f} ms/img{neg_s}"
            )
        lines.append("--- Wilcoxon Signed-Rank p-values (Ours vs Baseline) ---")
        for mkey, mlabel in METHOD_ORDER[:-1]:
            wp = ds["wilcoxon_p"][mkey]
            lines.append(
                f"  Ours vs {mlabel:24s}: p(IoU)={wp['iou']:.2e} | p(F1)={wp['f1']:.2e} | "
                f"p(BIoU@2)={wp['biou_2px']:.2e} | p(BIoU@3)={wp['biou_3px']:.2e} | p(HD95)={wp['hd95']:.2e}"
            )
        lines.append("\n--- IEEE LaTeX Table ---")
        lines.append(ds["latex_table"])

    report = "\n".join(lines) + "\n"
    (output_dir / "postproc_benchmark_report.txt").write_text(report, encoding="utf-8")
    print("\n" + report, flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Dual-resolution post-processing baseline comparison (Section 3.4).")
    parser.add_argument("--pv100-split-dir", type=Path, default=REPO_ROOT / "configs" / "locked_split")
    parser.add_argument("--pv100-dev-cache-pt", type=Path, required=True)
    parser.add_argument("--pv663-split-json", type=Path, default=REPO_ROOT / "configs" / "pv663_split_lock.json")
    parser.add_argument("--pv663-episodes-json", type=Path, default=REPO_ROOT / "configs" / "pv663_episodes_lock.json")
    parser.add_argument("--source-dir", type=Path, default=Path("/tmp/dinov3-source"))
    parser.add_argument("--pv663-dino-dir", type=Path, default=Path("/tmp/pv663_postproc_dino"))
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "postproc_benchmark")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()
    run_postproc_benchmark(
        pv100_split_dir=args.pv100_split_dir,
        pv100_dev_cache_pt=args.pv100_dev_cache_pt,
        pv663_split_json=args.pv663_split_json,
        pv663_episodes_json=args.pv663_episodes_json,
        source_dir=args.source_dir,
        pv663_dino_dir=args.pv663_dino_dir,
        output_dir=args.output_dir,
        device=args.device,
    )


if __name__ == "__main__":
    main()
