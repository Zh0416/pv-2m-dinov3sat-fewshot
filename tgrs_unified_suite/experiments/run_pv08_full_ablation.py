"""Full PV08_Ground (544 queries, K=1,3,5, 5 episodes) Publication-Grade Ablation & Sensitivity Suite.

Locks M3 to Standard Guided Filter (CorePV-Final LOCKED_CONFIG, no PBDC) and produces:
  1. Table 1 — Macro Component Progression:
       B0_Naive_Proto -> B1_M1_Only -> B2_M1_M2 -> B3_CorePV_Final (M1 + M2 + Standard GF)
  2. Table 2 — Fine-Grained Single-Factor Design Choices (one-at-a-time on CorePV-Final):
       - Feature layers : Feat_LastLayer (Block 23) vs 4-Layer Mean (Blocks 20-23)
       - Scale fusion   : Scale_CoarseOnly (omega=0), Scale_FineOnly (omega=1) vs Dual-Scale (0.75)
       - M1 matching    : Match_GlobalMeanProto, Match_UnweightedTop3 vs Purity-Weighted Top-3
       - Shot agg       : Shot_Mean, Shot_Max vs Geometric Decay (2^-k)
       - Calibration    : Calib_Fixed_0.25, Calib_Fixed_0.35 vs Support LOO Calibration
       - BG asymmetry   : BG_Unify_0.5_0.5, BG_Unify_1.0_1.0 vs (M1=0.5, M2=1.0)
  3. Table 3 & Fig. 1 — Single-Factor Hyperparameter Sensitivity (2x2 curve figure):
       omega in {0.50, 0.625, 0.75, 0.875, 1.00}
       q_b   in {0.85, 0.90, 0.95, 0.975, 0.99}
       lambda_pos in {0.0, 0.20, 0.40, 0.60, 0.80}
       gf_radius  in {4, 6, 8, 10, 12}
  4. Fig. 2 — Qualitative Progression Visuals (RGB+GT -> M1 -> M1+M2 -> CorePV_Final + Zoom).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_erosion
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pvfs.dinov3_backbone import EXPECTED_WEIGHT_SHA_PREFIX, PINNED_COMMIT, resolve_dinov3_weights
from pvfs.io import sha256_file
from tgrs_unified_suite.core import corepv_final as final
from tgrs_unified_suite.core.features_4layer import extract_dinov3_4layer_to_dir, feat_file_path
from tgrs_unified_suite.core.metrics_unified import aggregate_episodes_unified, evaluate_episode_unified
from tgrs_unified_suite.experiments import run_corepv_final as runner
from tgrs_unified_suite.experiments import run_cross_res_100q_minimal_v2 as protocol

BASE = final.LOCKED_CONFIG
SHOTS = (1, 3, 5)
OUTPUT = protocol.OUTPUTS / "pv08_full_ablation"

SENS_GRID: dict[str, tuple[float | int, ...]] = {
    "omega": (0.50, 0.625, 0.75, 0.875, 1.00),
    "q_b": (0.85, 0.90, 0.95, 0.975, 0.99),
    "lambda_pos": (0.0, 0.20, 0.40, 0.60, 0.80),
    "gf_radius": (4, 6, 8, 10, 12),
}


@dataclass(frozen=True)
class AblationSpec:
    name: str
    group: str  # "macro", "design", "sensitivity"
    feature_mode: str = "4layer_mean"
    omega: float = BASE.omega
    q_b: float = BASE.q_b
    lambda_pos: float = BASE.lambda_pos
    gf_radius: int = BASE.gf_radius
    enable_m2: bool = True
    enable_m3: bool = True
    match_mode: str = "purity_top3"   # "purity_top3" | "unweighted_top3" | "mean_proto"
    shot_agg: str = "geometric"       # "geometric" | "mean" | "max"
    calib_mode: str = "loo"           # "loo" | "fixed_0.25" | "fixed_0.35"
    m1_bg_weight: float = 0.5
    m2_bg_weight: float = 1.0


def build_specs() -> list[AblationSpec]:
    specs: list[AblationSpec] = [
        # Table 1: Macro Progression
        AblationSpec(
            "B0_Naive_Proto", "macro",
            feature_mode="last_layer", omega=1.0, enable_m2=False, enable_m3=False,
            match_mode="mean_proto", shot_agg="mean",
        ),
        AblationSpec("B1_M1_Only", "macro", enable_m2=False, enable_m3=False),
        AblationSpec("B2_M1_M2", "macro", enable_m2=True, enable_m3=False),
        AblationSpec("B3_CorePV_Final", "macro", enable_m2=True, enable_m3=True),
        # Table 2: Single-Factor Design Choices
        AblationSpec("Feat_LastLayer", "design", feature_mode="last_layer"),
        AblationSpec("Scale_CoarseOnly", "design", omega=0.0),
        AblationSpec("Scale_FineOnly", "design", omega=1.0),
        AblationSpec("Match_GlobalMeanProto", "design", match_mode="mean_proto"),
        AblationSpec("Match_UnweightedTop3", "design", match_mode="unweighted_top3"),
        AblationSpec("Shot_Mean", "design", shot_agg="mean"),
        AblationSpec("Shot_Max", "design", shot_agg="max"),
        AblationSpec("Calib_Fixed_0.25", "design", calib_mode="fixed_0.25"),
        AblationSpec("Calib_Fixed_0.35", "design", calib_mode="fixed_0.35"),
        AblationSpec("BG_Unify_0.5_0.5", "design", m1_bg_weight=0.5, m2_bg_weight=0.5),
        AblationSpec("BG_Unify_1.0_1.0", "design", m1_bg_weight=1.0, m2_bg_weight=1.0),
    ]
    # Table 3 / Fig 1: Sensitivity (skip default values already covered by B3_CorePV_Final)
    for param, values in SENS_GRID.items():
        for val in values:
            if val == getattr(BASE, param):
                continue
            if param == "omega" and val == 1.0:
                continue  # Already covered by Scale_FineOnly
            if param == "lambda_pos" and val == 0.0:
                specs.append(AblationSpec(f"sens_{param}={val:g}", "sensitivity", lambda_pos=0.0))
                continue
            specs.append(AblationSpec(f"sens_{param}={val:g}", "sensitivity", **{param: val}))
    return specs


def _shot_aggregate(per_shot: list[torch.Tensor], mode: str) -> torch.Tensor:
    if len(per_shot) == 1:
        return per_shot[0]
    stacked = torch.stack(per_shot, dim=0)
    if mode == "geometric":
        ranked = stacked.sort(dim=0, descending=True).values
        decay = ranked.new_tensor([0.5**i for i in range(len(per_shot))])
        return (ranked * (decay / decay.sum())[:, None]).sum(dim=0)
    if mode == "mean":
        return stacked.mean(dim=0)
    if mode == "max":
        return stacked.max(dim=0).values
    raise ValueError(f"Unknown shot_agg {mode!r}")


def _support_contrast_spec(
    query: torch.Tensor, supports: list[final.SupportGrid], spec: AblationSpec
) -> torch.Tensor:
    positive, negative_tops = [], []
    if spec.match_mode == "mean_proto":
        bg_protos = []
        for bank in supports:
            fg_p = F.normalize(bank.tokens[bank.foreground].mean(dim=0, keepdim=True), dim=1, eps=BASE.eps)
            positive.append(final._cosine(query, fg_p).squeeze(1))
            if bank.background.numel():
                bg_protos.append(bank.tokens[bank.background])
        foreground = _shot_aggregate(positive, spec.shot_agg)
        if bg_protos:
            bg_p = F.normalize(torch.cat(bg_protos, dim=0).mean(dim=0, keepdim=True), dim=1, eps=BASE.eps)
            background = final._cosine(query, bg_p).squeeze(1)
        else:
            background = torch.zeros_like(foreground)
        return foreground - spec.m1_bg_weight * background

    for bank in supports:
        fg, bg = bank.foreground, bank.background
        if spec.match_mode == "purity_top3":
            positive.append(
                final.weighted_topk_match(query, bank.tokens[fg], bank.purity[fg], BASE.top_m, eps=BASE.eps)
            )
        elif spec.match_mode == "unweighted_top3":
            ones = torch.ones_like(bank.purity[fg])
            positive.append(final.weighted_topk_match(query, bank.tokens[fg], ones, BASE.top_m, eps=BASE.eps))
        else:
            raise ValueError(f"Unknown match_mode {spec.match_mode!r}")
        if bg.numel():
            negative_tops.append(final._top_values(final._cosine(query, bank.tokens[bg]), BASE.top_m))
    foreground = _shot_aggregate(positive, spec.shot_agg)
    background = (
        final._top_values(torch.cat(negative_tops, dim=1), BASE.top_m).mean(dim=1)
        if negative_tops
        else torch.zeros_like(foreground)
    )
    return foreground - spec.m1_bg_weight * background


def _spatial_loo_spec(bank: final.SupportGrid, grid: int, radius: int, spec: AblationSpec) -> torch.Tensor:
    tokens, fg, bg = bank.tokens, bank.foreground, bank.background
    rows = bank.foreground_stats
    fg_tokens = tokens[fg]
    if spec.match_mode == "mean_proto":
        fg_p = F.normalize(fg_tokens.mean(dim=0, keepdim=True), dim=1, eps=BASE.eps)
        foreground = final._cosine(tokens, fg_p).squeeze(1)
        if not bg.numel():
            return foreground
        bg_p = F.normalize(tokens[bg].mean(dim=0, keepdim=True), dim=1, eps=BASE.eps)
        background = final._cosine(tokens, bg_p).squeeze(1)
        return foreground - spec.m1_bg_weight * background

    sim = final._cosine(tokens, fg_tokens)
    if fg.numel() > 1:
        sim[rows] = sim[rows].masked_fill(~final._distant(rows, fg, grid, radius), -torch.inf)
    weights = bank.purity[fg] if spec.match_mode == "purity_top3" else torch.ones_like(bank.purity[fg])
    foreground = final.weighted_topk_match(tokens, fg_tokens, weights, BASE.top_m, eps=BASE.eps, similarity=sim)
    if not bg.numel():
        return foreground
    sim_bg = final._cosine(tokens, tokens[bg])
    sim_bg[bg] = sim_bg[bg].masked_fill(~final._distant(bg, bg, grid, radius), -torch.inf)
    values = final._top_values(sim_bg, BASE.top_m)
    valid = values.isfinite()
    background = values.masked_fill(~valid, 0).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
    return foreground - spec.m1_bg_weight * background


def _fuse_spec(coarse: torch.Tensor, fine: torch.Tensor, omega: float) -> torch.Tensor:
    if omega == 1.0:
        return fine
    up = F.interpolate(
        coarse.reshape(1, 1, final.COARSE_GRID, final.COARSE_GRID),
        size=(final.FINE_GRID, final.FINE_GRID),
        mode="bilinear",
        align_corners=False,
    ).flatten()
    if omega == 0.0:
        return up
    return omega * fine + (1.0 - omega) * up


def _semantic_score_spec(
    query: final.FeaturePair, banks: tuple, spec: AblationSpec
) -> torch.Tensor:
    fine = _support_contrast_spec(query[1], [b[1] for b in banks], spec) if spec.omega > 0.0 else None
    coarse = _support_contrast_spec(query[0], [b[0] for b in banks], spec) if spec.omega < 1.0 else None
    if fine is None:
        assert coarse is not None
        return _fuse_spec(coarse, torch.zeros(final.FINE_GRID**2, device=coarse.device), 0.0)
    if coarse is None:
        return fine
    return _fuse_spec(coarse, fine, spec.omega)


def _fit_calibration_spec(banks: tuple, spec: AblationSpec) -> final.CalibrationState:
    if spec.calib_mode == "fixed_0.25":
        return final.CalibrationState(0.35, 0.15, 0.20, 0.25, 0.10)
    if spec.calib_mode == "fixed_0.35":
        return final.CalibrationState(0.45, 0.25, 0.20, 0.35, 0.10)

    foreground, background = [], []
    for index, (coarse, fine) in enumerate(banks):
        others = banks[:index] + banks[index + 1 :]
        if others:
            score = _semantic_score_spec((coarse.tokens, fine.tokens), others, spec)
        else:
            c_loo = (
                _spatial_loo_spec(coarse, final.COARSE_GRID, BASE.exclude_radius_coarse, spec)
                if spec.omega < 1.0
                else torch.zeros(final.COARSE_GRID**2, device=fine.tokens.device)
            )
            f_loo = (
                _spatial_loo_spec(fine, final.FINE_GRID, BASE.exclude_radius_fine, spec)
                if spec.omega > 0.0
                else torch.zeros(final.FINE_GRID**2, device=coarse.tokens.device)
            )
            score = _fuse_spec(c_loo, f_loo, spec.omega)
        foreground.append(torch.quantile(score[fine.foreground_stats], BASE.fg_quantile))
        if fine.background.numel():
            background.append(score[fine.background])
    mu_fg = float(torch.stack(foreground).mean())
    mu_bg = float(torch.quantile(torch.cat(background), spec.q_b)) if background else 0.0
    margin = mu_fg - mu_bg
    return final.CalibrationState(
        mu_fg, mu_bg, margin, 0.5 * (mu_fg + mu_bg), max(margin / BASE.calib_logit_span, BASE.min_temp)
    )


@torch.inference_mode()
def _run_m2_spec(
    query_fine: torch.Tensor,
    S_sem: torch.Tensor,
    P_sem: torch.Tensor,
    calib: final.CalibrationState,
    spec: AblationSpec,
) -> tuple[torch.Tensor, bool]:
    if not spec.enable_m2 or spec.lambda_pos == 0.0:
        return P_sem, False
    fg_weight = (2 * P_sem - 1).clamp_min(0)
    bg_weight = (1 - 2 * P_sem).clamp_min(0)
    fg = torch.where(fg_weight > 0)[0]
    bg = torch.where(bg_weight > 0)[0]
    if fg.numel() < BASE.top_m or bg.numel() < BASE.top_m:
        return P_sem, False
    if fg.numel() > BASE.max_pos_seeds:
        fg = fg[fg_weight[fg].topk(BASE.max_pos_seeds).indices]
    if bg.numel() > BASE.max_neg_seeds:
        indices = torch.arange(BASE.max_neg_seeds, device=bg.device) * (bg.numel() - 1) // (BASE.max_neg_seeds - 1)
        bg = bg[indices]

    pos_w, neg_w = fg_weight[fg], bg_weight[bg]
    fg_tok = query_fine[fg]
    fg_sim = final._cosine(query_fine, fg_tok)
    pos = final.weighted_topk_match(query_fine, fg_tok, pos_w, BASE.top_m, eps=BASE.eps, similarity=fg_sim)
    neg = final.weighted_topk_match(query_fine, query_fine[bg], neg_w, BASE.top_m, eps=BASE.eps)
    excluded = ~final._distant(fg, fg, final.FINE_GRID, BASE.exclude_radius_fine)
    loo_pos = final.weighted_topk_match(fg_tok, fg_tok, pos_w, BASE.top_m, excluded, eps=BASE.eps, similarity=fg_sim[fg])
    self_score = pos - spec.m2_bg_weight * neg
    mu_pos, sd_pos = final._weighted_stats(loo_pos - spec.m2_bg_weight * neg[fg], pos_w)
    mu_neg, sd_neg = final._weighted_stats(self_score[bg], neg_w)
    anchor = (mu_pos * sd_neg + mu_neg * sd_pos) / (sd_pos + sd_neg + BASE.eps)
    delta = torch.minimum((self_score - anchor).clamp_min(0), (mu_pos - mu_neg).clamp_min(0))
    recovered = S_sem + spec.lambda_pos * delta
    return calib.probability(recovered), True


def _overlay_tp_fp_fn(rgb: np.ndarray, gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    out = rgb.astype(np.float32) / 255.0
    gt_b = np.asarray(gt) > 0
    pred_b = np.asarray(pred) > 0
    tp, fp, fn = gt_b & pred_b, (~gt_b) & pred_b, gt_b & (~pred_b)
    alpha = 0.48
    out[tp] = (1 - alpha) * out[tp] + alpha * np.array([0.10, 0.85, 0.25], dtype=np.float32)
    out[fp] = (1 - alpha) * out[fp] + alpha * np.array([0.95, 0.18, 0.18], dtype=np.float32)
    out[fn] = (1 - alpha) * out[fn] + alpha * np.array([0.15, 0.45, 0.98], dtype=np.float32)
    return np.clip(out, 0.0, 1.0)


def _overlay_gt_contour(rgb: np.ndarray, gt: np.ndarray) -> np.ndarray:
    out = rgb.astype(np.float32) / 255.0
    gt_b = np.asarray(gt) > 0
    contour = gt_b ^ binary_erosion(gt_b, iterations=2)
    out[contour] = np.array([1.0, 0.92, 0.10], dtype=np.float32)
    return np.clip(out, 0.0, 1.0)


def _dice_val(gt: np.ndarray, pred: np.ndarray) -> float:
    inter = int((gt & pred).sum())
    denom = int(gt.sum()) + int(pred.sum())
    return 1.0 if denom == 0 else (2.0 * inter / denom)


def _crop_box(gt: np.ndarray, size: int = 160) -> tuple[int, int, int, int]:
    h, w = gt.shape
    ys, xs = np.where(gt)
    cy, cx = (h // 2, w // 2) if ys.size == 0 else (int(np.median(ys)), int(np.median(xs)))
    y0 = max(0, min(h - size, cy - size // 2))
    x0 = max(0, min(w - size, cx - size // 2))
    return y0, y0 + size, x0, x0 + size


def render_progression_visual(
    path: Path, rid: str, rgb: np.ndarray, gt: np.ndarray, masks: dict[str, np.ndarray]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    y0, y1, x0, x1 = _crop_box(gt, size=160)
    ov_gt = _overlay_gt_contour(rgb, gt)
    stages = ("B1_M1_Only", "B2_M1_M2", "B3_CorePV_Final")
    titles = {"B1_M1_Only": "M1 Only", "B2_M1_M2": "M1 + M2", "B3_CorePV_Final": "CorePV-Final (+GF)"}
    overlays = {s: _overlay_tp_fp_fn(rgb, gt, masks[s]) for s in stages}
    dices = {s: _dice_val(gt, masks[s]) for s in stages}

    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.6), dpi=150)
    top = [(ov_gt, f"RGB + GT\n{rid}")] + [(overlays[s], f"{titles[s]}\nDice={dices[s]:.4f}") for s in stages]
    for ax, (img, title) in zip(axes[0], top):
        ax.imshow(img)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    bot = [(ov_gt[y0:y1, x0:x1], "Zoom: RGB + GT")] + [(overlays[s][y0:y1, x0:x1], f"Zoom: {titles[s]}") for s in stages]
    for ax, (img, title) in zip(axes[1], bot):
        ax.imshow(img)
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    legend_handles = [
        Patch(color=(0.10, 0.85, 0.25), label="TP (Correct PV)"),
        Patch(color=(0.95, 0.18, 0.18), label="FP (Over-seg)"),
        Patch(color=(0.15, 0.45, 0.98), label="FN (Missed PV)"),
        Patch(color=(1.00, 0.92, 0.10), label="GT Contour"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4, frameon=False, fontsize=9.5)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.07, wspace=0.04, hspace=0.14)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_sensitivity_2x2(results_by_name: dict[str, dict[str, Any]], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8), dpi=180)
    param_meta = [
        ("omega", r"Scale Weight $\omega$", BASE.omega),
        ("q_b", r"Background Quantile $q_b$", BASE.q_b),
        ("lambda_pos", r"M2 Rescue Gain $\lambda_{\mathrm{pos}}$", BASE.lambda_pos),
        ("gf_radius", r"Guided Filter Radius $r$ (px)", BASE.gf_radius),
    ]
    colors = {1: "#1f77b4", 3: "#ff7f0e", 5: "#2ca02c"}

    for ax, (param, xlabel, default_val) in zip(axes.flat, param_meta):
        vals = list(SENS_GRID[param])
        ax2 = ax.twinx()
        for k in SHOTS:
            dices, bf2s = [], []
            for v in vals:
                if v == default_val:
                    key = "B3_CorePV_Final"
                elif param == "omega" and v == 1.0:
                    key = "Scale_FineOnly"
                else:
                    key = f"sens_{param}={v:g}"
                m = results_by_name[key]["shots"][str(k)]["metrics"]
                dices.append(m["dice"])
                bf2s.append(m["boundary_f1"])
            ax.plot(vals, dices, marker="o", lw=2.0, color=colors[k], label=f"K={k} Dice")
            ax2.plot(vals, bf2s, marker="s", lw=1.4, ls="--", alpha=0.75, color=colors[k], label=f"K={k} BF1@2")
        ax.axvline(default_val, color="gray", ls=":", lw=1.4)
        ax.set_xlabel(xlabel, fontsize=10.5)
        ax.set_ylabel("Dice", fontsize=10)
        ax2.set_ylabel("BF1@2", fontsize=10)
        ax.set_xticks(vals)
        ax.grid(True, alpha=0.25)
        ax.set_title(f"Sensitivity to {param} (locked={default_val:g})", fontsize=11)

    h1, l1 = axes[0, 0].get_legend_handles_labels()
    fig.legend(h1, l1, loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.suptitle("PV08_Ground (544 Queries) Single-Factor Hyperparameter Sensitivity", fontsize=13, y=0.98)
    fig.subplots_adjust(left=0.07, right=0.92, top=0.90, bottom=0.10, wspace=0.32, hspace=0.32)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


@torch.inference_mode()
def evaluate_spec(
    spec: AblationSpec,
    episodes_by_k: dict[int, list[dict[str, Any]]],
    evaluation: list[dict[str, Any]],
    feat_store: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]],
    rgb_by_id: dict[str, np.ndarray],
    native_by_id: dict[str, np.ndarray],
    device: str,
    capture_k5_ep0: bool = False,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    query_ids = [row["id"] for row in evaluation]
    store = feat_store[spec.feature_mode]
    gf_cfg = replace(BASE, gf_radius=int(spec.gf_radius))
    shots_out: dict[str, Any] = {}
    k5_ep0_preds: dict[str, np.ndarray] = {}

    for k, episodes in episodes_by_k.items():
        evals = []
        calibs = []
        elapsed = 0.0
        for ep in episodes:
            sid = ep["support_ids"]
            runner.sync(device)
            t0 = time.perf_counter()
            sup_pairs = [(store[rid][0].to(device=device, dtype=torch.float32),
                          store[rid][1].to(device=device, dtype=torch.float32)) for rid in sid]
            banks = final._prepare_supports(sup_pairs, [native_by_id[rid] for rid in sid])
            calib = _fit_calibration_spec(banks, spec)
            runner.sync(device)
            elapsed += time.perf_counter() - t0

            preds: dict[str, np.ndarray] = {}
            triggered = 0
            for rid in query_ids:
                q_c = store[rid][0].to(device=device, dtype=torch.float32)
                q_f = store[rid][1].to(device=device, dtype=torch.float32)
                runner.sync(device)
                t0 = time.perf_counter()
                score = _semantic_score_spec((q_c, q_f), banks, spec)
                p_sem = calib.probability(score)
                p_res, trig = _run_m2_spec(q_f, score, p_sem, calib, spec)
                p_512 = F.interpolate(
                    p_res.reshape(1, 1, final.FINE_GRID, final.FINE_GRID),
                    size=(final.IMAGE_SIZE, final.IMAGE_SIZE),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0]
                if spec.enable_m3:
                    rgb_t = torch.from_numpy(rgb_by_id[rid].copy()).to(device=device, dtype=torch.float32) / 255.0
                    p_final = final.guided_filter_color(p_512, rgb_t, gf_cfg, weight_map=None)
                else:
                    p_final = p_512
                preds[rid] = (p_final >= BASE.threshold).detach().cpu().numpy()
                runner.sync(device)
                elapsed += time.perf_counter() - t0
                triggered += int(trig)

            if capture_k5_ep0 and k == max(episodes_by_k.keys()) and ep["episode"] == 0:
                k5_ep0_preds = preds
            evals.append(evaluate_episode_unified(evaluation, preds, preds))
            calibs.append(
                {
                    "episode": ep["episode"],
                    **asdict(calib),
                    "m2_trigger_percent": 100.0 * triggered / len(evaluation),
                }
            )

        agg = aggregate_episodes_unified(evals, expected_episodes=len(episodes))
        macro = agg["macro"]
        ep_dices = [float(np.mean([v["dice"] for v in ep["sites"].values()])) for ep in evals]
        ms_img = elapsed * 1000.0 / (len(evaluation) * len(episodes))
        shots_out[str(k)] = {
            "metrics": {
                "dice": float(macro["dice"]),
                "dice_std": float(np.std(ep_dices)),
                "iou": float(macro["iou"]),
                "bf1_1px": float(macro["bf1_1px"]),
                "boundary_f1": float(macro["boundary_f1"]),
                "precision": float(macro["precision"]),
                "recall": float(macro["recall"]),
                "small_lt5pct_recall": float(macro["small_lt5pct_recall"]),
                "ms_per_image": ms_img,
            },
            "diagnostics": {
                name: float(np.mean([c[name] for c in calibs])) for name in runner.DIAGNOSTICS
            },
        }
        print(
            f"  [{spec.name:22s}] K={k} | Dice={macro['dice']:.4f} (±{np.std(ep_dices):.4f}) "
            f"| IoU={macro['iou']:.4f} | BF1@2={macro['boundary_f1']:.4f} "
            f"| Sm<5R={macro['small_lt5pct_recall']:.4f} | {ms_img:.2f} ms/img",
            flush=True,
        )
    return {"spec": asdict(spec), "shots": shots_out}, k5_ep0_preds


def build_report(results_by_name: dict[str, dict[str, Any]], n_queries: int, n_small: int, device_name: str) -> str:
    ref = results_by_name["B3_CorePV_Final"]["shots"]
    lines = [
        f"# CorePV-Final Full Ablation & Sensitivity Study on PV08_Ground ({n_queries} Queries)",
        "",
        f"Device: `{device_name}` | Queries: `{n_queries}` (`{n_small}` small <5%) | "
        f"Episodes/shot: `5` | Locked M3: `Standard GF` (no PBDC)",
        "",
        "## Table 1. Macro Component Progression (vs B3_CorePV_Final)",
        "",
        "| K | Stage | Dice (std) | dDice | IoU | BF1@1 | BF1@2 | dBF1@2 | Prec | Rec | Sm<5R | ms/img |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    macro_names = ("B0_Naive_Proto", "B1_M1_Only", "B2_M1_M2", "B3_CorePV_Final")
    for k in SHOTS:
        b = ref[str(k)]["metrics"]
        for name in macro_names:
            m = results_by_name[name]["shots"][str(k)]["metrics"]
            lines.append(
                f"| {k} | {name} | {m['dice']:.4f} ({m['dice_std']:.4f}) | {m['dice'] - b['dice']:+.4f} "
                f"| {m['iou']:.4f} | {m['bf1_1px']:.4f} | {m['boundary_f1']:.4f} "
                f"| {m['boundary_f1'] - b['boundary_f1']:+.4f} | {m['precision']:.4f} | {m['recall']:.4f} "
                f"| {m['small_lt5pct_recall']:.4f} | {m['ms_per_image']:.2f} |"
            )

    lines += [
        "",
        "## Table 2. Single-Factor Design Choices (One-at-a-Time vs B3_CorePV_Final)",
        "",
        "| Variant | K=1 Dice (d) | K=1 BF1@2 | K=3 Dice (d) | K=3 BF1@2 | K=5 Dice (d) | K=5 BF1@2 | Mean dDice | Mean dBF1@2 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    design_names = (
        "B3_CorePV_Final",
        "Feat_LastLayer",
        "Scale_CoarseOnly",
        "Scale_FineOnly",
        "Match_GlobalMeanProto",
        "Match_UnweightedTop3",
        "Shot_Mean",
        "Shot_Max",
        "Calib_Fixed_0.25",
        "Calib_Fixed_0.35",
        "BG_Unify_0.5_0.5",
        "BG_Unify_1.0_1.0",
    )
    for name in design_names:
        row_cells = [name]
        dds, dbs = [], []
        for k in SHOTS:
            b = ref[str(k)]["metrics"]
            m = results_by_name[name]["shots"][str(k)]["metrics"]
            dd = m["dice"] - b["dice"]
            db = m["boundary_f1"] - b["boundary_f1"]
            dds.append(dd)
            dbs.append(db)
            row_cells.append(f"{m['dice']:.4f} ({dd:+.4f})")
            row_cells.append(f"{m['boundary_f1']:.4f}")
        row_cells.append(f"{np.mean(dds):+.4f}")
        row_cells.append(f"{np.mean(dbs):+.4f}")
        lines.append("| " + " | ".join(row_cells) + " |")

    lines += [
        "",
        "## Table 3. Single-Factor Hyperparameter Sensitivity",
        "",
        "| Param | Value | K=1 Dice | K=1 BF1@2 | K=3 Dice | K=3 BF1@2 | K=5 Dice | K=5 BF1@2 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for param, vals in SENS_GRID.items():
        default_val = getattr(BASE, param)
        for v in vals:
            if v == default_val:
                key = "B3_CorePV_Final"
                tag = f"**{v:g}***"
            elif param == "omega" and v == 1.0:
                key = "Scale_FineOnly"
                tag = f"{v:g}"
            else:
                key = f"sens_{param}={v:g}"
                tag = f"{v:g}"
            s = results_by_name[key]["shots"]
            lines.append(
                f"| {param} | {tag} "
                f"| {s['1']['metrics']['dice']:.4f} | {s['1']['metrics']['boundary_f1']:.4f} "
                f"| {s['3']['metrics']['dice']:.4f} | {s['3']['metrics']['boundary_f1']:.4f} "
                f"| {s['5']['metrics']['dice']:.4f} | {s['5']['metrics']['boundary_f1']:.4f} |"
            )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--essd-root", type=Path)
    parser.add_argument("--pv08-lock", type=Path, default=protocol.PV08_LOCK)
    parser.add_argument("--cache-root", type=Path, default=OUTPUT / "features")
    parser.add_argument("--cache-source", type=Path, action="append", default=[])
    parser.add_argument("--source-dir", type=Path, default=OUTPUT / "dinov3_source")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--save-visuals", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")
    torch.set_num_threads(1 if args.device == "cuda" else 4)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device_name = torch.cuda.get_device_name() if args.device == "cuda" else "CPU"

    pv08_spec = next(s for s in protocol.DATASETS if s.key == "pv08")
    lock_sha = sha256_file(args.pv08_lock)
    if lock_sha != runner.LOCK_SHA["pv08"]:
        raise ValueError(f"PV08 split lock SHA-256 mismatch: {lock_sha}")
    query_all, by_id, episodes_all = protocol.load_protocol(pv08_spec, args.pv08_lock)

    if args.smoke:
        if protocol.PV08_SUBSET.is_file():
            picked = protocol._locked_pv08(query_all, episodes_all, args.pv08_lock, protocol.PV08_SUBSET)[:2]
        else:
            picked = query_all[:2]
        episodes_by_k = {1: episodes_all[1][:1], 3: episodes_all[3][:1], 5: episodes_all[5][:1]}
    else:
        picked = query_all
        episodes_by_k = {k: episodes_all[k] for k in SHOTS}

    query_ids = [row["id"] for row in picked]
    support_ids = sorted({rid for eps in episodes_by_k.values() for ep in eps for rid in ep["support_ids"]})
    all_records = [by_id[rid] for rid in dict.fromkeys(query_ids + support_ids)]
    essd = args.essd_root if args.essd_root is not None else protocol.resolve_essd_root()
    subset_root = essd / pv08_spec.folder

    # Ensure both 4-layer mean and single-layer features are cached for all 569 images.
    feat_dir = args.cache_root / "pv08"
    feat_dir.mkdir(parents=True, exist_ok=True)
    needed_keys = {"deep_32", "deep_64", "deep_32_s1", "deep_64_s1"}
    sources = [*args.cache_source, feat_dir, protocol.original.OUTPUT / "features"]
    paths: dict[str, Path] = {}
    missing: list[dict[str, Any]] = []
    for row in all_records:
        rid = row["id"]
        name = feat_file_path(feat_dir, rid).name
        for src in sources:
            cand = src / name
            if cand.is_file():
                payload = runner.load_features(cand)
                if needed_keys <= set(payload.keys()):
                    paths[rid] = cand
                    break
        else:
            missing.append(row)

    print(
        f"[PV08 Full Ablation] Queries={len(query_ids)}, Supports={len(support_ids)}, "
        f"Cache hits={len(paths)}/{len(all_records)}, Extracting={len(missing)}",
        flush=True,
    )
    if missing:
        weights = resolve_dinov3_weights(args.weights)
        w_sha = sha256_file(weights)
        if not w_sha.startswith(EXPECTED_WEIGHT_SHA_PREFIX):
            raise ValueError(f"Unexpected DINOv3 weights SHA-256 {w_sha}")
        extract_dinov3_4layer_to_dir(
            missing,
            subset_root=subset_root,
            feat_dir=feat_dir,
            source_dir=args.source_dir,
            weights_path=weights,
            device=args.device,
            also_save_single_layer=True,
        )
        for row in missing:
            paths[row["id"]] = feat_file_path(feat_dir, row["id"])

    rgb, masks, native = protocol._geometry(pv08_spec, subset_root, all_records, set(query_ids), set(support_ids))
    evaluation = [{**row, "mask": masks[row["id"]]} for row in picked]

    # Pre-encode and normalize tokens once: keep 4layer_mean on GPU in fp16 (~5.7 GB VRAM),
    # keep last_layer on CPU in fp16 (~5.7 GB RAM, used only by B0 and Feat_LastLayer).
    feat_store: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {
        "4layer_mean": {},
        "last_layer": {},
    }
    t_load = time.perf_counter()
    for row in all_records:
        rid = row["id"]
        payload = runner.load_features(paths[rid])
        for mode, dev in (("4layer_mean", args.device), ("last_layer", "cpu")):
            c_key, f_key = final.FEATURE_KEYS[mode]
            c_tok = F.normalize(payload[c_key].to(device=dev, dtype=torch.float32).flatten(1).T.contiguous(), dim=1, eps=BASE.eps).half()
            f_tok = F.normalize(payload[f_key].to(device=dev, dtype=torch.float32).flatten(1).T.contiguous(), dim=1, eps=BASE.eps).half()
            feat_store[mode][rid] = (c_tok, f_tok)
    print(f"[PV08 Full Ablation] Pre-encoded {len(all_records)} feature pairs in {time.perf_counter() - t_load:.1f}s", flush=True)

    specs = build_specs()
    if args.smoke:
        specs = [s for s in specs if s.name in ("B0_Naive_Proto", "B1_M1_Only", "B2_M1_M2", "B3_CorePV_Final", "Shot_Mean")]

    results_by_name: dict[str, dict[str, Any]] = {}
    stage_preds_k5: dict[str, dict[str, np.ndarray]] = {}
    for spec in specs:
        capture = args.save_visuals and spec.name in ("B1_M1_Only", "B2_M1_M2", "B3_CorePV_Final")
        res, ep0_preds = evaluate_spec(
            spec, episodes_by_k, evaluation, feat_store, rgb, native, args.device, capture_k5_ep0=capture
        )
        results_by_name[spec.name] = res
        if capture:
            stage_preds_k5[spec.name] = ep0_preds

    if not args.smoke:
        saved_visuals: list[str] = []
        if args.save_visuals and len(stage_preds_k5) == 3:
            # Pick 6 diverse queries: 2 large/medium high-Dice, 2 small (<5%) high-M2-gain, 2 high-GF-gain.
            rec_by_id = {r["id"]: r for r in evaluation}
            m1_p, m2_p, gf_p = stage_preds_k5["B1_M1_Only"], stage_preds_k5["B2_M1_M2"], stage_preds_k5["B3_CorePV_Final"]
            scored = []
            for rid in query_ids:
                gt = rec_by_id[rid]["mask"]
                d1, d2, d3 = _dice_val(gt, m1_p[rid]), _dice_val(gt, m2_p[rid]), _dice_val(gt, gf_p[rid])
                scored.append((rid, rec_by_id[rid]["target_fraction"], d1, d2, d3))
            regular = sorted([x for x in scored if x[1] >= 0.05], key=lambda x: x[4], reverse=True)
            small = sorted([x for x in scored if x[1] < 0.05 and x[4] > 0.70], key=lambda x: (x[3] - x[2]), reverse=True)
            gf_gain = sorted([x for x in scored if x[4] > 0.75], key=lambda x: (x[4] - x[3]), reverse=True)
            chosen = []
            for pool_list, n_pick, tag in ((regular, 2, "reg"), (small, 2, "small"), (gf_gain, 2, "gfgain")):
                cnt = 0
                for item in pool_list:
                    if item[0] not in {c[0] for c in chosen}:
                        chosen.append((item[0], f"{tag}{cnt + 1}"))
                        cnt += 1
                        if cnt >= n_pick:
                            break
            for rid, tag in chosen:
                out_png = args.output_dir / "visuals" / f"K5_{tag}_{rid}.png"
                render_progression_visual(
                    out_png,
                    rid,
                    rgb[rid],
                    rec_by_id[rid]["mask"],
                    {"B1_M1_Only": m1_p[rid], "B2_M1_M2": m2_p[rid], "B3_CorePV_Final": gf_p[rid]},
                )
                saved_visuals.append(out_png.relative_to(args.output_dir).as_posix())

        sens_png = args.output_dir / "pv08_full_sensitivity_2x2.png"
        plot_sensitivity_2x2(results_by_name, sens_png)

        n_small = sum(1 for r in evaluation if r["target_fraction"] < 0.05)
        report = build_report(results_by_name, len(evaluation), n_small, device_name)
        (args.output_dir / "pv08_full_ablation_report.md").write_text(report, encoding="utf-8")
        payload = {
            "schema": "corepv-pv08-full-ablation-v1",
            "device": device_name,
            "query_count": len(evaluation),
            "small_count": n_small,
            "pv08_lock_sha256": lock_sha,
            "config": asdict(BASE),
            "sensitivity_plot": sens_png.name,
            "visuals": saved_visuals,
            "results": results_by_name,
        }
        (args.output_dir / "pv08_full_ablation_results.json").write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(report, flush=True)
    else:
        print("Smoke test passed cleanly.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
