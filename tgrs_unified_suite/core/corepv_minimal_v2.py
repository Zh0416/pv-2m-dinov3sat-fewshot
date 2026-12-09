"""Locked CorePV-Minimal v2 with soft in-query recovery and two-term PBDC."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
import torch

from pvfs.metrics import BOX_3
from pvfs.modules.deformable_boundary import CROSS_3, DeformableArc, check_topology_preserved
from pvfs.modules.pbdc_boundary import _apply_loop_with_localized_fallback, compute_opponent_color_maps
from tgrs_unified_suite.core import corepv_minimal as v1
from tgrs_unified_suite.core.postproc_baselines import refine_guided_filter


@dataclass(frozen=True)
class CorePVMinimalV2Config(v1.CorePVMinimalConfig):
    omega: float = 0.75
    q_b: float = 0.95
    lambda_pos: float = 0.40
    lambda_s: float = 0.85
    R: int = 6
    enable_m2: bool = True
    refiner_mode: str = "pbdc_v2"

    def __post_init__(self) -> None:
        if (self.omega, self.q_b, self.lambda_pos, self.lambda_s, self.R) != (0.75, 0.95, 0.40, 0.85, 6):
            raise ValueError("CorePV-Minimal v2 uses one locked set of five core parameters")
        if not isinstance(self.R, int):
            raise ValueError("R must be the integer 6")
        if self.refiner_mode not in ("none", "pbdc_v2", "guided_filter"):
            raise ValueError(f"Unknown v2 refiner_mode: {self.refiner_mode}")


LOCKED_CONFIG = CorePVMinimalV2Config()
MAX_STEP = 3


def _weighted_stats(values: torch.Tensor, weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    normalized = weights / weights.sum()
    mean = (normalized * values).sum()
    return mean, (normalized * (values - mean).square()).sum().sqrt()


@torch.inference_mode()
def recover_probability(
    tokens: torch.Tensor,
    score: torch.Tensor,
    semantic: torch.Tensor,
    calibration: v1.MinimalCalibration,
    cfg: CorePVMinimalV2Config = LOCKED_CONFIG,
) -> tuple[torch.Tensor, bool]:
    """Apply the locked B1 recovery update on the original M1 score coordinates."""
    if not cfg.enable_m2:
        return semantic, False

    fg_weight = (2 * semantic - 1).clamp_min(0)
    bg_weight = (1 - 2 * semantic).clamp_min(0)
    fg = torch.where(fg_weight > 0)[0]
    bg = torch.where(bg_weight > 0)[0]
    if fg.numel() < 3 or bg.numel() < 3:
        return semantic, False
    if fg.numel() > 256:
        fg = fg[fg_weight[fg].topk(256).indices]
    if bg.numel() > 1024:
        indices = torch.arange(1024, device=bg.device) * (bg.numel() - 1) // 1023
        bg = bg[indices]

    fg_sim = (tokens @ tokens[fg].T).clamp(-1, 1)
    bg_sim = (tokens @ tokens[bg].T).clamp(-1, 1)
    loo_sim = fg_sim[fg].masked_fill(~v1._far_neighbors(fg, fg, 64, 2), -torch.inf)
    pos = v1._weighted_foreground(fg_sim, fg_weight[fg])
    neg = v1._weighted_foreground(bg_sim, bg_weight[bg])
    loo_pos = v1._weighted_foreground(loo_sim, fg_weight[fg])
    self_score = pos - neg
    mu_pos, sd_pos = _weighted_stats(loo_pos - neg[fg], fg_weight[fg])
    mu_neg, sd_neg = _weighted_stats(self_score[bg], bg_weight[bg])
    anchor = (mu_pos * sd_neg + mu_neg * sd_pos) / (sd_pos + sd_neg + v1.EPS)
    delta = torch.minimum((self_score - anchor).clamp_min(0), (mu_pos - mu_neg).clamp_min(0))
    return calibration.probability(score + cfg.lambda_pos * delta), True


def _edge(
    arc: DeformableArc, displacement: np.ndarray, color: np.ndarray, smooth: np.ndarray,
    proto: np.ndarray, scale: float,
) -> np.ndarray:
    normals = arc.normals_xy
    interface = arc.pts_xy + (displacement[..., None] + 0.5) * normals
    inner = v1._bilinear_color(color, interface - normals)
    outer = v1._bilinear_color(color, interface + normals)
    g = np.linalg.norm(inner - outer, axis=-1) / scale
    phi_in = np.linalg.norm(v1._bilinear_color(smooth, interface - 2 * normals) - proto, axis=-1) / scale
    phi_out = np.linalg.norm(v1._bilinear_color(smooth, interface + 2 * normals) - proto, axis=-1) / scale
    return np.exp(-np.maximum(phi_in - 1.5, 0)**2) * np.tanh(np.sqrt(g * np.maximum(phi_out - phi_in, 0)))


def _utilities(
    arc: DeformableArc, shifts: np.ndarray, prob: np.ndarray, color: np.ndarray, smooth: np.ndarray,
    proto: np.ndarray, scale: float, lambda_s: float,
) -> np.ndarray:
    allowed = (shifts >= -arc.max_inward_safe) & (shifts <= arc.max_outward_safe)
    left, right = np.nonzero(allowed[:, None] & allowed & (np.abs(shifts[:, None] - shifts) <= MAX_STEP))
    a, b = shifts[left], shifts[right]
    u = arc.u_params
    edge = _edge(arc, a[:, None] * (1 - u) + b[:, None] * u, color, smooth, proto, scale)
    zero_edge = _edge(arc, np.zeros_like(u), color, smooth, proto, scale)
    u_corr = arc.corridor_u_param
    delta = a[:, None] * (1 - u_corr) + b[:, None] * u_corr
    inside, dist = arc.corridor_in_m0, arc.corridor_signed_dist
    p = prob[arc.corridor_y, arc.corridor_x]
    adds = (~inside) & (delta > 0) & (dist <= delta)
    removes = inside & (delta < 0) & (dist >= delta)
    resistance = adds @ np.maximum(0.5 - p, 0) + removes @ np.maximum(p - 0.5, 0)
    utility = np.full((len(shifts), len(shifts)), -np.inf)
    utility[left, right] = (edge - zero_edge).sum(1) - lambda_s * resistance
    utility[0, 0] = 0
    return utility


def refine_pbdc_v2(
    mask: np.ndarray, prob: np.ndarray, rgb: np.ndarray, cfg: CorePVMinimalV2Config = LOCKED_CONFIG,
) -> np.ndarray:
    """Refine a coarse mask with directional edge evidence and one-sided semantic resistance."""
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != prob.shape or rgb.shape != (*mask.shape, 3):
        raise ValueError("PBDC requires aligned mask, probability and RGB grids")
    if not mask.any() or mask.all():
        return mask.copy()

    color, smooth = compute_opponent_color_maps(rgb)
    labels, count = ndi.label(mask, structure=BOX_3)
    bg_count = ndi.label(~mask, structure=CROSS_3)[1]
    result = mask.copy()
    shifts = np.r_[0, np.arange(-cfg.R, 0), np.arange(1, cfg.R + 1)]
    pad = cfg.R + 3
    for index, (ys, xs) in enumerate(ndi.find_objects(labels), 1):
        y0, y1 = max(0, ys.start - pad), min(mask.shape[0], ys.stop + pad)
        x0, x1 = max(0, xs.start - pad), min(mask.shape[1], xs.stop + pad)
        roi = np.s_[y0:y1, x0:x1]
        comp = labels[roi] == index
        loops = v1._contour_arcs(comp, mask[roi] & ~comp, (y0, y1, x0, x1), mask.shape, cfg.R)
        if not loops:
            continue
        interior = ndi.distance_transform_edt(np.pad(comp, 1))[1:-1, 1:-1] >= 2
        pixels = smooth[roi][interior if interior.any() else comp]
        proto = np.median(pixels, axis=0)
        scale = max(0.03, 1.4826 * float(np.median(np.linalg.norm(pixels - proto, axis=1))))
        for loop in loops:
            tables = np.stack([
                _utilities(arc, shifts, prob, color, smooth, proto, scale, cfg.lambda_s) for arc in loop.arcs
            ])
            path, arc_scores, gain = v1._closed_dp(tables, shifts)
            if gain > 0:
                updated, _, _, _ = _apply_loop_with_localized_fallback(result[roi], loop, path, arc_scores)
                result[roi] = updated
    return result if check_topology_preserved(mask, result, n_fg_old=count, n_bg_old=bg_count) else mask.copy()


def refine_probability(
    prob: np.ndarray, rgb: np.ndarray, cfg: CorePVMinimalV2Config = LOCKED_CONFIG,
) -> np.ndarray:
    if cfg.refiner_mode == "guided_filter":
        return refine_guided_filter(prob, rgb)
    coarse = prob >= 0.5
    if cfg.refiner_mode == "pbdc_v2":
        return refine_pbdc_v2(coarse, prob, rgb, cfg)
    return coarse


@torch.inference_mode()
def predict(
    query: tuple[torch.Tensor, torch.Tensor], supports: list[tuple[v1.SupportGrid, v1.SupportGrid]],
    calibration: v1.MinimalCalibration, rgb: np.ndarray, cfg: CorePVMinimalV2Config = LOCKED_CONFIG,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Run the complete locked inference path using the established M1 calibration."""
    score, semantic = v1.infer_semantic(query, supports, calibration, cfg)
    recovered, triggered = recover_probability(query[1], score, semantic, calibration, cfg)
    probability = v1.probability_512(recovered)
    return probability, refine_probability(probability, rgb, cfg), triggered
