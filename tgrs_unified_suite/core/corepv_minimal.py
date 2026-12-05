from __future__ import annotations

from dataclasses import dataclass
import math

import cv2
import numpy as np
from scipy import ndimage as ndi
import torch
from torch.nn import functional as F

from pvfs.metrics import BOX_3
from pvfs.modules.deformable_boundary import (
    CROSS_3,
    DeformableArc,
    DeformableLoop,
    _extract_loop_normals,
    check_topology_preserved,
)
from pvfs.modules.pbdc_boundary import _apply_loop_with_localized_fallback
from tgrs_unified_suite.core.postproc_baselines import refine_guided_filter

EPS = 1e-6
FEATURE_KEYS = ("deep_32_s1", "deep_64_s1")
GRIDS = (32, 64)


@dataclass(frozen=True)
class CorePVMinimalConfig:
    omega: float = 0.75
    q_b: float = 0.95
    lambda_pos: float = 0.40
    lambda_s: float = 0.85
    R: int = 6
    enable_m2: bool = True
    refiner_mode: str = "pbdc_minimal"

    def __post_init__(self) -> None:
        if not 0 <= self.omega <= 1 or not 0 <= self.q_b <= 1:
            raise ValueError("omega and q_b must be in [0, 1]")
        if not math.isfinite(self.lambda_pos) or not math.isfinite(self.lambda_s):
            raise ValueError("lambda_pos and lambda_s must be finite")
        if self.lambda_pos < 0 or self.lambda_s < 0 or not isinstance(self.R, int) or self.R < 1:
            raise ValueError("lambda_pos and lambda_s must be nonnegative and R must be a positive integer")
        if self.refiner_mode not in ("none", "pbdc_minimal", "guided_filter"):
            raise ValueError(f"Unknown refiner_mode: {self.refiner_mode}")


@dataclass(frozen=True)
class MinimalCalibration:
    mu_fg: float
    mu_bg: float
    b: float
    T: float

    def probability(self, score: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid((score - self.b) / self.T)


@dataclass(frozen=True)
class SupportGrid:
    tokens: torch.Tensor       # [grid * grid, channels], row-major (y, x)
    purity: torch.Tensor
    foreground: torch.Tensor   # flat indices with purity > 0
    background: torch.Tensor   # flat indices with purity == 0
    foreground_stats: torch.Tensor


def single_layer_tokens(feature: torch.Tensor, device: torch.device | str) -> torch.Tensor:
    """Flatten a cached [C, H, W] feature map into L2-normalized row-major tokens."""
    tensor = feature.to(device=device, dtype=torch.float32)
    return F.normalize(tensor.flatten(1).T.contiguous(), dim=1, eps=EPS)


def make_support_grid(tokens: torch.Tensor, mask: np.ndarray, grid: int) -> SupportGrid:
    mask_tensor = torch.as_tensor(np.asarray(mask) > 0, device=tokens.device, dtype=torch.float32)
    if mask_tensor.ndim != 2 or any(size % grid for size in mask_tensor.shape) or tokens.shape[0] != grid * grid:
        raise ValueError("Support mask and tokens must align with the feature grid")
    # Pool on the native mask. Area resampling to the encoder input followed by
    # 16x16 pooling is equivalent and preserves fractional boundary occupancy.
    kernel = tuple(size // grid for size in mask_tensor.shape)
    purity = F.avg_pool2d(mask_tensor[None, None], kernel).flatten()
    fg = torch.where(purity > 0)[0]
    bg = torch.where(purity == 0)[0]
    fg_stats = torch.where(purity >= 0.5)[0]
    return SupportGrid(tokens, purity, fg, bg, fg_stats if fg_stats.numel() else fg)


def _far_neighbors(
    rows: torch.Tensor, cols: torch.Tensor, grid: int, radius: int
) -> torch.Tensor:
    dy = (rows[:, None] // grid - cols[None, :] // grid).abs()
    dx = (rows[:, None] % grid - cols[None, :] % grid).abs()
    far = (dy > radius) | (dx > radius)
    return torch.where(far.any(dim=1, keepdim=True), far, rows[:, None] != cols[None, :])


def _weighted_foreground(sim: torch.Tensor, purity: torch.Tensor) -> torch.Tensor:
    if not purity.numel():
        return sim.new_zeros(sim.shape[0])
    rank = (sim.clamp_min(0) * purity).masked_fill(~sim.isfinite(), -torch.inf)
    indices = rank.topk(min(3, purity.numel()), dim=1).indices
    vals = sim.gather(1, indices)
    valid = vals.isfinite()
    weights = purity[indices] * valid
    return (vals.masked_fill(~valid, 0) * weights).sum(dim=1) / (weights.sum(dim=1) + EPS)


def _top_values(sim: torch.Tensor) -> torch.Tensor:
    return sim.topk(min(3, sim.shape[1]), dim=1).values


def _mean_available(values: torch.Tensor) -> torch.Tensor:
    valid = values.isfinite()
    return values.masked_fill(~valid, 0).sum(dim=1) / valid.sum(dim=1).clamp_min(1)


def _match_supports(query: torch.Tensor, supports: list[SupportGrid]) -> torch.Tensor:
    fg_scores = []
    bg_top = []
    for support in supports:
        fg_sim = (query @ support.tokens[support.foreground].T).clamp(-1, 1)
        fg_scores.append(_weighted_foreground(fg_sim, support.purity[support.foreground]))
        if support.background.numel():
            bg_sim = (query @ support.tokens[support.background].T).clamp(-1, 1)
            bg_top.append(_top_values(bg_sim))

    ranked = torch.stack(fg_scores).sort(dim=0, descending=True).values
    decay = ranked.new_tensor([0.5**i for i in range(len(supports))])
    pos = (ranked * (decay / decay.sum())[:, None]).sum(dim=0)
    # The union's top three can be recovered from each support's top three.
    neg = _top_values(torch.cat(bg_top, dim=1)).mean(dim=1) if bg_top else torch.zeros_like(pos)
    return pos - 0.5 * neg


def _self_support_scores(support: SupportGrid, grid: int, radius: int) -> torch.Tensor:
    tokens = support.tokens
    fg = support.foreground
    bg = support.background

    fg_sim = (tokens @ tokens[fg].T).clamp(-1, 1)
    if fg.numel() > 1:
        rows = support.foreground_stats
        fg_sim[rows] = fg_sim[rows].masked_fill(~_far_neighbors(rows, fg, grid, radius), -torch.inf)
    pos = _weighted_foreground(fg_sim, support.purity[fg])
    if not bg.numel():
        return pos

    bg_sim = (tokens @ tokens[bg].T).clamp(-1, 1)
    bg_sim[bg] = bg_sim[bg].masked_fill(~_far_neighbors(bg, bg, grid, radius), -torch.inf)
    return pos - 0.5 * _mean_available(_top_values(bg_sim))


def _fuse(coarse: torch.Tensor, fine: torch.Tensor, omega: float, *, parent_grid: bool = False) -> torch.Tensor:
    coarse_grid = coarse.reshape(1, 1, 32, 32)
    # Nearest implements the exact floor(y/2), floor(x/2) lookup used only for spatial LOO.
    if parent_grid:
        up_coarse = F.interpolate(coarse_grid, size=(64, 64), mode="nearest")
    else:
        up_coarse = F.interpolate(coarse_grid, size=(64, 64), mode="bilinear", align_corners=False)
    return omega * fine + (1 - omega) * up_coarse.flatten()


def _semantic_score(
    query: tuple[torch.Tensor, torch.Tensor],
    supports: list[tuple[SupportGrid, SupportGrid]],
    cfg: CorePVMinimalConfig,
) -> torch.Tensor:
    coarse = _match_supports(query[0], [pair[0] for pair in supports])
    fine = _match_supports(query[1], [pair[1] for pair in supports])
    return _fuse(coarse, fine, cfg.omega)


@torch.inference_mode()
def calibrate_supports(
    supports: list[tuple[SupportGrid, SupportGrid]], cfg: CorePVMinimalConfig
) -> MinimalCalibration:
    if not supports:
        raise ValueError("At least one labeled support is required")
    fg_medians = []
    bg_scores = []
    for index, (coarse, fine) in enumerate(supports):
        remaining = supports[:index] + supports[index + 1:]
        if remaining:
            score = _semantic_score((coarse.tokens, fine.tokens), remaining, cfg)
        else:
            score = _fuse(
                _self_support_scores(coarse, 32, 1),
                _self_support_scores(fine, 64, 2),
                cfg.omega,
                parent_grid=True,
            )
        if not fine.foreground_stats.numel():
            raise ValueError("Each support must have at least one foreground patch")
        fg_medians.append(torch.quantile(score[fine.foreground_stats], 0.5))
        if fine.background.numel():
            bg_scores.append(score[fine.background])

    mu_fg = float(torch.stack(fg_medians).mean())
    mu_bg = float(torch.quantile(torch.cat(bg_scores), cfg.q_b)) if bg_scores else 0.0
    return MinimalCalibration(mu_fg, mu_bg, 0.5 * (mu_fg + mu_bg), max((mu_fg - mu_bg) / (2 * math.log(4)), 0.04))


def _recover(
    tokens: torch.Tensor,
    score: torch.Tensor,
    probability: torch.Tensor,
    calibration: MinimalCalibration,
    cfg: CorePVMinimalConfig,
) -> tuple[torch.Tensor, bool]:
    fg = torch.where(probability >= 0.70)[0]
    bg = torch.where(probability <= 0.30)[0]
    if fg.numel() < 3 or bg.numel() < 3:
        return probability, False

    if fg.numel() > 256:
        fg = fg[score[fg].topk(256).indices]
    if bg.numel() > 1024:
        positions = torch.arange(1024, device=bg.device) * (bg.numel() - 1) // 1023
        bg = bg[positions]

    fg_sim = (tokens @ tokens[fg].T).clamp(-1, 1)
    t_pos = _top_values(fg_sim).mean(dim=1)
    t_neg = _top_values((tokens @ tokens[bg].T).clamp(-1, 1)).mean(dim=1)
    score_self = t_pos - t_neg
    loo_fg_sim = fg_sim[fg].masked_fill(~_far_neighbors(fg, fg, 64, 2), -torch.inf)
    a_pos = torch.quantile(_mean_available(_top_values(loo_fg_sim)) - t_neg[fg], 0.25)
    a_neg = torch.quantile(score_self[bg], 0.95)
    delta = torch.minimum((score_self - (a_pos + a_neg) * 0.5).clamp_min(0), (a_pos - a_neg).clamp_min(0))
    return calibration.probability(score + cfg.lambda_pos * delta), True


def probability_512(probability: torch.Tensor) -> np.ndarray:
    up = F.interpolate(probability.reshape(1, 1, 64, 64), size=(512, 512), mode="bilinear", align_corners=False)
    return up[0, 0].cpu().numpy()


@torch.inference_mode()
def infer_semantic(
    query: tuple[torch.Tensor, torch.Tensor],
    supports: list[tuple[SupportGrid, SupportGrid]],
    calibration: MinimalCalibration,
    cfg: CorePVMinimalConfig,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the semantic score and probability on the 64x64 token grid."""
    score = _semantic_score(query, supports, cfg)
    return score, calibration.probability(score)


@torch.inference_mode()
def recover_probability(
    tokens: torch.Tensor,
    score: torch.Tensor,
    semantic: torch.Tensor,
    calibration: MinimalCalibration,
    cfg: CorePVMinimalConfig,
) -> tuple[torch.Tensor, bool]:
    if not cfg.enable_m2:
        return semantic, False
    return _recover(tokens, score, semantic, calibration, cfg)


def _contour_arcs(
    comp: np.ndarray, other: np.ndarray, bbox: tuple[int, int, int, int], shape: tuple[int, int], radius: int,
) -> list[DeformableLoop]:
    """Construct closed contours with uniform control spacing and disjoint nearest-arc corridors."""
    y0, _, x0, _ = bbox
    h, w = shape
    traced, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    inside = ndi.distance_transform_edt(np.pad(comp, 1))[1:-1, 1:-1]
    outside = ndi.distance_transform_edt(~comp)
    clearance = ndi.distance_transform_edt(~other) if other.any() else np.full(comp.shape, np.inf)
    signed_dt = outside - inside
    arc_index = np.full(comp.shape, -1, dtype=np.int32)
    point_u = np.zeros(comp.shape, dtype=np.float32)
    point_normal = np.zeros((*comp.shape, 2), dtype=np.float32)
    geometry = []
    next_arc = 0

    for contour in traced:
        xy = contour.reshape(-1, 2)
        if len(xy) < 3:
            continue
        steps = np.linalg.norm(np.roll(xy, -1, axis=0) - xy, axis=1)
        distances = np.concatenate(([0.0], np.cumsum(steps)))
        count = int(distances[-1] // 8)
        if count < 3 or len(np.unique(xy, axis=0)) < 3:
            continue

        indices = np.searchsorted(distances, np.arange(count) * 8)
        ends = np.r_[indices[1:], len(xy)]
        normals = _extract_loop_normals(xy, signed_dt)
        arcs = []
        for start, stop in zip(indices, ends):
            pts = xy[start:stop]
            x, y = pts.T
            n = normals[start:stop]
            u = ((distances[start:stop] - distances[start]) / (distances[stop] - distances[start])).astype(np.float32)
            arc_index[y, x] = next_arc
            point_u[y, x] = u
            point_normal[y, x] = n
            arcs.append((next_arc, pts, n, u))
            next_arc += 1
        geometry.append(arcs)

    if not geometry:
        return []
    distance, (near_y, near_x) = ndi.distance_transform_edt(arc_index < 0, return_indices=True)
    ribbon = (distance <= radius + 0.75) & (comp | (clearance > 2.0))
    y, x = np.nonzero(ribbon)
    ny, nx = near_y[y, x], near_x[y, x]
    nearest = arc_index[ny, nx]
    displacement = np.stack((x - nx, y - ny), axis=1)
    offset = (displacement * point_normal[ny, nx]).sum(axis=1)
    interior = comp[y, x]
    offset = np.where(interior, np.minimum(offset - 0.5, -0.01), np.maximum(offset, 0.01))
    order = np.argsort(nearest, kind="stable")
    partitions = np.searchsorted(nearest[order], np.arange(next_arc + 1))
    loops = []
    for specs in geometry:
        arcs = []
        for i, (arc_id, pts, n, u) in enumerate(specs):
            indices = order[partitions[arc_id]:partitions[arc_id + 1]]
            arc_inside = interior[indices]
            arc_offset = offset[indices]
            x_local, y_local = pts.T
            xy = pts.astype(np.float32) + np.array([x0, y0], dtype=np.float32)
            border = np.minimum(xy, np.array([w - 1, h - 1]) - xy).min()
            max_out = min(radius, max(0.0, clearance[y_local, x_local].min() - 2.0), border)
            max_in = min(radius, (-arc_offset[arc_inside]).max(initial=0))
            arcs.append(DeformableArc(
                i, i, (i + 1) % len(specs), xy, n, u,
                y[indices] + y0, x[indices] + x0, point_u[ny[indices], nx[indices]],
                arc_offset, arc_inside, max_in, max_out,
            ))
        loops.append(DeformableLoop(
            0, len(loops), True, len(arcs), np.zeros(len(arcs), dtype=bool), arcs, bbox,
            sum(len(arc.pts_xy) for arc in arcs),
        ))
    return loops


def _bilinear_color(colors: np.ndarray, xy: np.ndarray) -> np.ndarray:
    height, width = colors.shape[:2]
    x, y = np.moveaxis(np.clip(xy, 0, [width - 1, height - 1]), -1, 0)
    return np.stack([ndi.map_coordinates(channel, [y, x], order=1) for channel in colors.transpose(2, 0, 1)], axis=-1)


def _edge_evidence(
    arc: DeformableArc,
    displacement: np.ndarray,
    colors: np.ndarray,
    smooth: np.ndarray,
    prototype: np.ndarray,
    scale: float,
) -> np.ndarray:
    normals = arc.normals_xy
    interface = arc.pts_xy + (displacement[..., None] + 0.5) * normals
    inner = _bilinear_color(colors, interface - normals)
    outer = _bilinear_color(colors, interface + normals)
    g = np.linalg.norm(inner - outer, axis=-1) / scale
    phi_in = np.linalg.norm(_bilinear_color(smooth, interface - 2 * normals) - prototype, axis=-1) / scale
    phi_out = np.linalg.norm(_bilinear_color(smooth, interface + 2 * normals) - prototype, axis=-1) / scale
    return np.exp(-np.maximum(phi_in - 1.5, 0) ** 2) * np.tanh(0.5 * np.sqrt(g * np.maximum(phi_out - phi_in, 0)))


def _arc_utilities(
    arc: DeformableArc,
    shifts: np.ndarray,
    prob: np.ndarray,
    colors: np.ndarray,
    smooth: np.ndarray,
    prototype: np.ndarray,
    scale: float,
    lambda_s: float,
) -> np.ndarray:
    allowed = (shifts >= -arc.max_inward_safe) & (shifts <= arc.max_outward_safe)
    left, right = np.nonzero(allowed[:, None] & allowed & (np.abs(shifts[:, None] - shifts) <= 3))
    a, b = shifts[left], shifts[right]
    u = arc.u_params
    delta = a[:, None] * (1 - u) + b[:, None] * u
    edge = _edge_evidence(arc, delta, colors, smooth, prototype, scale)
    baseline = _edge_evidence(arc, np.zeros_like(u), colors, smooth, prototype, scale)
    corr_u = arc.corridor_u_param
    corr_delta = a[:, None] * (1 - corr_u) + b[:, None] * corr_u
    inside = arc.corridor_in_m0
    signed_dist = arc.corridor_signed_dist
    p = prob[arc.corridor_y, arc.corridor_x]
    added = (~inside) & (corr_delta > 0) & (signed_dist <= corr_delta)
    removed = inside & (corr_delta < 0) & (signed_dist >= corr_delta)
    resistance = added @ np.maximum(0.5 - p, 0) + removed @ np.maximum(p - 0.5, 0)
    table = np.full((len(shifts), len(shifts)), -np.inf)
    table[left, right] = (edge - baseline).sum(axis=1) - lambda_s * resistance - 0.04 * np.abs(b - a)
    table[0, 0] = 0.0
    return table


def _closed_dp(tables: np.ndarray, shifts: np.ndarray) -> tuple[list[int], np.ndarray, float]:
    """Exact max-sum DP, keeping all start states in parallel until closing the loop."""
    n_arcs, n_states, _ = tables.shape
    states = np.arange(n_states)
    scores = np.full((n_states, n_states), -np.inf)
    scores[states, states] = 0
    parents = np.empty((n_arcs - 1, n_states, n_states), dtype=np.int32)
    for arc_index, table in enumerate(tables[:-1]):
        candidates = scores[:, :, None] + table
        parents[arc_index] = np.argmax(candidates, axis=1)
        scores = candidates[states[:, None], parents[arc_index], states]
    closed = scores + tables[-1].T
    start, end = np.unravel_index(np.argmax(closed), closed.shape)
    state_path = [int(end)]
    for parent in parents[::-1]:
        state_path.append(int(parent[start, state_path[-1]]))
    path = np.array(state_path[::-1])
    arc_scores = tables[np.arange(n_arcs), path, np.roll(path, -1)]
    return shifts[path].tolist(), arc_scores, float(closed[start, end])


def refine_pbdc_minimal(
    mask: np.ndarray,
    prob: np.ndarray,
    rgb: np.ndarray,
    cfg: CorePVMinimalConfig = CorePVMinimalConfig(),
) -> np.ndarray:
    """Refine an existing mask using only directional evidence, semantics and slope."""
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != prob.shape or rgb.shape != (*mask.shape, 3):
        raise ValueError("PBDC requires aligned mask, probability and RGB grids")
    if not mask.any() or mask.all():
        return mask.copy()

    color = rgb.astype(np.float32)
    if np.issubdtype(rgb.dtype, np.integer) or color.max() > 1:
        color /= 255.0
    red, green, blue = color.transpose(2, 0, 1)
    colors = np.stack((0.299 * red + 0.587 * green + 0.114 * blue, 0.7 * (red - green),
                       0.7 * (blue - 0.5 * (red + green))), axis=-1)
    smooth = ndi.uniform_filter(colors, size=(3, 3, 1))
    labels, count = ndi.label(mask, structure=BOX_3)
    bg_count = ndi.label(~mask, structure=CROSS_3)[1]
    final = mask.copy()
    shifts = np.r_[0, np.arange(-cfg.R, 0), np.arange(1, cfg.R + 1)]

    for comp_id, (ys, xs) in enumerate(ndi.find_objects(labels), 1):
        pad = cfg.R + 3
        y0, y1 = max(0, ys.start - pad), min(mask.shape[0], ys.stop + pad)
        x0, x1 = max(0, xs.start - pad), min(mask.shape[1], xs.stop + pad)
        roi = np.s_[y0:y1, x0:x1]
        comp = labels[roi] == comp_id
        loops = _contour_arcs(comp, mask[roi] & ~comp, (y0, y1, x0, x1), mask.shape, cfg.R)
        if not loops:
            continue
        core = ndi.distance_transform_edt(np.pad(comp, 1))[1:-1, 1:-1] >= 2
        pixels = smooth[roi][core if core.any() else comp]
        prototype = np.median(pixels, axis=0)
        scale = max(0.03, 1.4826 * float(np.median(np.linalg.norm(pixels - prototype, axis=1))))
        for loop in loops:
            tables = np.stack([
                _arc_utilities(arc, shifts, prob, colors, smooth, prototype, scale, cfg.lambda_s)
                for arc in loop.arcs
            ])
            path, arc_scores, gain = _closed_dp(tables, shifts)
            if gain > 0:
                updated, _, _, _ = _apply_loop_with_localized_fallback(final[roi], loop, path, arc_scores)
                final[roi] = updated

    if check_topology_preserved(mask, final, n_fg_old=count, n_bg_old=bg_count):
        return final
    return mask.copy()


def refine_probability(prob: np.ndarray, rgb: np.ndarray, cfg: CorePVMinimalConfig) -> np.ndarray:
    if cfg.refiner_mode == "guided_filter":
        return refine_guided_filter(prob, rgb)
    mask = prob >= 0.5
    if cfg.refiner_mode == "pbdc_minimal":
        return refine_pbdc_minimal(mask, prob, rgb, cfg)
    return mask
