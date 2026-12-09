"""CorePV-Final inference on cached DINOv3-SAT features and aligned RGB."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
import math
from typing import TypedDict

import numpy as np
from scipy.ndimage import uniform_filter
import torch
from torch.nn import functional as F

COARSE_GRID, FINE_GRID, IMAGE_SIZE = 32, 64, 512
FEATURE_KEYS = {
    "4layer_mean": ("deep_32", "deep_64"),
    "last_layer": ("deep_32_s1", "deep_64_s1"),
}
FeaturePair = tuple[torch.Tensor, torch.Tensor]


@dataclass(frozen=True)
class CorePVFinalConfig:
    # Core hyperparameters. All three are locked for main-table evaluation.
    omega: float = 0.75        # Fine-grid weight in the two-scale semantic score.
    q_b: float = 0.95          # Background calibration quantile.
    lambda_pos: float = 0.40   # Gain of the nonnegative M2 update.

    # Standard color Guided Filter. Its radius equals one fine token stride.
    gf_radius: int = IMAGE_SIZE // FINE_GRID
    gf_eps: float = 1e-3

    # Fixed operators and statistics.
    top_m: int = field(default=3, init=False)  # Number of matches to retain.
    bg_weight: float = field(default=0.5, init=False)  # Background subtraction weight.
    fg_quantile: float = field(default=0.50, init=False)  # Support foreground median.
    calib_logit_span: float = field(default=2.0 * math.log(4.0), init=False)  # Logits for 0.2 and 0.8.
    exclude_radius_fine: int = field(default=2, init=False)  # Two fine tokens.
    exclude_radius_coarse: int = field(default=1, init=False)  # Same footprint on the coarse grid.
    threshold: float = field(default=0.50, init=False)  # Zero-logit decision boundary.

    # Numerical guards and query-seed limits.
    eps: float = field(default=1e-6, init=False)
    min_temp: float = field(default=0.04, init=False)
    max_pos_seeds: int = field(default=256, init=False)
    max_neg_seeds: int = field(default=1024, init=False)

    # Ablation switches. The defaults define CorePV-Final.
    feature_mode: str = "4layer_mean"
    enable_m2: bool = True
    refiner: str = "guided_filter"
    m3_mode: str = "gf"          # "gf" (standard color GF) | "sa_gf" (DINO edge-modulated GF) | "bilinear"
    sa_gf_feat: str = "mid_64"   # "mid_64" | "last_64"
    sa_gf_agg: str = "mean"      # "mean" | "max"

    def __post_init__(self) -> None:
        if not 0 <= self.omega <= 1 or not 0 <= self.q_b <= 1:
            raise ValueError("omega and q_b must be in [0,1]")
        if not math.isfinite(self.lambda_pos) or self.lambda_pos < 0:
            raise ValueError("lambda_pos must be finite and nonnegative")
        if type(self.gf_radius) is not int or self.gf_radius < 1:
            raise ValueError("gf_radius must be a positive integer")
        if not math.isfinite(self.gf_eps) or self.gf_eps <= 0:
            raise ValueError("gf_eps must be finite and positive")
        if self.feature_mode not in FEATURE_KEYS:
            raise ValueError(f"Unknown feature mode {self.feature_mode!r}")
        if self.refiner not in ("guided_filter", "none", "pbdc_v2"):
            raise ValueError(f"Unknown refiner {self.refiner!r}")
        if self.m3_mode not in ("gf", "sa_gf", "bilinear"):
            raise ValueError(f"Unknown m3_mode {self.m3_mode!r}")
        if self.sa_gf_feat not in ("mid_64", "last_64"):
            raise ValueError(f"Unknown sa_gf_feat {self.sa_gf_feat!r}")
        if self.sa_gf_agg not in ("mean", "max"):
            raise ValueError(f"Unknown sa_gf_agg {self.sa_gf_agg!r}")


LOCKED_CONFIG = CorePVFinalConfig()


@dataclass(frozen=True)
class CalibrationState:
    mu_fg: float
    mu_bg: float
    margin: float
    b: float
    T: float

    def probability(self, score: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid((score - self.b) / self.T)


@dataclass(frozen=True)
class SupportGrid:
    tokens: torch.Tensor
    purity: torch.Tensor
    foreground: torch.Tensor
    background: torch.Tensor
    foreground_stats: torch.Tensor


@dataclass(frozen=True)
class SupportCache:
    grids: tuple[tuple[SupportGrid, SupportGrid], ...]
    calibration: CalibrationState


class SupportItem(TypedDict):
    features: Mapping[str, torch.Tensor]  # Cached [C, grid, grid] feature maps.
    mask: np.ndarray  # Native-resolution binary support mask.


class QueryItem(TypedDict):
    features: Mapping[str, torch.Tensor]
    rgb_512: np.ndarray  # Aligned [512, 512, 3] in RGB order.


def encode_features(features: Mapping[str, torch.Tensor], cfg: CorePVFinalConfig,
                    device: torch.device | str) -> FeaturePair:
    """Read the selected feature pair as row-major L2-normalized float32 tokens."""
    tokens = []
    for key, grid in zip(FEATURE_KEYS[cfg.feature_mode], (COARSE_GRID, FINE_GRID)):
        feature = features[key].to(device=device, dtype=torch.float32)
        if feature.ndim != 3 or feature.shape[-2:] != (grid, grid):
            raise ValueError(f"Expected [C,{grid},{grid}] for {key}, got {tuple(feature.shape)}")
        tokens.append(F.normalize(feature.flatten(1).T.contiguous(), dim=1, eps=cfg.eps))
    return tokens[0], tokens[1]


def _cosine(query: torch.Tensor, bank: torch.Tensor) -> torch.Tensor:
    return (query @ bank.T).clamp(-1, 1)


def weighted_topk_match(query_feats: torch.Tensor, bank_feats: torch.Tensor,
                        bank_weights: torch.Tensor, top_m: int = 3,
                        exclude_mask: torch.Tensor | None = None, *,
                        eps: float = LOCKED_CONFIG.eps,
                        similarity: torch.Tensor | None = None) -> torch.Tensor:
    """Rank by positive cosine times weight, then average the signed cosines."""
    if bank_weights.numel() == 0:
        return query_feats.new_zeros(query_feats.shape[0])
    sim = _cosine(query_feats, bank_feats) if similarity is None else similarity
    if exclude_mask is not None:
        sim = sim.masked_fill(exclude_mask, -torch.inf)
    rank = (sim.clamp_min(0) * bank_weights).masked_fill(~sim.isfinite(), -torch.inf)
    indices = rank.topk(min(top_m, bank_weights.numel()), dim=1).indices
    values = sim.gather(1, indices)
    valid = values.isfinite()
    weights = bank_weights[indices] * valid
    return (values.masked_fill(~valid, 0) * weights).sum(dim=1) / (weights.sum(dim=1) + eps)


def geometric_shot_aggregate(per_shot_scores: Sequence[torch.Tensor]) -> torch.Tensor:
    """Aggregate per-token shot scores in descending order with geometric weights."""
    ranked = torch.stack(tuple(per_shot_scores)).sort(dim=0, descending=True).values
    decay = ranked.new_tensor([0.5**i for i in range(len(per_shot_scores))])
    return (ranked * (decay / decay.sum())[:, None]).sum(dim=0)


def _top_values(sim: torch.Tensor, top_m: int) -> torch.Tensor:
    return sim.topk(min(top_m, sim.shape[1]), dim=1).values


def _distant(rows: torch.Tensor, cols: torch.Tensor, grid: int, radius: int) -> torch.Tensor:
    dy = (rows[:, None] // grid - cols[None, :] // grid).abs()
    dx = (rows[:, None] % grid - cols[None, :] % grid).abs()
    far = (dy > radius) | (dx > radius)
    return torch.where(far.any(dim=1, keepdim=True), far, rows[:, None] != cols[None, :])


def _support_grid(tokens: torch.Tensor, mask: np.ndarray, grid: int) -> SupportGrid:
    binary = torch.as_tensor(np.asarray(mask) > 0, device=tokens.device, dtype=torch.float32)
    if binary.ndim != 2 or any(size < grid or size % grid for size in binary.shape) or tokens.shape[0] != grid**2:
        raise ValueError("The native support mask and token grid must align")
    pool_size = tuple(size // grid for size in binary.shape)
    purity = F.avg_pool2d(binary[None, None], pool_size).flatten()
    fg, bg = torch.where(purity > 0)[0], torch.where(purity == 0)[0]
    fg_stats = torch.where(purity >= 0.5)[0]
    if not fg.numel():
        raise ValueError("Each support must contain a foreground token")
    return SupportGrid(tokens, purity, fg, bg, fg_stats if fg_stats.numel() else fg)


def _prepare_supports(features: Sequence[FeaturePair], masks: Sequence[np.ndarray]) -> tuple:
    if len(features) != len(masks) or not features:
        raise ValueError("Provide one native mask per support feature pair")
    return tuple((_support_grid(pair[0], mask, COARSE_GRID), _support_grid(pair[1], mask, FINE_GRID))
                 for pair, mask in zip(features, masks))


def _support_contrast(query: torch.Tensor, supports: Sequence[SupportGrid], cfg: CorePVFinalConfig) -> torch.Tensor:
    positive, negative_tops = [], []
    for bank in supports:
        fg, bg = bank.foreground, bank.background
        positive.append(weighted_topk_match(query, bank.tokens[fg], bank.purity[fg], cfg.top_m, eps=cfg.eps))
        if bg.numel():
            negative_tops.append(_top_values(_cosine(query, bank.tokens[bg]), cfg.top_m))
    foreground = geometric_shot_aggregate(positive)
    # Taking the union of per-support Top-m preserves the exact pooled background Top-m.
    background = (_top_values(torch.cat(negative_tops, dim=1), cfg.top_m).mean(dim=1)
                  if negative_tops else torch.zeros_like(foreground))
    return foreground - cfg.bg_weight * background


def _spatial_loo(bank: SupportGrid, grid: int, radius: int, cfg: CorePVFinalConfig) -> torch.Tensor:
    tokens, fg, bg = bank.tokens, bank.foreground, bank.background
    rows = bank.foreground_stats
    fg_tokens = tokens[fg]
    sim = _cosine(tokens, fg_tokens)
    # With a single available foreground token, its value supplies the foreground anchor.
    if fg.numel() > 1:
        sim[rows] = sim[rows].masked_fill(~_distant(rows, fg, grid, radius), -torch.inf)
    foreground = weighted_topk_match(tokens, fg_tokens, bank.purity[fg], cfg.top_m, eps=cfg.eps, similarity=sim)
    if not bg.numel():
        return foreground
    sim_bg = _cosine(tokens, tokens[bg])
    sim_bg[bg] = sim_bg[bg].masked_fill(~_distant(bg, bg, grid, radius), -torch.inf)
    values = _top_values(sim_bg, cfg.top_m)
    valid = values.isfinite()
    background = values.masked_fill(~valid, 0).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
    return foreground - cfg.bg_weight * background


def _fuse(coarse: torch.Tensor, fine: torch.Tensor, cfg: CorePVFinalConfig) -> torch.Tensor:
    coarse_grid = coarse.reshape(1, 1, COARSE_GRID, COARSE_GRID)
    up = F.interpolate(coarse_grid, size=(FINE_GRID, FINE_GRID), mode="bilinear", align_corners=False)
    return cfg.omega * fine + (1 - cfg.omega) * up.flatten()


def _semantic_score(query: FeaturePair, banks: tuple, cfg: CorePVFinalConfig) -> torch.Tensor:
    coarse = _support_contrast(query[0], [bank[0] for bank in banks], cfg)
    fine = _support_contrast(query[1], [bank[1] for bank in banks], cfg)
    return _fuse(coarse, fine, cfg)


def _fit_calibration(banks: tuple, cfg: CorePVFinalConfig) -> CalibrationState:
    foreground, background = [], []
    for index, (coarse, fine) in enumerate(banks):
        others = banks[:index] + banks[index + 1:]
        if others:
            score = _semantic_score((coarse.tokens, fine.tokens), others, cfg)
        else:
            score = _fuse(
                _spatial_loo(coarse, COARSE_GRID, cfg.exclude_radius_coarse, cfg),
                _spatial_loo(fine, FINE_GRID, cfg.exclude_radius_fine, cfg),
                cfg,
            )
        foreground.append(torch.quantile(score[fine.foreground_stats], cfg.fg_quantile))
        if fine.background.numel():
            background.append(score[fine.background])
    mu_fg = float(torch.stack(foreground).mean())
    mu_bg = float(torch.quantile(torch.cat(background), cfg.q_b)) if background else 0.0
    margin = mu_fg - mu_bg
    return CalibrationState(mu_fg, mu_bg, margin, 0.5 * (mu_fg + mu_bg),
                            max(margin / cfg.calib_logit_span, cfg.min_temp))


@torch.inference_mode()
def calibrate_from_support(support_feats: Sequence[FeaturePair], support_masks: Sequence[np.ndarray],
                           cfg: CorePVFinalConfig = LOCKED_CONFIG) -> CalibrationState:
    """Fit the shared bias and temperature from normalized support tokens and native masks."""
    return _fit_calibration(_prepare_supports(support_feats, support_masks), cfg)


@torch.inference_mode()
def run_m1_semantic(query_feats: FeaturePair, support_cache: SupportCache,
                    cfg: CorePVFinalConfig = LOCKED_CONFIG) -> tuple[torch.Tensor, torch.Tensor, CalibrationState]:
    """Return the fused contrast and calibrated probability on the 64x64 grid."""
    score = _semantic_score(query_feats, support_cache.grids, cfg)
    calibration = support_cache.calibration
    return score, calibration.probability(score), calibration


def _weighted_stats(values: torch.Tensor, weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    normalized = weights / weights.sum()
    mean = (normalized * values).sum()
    return mean, (normalized * (values - mean).square()).sum().sqrt()


@torch.inference_mode()
def run_m2_soft_rescue(query_fine_feats: torch.Tensor, S_sem: torch.Tensor, P_sem: torch.Tensor,
                       calib_state: CalibrationState, cfg: CorePVFinalConfig = LOCKED_CONFIG
                       ) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Apply the clipped nonnegative rescue on M1's existing score coordinates."""
    if not cfg.enable_m2:
        return S_sem, P_sem, False
    fg_weight = (2 * P_sem - 1).clamp_min(0)
    bg_weight = (1 - 2 * P_sem).clamp_min(0)
    fg = torch.where(fg_weight > 0)[0]
    bg = torch.where(bg_weight > 0)[0]
    if fg.numel() < cfg.top_m or bg.numel() < cfg.top_m:
        return S_sem, P_sem, False
    if fg.numel() > cfg.max_pos_seeds:
        fg = fg[fg_weight[fg].topk(cfg.max_pos_seeds).indices]
    if bg.numel() > cfg.max_neg_seeds:
        indices = torch.arange(cfg.max_neg_seeds, device=bg.device) * (bg.numel() - 1) // (cfg.max_neg_seeds - 1)
        bg = bg[indices]

    tokens = query_fine_feats
    pos_weights, neg_weights = fg_weight[fg], bg_weight[bg]
    fg_tokens = tokens[fg]
    fg_sim = _cosine(tokens, fg_tokens)
    pos = weighted_topk_match(tokens, fg_tokens, pos_weights, cfg.top_m, eps=cfg.eps, similarity=fg_sim)
    neg = weighted_topk_match(tokens, tokens[bg], neg_weights, cfg.top_m, eps=cfg.eps)
    excluded = ~_distant(fg, fg, FINE_GRID, cfg.exclude_radius_fine)
    loo_pos = weighted_topk_match(fg_tokens, fg_tokens, pos_weights, cfg.top_m, excluded,
                                  eps=cfg.eps, similarity=fg_sim[fg])
    self_score = pos - neg
    mu_pos, sd_pos = _weighted_stats(loo_pos - neg[fg], pos_weights)
    mu_neg, sd_neg = _weighted_stats(self_score[bg], neg_weights)
    anchor = (mu_pos * sd_neg + mu_neg * sd_pos) / (sd_pos + sd_neg + cfg.eps)
    delta = torch.minimum((self_score - anchor).clamp_min(0), (mu_pos - mu_neg).clamp_min(0))
    recovered = S_sem + cfg.lambda_pos * delta
    return recovered, calib_state.probability(recovered), True


def probability_512(probability: torch.Tensor) -> np.ndarray:
    """Bilinearly upsample a fine-token probability map for evaluation or refinement."""
    up = F.interpolate(probability.reshape(1, 1, FINE_GRID, FINE_GRID), size=(IMAGE_SIZE, IMAGE_SIZE),
                       mode="bilinear", align_corners=False)
    return up[0, 0].detach().cpu().numpy()


def _guided_probability(p: np.ndarray, guide: np.ndarray, cfg: CorePVFinalConfig) -> np.ndarray:
    rgb = np.asarray(guide, dtype=np.float32)
    if rgb.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
        raise ValueError("Guided Filter requires an aligned 512x512 RGB image")
    if rgb.max() > 1.5:
        rgb = rgb / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]

    def box(channel: np.ndarray) -> np.ndarray:
        return uniform_filter(channel, size=2 * cfg.gf_radius + 1, mode="reflect")

    mean_p = box(p)
    mean_r, mean_g, mean_b = box(r), box(g), box(b)
    cov_rp = box(r * p) - mean_r * mean_p
    cov_gp = box(g * p) - mean_g * mean_p
    cov_bp = box(b * p) - mean_b * mean_p
    var_rr = box(r * r) - mean_r * mean_r + cfg.gf_eps
    var_rg = box(r * g) - mean_r * mean_g
    var_rb = box(r * b) - mean_r * mean_b
    var_gg = box(g * g) - mean_g * mean_g + cfg.gf_eps
    var_gb = box(g * b) - mean_g * mean_b
    var_bb = box(b * b) - mean_b * mean_b + cfg.gf_eps

    # Solve (cov(I,I) + eps I) a = cov(I,p) in the verified float32 operation order.
    inv_rr = var_gg * var_bb - var_gb * var_gb
    inv_rg = var_gb * var_rb - var_rg * var_bb
    inv_rb = var_rg * var_gb - var_gg * var_rb
    inv_gg = var_rr * var_bb - var_rb * var_rb
    inv_gb = var_rg * var_rb - var_rr * var_gb
    inv_bb = var_rr * var_gg - var_rg * var_rg
    det = np.maximum(1e-12, var_rr * inv_rr + var_rg * inv_rg + var_rb * inv_rb)
    a_r = (inv_rr * cov_rp + inv_rg * cov_gp + inv_rb * cov_bp) / det
    a_g = (inv_rg * cov_rp + inv_gg * cov_gp + inv_gb * cov_bp) / det
    a_b = (inv_rb * cov_rp + inv_gb * cov_gp + inv_bb * cov_bp) / det
    intercept = mean_p - a_r * mean_r - a_g * mean_g - a_b * mean_b
    q = box(a_r) * r + box(a_g) * g + box(a_b) * b + box(intercept)
    return np.clip(q, 0.0, 1.0)


def _box_filter_torch(x: torch.Tensor, radius: int) -> torch.Tensor:
    """Separable 2D box filter with half-sample symmetric reflect padding (matching scipy mode='reflect')."""
    if radius <= 0:
        return x
    # x: [B, C, H, W]
    k = 2 * radius + 1
    x = torch.cat([x[..., :radius].flip(-1), x, x[..., -radius:].flip(-1)], dim=-1)
    x = F.avg_pool2d(x, kernel_size=(1, k), stride=1)
    x = torch.cat([x[..., :radius, :].flip(-2), x, x[..., -radius:, :].flip(-2)], dim=-2)
    return F.avg_pool2d(x, kernel_size=(k, 1), stride=1)


@torch.inference_mode()
def compute_dino_edge_weight(
    feat_64: torch.Tensor,
    target_hw: tuple[int, int],
    agg: str = "mean",
    eps: float = LOCKED_CONFIG.eps,
) -> torch.Tensor:
    """Compute dimensionless semantic edge weight map Gamma in [H, W] from a 64x64 DINOv3 feature map.

    Accepts [C, H_f, W_f] (cached layout), [H_f, W_f, C], or flattened [H_f*W_f, C] tensors.
    """
    feat = feat_64.to(dtype=torch.float32)
    if feat.ndim == 2 and feat.shape[0] == FINE_GRID * FINE_GRID:
        feat = feat.reshape(FINE_GRID, FINE_GRID, feat.shape[1]).permute(2, 0, 1).contiguous()
    elif feat.ndim == 3:
        if feat.shape[1] == feat.shape[2] and feat.shape[0] != feat.shape[1]:
            pass  # Already [C, H_f, W_f].
        elif feat.shape[0] == feat.shape[1] and feat.shape[2] != feat.shape[0]:
            feat = feat.permute(2, 0, 1).contiguous()
    else:
        raise ValueError(f"Expected 3D [C,H,W]/[H,W,C] or [4096,C] feat_64, got shape {tuple(feat.shape)}")

    # Step 1: Channel-wise L2 normalization.
    f_norm = F.normalize(feat, p=2, dim=0, eps=eps)
    _, h_f, w_f = f_norm.shape

    # Step 2: 8-neighborhood cosine dissimilarity with replicate boundary padding.
    padded = F.pad(f_norm.unsqueeze(0), (1, 1, 1, 1), mode="replicate").squeeze(0)
    offsets = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
    dists = []
    for dy, dx in offsets:
        nbr = padded[:, 1 + dy : 1 + dy + h_f, 1 + dx : 1 + dx + w_f]
        # Exact identity for unit vectors: 1 - f^T nbr == 0.5 * ||f - nbr||_2^2, avoiding float32 cancellation near 1.
        dists.append((0.5 * (f_norm - nbr).square().sum(dim=0)).clamp(0.0, 2.0))
    stacked = torch.stack(dists, dim=0)  # [8, H_f, W_f]
    if agg == "mean":
        e_64 = stacked.mean(dim=0)
    elif agg == "max":
        e_64 = stacked.max(dim=0).values
    else:
        raise ValueError(f"Unknown aggregation mode {agg!r}; expected 'mean' or 'max'")

    # Step 3: Bilinear upsampling and mean normalization to dimensionless Gamma.
    e_up = F.interpolate(
        e_64.unsqueeze(0).unsqueeze(0), size=target_hw, mode="bilinear", align_corners=False
    )[0, 0]
    return e_up / (e_up.mean() + eps)


@torch.inference_mode()
def guided_filter_color(
    p: torch.Tensor | np.ndarray,
    guide: torch.Tensor | np.ndarray,
    cfg: CorePVFinalConfig = LOCKED_CONFIG,
    weight_map: torch.Tensor | None = None,
) -> torch.Tensor:
    """Vectorized PyTorch color Guided Filter with optional multiplicative semantic edge weight Gamma."""
    device = weight_map.device if isinstance(weight_map, torch.Tensor) else (
        p.device if isinstance(p, torch.Tensor) else torch.device("cpu")
    )
    p_t = (
        p.to(device=device, dtype=torch.float32)
        if isinstance(p, torch.Tensor)
        else torch.from_numpy(np.array(p, dtype=np.float32, copy=True)).to(device=device)
    )
    rgb = (
        guide.to(device=device, dtype=torch.float32)
        if isinstance(guide, torch.Tensor)
        else torch.from_numpy(np.array(guide, dtype=np.float32, copy=True)).to(device=device)
    )
    if p_t.ndim != 2 or rgb.ndim != 3 or rgb.shape[:2] != p_t.shape or rgb.shape[2] != 3:
        raise ValueError(f"Guided Filter requires matching [H,W] prob and [H,W,3] RGB, got {tuple(p_t.shape)} and {tuple(rgb.shape)}")
    if float(rgb.max()) > 1.5:
        rgb = rgb / 255.0

    r = rgb[..., 0]
    g = rgb[..., 1]
    b = rgb[..., 2]

    # Stack all 13 channels for a single vectorized box-filter pass.
    stack = torch.stack(
        [p_t, r, g, b, r * p_t, g * p_t, b * p_t, r * r, r * g, r * b, g * g, g * b, b * b],
        dim=0,
    ).unsqueeze(0)  # [1, 13, H, W]
    means = _box_filter_torch(stack, cfg.gf_radius)[0]
    mean_p, mean_r, mean_g, mean_b = means[0], means[1], means[2], means[3]
    cov_rp = means[4] - mean_r * mean_p
    cov_gp = means[5] - mean_g * mean_p
    cov_bp = means[6] - mean_b * mean_p
    cov_rr = means[7] - mean_r * mean_r
    cov_rg = means[8] - mean_r * mean_g
    cov_rb = means[9] - mean_r * mean_b
    cov_gg = means[10] - mean_g * mean_g
    cov_gb = means[11] - mean_g * mean_b
    cov_bb = means[12] - mean_b * mean_b

    if weight_map is None:
        var_rr = cov_rr + cfg.gf_eps
        var_rg = cov_rg
        var_rb = cov_rb
        var_gg = cov_gg + cfg.gf_eps
        var_gb = cov_gb
        var_bb = cov_bb + cfg.gf_eps
        rhs_r, rhs_g, rhs_b = cov_rp, cov_gp, cov_bp
    else:
        gamma = torch.as_tensor(weight_map, device=device, dtype=torch.float32)
        if gamma.shape != p_t.shape:
            raise ValueError(f"weight_map shape {tuple(gamma.shape)} does not match prob shape {tuple(p_t.shape)}")
        # Multiplicative closed-form: a_k = Gamma_k (Gamma_k Sigma_k + eps I)^-1 Cov_k(I, p).
        var_rr = gamma * cov_rr + cfg.gf_eps
        var_rg = gamma * cov_rg
        var_rb = gamma * cov_rb
        var_gg = gamma * cov_gg + cfg.gf_eps
        var_gb = gamma * cov_gb
        var_bb = gamma * cov_bb + cfg.gf_eps
        rhs_r = gamma * cov_rp
        rhs_g = gamma * cov_gp
        rhs_b = gamma * cov_bp

    inv_rr = var_gg * var_bb - var_gb * var_gb
    inv_rg = var_gb * var_rb - var_rg * var_bb
    inv_rb = var_rg * var_gb - var_gg * var_rb
    inv_gg = var_rr * var_bb - var_rb * var_rb
    inv_gb = var_rg * var_rb - var_rr * var_gb
    inv_bb = var_rr * var_gg - var_rg * var_rg
    det = (var_rr * inv_rr + var_rg * inv_rg + var_rb * inv_rb).clamp_min(1e-12)

    a_r = (inv_rr * rhs_r + inv_rg * rhs_g + inv_rb * rhs_b) / det
    a_g = (inv_rg * rhs_r + inv_gg * rhs_g + inv_gb * rhs_b) / det
    a_b = (inv_rb * rhs_r + inv_gb * rhs_g + inv_bb * rhs_b) / det
    intercept = mean_p - a_r * mean_r - a_g * mean_g - a_b * mean_b

    coeffs = torch.stack([a_r, a_g, a_b, intercept], dim=0).unsqueeze(0)
    bar = _box_filter_torch(coeffs, cfg.gf_radius)[0]
    q = bar[0] * r + bar[1] * g + bar[2] * b + bar[3]
    return q.clamp(0.0, 1.0)


def run_m3_guided_refinement(
    P_res: torch.Tensor | np.ndarray,
    rgb_512: np.ndarray,
    cfg: CorePVFinalConfig = LOCKED_CONFIG,
    *,
    query_mid_64: torch.Tensor | None = None,
    query_last_64: torch.Tensor | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Upsample fine tokens and apply the requested pixel-level refiner."""
    p = probability_512(P_res) if isinstance(P_res, torch.Tensor) else np.asarray(P_res, dtype=np.float32)
    if p.shape != (IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError("Refinement requires a fine-grid tensor or a 512x512 probability array")
    if cfg.refiner == "pbdc_v2":
        from tgrs_unified_suite.core.corepv_minimal_v2 import refine_probability

        # PBDC exposes a mask; p remains the continuous map available to callers.
        return p, refine_probability(p, rgb_512)
    if cfg.refiner == "guided_filter":
        if cfg.m3_mode == "bilinear":
            return p, p >= cfg.threshold
        if cfg.m3_mode == "gf":
            # Preserve exact bit-for-bit parity with the original NumPy/SciPy standard GF.
            p = _guided_probability(p, rgb_512, cfg)
        elif cfg.m3_mode == "sa_gf":
            if cfg.sa_gf_feat == "mid_64":
                if query_mid_64 is None:
                    raise ValueError(
                        "m3_mode='sa_gf' with sa_gf_feat='mid_64' requires query_mid_64; "
                        "refusing to silently fall back."
                    )
                feat_64 = query_mid_64
            else:
                if query_last_64 is None:
                    raise ValueError(
                        "m3_mode='sa_gf' with sa_gf_feat='last_64' requires query_last_64; "
                        "refusing to silently fall back."
                    )
                feat_64 = query_last_64
            weight_map = compute_dino_edge_weight(
                feat_64, (IMAGE_SIZE, IMAGE_SIZE), agg=cfg.sa_gf_agg, eps=cfg.eps
            )
            p = guided_filter_color(p, rgb_512, cfg, weight_map=weight_map).detach().cpu().numpy()
    return p, p >= cfg.threshold


class CorePVFinalPipeline:
    """Fit once per support episode and share its banks and calibration across queries."""

    def __init__(self, cfg: CorePVFinalConfig = LOCKED_CONFIG, *, device: torch.device | str = "cpu") -> None:
        self.cfg = cfg
        self.device = device
        self.support_cache: SupportCache | None = None

    @torch.inference_mode()
    def fit_support(self, support_items: Sequence[SupportItem]) -> CalibrationState:
        features = [encode_features(item["features"], self.cfg, self.device) for item in support_items]
        banks = _prepare_supports(features, [item["mask"] for item in support_items])
        calibration = _fit_calibration(banks, self.cfg)
        self.support_cache = SupportCache(banks, calibration)
        return calibration

    @torch.inference_mode()
    def frontend(self, query_features: Mapping[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor, dict]:
        """Provide the M1 and M2 probabilities before dispatching a pixel refiner."""
        if self.support_cache is None:
            raise RuntimeError("Fit one support episode before predicting queries")
        tokens = encode_features(query_features, self.cfg, self.device)
        score, semantic, calibration = run_m1_semantic(tokens, self.support_cache, self.cfg)
        _, rescued, triggered = run_m2_soft_rescue(tokens[1], score, semantic, calibration, self.cfg)
        return semantic, rescued, {**asdict(calibration), "m2_triggered": triggered}

    @torch.inference_mode()
    def predict_query(
        self,
        query_item: QueryItem,
        *,
        query_mid_64: torch.Tensor | None = None,
    ) -> dict:
        """Return the final mask, all three 512x512 probability maps and calibration diagnostics."""
        feats = query_item["features"]
        p_sem, p_res, diagnostics = self.frontend(feats)
        p_m1 = probability_512(p_sem)
        p_m2 = p_m1 if p_sem is p_res else probability_512(p_res)
        mid_feat = query_mid_64 if query_mid_64 is not None else feats.get("mid_64")
        last_key = FEATURE_KEYS[self.cfg.feature_mode][1]
        last_feat = feats.get(last_key)
        if mid_feat is not None:
            mid_feat = mid_feat.to(device=self.device)
        if last_feat is not None:
            last_feat = last_feat.to(device=self.device)
        p_final, mask = run_m3_guided_refinement(
            p_m2,
            query_item["rgb_512"],
            self.cfg,
            query_mid_64=mid_feat,
            query_last_64=last_feat,
        )
        return {"mask": mask, "prob_final": p_final, "prob_m1": p_m1, "prob_m2": p_m2,
                "diagnostics": diagnostics}

