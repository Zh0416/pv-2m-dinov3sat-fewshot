"""Single-factor CorePV-Minimal ablations on the archived PV08 100-query protocol."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import math
import multiprocessing
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pvfs.io import read_json, sha256_file, write_json
from pvfs.metrics import BOX_3
from pvfs.modules.deformable_boundary import CROSS_3, check_topology_preserved
from pvfs.modules.pbdc_boundary import _apply_loop_with_localized_fallback, compute_opponent_color_maps
from tgrs_unified_suite.core import corepv_minimal as minimal
from tgrs_unified_suite.core.dataset_audit import (
    load_mask_binary_512,
    load_rgb_native_1024_and_512,
    resolve_essd_root,
    tier_subset_root,
)
from tgrs_unified_suite.core.metrics_unified import aggregate_episodes_unified, evaluate_episode_unified
from tgrs_unified_suite.experiments.run_pv08_100q_minimal import (
    ARCHIVED_LOCK, OUTPUT as BASE_OUTPUT, SHOTS, TIER, locked_protocol,
)

OUTPUT = BASE_OUTPUT.parent / "pv08_100q_adaptive_ablation"
BASE = minimal.CorePVMinimalConfig()
EPS = minimal.EPS
B0, ALPHA, OMEGA, Q25, OPT_DICE, BAYES, TOP1, SOFT = FRONTEND = (
    "B0_M1M2", "A1_Alpha1", "A2_AdapOmega", "A3_Calib_Q25",
    "A4_Calib_OptDice", "A5_Calib_Bayes", "A6_Top1", "B1_SoftM2_Unified",
)
METRICS = {
    "dice": "Dice", "iou": "IoU", "bf1_1px": "BF1@1", "boundary_f1": "BF1@2",
    "precision": "Prec", "recall": "Rec", "small_lt5pct_recall": "Sm<5R",
}
RGB: dict[str, np.ndarray] = {}


class Contrasts(NamedTuple):
    base: torch.Tensor
    alpha1: torch.Tensor
    top1: torch.Tensor


def _weighted_top1(sim: torch.Tensor, purity: torch.Tensor) -> torch.Tensor:
    if not purity.numel():
        return sim.new_zeros(sim.shape[0])
    ranks = (sim.clamp_min(0) * purity).masked_fill(~sim.isfinite(), -torch.inf)
    idx = ranks.topk(1, dim=1).indices.squeeze(1)
    vals = sim.gather(1, idx[:, None]).squeeze(1)
    weights = purity[idx] * vals.isfinite()
    return vals.masked_fill(~vals.isfinite(), 0) * weights / (weights + EPS)


def _contrasts(
    query: torch.Tensor, supports: list[minimal.SupportGrid], *,
    spatial: tuple[int, int] | None = None,
) -> Contrasts:
    """Share cosine products across the three specified contrast mechanisms."""
    fg3, fg1, bg3 = [], [], []
    for support in supports:
        fg, bg = support.foreground, support.background
        fg_sim = (query @ support.tokens[fg].T).clamp(-1, 1)
        if spatial is not None and fg.numel() > 1:
            rows = support.foreground_stats
            fg_sim[rows] = fg_sim[rows].masked_fill(~minimal._far_neighbors(rows, fg, *spatial), -torch.inf)
        purity = support.purity[fg]
        fg3.append(minimal._weighted_foreground(fg_sim, purity))
        fg1.append(_weighted_top1(fg_sim, purity))
        if bg.numel():
            bg_sim = (query @ support.tokens[bg].T).clamp(-1, 1)
            if spatial is not None:
                bg_sim[bg] = bg_sim[bg].masked_fill(~minimal._far_neighbors(bg, bg, *spatial), -torch.inf)
            bg3.append(minimal._top_values(bg_sim))

    if spatial is not None:
        pos3, pos1 = fg3[0], fg1[0]
    else:
        weights = query.new_tensor([0.5**i for i in range(len(supports))])
        weights = (weights / weights.sum())[:, None]
        pos3 = (torch.stack(fg3).sort(dim=0, descending=True).values * weights).sum(dim=0)
        pos1 = (torch.stack(fg1).sort(dim=0, descending=True).values * weights).sum(dim=0)
    if bg3:
        best = minimal._top_values(torch.cat(bg3, dim=1))
        neg3 = minimal._mean_available(best) if spatial is not None else best.mean(dim=1)
        neg1 = minimal._mean_available(best[:, :1])
    else:
        neg3 = neg1 = torch.zeros_like(pos3)
    return Contrasts(pos3 - 0.5 * neg3, pos3 - neg3, pos1 - 0.5 * neg1)


def _banks(supports: list[tuple[minimal.SupportGrid, minimal.SupportGrid]]) -> tuple[list, list]:
    return [pair[0] for pair in supports], [pair[1] for pair in supports]


def _fuse(coarse: torch.Tensor, fine: torch.Tensor, omega: float, spatial: bool) -> torch.Tensor:
    return minimal._fuse(coarse, fine, omega, parent_grid=spatial)


def _separate(scores: list[torch.Tensor], fine: list[minimal.SupportGrid]) -> tuple[list, list]:
    return (
        [s[bank.foreground_stats] for s, bank in zip(scores, fine)],
        [s[bank.background] for s, bank in zip(scores, fine)],
    )


def _stats(fg: list[torch.Tensor], bg: list[torch.Tensor]) -> tuple[torch.Tensor, ...]:
    positive, negative = torch.cat(fg), torch.cat(bg)
    zero = positive.new_zeros(())
    return (positive.mean(), positive.std(correction=0),
            negative.mean() if negative.numel() else zero,
            negative.std(correction=0) if negative.numel() else zero)


def _quantile_calib(fg: list[torch.Tensor], bg: list[torch.Tensor], fg_q: float) -> minimal.MinimalCalibration:
    mu_fg = float(torch.stack([torch.quantile(x, fg_q) for x in fg]).mean())
    negative = torch.cat(bg)
    mu_bg = float(torch.quantile(negative, BASE.q_b)) if negative.numel() else 0.0
    return minimal.MinimalCalibration(mu_fg, mu_bg, (mu_fg + mu_bg) / 2,
                                      max((mu_fg - mu_bg) / (2 * math.log(4)), 0.04))


def _statistical_calib(fg: list[torch.Tensor], bg: list[torch.Tensor], mode: str) -> minimal.MinimalCalibration:
    mu_fg, std_fg, mu_bg, std_bg = _stats(fg, bg)
    if mode == OPT_DICE:
        all_scores = torch.cat(fg + bg)
        cuts = torch.quantile(all_scores, torch.linspace(0, 1, 100, device=all_scores.device))
        scores = []
        for positive, negative in zip(fg, bg):
            # Use the same foreground and pure-background populations as M1 calibration.
            tp = (positive[:, None] >= cuts).sum(dim=0)
            fp = (negative[:, None] >= cuts).sum(dim=0)
            scores.append(2 * tp / (positive.numel() + tp + fp))
        bias = cuts[torch.stack(scores).mean(dim=0).argmax()]
    else:
        bias = (mu_fg * std_bg + mu_bg * std_fg) / (std_fg + std_bg + EPS)
    return minimal.MinimalCalibration(float(mu_fg), float(mu_bg), float(bias),
                                      max(float(0.5 * (std_fg + std_bg)), 0.04))


def _calibrations(
    supports: list[tuple[minimal.SupportGrid, minimal.SupportGrid]],
) -> tuple[dict[str, minimal.MinimalCalibration], float]:
    coarse, fine = _banks(supports)
    coarse_loo, fine_loo = [], []
    spatial = len(supports) == 1
    for i, (c, f) in enumerate(supports):
        if spatial:
            coarse_loo.append(_contrasts(c.tokens, [c], spatial=(32, 1)))
            fine_loo.append(_contrasts(f.tokens, [f], spatial=(64, 2)))
        else:
            coarse_loo.append(_contrasts(c.tokens, coarse[:i] + coarse[i + 1:]))
            fine_loo.append(_contrasts(f.tokens, fine[:i] + fine[i + 1:]))

    def separation(values: list[torch.Tensor]) -> float:
        plus, sd_plus, minus, sd_minus = _stats(*_separate(values, fine))
        return float(((plus - minus) / (sd_plus + sd_minus + EPS)).clamp_min(0))

    j_f = separation([f.base for f in fine_loo])
    j_c = separation([_fuse(c.base, f.base, 0, spatial) for c, f in zip(coarse_loo, fine_loo)])
    omega = j_f / (j_f + j_c) if j_f + j_c >= EPS else 0.5

    def calibration_values(key: str, weight: float = BASE.omega) -> tuple[list, list]:
        fused = [_fuse(getattr(c, key), getattr(f, key), weight, spatial) for c, f in zip(coarse_loo, fine_loo)]
        return _separate(fused, fine)

    fg, bg = calibration_values("base")
    baseline = minimal.calibrate_supports(supports, BASE)
    return {
        B0: baseline,
        ALPHA: _quantile_calib(*calibration_values("alpha1"), 0.50),
        OMEGA: _quantile_calib(*calibration_values("base", omega), 0.50),
        Q25: _quantile_calib(fg, bg, 0.25),
        OPT_DICE: _statistical_calib(fg, bg, OPT_DICE),
        BAYES: _statistical_calib(fg, bg, BAYES),
        TOP1: _quantile_calib(*calibration_values("top1"), 0.50),
        SOFT: baseline,
    }, omega


def _weighted_stats(values: torch.Tensor, weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    normalized = weights / weights.sum()
    mean = (normalized * values).sum()
    return mean, (normalized * (values - mean).square()).sum().sqrt()


def _recover(
    tokens: torch.Tensor, score: torch.Tensor, prob: torch.Tensor,
    calib: minimal.MinimalCalibration, *, soft: bool,
) -> tuple[torch.Tensor, bool]:
    fg_weight = (2 * prob - 1).clamp_min(0)
    bg_weight = (1 - 2 * prob).clamp_min(0)
    fg = torch.where(fg_weight > 0 if soft else prob >= 0.70)[0]
    bg = torch.where(bg_weight > 0 if soft else prob <= 0.30)[0]
    if fg.numel() < 3 or bg.numel() < 3:
        return prob, False
    if fg.numel() > 256:
        rank = fg_weight if soft else score
        fg = fg[rank[fg].topk(256).indices]
    if bg.numel() > 1024:
        bg = bg[torch.arange(1024, device=bg.device) * (bg.numel() - 1) // 1023]

    fg_sim = (tokens @ tokens[fg].T).clamp(-1, 1)
    bg_sim = (tokens @ tokens[bg].T).clamp(-1, 1)
    loo_sim = fg_sim[fg].masked_fill(~minimal._far_neighbors(fg, fg, 64, 2), -torch.inf)
    if soft:
        pos = minimal._weighted_foreground(fg_sim, fg_weight[fg])
        neg = minimal._weighted_foreground(bg_sim, bg_weight[bg])
        loo_pos = minimal._weighted_foreground(loo_sim, fg_weight[fg])
        a_pos, sd_pos = _weighted_stats(loo_pos - neg[fg], fg_weight[fg])
        a_neg, sd_neg = _weighted_stats(pos[bg] - neg[bg], bg_weight[bg])
        anchor = (a_pos * sd_neg + a_neg * sd_pos) / (sd_pos + sd_neg + EPS)
    else:
        pos, neg, loo_pos = (s.amax(dim=1) for s in (fg_sim, bg_sim, loo_sim))
        a_pos = torch.quantile(loo_pos - neg[fg], 0.25)
        a_neg = torch.quantile(pos[bg] - neg[bg], 0.95)
        anchor = (a_pos + a_neg) / 2
    delta = torch.minimum((pos - neg - anchor).clamp_min(0), (a_pos - a_neg).clamp_min(0))
    return calib.probability(score + BASE.lambda_pos * delta), True


def _frontend_query(
    query: tuple[torch.Tensor, torch.Tensor], supports: list,
    calibrations: dict[str, minimal.MinimalCalibration], omega: float,
) -> tuple[dict[str, np.ndarray], dict[str, bool]]:
    c_banks, f_banks = _banks(supports)
    c, f = _contrasts(query[0], c_banks), _contrasts(query[1], f_banks)
    default_score, default_prob = minimal.infer_semantic(query, supports, calibrations[B0], BASE)
    scores = dict.fromkeys(FRONTEND, default_score)
    scores.update({
        ALPHA: _fuse(c.alpha1, f.alpha1, BASE.omega, False),
        OMEGA: _fuse(c.base, f.base, omega, False),
        TOP1: _fuse(c.top1, f.top1, BASE.omega, False),
    })
    probs, fired = {}, {}
    for mode, score in scores.items():
        calib = calibrations[mode]
        prob = default_prob if mode in (B0, SOFT) else calib.probability(score)
        if mode in (TOP1, SOFT):
            recovered, triggered = _recover(query[1], score, prob, calib, soft=mode == SOFT)
        else:
            recovered, triggered = minimal.recover_probability(query[1], score, prob, calib, BASE)
        probs[mode] = minimal.probability_512(recovered)
        fired[mode] = triggered
    return probs, fired


@dataclass(frozen=True)
class Backend:
    name: str
    radius: int = 6
    max_step: int = 3
    slope: float = 0.04
    gauss: bool = False
    edge_gain: float = 0.5


BACKEND = (
    Backend("B0_PBDC"),
    Backend("C1_NoSmooth", slope=0),
    Backend("C2_GaussNoParam", gauss=True, edge_gain=1),
    Backend("C3_Kappa1Only", edge_gain=1),
    Backend("C4_R_Token8", radius=8, max_step=4),
)


def _edge(arc, delta, color, smooth, proto, scale, mode: Backend) -> np.ndarray:
    normals = arc.normals_xy
    interface = arc.pts_xy + (delta[..., None] + 0.5) * normals
    inner = minimal._bilinear_color(color, interface - normals)
    outer = minimal._bilinear_color(color, interface + normals)
    g = np.linalg.norm(inner - outer, axis=-1) / scale
    phi_in = np.linalg.norm(minimal._bilinear_color(smooth, interface - 2 * normals) - proto, axis=-1) / scale
    phi_out = np.linalg.norm(minimal._bilinear_color(smooth, interface + 2 * normals) - proto, axis=-1) / scale
    penalty = 0.5 * phi_in**2 if mode.gauss else np.maximum(phi_in - 1.5, 0)**2
    return np.exp(-penalty) * np.tanh(mode.edge_gain * np.sqrt(g * np.maximum(phi_out - phi_in, 0)))


def _utilities(arc, shifts, prob, color, smooth, proto, scale, mode: Backend) -> np.ndarray:
    allowed = (shifts >= -arc.max_inward_safe) & (shifts <= arc.max_outward_safe)
    left, right = np.nonzero(allowed[:, None] & allowed & (np.abs(shifts[:, None] - shifts) <= mode.max_step))
    a, b = shifts[left], shifts[right]
    u = arc.u_params
    delta = a[:, None] * (1 - u) + b[:, None] * u
    edge = _edge(arc, delta, color, smooth, proto, scale, mode)
    zero_edge = _edge(arc, np.zeros_like(u), color, smooth, proto, scale, mode)
    u_corr = arc.corridor_u_param
    delta_corr = a[:, None] * (1 - u_corr) + b[:, None] * u_corr
    inside, dist = arc.corridor_in_m0, arc.corridor_signed_dist
    p = prob[arc.corridor_y, arc.corridor_x]
    adds = (~inside) & (delta_corr > 0) & (dist <= delta_corr)
    removes = inside & (delta_corr < 0) & (dist >= delta_corr)
    resistance = adds @ np.maximum(0.5 - p, 0) + removes @ np.maximum(p - 0.5, 0)
    utility = np.full((len(shifts), len(shifts)), -np.inf)
    utility[left, right] = (edge - zero_edge).sum(1) - BASE.lambda_s * resistance - mode.slope * np.abs(b - a)
    utility[0, 0] = 0.0
    return utility


def _variant_refine(mask: np.ndarray, prob: np.ndarray, rgb: np.ndarray, mode: Backend) -> np.ndarray:
    if not mask.any() or mask.all():
        return mask.copy()
    color, smooth = compute_opponent_color_maps(rgb)
    labels, count = ndi.label(mask, structure=BOX_3)
    bg_count = ndi.label(~mask, structure=CROSS_3)[1]
    final = mask.copy()
    radius = mode.radius
    shifts = np.r_[0, np.arange(-radius, 0), np.arange(1, radius + 1)]
    pad = radius + 3

    for i, (ys, xs) in enumerate(ndi.find_objects(labels), 1):
        y0, y1 = max(0, ys.start - pad), min(mask.shape[0], ys.stop + pad)
        x0, x1 = max(0, xs.start - pad), min(mask.shape[1], xs.stop + pad)
        roi = np.s_[y0:y1, x0:x1]
        comp = labels[roi] == i
        loops = minimal._contour_arcs(comp, mask[roi] & ~comp, (y0, y1, x0, x1), mask.shape, radius)
        if not loops:
            continue
        inner = ndi.distance_transform_edt(np.pad(comp, 1))[1:-1, 1:-1] >= 2
        pixels = smooth[roi][inner if inner.any() else comp]
        proto = np.median(pixels, axis=0)
        scale = max(0.03, 1.4826 * float(np.median(np.linalg.norm(pixels - proto, axis=1))))
        for loop in loops:
            tables = np.stack([_utilities(arc, shifts, prob, color, smooth, proto, scale, mode) for arc in loop.arcs])
            path, arc_scores, gain = minimal._closed_dp(tables, shifts)
            if gain > 0:
                refined, _, _, _ = _apply_loop_with_localized_fallback(final[roi], loop, path, arc_scores)
                final[roi] = refined
    return final if check_topology_preserved(mask, final, n_fg_old=count, n_bg_old=bg_count) else mask.copy()


def _init_worker(rgb_by_id: dict[str, np.ndarray]) -> None:
    global RGB
    RGB = rgb_by_id
    torch.set_num_threads(1)
    cv2.setNumThreads(0)


def _backend_query(task: tuple[str, np.ndarray]) -> tuple[str, dict, dict]:
    rid, prob = task
    mask, rgb = prob >= 0.5, RGB[rid]
    result, timing = {}, {}
    for i, mode in enumerate(BACKEND):
        start = time.perf_counter()
        if i == 0:
            result[mode.name] = minimal.refine_pbdc_minimal(mask, prob, rgb, BASE)
        else:
            result[mode.name] = _variant_refine(mask, prob, rgb, mode)
        timing[mode.name] = 1000 * (time.perf_counter() - start)
    return rid, result, timing


def _load_protocol(subset_path: Path, lock_path: Path, smoke: bool) -> tuple[list, list]:
    subset, lock = read_json(subset_path), read_json(lock_path)
    if subset["split_lock_sha256"] != sha256_file(lock_path):
        raise ValueError("The subset and split-lock SHA-256 do not match")
    queries, per_k = locked_protocol(lock)
    ids = {r["id"]: r for r in queries}
    picked = [ids[row["id"]] for row in subset["queries"]]
    expected = [(r["id"], r["site"], r["target_fraction"]) for r in picked]
    saved = [(r["id"], r["site"], r["target_fraction"]) for r in subset["queries"]]
    n_small = sum(r["target_fraction"] < 0.05 for r in picked)
    if saved != expected or (len(picked), len({r["site"] for r in picked}), n_small) != (100, 100, 35):
        raise ValueError("Expected the archived 100-query sample with 100 sites and 35 small targets")
    episodes = [ep for k in SHOTS for ep in per_k[k]]
    if episodes != subset["locked_episodes"]:
        raise ValueError("The subset contains different support episodes")
    if smoke:
        picked = [next(r for r in picked if r["target_fraction"] < 0.05),
                  next(r for r in picked if r["target_fraction"] >= 0.05)]
        episodes = [per_k[k][0] for k in SHOTS]
    return picked, episodes


def _load_inputs(
    subset_root: Path, feat_dir: Path, records_by_id: dict, query: list, episodes: list,
) -> tuple[dict, list, dict, dict]:
    support_ids = {rid for ep in episodes for rid in ep["support_ids"]}
    support_masks, eval_rows, rgbs = {}, [], {}
    for rid in sorted(support_ids):
        row = records_by_id[rid]
        with Image.open(subset_root / row["label_rel"]) as image:
            pixels = np.asarray(image)
            mask = (pixels[..., 0] if pixels.ndim == 3 else pixels) > 0
        if list(mask.shape) != row["native_hw"] or int(mask.sum()) != row["raw_pos_pixels"]:
            raise ValueError(f"Native support mask differs from locked annotation: {rid}")
        support_masks[rid] = mask
    for row in query:
        rid = row["id"]
        _, rgbs[rid] = load_rgb_native_1024_and_512(subset_root / row["image_rel"])
        mask, pos, shape = load_mask_binary_512(subset_root / row["label_rel"])
        if list(shape) != row["native_hw"] or pos != row["raw_pos_pixels"]:
            raise ValueError(f"Query mask differs from locked annotation: {rid}")
        eval_rows.append({**row, "mask": mask})
    features = {}
    for rid in sorted(support_ids | {r["id"] for r in query}):
        payload = torch.load(feat_dir / f"{rid}.pt", map_location="cpu", weights_only=True)
        pair = tuple(payload[key] for key in minimal.FEATURE_KEYS)
        for feature, grid in zip(pair, minimal.GRIDS):
            if feature.shape != (1024, grid, grid) or feature.dtype != torch.float16:
                raise ValueError(f"Invalid Layer 23 feature shape/dtype: {rid}, {tuple(feature.shape)}, {feature.dtype}")
        features[rid] = pair
    return support_masks, eval_rows, rgbs, features


def _macro(episodes: list[dict]) -> dict:
    stats = aggregate_episodes_unified(episodes, expected_episodes=len(episodes))
    return {key: stats["macro"][key] for key in METRICS}


@torch.inference_mode()
def run(
    *, subset_path: Path, lock_path: Path, feat_dir: Path, essd_root: Path | None,
    output_dir: Path, device: str, workers: int, smoke: bool,
) -> dict:
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    torch.set_num_threads(1 if device == "cuda" else min(8, os.cpu_count() or 1))
    query, episodes = _load_protocol(subset_path, lock_path, smoke)
    query_ids = [r["id"] for r in query]
    records = {r["id"]: r for r in read_json(lock_path)["records"]}
    data_root = tier_subset_root(resolve_essd_root(essd_root), TIER)
    support_masks, eval_rows, rgb, features = _load_inputs(data_root, feat_dir, records, query, episodes)
    print(f"Loaded {len(features)} cached Layer 23 pairs, {len(query)} queries, {len(episodes)} locked episodes",
          flush=True)
    banks = {
        rid: tuple(minimal.make_support_grid(minimal.single_layer_tokens(x, device), mask, grid)
                   for x, grid in zip(features[rid], minimal.GRIDS))
        for rid, mask in support_masks.items()
    }
    front_metrics = defaultdict(lambda: defaultdict(list))
    diagnostics = defaultdict(lambda: defaultdict(list))
    backend_metrics = defaultdict(lambda: defaultdict(list))
    backend_ms = defaultdict(lambda: defaultdict(list))
    output_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="pres_", dir=output_dir) as work:
        cache = np.lib.format.open_memmap(
            Path(work) / "B0_P_res.npy", mode="w+", dtype=np.float32, shape=(len(episodes), len(query), 512, 512),
        )
        for episode_index, ep in enumerate(episodes):
            start = time.perf_counter()
            k = str(ep["k"])
            supports = [banks[rid] for rid in ep["support_ids"]]
            calibs, omega = _calibrations(supports)
            per_mode = {mode: {} for mode in FRONTEND}
            counts = dict.fromkeys(FRONTEND, 0)
            for i, rid in enumerate(query_ids):
                tokens = tuple(minimal.single_layer_tokens(x, device) for x in features[rid])
                probs, triggered = _frontend_query(tokens, supports, calibs, omega)
                for mode, prob in probs.items():
                    if not np.isfinite(prob).all() or prob.shape != (512, 512):
                        raise ValueError(f"Invalid probability for {mode}, K={k}, query={rid}")
                    per_mode[mode][rid] = prob
                    counts[mode] += int(triggered[mode])
                cache[episode_index, i] = probs[B0]
            for mode, probs in per_mode.items():
                masks = {rid: p >= 0.5 for rid, p in probs.items()}
                front_metrics[k][mode].append(evaluate_episode_unified(eval_rows, masks, probs))
                diagnostics[k][mode].append({
                    "episode": ep["episode"], "support_ids": ep["support_ids"], **asdict(calibs[mode]),
                    "m2_trigger_percent": 100 * counts[mode] / len(query_ids),
                    **({"omega": omega} if mode == OMEGA else {}),
                })
            print(f"Frontend K={k} ep={ep['episode']}: "
                  f"B0 Dice={front_metrics[k][B0][-1]['macro']['dice']:.5f}, "
                  f"omega={omega:.4f}, {time.perf_counter()-start:.1f}s", flush=True)
        cache.flush()
        # Only the immutable float32 B0 P_res maps feed backend variants.
        del cache, banks, features
        if device == "cuda":
            torch.cuda.empty_cache()
        cache = np.load(Path(work) / "B0_P_res.npy", mmap_mode="r")
        _init_worker(rgb)
        worker_pool = ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker, initargs=(rgb,),
        ) if workers > 1 else None
        try:
            for episode_index, ep in enumerate(episodes):
                start = time.perf_counter()
                k = str(ep["k"])
                probs = {rid: np.asarray(cache[episode_index, i]) for i, rid in enumerate(query_ids)}
                pred_masks = {mode.name: {} for mode in BACKEND}
                tasks = probs.items()
                results = (_backend_query(task) for task in tasks) if worker_pool is None else worker_pool.map(
                    _backend_query, tasks, chunksize=1,
                )
                for rid, results_by_mode, timing in results:
                    for mode, mask in results_by_mode.items():
                        pred_masks[mode][rid] = mask
                        backend_ms[k][mode].append(timing[mode])
                for mode, masks in pred_masks.items():
                    backend_metrics[k][mode].append(evaluate_episode_unified(eval_rows, masks, probs))
                print(f"Backend K={k} ep={ep['episode']}: "
                      f"B0 Dice={backend_metrics[k][BACKEND[0].name][-1]['macro']['dice']:.5f}, "
                      f"{time.perf_counter()-start:.1f}s", flush=True)
                del probs, tasks, results
        finally:
            if worker_pool is not None:
                worker_pool.shutdown()
            # Windows also requires closing the mapping before deleting the temporary cache.
            del cache

    front = {k: {mode: _macro(eps) for mode, eps in modes.items()} for k, modes in front_metrics.items()}
    back = {
        k: {mode: {**_macro(eps), "ms_per_image": float(np.mean(backend_ms[k][mode]))} for mode, eps in modes.items()}
        for k, modes in backend_metrics.items()
    }
    for group, reference in [(front, B0), (back, BACKEND[0].name)]:
        for rows in group.values():
            anchor = rows[reference]
            for row in rows.values():
                row["delta_dice"] = row["dice"] - anchor["dice"]
                row["delta_bf1_2px"] = row["boundary_f1"] - anchor["boundary_f1"]
    result = {
        "tier": TIER, "query_count": len(query), "site_count": len({r["site"] for r in query}),
        "small_target_count": sum(r["target_fraction"] < 0.05 for r in query),
        "episodes_per_k": len(episodes) // len(SHOTS), "smoke": smoke,
        "split_lock_sha256": sha256_file(lock_path), "query_ids": query_ids,
        "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
        "backend_workers": workers, "backend_settings": [asdict(mode) for mode in BACKEND],
        "frontend": front, "backend": back, "diagnostics": dict(diagnostics),
    }
    write_json(output_dir / "adaptive_ablation.json", result)
    report = format_report(result)
    (output_dir / "adaptive_ablation_report.md").write_text(report, encoding="utf-8", newline="\n")
    print(report, flush=True)
    return result


def _metric_table(rows: dict, *, backend: bool) -> list[str]:
    columns = {**METRICS, "delta_dice": "Delta Dice", "delta_bf1_2px": "Delta BF1@2"}
    if backend:
        columns["ms_per_image"] = "ms/img"
    lines = ["| Method | " + " | ".join(columns.values()) + " |",
             "| --- | " + " | ".join("---:" for _ in columns) + " |"]
    for method, row in rows.items():
        cells = [f"{row[key]:+.4f}" if key.startswith("delta_") else f"{row[key]:.2f}"
                 if key == "ms_per_image" else f"{row[key]:.4f}" for key in columns]
        lines.append(f"| {method} | " + " | ".join(cells) + " |")
    return lines


def format_report(result: dict) -> str:
    diag_keys = ("mu_fg", "mu_bg", "b", "T", "m2_trigger_percent", "omega")
    lines = [
        "# CorePV-Minimal adaptive ablation on PV08_Ground", "",
        f"{result['query_count']} queries, {result['site_count']} sites, {result['small_target_count']} small targets, "
        f"{result['episodes_per_k']} locked episodes per shot. Device: {result['device']}.", "",
        "Metrics are site-macro averages over the same locked episodes. The frontend thresholds the upsampled "
        "probabilities at 0.5. The backend receives the same float32 B0 probability for each query and episode.", "",
        "## Part 1 - M1 and M2", "",
    ]
    for k, metrics in result["frontend"].items():
        lines.extend([f"### K={k}", "", *_metric_table(metrics, backend=False), "",
                      "| Method | mu_fg | mu_bg | b | T | M2 trigger % | Adaptive omega |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for mode, eps in result["diagnostics"][k].items():
            cells = [f"{np.mean([ep[key] for ep in eps]):.4f}" if key in eps[0] else "N/A" for key in diag_keys]
            lines.append(f"| {mode} | " + " | ".join(cells) + " |")
        lines.append("")
    lines.extend([
        "A4 and A5 report pooled class means in the diagnostic columns. A4 searches 100 empirical quantiles and "
        "averages Dice over supports using foreground calibration patches and pure background patches.", "",
        "## Part 2 - PBDC-Minimal", "",
        f"All variants use {result['backend_workers']} CPU workers. Timing is mean per-image refinement time "
        "inside a worker, excluding feature inference, queueing and metric computation.", "",
    ])
    for k, metrics in result["backend"].items():
        lines.extend([f"### K={k}", "", *_metric_table(metrics, backend=True), ""])
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset-json", type=Path, default=BASE_OUTPUT / "pv08_100q_subset.json")
    parser.add_argument("--split-lock-json", type=Path, default=ARCHIVED_LOCK)
    parser.add_argument("--feat-cache-dir", type=Path, default=BASE_OUTPUT / "features")
    parser.add_argument("--essd-root", type=Path)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--smoke", action="store_true", help="Run all methods for two queries and one episode per shot")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    run(subset_path=args.subset_json, lock_path=args.split_lock_json, feat_dir=args.feat_cache_dir,
        essd_root=args.essd_root, output_dir=args.output_dir, device=args.device, workers=args.workers, smoke=args.smoke)


if __name__ == "__main__":
    main()
