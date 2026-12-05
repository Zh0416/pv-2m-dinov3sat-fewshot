"""PV01 zero-tuning transfer of the PV08 cluster front ends and paired refiners.

Use the Step 1 PV01_Rooftop split lock and the original LastLayer extractor.
Both front ends are fixed in advance. The tables are written to stdout.
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from dataclasses import dataclass, replace
from functools import lru_cache
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.ndimage import binary_dilation, binary_erosion
import torch
from torch.nn import functional as F

from pvfs.metrics import BOX_3, DISK_1, DISK_2, evaluate_binary_mask_512
from pvfs.modules import get_clean_core_config
from pvfs.modules.semantic import SemanticLocalizationModule
from pvfs.pv663_eval import LazyDiskTokenMap, build_pairwise_topk_cache_streaming
from tgrs_unified_suite.core.dataset_audit import (
    load_mask_binary_512,
    load_rgb_native_1024_and_512,
    resolve_essd_root,
    tier_subset_root,
)
from tgrs_unified_suite.core.features_4layer import extract_dinov3_4layer_to_dir, feat_file_path
from tgrs_unified_suite.core.metrics_unified import CORE_METRICS, SMALL_TF_THR
from tgrs_unified_suite.core.pbdc_ablation import PBDCUnifiedConfig, refine_mask_pbdc_multi_specs
from tgrs_unified_suite.core.postproc_baselines import refine_guided_filter


TIER = "PV01_Rooftop"
DEFAULT_LOCK = Path(__file__).resolve().parents[1] / "outputs/step1_audit/pv01_rooftop_split_lock.json"
SHOTS = (1, 5)
EPISODES = 5
GRID, SIDE = 64, 512
CUT = 0.35
MERGE_TAU = 0.75
JOINT_ALPHA, JOINT_TAU = 0.50, 0.65
GRAPH_TAU, GRAPH_RESTART, GRAPH_STEPS, GRAPH_CUTOFF = 0.10, 0.50, 3, 0.50
METRICS = ("Dice", "IoU", "BF1@1", "BF1@2", "Rec", "Prec", "Sm<5R")
FRONT_NAMES = (
    "Raw_Ssem_Oracle", "Cluster_Oracle (d=0.35)", "Merge_Only (tau_m=0.75)",
    "Joint_Score (hard)", "Joint_Score (continuous)",
    "Cluster_Graph_LP (hard)", "Cluster_Graph_LP (continuous)",
)
CONTINUOUS_FRONTS = (("Joint_Score", JOINT_TAU), ("Cluster_Graph_LP", GRAPH_CUTOFF))
PBDC_FULL = PBDCUnifiedConfig()
PBDC_LEAN = replace(PBDC_FULL, ablate_no_cross_scale_coherence=True, ablate_no_color_resistance=True)
PBDC_SPECS = (("PBDC_Lean", PBDC_LEAN), ("PBDC_Full", PBDC_FULL))
BACK_NAMES = ("No_Refiner (Continuous)", "+ Guided_Filter", *(f"+ {name}" for name, _ in PBDC_SPECS))


def load_protocol(lock_path: Path) -> tuple[list[dict], list[dict], list[list[str]]]:
    lock = json.loads(lock_path.read_text(encoding="utf-8-sig"))
    if (lock["tier"], lock["resolution_m"], lock["allow_pure_negatives"], lock["episodes_per_k"]) != (
        TIER, 0.1, False, EPISODES,
    ):
        raise ValueError("Expected the positive-only Step 1 PV01_Rooftop 0.1 m lock.")
    records = {row["id"]: row for row in lock["records"]}
    query = [row for row in records.values() if row["partition"] == "query_set"]
    sites = {row["site"] for row in query}
    if ((len(query), len(sites)) != (515, 25) or len(records) != len(lock["records"])
            or not all(row["positive"] for row in query)):
        raise ValueError("Expected 515 positive queries at 25 Step 1 sites.")
    episodes = []
    for k in SHOTS:
        group = sorted((ep for ep in lock["episodes"] if ep["k"] == k), key=lambda ep: ep["episode"])
        if [ep["episode"] for ep in group] != list(range(EPISODES)):
            raise ValueError(f"Expected five locked episodes for K={k}.")
        for episode in group:
            ids = episode["support_ids"]
            selected = [records[sid] for sid in ids]
            support_sites = {row["site"] for row in selected}
            if (len(ids) != k or len(support_sites) != k or support_sites & sites
                    or support_sites != set(episode["support_sites"])
                    or any(not row["positive"] or row["partition"] != "support_pool" for row in selected)):
                raise ValueError(f"Invalid archived supports for K={k}: {ids}")
            episodes.append(ids)
    used_ids = sorted({sid for ids in episodes for sid in ids})
    return query, [records[sid] for sid in used_ids], episodes


def truth_mask(row: dict, root: Path) -> np.ndarray:
    mask, raw_area, hw = load_mask_binary_512(root / row["label_rel"])
    if (raw_area, hw, float(mask.mean())) != (
        row["raw_pos_pixels"], tuple(row["native_hw"]), row["target_fraction"],
    ):
        raise ValueError(f"Mask differs from the Step 1 lock: {row['id']}")
    return mask.astype(bool)


def upsample(grid: np.ndarray) -> np.ndarray:
    return cv2.resize(grid.reshape(GRID, GRID).astype(np.float32), (SIDE, SIDE), interpolation=cv2.INTER_LINEAR)


def raw_oracle(grid: np.ndarray, truth: np.ndarray) -> np.ndarray:
    score = upsample(grid)
    flat = score.ravel()
    order = np.argsort(-flat)
    ranked = flat[order]
    endpoints = np.r_[np.flatnonzero(ranked[:-1] != ranked[1:]), ranked.size - 1]
    tp = np.cumsum(truth.ravel()[order], dtype=np.int64)[endpoints]
    winner = np.argmax(2.0 * tp / (int(truth.sum()) + endpoints + 1))
    return score >= ranked[endpoints[winner]]


@lru_cache(maxsize=1)
def bilinear_geometry() -> tuple[np.ndarray, np.ndarray]:
    position = np.clip((np.arange(SIDE) + 0.5) * GRID / SIDE - 0.5, 0, GRID - 1)
    lo = position.astype(np.int32)
    hi = np.minimum(lo + 1, GRID - 1)
    fraction = position - lo
    indices = np.stack([y[:, None] * GRID + x for y in (lo, hi) for x in (lo, hi)], axis=-1)
    weights = np.stack([y[:, None] * x for y in (1 - fraction, fraction)
                        for x in (1 - fraction, fraction)], axis=-1)
    return indices.reshape(-1, 4), weights.reshape(-1, 4)


def cluster_oracle(labels: np.ndarray, truth: np.ndarray, patch_fraction: np.ndarray) -> np.ndarray:
    """Return the best GT-purity prefix after binary-mask bilinear upsampling."""
    count = np.bincount(labels)
    purity = np.bincount(labels, weights=patch_fraction) / count
    rank = np.empty(len(count), dtype=np.int32)
    rank[np.argsort(-purity, kind="stable")] = np.arange(len(rank))
    corners, weights = bilinear_geometry()
    corner_rank = rank[labels[corners]]
    order = np.argsort(corner_rank, axis=1)
    # Each pixel enters at the first prefix for which its selected bilinear weight is >= 0.5.
    active = np.take_along_axis(weights, order, axis=1).cumsum(axis=1) >= 0.5
    pixels = np.arange(len(order))
    entry = corner_rank[pixels, order[pixels, active.argmax(axis=1)]]
    area = np.bincount(entry, minlength=len(count)).cumsum()
    tp = np.bincount(entry[truth.ravel()], minlength=len(count)).cumsum()
    best = np.argmax(2.0 * tp / (int(truth.sum()) + area))
    return (entry <= best).reshape(SIDE, SIDE)


def cluster_fields(tokens: torch.Tensor, raw: torch.Tensor, upper: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    patch_cos = tokens @ tokens.T
    distance = (1 - patch_cos[upper[0], upper[1]]).clamp_(0, 2)
    tree = linkage(distance.cpu().numpy(), method="average")
    labels = fcluster(tree, CUT, criterion="distance") - 1
    index = torch.as_tensor(labels, dtype=torch.long, device=raw.device)
    sizes = torch.bincount(index)
    centers = F.normalize(tokens.new_zeros((len(sizes), tokens.shape[1])).index_add_(0, index, tokens), dim=1)
    means = raw.new_zeros((len(raw), len(sizes))).scatter_add_(1, index.expand_as(raw), raw) / sizes
    seed = means.argmax(dim=1, keepdim=True)
    median = torch.quantile(means, 0.5, dim=1, keepdim=True)
    prior = ((means - median) / (means.gather(1, seed) - median + 1e-6)).clamp_(0, 1)
    affinity = (centers[seed[:, 0]] @ centers.T).clamp_(0, 1).scatter_(1, seed, 1.0)
    joint = JOINT_ALPHA * prior + (1.0 - JOINT_ALPHA) * affinity
    graph = ((centers @ centers.T - 1.0) / GRAPH_TAU).softmax(dim=1)
    propagated = prior
    for _ in range(GRAPH_STEPS):
        propagated = GRAPH_RESTART * prior + (1 - GRAPH_RESTART) * (propagated @ graph.T)
    return labels, torch.stack((affinity, joint, propagated)).cpu().numpy()


class ImageMetrics:
    def __init__(self, truth: np.ndarray) -> None:
        self.truth = truth
        self.boundary = truth ^ binary_erosion(truth, structure=BOX_3, border_value=1)
        self.disk1 = binary_dilation(self.boundary, structure=DISK_1)
        self.disk2 = binary_dilation(self.boundary, structure=DISK_2)

    def __call__(self, mask: np.ndarray) -> list[float]:
        result = evaluate_binary_mask_512(
            self.truth, mask, mask, t_b=self.boundary, t_dil_1px=self.disk1, t_dil_2px=self.disk2,
        )
        return [result[name] for name in CORE_METRICS]


@dataclass
class QueryFields:
    labels: np.ndarray
    merge: np.ndarray
    joint: np.ndarray
    graph: np.ndarray


def evaluate_front(row: dict, root: Path, raw: np.ndarray, fields: QueryFields) -> tuple[np.ndarray, np.ndarray]:
    truth = truth_mask(row, root)
    metrics = ImageMetrics(truth)
    block = SIDE // GRID
    patch_fraction = truth.reshape(GRID, block, GRID, block).mean(axis=(1, 3)).ravel()
    cluster_score = metrics(cluster_oracle(fields.labels, truth, patch_fraction))
    top = np.argsort(-raw, axis=1, kind="stable")[:, :8]
    top_fractions = patch_fraction[top]
    diagnostics = np.column_stack(((top_fractions >= 0.5).mean(axis=1), top_fractions[:, 0] == 0))
    rows = []
    for raw_grid, merge, joint, graph in zip(raw, fields.merge, fields.joint, fields.graph):
        labels = fields.labels
        rows.append((
            metrics(raw_oracle(raw_grid, truth)),
            cluster_score,
            metrics(upsample((merge >= MERGE_TAU)[labels]) >= 0.5),
            metrics(upsample((joint >= JOINT_TAU)[labels]) >= 0.5),
            metrics(upsample(joint[labels]) >= JOINT_TAU),
            metrics(upsample((graph >= GRAPH_CUTOFF)[labels]) >= 0.5),
            metrics(upsample(graph[labels]) >= GRAPH_CUTOFF),
        ))
    return np.asarray(rows), diagnostics


def align_half(score: np.ndarray, cutoff: float) -> np.ndarray:
    """Map bounded cluster scores affinely to [0,1] with the original cut at 0.5."""
    return (0.5 + (score - np.float32(cutoff)) / (2 * max(cutoff, 1 - cutoff))).clip(0, 1)


def evaluate_back(task: tuple[dict, Path, QueryFields]) -> tuple[np.ndarray, np.ndarray]:
    row, root, fields = task
    truth = truth_mask(row, root)
    metrics = ImageMetrics(truth)
    _, rgb = load_rgb_native_1024_and_512(root / row["image_rel"])
    values = np.empty((len(fields.joint), len(CONTINUOUS_FRONTS), len(BACK_NAMES), len(CORE_METRICS)))
    times = np.empty(values.shape[:-1])
    for f_idx, (field, (_, cutoff)) in enumerate(zip((fields.joint, fields.graph), CONTINUOUS_FRONTS)):
        for ep, scores in enumerate(field):
            prob = align_half(upsample(scores[fields.labels]), cutoff)
            t0 = perf_counter()
            initial = prob >= 0.5
            t1 = perf_counter()
            guided = refine_guided_filter(prob, rgb)
            t2 = perf_counter()
            masks = [initial, guided]
            timings = [t1 - t0, t2 - t1]
            for spec in PBDC_SPECS:
                t0 = perf_counter()
                # The default cap is the same for both shot settings. Each call pays full preparation.
                result, _ = refine_mask_pbdc_multi_specs(initial, rgb, prob, specs=[spec])
                timings.append(perf_counter() - t0)
                masks.append(result[spec[0]])
            values[ep, f_idx] = [metrics(mask) for mask in masks]
            times[ep, f_idx] = np.asarray(timings) * 1000
    return values, times


def site_weights(query: list[dict], *, small_only: bool = False) -> np.ndarray:
    include = [not small_only or row["target_fraction"] < SMALL_TF_THR for row in query]
    counts = Counter(row["site"] for row, selected in zip(query, include) if selected)
    return np.asarray([1 / (len(counts) * counts[row["site"]]) if selected else 0.0
                       for row, selected in zip(query, include)])


def episode_means(values: np.ndarray) -> np.ndarray:
    return values.reshape(len(values), len(SHOTS), EPISODES, *values.shape[2:]).mean(axis=2)


def macro(values: np.ndarray, weights: np.ndarray, small_weights: np.ndarray) -> np.ndarray:
    per_image = episode_means(values)
    main = np.tensordot(weights, per_image, axes=1)
    small = np.tensordot(small_weights, per_image[..., CORE_METRICS.index("recall")], axes=1)
    return np.concatenate((main, small[..., None]), axis=-1)


def feature_cache(records: list[dict], root: Path, provided: Path | None, scratch: Path, device: str) -> Path:
    filename = feat_file_path(Path("."), records[0]["id"]).name
    if provided is None:
        candidates = [Path("/tmp/pv01_rooftop_4layer_feats"), Path("/tmp/pv01_zero_tuning_lastlayer_feats")]
        candidates.extend(path.parent for path in Path("/kaggle/input").rglob(filename))
    else:
        candidates = [provided]
    for candidate in dict.fromkeys(candidates):
        if all(feat_file_path(candidate, row["id"]).is_file() for row in records):
            data = torch.load(candidate / filename, map_location="cpu", weights_only=False)
            if {"deep_32_s1", "deep_64_s1"} <= data.keys():
                print(f"Reusing PV01 LastLayer cache: {candidate}", file=sys.stderr, flush=True)
                return candidate
    if provided is not None:
        raise FileNotFoundError(f"The requested LastLayer cache is incomplete: {provided}")
    print(f"Extracting LastLayer features for {len(records)} PV01 images into a separate cache.",
          file=sys.stderr, flush=True)
    # The shared extractor logs progress to stdout; keep the Markdown stream free of those lines.
    with redirect_stdout(sys.stderr):
        extract_dinov3_4layer_to_dir(
            records, subset_root=root, feat_dir=scratch / "features", source_dir=scratch / "dinov3_src",
            device=device, also_save_single_layer=True,
        )
    return scratch / "features"


def markdown(header: tuple[str, ...], rows) -> None:
    print("| " + " | ".join(header) + " |")
    print("|" + "|".join(":---" if h in ("Method", "Front end") else "---:" for h in header) + "|")
    for row in rows:
        print("| " + " | ".join(str(cell) for cell in row) + " |")
    sys.stdout.flush()


def percentage(values: np.ndarray) -> list[str]:
    return [f"{100 * value:.3f}" for value in values]


def worker_init() -> None:
    cv2.setNumThreads(1)


def progress(stage: str, n: int, total: int, start: float) -> None:
    if n % 25 == 0 or n == total:
        print(f"{stage}: {n}/{total} images ({(perf_counter() - start) / 60:.1f} min)",
              file=sys.stderr, flush=True)


@torch.inference_mode()
def run(split_lock: Path, essd_root: Path | None, feat_cache_dir: Path | None, device: str, workers: int,
        scratch: Path) -> None:
    query, support, episodes = load_protocol(split_lock)
    root = tier_subset_root(resolve_essd_root(essd_root), TIER)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    print(f"PV01_Rooftop lock SHA-256: {hashlib.sha256(split_lock.read_bytes()).hexdigest()}",
          file=sys.stderr, flush=True)
    records = support + query
    cache = feature_cache(records, root, feat_cache_dir, scratch, device)
    if device == "cuda":
        torch.cuda.empty_cache()
    masks = {r["id"]: truth_mask(r, root) for r in support}
    all_ids = [r["id"] for r in records]
    print(f"Building LastLayer pairwise caches for {len(support)} supports and {len(query)} queries.",
          file=sys.stderr, flush=True)
    pairwise = {
        f"deep_{grid}": build_pairwise_topk_cache_streaming(
            cache, f"deep_{grid}_s1", masks, all_ids, list(masks), grid_hw=grid, device=device,
        ) for grid in (32, GRID)
    }
    tokens = LazyDiskTokenMap(cache, "deep_64_s1", device)
    semantic = SemanticLocalizationModule(replace(
        get_clean_core_config(), use_64=True, use_mid_fusion=False, shot_mode="pooled",
        use_self_rescue=False, use_affinity=False, k1_use_core=False, kge2_use_core=False,
    ))
    upper = torch.triu_indices(GRID**2, GRID**2, offset=1, device=device)
    weights, small_weights = site_weights(query), site_weights(query, small_only=True)
    fields_by_query: list[QueryFields] = []
    front, diag = [], []
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn"),
                             initializer=worker_init) as pool:
        pending = deque()
        for row in query:
            rid = row["id"]
            raw = torch.stack([semantic.compute_raw_semantic_score(pairwise, rid, ids, use_core=False)[0]
                               for ids in episodes])
            labels, scores = cluster_fields(tokens[rid], raw, upper)
            fields = QueryFields(labels, *scores)
            fields_by_query.append(fields)
            pending.append(pool.submit(evaluate_front, row, root, raw.cpu().numpy(), fields))
            if len(pending) >= 2 * workers:
                row_metrics, seeds = pending.popleft().result()
                front.append(row_metrics)
                diag.append(seeds)
                progress("PV01 front end", len(front), len(query), start)
        for job in pending:
            row_metrics, seeds = job.result()
            front.append(row_metrics)
            diag.append(seeds)
            progress("PV01 front end", len(front), len(query), start)
        del pairwise, tokens, upper
        front = np.asarray(front)
        front_macro = macro(front, weights, small_weights)
        diagnostics = np.tensordot(weights, episode_means(np.asarray(diag)), axes=1)
        avg_c = weights @ np.asarray([f.joint.shape[1] for f in fields_by_query])
        small = [r for r in query if r["target_fraction"] < SMALL_TF_THR]
        print(f"PV01_Rooftop | 0.1 m | 25 sites | 515 positives | 5 locked episodes per K.")
        print(f"Site-macro percentages. Sm<5R covers {len(small)} images at {len({r['site'] for r in small})} sites.")
        print("Locked LastLayer, pooled Top-3, regular bank, no support calibration, d=0.35.")
        print("Joint: alpha=0.50/tau_j=0.65. Graph: tau=0.1/restart=0.5/3 steps/cutoff=0.50.")
        print("Cluster_Oracle uses the best GT-purity prefix after binary-mask bilinear upsampling.")
        print("\n### Table 1. PV01 front-end zero-tuning transfer\n")
        print(f"Site-macro Avg_C = {avg_c:.2f} for both K.")
        for i, k in enumerate(SHOTS):
            top8, miss = percentage(diagnostics[i])
            print(f"K={k} | Top8_P = {top8}% | Top1_Miss% = {miss}%")
        print()
        markdown(("K", "Method", *METRICS), (
            (k, name, *percentage(front_macro[ki, mi])) for ki, k in enumerate(SHOTS)
            for mi, name in enumerate(FRONT_NAMES)
        ))

        back, elapsed = [], []
        start = perf_counter()
        jobs = ((row, root, fields) for row, fields in zip(query, fields_by_query))
        for row_metrics, times in pool.map(evaluate_back, jobs, chunksize=1):
            back.append(row_metrics)
            elapsed.append(times)
            progress("PV01 backend", len(back), len(query), start)
    back = np.asarray(back)
    np.testing.assert_array_equal(back[:, :, :, 0], front[:, :, (4, 6)])
    back_macro = macro(back, weights, small_weights)
    runtime = episode_means(np.asarray(elapsed)).mean(axis=0)
    print("\n### Table 2. PV01 paired refiners on the same continuous front end\n")
    print("All methods use the same affinely centered score and 0.50 cutoff per front end.")
    print("Guided Filter uses the Step 2 defaults. Both PBDC variants use the default 6 px outward cap for both K.")
    print("ms/img is the arithmetic mean over image-episode pairs, measured inside the CPU worker.")
    print("Each PBDC timing includes its own preparation; loading, interpolation and metrics are excluded.\n")
    markdown(("K", "Front end", "Method", *METRICS, "ms/img"), (
        (k, name, method, *percentage(back_macro[ki, fi, mi]), f"{runtime[ki, fi, mi]:.3f}")
        for ki, k in enumerate(SHOTS) for fi, (name, _) in enumerate(CONTINUOUS_FRONTS)
        for mi, method in enumerate(BACK_NAMES)
    ))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-lock", type=Path, default=DEFAULT_LOCK)
    parser.add_argument("--essd-root", type=Path)
    parser.add_argument("--feat-cache-dir", type=Path, help="Existing read-only LastLayer cache")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    worker_init()
    with TemporaryDirectory(prefix="pv01_zero_tuning_") as scratch:
        run(**vars(args), scratch=Path(scratch))


if __name__ == "__main__":
    main()
