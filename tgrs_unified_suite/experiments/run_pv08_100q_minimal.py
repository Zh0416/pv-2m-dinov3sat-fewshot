"""Run the paired PV08_Ground CorePV-Minimal comparison against the locked Step 2 S7."""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import hashlib
import multiprocessing
import os
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pvfs.dinov3_backbone import PINNED_COMMIT
from pvfs.fast_bank import compute_dino_affinity_weights
from pvfs.io import read_json, sha256_file, write_json
from pvfs.modules import ThreeModulePipeline, get_clean_core_config
from pvfs.pv663_eval import LazyDiskTokenMap, build_pairwise_topk_cache_streaming
from tgrs_unified_suite.core.corepv_minimal import (
    CorePVMinimalConfig,
    FEATURE_KEYS,
    GRIDS,
    calibrate_supports,
    infer_semantic,
    make_support_grid,
    probability_512,
    recover_probability,
    refine_probability,
    single_layer_tokens,
)
from tgrs_unified_suite.core.dataset_audit import resolve_essd_root, tier_subset_root
from tgrs_unified_suite.core.features_4layer import extract_dinov3_4layer_to_dir, feat_file_path
from tgrs_unified_suite.core.metrics_unified import (
    SMALL_TF_THR,
    aggregate_episodes_unified,
    evaluate_episode_unified,
)
from tgrs_unified_suite.core.pbdc_ablation import PBDCUnifiedConfig, refine_mask_pbdc_multi_specs

TIER = "PV08_Ground"
SHOTS = (1, 3, 5)
EPISODES = 5
SEED = 42
N_QUERY = 100
OLD_KEYS = ("deep_32", "deep_64", "mid_64")
REF, M1, M2, FULL, GUIDED = METHODS = (
    "Ref_Old_S7_Full", "Min_M1_Only", "Min_M1_M2", "Min_Full_PBDC", "Min_M1_M2_GF"
)
METRICS = {
    "dice": "Dice", "iou": "IoU", "bf1_1px": "BF1@1", "boundary_f1": "BF1@2",
    "precision": "Prec", "recall": "Rec", "small_lt5pct_recall": "Sm<5R", "ms_per_image": "ms/img",
}
OUTPUT = ROOT / "tgrs_unified_suite" / "outputs" / "pv08_100q_minimal"
LOCK = OUTPUT.parent / "step2_pv08_ablation" / "pv08_ground_split_lock.json"
ARCHIVED_LOCK = OUTPUT / LOCK.name
WORKER_RGB: dict[str, np.ndarray] = {}


def locked_protocol(lock: dict[str, Any]) -> tuple[list[dict], dict[int, list[dict]]]:
    query = [r for r in lock["records"] if r["partition"] == "query_set"]
    small = sum(r["target_fraction"] < SMALL_TF_THR for r in query)
    if lock["tier"] != TIER or (len(query), len({r["site"] for r in query}), small) != (544, 117, 189):
        raise ValueError("Expected the Step 2 PV08_Ground lock with 544 queries, 117 sites and 189 small targets")
    records = {r["id"]: r for r in lock["records"]}
    if len(records) != len(lock["records"]):
        raise ValueError("The lock contains duplicate record IDs")
    query_sites = {r["site"] for r in query}
    per_k = defaultdict(list)
    for ep in lock["episodes"]:
        k = int(ep["k"])
        support = [records[rid] for rid in ep["support_ids"]]
        sites = [r["site"] for r in support]
        if (len(support) != k or len(set(sites)) != k or sites != ep["support_sites"]
                or query_sites.intersection(sites) or any(r["partition"] != "support_pool" for r in support)):
            raise ValueError(f"Invalid support assignment in locked episode {k}/{ep['episode']}")
        per_k[k].append(ep)
    if set(per_k) != set(SHOTS) or any(len({ep["episode"] for ep in per_k[k]}) != EPISODES
                                      or len(per_k[k]) != EPISODES for k in SHOTS):
        raise ValueError("Expected exactly five distinct locked episodes for each of K=1,3,5")
    return query, dict(per_k)


def stratified_queries(query: list[dict]) -> list[dict]:
    """Draw 35 small and 65 regular queries from distinct sites with seed 42."""
    groups: tuple[dict[str, list[dict]], dict[str, list[dict]]] = (defaultdict(list), defaultdict(list))
    for row in sorted(query, key=lambda r: r["id"]):
        groups[int(row["target_fraction"] >= SMALL_TF_THR)][row["site"]].append(row)
    small, regular = groups
    rng = random.Random(SEED)
    small_only = sorted(small.keys() - regular.keys())
    mixed = sorted(small.keys() & regular.keys())
    rng.shuffle(small_only)
    rng.shuffle(mixed)
    small_quota = round(N_QUERY * sum(map(len, small.values())) / len(query))
    small_sites = (small_only + mixed)[:small_quota]
    eligible_regular = sorted(regular.keys() - set(small_sites))
    regular_sites = rng.sample(eligible_regular, N_QUERY - small_quota)
    selected = [rng.choice(small[site]) for site in small_sites]
    selected.extend(rng.choice(regular[site]) for site in regular_sites)
    if len(selected) != N_QUERY or len(small_sites) != small_quota:
        raise ValueError("The locked query pool cannot meet the requested site coverage and small-target quota")
    rng.shuffle(selected)
    return selected


def _subset_manifest(lock_path: Path, rows: list[dict], per_k: dict[int, list[dict]]) -> dict[str, Any]:
    return {
        "tier": TIER,
        "seed": SEED,
        "split_lock_sha256": sha256_file(lock_path),
        "query_count": len(rows),
        "site_count": len({r["site"] for r in rows}),
        "small_target_count": sum(r["target_fraction"] < SMALL_TF_THR for r in rows),
        "queries": [{key: r[key] for key in ("id", "site", "target_fraction")} for r in rows],
        "locked_episodes": [ep for k in SHOTS for ep in per_k.get(k, ())],
    }


def _init_worker(rgb_by_id: dict[str, np.ndarray]) -> None:
    global WORKER_RGB
    WORKER_RGB = rgb_by_id
    torch.set_num_threads(1)


def _worker_ready(_: int) -> None:
    """Start spawned refinement workers before recording any method latency."""


def _refine_query(task: tuple[str, str, np.ndarray, np.ndarray | None, int]) -> tuple[str, np.ndarray]:
    method, rid, prob, mask, k = task
    rgb = WORKER_RGB[rid]
    if method == REF:
        # Step 2 sends float16 coarse probabilities to its PBDC workers.
        quantized = prob.astype(np.float16).astype(np.float32)
        masks, _ = refine_mask_pbdc_multi_specs(
            mask, rgb, quantized, k_shots=k, specs=[(REF, PBDCUnifiedConfig())]
        )
        return rid, masks[REF]
    cfg = CorePVMinimalConfig(refiner_mode="guided_filter" if method == GUIDED else "pbdc_minimal")
    return rid, refine_probability(prob, rgb, cfg)


def _refine_batch(
    pool: ProcessPoolExecutor | None, method: str, probs: dict[str, np.ndarray], k: int,
    coarse: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    tasks = ((method, rid, prob, None if coarse is None else coarse[rid], k) for rid, prob in probs.items())
    results = map(_refine_query, tasks) if pool is None else pool.map(_refine_query, tasks, chunksize=2)
    return dict(results)


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize(device)


def _elapsed_ms(start: float, device: str = "cpu") -> float:
    _sync(device)
    return (time.perf_counter() - start) * 1000.0


def _load_s1(feat_dir: Path, rid: str, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    payload = torch.load(feat_file_path(feat_dir, rid), map_location="cpu", weights_only=True)
    return (
        single_layer_tokens(payload[FEATURE_KEYS[0]], device),
        single_layer_tokens(payload[FEATURE_KEYS[1]], device),
    )


class _OldAffinity:
    def __init__(self, entries: dict[str, torch.Tensor], device: str) -> None:
        self.entries = entries
        self.device = device

    def __contains__(self, rid: str) -> bool:
        return rid in self.entries

    def __getitem__(self, rid: str) -> torch.Tensor:
        return self.entries[rid].to(device=self.device, dtype=torch.float32)


@torch.inference_mode()
def run(
    *, essd_root: Path | None, split_lock_json: Path, feat_dir: Path, source_dir: Path,
    weights: Path | None, output_dir: Path, device: str, workers: int, smoke: bool = False,
) -> dict[str, Any]:
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this Python environment. Use --device cpu for a CPU run.")
    # Keep the host parallelism from multiplying inside the contour workers.
    torch.set_num_threads(1 if device.startswith("cuda") else min(8, os.cpu_count() or 1))
    lock = read_json(split_lock_json)
    full_query, per_k = locked_protocol(lock)
    selected = stratified_queries(full_query)
    if smoke:
        selected = selected[:1]
        per_k = {1: per_k[1][:1]}
    manifest = _subset_manifest(split_lock_json, selected, per_k)
    write_json(output_dir / ("smoke_subset.json" if smoke else "pv08_100q_subset.json"), manifest)
    query_ids = [r["id"] for r in selected]
    support_ids = sorted({rid for eps in per_k.values() for ep in eps for rid in ep["support_ids"]})
    n_predictions = len(query_ids) * sum(map(len, per_k.values()))
    rec_by_id = {r["id"]: r for r in lock["records"]}
    records = [rec_by_id[rid] for rid in support_ids] + selected
    all_ids = support_ids + query_ids
    root = tier_subset_root(resolve_essd_root(essd_root), TIER)
    missing = [r["id"] for r in records if not all((root / r[key]).is_file() for key in ("image_rel", "label_rel"))]
    if missing:
        raise FileNotFoundError(f"Missing locked PV08 image/label files under {root}: {missing}")
    native_support = {}
    for rid in support_ids:
        record = rec_by_id[rid]
        with Image.open(root / record["label_rel"]) as image:
            native = np.asarray(image)
            native = (native[..., 0] if native.ndim == 3 else native) > 0
        if list(native.shape) != record["native_hw"] or int(native.sum()) != record["raw_pos_pixels"]:
            raise ValueError(f"Native support mask does not match the locked record: {rid}")
        native_support[rid] = native

    print(f"[PV08] {len(query_ids)} queries, {len(support_ids)} unique support images, "
          f"{sum(map(len, per_k.values()))} locked episodes, device={device}", flush=True)
    rgb, masks, extractor = extract_dinov3_4layer_to_dir(
        records, subset_root=root, feat_dir=feat_dir, source_dir=source_dir,
        weights_path=weights, device=device, also_save_single_layer=True,
    )
    eval_records = [{**r, "mask": masks[r["id"]]} for r in selected]
    cfg = CorePVMinimalConfig()

    start = time.perf_counter()
    # The Step 2 S6 configuration equals the clean core with M2/M3A on, before PBDC.
    pipe = ThreeModulePipeline(get_clean_core_config(), refiner_cfg=None)
    old_caches = {
        key: build_pairwise_topk_cache_streaming(
            feat_dir, key, masks, all_ids, support_ids, grid_hw=grid, device=device, chunk_imgs=2,
        )
        for key, grid in zip(OLD_KEYS, (32, 64, 64))
    }
    old_tokens = {key: LazyDiskTokenMap(feat_dir, key, device, preload_ids=support_ids) for key in OLD_KEYS}
    old_aff = _OldAffinity(
        {rid: compute_dino_affinity_weights(old_tokens["deep_64"][rid], tau=pipe.cfg.aff_tau).half().cpu()
         for rid in all_ids}, device,
    )
    old_setup_ms = _elapsed_ms(start, device)

    start = time.perf_counter()
    banks = {
        rid: tuple(make_support_grid(tok, native_support[rid], grid)
                   for tok, grid in zip(_load_s1(feat_dir, rid, device), GRIDS))
        for rid in support_ids
    }
    minimal_setup_ms = _elapsed_ms(start, device)

    worker_rgb = {rid: rgb[rid] for rid in query_ids}
    pool = None
    if workers > 1:
        pool = ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_worker, initargs=(worker_rgb,),
        )
    else:
        WORKER_RGB.update(worker_rgb)
    comparisons = {}
    try:
        if pool is not None:
            list(pool.map(_worker_ready, range(workers)))
        for k, episodes in per_k.items():
            evaluations: dict[str, list[dict]] = {method: [] for method in METHODS}
            ms: dict[str, list[float]] = {method: [] for method in METHODS}
            diagnostics = []
            for ep in episodes:
                t_ep = time.perf_counter()
                ep_support_ids = ep["support_ids"]
                start = time.perf_counter()
                old = pipe.run_episode(old_caches, old_tokens, masks, old_aff, ep_support_ids, query_ids)
                old_probs, _ = old.to_legacy_outputs()
                old_masks = _refine_batch(pool, REF, old_probs, k, old.coarse_masks_512())
                old_ms = _elapsed_ms(start, device)
                evaluations[REF].append(evaluate_episode_unified(eval_records, old_masks, old_probs))
                del old, old_probs, old_masks

                start = time.perf_counter()
                supports = [banks[rid] for rid in ep_support_ids]
                calibration = calibrate_supports(supports, cfg)
                m1_ms = _elapsed_ms(start, device)
                m2_ms = 0.0
                fired = 0
                semantic_probs = {}
                recovered_probs = {}
                for rid in query_ids:
                    start = time.perf_counter()
                    query = _load_s1(feat_dir, rid, device)
                    score, semantic = infer_semantic(query, supports, calibration, cfg)
                    semantic_probs[rid] = probability_512(semantic)
                    m1_ms += _elapsed_ms(start, device)
                    start = time.perf_counter()
                    recovered, triggered = recover_probability(query[1], score, semantic, calibration, cfg)
                    recovered_probs[rid] = probability_512(recovered) if triggered else semantic_probs[rid]
                    m2_ms += _elapsed_ms(start, device)
                    fired += int(triggered)
                if any(not np.isfinite(prob).all() or prob.shape != (512, 512)
                       for probs in (semantic_probs, recovered_probs) for prob in probs.values()):
                    raise RuntimeError(f"Non-finite or misaligned probability in episode {k}/{ep['episode']}")

                for method, probs, upstream_ms in (
                    (M1, semantic_probs, m1_ms), (M2, recovered_probs, m1_ms + m2_ms),
                    (FULL, recovered_probs, m1_ms + m2_ms), (GUIDED, recovered_probs, m1_ms + m2_ms),
                ):
                    start = time.perf_counter()
                    if method in (M1, M2):
                        pred = {rid: p >= 0.5 for rid, p in probs.items()}
                    else:
                        pred = _refine_batch(pool, method, probs, k)
                    ms[method].append(upstream_ms + _elapsed_ms(start))
                    evaluations[method].append(evaluate_episode_unified(eval_records, pred, probs))
                ms[REF].append(old_ms)
                diagnostics.append({
                    "episode": ep["episode"], "support_ids": ep_support_ids,
                    **asdict(calibration), "m2_triggered": fired, "queries": len(query_ids),
                    "m2_trigger_fraction": fired / len(query_ids),
                })
                print(f"[PV08] K={k} ep={ep['episode']} "
                      f"ref={evaluations[REF][-1]['macro']['dice']:.4f} "
                      f"minimal={evaluations[FULL][-1]['macro']['dice']:.4f} "
                      f"M2={fired}/{len(query_ids)}  {time.perf_counter() - t_ep:.1f}s", flush=True)

            n_eval = len(query_ids) * len(episodes)
            methods = {}
            for method in METHODS:
                stats = aggregate_episodes_unified(evaluations[method], expected_episodes=len(episodes))
                setup = (old_setup_ms if method == REF else minimal_setup_ms) / n_predictions
                macro = {metric: (float(value) if np.isfinite(value) else None) for metric, value in stats["macro"].items()}
                methods[method] = {**macro, "ms_per_image": sum(ms[method]) / n_eval + setup}
            diff = {
                metric: None if methods[FULL][metric] is None else methods[FULL][metric] - methods[REF][metric]
                for metric in METRICS
            }
            comparisons[str(k)] = {
                "methods": methods, "minimal_minus_reference": diff, "episodes": diagnostics,
                "calibration_mean": {key: float(np.mean([r[key] for r in diagnostics]))
                                     for key in ("mu_fg", "mu_bg", "b", "T", "m2_trigger_fraction")},
            }
    finally:
        if pool is not None:
            pool.shutdown()

    summary = {
        "tier": TIER, "smoke": smoke, "query_count": len(query_ids),
        "site_count": len({r["site"] for r in selected}),
        "small_target_count": sum(r["target_fraction"] < SMALL_TF_THR for r in selected),
        "seed": SEED, "split_lock_sha256": manifest["split_lock_sha256"],
        "subset_sha256": hashlib.sha256("\n".join(query_ids).encode()).hexdigest(),
        "device": device, "gpu": torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
        "torch": str(torch.__version__), "workers": workers, "config": asdict(cfg),
        "encoder_source": PINNED_COMMIT, "encoder_features": extractor,
        "setup_ms": {"reference": old_setup_ms, "minimal": minimal_setup_ms},
        "latency_protocol": (
            "Inference wall time excluding DINO extraction and metric computation. "
            "Shared preparation is amortized across all query-episode predictions. "
            "CPU post-processing uses the same worker count for all methods."
        ),
        "shots": comparisons,
    }
    stem = "smoke" if smoke else "summary"
    write_json(output_dir / f"{stem}.json", summary)
    report = format_report(summary)
    (output_dir / f"{stem}_report.md").write_text(report, encoding="utf-8")
    print(report, flush=True)
    return summary


def format_report(summary: dict[str, Any]) -> str:
    headline = "CorePV-Minimal PV08_Ground smoke test" if summary["smoke"] else "CorePV-Minimal on PV08_Ground"
    lines = [
        f"# {headline}", "",
        f"{summary['query_count']} queries, {summary['site_count']} sites, "
        f"{summary['small_target_count']} small targets. Locked Step 2 episodes.", "",
        f"Split-lock SHA-256: `{summary['split_lock_sha256']}`.", "",
        f"Device: {summary['gpu'] or summary['device']}. CPU refinement workers: {summary['workers']}.", "",
        "Metrics average within sites and then across sites and episodes. " + summary["latency_protocol"], "",
    ]
    for k, result in summary["shots"].items():
        cal = result["calibration_mean"]
        lines.extend([
            f"## K={k} ({len(result['episodes'])} episodes)", "",
            "| Method | " + " | ".join(METRICS.values()) + " |",
            "| --- | " + " | ".join("---:" for _ in METRICS) + " |",
        ])
        rows = [*result["methods"].items(), ("Min_Full_PBDC - Ref_Old_S7_Full", result["minimal_minus_reference"])]
        for name, row in rows:
            cells = []
            for key in METRICS:
                value = row[key]
                precision = 2 if key == "ms_per_image" else 4
                sign = "+" if name not in METHODS else ""
                cells.append("N/A" if value is None else f"{value:{sign}.{precision}f}")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")
        lines.extend([
            "",
            f"Mean calibration: mu_fg = {cal['mu_fg']:.5f}, mu_bg = {cal['mu_bg']:.5f}, "
            f"b = {cal['b']:.5f}, T = {cal['T']:.5f}. "
            f"M2 triggered on {cal['m2_trigger_fraction']:.1%} of queries.", "",
        ])
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--essd-root", type=Path)
    parser.add_argument("--split-lock-json", type=Path, default=LOCK if LOCK.is_file() else ARCHIVED_LOCK)
    parser.add_argument("--source-dir", type=Path, default=OUTPUT / "dinov3_source")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--feat-cache-dir", type=Path, default=OUTPUT / "features")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--smoke", action="store_true", help="Run all methods on one real query and one locked episode.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    run(
        essd_root=args.essd_root, split_lock_json=args.split_lock_json,
        feat_dir=args.feat_cache_dir, source_dir=args.source_dir, weights=args.weights,
        output_dir=args.output_dir, device=args.device, workers=args.workers, smoke=args.smoke,
    )


if __name__ == "__main__":
    main()
