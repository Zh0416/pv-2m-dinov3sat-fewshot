"""Paired zero-tuning PV01, six-scene PV03, and PV08 tests of locked CorePV-Minimal v2."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
import multiprocessing
import os
from pathlib import Path
import random
import sys
import tempfile
import time

import cv2
import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pvfs.fast_bank import compute_dino_affinity_weights
from pvfs.io import read_json, sha256_file, write_json
from pvfs.modules import ThreeModulePipeline, get_clean_core_config
from pvfs.pv663_eval import LazyDiskTokenMap, build_pairwise_topk_cache_streaming
from tgrs_unified_suite.core import corepv_minimal as v1
from tgrs_unified_suite.core import corepv_minimal_v2 as v2
from tgrs_unified_suite.core.dataset_audit import (
    load_mask_binary_512, load_rgb_native_1024_and_512, resolve_essd_root,
)
from tgrs_unified_suite.core.features_4layer import extract_dinov3_4layer_to_dir, feat_file_path
from tgrs_unified_suite.core.metrics_unified import (
    SMALL_TF_THR, aggregate_episodes_unified, evaluate_episode_unified,
)
from tgrs_unified_suite.experiments import run_pv08_100q_minimal as original

OUTPUTS = ROOT / "tgrs_unified_suite" / "outputs"
OUTPUT = OUTPUTS / "cross_res_100q_minimal_v2"
PV01_LOCK = OUTPUTS / "step1_audit" / "pv01_rooftop_split_lock.json"
PV03_LOCK = ROOT / "external_baselines/results/pv03_all7/pv03_split_and_episodes_lock.json"
PV08_LOCK = original.ARCHIVED_LOCK
PV08_SUBSET = original.OUTPUT / "pv08_100q_subset.json"
SHOTS = original.SHOTS
SEED = 42
QUERY_CAP = 100
REF, M1, M2, FULL, GUIDED = METHODS = (
    "Ref_Old_S7_Full", "V2_M1_Only", "V2_M1_M2", "V2_Full_PBDC", "V2_M1_M2_GF",
)
METRICS = original.METRICS
OLD_KEYS = original.OLD_KEYS
FEATURE_GRIDS = dict(zip(OLD_KEYS + v1.FEATURE_KEYS, (32, 64, 64, 32, 64)))
GF_CONFIG = replace(v2.LOCKED_CONFIG, refiner_mode="guided_filter")
WORKER_RGB: dict[str, np.ndarray] = {}


@dataclass(frozen=True)
class Dataset:
    key: str
    name: str
    folder: str
    lock_name: str
    count: int
    sites: int
    scenes: tuple[str, ...]
    legacy_scene_metrics: bool = False


DATASETS = (
    Dataset("pv01", "PV01 (0.1 m)", "PV01", "TGRS Step 1 PV01_Rooftop", 515, 25,
            ("Brick", "FlatConcrete", "SteelTile")),
    Dataset("pv03", "PV03 (0.3 m)", "PV03", "PV03 external six-scene protocol", 561, 123,
            ("Cropland", "Grassland", "SalineAlkali", "Shrubwood", "WaterSurface", "Rooftop"), True),
    Dataset("pv08", "PV08_Ground (0.8 m)", "PV08", "TGRS Step 2 PV08_Ground", 544, 117, ("Ground",)),
)


def _pv03_paths(row: dict) -> dict:
    scene = row["scene_type"]
    folder = "PV03_Rooftop" if scene == "Rooftop" else f"PV03_Ground_{scene}"
    stem = row["id"].removeprefix(f"{scene}_")
    if not stem.startswith("PV03_"):
        raise ValueError(f"Unexpected image ID in the PV03 lock: {row['id']}")
    return {**row, "image_rel": f"{folder}/{stem}.bmp", "label_rel": f"{folder}/{stem}_label.bmp"}


def load_protocol(spec: Dataset, lock_path: Path) -> tuple[list[dict], dict[str, dict], dict[int, list[dict]]]:
    lock = read_json(lock_path)
    rows = [_pv03_paths(row) if spec.legacy_scene_metrics else row for row in lock["records"]]
    by_id = {row["id"]: row for row in rows}
    query = [row for row in rows if row["partition"] == "query_set"]
    support_sites = {row["site"] for row in rows if row["partition"] == "support_pool"}
    query_sites = {row["site"] for row in query}
    if ((len(query), len(query_sites)) != (spec.count, spec.sites)
            or support_sites & query_sites or len(by_id) != len(rows)
            or {row["scene_type"] for row in query} != set(spec.scenes)
            or any(not row["positive"] for row in rows)):
        raise ValueError(f"{spec.name}: unexpected queries, scenes or geographic partition in {lock_path}")
    if lock["min_dist_km"] <= lock["cluster_km"] * 0.99:
        raise ValueError(f"{spec.name}: inadequate locked support/query separation")

    episodes: dict[int, list[dict]] = {k: [] for k in SHOTS}
    for ep in lock["episodes"]:
        k = int(ep["k"])
        support = [by_id[rid] for rid in ep["support_ids"]]
        sites = [row["site"] for row in support]
        if (k not in episodes or len(support) != k or len(set(sites)) != k
                or sites != ep["support_sites"] or any(row["partition"] != "support_pool" for row in support)):
            raise ValueError(f"{spec.name}: invalid locked support assignment for K={k}/{ep['episode']}")
        episodes[k].append(ep)
    if any(len(eps) != 5 or len({ep["episode"] for ep in eps}) != 5 for eps in episodes.values()):
        raise ValueError(f"{spec.name}: the protocol must contain five episodes for each shot")
    return query, by_id, episodes


def _small(row: dict) -> bool:
    return row["target_fraction"] < SMALL_TF_THR


def sample_queries(rows: list[dict], seed: int = SEED) -> list[dict]:
    """Balance scenes, match the global small-target quota, and prefer underrepresented sites."""
    if len(rows) <= QUERY_CAP:
        return list(rows)
    rng = random.Random(seed)
    scenes: dict[str, list[dict]] = defaultdict(list)
    for row in sorted(rows, key=lambda item: item["id"]):
        scenes[row["scene_type"]].append(row)
    scene_order = sorted(scenes)
    rng.shuffle(scene_order)
    quotas = dict.fromkeys(scene_order, 0)
    for _ in range(QUERY_CAP):
        scene = min((key for key in scene_order if quotas[key] < len(scenes[key])), key=quotas.__getitem__)
        quotas[scene] += 1

    small_counts = {key: sum(map(_small, members)) for key, members in scenes.items()}
    small_quotas = {key: max(0, quotas[key] - (len(scenes[key]) - small_counts[key])) for key in scenes}
    maximum = {key: min(small_counts[key], quotas[key]) for key in scenes}
    desired = {key: quotas[key] * small_counts[key] / len(scenes[key]) for key in scenes}
    target = round(QUERY_CAP * sum(small_counts.values()) / len(rows))
    target = min(sum(maximum.values()), max(sum(small_quotas.values()), target))
    while sum(small_quotas.values()) < target:
        key = max((s for s in scene_order if small_quotas[s] < maximum[s]),
                  key=lambda s: desired[s] - small_quotas[s])
        small_quotas[key] += 1

    remaining = {(scene, small): small_quotas[scene] if small else quotas[scene] - small_quotas[scene]
                 for scene in scene_order for small in (False, True)}
    pool: dict[tuple[str, bool], dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for scene in scene_order:
        for item in scenes[scene]:
            pool[scene, _small(item)][item["site"]].append(item)
    for site_pools in pool.values():
        for items in site_pools.values():
            rng.shuffle(items)

    site_use: Counter = Counter()
    chosen = []
    while any(remaining.values()):
        available = [key for key, slots in remaining.items() if slots]
        stratum = min(available, key=lambda key: sum(bool(v) and site_use[s] == 0
                                                    for s, v in pool[key].items()) / remaining[key])
        options = sorted(site for site, items in pool[stratum].items() if items)
        rng.shuffle(options)
        site = min(options, key=site_use.__getitem__)
        chosen.append(pool[stratum][site].pop())
        site_use[site] += 1
        remaining[stratum] -= 1
    rng.shuffle(chosen)
    return chosen


def _locked_pv08(rows: list[dict], episodes: dict[int, list[dict]], lock: Path, manifest: Path) -> list[dict]:
    subset = read_json(manifest)
    by_id = {row["id"]: row for row in rows}
    picked = [by_id[row["id"]] for row in subset["queries"]]
    exact = [{key: row[key] for key in ("id", "site", "target_fraction")} for row in picked]
    if (subset["split_lock_sha256"] != sha256_file(lock) or exact != subset["queries"]
            or subset["locked_episodes"] != [ep for k in SHOTS for ep in episodes[k]]
            or (len(picked), len({row["site"] for row in picked}), sum(map(_small, picked))) != (100, 100, 35)):
        raise ValueError("PV08 requires the exact archived 100-query subset and support episodes")
    return picked


def _metric_protocol(spec: Dataset) -> str:
    base = "Dice, IoU, BF1@1/2, Prec and Rec: image means within sites, equal-weight sites and episodes."
    if spec.legacy_scene_metrics:
        return (base + " PV03 Sm<5R: equal image weights among all locked <5% queries. "
                "The six-background Dice table also uses equal image weights within each scene, as in the PV03 legacy report.")
    return base + " Sm<5R: equal weight across sites with at least one locked <5% query."


def _manifest(spec: Dataset, picked: list[dict], full_query: list[dict], split: Path, episodes: dict) -> dict:
    return {
        "dataset": spec.key, "protocol": spec.lock_name, "split_lock_sha256": sha256_file(split),
        "seed": SEED, "source_query_count": len(full_query), "source_small_count": sum(map(_small, full_query)),
        "query_count": len(picked), "site_count": len({row["site"] for row in picked}),
        "small_count": sum(map(_small, picked)), "scene_counts": dict(Counter(row["scene_type"] for row in picked)),
        "queries": [{key: row[key] for key in ("id", "site", "scene_type", "target_fraction")} for row in picked],
        "locked_episodes": [ep for k in SHOTS for ep in episodes[k]],
    }


def _geometry(
    spec: Dataset, subset_root: Path, records: list[dict], query_ids: set[str], support_ids: set[str],
) -> tuple[dict, dict, dict]:
    rgb, masks, native_support = {}, {}, {}
    for row in records:
        rid = row["id"]
        path = subset_root / row["label_rel"]
        if spec.legacy_scene_metrics:
            with Image.open(path) as original_label:
                label = original_label.convert("L")
                raw = np.asarray(label) > 0
                mask = np.asarray(label.resize((512, 512), Image.Resampling.NEAREST)) > 0
            if float(mask.mean()) != row["target_fraction"]:
                raise ValueError(f"PV03 label differs from the archived nearest-neighbor lock: {rid}")
        else:
            mask, n_pos, native_hw = load_mask_binary_512(path)
            if list(native_hw) != row["native_hw"] or n_pos != row["raw_pos_pixels"]:
                raise ValueError(f"{spec.name}: native label differs from lock for {rid}")
            if rid in support_ids:
                with Image.open(path) as label:
                    raw = np.asarray(label)
                    if raw.ndim == 3:
                        raw = raw[..., 0]
                    raw = raw > 0
        masks[rid] = mask
        if rid in support_ids:
            native_support[rid] = raw
        if rid in query_ids:
            _, rgb[rid] = load_rgb_native_1024_and_512(subset_root / row["image_rel"])
    return rgb, masks, native_support


def _valid_features(payload: dict) -> dict[str, torch.Tensor]:
    return {key: value for key, grid in FEATURE_GRIDS.items()
            if isinstance(value := payload.get(key), torch.Tensor)
            and value.shape == (1024, grid, grid) and value.dtype == torch.float16}


def _save_features(path: Path, payload: dict) -> None:
    temp = path.with_suffix(".tmp.pt")
    torch.save(payload, temp)
    temp.replace(path)


def stage_features(
    spec: Dataset, records: list[dict], subset_root: Path, cache: Path, cache_sources: list[Path],
    source_dir: Path, weights: Path | None, device: str,
) -> dict:
    """Stage verified full caches and preserve any reusable tensors in partial caches."""
    cache.mkdir(parents=True, exist_ok=True)
    partial: dict[str, list[Path]] = {}
    missing = []
    single_layer_reused = 0
    for row in records:
        rid = row["id"]
        dest = feat_file_path(cache, rid)
        candidates = [dest, *(root / path / dest.name for root in cache_sources
                              for path in ("", spec.key, spec.folder))]
        usable = {}
        for candidate in dict.fromkeys(candidates):
            if not candidate.is_file():
                continue
            features = _valid_features(torch.load(candidate, map_location="cpu", weights_only=True))
            if features.keys() == FEATURE_GRIDS.keys():
                if candidate != dest:
                    if not dest.exists() and not dest.is_symlink():
                        try:
                            dest.symlink_to(candidate.resolve())
                        except OSError:
                            _save_features(dest, features)
                    else:
                        _save_features(dest, features)
                break
            if features:
                partial.setdefault(rid, []).append(candidate)
                for key, value in features.items():
                    usable.setdefault(key, value)
        else:
            if usable.keys() == FEATURE_GRIDS.keys():
                _save_features(dest, usable)
            else:
                missing.append(row)
                single_layer_reused += int(all(key in usable for key in v1.FEATURE_KEYS))

    print(f"{spec.name}: {len(records) - len(missing)} complete cached pairs; "
          f"{len(missing)} records need features; {single_layer_reused} retain both original Layer 23 maps.",
          flush=True)
    timing = {}
    if missing:
        with tempfile.TemporaryDirectory(prefix="extract_", dir=cache.parent) as temp:
            scratch = Path(temp)
            _, _, timing = extract_dinov3_4layer_to_dir(
                missing, subset_root=subset_root, feat_dir=scratch, source_dir=source_dir, weights_path=weights,
                device=device, also_save_single_layer=True,
            )
            for row in missing:
                rid = row["id"]
                fresh = feat_file_path(scratch, rid)
                dest = feat_file_path(cache, rid)
                if partial.get(rid):
                    payload = _valid_features(torch.load(fresh, map_location="cpu", weights_only=True))
                    for candidate in reversed(partial[rid]):
                        payload.update(_valid_features(torch.load(candidate, map_location="cpu", weights_only=True)))
                    _save_features(dest, payload)
                    fresh.unlink()
                else:
                    fresh.replace(dest)
    return {
        "required_images": len(records), "complete_cache_hits": len(records) - len(missing),
        "extracted_images": len(missing), "retained_single_layer_pairs": single_layer_reused,
        "extraction": timing,
    }


def _init_worker(rgb_by_id: dict[str, np.ndarray]) -> None:
    global WORKER_RGB
    WORKER_RGB = rgb_by_id
    original._init_worker(rgb_by_id)
    cv2.setNumThreads(0)


def _refine_query(task: tuple[str, str, np.ndarray, np.ndarray | None, int]) -> tuple[str, np.ndarray]:
    mode, rid, probability, mask, k = task
    if mode == REF:
        return original._refine_query((original.REF, rid, probability, mask, k))
    cfg = GF_CONFIG if mode == GUIDED else v2.LOCKED_CONFIG
    return rid, v2.refine_probability(probability, WORKER_RGB[rid], cfg)


def _refine_batch(pool, mode: str, probs: dict, k: int, coarse: dict | None = None) -> dict:
    tasks = ((mode, rid, prob, coarse[rid] if coarse is not None else None, k) for rid, prob in probs.items())
    results = map(_refine_query, tasks) if pool is None else pool.map(_refine_query, tasks, chunksize=2)
    return dict(results)


def _aggregate(
    spec: Dataset, stats: list[dict], selected: list[dict], ms_per_image: float,
) -> tuple[dict, dict]:
    merged = aggregate_episodes_unified(stats, expected_episodes=len(stats))
    macro = merged["macro"]
    if spec.legacy_scene_metrics:
        recall = [ep["images"][row["id"]]["recall"] for ep in stats for row in selected if _small(row)]
        macro["small_lt5pct_recall"] = float(np.mean(recall)) if recall else None
    scores = {key: (float(macro[key]) if macro[key] is not None and np.isfinite(macro[key]) else None)
              for key in METRICS if key != "ms_per_image"}
    per_scene = {
        scene: float(np.mean([ep["images"][row["id"]]["dice"] for ep in stats
                              for row in selected if row["scene_type"] == scene]))
        for scene in spec.scenes if any(row["scene_type"] == scene for row in selected)
    } if spec.legacy_scene_metrics else {}
    return {**scores, "ms_per_image": ms_per_image}, per_scene


@torch.inference_mode()
def run_dataset(
    spec: Dataset, essd_root: Path, lock_path: Path, pv08_subset: Path, output: Path, cache: Path,
    cache_sources: list[Path], source_dir: Path, weights: Path | None, device: str, workers: int, smoke: bool,
) -> dict:
    query, by_id, episodes = load_protocol(spec, lock_path)
    picked = (_locked_pv08(query, episodes, lock_path, pv08_subset)
              if spec.key == "pv08" else sample_queries(query))
    if smoke:
        regular = next(row for row in picked if not _small(row))
        small = next(row for row in picked if _small(row))
        picked = [small, regular]
        episodes = {k: eps[:1] for k, eps in episodes.items()}

    manifest = _manifest(spec, picked, query, lock_path, episodes)
    if spec.key != "pv08":
        write_json(output / f"{spec.key}_100q_subset.json", manifest)
    query_ids = [row["id"] for row in picked]
    support_ids = sorted({rid for eps in episodes.values() for ep in eps for rid in ep["support_ids"]})
    all_ids = support_ids + query_ids
    records = [by_id[rid] for rid in all_ids]
    n_predictions = len(query_ids) * sum(map(len, episodes.values()))
    subset_root = essd_root / spec.folder
    print(f"[{spec.name}] {len(query_ids)} queries, {manifest['site_count']} sites, "
          f"{manifest['small_count']} small targets, {len(support_ids)} distinct locked supports.", flush=True)

    rgb, masks, native = _geometry(spec, subset_root, records, set(query_ids), set(support_ids))
    feature_info = stage_features(spec, records, subset_root, cache, cache_sources, source_dir, weights, device)
    eval_rows = [{**row, "mask": masks[row["id"]]} for row in picked]

    start = time.perf_counter()
    old_pipe = ThreeModulePipeline(get_clean_core_config(), refiner_cfg=None)
    old_caches = {
        key: build_pairwise_topk_cache_streaming(
            cache, key, masks, all_ids, support_ids, grid_hw=FEATURE_GRIDS[key], device=device, chunk_imgs=2,
        )
        for key in OLD_KEYS
    }
    old_tokens = {key: LazyDiskTokenMap(cache, key, device, preload_ids=support_ids) for key in OLD_KEYS}
    old_affinity = original._OldAffinity({
        qid: compute_dino_affinity_weights(old_tokens["deep_64"][qid], tau=old_pipe.cfg.aff_tau).half().cpu()
        for qid in query_ids
    }, device)
    old_setup = original._elapsed_ms(start, device) / n_predictions

    start = time.perf_counter()
    cfg = v2.LOCKED_CONFIG
    support_bank = {
        rid: tuple(v1.make_support_grid(tok, native[rid], grid)
                   for tok, grid in zip(original._load_s1(cache, rid, device), v1.GRIDS))
        for rid in support_ids
    }
    v2_setup = original._elapsed_ms(start, device) / n_predictions

    shots = {}
    scene_breakdown = {}
    if workers == 1:
        _init_worker(rgb)
        pool = None
    else:
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                   initializer=_init_worker, initargs=(rgb,))
    try:
        if pool is not None:
            list(pool.map(original._worker_ready, range(workers)))
        for k, ep_list in episodes.items():
            evaluators = {method: [] for method in METHODS}
            latency = dict.fromkeys(METHODS, 0.0)
            diagnostics = []
            for ep in ep_list:
                start = time.perf_counter()
                old = old_pipe.run_episode(old_caches, old_tokens, masks, old_affinity, ep["support_ids"], query_ids)
                old_probs, _ = old.to_legacy_outputs()
                old_masks = _refine_batch(pool, REF, old_probs, k, old.coarse_masks_512())
                latency[REF] += original._elapsed_ms(start, device)
                evaluators[REF].append(evaluate_episode_unified(eval_rows, old_masks, old_probs))
                del old, old_masks, old_probs

                start = time.perf_counter()
                support = [support_bank[rid] for rid in ep["support_ids"]]
                calibration = v1.calibrate_supports(support, cfg)
                m1_ms = original._elapsed_ms(start, device)
                m2_ms = 0.0
                triggered = 0
                semantic_probs, recovered_probs = {}, {}
                for rid in query_ids:
                    start = time.perf_counter()
                    tokens = original._load_s1(cache, rid, device)
                    score, semantic = v1.infer_semantic(tokens, support, calibration, cfg)
                    semantic_probs[rid] = v1.probability_512(semantic)
                    m1_ms += original._elapsed_ms(start, device)
                    start = time.perf_counter()
                    recovered, fired = v2.recover_probability(tokens[1], score, semantic, calibration, cfg)
                    recovered_probs[rid] = v1.probability_512(recovered) if fired else semantic_probs[rid]
                    m2_ms += original._elapsed_ms(start, device)
                    triggered += int(fired)
                if any(p.shape != (512, 512) or not np.isfinite(p).all()
                       for group in (semantic_probs, recovered_probs) for p in group.values()):
                    raise ValueError(f"{spec.name}: invalid v2 probability at K={k}/{ep['episode']}")
                for method in (M1, M2, FULL, GUIDED):
                    probs = semantic_probs if method == M1 else recovered_probs
                    start = time.perf_counter()
                    predicted = (_refine_batch(pool, method, probs, k) if method in (FULL, GUIDED)
                                 else {rid: p >= 0.5 for rid, p in probs.items()})
                    latency[method] += m1_ms + (0 if method == M1 else m2_ms) + original._elapsed_ms(start)
                    evaluators[method].append(evaluate_episode_unified(eval_rows, predicted, probs))
                diagnostics.append({
                    "episode": ep["episode"], "support_ids": ep["support_ids"], **asdict(calibration),
                    "m2_trigger_percent": 100 * triggered / len(query_ids),
                })
                print(f"[{spec.name}] K={k} ep={ep['episode']} "
                      f"old Dice={evaluators[REF][-1]['macro']['dice']:.5f}, "
                      f"v2 Dice={evaluators[FULL][-1]['macro']['dice']:.5f}, "
                      f"M2={triggered}/{len(query_ids)}", flush=True)

            methods = {}
            scene_methods = {}
            for method in METHODS:
                ms = latency[method] / (len(ep_list) * len(query_ids)) + (old_setup if method == REF else v2_setup)
                methods[method], scene_methods[method] = _aggregate(spec, evaluators[method], picked, ms)
            delta = {metric: (methods[FULL][metric] - methods[REF][metric] if methods[FULL][metric] is not None else None)
                     for metric in METRICS}
            shots[str(k)] = {
                "methods": methods, "v2_minus_reference": delta, "diagnostic_episodes": diagnostics,
                "diagnostic_mean": {metric: float(np.mean([row[metric] for row in diagnostics]))
                                    for metric in ("mu_fg", "mu_bg", "b", "T", "m2_trigger_percent")},
            }
            if spec.legacy_scene_metrics and k in (1, 5):
                scene_breakdown[str(k)] = {scene: {
                    "count": manifest["scene_counts"][scene], REF: scene_methods[REF][scene],
                    FULL: scene_methods[FULL][scene], "delta_dice": scene_methods[FULL][scene] - scene_methods[REF][scene],
                } for scene in spec.scenes if scene in manifest["scene_counts"]}
    finally:
        if pool is not None:
            pool.shutdown()

    return {
        "schema": "corepv-minimal-v2-cross-res-100q-v1", "dataset": spec.key, "name": spec.name, "smoke": smoke,
        "sample": manifest, "metric_protocol": _metric_protocol(spec),
        "device": torch.cuda.get_device_name() if device == "cuda" else "CPU", "workers": workers,
        "config": {**asdict(cfg), "max_step": v2.MAX_STEP, "slope_penalty": 0, "edge_gain": 1},
        "features": feature_info, "shots": shots, "scene_dice": scene_breakdown,
    }


def _format_value(value: float | None, key: str, delta: bool) -> str:
    if value is None:
        return "N/A"
    digits = 2 if key == "ms_per_image" else 4
    return f"{value:{'+' if delta else ''}.{digits}f}"


def dataset_report(result: dict) -> str:
    sample = result["sample"]
    lines = [
        f"## {result['name']}", "",
        f"{sample['query_count']} queries from {sample['site_count']} sites, "
        f"{sample['small_count']} small targets. Device: {result['device']}.",
        f"Lock: {sample['protocol']} (`{sample['split_lock_sha256']}`).", "",
        result["metric_protocol"], "",
        "Scene counts: " + ", ".join(f"{key}={n}" for key, n in sorted(sample["scene_counts"].items())) + ".", "",
    ]
    for k, record in result["shots"].items():
        lines.extend([
            f"### K={k}, {len(record['diagnostic_episodes'])} locked episodes", "",
            "| Method | " + " | ".join(METRICS.values()) + " |",
            "| --- | " + " | ".join("---:" for _ in METRICS) + " |",
        ])
        rows = list(record["methods"].items()) + [(f"{FULL} - {REF}", record["v2_minus_reference"])]
        for name, row in rows:
            formatted = [_format_value(row[key], key, name not in METHODS) for key in METRICS]
            lines.append(f"| {name} | " + " | ".join(formatted) + " |")
        lines.append("")

    lines.extend([
        "### M1 calibration and soft M2 diagnostics", "",
        "| K | mu_fg | mu_bg | b | T | M2 trigger % |", "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for k, record in result["shots"].items():
        mean = record["diagnostic_mean"]
        keys = ("mu_fg", "mu_bg", "b", "T", "m2_trigger_percent")
        lines.append(f"| {k} | " + " | ".join(f"{mean[key]:.4f}" for key in keys) + " |")

    if result["scene_dice"]:
        lines.extend([
            "", "### PV03 Dice by background", "",
            "| K | Background | Images | Ref_Old_S7_Full | V2_Full_PBDC | Delta Dice |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ])
        for k, scenes in result["scene_dice"].items():
            for scene, row in scenes.items():
                lines.append(f"| {k} | {scene} | {row['count']} | {row[REF]:.4f} | "
                             f"{row[FULL]:.4f} | {row['delta_dice']:+.4f} |")
    return "\n".join(lines).rstrip() + "\n"


def _save_report(path: Path, text: str) -> None:
    temp = path.with_suffix(".tmp.md")
    temp.write_text(text, encoding="utf-8", newline="\n")
    temp.replace(path)


def save_dataset(output: Path, result: dict) -> None:
    key = result["dataset"]
    write_json(output / f"{key}_summary.json", result)
    _save_report(output / f"{key}_summary_report.md", dataset_report(result))
    summaries = [output / f"{spec.key}_summary.json" for spec in DATASETS]
    completed = [read_json(path) for path in summaries if path.is_file()]
    title = "# CorePV-Minimal v2 cross-resolution evaluation\n\n"
    settings = (
        "Zero-tuning locked model with omega=0.75, q_b=0.95, lambda_pos=0.40, lambda_s=0.85, R=6, "
        "max_step=3, unit edge gain and no slope penalty. All masks are scored on the 512x512 evaluation grid.\n\n"
        "Inference latency is wall-clock ms per image excluding backbone extraction and metric computation, "
        "with shared setup amortized across query-episode predictions and the same worker count per dataset.\n\n"
    )
    _save_report(output / "cross_res_summary_report.md", title + settings + "\n".join(map(dataset_report, completed)))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    keys = tuple(spec.key for spec in DATASETS)
    parser.add_argument("--datasets", nargs="+", choices=keys, default=keys)
    parser.add_argument("--essd-root", type=Path)
    parser.add_argument("--pv01-lock", type=Path, default=PV01_LOCK)
    parser.add_argument("--pv03-lock", type=Path, default=PV03_LOCK)
    parser.add_argument("--pv08-lock", type=Path, default=PV08_LOCK)
    parser.add_argument("--pv08-subset", type=Path, default=PV08_SUBSET)
    parser.add_argument("--cache-root", type=Path, default=OUTPUT / "features")
    parser.add_argument("--cache-source", type=Path, action="append", default=[])
    parser.add_argument("--source-dir", type=Path, default=OUTPUT / "dinov3_source")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--smoke", action="store_true", help="Two images and one locked episode per shot")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    torch.set_num_threads(1 if args.device == "cuda" else min(8, os.cpu_count() or 1))
    essd = resolve_essd_root(args.essd_root)
    output = args.output_dir / "smoke" if args.smoke else args.output_dir
    locks = {"pv01": args.pv01_lock, "pv03": args.pv03_lock, "pv08": args.pv08_lock}
    cache_sources = [*args.cache_source, original.OUTPUT / "features"]
    for spec in DATASETS:
        if spec.key not in args.datasets:
            continue
        result = run_dataset(spec, essd, locks[spec.key], args.pv08_subset, output, args.cache_root / spec.key,
                             cache_sources, args.source_dir, args.weights, args.device, args.workers, args.smoke)
        save_dataset(output, result)
        print(dataset_report(result), flush=True)


if __name__ == "__main__":
    main()
