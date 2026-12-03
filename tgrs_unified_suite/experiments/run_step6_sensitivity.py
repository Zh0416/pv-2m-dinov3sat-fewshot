from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import multiprocessing
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pvfs.fast_bank import compute_dino_affinity_weights
from pvfs.io import read_json, write_json
from pvfs.modules import ThreeModulePipeline, get_clean_core_config
from pvfs.pv663_eval import LazyDiskTokenMap, build_pairwise_topk_cache_streaming
from tgrs_unified_suite.core.dataset_audit import (
    INTERNAL_ABLATION_TIER,
    build_tier_split_lock,
    resolve_essd_root,
    tier_subset_root,
)
from tgrs_unified_suite.core.features_4layer import extract_dinov3_4layer_to_dir
from tgrs_unified_suite.core.metrics_unified import aggregate_episodes_unified, evaluate_episode_unified
from tgrs_unified_suite.core.pbdc_ablation import PBDCUnifiedConfig, refine_mask_pbdc_unified

# Read-only RGB map for fork workers; PBDC config and k_shots are passed EXPLICITLY in each task tuple!
_FW_RGB_BY_ID: dict[str, np.ndarray] = {}


def _init_sens_worker(rgb_by_id: dict[str, np.ndarray]) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    global _FW_RGB_BY_ID
    _FW_RGB_BY_ID = rgb_by_id


def _pbdc_sensitivity_worker(
    args: tuple[str, np.ndarray, np.ndarray, PBDCUnifiedConfig, int],
) -> tuple[str, np.ndarray]:
    """Worker receives `p_cfg` and `k_shots` directly via task tuple (eliminates mutable global bugs)."""
    qid, m0, p0_f16, p_cfg, k_shots = args
    out = refine_mask_pbdc_unified(m0, _FW_RGB_BY_ID[qid], p0_f16.astype(np.float32), k_shots=k_shots, cfg=p_cfg)
    return qid, out["mask"]


DEFAULT_SWEEPS: dict[str, list[float | int]] = {
    "lambda_mid": [0.00, 0.15, 0.25, 0.35, 0.50, 0.70],
    "core_purity": [0.50, 0.70, 0.80, 0.85, 0.90, 0.95],
    "qsc_weight": [0.00, 0.20, 0.30, 0.40, 0.55, 0.70],
    "aff_eta": [0.00, 0.25, 0.40, 0.50, 0.65, 0.80],
    "w_sem": [0.00, 0.40, 0.65, 0.85, 1.10, 1.40],
    "max_shift_r": [2, 4, 5, 6, 8, 10],
}


def run_step6_sensitivity(
    *,
    essd_root: Path | None,
    split_lock_json: Path | None,
    source_dir: Path,
    feat_cache_dir: Path,
    output_dir: Path,
    tier: str = INTERNAL_ABLATION_TIER,
    episodes_per_k: int = 5,
    k_shot: int = 5,
    device: str = "cuda",
    num_workers: int | None = None,
) -> dict[str, Any]:
    """Step 6: 6-hyperparameter sensitivity scan on PV08_Ground under unified 4-layer 5-episode site-macro protocol."""
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    workers = num_workers if num_workers is not None else min(4, max(1, os.cpu_count() or 1))
    run_device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"

    root = resolve_essd_root(essd_root)
    sub_root = tier_subset_root(root, tier)
    if split_lock_json is not None and split_lock_json.is_file():
        sp = read_json(split_lock_json)
    else:
        sp = build_tier_split_lock(tier, root, episodes_per_k=episodes_per_k, k_values=(1, 3, 5))

    eps = [ep for ep in sp["episodes"] if int(ep["k"]) == k_shot][:episodes_per_k]
    rec_by_id = {r["id"]: r for r in sp["records"]}
    query_recs_raw = [r for r in sp["records"] if r["partition"] == "query_set"]
    unique_sup_ids = sorted({sid for ep in eps for sid in ep["support_ids"]})
    used_recs = [rec_by_id[rid] for rid in unique_sup_ids] + query_recs_raw
    all_ids = [r["id"] for r in used_recs]
    query_ids = [r["id"] for r in query_recs_raw]

    rgb_512_by_id, mask_512_by_id, _ = extract_dinov3_4layer_to_dir(
        used_recs, subset_root=sub_root, feat_dir=feat_cache_dir, source_dir=source_dir, device=run_device
    )
    query_records = [{**r, "mask": mask_512_by_id[r["id"]]} for r in query_recs_raw]
    tokens_by_key = {
        k: LazyDiskTokenMap(feat_cache_dir, k, run_device, preload_ids=unique_sup_ids)
        for k in ("deep_32", "deep_64", "mid_64")
    }
    core_cfg = get_clean_core_config()
    aff_cpu = {
        rid: compute_dino_affinity_weights(tokens_by_key["deep_64"][rid], tau=core_cfg.aff_tau).half().cpu()
        for rid in query_ids
    }

    class _LazyAff:
        def __contains__(self, k: object) -> bool:
            return k in aff_cpu

        def __getitem__(self, k: str) -> torch.Tensor:
            return aff_cpu[k].to(device=run_device, dtype=torch.float32)

    aff_map: Any = _LazyAff()
    base_caches = {
        k: build_pairwise_topk_cache_streaming(
            feat_cache_dir, k, mask_512_by_id, all_ids, unique_sup_ids, grid_hw=ghw, core_purity=0.85, top_m=3, device=run_device
        )
        for k, ghw in (("deep_32", 32), ("deep_64", 64), ("mid_64", 64))
    }

    q_rgb_only = {qid: rgb_512_by_id[qid] for qid in query_ids}
    _init_sens_worker(q_rgb_only)
    pool: ProcessPoolExecutor | None = None
    if workers > 1:
        pool = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_init_sens_worker,
            initargs=(q_rgb_only,),
        )

    def _eval_cfg(m_cfg: Any, p_cfg: PBDCUnifiedConfig, caches_use: dict[str, dict]) -> dict[str, float]:
        pipe = ThreeModulePipeline(m_cfg, refiner_cfg=None)
        ep_evals = []
        for ep in eps:
            out = pipe.run_episode(caches_use, tokens_by_key, mask_512_by_id, aff_map, ep["support_ids"], query_ids)
            p_c, _ = out.to_legacy_outputs()
            m_c = out.coarse_masks_512()
            tasks = [(qid, m_c[qid], p_c[qid].astype(np.float16), p_cfg, k_shot) for qid in query_ids]
            it_res = pool.map(_pbdc_sensitivity_worker, tasks, chunksize=8) if pool is not None else map(_pbdc_sensitivity_worker, tasks)
            m_fin = {qid: mf for qid, mf in it_res}
            ep_evals.append(evaluate_episode_unified(query_records, m_fin, p_c))
        return aggregate_episodes_unified(ep_evals, expected_episodes=len(eps))["macro"]

    sweep_results: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for param, vals in DEFAULT_SWEEPS.items():
        for v in vals:
            m_cfg = core_cfg
            p_cfg = PBDCUnifiedConfig(enabled=True)
            caches_use = base_caches
            if param == "lambda_mid":
                m_cfg = replace(core_cfg, lambda_mid=float(v), use_mid_fusion=(float(v) > 0.0))
            elif param == "core_purity":
                caches_use = {
                    k: build_pairwise_topk_cache_streaming(
                        feat_cache_dir, k, mask_512_by_id, all_ids, unique_sup_ids,
                        grid_hw=ghw, core_purity=float(v), top_m=3, device=run_device
                    )
                    for k, ghw in (("deep_32", 32), ("deep_64", 64), ("mid_64", 64))
                }
            elif param == "qsc_weight":
                m_cfg = replace(core_cfg, qsc_weight=float(v), use_self_rescue=(float(v) > 0.0))
            elif param == "aff_eta":
                m_cfg = replace(core_cfg, aff_eta=float(v), use_affinity=(float(v) > 0.0))
            elif param == "w_sem":
                p_cfg = PBDCUnifiedConfig(enabled=True, w_sem=float(v))
            elif param == "max_shift_r":
                r_int = int(v)
                p_cfg = PBDCUnifiedConfig(
                    enabled=True,
                    max_shift_r=r_int,
                    candidate_shifts=tuple(range(-r_int, r_int + 1)),
                )

            macro = _eval_cfg(m_cfg, p_cfg, caches_use)
            sweep_results[param].append({"value": v, **macro})
            print(
                f"[Step 6 Sensitivity {tier}] {param}={v} -> Dice={macro['dice']:.4f} "
                f"BF1@1={macro['bf1_1px']:.4f} BF1@2={macro['boundary_f1']:.4f}",
                flush=True,
            )

    if pool is not None:
        pool.shutdown(wait=True)

    summary = {
        "schema": "tgrs-unified-step6-sensitivity-v3",
        "elapsed_sec": float(time.perf_counter() - t0),
        "tier": tier,
        "k_shot": k_shot,
        "episodes_per_k": episodes_per_k,
        "sweeps": dict(sweep_results),
    }
    write_json(output_dir / "step6_sensitivity_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 6: Unified 4-Layer PV08_Ground 6-Hyperparameter Sensitivity Scan.")
    parser.add_argument("--essd-root", type=Path, default=None)
    parser.add_argument("--split-lock-json", type=Path, default=None)
    parser.add_argument("--source-dir", type=Path, default=Path("/tmp/dinov3_src"))
    parser.add_argument("--feat-cache-dir", type=Path, default=Path("/tmp/pv08_ground_4layer_feats"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/step6_sensitivity"))
    parser.add_argument("--episodes-per-k", type=int, default=5)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num-workers", type=int, default=None)
    args = parser.parse_args()

    run_step6_sensitivity(
        essd_root=args.essd_root,
        split_lock_json=args.split_lock_json,
        source_dir=args.source_dir,
        feat_cache_dir=args.feat_cache_dir,
        output_dir=args.output_dir,
        episodes_per_k=args.episodes_per_k,
        device=args.device,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
