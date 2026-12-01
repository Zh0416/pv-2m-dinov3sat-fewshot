from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import replace
import multiprocessing
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pvfs.data import area_target_32
from pvfs.fast_bank import compute_dino_affinity_weights
from pvfs.io import read_json, write_json
from pvfs.modules import (
    ModelConfig,
    PBDCConfig,
    ThreeModulePipeline,
    get_b0_32_config,
    get_clean_core_config,
    refine_mask_pbdc,
)
from pvfs.pv663_eval import (
    LazyDiskTokenMap,
    aggregate_pv663_episodes,
    build_pairwise_topk_cache_streaming,
    compare_pv663_methods,
    evaluate_pv663_episode,
    extract_pv663_features_to_dir,
    resolve_pv663_dirs,
)

# Shared fork worker state for PBDC
_FW_RGB_BY_ID: dict[str, np.ndarray] = {}
_FW_PBDC_CFG: PBDCConfig | None = None
_FW_K_SHOTS: int = 5


def _pbdc_worker(args: tuple[str, np.ndarray, np.ndarray]) -> tuple[str, np.ndarray]:
    qid, m0, p0_f16 = args
    assert _FW_PBDC_CFG is not None
    out = refine_mask_pbdc(m0, _FW_RGB_BY_ID[qid], p0_f16.astype(np.float32), k_shots=_FW_K_SHOTS, cfg=_FW_PBDC_CFG)
    return qid, out["mask"]


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def build_b0_b7_specs() -> list[tuple[str, ModelConfig, bool]]:
    """Return the exact 8 ablation configurations (B0~B7) without modifying any v3.1 constants.

    Tuple: (config_id, ModelConfig, use_pbdc)
    """
    b0 = get_b0_32_config()
    core = get_clean_core_config()
    return [
        ("B0_Baseline_32", replace(b0, name="B0_Baseline_32"), False),
        (
            "B1_MultiScale_Mid_B0Calib",
            replace(b0, name="B1_MultiScale_Mid_B0Calib", use_64=True, use_mid_fusion=True),
            False,
        ),
        (
            "B2_Full_M1",
            replace(core, name="B2_Full_M1", use_self_rescue=False, use_affinity=False),
            False,
        ),
        (
            "B3_Plus_M2_SR",
            replace(core, name="B3_Plus_M2_SR", use_self_rescue=True, use_affinity=False),
            False,
        ),
        (
            "B4_Plus_M3A_Aff",
            replace(core, name="B4_Plus_M3A_Aff", use_self_rescue=True, use_affinity=True),
            False,
        ),
        (
            "B5_Full_wo_M2",
            replace(core, name="B5_Full_wo_M2", use_self_rescue=False, use_affinity=True),
            True,
        ),
        (
            "B6_Full_wo_M3A",
            replace(core, name="B6_Full_wo_M3A", use_self_rescue=True, use_affinity=False),
            True,
        ),
        (
            "B7_Full_v31_PBDC",
            replace(core, name="B7_Full_v31_PBDC", use_self_rescue=True, use_affinity=True),
            True,
        ),
    ]


# Locked regression checkpoints from prior verified PV663 A0~A4 runs (5 episodes/K)
REGRESSION_CHECKS: list[tuple[str, str, str, float]] = [
    ("1", "B0_Baseline_32", "dice", 0.6139),
    ("1", "B2_Full_M1", "iou", 0.7124),
    ("1", "B4_Plus_M3A_Aff", "dice", 0.8121),
    ("1", "B7_Full_v31_PBDC", "iou", 0.7356),
    ("1", "B7_Full_v31_PBDC", "bf1_1px", 0.3337),
    ("3", "B0_Baseline_32", "dice", 0.7990),
    ("3", "B7_Full_v31_PBDC", "dice", 0.8678),
    ("3", "B7_Full_v31_PBDC", "boundary_f1", 0.6217),
    ("5", "B0_Baseline_32", "dice", 0.7964),
    ("5", "B2_Full_M1", "dice", 0.8589),
    ("5", "B3_Plus_M2_SR", "dice", 0.8649),
    ("5", "B4_Plus_M3A_Aff", "dice", 0.8675),
    ("5", "B7_Full_v31_PBDC", "dice", 0.8705),
    ("5", "B7_Full_v31_PBDC", "boundary_f1", 0.6208),
]


def _run_pbdc_parallel(
    q_ids: list[str],
    m_coarse: dict[str, np.ndarray],
    p_coarse: dict[str, np.ndarray],
    rgb_by_id: dict[str, np.ndarray],
    pbdc_cfg: PBDCConfig,
    k_shots: int,
    workers: int,
) -> dict[str, np.ndarray]:
    global _FW_RGB_BY_ID, _FW_PBDC_CFG, _FW_K_SHOTS
    _FW_RGB_BY_ID = rgb_by_id
    _FW_PBDC_CFG = pbdc_cfg
    _FW_K_SHOTS = k_shots
    tasks = [(qid, m_coarse[qid], p_coarse[qid].astype(np.float16)) for qid in q_ids]
    out: dict[str, np.ndarray] = {}
    use_fork = (workers > 1) and (sys.platform != "win32") and ("fork" in multiprocessing.get_all_start_methods())
    if use_fork:
        ctx = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            for qid, m_ref in ex.map(_pbdc_worker, tasks, chunksize=8):
                out[qid] = m_ref
    else:
        for t in tasks:
            qid, m_ref = _pbdc_worker(t)
            out[qid] = m_ref
    return out


def benchmark_b0_b7_latency(
    specs: list[tuple[str, ModelConfig, bool]],
    caches: dict[str, dict],
    tokens_by_key: dict[str, Any],
    mask_by_id: dict[str, np.ndarray],
    rgb_by_id: dict[str, np.ndarray],
    aff_by_id: dict[str, torch.Tensor],
    ep_k5_list: list[dict[str, Any]],
    query_ids: list[str],
    pbdc_cfg: PBDCConfig,
    workers: int,
    n_bench_imgs: int = 60,
) -> dict[str, float]:
    """Measure pure model inference + post-processing latency (ms/img), excluding disk I/O & metrics.

    Includes 5 warmup episodes before timing with torch.cuda.synchronize().
    """
    idx_pick = np.linspace(0, len(query_ids) - 1, min(n_bench_imgs, len(query_ids)), dtype=int)
    q_sub = [query_ids[int(i)] for i in idx_pick]
    core_cfg = get_clean_core_config()

    # Preload deep_64 tokens for q_sub so disk I/O is excluded from timing
    q_tok64 = {qid: tokens_by_key["deep_64"][qid] for qid in q_sub}
    tok_preloaded = {
        "deep_32": tokens_by_key["deep_32"],
        "mid_64": tokens_by_key["mid_64"],
        "deep_64": {**{sid: tokens_by_key["deep_64"][sid] for ep in ep_k5_list for sid in ep["support_ids"]}, **q_tok64},
    }

    # Measure affinity graph construction time per image (pure GPU)
    _sync()
    t0 = time.perf_counter()
    for qid in q_sub:
        _ = compute_dino_affinity_weights(q_tok64[qid], tau=core_cfg.aff_tau)
    _sync()
    aff_graph_ms = (time.perf_counter() - t0) * 1000.0 / len(q_sub)

    lat_ms: dict[str, float] = {}
    for name, cfg, use_pbdc in specs:
        pipe = ThreeModulePipeline(cfg, refiner_cfg=None)
        # 5 warmup episodes
        for w_i in range(5):
            ep_w = ep_k5_list[w_i % len(ep_k5_list)]
            _ = pipe.run_episode(caches, tok_preloaded, mask_by_id, aff_by_id, ep_w["support_ids"], q_sub[:10])

        # Timed GPU forward pass across all K=5 episodes
        _sync()
        t0 = time.perf_counter()
        last_out = None
        for ep in ep_k5_list:
            last_out = pipe.run_episode(caches, tok_preloaded, mask_by_id, aff_by_id, ep["support_ids"], q_sub)
        _sync()
        gpu_ms = (time.perf_counter() - t0) * 1000.0 / (len(ep_k5_list) * len(q_sub))
        if cfg.use_affinity:
            gpu_ms += aff_graph_ms

        pbdc_ms = 0.0
        if use_pbdc and last_out is not None:
            p_c, _ = last_out.to_legacy_outputs()
            m_c = last_out.coarse_masks_512()
            t1 = time.perf_counter()
            _ = _run_pbdc_parallel(q_sub, m_c, p_c, rgb_by_id, pbdc_cfg, k_shots=5, workers=workers)
            pbdc_ms = (time.perf_counter() - t1) * 1000.0 / len(q_sub)

        lat_ms[name] = float(gpu_ms + pbdc_ms)
        print(f"[Latency B0-B7] {name:26s}: {lat_ms[name]:6.2f} ms/img (gpu={gpu_ms:.2f}, pbdc={pbdc_ms:.2f})", flush=True)
    return lat_ms


def format_reports_and_csv(summary: dict[str, Any], output_dir: Path) -> str:
    meta = summary["meta"]
    order = [name for name, _, _ in build_b0_b7_specs()]
    lat = summary["latency_ms_per_img"]

    lines = [
        "=== PV663 (0.8m) COMPLETE INTERNAL ABLATION REPORT (B0~B7, v3.1-PBDC-Pure) ===",
        f"Hardware: GPU={meta['gpu']} | CPUs={meta['cpus']} | Split: {meta['support_sites']} sup / {meta['query_sites']} qry ({meta['query_images']} imgs)",
        f"Episodes/K: {meta['episodes_per_k']} | K-shot settings: 1, 3, 5 | Total Elapsed: {summary['elapsed_sec']/60:.1f} min",
    ]
    md_lines = [
        "# PV663 (0.8m) 完整内部消融实验报告（B0~B7, `v3.1-pbdc-pure`）\n",
        f"- **硬件**：`{meta['gpu']}` / `{meta['cpus']} vCPUs`",
        f"- **划分**：`{meta['support_sites']}` Support 站点 / `{meta['query_sites']}` 独立 Query 站点（`{meta['query_images']}` 张），`{meta['episodes_per_k']} episodes/K`\n",
    ]
    csv_rows: list[dict[str, Any]] = []

    for k in ("1", "3", "5"):
        lines.append(f"\n--- K={k}-shot (116 geo sites, 510 query imgs x {meta['episodes_per_k']} eps) ---")
        md_lines.append(f"## K = {k}-shot（116 个独立地理站点宏平均）\n")
        md_lines.append("| 配置 | Dice | IoU | BF1@1 | BF1@2 | Recall | Precision | Sm<5% Rec | Latency (ms/img) |")
        md_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for mname in order:
            res = summary["methods"][mname][k]
            m = res["macro"]
            sm_r = float(res["strata"].get("small_lt5pct", {}).get("recall", 0.0))
            ms = float(lat.get(mname, 0.0))
            lines.append(
                f"  {mname:26s}: Dice={m['dice']:.4f} IoU={m['iou']:.4f} "
                f"BF1@1={m['bf1_1px']:.4f} BF1@2={m['boundary_f1']:.4f} "
                f"Rec={m['recall']:.4f} Prec={m['precision']:.4f} Sm<5R={sm_r:.4f} | Lat={ms:6.2f} ms/img"
            )
            md_lines.append(
                f"| `{mname}` | {m['dice']:.4f} | {m['iou']:.4f} | {m['bf1_1px']:.4f} | "
                f"{m['boundary_f1']:.4f} | {m['recall']:.4f} | {m['precision']:.4f} | {sm_r:.4f} | {ms:.2f} |"
            )
            csv_rows.append(
                {
                    "k_shot": int(k),
                    "config": mname,
                    "dice": round(m["dice"], 6),
                    "iou": round(m["iou"], 6),
                    "bf1_1px": round(m["bf1_1px"], 6),
                    "bf1_2px": round(m["boundary_f1"], 6),
                    "recall": round(m["recall"], 6),
                    "precision": round(m["precision"], 6),
                    "small_lt5pct_recall": round(sm_r, 6),
                    "latency_ms_per_img": round(ms, 3),
                }
            )
        md_lines.append("")

    lines.append("\n--- Paired Site Bootstrap Deltas (116 Geographic Sites, Stepwise + Leave-One-Out) ---")
    for cname, cdict in summary["comparisons"].items():
        lines.append(f"[{cname}]")
        for k in ("1", "3", "5"):
            c = cdict[k]
            lines.append(
                f"  K={k}: dDice={c['dice']['mean_delta']:+.4f} CI{[round(x,4) for x in c['dice']['ci95']]} "
                f"({c['dice']['improved_sites']}/{c['dice']['total_sites']}) | "
                f"dBF1@1={c['bf1_1px']['mean_delta']:+.4f} CI{[round(x,4) for x in c['bf1_1px']['ci95']]} | "
                f"dBF1@2={c['boundary_f1']['mean_delta']:+.4f} CI{[round(x,4) for x in c['boundary_f1']['ci95']]} | "
                f"dSm<5R={c['small_lt5pct_recall_delta']:+.4f}"
            )

    lines.append("\n--- Regression Consistency Verification vs Prior Verified A0~A4 ---")
    for chk in summary["regression_checks"]:
        status = "PASS" if chk["pass"] else "DIFF"
        lines.append(
            f"  [{status}] K={chk['k']} {chk['config']:18s} {chk['metric']:11s}: "
            f"got={chk['actual']:.4f} expected={chk['expected']:.4f} diff={chk['diff']:+.5f}"
        )

    report_txt = "\n".join(lines) + "\n"
    (output_dir / "pv663_ablation_b0_b7_report.txt").write_text(report_txt, encoding="utf-8")
    (output_dir / "pv663_ablation_b0_b7_table.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    with (output_dir / "pv663_ablation_b0_b7_table.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    return report_txt


def run_pv663_ablation_b0_b7(
    *,
    split_json: Path,
    episodes_json: Path,
    source_dir: Path,
    dino_feat_dir: Path,
    output_dir: Path,
    episodes_per_k: int = 5,
    device: str = "cuda",
    num_workers: int | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    workers = num_workers if num_workers is not None else min(4, max(1, os.cpu_count() or 1))
    run_device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    sp = read_json(split_json)
    ep_lock = read_json(episodes_json)
    ep_by_k: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ep in ep_lock["episodes"]:
        k = int(ep["k"])
        if len(ep_by_k[k]) < episodes_per_k:
            ep_by_k[k].append(ep)

    rec_by_id = {r["id"]: r for r in sp["records"]}
    query_recs_raw = [r for r in sp["records"] if r["partition"] == "query_set"]
    query_ids = [r["id"] for r in query_recs_raw]
    unique_sup_ids = sorted({sid for eps in ep_by_k.values() for ep in eps for sid in ep["support_ids"]})
    used_recs = [rec_by_id[rid] for rid in unique_sup_ids] + query_recs_raw
    used_ids = [r["id"] for r in used_recs]

    img_dir, msk_dir = resolve_pv663_dirs(None, None)
    print(f"[PV663 B0-B7] Extracting/loading DINOv3-SAT features for {len(used_recs)} images...", flush=True)
    rgb_512_by_id, mask_512_by_id = extract_pv663_features_to_dir(
        used_recs, image_dir=img_dir, mask_dir=msk_dir, feat_dir=dino_feat_dir, source_dir=source_dir, device=run_device
    )
    query_records = [{**r, "mask": mask_512_by_id[r["id"]], "y32": area_target_32(mask_512_by_id[r["id"]])} for r in query_recs_raw]

    tokens_by_key = {
        k: LazyDiskTokenMap(dino_feat_dir, k, run_device, preload_ids=unique_sup_ids)
        for k in ("deep_32", "deep_64", "mid_64")
    }
    caches = {
        k: build_pairwise_topk_cache_streaming(
            dino_feat_dir, k, mask_512_by_id, used_ids, unique_sup_ids, grid_hw=ghw, core_purity=0.85, top_m=3, device=run_device
        )
        for k, ghw in (("deep_32", 32), ("deep_64", 64), ("mid_64", 64))
    }
    core_cfg = get_clean_core_config()
    aff_by_id = {rid: compute_dino_affinity_weights(tokens_by_key["deep_64"][rid], tau=core_cfg.aff_tau) for rid in query_ids}

    specs = build_b0_b7_specs()
    pbdc_cfg = PBDCConfig(enabled=True)

    # 1. Measure pure inference + post-processing latency (ms/img) with 5-episode warmup & CUDA sync
    lat_ms = benchmark_b0_b7_latency(
        specs, caches, tokens_by_key, mask_512_by_id, rgb_512_by_id, aff_by_id, ep_by_k[5], query_ids, pbdc_cfg, workers
    )

    # 2. Run full B0~B7 evaluation across K = 1, 3, 5 (reusing shared coarse passes for B3/B6 and B4/B7)
    pipes = {name: ThreeModulePipeline(cfg, refiner_cfg=None) for name, cfg, _ in specs}
    methods_res: dict[str, dict[str, Any]] = defaultdict(dict)

    for k in (1, 3, 5):
        t_k = time.perf_counter()
        eps = ep_by_k[k]
        ev_map: dict[str, list[dict]] = defaultdict(list)
        for ep_idx, ep in enumerate(eps, 1):
            sup_ids = ep["support_ids"]

            # B0, B1, B2 (no PBDC)
            for mname in ("B0_Baseline_32", "B1_MultiScale_Mid_B0Calib", "B2_Full_M1"):
                out = pipes[mname].run_episode(caches, tokens_by_key, mask_512_by_id, aff_by_id, sup_ids, query_ids)
                p_c, s32_c = out.to_legacy_outputs()
                ev_map[mname].append(evaluate_pv663_episode(query_records, out.coarse_masks_512(), p_c, s32_c))

            # B3 (+M2) & B6 (Full w/o M3A = B3 + PBDC)
            out_b3 = pipes["B3_Plus_M2_SR"].run_episode(caches, tokens_by_key, mask_512_by_id, aff_by_id, sup_ids, query_ids)
            p_b3, s32_b3 = out_b3.to_legacy_outputs()
            m_b3 = out_b3.coarse_masks_512()
            ev_map["B3_Plus_M2_SR"].append(evaluate_pv663_episode(query_records, m_b3, p_b3, s32_b3))
            m_b6 = _run_pbdc_parallel(query_ids, m_b3, p_b3, rgb_512_by_id, pbdc_cfg, k_shots=k, workers=workers)
            ev_map["B6_Full_wo_M3A"].append(evaluate_pv663_episode(query_records, m_b6, p_b3, s32_b3))

            # B4 (+M3A) & B7 (Full v3.1 = B4 + PBDC)
            out_b4 = pipes["B4_Plus_M3A_Aff"].run_episode(caches, tokens_by_key, mask_512_by_id, aff_by_id, sup_ids, query_ids)
            p_b4, s32_b4 = out_b4.to_legacy_outputs()
            m_b4 = out_b4.coarse_masks_512()
            ev_map["B4_Plus_M3A_Aff"].append(evaluate_pv663_episode(query_records, m_b4, p_b4, s32_b4))
            m_b7 = _run_pbdc_parallel(query_ids, m_b4, p_b4, rgb_512_by_id, pbdc_cfg, k_shots=k, workers=workers)
            ev_map["B7_Full_v31_PBDC"].append(evaluate_pv663_episode(query_records, m_b7, p_b4, s32_b4))

            # B5 (Full w/o M2 = M1 + M3A + PBDC)
            out_b5 = pipes["B5_Full_wo_M2"].run_episode(caches, tokens_by_key, mask_512_by_id, aff_by_id, sup_ids, query_ids)
            p_b5, s32_b5 = out_b5.to_legacy_outputs()
            m_b5 = _run_pbdc_parallel(query_ids, out_b5.coarse_masks_512(), p_b5, rgb_512_by_id, pbdc_cfg, k_shots=k, workers=workers)
            ev_map["B5_Full_wo_M2"].append(evaluate_pv663_episode(query_records, m_b5, p_b5, s32_b5))

            print(f"[PV663 B0-B7 K={k}] Ep {ep_idx}/{len(eps)} done ({(time.perf_counter()-t_k)/60:.1f}m)", flush=True)

        for name, _, _ in specs:
            methods_res[name][str(k)] = aggregate_pv663_episodes(ev_map[name], expected_episodes=len(eps))
            m = methods_res[name][str(k)]["macro"]
            sm_r = methods_res[name][str(k)]["strata"].get("small_lt5pct", {}).get("recall", 0.0)
            print(f"  -> [K={k}] {name:26s}: Dice={m['dice']:.4f} IoU={m['iou']:.4f} BF1@2={m['boundary_f1']:.4f} Sm<5R={sm_r:.4f}", flush=True)

    # 3. Paired Site Bootstrap comparisons (Stepwise + Leave-One-Out)
    comp_pairs = (
        ("B1_vs_B0_PureFeatures", "B1_MultiScale_Mid_B0Calib", "B0_Baseline_32"),
        ("B2_vs_B1_ZeroLeakCalib", "B2_Full_M1", "B1_MultiScale_Mid_B0Calib"),
        ("B2_vs_B0_FullM1", "B2_Full_M1", "B0_Baseline_32"),
        ("B3_vs_B2_StepM2", "B3_Plus_M2_SR", "B2_Full_M1"),
        ("B4_vs_B3_StepM3A", "B4_Plus_M3A_Aff", "B3_Plus_M2_SR"),
        ("B7_vs_B4_StepM3B_PBDC", "B7_Full_v31_PBDC", "B4_Plus_M3A_Aff"),
        ("B7_vs_B5_LOO_M2", "B7_Full_v31_PBDC", "B5_Full_wo_M2"),
        ("B7_vs_B6_LOO_M3A", "B7_Full_v31_PBDC", "B6_Full_wo_M3A"),
        ("B7_vs_B0_Total", "B7_Full_v31_PBDC", "B0_Baseline_32"),
    )
    comparisons = {
        cname: {str(k): compare_pv663_methods(methods_res[cand][str(k)], methods_res[ref][str(k)]) for k in (1, 3, 5)}
        for cname, cand, ref in comp_pairs
    }

    # 4. Regression consistency check vs prior verified A0~A4
    reg_checks = []
    for k_s, cfg_name, met_key, expected in REGRESSION_CHECKS:
        actual = float(methods_res[cfg_name][k_s]["macro"][met_key])
        diff = actual - expected
        reg_checks.append(
            {
                "k": k_s,
                "config": cfg_name,
                "metric": met_key,
                "actual": actual,
                "expected": expected,
                "diff": diff,
                "pass": abs(diff) <= 0.0002,
            }
        )

    summary = {
        "schema": "pv663-ablation-b0-b7-v1",
        "elapsed_sec": float(time.perf_counter() - t0),
        "meta": {
            "gpu": gpu_name,
            "cpus": os.cpu_count() or 1,
            "support_sites": len({r["site"] for r in sp["records"] if r["partition"] == "support_pool"}),
            "query_sites": len({r["site"] for r in query_recs_raw}),
            "query_images": len(query_recs_raw),
            "episodes_per_k": episodes_per_k,
        },
        "latency_ms_per_img": lat_ms,
        "methods": dict(methods_res),
        "comparisons": comparisons,
        "regression_checks": reg_checks,
    }
    write_json(output_dir / "pv663_ablation_b0_b7_summary.json", summary)
    report = format_reports_and_csv(summary, output_dir)
    print("\n" + report, flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PV663 (0.8m) complete B0~B7 internal ablation + latency.")
    parser.add_argument("--split-json", type=Path, default=REPO_ROOT / "configs" / "pv663_split_lock.json")
    parser.add_argument("--episodes-json", type=Path, default=REPO_ROOT / "configs" / "pv663_episodes_lock.json")
    parser.add_argument("--source-dir", type=Path, default=Path("/tmp/dinov3-source"))
    parser.add_argument("--dino-feat-dir", type=Path, default=Path("/tmp/pv663_b0_b7_dino_feats"))
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "pv663_ablation_b0_b7")
    parser.add_argument("--episodes-per-k", type=int, default=5)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num-workers", type=int, default=None)
    args = parser.parse_args()
    run_pv663_ablation_b0_b7(
        split_json=args.split_json,
        episodes_json=args.episodes_json,
        source_dir=args.source_dir,
        dino_feat_dir=args.dino_feat_dir,
        output_dir=args.output_dir,
        episodes_per_k=args.episodes_per_k,
        device=args.device,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
