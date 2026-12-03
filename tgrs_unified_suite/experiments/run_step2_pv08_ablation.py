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
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pvfs.fast_bank import compute_dino_affinity_weights
from pvfs.io import read_json, write_json
from pvfs.modules import (
    DeformableBoundaryConfig,
    ThreeModulePipeline,
    calibrate_deform_p_floor_loo,
    get_b0_32_config,
    get_clean_core_config,
    refine_mask_deformable_grad,
)
from pvfs.pv663_eval import LazyDiskTokenMap, build_pairwise_topk_cache_streaming
from tgrs_unified_suite.core.dataset_audit import build_full_split_lock, resolve_essd_root
from tgrs_unified_suite.core.features_4layer import extract_dinov3_4layer_to_dir
from tgrs_unified_suite.core.metrics_unified import (
    aggregate_episodes_unified,
    compare_methods_paired_bootstrap,
    evaluate_episode_unified,
)
from tgrs_unified_suite.core.pbdc_ablation import (
    PBDCUnifiedConfig,
    extract_normal_profile_demo,
    refine_mask_pbdc_unified,
)
from tgrs_unified_suite.core.postproc_baselines import (
    probe_pydensecrf,
    refine_densecrf_or_bilateral,
    refine_grabcut,
    refine_guided_filter,
    refine_morphology,
)

# Read-only Linux fork worker state for parallel pixel refinement
_FW_RGB_BY_ID: dict[str, np.ndarray] = {}
_FW_K_SHOTS: int = 5
_FW_ALLOW_OUT: bool = True
_FW_P_FLOOR: float | None = None
_FW_DEFORM_CFG: DeformableBoundaryConfig | None = None
_FW_PBDC_SPECS: list[tuple[str, PBDCUnifiedConfig]] = []


def _pbdc_batch_worker(
    args: tuple[str, np.ndarray, np.ndarray],
) -> tuple[str, dict[str, np.ndarray], dict[str, float]]:
    qid, m0, p0_f16 = args
    p0 = p0_f16.astype(np.float32)
    rgb = _FW_RGB_BY_ID[qid]
    masks_out: dict[str, np.ndarray] = {}
    times_ms: dict[str, float] = {}
    for name, cfg in _FW_PBDC_SPECS:
        t0 = time.perf_counter()
        out = refine_mask_pbdc_unified(m0, rgb, p0, k_shots=_FW_K_SHOTS, cfg=cfg)
        times_ms[name] = (time.perf_counter() - t0) * 1000.0
        masks_out[name] = out["mask"]
    return qid, masks_out, times_ms


def _postproc_worker(
    args: tuple[str, np.ndarray, np.ndarray],
) -> tuple[str, dict[str, np.ndarray], dict[str, float]]:
    """Run Table 3 same-input post-processing baselines on both P_res and P_coarse."""
    qid, pres_f16, pcoarse_f16 = args
    p_res = pres_f16.astype(np.float32)
    p_coarse = pcoarse_f16.astype(np.float32)
    m_res = p_res >= 0.50
    m_coarse = p_coarse >= 0.50
    rgb = _FW_RGB_BY_ID[qid]

    masks: dict[str, np.ndarray] = {}
    t_ms: dict[str, float] = {}

    # On P_res
    t0 = time.perf_counter()
    masks["P1_Morphology"] = refine_morphology(p_res)
    t_ms["P1_Morphology"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    masks["P2_GuidedFilter"] = refine_guided_filter(p_res, rgb)
    t_ms["P2_GuidedFilter"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    m_crf, _ = refine_densecrf_or_bilateral(p_res, rgb)
    masks["P3_CRF_or_Bilateral"] = m_crf
    t_ms["P3_CRF_or_Bilateral"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    masks["P4_GrabCut"] = refine_grabcut(p_res, rgb)
    t_ms["P4_GrabCut"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    masks["P6_PBDC_On_Pres"] = refine_mask_pbdc_unified(
        m_res, rgb, p_res, k_shots=_FW_K_SHOTS, cfg=PBDCUnifiedConfig(enabled=True)
    )["mask"]
    t_ms["P6_PBDC_On_Pres"] = (time.perf_counter() - t0) * 1000.0

    # On P_coarse (fair comparison after M3A)
    t0 = time.perf_counter()
    masks["P8_M3A_GuidedFilter"] = refine_guided_filter(p_coarse, rgb)
    t_ms["P8_M3A_GuidedFilter"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    m_crf2, _ = refine_densecrf_or_bilateral(p_coarse, rgb)
    masks["P9_M3A_CRF_or_Bilateral"] = m_crf2
    t_ms["P9_M3A_CRF_or_Bilateral"] = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    assert _FW_DEFORM_CFG is not None
    masks["P10_M3A_LegacyDeformGrad"] = refine_mask_deformable_grad(
        m_coarse,
        rgb,
        p_coarse,
        allow_outward=_FW_ALLOW_OUT,
        p_floor=_FW_P_FLOOR,
        tau_grad_per_px=0.20,
        cfg=_FW_DEFORM_CFG,
    )["mask"]
    t_ms["P10_M3A_LegacyDeformGrad"] = (time.perf_counter() - t0) * 1000.0

    return qid, masks, t_ms


def build_table1_pipelines() -> dict[str, ThreeModulePipeline]:
    """Strict single-factor stepwise pipelines S0 -> S6 (eliminating old B1->B2 coupling)."""
    b0 = get_b0_32_config()
    core = get_clean_core_config()

    s0 = replace(b0, name="S0_B0_32_Base")
    s1 = replace(s0, name="S1_DualScale_64", use_64=True)
    s2 = replace(s1, name="S2_MidFusion", use_mid_fusion=True)
    # S3: ONLY CoreBank (purity>=0.85 for K>=2 + top2_soft), keeping calib_v1 unchanged!
    s3 = replace(s2, name="S3_CoreBank", kge2_use_core=True, shot_mode="top2_soft")
    s3_k1 = replace(s3, name="S3_k1CoreOn", k1_use_core=True)
    # S4: ONLY SupportCalib (calib_v2), equals Full M1 (SCMM)
    s4 = replace(core, name="S4_SupportCalib_M1", use_self_rescue=False, use_affinity=False)
    # S5: + M2 GIIR (outputs P_res)
    s5 = replace(core, name="S5_M2_GIIR", use_self_rescue=True, use_affinity=False)
    # S6: + M3A Affinity (outputs P_coarse)
    s6 = replace(core, name="S6_M3A_Aff", use_self_rescue=True, use_affinity=True)

    # Table 2 upstream LOO variants (applied before PBDC)
    i1 = replace(core, name="I1_wo_M1_MidFusion", use_mid_fusion=False)
    i2 = replace(core, name="I2_wo_M2_SR_Gating", ablate_no_sr_gating=True)

    return {
        "S0_B0_32_Base": ThreeModulePipeline(s0, refiner_cfg=None),
        "S1_DualScale_64": ThreeModulePipeline(s1, refiner_cfg=None),
        "S2_MidFusion": ThreeModulePipeline(s2, refiner_cfg=None),
        "S3_CoreBank": ThreeModulePipeline(s3, refiner_cfg=None),
        "S3_k1CoreOn": ThreeModulePipeline(s3_k1, refiner_cfg=None),
        "S4_SupportCalib_M1": ThreeModulePipeline(s4, refiner_cfg=None),
        "S5_M2_GIIR": ThreeModulePipeline(s5, refiner_cfg=None),
        "S6_M3A_Aff": ThreeModulePipeline(s6, refiner_cfg=None),
        "I1_wo_M1_MidFusion": ThreeModulePipeline(i1, refiner_cfg=None),
        "I2_wo_M2_SR_Gating": ThreeModulePipeline(i2, refiner_cfg=None),
    }


def build_pbdc_ablation_specs() -> list[tuple[str, PBDCUnifiedConfig]]:
    """Strict single-factor PBDC configs aligned 1:1 with manuscript Eqs. (9)-(10) & App. A2."""
    return [
        ("S7_Full_CorePV", PBDCUnifiedConfig(enabled=True)),
        ("I3a_wo_CrossScale_Coh", PBDCUnifiedConfig(enabled=True, ablate_no_cross_scale_coherence=True)),
        ("I3b_wo_Proto_Asym", PBDCUnifiedConfig(enabled=True, ablate_no_prototype_asymmetry=True)),
        ("I3c_Undirected_Grad", PBDCUnifiedConfig(enabled=True, ablate_undirected_grad=True)),
        ("I4a_wo_Color_Res_Rcol", PBDCUnifiedConfig(enabled=True, ablate_no_color_resistance=True)),
        ("I4b_wo_Sem_Res_Rsem", PBDCUnifiedConfig(enabled=True, ablate_no_sem_resistance=True)),
        ("I5_wo_Block_TopoFB", PBDCUnifiedConfig(enabled=True, ablate_whole_loop_fallback=True)),
    ]


def format_step2_report(summary: dict[str, Any]) -> str:
    meta = summary["meta"]
    crf_lbl = meta["table3_crf_label"]
    lines = [
        "=== STEP 2: COMPLETE PV08 (0.8m) UNIFIED INTERNAL ABLATION REPORT ===",
        f"Split: {meta['support_sites']} sup sites ({meta['support_images']} imgs) / "
        f"{meta['query_sites']} qry sites ({meta['query_images']} pos imgs, {meta['empty_mask_images']} pure-neg imgs) | "
        f"min_dist={meta['min_dist_km']:.2f} km",
        f"Protocol: {meta['episodes_per_k']} Episodes/K | Site-Level Macro Average | Paired Site Bootstrap ({meta['n_boot']} resamples)",
        f"Elapsed: {summary['elapsed_sec']/60:.1f} min",
    ]

    def _fmt_table(title: str, rows: list[str], extra_ms: dict[str, float] | None = None) -> None:
        lines.append(f"\n================ {title} ================")
        for k in ("1", "3", "5"):
            lines.append(f"\n--- K={k} ({meta['query_sites']} geo sites x {meta['episodes_per_k']} eps) ---")
            for name in rows:
                if name not in summary["methods"] or k not in summary["methods"][name]:
                    continue
                m = summary["methods"][name][k]["macro"]
                disp = name.replace("CRF_or_Bilateral", crf_lbl)
                ms_s = f" | {extra_ms[name]:6.1f} ms" if (extra_ms and name in extra_ms) else ""
                lines.append(
                    f"  {disp:28s}: Dice={m['dice']:.4f} IoU={m['iou']:.4f} "
                    f"BF1@1={m['bf1_1px']:.4f} BF1@2={m['boundary_f1']:.4f} "
                    f"Rec={m['recall']:.4f} Prec={m['precision']:.4f} Sm<5R={m['small_lt5pct_recall']:.4f}{ms_s}"
                )

    t1_rows = [
        "S0_B0_32_Base",
        "S1_DualScale_64",
        "S2_MidFusion",
        "S3_CoreBank",
        "S3_k1CoreOn",
        "S4_SupportCalib_M1",
        "S5_M2_GIIR",
        "S6_M3A_Aff",
        "S7_Full_CorePV",
    ]
    _fmt_table("TABLE 1: SINGLE-FACTOR STEPWISE MAIN ABLATION (S0 -> S7)", t1_rows)

    t2_rows = [
        "S7_Full_CorePV",
        "I0_wo_MultiLayer_Avg",
        "I1_wo_M1_MidFusion",
        "I2_wo_M2_SR_Gating",
        "I3a_wo_CrossScale_Coh",
        "I3b_wo_Proto_Asym",
        "I3c_Undirected_Grad",
        "I4a_wo_Color_Res_Rcol",
        "I4b_wo_Sem_Res_Rsem",
        "I5_wo_Block_TopoFB",
    ]
    _fmt_table("TABLE 2: CORE SUB-MECHANISM LOO ABLATION (ALL K=1,3,5, 5 EPS)", t2_rows)

    t3_rows = [
        "S5_M2_GIIR",
        "P1_Morphology",
        "P2_GuidedFilter",
        "P3_CRF_or_Bilateral",
        "P4_GrabCut",
        "S6_M3A_Aff",
        "P6_PBDC_On_Pres",
        "S7_Full_CorePV",
        "P8_M3A_GuidedFilter",
        "P9_M3A_CRF_or_Bilateral",
        "P10_M3A_LegacyDeformGrad",
    ]
    _fmt_table(
        f"TABLE 3: SAME-INPUT BOUNDARY REFINEMENT BENCHMARK (P_res & P_coarse; CRF={crf_lbl})",
        t3_rows,
        extra_ms=summary.get("timing_ms", {}).get("postproc_mean_ms"),
    )

    lines.append(f"\n--- Paired Site Bootstrap Deltas ({meta['n_boot']} Resamples, {meta['query_sites']} Sites) ---")
    for cname, by_k in summary["comparisons"].items():
        lines.append(f"[{cname.replace('CRF_or_Bilateral', crf_lbl)}]")
        for k in ("1", "3", "5"):
            if k not in by_k:
                continue
            c = by_k[k]
            lines.append(
                f"  K={k}: dDice={c['dice']['mean_delta']:+.4f} CI{[round(x,4) for x in c['dice']['ci95']]} "
                f"({c['dice']['improved_sites']}/{c['dice']['total_sites']}) | "
                f"dBF1@1={c['bf1_1px']['mean_delta']:+.4f} | "
                f"dBF1@2={c['boundary_f1']['mean_delta']:+.4f} CI{[round(x,4) for x in c['boundary_f1']['ci95']]} | "
                f"dSm<5R={c['small_lt5pct_recall_delta']:+.4f}"
            )

    tinfo = summary.get("timing_ms", {})
    lines.append("\n--- Per-Module Timing & Peak VRAM (Unified 4-Layer Path) ---")
    lines.append(f"  Backbone 4-Layer Timing : {tinfo.get('backbone', {})}")
    lines.append(f"  Module Stepwise (ms/img): {tinfo.get('modules_ms', {})}")
    return "\n".join(lines) + "\n"


def run_step2_pv08_ablation(
    *,
    essd_root: Path | None,
    split_lock_json: Path | None,
    deform_config_json: Path,
    source_dir: Path,
    feat_cache_dir: Path,
    output_dir: Path,
    episodes_per_k: int = 5,
    n_boot: int = 10000,
    device: str = "cuda",
    num_workers: int | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    workers = num_workers if num_workers is not None else min(4, max(1, os.cpu_count() or 1))
    run_device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"

    root = resolve_essd_root(essd_root)
    pv08_root = root / "PV08"
    if split_lock_json is not None and split_lock_json.is_file():
        sp = read_json(split_lock_json)
    else:
        sp = build_full_split_lock("PV08", pv08_root, episodes_per_k=episodes_per_k, k_values=(1, 3, 5))
    write_json(output_dir / "pv08_full_split_lock.json", sp)

    _, crf_label = probe_pydensecrf()
    ep_by_k: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ep in sp["episodes"]:
        k_i = int(ep["k"])
        if len(ep_by_k[k_i]) < episodes_per_k:
            ep_by_k[k_i].append(ep)

    rec_by_id = {r["id"]: r for r in sp["records"]}
    query_recs_raw = [r for r in sp["records"] if r["partition"] == "query_set"]
    pure_neg_raw = list(sp.get("pure_negative_records", []))
    unique_sup_ids = sorted({sid for eps in ep_by_k.values() for ep in eps for sid in ep["support_ids"]})
    used_recs = [rec_by_id[rid] for rid in unique_sup_ids] + query_recs_raw + pure_neg_raw
    all_ids = [r["id"] for r in used_recs]
    query_ids = [r["id"] for r in query_recs_raw]
    neg_ids = [r["id"] for r in pure_neg_raw]
    eval_ids = query_ids + neg_ids

    # 1. Extract unified 4-layer features (+ single-layer keys for I0 in same forward pass!)
    rgb_512_by_id, mask_512_by_id, backbone_timing = extract_dinov3_4layer_to_dir(
        used_recs,
        subset_root=pv08_root,
        feat_dir=feat_cache_dir,
        source_dir=source_dir,
        device=run_device,
        also_save_single_layer=True,
    )
    query_records = [{**r, "mask": mask_512_by_id[r["id"]]} for r in query_recs_raw]
    neg_records = [{**r, "mask": mask_512_by_id[r["id"]]} for r in pure_neg_raw]

    # 2. Build 4-layer pairwise top-3 caches + single-layer caches for I0
    caches_4l = {
        k: build_pairwise_topk_cache_streaming(
            feat_cache_dir, k, mask_512_by_id, all_ids, unique_sup_ids, grid_hw=ghw, core_purity=0.85, top_m=3, device=run_device
        )
        for k, ghw in (("deep_32", 32), ("deep_64", 64), ("mid_64", 64))
    }
    tokens_4l = {
        k: LazyDiskTokenMap(feat_cache_dir, k, run_device, preload_ids=unique_sup_ids)
        for k in ("deep_32", "deep_64", "mid_64")
    }
    caches_s1 = {
        k: build_pairwise_topk_cache_streaming(
            feat_cache_dir, f"{k}_s1", mask_512_by_id, all_ids, unique_sup_ids, grid_hw=ghw, core_purity=0.85, top_m=3, device=run_device
        )
        for k, ghw in (("deep_32", 32), ("deep_64", 64), ("mid_64", 64))
    }
    tokens_s1 = {
        k: LazyDiskTokenMap(feat_cache_dir, f"{k}_s1", run_device, preload_ids=unique_sup_ids)
        for k in ("deep_32", "deep_64", "mid_64")
    }

    core_cfg = get_clean_core_config()
    aff_4l = {rid: compute_dino_affinity_weights(tokens_4l["deep_64"][rid], tau=core_cfg.aff_tau).half().cpu() for rid in all_ids}
    aff_s1 = {rid: compute_dino_affinity_weights(tokens_s1["deep_64"][rid], tau=core_cfg.aff_tau).half().cpu() for rid in all_ids}

    class _LazyAff:
        def __init__(self, store: dict[str, torch.Tensor]) -> None:
            self._s = store

        def __contains__(self, k: object) -> bool:
            return k in self._s

        def __getitem__(self, k: str) -> torch.Tensor:
            return self._s[k].to(device=run_device, dtype=torch.float32)

    aff_map_4l: Any = _LazyAff(aff_4l)
    aff_map_s1: Any = _LazyAff(aff_s1)

    pipelines = build_table1_pipelines()
    pbdc_specs = build_pbdc_ablation_specs()
    deform_cfg = DeformableBoundaryConfig.from_json(deform_config_json, mode="deformable_grad")

    use_fork = (workers > 1) and (sys.platform != "win32") and ("fork" in multiprocessing.get_all_start_methods())
    global _FW_RGB_BY_ID, _FW_K_SHOTS, _FW_ALLOW_OUT, _FW_P_FLOOR, _FW_DEFORM_CFG, _FW_PBDC_SPECS
    _FW_RGB_BY_ID = rgb_512_by_id
    _FW_DEFORM_CFG = deform_cfg

    all_methods = (
        list(pipelines.keys())
        + [p[0] for p in pbdc_specs]
        + [
            "I0_wo_MultiLayer_Avg",
            "P1_Morphology",
            "P2_GuidedFilter",
            "P3_CRF_or_Bilateral",
            "P4_GrabCut",
            "P6_PBDC_On_Pres",
            "P8_M3A_GuidedFilter",
            "P9_M3A_CRF_or_Bilateral",
            "P10_M3A_LegacyDeformGrad",
        ]
    )
    methods_res: dict[str, dict[str, Any]] = defaultdict(dict)
    mod_time_acc: dict[str, list[float]] = defaultdict(list)
    pp_time_acc: dict[str, list[float]] = defaultdict(list)
    fig_assets_saved = False

    for k in (1, 3, 5):
        t_k = time.perf_counter()
        eps = ep_by_k[k]
        ep_evals: dict[str, list[dict[str, Any]]] = {m: [] for m in all_methods}
        _FW_K_SHOTS = k

        for ep_i, ep in enumerate(eps, 1):
            sup_ids = ep["support_ids"]

            # 1. Run S0..S6, I1, I2 pipelines
            p_res_map: dict[str, np.ndarray] = {}
            p_s6: dict[str, np.ndarray] = {}
            m_s6: dict[str, np.ndarray] = {}
            p_i1: dict[str, np.ndarray] = {}
            m_i1: dict[str, np.ndarray] = {}
            p_i2: dict[str, np.ndarray] = {}
            m_i2: dict[str, np.ndarray] = {}
            vis_stage_masks: dict[str, dict[str, np.ndarray]] = {}

            for pname, pipe in pipelines.items():
                if run_device == "cuda":
                    torch.cuda.synchronize()
                tp0 = time.perf_counter()
                out = pipe.run_episode(caches_4l, tokens_4l, mask_512_by_id, aff_map_4l, sup_ids, eval_ids)
                if run_device == "cuda":
                    torch.cuda.synchronize()
                mod_time_acc[pname].append((time.perf_counter() - tp0) * 1000.0 / max(1, len(eval_ids)))

                p_out, _ = out.to_legacy_outputs()
                m_out = out.coarse_masks_512()
                if pname not in ("I1_wo_M1_MidFusion", "I2_wo_M2_SR_Gating"):
                    ep_evals[pname].append(
                        evaluate_episode_unified(query_records, m_out, p_out, pure_neg_records=neg_records)
                    )
                if pname == "S5_M2_GIIR":
                    p_res_map = p_out
                elif pname == "S6_M3A_Aff":
                    p_s6, m_s6 = p_out, m_out
                elif pname == "I1_wo_M1_MidFusion":
                    p_i1, m_i1 = p_out, m_out
                elif pname == "I2_wo_M2_SR_Gating":
                    p_i2, m_i2 = p_out, m_out
                if k == 5 and ep_i == 1 and pname in ("S0_B0_32_Base", "S4_SupportCalib_M1", "S5_M2_GIIR", "S6_M3A_Aff"):
                    vis_stage_masks[pname] = m_out

            # 2. Run I0 (single-layer S6 -> PBDC)
            out_s1 = pipelines["S6_M3A_Aff"].run_episode(caches_s1, tokens_s1, mask_512_by_id, aff_map_s1, sup_ids, eval_ids)
            p_s1, _ = out_s1.to_legacy_outputs()
            m_s1 = out_s1.coarse_masks_512()

            # 3. Support LOO calibration for Legacy DeformGrad baseline (P10)
            loo_probs = None
            if k >= 2:
                loo_probs = {}
                for sid in sup_ids:
                    rem = [s for s in sup_ids if s != sid]
                    o_l = pipelines["S6_M3A_Aff"].run_episode(caches_4l, tokens_4l, mask_512_by_id, aff_map_4l, rem, [sid])
                    loo_probs[sid] = o_l.boundary_by_id[sid].p_coarse
            allow_out, p_floor = calibrate_deform_p_floor_loo(sup_ids, mask_512_by_id, loo_probs)
            _FW_ALLOW_OUT = allow_out
            _FW_P_FLOOR = p_floor

            # 4. Run PBDC full + I3a/I3b/I3c/I4a/I4b/I5 on S6 in parallel
            _FW_PBDC_SPECS = pbdc_specs
            tasks_s6 = [(qid, m_s6[qid], p_s6[qid].astype(np.float16)) for qid in eval_ids]
            pbdc_masks: dict[str, dict[str, np.ndarray]] = {n: {} for n, _ in pbdc_specs}
            if use_fork:
                ctx = multiprocessing.get_context("fork")
                with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                    for qid, md, td in ex.map(_pbdc_batch_worker, tasks_s6, chunksize=8):
                        for rname, m_arr in md.items():
                            pbdc_masks[rname][qid] = m_arr
                            pp_time_acc[rname].append(td[rname])
            else:
                for task in tasks_s6:
                    qid, md, td = _pbdc_batch_worker(task)
                    for rname, m_arr in md.items():
                        pbdc_masks[rname][qid] = m_arr
                        pp_time_acc[rname].append(td[rname])

            for rname, _ in pbdc_specs:
                ep_evals[rname].append(
                    evaluate_episode_unified(query_records, pbdc_masks[rname], p_s6, pure_neg_records=neg_records)
                )

            # 5. Run Full PBDC on I0, I1, I2 so Table 2 compares Full CorePV vs LOO end-to-end!
            _FW_PBDC_SPECS = [("Full", PBDCUnifiedConfig(enabled=True))]
            for loo_name, m_up, p_up in (
                ("I0_wo_MultiLayer_Avg", m_s1, p_s1),
                ("I1_wo_M1_MidFusion", m_i1, p_i1),
                ("I2_wo_M2_SR_Gating", m_i2, p_i2),
            ):
                t_loo = [(qid, m_up[qid], p_up[qid].astype(np.float16)) for qid in eval_ids]
                m_loo_ref: dict[str, np.ndarray] = {}
                if use_fork:
                    ctx = multiprocessing.get_context("fork")
                    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                        for qid, md, _ in ex.map(_pbdc_batch_worker, t_loo, chunksize=8):
                            m_loo_ref[qid] = md["Full"]
                else:
                    for task in t_loo:
                        qid, md, _ = _pbdc_batch_worker(task)
                        m_loo_ref[qid] = md["Full"]
                ep_evals[loo_name].append(
                    evaluate_episode_unified(query_records, m_loo_ref, p_up, pure_neg_records=neg_records)
                )

            # 6. Run Table 3 same-input post-processing baselines (on P_res and P_coarse)
            tasks_pp = [(qid, p_res_map[qid].astype(np.float16), p_s6[qid].astype(np.float16)) for qid in eval_ids]
            pp_names = [
                "P1_Morphology",
                "P2_GuidedFilter",
                "P3_CRF_or_Bilateral",
                "P4_GrabCut",
                "P6_PBDC_On_Pres",
                "P8_M3A_GuidedFilter",
                "P9_M3A_CRF_or_Bilateral",
                "P10_M3A_LegacyDeformGrad",
            ]
            pp_masks: dict[str, dict[str, np.ndarray]] = {n: {} for n in pp_names}
            if use_fork:
                ctx = multiprocessing.get_context("fork")
                with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                    for qid, md, td in ex.map(_postproc_worker, tasks_pp, chunksize=8):
                        for pname in pp_names:
                            pp_masks[pname][qid] = md[pname]
                            pp_time_acc[pname].append(td[pname])
            else:
                for task in tasks_pp:
                    qid, md, td = _postproc_worker(task)
                    for pname in pp_names:
                        pp_masks[pname][qid] = md[pname]
                        pp_time_acc[pname].append(td[pname])

            for pname in pp_names:
                p_ref = p_res_map if pname.startswith(("P1_", "P2_", "P3_", "P4_", "P6_")) else p_s6
                ep_evals[pname].append(
                    evaluate_episode_unified(query_records, pp_masks[pname], p_ref, pure_neg_records=neg_records)
                )

            # Save Fig. 1, Fig. 2, Fig. 3, Fig. 4 raw visual assets once (K=5, Ep 1)
            if k == 5 and ep_i == 1 and not fig_assets_saved:
                assets_dir = output_dir / "fig_assets"
                assets_dir.mkdir(parents=True, exist_ok=True)
                q_sorted = sorted(query_recs_raw, key=lambda r: (r["target_fraction"], r["id"]))
                pick_ids = [
                    q_sorted[int(i)]["id"]
                    for i in np.linspace(len(q_sorted) // 5, len(q_sorted) - 1, min(4, len(q_sorted)), dtype=int)
                ]
                for idx_p, pid in enumerate(pick_ids):
                    np.savez_compressed(
                        assets_dir / f"pv08_case_{idx_p}_{pid}.npz",
                        rgb=rgb_512_by_id[pid],
                        gt=mask_512_by_id[pid].astype(np.uint8),
                        p_res=p_res_map[pid].astype(np.float16),
                        p_coarse=p_s6[pid].astype(np.float16),
                        m_s0=vis_stage_masks["S0_B0_32_Base"][pid].astype(np.uint8),
                        m_s4=vis_stage_masks["S4_SupportCalib_M1"][pid].astype(np.uint8),
                        m_s5=vis_stage_masks["S5_M2_GIIR"][pid].astype(np.uint8),
                        m_s6=vis_stage_masks["S6_M3A_Aff"][pid].astype(np.uint8),
                        m_s7=pbdc_masks["S7_Full_CorePV"][pid].astype(np.uint8),
                        m_morph=pp_masks["P1_Morphology"][pid].astype(np.uint8),
                        m_guided=pp_masks["P2_GuidedFilter"][pid].astype(np.uint8),
                        m_crf=pp_masks["P3_CRF_or_Bilateral"][pid].astype(np.uint8),
                        m_grabcut=pp_masks["P4_GrabCut"][pid].astype(np.uint8),
                        m_deform=pp_masks["P10_M3A_LegacyDeformGrad"][pid].astype(np.uint8),
                    )
                # Export Fig. 2 normal profile demo
                for pid in pick_ids:
                    prof = extract_normal_profile_demo(m_s6[pid], rgb_512_by_id[pid], p_s6[pid])
                    if prof is not None:
                        write_json(assets_dir / "fig2_pv08_normal_profile.json", {"id": pid, **prof})
                        break
                fig_assets_saved = True

            print(f"[Step 2 PV08 K={k}] Ep {ep_i}/{len(eps)} done ({(time.perf_counter()-t_k)/60:.1f}m)", flush=True)

        for mname in all_methods:
            methods_res[mname][str(k)] = aggregate_episodes_unified(ep_evals[mname], expected_episodes=len(eps))

    # 7. Paired Site Bootstrap (10,000 resamples) for all key attributions
    comp_pairs = [
        # Table 1 single-factor steps
        ("S1_vs_S0_DualScale", "S1_DualScale_64", "S0_B0_32_Base"),
        ("S2_vs_S1_MidFusion", "S2_MidFusion", "S1_DualScale_64"),
        ("S3_vs_S2_CoreBank", "S3_CoreBank", "S2_MidFusion"),
        ("S3_vs_S3_k1CoreOn", "S3_CoreBank", "S3_k1CoreOn"),
        ("S4_vs_S3_SupportCalib", "S4_SupportCalib_M1", "S3_CoreBank"),
        ("S5_vs_S4_M2_GIIR", "S5_M2_GIIR", "S4_SupportCalib_M1"),
        ("S6_vs_S5_M3A_Aff", "S6_M3A_Aff", "S5_M2_GIIR"),
        ("S7_vs_S6_M3B_PBDC", "S7_Full_CorePV", "S6_M3A_Aff"),
        ("S7_vs_S0_TotalGain", "S7_Full_CorePV", "S0_B0_32_Base"),
        # Table 2 LOO (Full vs Ablated, positive = mechanism helps)
        ("S7_vs_I0_wo_MultiLayer", "S7_Full_CorePV", "I0_wo_MultiLayer_Avg"),
        ("S7_vs_I1_wo_MidFusion", "S7_Full_CorePV", "I1_wo_M1_MidFusion"),
        ("S7_vs_I2_wo_SR_Gating", "S7_Full_CorePV", "I2_wo_M2_SR_Gating"),
        ("S7_vs_I3a_wo_CrossScaleCoh", "S7_Full_CorePV", "I3a_wo_CrossScale_Coh"),
        ("S7_vs_I3b_wo_ProtoAsym", "S7_Full_CorePV", "I3b_wo_Proto_Asym"),
        ("S7_vs_I3c_UndirectedGrad", "S7_Full_CorePV", "I3c_Undirected_Grad"),
        ("S7_vs_I4a_wo_Rcol", "S7_Full_CorePV", "I4a_wo_Color_Res_Rcol"),
        ("S7_vs_I4b_wo_Rsem", "S7_Full_CorePV", "I4b_wo_Sem_Res_Rsem"),
        ("S7_vs_I5_wo_BlockTopoFB", "S7_Full_CorePV", "I5_wo_Block_TopoFB"),
        # Table 3 Same-input post-processing comparisons
        ("S7_vs_P1_Morphology", "S7_Full_CorePV", "P1_Morphology"),
        ("S7_vs_P2_GuidedFilter", "S7_Full_CorePV", "P2_GuidedFilter"),
        ("S7_vs_P3_CRF_or_Bilateral", "S7_Full_CorePV", "P3_CRF_or_Bilateral"),
        ("S7_vs_P4_GrabCut", "S7_Full_CorePV", "P4_GrabCut"),
        ("S7_vs_P8_M3A_GuidedFilter", "S7_Full_CorePV", "P8_M3A_GuidedFilter"),
        ("S7_vs_P9_M3A_CRF_or_Bilateral", "S7_Full_CorePV", "P9_M3A_CRF_or_Bilateral"),
        ("S7_vs_P10_M3A_LegacyDeform", "S7_Full_CorePV", "P10_M3A_LegacyDeformGrad"),
    ]
    comparisons = {
        cname: {
            str(k): compare_methods_paired_bootstrap(methods_res[cand][str(k)], methods_res[ref][str(k)], n_boot=n_boot)
            for k in (1, 3, 5)
        }
        for cname, cand, ref in comp_pairs
    }

    summary = {
        "schema": "tgrs-unified-step2-pv08-ablation-v2",
        "elapsed_sec": float(time.perf_counter() - t0),
        "meta": {
            "subset": "PV08",
            "support_sites": sp["support_sites"],
            "support_images": sp["support_images"],
            "query_sites": sp["query_sites"],
            "query_images": sp["query_images"],
            "empty_mask_images": sp["empty_mask_images"],
            "min_dist_km": sp["min_dist_km"],
            "episodes_per_k": episodes_per_k,
            "n_boot": n_boot,
            "table3_crf_label": crf_label,
        },
        "methods": dict(methods_res),
        "comparisons": comparisons,
        "timing_ms": {
            "backbone": backbone_timing,
            "modules_ms": {k: float(np.mean(v)) for k, v in mod_time_acc.items()},
            "postproc_mean_ms": {k: float(np.mean(v)) for k, v in pp_time_acc.items()},
        },
    }
    write_json(output_dir / "step2_pv08_ablation_summary.json", summary)
    rep = format_step2_report(summary)
    (output_dir / "step2_pv08_ablation_report.txt").write_text(rep, encoding="utf-8")
    print("\n" + rep, flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2: Complete PV08 (0.8m) Unified Internal Ablation (Table 1-3).")
    parser.add_argument("--essd-root", type=Path, default=None)
    parser.add_argument("--split-lock-json", type=Path, default=None)
    parser.add_argument("--deform-config-json", type=Path, default=REPO_ROOT / "configs" / "three_module_exp_m3_deformgrad.json")
    parser.add_argument("--source-dir", type=Path, default=Path("/tmp/dinov3_src"))
    parser.add_argument("--feat-cache-dir", type=Path, default=Path("/tmp/pv08_4layer_feats"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/step2_pv08_ablation"))
    parser.add_argument("--episodes-per-k", type=int, default=5)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num-workers", type=int, default=None)
    args = parser.parse_args()

    run_step2_pv08_ablation(
        essd_root=args.essd_root,
        split_lock_json=args.split_lock_json,
        deform_config_json=args.deform_config_json,
        source_dir=args.source_dir,
        feat_cache_dir=args.feat_cache_dir,
        output_dir=args.output_dir,
        episodes_per_k=args.episodes_per_k,
        n_boot=args.n_boot,
        device=args.device,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
