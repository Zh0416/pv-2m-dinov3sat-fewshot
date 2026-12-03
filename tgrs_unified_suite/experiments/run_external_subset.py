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

from external_baselines.finetune_models import DINOv3KShotFTRunner, EndToEndSegKShotRunner
from external_baselines.matcher_dinov3sat import MatcherDINOv3Runner
from external_baselines.persam_f import PerSAMFRunner
from external_baselines.sam_utils import LazySamEmbedMap, extract_sam_embeddings_to_dir, load_sam_vit_l
from pvfs.fast_bank import compute_dino_affinity_weights
from pvfs.io import read_json, write_json
from pvfs.modules import ThreeModulePipeline, get_b0_32_config, get_clean_core_config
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

# Shared fork worker state for parallel PBDC
_FW_RGB_BY_ID: dict[str, np.ndarray] = {}
_FW_K_SHOTS: int = 5
_FW_PBDC_CFG: PBDCUnifiedConfig = PBDCUnifiedConfig(enabled=True)


def _pbdc_worker(args: tuple[str, np.ndarray, np.ndarray]) -> tuple[str, np.ndarray, float]:
    qid, m0, p0_f16 = args
    t0 = time.perf_counter()
    out = refine_mask_pbdc_unified(m0, _FW_RGB_BY_ID[qid], p0_f16.astype(np.float32), k_shots=_FW_K_SHOTS, cfg=_FW_PBDC_CFG)
    return qid, out["mask"], (time.perf_counter() - t0) * 1000.0


def format_external_report(summary: dict[str, Any]) -> str:
    meta = summary["meta"]
    subset = meta["subset"]
    batch = meta["batch"]
    lines = [
        f"=== {subset} ({meta['resolution_m']}m {meta['platform']}) UNIFIED EXTERNAL COMPARISON [batch={batch}] ===",
        f"Split: {meta['support_sites']} sup sites ({meta['support_images']} imgs) / "
        f"{meta['query_sites']} qry sites ({meta['query_images']} pos imgs, {meta['empty_mask_images']} pure-neg imgs) | "
        f"min_dist={meta['min_dist_km']:.2f} km | max_per_site_cap=NONE",
        f"Protocol: {meta['episodes_per_k']} Episodes/K | Site-Level Macro | Paired Site Bootstrap ({meta['n_boot']} resamples)",
        f"Elapsed: {summary['elapsed_sec']/60:.1f} min",
    ]

    for k in ("1", "3", "5"):
        lines.append(f"\n--- K={k} ({meta['query_sites']} geo sites x {meta['episodes_per_k']} eps) ---")
        for mname in summary["method_order"]:
            if mname not in summary["methods"] or k not in summary["methods"][mname]:
                continue
            m = summary["methods"][mname][k]["macro"]
            lines.append(
                f"  {mname:28s}: Dice={m['dice']:.4f} IoU={m['iou']:.4f} "
                f"BF1@1={m['bf1_1px']:.4f} BF1@2={m['boundary_f1']:.4f} "
                f"Rec={m['recall']:.4f} Prec={m['precision']:.4f} Sm<5R={m['small_lt5pct_recall']:.4f}"
            )

    # K=5 Per-scene breakdown
    if "5" in next(iter(summary["methods"].values()), {}):
        first_m = summary["method_order"][0]
        scenes = sorted(summary["methods"][first_m]["5"]["scenes"].keys())
        lines.append("\n--- K=5 Per-Scene Site-Macro Breakdown (Dice / BF1@2) ---")
        for sc in scenes:
            cnt = int(summary["methods"][first_m]["5"]["scenes"][sc]["count"])
            ns = int(summary["methods"][first_m]["5"]["scenes"][sc]["sites"])
            parts = []
            for mname in summary["method_order"]:
                sd = summary["methods"][mname]["5"]["scenes"][sc]
                short = mname.replace("CorePV_Full_S7", "CorePV").replace("Matcher_DINOv3SAT_SAM_ViTL", "Matcher")
                parts.append(f"{short.split('_')[0]}={sd['dice']:.4f}/{sd['boundary_f1']:.4f}")
            lines.append(f"  {sc:14s} (n={cnt:4d}, sites={ns:3d}): " + " | ".join(parts))

    if summary.get("comparisons"):
        lines.append(f"\n--- Paired Site Bootstrap Deltas ({meta['n_boot']} Resamples, CorePV vs Baselines) ---")
        for cname, by_k in summary["comparisons"].items():
            lines.append(f"[{cname}]")
            for k in ("1", "3", "5"):
                c = by_k[k]
                lines.append(
                    f"  K={k}: dDice={c['dice']['mean_delta']:+.4f} CI{[round(x,4) for x in c['dice']['ci95']]} "
                    f"({c['dice']['improved_sites']}/{c['dice']['total_sites']}) | "
                    f"dBF1@2={c['boundary_f1']['mean_delta']:+.4f} CI{[round(x,4) for x in c['boundary_f1']['ci95']]} | "
                    f"dSm<5R={c['small_lt5pct_recall_delta']:+.4f}"
                )

    lines.append("\n--- End-to-End Timing & Peak VRAM ---")
    for k, v in summary.get("efficiency", {}).items():
        lines.append(f"  {k:28s}: {v}")
    return "\n".join(lines) + "\n"


def run_external_subset(
    *,
    subset: str,
    batch: str = "all",  # "all" | "batch1" (training-free + light ablation) | "batch2" (finetune)
    essd_root: Path | None,
    split_lock_json: Path | None,
    source_dir: Path,
    dino_feat_dir: Path,
    sam_cache_dir: Path,
    sam_embed_dir: Path,
    output_dir: Path,
    episodes_per_k: int = 5,
    n_boot: int = 10000,
    device: str = "cuda",
    num_workers: int | None = None,
) -> dict[str, Any]:
    """Run unified 4-layer external comparison (+ S0/S4/S5/S7 cross-resolution lightweight ablation)."""
    assert subset in ("PV01", "PV03", "PV08"), f"Unsupported subset: {subset}"
    assert batch in ("all", "batch1", "batch2"), f"Unsupported batch: {batch}"
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    workers = num_workers if num_workers is not None else min(4, max(1, os.cpu_count() or 1))
    run_device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"

    root = resolve_essd_root(essd_root)
    sub_root = root / subset
    if split_lock_json is not None and split_lock_json.is_file():
        sp = read_json(split_lock_json)
    else:
        sp = build_full_split_lock(subset, sub_root, episodes_per_k=episodes_per_k, k_values=(1, 3, 5))
    write_json(output_dir / f"{subset.lower()}_full_split_lock.json", sp)

    ep_by_k: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ep in sp["episodes"]:
        ki = int(ep["k"])
        if len(ep_by_k[ki]) < episodes_per_k:
            ep_by_k[ki].append(ep)

    rec_by_id = {r["id"]: r for r in sp["records"]}
    query_recs_raw = [r for r in sp["records"] if r["partition"] == "query_set"]
    pure_neg_raw = list(sp.get("pure_negative_records", []))
    unique_sup_ids = sorted({sid for eps in ep_by_k.values() for ep in eps for sid in ep["support_ids"]})
    used_recs = [rec_by_id[rid] for rid in unique_sup_ids] + query_recs_raw + pure_neg_raw
    all_ids = [r["id"] for r in used_recs]
    query_ids = [r["id"] for r in query_recs_raw]
    eval_ids = query_ids + [r["id"] for r in pure_neg_raw]

    # 1. Unified 4-layer DINOv3-SAT extraction (native 1024px for PV03/PV08!)
    rgb_512_by_id, mask_512_by_id, dino_timing = extract_dinov3_4layer_to_dir(
        used_recs,
        subset_root=sub_root,
        feat_dir=dino_feat_dir,
        source_dir=source_dir,
        device=run_device,
        also_save_single_layer=False,
    )
    query_records = [{**r, "mask": mask_512_by_id[r["id"]]} for r in query_recs_raw]
    neg_records = [{**r, "mask": mask_512_by_id[r["id"]]} for r in pure_neg_raw]

    tokens_by_key = {
        k: LazyDiskTokenMap(dino_feat_dir, k, run_device, preload_ids=unique_sup_ids)
        for k in ("deep_32", "deep_64", "mid_64")
    }

    run_tf = batch in ("all", "batch1")
    run_ft = batch in ("all", "batch2")

    caches: dict[str, dict] = {}
    aff_map: Any = None
    sam = None
    sam_embeds = None
    if run_tf:
        caches = {
            k: build_pairwise_topk_cache_streaming(
                dino_feat_dir, k, mask_512_by_id, all_ids, unique_sup_ids, grid_hw=ghw, core_purity=0.85, top_m=3, device=run_device
            )
            for k, ghw in (("deep_32", 32), ("deep_64", 64), ("mid_64", 64))
        }
        core_cfg = get_clean_core_config()
        aff_cpu = {
            rid: compute_dino_affinity_weights(tokens_by_key["deep_64"][rid], tau=core_cfg.aff_tau).half().cpu()
            for rid in eval_ids
        }

        class _LazyAff:
            def __contains__(self, k: object) -> bool:
                return k in aff_cpu

            def __getitem__(self, k: str) -> torch.Tensor:
                return aff_cpu[k].to(device=run_device, dtype=torch.float32)

        aff_map = _LazyAff()
        sam = load_sam_vit_l(sam_cache_dir, device=run_device)
        extract_sam_embeddings_to_dir(sam, rgb_512_by_id, all_ids, sam_embed_dir, device=run_device)
        sam_embeds = LazySamEmbedMap(sam_embed_dir, device=run_device, preload_ids=unique_sup_ids)

    core_cfg = get_clean_core_config()
    pipe_a0 = ThreeModulePipeline(get_b0_32_config(), refiner_cfg=None)
    pipe_s4 = ThreeModulePipeline(replace(core_cfg, name="S4_SCMM", use_self_rescue=False, use_affinity=False), refiner_cfg=None)
    pipe_s5 = ThreeModulePipeline(replace(core_cfg, name="S5_GIIR", use_self_rescue=True, use_affinity=False), refiner_cfg=None)
    pipe_s6 = ThreeModulePipeline(core_cfg, refiner_cfg=None)

    persam_runner = PerSAMFRunner(sam, ft_steps=100, lr=0.05) if run_tf else None
    matcher_runner = MatcherDINOv3Runner(sam, num_clusters=8, merge_margin=0.05) if run_tf else None
    dino_ft = DINOv3KShotFTRunner(steps=120, lr=3e-3, wd=1e-2) if run_ft else None
    unet_ft = EndToEndSegKShotRunner("unet_resnet50", steps=80, lr=3e-4, wd=1e-2, device=run_device) if run_ft else None
    segf_ft = EndToEndSegKShotRunner("segformer_mit_b2", steps=80, lr=3e-4, wd=1e-2, device=run_device) if run_ft else None

    method_order: list[str] = []
    if run_tf:
        method_order += [
            "A0_B0_32_Ref",
            "S4_SCMM_M1",
            "S5_GIIR_M1M2",
            "PerSAM_F_SAM_ViTL",
            "Matcher_DINOv3SAT_SAM_ViTL",
            "CorePV_Full_S7",
        ]
    if run_ft:
        method_order += [
            "UNet_ResNet50_FT",
            "SegFormer_MiTB2_FT",
            "DINOv3SAT_ConvHead_FT",
        ]

    use_fork = (workers > 1) and (sys.platform != "win32") and ("fork" in multiprocessing.get_all_start_methods())
    global _FW_RGB_BY_ID, _FW_K_SHOTS
    _FW_RGB_BY_ID = rgb_512_by_id

    methods_res: dict[str, dict[str, Any]] = defaultdict(dict)
    eff_acc: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    vis_saved = False

    for k in (1, 3, 5):
        t_k = time.perf_counter()
        eps = ep_by_k[k]
        ep_evals: dict[str, list[dict[str, Any]]] = {m: [] for m in method_order}
        _FW_K_SHOTS = k

        for ep_idx, ep in enumerate(eps, 1):
            sup_ids = ep["support_ids"]
            seed_off = k * 100 + ep_idx
            vis_masks: dict[str, dict[str, np.ndarray]] = {}

            if run_tf:
                # A0, S4, S5, S6 + PBDC (CorePV)
                for pname, pipe in (
                    ("A0_B0_32_Ref", pipe_a0),
                    ("S4_SCMM_M1", pipe_s4),
                    ("S5_GIIR_M1M2", pipe_s5),
                ):
                    out = pipe.run_episode(caches, tokens_by_key, mask_512_by_id, aff_map, sup_ids, eval_ids)
                    p_o, _ = out.to_legacy_outputs()
                    m_o = out.coarse_masks_512()
                    ep_evals[pname].append(evaluate_episode_unified(query_records, m_o, p_o, pure_neg_records=neg_records))
                    if k == 5 and ep_idx == 1 and pname == "A0_B0_32_Ref":
                        vis_masks["A0"] = m_o

                # PerSAM-F
                assert persam_runner is not None and sam_embeds is not None
                ts0 = time.perf_counter()
                ps_st = persam_runner.fit_episode(sam_embeds, mask_512_by_id, sup_ids)
                eff_acc["PerSAM_F_SAM_ViTL"]["adapt_s"].append(time.perf_counter() - ts0)
                ti0 = time.perf_counter()
                m_ps, p_ps = {}, {}
                for qid in eval_ids:
                    m_ps[qid], p_ps[qid], _ = persam_runner.infer_query(sam_embeds[qid], ps_st)
                eff_acc["PerSAM_F_SAM_ViTL"]["infer_ms"].append((time.perf_counter() - ti0) * 1000.0 / max(1, len(eval_ids)))
                ep_evals["PerSAM_F_SAM_ViTL"].append(evaluate_episode_unified(query_records, m_ps, p_ps, pure_neg_records=neg_records))
                if k == 5 and ep_idx == 1:
                    vis_masks["PerSAM_F"] = m_ps

                # Matcher (DINOv3-SAT + SAM)
                assert matcher_runner is not None
                ts0 = time.perf_counter()
                mt_st = matcher_runner.fit_episode(tokens_by_key["deep_64"], mask_512_by_id, sup_ids)
                eff_acc["Matcher_DINOv3SAT_SAM_ViTL"]["adapt_s"].append(time.perf_counter() - ts0)
                ti0 = time.perf_counter()
                m_mt, p_mt = {}, {}
                for qid in eval_ids:
                    m_mt[qid], p_mt[qid], _ = matcher_runner.infer_query(tokens_by_key["deep_64"][qid], sam_embeds[qid], mt_st)
                eff_acc["Matcher_DINOv3SAT_SAM_ViTL"]["infer_ms"].append((time.perf_counter() - ti0) * 1000.0 / max(1, len(eval_ids)))
                ep_evals["Matcher_DINOv3SAT_SAM_ViTL"].append(evaluate_episode_unified(query_records, m_mt, p_mt, pure_neg_records=neg_records))
                if k == 5 and ep_idx == 1:
                    vis_masks["Matcher"] = m_mt

                # CorePV Full (S6 + PBDC)
                ti0 = time.perf_counter()
                out_s6 = pipe_s6.run_episode(caches, tokens_by_key, mask_512_by_id, aff_map, sup_ids, eval_ids)
                p_s6, _ = out_s6.to_legacy_outputs()
                m_s6 = out_s6.coarse_masks_512()
                eff_acc["CorePV_Full_S7"]["m1_m3a_ms"].append((time.perf_counter() - ti0) * 1000.0 / max(1, len(eval_ids)))

                tasks = [(qid, m_s6[qid], p_s6[qid].astype(np.float16)) for qid in eval_ids]
                m_ours: dict[str, np.ndarray] = {}
                tpbdc0 = time.perf_counter()
                if use_fork:
                    ctx = multiprocessing.get_context("fork")
                    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                        for qid, m_ref, _ in ex.map(_pbdc_worker, tasks, chunksize=8):
                            m_ours[qid] = m_ref
                else:
                    for task in tasks:
                        qid, m_ref, _ = _pbdc_worker(task)
                        m_ours[qid] = m_ref
                eff_acc["CorePV_Full_S7"]["pbdc_wall_ms"].append((time.perf_counter() - tpbdc0) * 1000.0 / max(1, len(eval_ids)))
                ep_evals["CorePV_Full_S7"].append(evaluate_episode_unified(query_records, m_ours, p_s6, pure_neg_records=neg_records))
                if k == 5 and ep_idx == 1:
                    vis_masks["CorePV"] = m_ours
                    if subset == "PV01":
                        # Export PV01 0.1m seam normal profile for Fig. 2
                        for qid in query_ids[:10]:
                            prof = extract_normal_profile_demo(m_s6[qid], rgb_512_by_id[qid], p_s6[qid])
                            if prof is not None:
                                write_json(output_dir / "fig2_pv01_normal_profile.json", {"id": qid, **prof})
                                break

            if run_ft:
                # DINOv3-SAT + ConvHead FT
                assert dino_ft is not None and unet_ft is not None and segf_ft is not None
                if run_device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                ts0 = time.perf_counter()
                head = dino_ft.fit_episode(tokens_by_key, mask_512_by_id, sup_ids, ep_seed_offset=seed_off)
                eff_acc["DINOv3SAT_ConvHead_FT"]["train_s"].append(time.perf_counter() - ts0)
                ti0 = time.perf_counter()
                m_df, p_df, _ = dino_ft.infer_queries(head, tokens_by_key, eval_ids)
                eff_acc["DINOv3SAT_ConvHead_FT"]["infer_ms"].append((time.perf_counter() - ti0) * 1000.0 / max(1, len(eval_ids)))
                ep_evals["DINOv3SAT_ConvHead_FT"].append(evaluate_episode_unified(query_records, m_df, p_df, pure_neg_records=neg_records))
                del head
                if k == 5 and ep_idx == 1:
                    vis_masks["DINOv3_FT"] = m_df

                # U-Net (ResNet50) FT
                if run_device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                ts0 = time.perf_counter()
                u_mod = unet_ft.fit_episode(rgb_512_by_id, mask_512_by_id, sup_ids, ep_seed_offset=seed_off)
                eff_acc["UNet_ResNet50_FT"]["train_s"].append(time.perf_counter() - ts0)
                ti0 = time.perf_counter()
                m_un, p_un, _ = unet_ft.infer_queries(u_mod, rgb_512_by_id, eval_ids)
                eff_acc["UNet_ResNet50_FT"]["infer_ms"].append((time.perf_counter() - ti0) * 1000.0 / max(1, len(eval_ids)))
                if run_device == "cuda":
                    eff_acc["UNet_ResNet50_FT"]["peak_vram_mb"].append(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
                ep_evals["UNet_ResNet50_FT"].append(evaluate_episode_unified(query_records, m_un, p_un, pure_neg_records=neg_records))
                del u_mod
                if k == 5 and ep_idx == 1:
                    vis_masks["UNet_FT"] = m_un

                # SegFormer (MiT-B2) FT
                if run_device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                ts0 = time.perf_counter()
                s_mod = segf_ft.fit_episode(rgb_512_by_id, mask_512_by_id, sup_ids, ep_seed_offset=seed_off)
                eff_acc["SegFormer_MiTB2_FT"]["train_s"].append(time.perf_counter() - ts0)
                ti0 = time.perf_counter()
                m_sf, p_sf, _ = segf_ft.infer_queries(s_mod, rgb_512_by_id, eval_ids)
                eff_acc["SegFormer_MiTB2_FT"]["infer_ms"].append((time.perf_counter() - ti0) * 1000.0 / max(1, len(eval_ids)))
                if run_device == "cuda":
                    eff_acc["SegFormer_MiTB2_FT"]["peak_vram_mb"].append(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
                ep_evals["SegFormer_MiTB2_FT"].append(evaluate_episode_unified(query_records, m_sf, p_sf, pure_neg_records=neg_records))
                del s_mod
                if k == 5 and ep_idx == 1:
                    vis_masks["SegFormer_FT"] = m_sf

            # Save representative Fig. 5 visual assets once (K=5 Ep 1)
            if k == 5 and ep_idx == 1 and not vis_saved:
                vis_dir = output_dir / f"fig5_assets_{subset.lower()}_{batch}"
                vis_dir.mkdir(parents=True, exist_ok=True)
                by_sc: dict[str, list[dict[str, Any]]] = defaultdict(list)
                for r in query_recs_raw:
                    by_sc[r["scene_type"]].append(r)
                picked: list[dict[str, Any]] = []
                for sc, rows in sorted(by_sc.items()):
                    rs = sorted(rows, key=lambda x: (x["target_fraction"], x["id"]))
                    picked.append(rs[len(rs) // 2])
                for r in picked[:4]:
                    pid = r["id"]
                    payload = {"rgb": rgb_512_by_id[pid], "gt": mask_512_by_id[pid].astype(np.uint8)}
                    for mk, mv in vis_masks.items():
                        payload[f"m_{mk}"] = mv[pid].astype(np.uint8)
                    np.savez_compressed(vis_dir / f"{subset.lower()}_{r['scene_type']}_{pid}.npz", **payload)
                vis_saved = True

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"[{subset} {batch} K={k}] Ep {ep_idx}/{len(eps)} done ({(time.perf_counter()-t_k)/60:.1f}m)", flush=True)

        for mname in method_order:
            methods_res[mname][str(k)] = aggregate_episodes_unified(ep_evals[mname], expected_episodes=len(eps))

    comparisons: dict[str, Any] = {}
    if "CorePV_Full_S7" in methods_res:
        for mname in method_order:
            if mname == "CorePV_Full_S7":
                continue
            comparisons[f"CorePV_vs_{mname}"] = {
                str(k): compare_methods_paired_bootstrap(
                    methods_res["CorePV_Full_S7"][str(k)], methods_res[mname][str(k)], n_boot=n_boot
                )
                for k in (1, 3, 5)
            }

    eff_summary = {
        "dinov3_4layer_backbone": dino_timing,
        **{m: {dk: float(np.mean(dv)) for dk, dv in d.items()} for m, d in eff_acc.items()},
    }

    summary = {
        "schema": "tgrs-unified-external-v2",
        "elapsed_sec": float(time.perf_counter() - t0),
        "meta": {
            "subset": subset,
            "batch": batch,
            "resolution_m": sp["resolution_m"],
            "platform": sp["platform"],
            "support_sites": sp["support_sites"],
            "support_images": sp["support_images"],
            "query_sites": sp["query_sites"],
            "query_images": sp["query_images"],
            "empty_mask_images": sp["empty_mask_images"],
            "min_dist_km": sp["min_dist_km"],
            "episodes_per_k": episodes_per_k,
            "n_boot": n_boot,
        },
        "method_order": method_order,
        "methods": dict(methods_res),
        "comparisons": comparisons,
        "efficiency": eff_summary,
    }
    stem = f"{subset.lower()}_ext_{batch}"
    write_json(output_dir / f"{stem}_summary.json", summary)
    rep = format_external_report(summary)
    (output_dir / f"{stem}_report.txt").write_text(rep, encoding="utf-8")
    print("\n" + rep, flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified 4-Layer External Comparison Runner (PV01 / PV03 / PV08).")
    parser.add_argument("--subset", type=str, required=True, choices=("PV01", "PV03", "PV08"))
    parser.add_argument("--batch", type=str, default="all", choices=("all", "batch1", "batch2"))
    parser.add_argument("--essd-root", type=Path, default=None)
    parser.add_argument("--split-lock-json", type=Path, default=None)
    parser.add_argument("--source-dir", type=Path, default=Path("/tmp/dinov3_src"))
    parser.add_argument("--dino-feat-dir", type=Path, default=Path("/tmp/dino_4layer_feats"))
    parser.add_argument("--sam-cache-dir", type=Path, default=Path("/tmp/sam_ckpt"))
    parser.add_argument("--sam-embed-dir", type=Path, default=Path("/tmp/sam_embeds"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/external_eval"))
    parser.add_argument("--episodes-per-k", type=int, default=5)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num-workers", type=int, default=None)
    args = parser.parse_args()

    run_external_subset(
        subset=args.subset,
        batch=args.batch,
        essd_root=args.essd_root,
        split_lock_json=args.split_lock_json,
        source_dir=args.source_dir,
        dino_feat_dir=args.dino_feat_dir,
        sam_cache_dir=args.sam_cache_dir,
        sam_embed_dir=args.sam_embed_dir,
        output_dir=args.output_dir,
        episodes_per_k=args.episodes_per_k,
        n_boot=args.n_boot,
        device=args.device,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
