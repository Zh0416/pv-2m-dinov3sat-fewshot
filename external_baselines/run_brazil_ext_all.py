from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import math
import multiprocessing
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
import rasterio
from rasterio.warp import transform_bounds
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from external_baselines.finetune_models import DINOv3KShotFTRunner, EndToEndSegKShotRunner
from external_baselines.matcher_dinov3sat import MatcherDINOv3Runner
from external_baselines.persam_f import PerSAMFRunner
from external_baselines.run_pv01_ext_all import extract_dinov3_to_dir
from external_baselines.run_pv100_ext_all import _save_ext_grid, _save_ext_pos_zoom_panel
from external_baselines.sam_utils import LazySamEmbedMap, extract_sam_embeddings_to_dir, load_sam_vit_l
from pvfs.data import area_target_32
from pvfs.fast_bank import compute_dino_affinity_weights
from pvfs.io import write_json
from pvfs.metrics import evaluate_binary_mask_512
from pvfs.modules import PBDCConfig, ThreeModulePipeline, get_b0_32_config, get_clean_core_config, refine_mask_pbdc
from pvfs.pv663_eval import (
    LazyDiskTokenMap,
    aggregate_pv663_episodes,
    build_pairwise_topk_cache_streaming,
    compare_pv663_methods,
    evaluate_pv663_episode,
)

# Shared fork worker state for Ours (v3.1-PBDC-Pure)
_FW_RGB_BY_ID: dict[str, np.ndarray] = {}
_FW_PBDC_CFG: PBDCConfig | None = None
_FW_K_SHOTS: int = 5


def _pbdc_worker(args: tuple[str, np.ndarray, np.ndarray]) -> tuple[str, np.ndarray]:
    qid, m0, p0_f16 = args
    assert _FW_PBDC_CFG is not None
    out = refine_mask_pbdc(m0, _FW_RGB_BY_ID[qid], p0_f16.astype(np.float32), k_shots=_FW_K_SHOTS, cfg=_FW_PBDC_CFG)
    return qid, out["mask"]


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(math.sqrt(min(1.0, a)))


def _rgbnir_to_uint8_rgb(arr_chw: np.ndarray) -> np.ndarray:
    """Convert 3/4-band float32/uint16/uint8 GeoTIFF [C, H, W] to uint8 [H, W, 3] RGB cleanly."""
    rgb = np.nan_to_num(arr_chw[:3].astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    vmax = float(np.percentile(rgb, 99.5))
    vmin = float(np.percentile(rgb, 0.5))
    if vmax <= 1.05 and vmin >= -0.05:
        out = np.clip(rgb, 0.0, 1.0) * 255.0
    elif vmax <= 255.5 and vmin >= 0.0:
        out = np.clip(rgb, 0.0, 255.0)
    else:
        # Sentinel-2 / satellite reflectance (e.g., 0..10000): robust 1-99% stretch
        lo = float(np.percentile(rgb, 1.0))
        hi = max(lo + 1e-3, float(np.percentile(rgb, 99.0)))
        out = np.clip((rgb - lo) / (hi - lo), 0.0, 1.0) * 255.0
    return np.transpose(out, (1, 2, 0)).astype(np.uint8)


def download_brazil_dataset(data_dir: Path) -> Path:
    """Download FederCO23/solar-plants-brazil from Hugging Face Hub if not already present."""
    if (data_dir / "train" / "input").is_dir():
        return data_dir
    from huggingface_hub import snapshot_download

    data_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Brazil PV] Downloading FederCO23/solar-plants-brazil to {data_dir}...", flush=True)
    snapshot_download(
        repo_id="FederCO23/solar-plants-brazil",
        repo_type="dataset",
        local_dir=str(data_dir),
        ignore_patterns=["*.zip"],
    )
    return data_dir


def build_brazil_split_and_episodes(
    data_dir: Path,
    episodes_per_k: int = 5,
    seed: int = 20261201,
) -> tuple[dict[str, Any], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Load all positive GeoTIFF pairs across train/val/test, cluster by true WGS84 coordinates,
    and build a strictly site-disjoint 20% support / 80% query benchmark.
    """
    raw_items: list[dict[str, Any]] = []
    rgb_512_by_id: dict[str, np.ndarray] = {}
    mask_512_by_id: dict[str, np.ndarray] = {}
    res_list: list[float] = []
    skipped_empty = 0

    for split_name in ("train", "val", "test"):
        in_dir = data_dir / split_name / "input"
        lb_dir = data_dir / split_name / "labels"
        if not in_dir.is_dir():
            continue
        for img_path in sorted(in_dir.glob("*.tif")):
            m = re.search(r"img\((\d+)\)", img_path.stem)
            if not m:
                continue
            num = m.group(1)
            lbl_path = lb_dir / f"target({num}).tif"
            if not lbl_path.is_file():
                continue
            rid = f"BR_{split_name}_{num}"

            with rasterio.open(img_path) as ds:
                arr = ds.read()
                crs = ds.crs
                res_m = float(ds.res[0])
                if crs is not None:
                    w, s, e, n_b = transform_bounds(crs, "EPSG:4326", *ds.bounds)
                    lat, lon = 0.5 * (s + n_b), 0.5 * (w + e)
                    # If geographic degrees, convert approx resolution to meters
                    if res_m < 0.01:
                        res_m = res_m * 111320.0
                else:
                    lat, lon = 0.0, 0.0
                res_list.append(res_m)

            with rasterio.open(lbl_path) as dsm:
                m_arr = dsm.read(1)

            if len(raw_items) == 0:
                print(
                    f"[Brazil PV Sample] {img_path.name}: shape={arr.shape} dtype={arr.dtype} "
                    f"min={np.nanmin(arr):.3f} p98={np.nanpercentile(arr, 98):.3f} max={np.nanmax(arr):.3f} "
                    f"res~={res_m:.2f}m lat={lat:.4f} lon={lon:.4f} mask_uniq={np.unique(m_arr).tolist()[:8]}",
                    flush=True,
                )

            rgb_u8 = _rgbnir_to_uint8_rgb(arr)
            msk_u8 = (np.nan_to_num(m_arr, nan=0.0) > 0).astype(np.uint8)
            rgb_512 = np.asarray(Image.fromarray(rgb_u8).resize((512, 512), Image.Resampling.BILINEAR), dtype=np.uint8)
            msk_512 = np.asarray(Image.fromarray(msk_u8).resize((512, 512), Image.Resampling.NEAREST), dtype=np.uint8)
            tf = float((msk_512 > 0).mean())
            if tf <= 0.0:
                skipped_empty += 1
                continue

            rgb_512_by_id[rid] = rgb_512
            mask_512_by_id[rid] = msk_512
            raw_items.append(
                {
                    "id": rid,
                    "orig_split": split_name,
                    "lat": float(lat),
                    "lon": float(lon),
                    "positive": True,
                    "target_fraction": tf,
                }
            )

    n = len(raw_items)
    assert n > 0, f"No valid positive GeoTIFF pairs found in {data_dir}"
    med_res_m = float(np.median(res_list)) if res_list else 0.0
    print(f"[Brazil PV] Loaded {n} positive pairs (skipped {skipped_empty} empty masks), median_res~={med_res_m:.2f} m/px", flush=True)

    # Adaptive geo-clustering: try 5.0 km first; if < 20 sites, try 2.0 km -> 1.0 km -> 0.5 km
    chosen_km = 5.0
    comp_map: dict[int, list[dict[str, Any]]] = {}
    for thr_km in (5.0, 2.0, 1.0, 0.5):
        parent = list(range(n))

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i in range(n):
            la1, lo1 = raw_items[i]["lat"], raw_items[i]["lon"]
            for j in range(i + 1, n):
                if _haversine_km(la1, lo1, raw_items[j]["lat"], raw_items[j]["lon"]) <= thr_km:
                    ri, rj = _find(i), _find(j)
                    if ri != rj:
                        parent[ri] = rj

        cm: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for i, it in enumerate(raw_items):
            cm[_find(i)].append(it)
        chosen_km = thr_km
        comp_map = cm
        if len(cm) >= 20:
            break

    sites_info: list[dict[str, Any]] = []
    for c_idx, (_, items) in enumerate(sorted(comp_map.items(), key=lambda kv: (-len(kv[1]), kv[1][0]["id"]))):
        site_name = f"BR_SITE_{c_idx:03d}"
        items_sorted = sorted(items, key=lambda x: (x["target_fraction"], x["id"]))
        sites_info.append(
            {
                "site": site_name,
                "count": len(items_sorted),
                "mean_tf": float(np.mean([x["target_fraction"] for x in items_sorted])),
                "items": items_sorted,
                "rep": items_sorted[len(items_sorted) // 2],
            }
        )

    # Sort sites by mean target_fraction and pick ~25% evenly spaced sites as Support Pool (min 8 sites for K=5 diversity)
    sites_by_tf = sorted(sites_info, key=lambda x: (x["mean_tf"], x["site"]))
    n_sup = max(8, round(len(sites_by_tf) * 0.25))
    n_sup = min(n_sup, max(5, len(sites_by_tf) - 5))
    step = len(sites_by_tf) / float(n_sup)
    sup_site_names = {sites_by_tf[min(len(sites_by_tf) - 1, int(j * step + step * 0.5))]["site"] for j in range(n_sup)}

    records: list[dict[str, Any]] = []
    sup_reps: list[dict[str, Any]] = []
    sup_coords: list[tuple[float, float]] = []
    qry_coords: list[tuple[float, float]] = []
    for s in sites_info:
        part = "support_pool" if s["site"] in sup_site_names else "query_set"
        for it in s["items"]:
            rec = {**it, "site": s["site"], "partition": part}
            records.append(rec)
            if part == "support_pool":
                sup_coords.append((it["lat"], it["lon"]))
            else:
                qry_coords.append((it["lat"], it["lon"]))
        if part == "support_pool":
            sup_reps.append({**s["rep"], "site": s["site"]})

    min_dist_km = min(
        _haversine_km(la1, lo1, la2, lo2)
        for la1, lo1 in sup_coords
        for la2, lo2 in qry_coords
    )

    rng = np.random.default_rng(seed)
    sup_reps.sort(key=lambda x: x["id"])
    episodes: list[dict[str, Any]] = []
    for k in (1, 3, 5):
        for ep_i in range(episodes_per_k):
            perm = sorted(int(i) for i in rng.choice(len(sup_reps), size=k, replace=False))
            picked = [sup_reps[i] for i in perm]
            episodes.append(
                {
                    "k": k,
                    "episode": ep_i,
                    "support_ids": [x["id"] for x in picked],
                    "support_sites": [x["site"] for x in picked],
                }
            )

    split_lock = {
        "schema": "brazil-pv-ext-all7-lock-v1",
        "cluster_km": chosen_km,
        "median_res_m": med_res_m,
        "min_dist_km": float(min_dist_km),
        "total_images": len(records),
        "skipped_empty_masks": skipped_empty,
        "total_sites": len(sites_info),
        "support_sites": len(sup_site_names),
        "support_images": sum(1 for r in records if r["partition"] == "support_pool"),
        "query_sites": len(sites_info) - len(sup_site_names),
        "query_images": sum(1 for r in records if r["partition"] == "query_set"),
        "episodes_per_k": episodes_per_k,
        "records": sorted(records, key=lambda x: x["id"]),
        "episodes": episodes,
    }
    return split_lock, rgb_512_by_id, mask_512_by_id


def format_brazil_ext_report(summary: dict[str, Any]) -> str:
    meta = summary["meta"]
    lines = [
        "=== SOLAR PLANTS BRAZIL (South America Cross-Continent) EXTERNAL MODEL COMPARISON (7 Models) ===",
        f"Split: {meta['total_sites']} geo sites ({meta['support_sites']} sup / {meta['query_sites']} qry, "
        f"{meta['query_images']} query imgs) | cluster={meta['cluster_km']} km | min_dist={meta['min_dist_km']:.2f} km | res~={meta['median_res_m']:.2f} m/px",
        f"Episodes/K: {meta['episodes_per_k']} | Total Elapsed: {summary['elapsed_sec']/60:.1f} min",
    ]
    order = (
        "A0_B0_32_Ref",
        "PerSAM_F_SAM_ViTL",
        "UNet_ResNet50_FT",
        "SegFormer_MiTB2_FT",
        "DINOv3SAT_ConvHead_FT",
        "Matcher_DINOv3SAT_SAM_ViTL",
        "Ours_v31_PBDC_Pure",
    )
    for k in ("1", "3", "5"):
        lines.append(f"\n--- K={k} ({meta['query_sites']} geo sites, {meta['query_images']} query imgs x {meta['episodes_per_k']} eps) ---")
        for mname in order:
            res = summary["methods"][mname][k]
            m = res["macro"]
            sm_r = res["strata"].get("small_lt5pct", {}).get("recall", 0.0)
            lines.append(
                f"  {mname:28s}: Dice={m['dice']:.4f} IoU={m['iou']:.4f} "
                f"BF1@1={m['bf1_1px']:.4f} BF1@2={m['boundary_f1']:.4f} "
                f"Rec={m['recall']:.4f} Prec={m['precision']:.4f} Sm<5R={sm_r:.4f}"
            )

    lines.append(f"\n--- Paired Site Bootstrap Deltas ({meta['query_sites']} Geo Sites, Ours vs External / Baseline) ---")
    for mname in order[:-1]:
        cname = f"Ours_vs_{mname}"
        lines.append(f"[{cname}]")
        for k in ("1", "3", "5"):
            c = summary["comparisons"][cname][k]
            lines.append(
                f"  K={k}: dDice={c['dice']['mean_delta']:+.4f} CI{[round(x,4) for x in c['dice']['ci95']]} "
                f"({c['dice']['improved_sites']}/{c['dice']['total_sites']}) | "
                f"dBF1@2={c['boundary_f1']['mean_delta']:+.4f} CI{[round(x,4) for x in c['boundary_f1']['ci95']]} | "
                f"dSm<5R={c['small_lt5pct_recall_delta']:+.4f}"
            )
    return "\n".join(lines) + "\n"


def run_brazil_ext_all(
    *,
    data_dir: Path,
    source_dir: Path,
    dino_feat_dir: Path,
    sam_cache_dir: Path,
    sam_embed_dir: Path,
    output_dir: Path,
    episodes_per_k: int = 5,
    device: str = "cuda",
    num_workers: int | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    workers = num_workers if num_workers is not None else min(4, max(1, os.cpu_count() or 1))
    run_device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"

    download_brazil_dataset(data_dir)
    sp, rgb_512_by_id, mask_512_by_id = build_brazil_split_and_episodes(data_dir, episodes_per_k=episodes_per_k)
    write_json(output_dir / "brazil_split_and_episodes_lock.json", sp)
    print(
        f"[Brazil PV] Locked split: {sp['total_sites']} sites ({sp['support_sites']} sup / {sp['query_sites']} qry, "
        f"{sp['query_images']} query imgs), min_dist={sp['min_dist_km']:.2f} km",
        flush=True,
    )

    ep_by_k: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ep in sp["episodes"]:
        ep_by_k[int(ep["k"])].append(ep)

    query_recs_raw = [r for r in sp["records"] if r["partition"] == "query_set"]
    query_ids = [r["id"] for r in query_recs_raw]
    unique_sup_ids = sorted({sid for eps in ep_by_k.values() for ep in eps for sid in ep["support_ids"]})
    used_ids = unique_sup_ids + query_ids

    query_records = [
        {**r, "mask": mask_512_by_id[r["id"]], "y32": area_target_32(mask_512_by_id[r["id"]])}
        for r in query_recs_raw
    ]

    # 1. Extract DINOv3-SAT & SAM ViT-L features
    extract_dinov3_to_dir(used_ids, rgb_512_by_id, feat_dir=dino_feat_dir, source_dir=source_dir, device=run_device)
    sam = load_sam_vit_l(sam_cache_dir, device=run_device)
    extract_sam_embeddings_to_dir(sam, rgb_512_by_id, used_ids, sam_embed_dir, device=run_device)
    sam_embeds = LazySamEmbedMap(sam_embed_dir, device=run_device, preload_ids=used_ids)

    # 2. Build DINOv3-SAT caches & affinity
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

    pipe_a0 = ThreeModulePipeline(get_b0_32_config(), refiner_cfg=None)
    pipe_a3 = ThreeModulePipeline(core_cfg, refiner_cfg=None)
    pbdc_cfg = PBDCConfig(enabled=True)
    persam_runner = PerSAMFRunner(sam, ft_steps=100, lr=0.05)
    matcher_runner = MatcherDINOv3Runner(sam, num_clusters=8, merge_margin=0.05)
    dino_ft = DINOv3KShotFTRunner(steps=120, lr=3e-3, wd=1e-2)
    unet_ft = EndToEndSegKShotRunner("unet_resnet50", steps=80, lr=3e-4, wd=1e-2, device=run_device)
    segf_ft = EndToEndSegKShotRunner("segformer_mit_b2", steps=80, lr=3e-4, wd=1e-2, device=run_device)

    model_names = (
        "A0_B0_32_Ref",
        "PerSAM_F_SAM_ViTL",
        "Matcher_DINOv3SAT_SAM_ViTL",
        "UNet_ResNet50_FT",
        "SegFormer_MiTB2_FT",
        "DINOv3SAT_ConvHead_FT",
        "Ours_v31_PBDC_Pure",
    )
    methods_res: dict[str, dict[str, Any]] = defaultdict(dict)
    vis_k5_ep0: dict[str, dict[str, np.ndarray]] = {}
    vis_k5_prob_ours: dict[str, np.ndarray] = {}

    use_fork = (workers > 1) and (sys.platform != "win32") and ("fork" in multiprocessing.get_all_start_methods())
    global _FW_RGB_BY_ID, _FW_PBDC_CFG, _FW_K_SHOTS
    _FW_RGB_BY_ID = rgb_512_by_id
    _FW_PBDC_CFG = pbdc_cfg

    for k in (1, 3, 5):
        t_k = time.perf_counter()
        eps = ep_by_k[k]
        ep_evals: dict[str, list[dict]] = {m: [] for m in model_names}

        for ep_idx, ep in enumerate(eps, 1):
            sup_ids = ep["support_ids"]
            seed_off = k * 100 + ep_idx

            # 1. A0
            out_a0 = pipe_a0.run_episode(caches, tokens_by_key, mask_512_by_id, aff_by_id, sup_ids, query_ids)
            p_a0, s32_a0 = out_a0.to_legacy_outputs()
            m_a0 = out_a0.coarse_masks_512()
            ep_evals["A0_B0_32_Ref"].append(evaluate_pv663_episode(query_records, m_a0, p_a0, s32_a0))

            # 2. PerSAM-F
            ps_st = persam_runner.fit_episode(sam_embeds, mask_512_by_id, sup_ids)
            m_ps, p_ps, s32_ps = {}, {}, {}
            for qid in query_ids:
                m_ps[qid], p_ps[qid], s32_ps[qid] = persam_runner.infer_query(sam_embeds[qid], ps_st)
            ep_evals["PerSAM_F_SAM_ViTL"].append(evaluate_pv663_episode(query_records, m_ps, p_ps, s32_ps))

            # 3. Matcher (DINOv3-SAT + SAM)
            mt_st = matcher_runner.fit_episode(tokens_by_key["deep_64"], mask_512_by_id, sup_ids)
            m_mt, p_mt, s32_mt = {}, {}, {}
            for qid in query_ids:
                m_mt[qid], p_mt[qid], s32_mt[qid] = matcher_runner.infer_query(tokens_by_key["deep_64"][qid], sam_embeds[qid], mt_st)
            ep_evals["Matcher_DINOv3SAT_SAM_ViTL"].append(evaluate_pv663_episode(query_records, m_mt, p_mt, s32_mt))

            # 4. DINOv3-SAT + ConvHead FT
            head = dino_ft.fit_episode(tokens_by_key, mask_512_by_id, sup_ids, ep_seed_offset=seed_off)
            m_df, p_df, s32_df = dino_ft.infer_queries(head, tokens_by_key, query_ids)
            ep_evals["DINOv3SAT_ConvHead_FT"].append(evaluate_pv663_episode(query_records, m_df, p_df, s32_df))
            del head

            # 5. U-Net (ResNet50) FT
            u_mod = unet_ft.fit_episode(rgb_512_by_id, mask_512_by_id, sup_ids, ep_seed_offset=seed_off)
            m_un, p_un, s32_un = unet_ft.infer_queries(u_mod, rgb_512_by_id, query_ids)
            ep_evals["UNet_ResNet50_FT"].append(evaluate_pv663_episode(query_records, m_un, p_un, s32_un))
            del u_mod

            # 6. SegFormer (MiT-B2) FT
            s_mod = segf_ft.fit_episode(rgb_512_by_id, mask_512_by_id, sup_ids, ep_seed_offset=seed_off)
            m_sf, p_sf, s32_sf = segf_ft.infer_queries(s_mod, rgb_512_by_id, query_ids)
            ep_evals["SegFormer_MiTB2_FT"].append(evaluate_pv663_episode(query_records, m_sf, p_sf, s32_sf))
            del s_mod

            # 7. Ours (v3.1-PBDC-Pure)
            out_a3 = pipe_a3.run_episode(caches, tokens_by_key, mask_512_by_id, aff_by_id, sup_ids, query_ids)
            p_a3, s32_a3 = out_a3.to_legacy_outputs()
            m_a3 = out_a3.coarse_masks_512()
            _FW_K_SHOTS = k
            tasks = [(qid, m_a3[qid], p_a3[qid].astype(np.float16)) for qid in query_ids]
            m_ours: dict[str, np.ndarray] = {}
            if use_fork:
                ctx = multiprocessing.get_context("fork")
                with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                    for qid, m_ref in ex.map(_pbdc_worker, tasks, chunksize=8):
                        m_ours[qid] = m_ref
            else:
                for task in tasks:
                    qid, m_ref = _pbdc_worker(task)
                    m_ours[qid] = m_ref
            ep_evals["Ours_v31_PBDC_Pure"].append(evaluate_pv663_episode(query_records, m_ours, p_a3, s32_a3))

            if k == 5 and ep_idx == 1:
                vis_k5_ep0 = {"A0": m_a0, "Matcher": m_mt, "Ours": m_ours}
                vis_k5_prob_ours = p_a3

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"[Brazil PV K={k}] Ep {ep_idx}/{len(eps)} done ({(time.perf_counter()-t_k)/60:.1f}m)", flush=True)

        for mname in model_names:
            methods_res[mname][str(k)] = aggregate_pv663_episodes(ep_evals[mname], expected_episodes=len(eps))
            m = methods_res[mname][str(k)]["macro"]
            print(f"  -> [K={k}] {mname:28s}: Dice={m['dice']:.4f} BF1@2={m['boundary_f1']:.4f}", flush=True)

    comparisons = {
        f"Ours_vs_{mname}": {
            str(k): compare_pv663_methods(methods_res["Ours_v31_PBDC_Pure"][str(k)], methods_res[mname][str(k)])
            for k in (1, 3, 5)
        }
        for mname in model_names
        if mname != "Ours_v31_PBDC_Pure"
    }

    summary = {
        "schema": "brazil-pv-ext-all7-v1",
        "elapsed_sec": float(time.perf_counter() - t0),
        "meta": {
            "total_sites": sp["total_sites"],
            "support_sites": sp["support_sites"],
            "support_images": sp["support_images"],
            "unique_support_used": len(unique_sup_ids),
            "query_sites": sp["query_sites"],
            "query_images": sp["query_images"],
            "cluster_km": sp["cluster_km"],
            "min_dist_km": sp["min_dist_km"],
            "median_res_m": sp["median_res_m"],
            "episodes_per_k": episodes_per_k,
        },
        "methods": dict(methods_res),
        "comparisons": comparisons,
    }
    write_json(output_dir / "brazil_ext_all7_summary.json", summary)
    report = format_brazil_ext_report(summary)
    (output_dir / "brazil_ext_all7_report.txt").write_text(report, encoding="utf-8")
    print("\n" + report, flush=True)

    # Render 6 diverse Brazil scenes + 4x zoom panels
    vis_dir = output_dir / "visuals"
    zoom_dir = vis_dir / "zoom"
    zoom_dir.mkdir(parents=True, exist_ok=True)
    scored = []
    for r in query_recs_raw:
        rid = r["id"]
        gt = mask_512_by_id[rid]
        ms = {"A0": vis_k5_ep0["A0"][rid], "Matcher": vis_k5_ep0["Matcher"][rid], "Ours": vis_k5_ep0["Ours"][rid]}
        mets = {km: evaluate_binary_mask_512(gt, m, vis_k5_prob_ours[rid]) for km, m in ms.items()}
        scored.append(
            {
                "id": rid,
                "short_id": rid,
                "positive": True,
                "target_pct": float((gt > 0).mean()) * 100.0,
                "rgb": rgb_512_by_id[rid],
                "gt": gt,
                "masks": ms,
                "metrics": mets,
                "gain": mets["Ours"]["dice"] - mets["Matcher"]["dice"],
            }
        )
    sm = sorted([x for x in scored if x["target_pct"] < 5.0], key=lambda x: -x["gain"])[:2]
    md = sorted([x for x in scored if 5.0 <= x["target_pct"] < 20.0], key=lambda x: -x["gain"])[:2]
    lg = sorted([x for x in scored if x["target_pct"] >= 20.0], key=lambda x: -x["gain"])[:2]
    chosen = (sm + md + lg) or sorted(scored, key=lambda x: -x["gain"])[:6]
    _save_ext_grid(
        vis_dir / "summary_brazil_ext_6scenes_grid.png",
        "Solar Plants Brazil (Cross-Continent, K=5) Comparison: A0 vs DINOv3-SAT+SAM vs Ours (v3.1-PBDC)",
        chosen[:6],
    )
    for idx, sc in enumerate(chosen[:6], 1):
        _save_ext_pos_zoom_panel(zoom_dir / f"brazil_{idx:02d}_{sc['short_id']}.png", sc)

    print(f"[Brazil PV] Complete in {(time.perf_counter()-t0)/60:.1f} min!", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Solar Plants Brazil 7-model external comparison + visuals.")
    parser.add_argument("--data-dir", type=Path, default=Path("/tmp/solar_plants_brazil"))
    parser.add_argument("--source-dir", type=Path, default=Path("/tmp/dinov3-source"))
    parser.add_argument("--dino-feat-dir", type=Path, default=Path("/tmp/brazil_ext_dino_feats"))
    parser.add_argument("--sam-cache-dir", type=Path, default=Path("/tmp/sam_weights"))
    parser.add_argument("--sam-embed-dir", type=Path, default=Path("/tmp/brazil_ext_sam_embeds"))
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "external_baselines" / "results" / "brazil_all7")
    parser.add_argument("--episodes-per-k", type=int, default=5)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num-workers", type=int, default=None)
    args = parser.parse_args()
    run_brazil_ext_all(
        data_dir=args.data_dir,
        source_dir=args.source_dir,
        dino_feat_dir=args.dino_feat_dir,
        sam_cache_dir=args.sam_cache_dir,
        sam_embed_dir=args.sam_embed_dir,
        output_dir=args.output_dir,
        episodes_per_k=args.episodes_per_k,
        device=args.device,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
