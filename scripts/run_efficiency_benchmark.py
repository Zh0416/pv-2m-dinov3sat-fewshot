from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import gc
import multiprocessing
import os
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from external_baselines.finetune_models import DINOv3KShotFTRunner, EndToEndSegKShotRunner
from external_baselines.matcher_dinov3sat import MatcherDINOv3Runner
from external_baselines.persam_f import PerSAMFRunner
from external_baselines.sam_utils import load_sam_vit_l
from pvfs.dinov3_backbone import SAT_MEAN, SAT_STD, prepare_dinov3_source, resolve_dinov3_weights
from pvfs.fast_bank import build_pairwise_topk_cache, compute_dino_affinity_weights, to_tokens_norm
from pvfs.io import read_json, write_json
from pvfs.modules import PBDCConfig, ThreeModulePipeline, get_b0_32_config, get_clean_core_config, refine_mask_pbdc
from pvfs.pv663_eval import resolve_pv663_dirs

_FW_RGB: dict[str, np.ndarray] = {}
_FW_CFG: PBDCConfig | None = None


def _pbdc_worker(args: tuple[str, np.ndarray, np.ndarray]) -> tuple[str, np.ndarray]:
    qid, m0, p0 = args
    assert _FW_CFG is not None
    return qid, refine_mask_pbdc(m0, _FW_RGB[qid], p0, k_shots=5, cfg=_FW_CFG)["mask"]


def _sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _param_count_m(mod: torch.nn.Module) -> float:
    return float(sum(p.numel() for p in mod.parameters())) / 1e6


def _reset_peak() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _peak_mb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    _sync()
    return float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)


def run_efficiency_benchmark(
    *,
    split_json: Path,
    episodes_json: Path,
    source_dir: Path,
    sam_cache_dir: Path,
    output_dir: Path,
    n_bench_imgs: int = 50,
    n_warmup: int = 5,
    device: str = "cuda",
    num_workers: int = 4,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    run_device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    cpu_cnt = os.cpu_count() or 1
    print(f"[EffBench] Hardware: GPU={gpu_name} | CPUs={cpu_cnt} | n_imgs={n_bench_imgs}", flush=True)

    sp = read_json(split_json)
    ep_lock = read_json(episodes_json)
    ep5 = [e for e in ep_lock["episodes"] if int(e["k"]) == 5][0]
    sup_ids: list[str] = list(ep5["support_ids"])

    rec_by_id = {r["id"]: r for r in sp["records"]}
    qry_all = [r["id"] for r in sp["records"] if r["partition"] == "query_set"]
    # Evenly spaced 50 query images across the 510 query set
    idx_pick = np.linspace(0, len(qry_all) - 1, n_bench_imgs, dtype=int)
    q_ids = [qry_all[int(i)] for i in idx_pick]
    used_ids = sup_ids + q_ids

    img_dir, msk_dir = resolve_pv663_dirs(None, None)
    rgb_by_id: dict[str, np.ndarray] = {}
    mask_by_id: dict[str, np.ndarray] = {}
    for rid in used_ids:
        row = rec_by_id[rid]
        rgb = Image.open(img_dir / row["image_file"]).convert("RGB").resize((512, 512), Image.Resampling.BILINEAR)
        msk = Image.open(msk_dir / row["mask_file"]).convert("L").resize((512, 512), Image.Resampling.NEAREST)
        rgb_by_id[rid] = np.asarray(rgb, dtype=np.uint8)
        mask_by_id[rid] = (np.asarray(msk, dtype=np.uint8) > 0).astype(np.uint8)

    # =========================================================================
    # 1. DINOv3-SAT Backbone Encoding (Single-Scale 512 vs Multi-Scale 512+1024)
    # =========================================================================
    _reset_peak()
    src = prepare_dinov3_source(source_dir)
    weights = resolve_dinov3_weights()
    dino = torch.hub.load(str(src), "dinov3_vitl16", source="local", weights=str(weights)).to(run_device).eval()
    dino_params_m = _param_count_m(dino)
    mean = torch.tensor(SAT_MEAN, dtype=torch.float32, device=run_device).view(1, 3, 1, 1)
    std = torch.tensor(SAT_STD, dtype=torch.float32, device=run_device).view(1, 3, 1, 1)

    def _prep_x512(rid: str) -> torch.Tensor:
        x = torch.from_numpy(rgb_by_id[rid].transpose(2, 0, 1)).unsqueeze(0).to(run_device, dtype=torch.float32) / 255.0
        return (x - mean) / std

    # Warmup
    with torch.inference_mode():
        for rid in q_ids[:n_warmup]:
            x512 = _prep_x512(rid)
            x1024 = F.interpolate(x512, size=(1024, 1024), mode="bilinear", align_corners=False)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(run_device == "cuda")):
                _ = dino.get_intermediate_layers(x512, n=[23], reshape=True, norm=True)
                _ = dino.get_intermediate_layers(x1024, n=[15, 23], reshape=True, norm=True)

    # Measure DINOv3 single-scale (A0)
    _reset_peak()
    _sync()
    t0 = time.perf_counter()
    with torch.inference_mode():
        for rid in q_ids:
            x512 = _prep_x512(rid)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(run_device == "cuda")):
                _ = dino.get_intermediate_layers(x512, n=[23], reshape=True, norm=True)
    _sync()
    dino_s32_ms = (time.perf_counter() - t0) * 1000.0 / len(q_ids)
    dino_s32_vram = _peak_mb()

    # Measure DINOv3 multi-scale (Ours / DINOv3-FT) + cache features for downstream modules
    _reset_peak()
    feats: dict[str, dict[str, torch.Tensor]] = {}
    with torch.inference_mode():
        # Extract support features first (not timed in query latency)
        for rid in sup_ids:
            x512 = _prep_x512(rid)
            x1024 = F.interpolate(x512, size=(1024, 1024), mode="bilinear", align_corners=False)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(run_device == "cuda")):
                o32 = dino.get_intermediate_layers(x512, n=[23], reshape=True, norm=True)[0][0]
                o64 = dino.get_intermediate_layers(x1024, n=[15, 23], reshape=True, norm=True)
            feats[rid] = {"deep_32": o32.cpu(), "mid_64": o64[0][0].cpu(), "deep_64": o64[1][0].cpu()}

        _sync()
        t0 = time.perf_counter()
        for rid in q_ids:
            x512 = _prep_x512(rid)
            x1024 = F.interpolate(x512, size=(1024, 1024), mode="bilinear", align_corners=False)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(run_device == "cuda")):
                o32 = dino.get_intermediate_layers(x512, n=[23], reshape=True, norm=True)[0][0]
                o64 = dino.get_intermediate_layers(x1024, n=[15, 23], reshape=True, norm=True)
            feats[rid] = {"deep_32": o32.cpu(), "mid_64": o64[0][0].cpu(), "deep_64": o64[1][0].cpu()}
        _sync()
        dino_ms_ms = (time.perf_counter() - t0) * 1000.0 / len(q_ids)
        dino_ms_vram = _peak_mb()

        # Also measure DINOv3 1024-only (used by Matcher)
        _sync()
        t0 = time.perf_counter()
        for rid in q_ids:
            x512 = _prep_x512(rid)
            x1024 = F.interpolate(x512, size=(1024, 1024), mode="bilinear", align_corners=False)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(run_device == "cuda")):
                _ = dino.get_intermediate_layers(x1024, n=[23], reshape=True, norm=True)
        _sync()
        dino_s64_ms = (time.perf_counter() - t0) * 1000.0 / len(q_ids)

    del dino
    _reset_peak()

    # =========================================================================
    # 2. Stepwise Per-Module Timing for Ours (A0 -> A1 -> A2 -> A3 -> A4 / I5)
    # =========================================================================
    tokens_by_key = {
        k: {rid: to_tokens_norm(feats[rid][k], run_device) for rid in used_ids}
        for k in ("deep_32", "deep_64", "mid_64")
    }
    caches = {
        k: build_pairwise_topk_cache(tokens_by_key[k], mask_by_id, used_ids, sup_ids, grid_hw=ghw, core_purity=0.85, top_m=3)
        for k, ghw in (("deep_32", 32), ("deep_64", 64), ("mid_64", 64))
    }
    core_cfg = get_clean_core_config()

    # Measure affinity graph construction time per query image
    _sync()
    t0 = time.perf_counter()
    aff_by_id = {rid: compute_dino_affinity_weights(tokens_by_key["deep_64"][rid], tau=core_cfg.aff_tau) for rid in q_ids}
    _sync()
    aff_graph_ms = (time.perf_counter() - t0) * 1000.0 / len(q_ids)

    cfg_a0 = get_b0_32_config()
    cfg_a1 = replace(core_cfg, name="A1_M1", use_self_rescue=False, use_affinity=False)
    cfg_a2 = replace(core_cfg, name="A2_M2", use_self_rescue=True, use_affinity=False)
    cfg_a3 = replace(core_cfg, name="A3_M3A", use_self_rescue=True, use_affinity=True)

    step_ms: dict[str, float] = {}
    step_vram_mb: dict[str, float] = {}
    out_a3 = None
    for sname, cfg in (("A0", cfg_a0), ("A1", cfg_a1), ("A2", cfg_a2), ("A3", cfg_a3)):
        pipe = ThreeModulePipeline(cfg, refiner_cfg=None)
        # Warmup 1 pass
        _ = pipe.run_episode(caches, tokens_by_key, mask_by_id, aff_by_id, sup_ids, q_ids)
        _reset_peak()
        _sync()
        t0 = time.perf_counter()
        n_rep = 5
        for _ in range(n_rep):
            out = pipe.run_episode(caches, tokens_by_key, mask_by_id, aff_by_id, sup_ids, q_ids)
        _sync()
        # Include affinity graph build cost for A3 (since M3A requires it)
        ms = (time.perf_counter() - t0) * 1000.0 / (n_rep * len(q_ids))
        if sname == "A3":
            ms += aff_graph_ms
            out_a3 = out
        step_ms[sname] = float(ms)
        step_vram_mb[sname] = _peak_mb()

    assert out_a3 is not None
    p_a3, _ = out_a3.to_legacy_outputs()
    m_a3 = out_a3.coarse_masks_512()

    # Measure PBDC (M3B): 1-core CPU, 4-core CPU, and I5_wo_SectorFB (1-core CPU)
    pbdc_full = PBDCConfig(enabled=True)
    pbdc_wo_i5 = PBDCConfig(enabled=True, ablate_whole_loop_fallback=True)

    t0 = time.perf_counter()
    for qid in q_ids:
        _ = refine_mask_pbdc(m_a3[qid], rgb_by_id[qid], p_a3[qid], k_shots=5, cfg=pbdc_full)
    pbdc_1core_ms = (time.perf_counter() - t0) * 1000.0 / len(q_ids)

    t0 = time.perf_counter()
    for qid in q_ids:
        _ = refine_mask_pbdc(m_a3[qid], rgb_by_id[qid], p_a3[qid], k_shots=5, cfg=pbdc_wo_i5)
    pbdc_wo_i5_1core_ms = (time.perf_counter() - t0) * 1000.0 / len(q_ids)

    global _FW_RGB, _FW_CFG
    _FW_RGB = rgb_by_id
    _FW_CFG = pbdc_full
    tasks = [(qid, m_a3[qid], p_a3[qid]) for qid in q_ids]
    use_fork = (num_workers > 1) and (sys.platform != "win32") and ("fork" in multiprocessing.get_all_start_methods())
    if use_fork:
        ctx = multiprocessing.get_context("fork")
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=num_workers, mp_context=ctx) as ex:
            _ = list(ex.map(_pbdc_worker, tasks, chunksize=4))
        pbdc_4core_ms = (time.perf_counter() - t0) * 1000.0 / len(q_ids)
    else:
        pbdc_4core_ms = pbdc_1core_ms

    # =========================================================================
    # 3. External Baselines End-to-End Timing & Peak VRAM
    # =========================================================================
    # 3A. SAM ViT-L Encoder + PerSAM-F + Matcher
    _reset_peak()
    sam = load_sam_vit_l(sam_cache_dir, device=run_device)
    sam_params_m = _param_count_m(sam)
    sam_embeds: dict[str, torch.Tensor] = {}

    with torch.inference_mode():
        for rid in sup_ids:
            x = torch.from_numpy(rgb_by_id[rid]).permute(2, 0, 1)[None].to(run_device, dtype=torch.float32)
            x1024 = F.interpolate(x, size=(1024, 1024), mode="bilinear", align_corners=False)
            sam_embeds[rid] = sam.image_encoder(sam.preprocess(x1024))
        for rid in q_ids[:n_warmup]:
            x = torch.from_numpy(rgb_by_id[rid]).permute(2, 0, 1)[None].to(run_device, dtype=torch.float32)
            x1024 = F.interpolate(x, size=(1024, 1024), mode="bilinear", align_corners=False)
            _ = sam.image_encoder(sam.preprocess(x1024))
        _reset_peak()
        _sync()
        t0 = time.perf_counter()
        for rid in q_ids:
            x = torch.from_numpy(rgb_by_id[rid]).permute(2, 0, 1)[None].to(run_device, dtype=torch.float32)
            x1024 = F.interpolate(x, size=(1024, 1024), mode="bilinear", align_corners=False)
            sam_embeds[rid] = sam.image_encoder(sam.preprocess(x1024))
        _sync()
        sam_enc_ms = (time.perf_counter() - t0) * 1000.0 / len(q_ids)
        sam_enc_vram = _peak_mb()

    # PerSAM-F
    persam = PerSAMFRunner(sam, ft_steps=100, lr=0.05)
    _sync()
    t0 = time.perf_counter()
    ps_st = persam.fit_episode(sam_embeds, mask_by_id, sup_ids)
    _sync()
    persam_fit_s = time.perf_counter() - t0
    _sync()
    t0 = time.perf_counter()
    for qid in q_ids:
        _ = persam.infer_query(sam_embeds[qid], ps_st)
    _sync()
    persam_dec_ms = (time.perf_counter() - t0) * 1000.0 / len(q_ids)

    # Matcher (DINOv3-SAT + SAM ViT-L)
    matcher = MatcherDINOv3Runner(sam, num_clusters=8, merge_margin=0.05)
    _sync()
    t0 = time.perf_counter()
    mt_st = matcher.fit_episode(tokens_by_key["deep_64"], mask_by_id, sup_ids)
    _sync()
    matcher_fit_s = time.perf_counter() - t0
    _sync()
    t0 = time.perf_counter()
    for qid in q_ids:
        _ = matcher.infer_query(tokens_by_key["deep_64"][qid], sam_embeds[qid], mt_st)
    _sync()
    matcher_dec_ms = (time.perf_counter() - t0) * 1000.0 / len(q_ids)

    del sam, sam_embeds
    _reset_peak()

    # 3B. DINOv3-SAT + ConvHead FT
    dino_ft = DINOv3KShotFTRunner(steps=120, lr=3e-3, wd=1e-2)
    _sync()
    t0 = time.perf_counter()
    head = dino_ft.fit_episode(tokens_by_key, mask_by_id, sup_ids, ep_seed_offset=501)
    _sync()
    dino_ft_train_s = time.perf_counter() - t0
    head_params_m = _param_count_m(head)
    _sync()
    t0 = time.perf_counter()
    _ = dino_ft.infer_queries(head, tokens_by_key, q_ids)
    _sync()
    dino_ft_dec_ms = (time.perf_counter() - t0) * 1000.0 / len(q_ids)
    del head
    _reset_peak()

    # 3C. U-Net (ResNet50) FT & SegFormer (MiT-B2) FT
    e2e_stats: dict[str, dict[str, float]] = {}
    for arch in ("unet_resnet50", "segformer_mit_b2"):
        _reset_peak()
        runner = EndToEndSegKShotRunner(arch, steps=80, lr=3e-4, wd=1e-2, device=run_device)
        _sync()
        t0 = time.perf_counter()
        mod = runner.fit_episode(rgb_by_id, mask_by_id, sup_ids, ep_seed_offset=501)
        _sync()
        tr_s = time.perf_counter() - t0
        tr_vram = _peak_mb()
        p_m = _param_count_m(mod)
        _sync()
        t0 = time.perf_counter()
        _ = runner.infer_queries(mod, rgb_by_id, q_ids)
        _sync()
        inf_ms = (time.perf_counter() - t0) * 1000.0 / len(q_ids)
        e2e_stats[arch] = {"params_m": p_m, "train_s": tr_s, "infer_ms": inf_ms, "peak_vram_mb": tr_vram}
        del mod
        _reset_peak()

    summary = {
        "hardware": {"gpu": gpu_name, "cpus": cpu_cnt, "n_bench_imgs": len(q_ids), "k_shots": 5},
        "backbone": {
            "dinov3_params_m": dino_params_m,
            "dinov3_single_32_ms": dino_s32_ms,
            "dinov3_single_32_vram_mb": dino_s32_vram,
            "dinov3_multiscale_ms": dino_ms_ms,
            "dinov3_multiscale_vram_mb": dino_ms_vram,
            "dinov3_64_only_ms": dino_s64_ms,
            "sam_params_m": sam_params_m,
            "sam_enc_ms": sam_enc_ms,
            "sam_enc_vram_mb": sam_enc_vram,
        },
        "stepwise_ours_ms": {
            "A0_match_calib_ms": step_ms["A0"],
            "A1_plus_M1_ms": step_ms["A1"],
            "A2_plus_M2_SR_ms": step_ms["A2"],
            "A3_plus_M3A_Aff_ms": step_ms["A3"],
            "aff_graph_only_ms": aff_graph_ms,
            "M1_delta_ms": step_ms["A1"] - step_ms["A0"],
            "M2_delta_ms": step_ms["A2"] - step_ms["A1"],
            "M3A_delta_ms": step_ms["A3"] - step_ms["A2"],
            "M3B_PBDC_1core_ms": pbdc_1core_ms,
            "M3B_PBDC_4core_ms": pbdc_4core_ms,
            "I5_SectorFB_delta_1core_ms": pbdc_1core_ms - pbdc_wo_i5_1core_ms,
            "A3_post_vram_mb": step_vram_mb["A3"],
        },
        "e2e_comparison": {
            "UNet_ResNet50_FT": e2e_stats["unet_resnet50"],
            "SegFormer_MiTB2_FT": e2e_stats["segformer_mit_b2"],
            "DINOv3SAT_ConvHead_FT": {
                "params_m": dino_params_m + head_params_m,
                "train_s": dino_ft_train_s,
                "enc_ms": dino_ms_ms,
                "dec_ms": dino_ft_dec_ms,
                "total_e2e_ms": dino_ms_ms + dino_ft_dec_ms,
                "peak_vram_mb": dino_ms_vram,
            },
            "PerSAM_F_SAM_ViTL": {
                "params_m": sam_params_m,
                "train_s": persam_fit_s,
                "enc_ms": sam_enc_ms,
                "dec_ms": persam_dec_ms,
                "total_e2e_ms": sam_enc_ms + persam_dec_ms,
                "peak_vram_mb": sam_enc_vram,
            },
            "Matcher_DINOv3SAT_SAM_ViTL": {
                "params_m": dino_params_m + sam_params_m,
                "train_s": matcher_fit_s,
                "enc_ms": dino_s64_ms + sam_enc_ms,
                "dec_ms": matcher_dec_ms,
                "total_e2e_ms": dino_s64_ms + sam_enc_ms + matcher_dec_ms,
                "peak_vram_mb": dino_ms_vram + sam_enc_vram,
            },
            "Ours_v31_PBDC_Pure": {
                "params_m": dino_params_m,
                "train_s": 0.0,
                "enc_ms": dino_ms_ms,
                "dec_m1_m3a_ms": step_ms["A3"],
                "pbdc_4core_ms": pbdc_4core_ms,
                "pbdc_1core_ms": pbdc_1core_ms,
                "total_e2e_4core_ms": dino_ms_ms + step_ms["A3"] + pbdc_4core_ms,
                "total_e2e_1core_ms": dino_ms_ms + step_ms["A3"] + pbdc_1core_ms,
                "peak_vram_mb": dino_ms_vram,
            },
        },
    }

    write_json(output_dir / "efficiency_benchmark_summary.json", summary)
    report = format_efficiency_report(summary)
    (output_dir / "efficiency_benchmark_report.txt").write_text(report, encoding="utf-8")
    print("\n" + report, flush=True)
    return summary


def format_efficiency_report(s: dict[str, Any]) -> str:
    hw = s["hardware"]
    bb = s["backbone"]
    st = s["stepwise_ours_ms"]
    e2e = s["e2e_comparison"]
    lines = [
        "=== EFFICIENCY & PER-MODULE OVERHEAD BENCHMARK (PV663, 512x512, K=5) ===",
        f"Hardware: GPU={hw['gpu']} | CPUs={hw['cpus']} | Benchmarked Images={hw['n_bench_imgs']}",
        "",
        "--- TABLE A: Per-Module Stepwise Inference Cost (Ours v3.1-PBDC-Pure) ---",
        f"  Backbone DINOv3-SAT (512px single-scale, A0)    : {bb['dinov3_single_32_ms']:7.2f} ms/img | Peak VRAM={bb['dinov3_single_32_vram_mb']:.0f} MB",
        f"  Backbone DINOv3-SAT (512+1024 multi-scale, M1+) : {bb['dinov3_multiscale_ms']:7.2f} ms/img | Peak VRAM={bb['dinov3_multiscale_vram_mb']:.0f} MB",
        f"  A0  (32x32 Matching + Calib)                    : {st['A0_match_calib_ms']:7.2f} ms/img",
        f"  A1  (+ M1 Multi-Scale + Mid + Zero-Leak Calib)  : {st['A1_plus_M1_ms']:7.2f} ms/img (delta = {st['M1_delta_ms']:+.2f} ms)",
        f"  A2  (+ M2 Gated Self-Rescue)                    : {st['A2_plus_M2_SR_ms']:7.2f} ms/img (delta = {st['M2_delta_ms']:+.2f} ms)",
        f"  A3  (+ M3A Equal-Weight DINO Affinity, 2 steps) : {st['A3_plus_M3A_Aff_ms']:7.2f} ms/img (delta = {st['M3A_delta_ms']:+.2f} ms, graph={st['aff_graph_only_ms']:.2f} ms)",
        f"  A4  (+ M3B Pure PBDC, CPU 4-core / 1-core)      : {st['M3B_PBDC_4core_ms']:7.2f} / {st['M3B_PBDC_1core_ms']:.2f} ms/img (extra GPU VRAM = 0 MB)",
        f"  I5  (8-Sector Topology Fallback delta, 1-core)  : {st['I5_SectorFB_delta_1core_ms']:+7.2f} ms/img (extra GPU VRAM = 0 MB)",
        "",
        "--- TABLE B: Full End-to-End Comparison (Including Backbone Encoding, K=5) ---",
        f"  UNet_ResNet50_FT          : Params={e2e['UNet_ResNet50_FT']['params_m']:5.1f}M | Train={e2e['UNet_ResNet50_FT']['train_s']:5.1f}s/ep | E2E Infer={e2e['UNet_ResNet50_FT']['infer_ms']:6.1f} ms/img | VRAM={e2e['UNet_ResNet50_FT']['peak_vram_mb']:5.0f} MB",
        f"  SegFormer_MiTB2_FT        : Params={e2e['SegFormer_MiTB2_FT']['params_m']:5.1f}M | Train={e2e['SegFormer_MiTB2_FT']['train_s']:5.1f}s/ep | E2E Infer={e2e['SegFormer_MiTB2_FT']['infer_ms']:6.1f} ms/img | VRAM={e2e['SegFormer_MiTB2_FT']['peak_vram_mb']:5.0f} MB",
        f"  DINOv3SAT_ConvHead_FT     : Params={e2e['DINOv3SAT_ConvHead_FT']['params_m']:5.1f}M | Train={e2e['DINOv3SAT_ConvHead_FT']['train_s']:5.1f}s/ep | E2E Infer={e2e['DINOv3SAT_ConvHead_FT']['total_e2e_ms']:6.1f} ms/img (enc={e2e['DINOv3SAT_ConvHead_FT']['enc_ms']:.1f} + dec={e2e['DINOv3SAT_ConvHead_FT']['dec_ms']:.1f}) | VRAM={e2e['DINOv3SAT_ConvHead_FT']['peak_vram_mb']:5.0f} MB",
        f"  PerSAM_F_SAM_ViTL         : Params={e2e['PerSAM_F_SAM_ViTL']['params_m']:5.1f}M | Adapt={e2e['PerSAM_F_SAM_ViTL']['train_s']:5.1f}s/ep | E2E Infer={e2e['PerSAM_F_SAM_ViTL']['total_e2e_ms']:6.1f} ms/img (enc={e2e['PerSAM_F_SAM_ViTL']['enc_ms']:.1f} + dec={e2e['PerSAM_F_SAM_ViTL']['dec_ms']:.1f}) | VRAM={e2e['PerSAM_F_SAM_ViTL']['peak_vram_mb']:5.0f} MB",
        f"  Matcher_DINOv3SAT_SAM_ViTL: Params={e2e['Matcher_DINOv3SAT_SAM_ViTL']['params_m']:5.1f}M | Adapt={e2e['Matcher_DINOv3SAT_SAM_ViTL']['train_s']:5.1f}s/ep | E2E Infer={e2e['Matcher_DINOv3SAT_SAM_ViTL']['total_e2e_ms']:6.1f} ms/img (enc={e2e['Matcher_DINOv3SAT_SAM_ViTL']['enc_ms']:.1f} + dec={e2e['Matcher_DINOv3SAT_SAM_ViTL']['dec_ms']:.1f}) | VRAM~={e2e['Matcher_DINOv3SAT_SAM_ViTL']['peak_vram_mb']:5.0f} MB",
        f"  Ours_v31_PBDC_Pure        : Params={e2e['Ours_v31_PBDC_Pure']['params_m']:5.1f}M | Adapt=  0.0s/ep | E2E Infer={e2e['Ours_v31_PBDC_Pure']['total_e2e_4core_ms']:6.1f} ms/img (enc={e2e['Ours_v31_PBDC_Pure']['enc_ms']:.1f} + M1-3A={e2e['Ours_v31_PBDC_Pure']['dec_m1_m3a_ms']:.1f} + PBDC_4c={e2e['Ours_v31_PBDC_Pure']['pbdc_4core_ms']:.1f}) | VRAM={e2e['Ours_v31_PBDC_Pure']['peak_vram_mb']:5.0f} MB",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run per-module & end-to-end efficiency benchmark on PV663.")
    parser.add_argument("--split-json", type=Path, default=REPO_ROOT / "configs" / "pv663_split_lock.json")
    parser.add_argument("--episodes-json", type=Path, default=REPO_ROOT / "configs" / "pv663_episodes_lock.json")
    parser.add_argument("--source-dir", type=Path, default=Path("/tmp/dinov3-source"))
    parser.add_argument("--sam-cache-dir", type=Path, default=Path("/tmp/sam_weights"))
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "efficiency_benchmark")
    parser.add_argument("--n-bench-imgs", type=int, default=50)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()
    run_efficiency_benchmark(
        split_json=args.split_json,
        episodes_json=args.episodes_json,
        source_dir=args.source_dir,
        sam_cache_dir=args.sam_cache_dir,
        output_dir=args.output_dir,
        n_bench_imgs=args.n_bench_imgs,
        device=args.device,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
