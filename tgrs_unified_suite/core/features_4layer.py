from __future__ import annotations

import importlib
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

from pvfs.dinov3_backbone import SAT_MEAN, SAT_STD, prepare_dinov3_source, resolve_dinov3_weights
from tgrs_unified_suite.core.dataset_audit import load_mask_binary_512, load_rgb_native_1024_and_512

DEEP_LAYERS_4 = (20, 21, 22, 23)
MID_LAYERS_4 = (12, 13, 14, 15)
ALL_64_LAYERS = (12, 13, 14, 15, 20, 21, 22, 23)


def feat_file_path(feat_dir: Path, image_id: str) -> Path:
    return feat_dir / f"{Path(image_id).stem}.pt"


def _l2_mean_layers(layer_tensors: list[torch.Tensor]) -> torch.Tensor:
    """Average multi-layer [1, C, H, W] outputs and L2-normalize across channel dim -> [C, H, W]."""
    stacked = torch.stack([t[0].float() for t in layer_tensors], dim=0)
    return F.normalize(stacked.mean(dim=0), dim=0)


@torch.inference_mode()
def extract_dinov3_4layer_to_dir(
    records: list[dict[str, Any]],
    *,
    subset_root: Path,
    feat_dir: Path,
    source_dir: Path,
    weights_path: Path | None = None,
    device: str = "cuda",
    also_save_single_layer: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    """Unified 4-layer mean + L2-norm DINOv3-SAT ViT-L/16 extractor with native 1024px preservation.

    - deep_32: 512x512 input, mean(blocks 20..23) + L2 norm  [1024, 32, 32] fp16
    - mid_64 : native 1024x1024 input (no 1024->512->1024), mean(blocks 12..15) + L2 norm [1024, 64, 64] fp16
    - deep_64: native 1024x1024 input, mean(blocks 20..23) + L2 norm [1024, 64, 64] fp16
    - Optional single-layer keys (`deep_32_s1` [23], `mid_64_s1` [15], `deep_64_s1` [23]) saved
      in the exact same forward pass for Table 2 `I0: w/o MultiLayer_Avg` ablation at zero extra cost.
    """
    feat_dir.mkdir(parents=True, exist_ok=True)
    rgb_512_by_id: dict[str, np.ndarray] = {}
    mask_512_by_id: dict[str, np.ndarray] = {}
    missing_recs: list[dict[str, Any]] = []

    for row in records:
        rid = row["id"]
        img_path = subset_root / row["image_rel"]
        lbl_path = subset_root / row["label_rel"]
        _, rgb_512 = load_rgb_native_1024_and_512(img_path)
        m512, _, _ = load_mask_binary_512(lbl_path)
        rgb_512_by_id[rid] = rgb_512
        mask_512_by_id[rid] = m512

        fpath = feat_file_path(feat_dir, rid)
        if fpath.is_file():
            if also_save_single_layer:
                d = torch.load(fpath, map_location="cpu", weights_only=False)
                if "deep_64_s1" not in d:
                    missing_recs.append(row)
        else:
            missing_recs.append(row)

    timing_stats: dict[str, Any] = {
        "n_total": len(records),
        "n_extracted": len(missing_recs),
        "mean_32_ms": 0.0,
        "mean_64_ms": 0.0,
        "mean_multiscale_ms": 0.0,
        "peak_vram_mb": 0.0,
    }
    if not missing_recs:
        print(f"[4-Layer DINOv3 Cache] All {len(records)} files already cached in {feat_dir}", flush=True)
        return rgb_512_by_id, mask_512_by_id, timing_stats

    weights = resolve_dinov3_weights(weights_path)
    source = prepare_dinov3_source(source_dir)
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    backbones = importlib.import_module("dinov3.hub.backbones")

    run_device = device if (device == "cuda" and torch.cuda.is_available()) else "cpu"
    model = backbones.dinov3_vitl16(pretrained=True, weights=str(weights.resolve()))
    model.to(run_device).eval().requires_grad_(False)

    mean_t = torch.tensor(SAT_MEAN, device=run_device, dtype=torch.float32)[None, :, None, None]
    std_t = torch.tensor(SAT_STD, device=run_device, dtype=torch.float32)[None, :, None, None]

    if run_device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    t_32_acc = 0.0
    t_64_acc = 0.0
    t_start = time.perf_counter()

    for idx, row in enumerate(missing_recs, 1):
        rid = row["id"]
        rgb_1024, rgb_512 = load_rgb_native_1024_and_512(subset_root / row["image_rel"])

        x512 = (
            torch.from_numpy(np.transpose(rgb_512, (2, 0, 1)).copy())[None].to(run_device, dtype=torch.float32)
            / 255.0
            - mean_t
        ) / std_t
        x1024 = (
            torch.from_numpy(np.transpose(rgb_1024, (2, 0, 1)).copy())[None].to(run_device, dtype=torch.float32)
            / 255.0
            - mean_t
        ) / std_t

        if run_device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(run_device == "cuda")):
            outs_32 = model.get_intermediate_layers(x512, n=list(DEEP_LAYERS_4), reshape=True, norm=True)
        d32 = _l2_mean_layers(outs_32)
        if run_device == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(run_device == "cuda")):
            outs_64 = model.get_intermediate_layers(x1024, n=list(ALL_64_LAYERS), reshape=True, norm=True)
        m64 = _l2_mean_layers(outs_64[:4])
        d64 = _l2_mean_layers(outs_64[4:])
        if run_device == "cuda":
            torch.cuda.synchronize()
        t2 = time.perf_counter()

        if idx > 2:  # skip 2 warmup steps for clean timing
            t_32_acc += (t1 - t0) * 1000.0
            t_64_acc += (t2 - t1) * 1000.0

        payload: dict[str, torch.Tensor] = {
            "deep_32": d32.half().cpu(),
            "mid_64": m64.half().cpu(),
            "deep_64": d64.half().cpu(),
        }
        if also_save_single_layer:
            payload["deep_32_s1"] = F.normalize(outs_32[-1][0].float(), dim=0).half().cpu()
            payload["mid_64_s1"] = F.normalize(outs_64[3][0].float(), dim=0).half().cpu()
            payload["deep_64_s1"] = F.normalize(outs_64[-1][0].float(), dim=0).half().cpu()

        tmp = feat_file_path(feat_dir, rid).with_suffix(".tmp.pt")
        torch.save(payload, tmp)
        tmp.replace(feat_file_path(feat_dir, rid))

        if idx % 100 == 0 or idx == len(missing_recs):
            el = (time.perf_counter() - t_start) / 60.0
            print(f"[4-Layer DINOv3 Extract] {idx}/{len(missing_recs)} ({el:.1f}m)", flush=True)

    n_timed = max(1, len(missing_recs) - 2)
    timing_stats["mean_32_ms"] = float(t_32_acc / n_timed)
    timing_stats["mean_64_ms"] = float(t_64_acc / n_timed)
    timing_stats["mean_multiscale_ms"] = float((t_32_acc + t_64_acc) / n_timed)
    if run_device == "cuda":
        timing_stats["peak_vram_mb"] = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return rgb_512_by_id, mask_512_by_id, timing_stats
