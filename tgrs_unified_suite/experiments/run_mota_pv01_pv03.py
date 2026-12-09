"""ModelScope (Mota) 24GB GPU unified runner for CorePV-Final on PV01_Rooftop, PV03_Rooftop, and PV03_Ground.

Strictly uses the clean TGRS geographic-site-disjoint split locks (excluding mixed PV03_All):
  - PV01_Rooftop (0.1 m UAV, 515 queries / 25 sites, 127 support pool)
  - PV03_Rooftop (0.3 m Aerial Rooftop, 195 queries / 32 sites, 41 support pool)
  - PV03_Ground  (0.3 m Aerial Ground, 1684 queries / 110 sites, 388 support pool)

Evaluates Macro Stage Progression (B0_Naive_Proto -> B1_M1_Only -> B2_M1_M2 -> B3_CorePV_Final [Standard GF])
across K in {1, 3, 5} x 5 locked episodes, renders good/bad qualitative progression visuals, and packs a
lightweight results tarball excluding heavy .pt feature caches.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
import zipfile
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pvfs.dinov3_backbone import EXPECTED_WEIGHT_SHA_PREFIX, prepare_dinov3_source
from pvfs.io import read_json, sha256_file, write_json
from tgrs_unified_suite.core import corepv_final as final
from tgrs_unified_suite.core.dataset_audit import TIER_SPECS, load_mask_binary_512, load_rgb_native_1024_and_512
from tgrs_unified_suite.core.features_4layer import extract_dinov3_4layer_to_dir, feat_file_path
from tgrs_unified_suite.core.metrics_unified import aggregate_episodes_unified, evaluate_episode_unified
from tgrs_unified_suite.experiments import run_corepv_final as runner
from tgrs_unified_suite.experiments import run_pv08_full_ablation as ab

LOCK_DIR = ROOT / "tgrs_unified_suite" / "outputs" / "step1_audit"
TIER_LOCKS: dict[str, Path] = {
    "PV01_Rooftop": LOCK_DIR / "pv01_rooftop_split_lock.json",
    "PV03_Rooftop": LOCK_DIR / "pv03_rooftop_split_lock.json",
    "PV03_Ground": LOCK_DIR / "pv03_ground_split_lock.json",
}
DEFAULT_TIERS = ("PV01_Rooftop", "PV03_Rooftop", "PV03_Ground")
SHOTS = (1, 3, 5)
ZENODO_URLS = {
    "PV01": "https://zenodo.org/records/5171712/files/PV01.rar?download=1",
    "PV03": "https://zenodo.org/records/5171712/files/PV03.rar?download=1",
}


def find_weights(explicit: Path | None) -> Path | None:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    env_w = os.environ.get("DINOV3_WEIGHTS")
    if env_w:
        candidates.append(Path(env_w))
    for p in (
        Path("/mnt/workspace/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth"),
        Path("/mnt/workspace/pv_v2_mota/weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth"),
        Path("/mnt/workspace/weights/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth"),
        Path("/kaggle/input/pv-dinov3sat-encoder-checkpoints/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth"),
        Path("/kaggle/input/datasets/zh0416/pv-dinov3sat-encoder-checkpoints/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth"),
    ):
        candidates.append(p)
    for c in candidates:
        if c.is_file():
            return c
    # Scan /mnt/workspace lightly (depth 3)
    ws = Path("/mnt/workspace")
    if ws.is_dir():
        for p in ws.rglob("dinov3_vitl16_pretrain_sat493m*.pth"):
            if p.is_file():
                return p
    return None


def find_dinov3_source(explicit: Path | None) -> Path:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    for p in (
        Path("/mnt/workspace/dinov3"),
        Path("/mnt/workspace/pv_v2_mota/dinov3"),
        ROOT / "dinov3",
        Path("/tmp/dinov3_src"),
    ):
        if (p / "dinov3" / "hub" / "backbones.py").is_file():
            return p
    target = explicit or Path("/mnt/workspace/dinov3")
    return prepare_dinov3_source(target)


def _extract_archive(archive_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    name = archive_path.name.lower()
    if name.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(dest_dir)
        return
    if name.endswith(".rar"):
        for cmd in (
            ["unrar", "x", "-o+", str(archive_path), str(dest_dir) + "/"],
            ["unar", "-f", "-o", str(dest_dir), str(archive_path)],
            ["7z", "x", "-y", f"-o{dest_dir}", str(archive_path)],
            ["bsdtar", "-xf", str(archive_path), "-C", str(dest_dir)],
        ):
            if shutil.which(cmd[0]):
                subprocess.run(cmd, check=True)
                return
        try:
            from unrar.cffi import rarfile as cffi_rarfile  # type: ignore
            with cffi_rarfile.RarFile(str(archive_path)) as rf:
                rf.extractall(str(dest_dir))
            return
        except Exception:
            pass
        raise RuntimeError(
            f"Cannot extract {archive_path.name}: no unrar/unar/7z/bsdtar/unrar-cffi found. "
            "Install pure-wheel extractor via: python -m pip install unrar-cffi, "
            "or download the .zip version via Kaggle (--download-data kaggle)."
        )
    raise ValueError(f"Unsupported archive format: {archive_path}")


def ensure_essd_data(essd_root: Path, tiers: tuple[str, ...], download_source: str) -> Path:
    needed_subsets = sorted({TIER_SPECS[t]["subset"] for t in tiers})
    missing_subsets = [s for s in needed_subsets if not (essd_root / s).is_dir()]
    if not missing_subsets:
        return essd_root

    if download_source == "none":
        raise FileNotFoundError(
            f"Missing ESSD subsets {missing_subsets} under {essd_root}. "
            "Pass --essd-root <dir> or --download-data zenodo|kaggle."
        )

    essd_root.mkdir(parents=True, exist_ok=True)
    if download_source == "zenodo":
        for sub in missing_subsets:
            rar_path = essd_root / f"{sub}.rar"
            if not rar_path.is_file():
                url = ZENODO_URLS[sub]
                print(f"[Download/Zenodo] Fetching {sub} -> {rar_path} ...", flush=True)
                if shutil.which("curl"):
                    subprocess.run(["curl", "-L", "-C", "-", "-o", str(rar_path), url], check=True)
                else:
                    urllib.request.urlretrieve(url, rar_path)
            print(f"[Extract] Unpacking {rar_path.name} into {essd_root} ...", flush=True)
            _extract_archive(rar_path, essd_root)
    elif download_source == "kaggle":
        print(f"[Download/Kaggle] Fetching louisdelignac/pv-segmentation-from-satellite-and-aerial-imagery -> {essd_root}", flush=True)
        subprocess.run(
            [
                sys.executable, "-m", "kaggle", "datasets", "download",
                "-d", "louisdelignac/pv-segmentation-from-satellite-and-aerial-imagery",
                "-p", str(essd_root), "--unzip",
            ],
            check=True,
        )
    else:
        raise ValueError(f"Unknown --download-data: {download_source}")

    still_missing = [s for s in needed_subsets if not (essd_root / s).is_dir()]
    if still_missing:
        raise FileNotFoundError(f"After download, subsets {still_missing} still missing under {essd_root}")
    return essd_root


def load_tier_lock(tier: str) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]], dict[int, list[dict[str, Any]]]]:
    lock_path = TIER_LOCKS[tier]
    data = read_json(lock_path)
    records = list(data["records"])
    by_id = {r["id"]: r for r in records}
    episodes_by_k: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ep in data["episodes"]:
        episodes_by_k[int(ep["k"])].append(ep)
    for k in episodes_by_k:
        episodes_by_k[k].sort(key=lambda x: int(x["episode"]))
    return data, records, by_id, dict(episodes_by_k)


def _stage_methods(final_only: bool) -> dict[str, Any]:
    base = final.LOCKED_CONFIG
    if final_only:
        return {"B3_CorePV_Final": base}
    b0_spec = ab.AblationSpec(
        "B0_Naive_Proto", "macro",
        feature_mode="last_layer", omega=1.0, enable_m2=False, enable_m3=False,
        match_mode="mean_proto", shot_agg="mean",
    )
    return {
        "B0_Naive_Proto": b0_spec,
        "B1_M1_Only": replace(base, enable_m2=False, refiner="none", m3_mode="bilinear"),
        "B2_M1_M2": replace(base, refiner="none", m3_mode="bilinear"),
        "B3_CorePV_Final": base,
    }


def _eval_tier(
    tier: str,
    essd_root: Path,
    feat_root: Path,
    out_dir: Path,
    weights_path: Path,
    source_dir: Path,
    device: str,
    final_only: bool,
    max_queries: int | None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    lock_data, all_records, by_id, episodes_by_k = load_tier_lock(tier)
    subset = lock_data["subset"]
    subset_root = essd_root / subset

    query_records = [r for r in all_records if r["partition"] == "query_set"]
    if max_queries is not None and max_queries < len(query_records):
        query_records = query_records[:max_queries]

    used_sup_ids = sorted({sid for k in SHOTS for ep in episodes_by_k[k] for sid in ep["support_ids"]})
    active_records = [by_id[sid] for sid in used_sup_ids] + query_records

    print(
        f"\n================ [{tier}] subset={subset} | sup_used={len(used_sup_ids)} | "
        f"queries={len(query_records)} | sites={lock_data['query_sites']} ================",
        flush=True,
    )

    # 1. Extract / reuse 4-layer DINOv3-SAT features (resumable per image)
    feat_dir = feat_root / tier.lower()
    rgb_512, mask_512, feat_timing = extract_dinov3_4layer_to_dir(
        active_records,
        subset_root=subset_root,
        feat_dir=feat_dir,
        source_dir=source_dir,
        weights_path=weights_path,
        device=device,
        also_save_single_layer=not final_only,
    )
    print(f"[{tier}] Feature cache ready: {feat_timing}", flush=True)

    # Load native-resolution support masks (for accurate area pooling in M1)
    native_sup_masks: dict[str, np.ndarray] = {}
    for sid in used_sup_ids:
        lbl_path = subset_root / by_id[sid]["label_rel"]
        arr = np.asarray(ab.Image.open(lbl_path)) if hasattr(ab, "Image") else None
        if arr is None:
            from PIL import Image
            arr = np.asarray(Image.open(lbl_path))
        if arr.ndim == 3:
            arr = arr[..., 0]
        native_sup_masks[sid] = (arr > 0).astype(np.uint8)

    # Pre-load query metadata (with binary GT mask) for unified site-macro evaluation
    query_meta = [
        {
            "id": r["id"],
            "site": r["site"],
            "scene_type": r["scene_type"],
            "target_fraction": float(r["target_fraction"]),
            "mask": mask_512[r["id"]],
        }
        for r in query_records
    ]

    # Pre-load feature tensors into RAM once per tier (32GB RAM easily holds ~2k images' ~10MB/img? Wait:
    # 2072 images * ~10 MB = ~20 GB; to stay completely safe within 32GB RAM, load via mmap on demand!)
    feat_paths = {r["id"]: feat_file_path(feat_dir, r["id"]) for r in active_records}

    def get_feat(rid: str) -> dict[str, torch.Tensor]:
        return runner.load_features(feat_paths[rid])

    methods = _stage_methods(final_only=final_only)
    tier_results: dict[str, dict[str, Any]] = {}
    vis_cache: dict[str, dict[str, np.ndarray]] = defaultdict(dict)

    for mname, mcfg in methods.items():
        tier_results[mname] = {}
        for k in SHOTS:
            ep_evals = []
            lat_ms = []
            for ep_idx, ep in enumerate(episodes_by_k[k]):
                sids = ep["support_ids"]
                sup_items = [{"features": get_feat(sid), "mask": native_sup_masks[sid]} for sid in sids]

                preds: dict[str, np.ndarray] = {}
                t_ep = time.perf_counter()
                if isinstance(mcfg, ab.AblationSpec):
                    cfg_b0 = replace(final.LOCKED_CONFIG, feature_mode=mcfg.feature_mode)
                    dev = torch.device(device)
                    sup_pairs = [final.encode_features(item["features"], cfg_b0, dev) for item in sup_items]
                    banks = final._prepare_supports(sup_pairs, [item["mask"] for item in sup_items])
                    calib = ab._fit_calibration_spec(banks, mcfg)
                    for qrow in query_records:
                        qid = qrow["id"]
                        q_pair = final.encode_features(get_feat(qid), cfg_b0, dev)
                        s_sem = ab._semantic_score_spec(q_pair, banks, mcfg)
                        p_sem = calib.probability(s_sem)
                        p512 = torch.nn.functional.interpolate(
                            p_sem.reshape(1, 1, final.FINE_GRID, final.FINE_GRID),
                            size=(final.IMAGE_SIZE, final.IMAGE_SIZE),
                            mode="bilinear",
                            align_corners=False,
                        )[0, 0]
                        preds[qid] = (p512 >= 0.5).cpu().numpy()
                else:
                    pipe = final.CorePVFinalPipeline(mcfg, device=device)
                    pipe.fit_support(sup_items)
                    for qrow in query_records:
                        qid = qrow["id"]
                        out = pipe.predict_query({"features": get_feat(qid), "rgb_512": rgb_512[qid]})
                        preds[qid] = out["mask"]
                        if k == 5 and ep_idx == 0 and mname == "B3_CorePV_Final":
                            vis_cache[qid] = {
                                "B1_M1_Only": out["prob_m1"] >= 0.5,
                                "B2_M1_M2": out["prob_m2"] >= 0.5,
                                "B3_CorePV_Final": out["mask"],
                            }

                if device == "cuda" and torch.cuda.is_available():
                    torch.cuda.synchronize()
                ms_per_img = (time.perf_counter() - t_ep) * 1000.0 / max(1, len(query_records))
                lat_ms.append(ms_per_img)

                ep_eval = evaluate_episode_unified(query_meta, preds, preds)
                ep_evals.append(ep_eval)

            agg = aggregate_episodes_unified(ep_evals, expected_episodes=len(ep_evals))
            macro = agg["macro"]
            ep_dices = [float(np.mean([v["dice"] for v in ep["sites"].values()])) for ep in ep_evals]
            dice_std = float(np.std(ep_dices))
            tier_results[mname][str(k)] = {
                "macro": {
                    "dice": float(macro["dice"]),
                    "dice_std": dice_std,
                    "iou": float(macro["iou"]),
                    "bf1_1px": float(macro["bf1_1px"]),
                    "boundary_f1": float(macro["boundary_f1"]),
                    "precision": float(macro["precision"]),
                    "recall": float(macro["recall"]),
                    "small_recall": float(macro["small_recall"]),
                },
                "scenes": agg.get("scenes", {}),
                "ms_per_image": float(np.mean(lat_ms)),
            }
            print(
                f"  [{tier}] {mname:16s} K={k} | "
                f"Dice={macro['dice']:.4f} (±{dice_std:.4f}) | "
                f"IoU={macro['iou']:.4f} | BF1@1={macro['bf1_1px']:.4f} | "
                f"BF1@2={macro['boundary_f1']:.4f} | Sm<5R={macro['small_recall']:.4f} | "
                f"{np.mean(lat_ms):.2f} ms/img",
                flush=True,
            )

    # Render 4 good + 3 bad K=5 progression visuals (captured directly from B3_CorePV_Final at zero extra cost)
    vis_dir = out_dir / "visuals" / tier.lower()
    vis_dir.mkdir(parents=True, exist_ok=True)
    saved_visuals: list[dict[str, Any]] = []
    if vis_cache:
        scored = []
        for qrow in query_records:
            qid = qrow["id"]
            if not {"B1_M1_Only", "B2_M1_M2", "B3_CorePV_Final"} <= vis_cache[qid].keys():
                continue
            gt = np.asarray(mask_512[qid]) > 0
            m1, m2, m3 = vis_cache[qid]["B1_M1_Only"], vis_cache[qid]["B2_M1_M2"], vis_cache[qid]["B3_CorePV_Final"]
            d1, d2, d3 = ab._dice_val(gt, m1), ab._dice_val(gt, m2), ab._dice_val(gt, m3)
            tp = int((gt & m3).sum())
            fp = int((~gt & m3).sum())
            fn = int((gt & ~m3).sum())
            scored.append({
                "id": qid,
                "scene": qrow["scene_type"],
                "tf": float(qrow["target_fraction"]),
                "d1": d1, "d2": d2, "d3": d3,
                "prec": tp / max(tp + fp, 1),
                "rec": tp / max(tp + fn, 1),
            })

        chosen: list[tuple[str, dict[str, Any]]] = []
        seen: set[str] = set()

        def pick(pool: list[dict[str, Any]], tag: str) -> None:
            for item in pool:
                if item["id"] not in seen:
                    seen.add(item["id"])
                    chosen.append((tag, item))
                    return

        pick(sorted([x for x in scored if x["d3"] > x["d2"] > x["d1"] and x["d3"] >= 0.80], key=lambda x: x["d3"] - x["d1"], reverse=True), "good_rescue")
        pick(sorted([x for x in scored if x["tf"] < 0.05 and x["d3"] >= 0.75], key=lambda x: x["d3"], reverse=True), "good_small")
        pick(sorted([x for x in scored if x["tf"] >= 0.10], key=lambda x: x["d3"], reverse=True), "good_high")
        pick(sorted([x for x in scored if x["d3"] >= 0.80], key=lambda x: x["d3"] - x["d2"], reverse=True), "good_gf_boost")
        pick(sorted([x for x in scored if x["d3"] < 0.70 and x["prec"] < x["rec"]], key=lambda x: x["prec"]), "bad_fp")
        pick(sorted([x for x in scored if x["d3"] < x["d1"]], key=lambda x: x["d3"] - x["d1"]), "bad_drift")
        pick(sorted(scored, key=lambda x: x["d3"]), "bad_worst")

        for tag, item in chosen:
            qid = item["id"]
            png_path = vis_dir / f"K5_{tag}_{qid}.png"
            ab.render_progression_visual(png_path, qid, rgb_512[qid], mask_512[qid], vis_cache[qid])
            saved_visuals.append({"tag": tag, "file": str(png_path.relative_to(out_dir)), **item})

    elapsed = time.perf_counter() - t0
    tier_payload = {
        "tier": tier,
        "subset": subset,
        "resolution_m": lock_data["resolution_m"],
        "n_queries": len(query_records),
        "n_query_sites": lock_data["query_sites"],
        "feature_timing": feat_timing,
        "elapsed_sec": elapsed,
        "results": tier_results,
        "visuals": saved_visuals,
    }
    write_json(out_dir / f"{tier.lower()}_results.json", tier_payload)
    print(f"[{tier}] Done in {elapsed / 60.0:.2f} min.", flush=True)
    return tier_payload


def write_markdown_report(out_dir: Path, all_tiers: dict[str, dict[str, Any]]) -> Path:
    lines = [
        "# CorePV-Final (Standard GF) 跨分辨率全量评测报告（PV01 + PV03）",
        "",
        f"- **设备**：`{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}`",
        "- **配置**：锁定 `CorePVFinalConfig`（`m3_mode='gf'`, `omega=0.75`, `q_b=0.95`, `lambda_pos=0.40`, `gf_radius=8`，无 PBDC）",
        "- **划分协议**：严格地理站点隔离（TGRS 统一划分锁，不含混合 `PV03_All`）",
        "",
    ]
    for tier, payload in all_tiers.items():
        lines.append(f"## {tier} (`{payload['resolution_m']} m`, `{payload['n_queries']}` queries / `{payload['n_query_sites']}` sites)")
        lines.append("")
        lines.append("| K | Stage | Dice (std) | IoU | BF1@1 | BF1@2 | Prec | Rec | Sm<5R | ms/img |")
        lines.append("| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        res = payload["results"]
        for k in SHOTS:
            for mname, kdict in res.items():
                row = kdict[str(k)]
                m = row["macro"]
                lines.append(
                    f"| {k} | `{mname}` | `{m['dice']:.4f} ({m['dice_std']:.4f})` | "
                    f"`{m['iou']:.4f}` | `{m['bf1_1px']:.4f}` | "
                    f"`{m['boundary_f1']:.4f}` | `{m['precision']:.4f}` | "
                    f"`{m['recall']:.4f}` | `{m['small_recall']:.4f}` | `{row['ms_per_image']:.2f}` |"
                )
        lines.append("")
        # Per-scene summary for B3_CorePV_Final at K=5
        b3 = res.get("B3_CorePV_Final", {}).get("5", {})
        scenes = b3.get("scenes", {})
        if len(scenes) > 1:
            lines.append(f"### {tier} 分场景结果（`B3_CorePV_Final`, K=5）")
            lines.append("")
            lines.append("| Scene | Dice | IoU | BF1@2 | Prec | Rec |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
            for sc_name, sc_m in sorted(scenes.items()):
                lines.append(
                    f"| `{sc_name}` | `{sc_m['dice']:.4f}` | `{sc_m['iou']:.4f}` | "
                    f"`{sc_m['boundary_f1']:.4f}` | `{sc_m['precision']:.4f}` | `{sc_m['recall']:.4f}` |"
                )
            lines.append("")

    report_path = out_dir / "pv01_pv03_corepv_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def pack_downloadable_results(out_dir: Path) -> Path:
    tar_path = out_dir / "pv01_pv03_results_to_download.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        for p in sorted(out_dir.rglob("*")):
            if not p.is_file():
                continue
            if p == tar_path or p.suffix == ".pt":
                continue
            if "features" in p.relative_to(out_dir).parts:
                continue
            tf.add(p, arcname=str(p.relative_to(out_dir)))
    size_mb = tar_path.stat().st_size / (1024 * 1024)
    print(f"[Pack] Created downloadable results archive: {tar_path} ({size_mb:.2f} MB)", flush=True)
    return tar_path


def main() -> None:
    parser = argparse.ArgumentParser(description="ModelScope 24GB GPU runner for CorePV-Final on PV01 & PV03.")
    parser.add_argument("--tiers", nargs="+", default=list(DEFAULT_TIERS), choices=list(TIER_LOCKS.keys()))
    parser.add_argument("--essd-root", type=Path, default=Path("/mnt/workspace/essd_pv"))
    parser.add_argument("--download-data", choices=("none", "zenodo", "kaggle"), default="none")
    parser.add_argument("--weights", type=Path, default=None)
    parser.add_argument("--source-dir", type=Path, default=None)
    parser.add_argument("--feat-root", type=Path, default=Path("/mnt/workspace/corepv_mota_out/features"))
    parser.add_argument("--out-dir", type=Path, default=Path("/mnt/workspace/corepv_mota_out/results"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--with-ablation", action="store_true", help="Also evaluate B0/B1/B2 macro ablation (default: B3_CorePV_Final only).")
    parser.add_argument("--max-queries", type=int, default=None, help="Optional cap for smoke testing.")
    parser.add_argument("--check-only", action="store_true", help="Verify environment, weights, locks, and data only.")
    args = parser.parse_args()
    final_only = not args.with_ablation

    device = args.device if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"
    print(f"=== CorePV-Final ModelScope Runner ===", flush=True)
    print(f"Python: {sys.version.split()[0]} | PyTorch: {torch.__version__} | Device: {device}", flush=True)
    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        print(f"GPU: {props.name} ({props.total_memory / 1024**3:.1f} GB VRAM)", flush=True)

    for tier in args.tiers:
        if not TIER_LOCKS[tier].is_file():
            raise FileNotFoundError(f"Missing split lock for {tier}: {TIER_LOCKS[tier]}")
        print(f"[Lock OK] {tier}: {TIER_LOCKS[tier].name}", flush=True)

    weights = find_weights(args.weights)
    if weights is None:
        raise FileNotFoundError(
            "DINOv3-SAT weights (dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth) not found! "
            "Place it under /mnt/workspace/ or pass --weights <path>."
        )
    w_sha = sha256_file(weights)
    if not w_sha.startswith(EXPECTED_WEIGHT_SHA_PREFIX):
        raise ValueError(f"Unexpected weights SHA-256: {w_sha}")
    print(f"[Weights OK] {weights} (sha256={w_sha[:12]}...)", flush=True)

    source_dir = find_dinov3_source(args.source_dir)
    print(f"[DINOv3 Source OK] {source_dir}", flush=True)

    essd_root = ensure_essd_data(args.essd_root, tuple(args.tiers), args.download_data)
    print(f"[ESSD Data OK] {essd_root}", flush=True)

    if args.check_only:
        print("=== Check passed! Ready to run full evaluation. ===", flush=True)
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_tiers: dict[str, dict[str, Any]] = {}
    for tier in args.tiers:
        all_tiers[tier] = _eval_tier(
            tier=tier,
            essd_root=essd_root,
            feat_root=args.feat_root,
            out_dir=args.out_dir,
            weights_path=weights,
            source_dir=source_dir,
            device=device,
            final_only=final_only,
            max_queries=args.max_queries,
        )

    write_json(args.out_dir / "pv01_pv03_all_results.json", all_tiers)
    report_path = write_markdown_report(args.out_dir, all_tiers)
    print(f"[Report] Written to {report_path}", flush=True)
    pack_downloadable_results(args.out_dir)


if __name__ == "__main__":
    main()
