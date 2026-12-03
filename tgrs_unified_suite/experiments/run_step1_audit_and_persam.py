from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from external_baselines.sam_utils import LazySamEmbedMap, extract_sam_embeddings_to_dir, load_sam_vit_l
from pvfs.io import write_json
from tgrs_unified_suite.core.dataset_audit import (
    build_full_split_lock,
    load_mask_binary_512,
    load_rgb_native_1024_and_512,
    resolve_essd_root,
)
from tgrs_unified_suite.core.persam_audit import audit_persam_on_samples
from tgrs_unified_suite.core.postproc_baselines import probe_pydensecrf


def run_step1_audit(
    *,
    essd_root: Path | None,
    output_dir: Path,
    sam_cache_dir: Path,
    sam_embed_dir: Path,
    device: str = "cuda",
    run_persam_check: bool = True,
    n_persam_cases: int = 5,
) -> dict[str, Any]:
    """Step 1: Audit all 3,716 ESSD masks (PV01/PV03/PV08), lock splits, probe pydensecrf, & audit PerSAM-F."""
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    root = resolve_essd_root(essd_root)

    has_crf, crf_label = probe_pydensecrf()
    print(f"[Step 1] ESSD root={root} | pydensecrf={has_crf} -> Table 3 label='{crf_label}'", flush=True)

    locks: dict[str, dict[str, Any]] = {}
    lines = [
        "=== STEP 1: FULL ESSD DATASET AUDIT, SPLIT LOCKS & PERSAM-F DIAGNOSTIC ===",
        f"ESSD Root: {root}",
        f"pydensecrf available: {has_crf} (Table 3 honest baseline name: {crf_label})",
        "",
    ]

    for subset in ("PV01", "PV03", "PV08"):
        sub_root = root / subset
        if not sub_root.is_dir():
            print(f"[Step 1] Warning: {sub_root} not found, skipping.", flush=True)
            continue
        sp = build_full_split_lock(subset, sub_root, episodes_per_k=5, k_values=(1, 3, 5))
        lock_path = output_dir / f"{subset.lower()}_full_split_lock.json"
        write_json(lock_path, sp)
        locks[subset] = sp
        lines.append(
            f"[{subset} ({sp['resolution_m']}m {sp['platform']})] scanned={sp['total_scanned_images']} | "
            f"pos={sp['positive_images']} | empty_gt={sp['empty_mask_images']} | "
            f"sup={sp['support_sites']} sites ({sp['support_images']} imgs) | "
            f"qry={sp['query_sites']} sites ({sp['query_images']} imgs) | "
            f"min_dist={sp['min_dist_km']:.2f} km (cluster={sp['cluster_km']} km) | cap=NONE"
        )
        lines.append(f"  pos_by_scene  : {sp['by_scene_positive']}")
        if sp["empty_mask_images"] > 0:
            lines.append(f"  empty_by_scene: {sp['by_scene_empty']} (isolated into pure_negative_records)")

    persam_report: dict[str, Any] | None = None
    if run_persam_check and "PV08" in locks:
        sp8 = locks["PV08"]
        k5_ep0 = next(ep for ep in sp8["episodes"] if ep["k"] == 5 and ep["episode"] == 0)
        sup_ids = list(k5_ep0["support_ids"])
        q_recs = [r for r in sp8["records"] if r["partition"] == "query_set"]
        # Pick 5 diverse query images spanning small, medium, and large PV fractions
        q_sorted = sorted(q_recs, key=lambda r: (r["target_fraction"], r["id"]))
        pick_idx = np.linspace(0, len(q_sorted) - 1, min(n_persam_cases, len(q_sorted)), dtype=int)
        audit_qids = [q_sorted[int(i)]["id"] for i in pick_idx]

        rec_by_id = {r["id"]: r for r in sp8["records"]}
        need_ids = sup_ids + audit_qids
        rgb_512_by_id: dict[str, np.ndarray] = {}
        mask_512_by_id: dict[str, np.ndarray] = {}
        for rid in need_ids:
            row = rec_by_id[rid]
            _, rgb_512 = load_rgb_native_1024_and_512(root / "PV08" / row["image_rel"])
            m512, _, _ = load_mask_binary_512(root / "PV08" / row["label_rel"])
            rgb_512_by_id[rid] = rgb_512
            mask_512_by_id[rid] = m512

        sam = load_sam_vit_l(sam_cache_dir, device=device)
        extract_sam_embeddings_to_dir(sam, rgb_512_by_id, need_ids, sam_embed_dir, device=device)
        sam_embeds = LazySamEmbedMap(sam_embed_dir, device=device, preload_ids=need_ids)

        persam_report = audit_persam_on_samples(
            sam,
            sam_embeds,
            rgb_512_by_id,
            mask_512_by_id,
            sup_ids,
            audit_qids,
            output_dir=output_dir,
        )
        lines.append("\n--- PerSAM-F 5-Image Diagnostic on PV08 (K=5 Ep0) ---")
        lines.append(
            f"Learned scale_weights={persam_report['learned_scale_weights']} | "
            f"mean_dice={persam_report['mean_dice']:.4f} | pos_pt_hit_rate={persam_report['pos_hit_rate']:.1%}"
        )
        for c in persam_report["cases"]:
            lines.append(
                f"  {c['id']:28s}: gt_arrays={c['n_gt_connected_arrays']:2d} | +pt_in_gt={str(c['pos_pt_hits_gt']):5s} | "
                f"Dice={c['dice']:.4f} Rec={c['recall']:.4f} Prec={c['precision']:.4f}"
            )

    summary = {
        "schema": "tgrs-unified-step1-audit-v2",
        "elapsed_sec": float(time.perf_counter() - t0),
        "pydensecrf_available": has_crf,
        "table3_crf_label": crf_label,
        "subsets": {
            k: {
                "total_scanned_images": v["total_scanned_images"],
                "positive_images": v["positive_images"],
                "empty_mask_images": v["empty_mask_images"],
                "support_sites": v["support_sites"],
                "support_images": v["support_images"],
                "query_sites": v["query_sites"],
                "query_images": v["query_images"],
                "min_dist_km": v["min_dist_km"],
            }
            for k, v in locks.items()
        },
        "persam_audit": persam_report,
    }
    write_json(output_dir / "step1_audit_summary.json", summary)
    report_txt = "\n".join(lines) + "\n"
    (output_dir / "step1_audit_report.txt").write_text(report_txt, encoding="utf-8")
    print(report_txt, flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1: Audit ESSD PV01/PV03/PV08 masks, lock splits, & audit PerSAM-F.")
    parser.add_argument("--essd-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/step1_audit"))
    parser.add_argument("--sam-cache-dir", type=Path, default=Path("/tmp/sam_ckpt"))
    parser.add_argument("--sam-embed-dir", type=Path, default=Path("/tmp/sam_audit_embeds"))
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--skip-persam", action="store_true")
    args = parser.parse_args()

    run_step1_audit(
        essd_root=args.essd_root,
        output_dir=args.output_dir,
        sam_cache_dir=args.sam_cache_dir,
        sam_embed_dir=args.sam_embed_dir,
        device=args.device,
        run_persam_check=(not args.skip_persam),
    )


if __name__ == "__main__":
    main()
