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
    INTERNAL_ABLATION_TIER,
    TIER_SPECS,
    audit_tier_masks,
    build_tier_split_lock,
    load_mask_binary_512,
    load_rgb_native_1024_and_512,
    resolve_essd_root,
    site_count_table,
    tier_subset_root,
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
    """Step 1: Audit all 4 evaluation tiers (PV01_Rooftop, PV03_Ground, PV03_Rooftop, PV08_Ground),
    lock site-disjoint 5-episode splits, probe pydensecrf, and audit PerSAM-F on PV08_Ground.
    """
    t0 = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    root = resolve_essd_root(essd_root)

    has_crf, crf_label = probe_pydensecrf()
    print(f"[Step 1] ESSD root={root} | pydensecrf={has_crf} -> Table 3 label='{crf_label}'", flush=True)

    locks: dict[str, dict[str, Any]] = {}
    site_tables: dict[str, dict[str, int]] = {}
    lines = [
        "=== STEP 1: 4-TIER ESSD DATASET AUDIT, SPLIT LOCKS & PERSAM-F DIAGNOSTIC ===",
        f"ESSD Root: {root}",
        "Note: ESSD contains NO pure-background tiles; any empty GT mask is excluded as an annotation defect.",
        f"Internal Ablation Tier: {INTERNAL_ABLATION_TIER}",
        f"pydensecrf available: {has_crf} (Table 3 honest baseline name: {crf_label})",
        "",
    ]

    for tier in TIER_SPECS:
        sub_root = tier_subset_root(root, tier)
        if not sub_root.is_dir():
            print(f"[Step 1] Warning: {sub_root} not found, skipping {tier}.", flush=True)
            continue
        aud = audit_tier_masks(tier, root)
        if aud["positive_count"] == 0:
            continue
        stbl = site_count_table(aud["positive_items"])
        site_tables[tier] = stbl
        sp = build_tier_split_lock(tier, root, episodes_per_k=5, k_values=(1, 3, 5), audit=aud)
        lock_path = output_dir / f"{tier.lower()}_split_lock.json"
        write_json(lock_path, sp)
        locks[tier] = sp

        lines.append(
            f"[{tier} ({sp['resolution_m']}m {sp['platform']})]"
            f" scanned={sp['total_scanned_images']} | pos={sp['positive_images']}"
            f" | excluded_empty_gt={sp['excluded_empty_gt_images']}"
            f" | sup={sp['support_sites']} sites ({sp['support_images']} imgs)"
            f" | qry={sp['query_sites']} sites ({sp['query_images']} imgs)"
            f" | min_dist={sp['min_dist_km']:.2f} km (cluster={sp['cluster_km']} km) | cap=NONE"
        )
        lines.append(f"  pos_by_scene     : {sp['by_scene_positive']}")
        lines.append(f"  sites_by_radius  : {stbl}")
        if sp["excluded_empty_gt_ids"]:
            lines.append(f"  excluded_empty_id: {sp['excluded_empty_gt_ids']}")

    persam_report: dict[str, Any] | None = None
    if run_persam_check and INTERNAL_ABLATION_TIER in locks:
        sp8 = locks[INTERNAL_ABLATION_TIER]
        pv08_root = tier_subset_root(root, INTERNAL_ABLATION_TIER)
        k5_ep0 = next(ep for ep in sp8["episodes"] if ep["k"] == 5 and ep["episode"] == 0)
        sup_ids = list(k5_ep0["support_ids"])
        q_recs = [r for r in sp8["records"] if r["partition"] == "query_set"]
        q_sorted = sorted(q_recs, key=lambda r: (r["target_fraction"], r["id"]))
        pick_idx = np.linspace(0, len(q_sorted) - 1, min(n_persam_cases, len(q_sorted)), dtype=int)
        audit_qids = [q_sorted[int(i)]["id"] for i in pick_idx]

        rec_by_id = {r["id"]: r for r in sp8["records"]}
        need_ids = sup_ids + audit_qids
        rgb_512_by_id: dict[str, np.ndarray] = {}
        mask_512_by_id: dict[str, np.ndarray] = {}
        for rid in need_ids:
            row = rec_by_id[rid]
            _, rgb_512 = load_rgb_native_1024_and_512(pv08_root / row["image_rel"])
            m512, _, _ = load_mask_binary_512(pv08_root / row["label_rel"])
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
        lines.append(f"\n--- PerSAM-F 5-Image Diagnostic on {INTERNAL_ABLATION_TIER} (K=5 Ep0) ---")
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
        "schema": "tgrs-unified-step1-audit-v3",
        "elapsed_sec": float(time.perf_counter() - t0),
        "internal_ablation_tier": INTERNAL_ABLATION_TIER,
        "pydensecrf_available": has_crf,
        "table3_crf_label": crf_label,
        "tiers": {
            k: {
                "subset": v["subset"],
                "cluster_km": v["cluster_km"],
                "total_scanned_images": v["total_scanned_images"],
                "positive_images": v["positive_images"],
                "excluded_empty_gt_images": v["excluded_empty_gt_images"],
                "support_sites": v["support_sites"],
                "support_images": v["support_images"],
                "query_sites": v["query_sites"],
                "query_images": v["query_images"],
                "min_dist_km": v["min_dist_km"],
                "sites_by_radius": site_tables.get(k, {}),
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
    parser = argparse.ArgumentParser(description="Step 1: Audit 4 ESSD tiers, lock splits, & audit PerSAM-F.")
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
