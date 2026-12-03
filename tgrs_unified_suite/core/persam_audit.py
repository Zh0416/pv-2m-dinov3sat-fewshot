from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import label as nd_label
import torch
from torch.nn import functional as F

from external_baselines.persam_f import PerSAMFRunner, _mask_bbox_512, compute_persam_sim_and_points
from external_baselines.sam_utils import decode_sam_masks
from pvfs.metrics import evaluate_binary_mask_512


def audit_persam_on_samples(
    sam: Any,
    sam_embeds: Any,
    rgb_512_by_id: dict[str, np.ndarray],
    mask_512_by_id: dict[str, np.ndarray],
    support_ids: list[str],
    audit_query_ids: list[str],
    *,
    output_dir: Path,
) -> dict[str, Any]:
    """Audit PerSAM-F preprocessing, prompt points, multi-instance collapse, and save Fig. A2."""
    output_dir.mkdir(parents=True, exist_ok=True)
    runner = PerSAMFRunner(sam, ft_steps=100, lr=0.05)
    ep_state = runner.fit_episode(sam_embeds, mask_512_by_id, support_ids)

    target_proto = ep_state["target_proto"]
    scale_w = ep_state["scale_weights"]
    case_reports: list[dict[str, Any]] = []

    n_cases = len(audit_query_ids)
    fig, axes = plt.subplots(n_cases, 4, figsize=(16, 3.8 * max(1, n_cases)), dpi=200)
    if n_cases == 1:
        axes = axes[None, :]

    for r_i, qid in enumerate(audit_query_ids):
        emb = sam_embeds[qid]
        rgb = rgb_512_by_id[qid]
        gt = mask_512_by_id[qid] > 0
        n_gt_instances = int(nd_label(gt)[1])

        sim_64, pts_512, labels = compute_persam_sim_and_points(emb, target_proto)
        pos_pt, neg_pt = pts_512[0], pts_512[1]
        pos_in_gt = bool(gt[int(np.clip(pos_pt[1], 0, 511)), int(np.clip(pos_pt[0], 0, 511))])

        with torch.inference_mode():
            low_res_1, _ = decode_sam_masks(
                sam, emb, point_coords_512=pts_512, point_labels=labels, multimask_output=True
            )
            comb_1 = (scale_w[:, None, None] * low_res_1[0]).sum(dim=0, keepdim=True)[None]
            m1 = (F.interpolate(comb_1, size=(512, 512), mode="bilinear", align_corners=False)[0, 0] > 0.0).cpu().numpy()

            box_1 = _mask_bbox_512(m1)
            if box_1 is not None:
                low_res_2, _ = decode_sam_masks(
                    sam,
                    emb,
                    point_coords_512=pts_512,
                    point_labels=labels,
                    box_512=box_1,
                    mask_input_256=comb_1,
                    multimask_output=True,
                )
                comb_2 = (scale_w[:, None, None] * low_res_2[0]).sum(dim=0, keepdim=True)[None]
            else:
                comb_2 = comb_1
            logits_512 = F.interpolate(comb_2, size=(512, 512), mode="bilinear", align_corners=False)[0, 0]
            prob_512 = torch.sigmoid(logits_512).cpu().numpy().astype(np.float32)
            m2 = (logits_512 > 0.0).cpu().numpy().astype(bool)

        ev = evaluate_binary_mask_512(gt, m2, prob_512)
        case_reports.append(
            {
                "id": qid,
                "n_gt_connected_arrays": n_gt_instances,
                "pos_pt_xy_512": [float(pos_pt[0]), float(pos_pt[1])],
                "neg_pt_xy_512": [float(neg_pt[0]), float(neg_pt[1])],
                "pos_pt_hits_gt": pos_in_gt,
                "step1_area_frac": float(m1.mean()),
                "step2_area_frac": float(m2.mean()),
                "gt_area_frac": float(gt.mean()),
                "dice": float(ev["dice"]),
                "recall": float(ev["recall"]),
                "precision": float(ev["precision"]),
            }
        )

        # Render 4 columns: RGB+Prompts | SAM Sim Map | GT Mask | PerSAM-F Error Overlay
        axes[r_i, 0].imshow(rgb)
        axes[r_i, 0].scatter([pos_pt[0]], [pos_pt[1]], c="lime", s=90, marker="*", edgecolors="black", label="+Pt")
        axes[r_i, 0].scatter([neg_pt[0]], [neg_pt[1]], c="red", s=60, marker="x", label="-Pt")
        axes[r_i, 0].set_title(f"{qid[:22]}\nGT arrays={n_gt_instances} | +Pt in GT={pos_in_gt}", fontsize=9)

        axes[r_i, 1].imshow(sim_64.detach().cpu().numpy(), cmap="viridis")
        axes[r_i, 1].set_title("SAM 64x64 Prototype Sim", fontsize=9)

        axes[r_i, 2].imshow(rgb)
        gt_ov = np.zeros((512, 512, 4), dtype=np.float32)
        gt_ov[gt] = [0.0, 0.85, 0.2, 0.45]
        axes[r_i, 2].imshow(gt_ov)
        axes[r_i, 2].set_title(f"Ground Truth (area={gt.mean():.1%})", fontsize=9)

        err_ov = np.zeros((512, 512, 4), dtype=np.float32)
        err_ov[gt & m2] = [0.0, 0.85, 0.2, 0.55]   # TP green
        err_ov[(~gt) & m2] = [0.95, 0.15, 0.15, 0.55]  # FP red
        err_ov[gt & (~m2)] = [0.15, 0.45, 0.95, 0.55]  # FN blue
        axes[r_i, 3].imshow(rgb)
        axes[r_i, 3].imshow(err_ov)
        axes[r_i, 3].set_title(
            f"PerSAM-F: Dice={ev['dice']:.3f} R={ev['recall']:.3f} P={ev['precision']:.3f}", fontsize=9
        )
        for c_i in range(4):
            axes[r_i, c_i].axis("off")

    fig.tight_layout()
    fig_path = output_dir / "fig_a2_persam_f_audit.png"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "support_ids": list(support_ids),
        "learned_scale_weights": [float(x) for x in scale_w.detach().cpu().tolist()],
        "n_audited": len(case_reports),
        "mean_dice": float(np.mean([c["dice"] for c in case_reports])) if case_reports else 0.0,
        "pos_hit_rate": float(np.mean([float(c["pos_pt_hits_gt"]) for c in case_reports])) if case_reports else 0.0,
        "cases": case_reports,
        "figure_path": str(fig_path),
    }
