from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from pvfs.metrics import evaluate_binary_mask_512

CORE_METRICS = ("dice", "iou", "bf1_1px", "boundary_f1", "recall", "precision")


def evaluate_episode_unified(
    query_records: list[dict[str, Any]],
    pred_masks: dict[str, np.ndarray],
    pred_probs: dict[str, np.ndarray],
    *,
    pure_neg_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate one episode on positive query records (site-macro) + optional pure-negative split."""
    per_image: dict[str, dict[str, Any]] = {}
    by_site: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)
    small_recalls: list[float] = []

    for row in query_records:
        rid = row["id"]
        ev = evaluate_binary_mask_512(row["mask"], pred_masks[rid], pred_probs[rid])
        ev["site"] = row["site"]
        ev["scene_type"] = row.get("scene_type", "unknown")
        ev["target_fraction"] = float(row["target_fraction"])
        per_image[rid] = ev
        by_site[row["site"]].append(ev)
        by_scene[ev["scene_type"]].append(ev)
        if ev["target_fraction"] < 0.05:
            small_recalls.append(float(ev["recall"]))

    site_scores: dict[str, dict[str, float]] = {}
    for site, rows in sorted(by_site.items()):
        site_scores[site] = {m: float(np.mean([r[m] for r in rows])) for m in CORE_METRICS}

    macro = {
        m: float(np.mean([site_scores[s][m] for s in site_scores]))
        for m in CORE_METRICS
    }
    macro["small_lt5pct_recall"] = float(np.mean(small_recalls)) if small_recalls else 0.0

    scene_macro: dict[str, dict[str, float]] = {}
    for sc, rows in sorted(by_scene.items()):
        # Site-macro within each scene type
        sc_sites: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            sc_sites[r["site"]].append(r)
        scene_macro[sc] = {
            "count": float(len(rows)),
            "sites": float(len(sc_sites)),
            **{
                m: float(np.mean([np.mean([x[m] for x in sr]) for sr in sc_sites.values()]))
                for m in ("dice", "iou", "bf1_1px", "boundary_f1")
            },
        }

    neg_eval: dict[str, Any] | None = None
    if pure_neg_records:
        fp_areas = []
        fp_flags = []
        for nrow in pure_neg_records:
            nrid = nrow["id"]
            if nrid not in pred_masks:
                continue
            pm = np.asarray(pred_masks[nrid], dtype=bool)
            area = float(pm.mean())
            fp_areas.append(area)
            fp_flags.append(1.0 if area >= 0.01 else 0.0)
        if fp_areas:
            neg_eval = {
                "n_neg": len(fp_areas),
                "mean_fp_area": float(np.mean(fp_areas)),
                "fp_rate_ge1pct": float(np.mean(fp_flags)),
            }

    return {
        "macro": macro,
        "sites": site_scores,
        "scenes": scene_macro,
        "images": {rid: {m: per_image[rid][m] for m in CORE_METRICS} for rid in per_image},
        "pure_negative": neg_eval,
    }


def aggregate_episodes_unified(ep_results: list[dict[str, Any]], *, expected_episodes: int = 5) -> dict[str, Any]:
    """Aggregate exactly `expected_episodes` (default 5) episodes using strict site-level macro average."""
    assert len(ep_results) == expected_episodes, (
        f"Expected {expected_episodes} episodes, got {len(ep_results)}"
    )
    sites = sorted(ep_results[0]["sites"].keys())
    agg_sites: dict[str, dict[str, float]] = {}
    for s in sites:
        agg_sites[s] = {
            m: float(np.mean([ep["sites"][s][m] for ep in ep_results]))
            for m in CORE_METRICS
        }

    macro = {
        m: float(np.mean([agg_sites[s][m] for s in sites]))
        for m in CORE_METRICS
    }
    macro["small_lt5pct_recall"] = float(np.mean([ep["macro"]["small_lt5pct_recall"] for ep in ep_results]))

    scenes = sorted(ep_results[0]["scenes"].keys())
    agg_scenes: dict[str, dict[str, float]] = {}
    for sc in scenes:
        agg_scenes[sc] = {
            "count": ep_results[0]["scenes"][sc]["count"],
            "sites": ep_results[0]["scenes"][sc]["sites"],
            **{
                m: float(np.mean([ep["scenes"][sc][m] for ep in ep_results]))
                for m in ("dice", "iou", "bf1_1px", "boundary_f1")
            },
        }

    neg_list = [ep["pure_negative"] for ep in ep_results if ep.get("pure_negative") is not None]
    agg_neg = None
    if neg_list:
        agg_neg = {
            "n_neg": int(neg_list[0]["n_neg"]),
            "mean_fp_area": float(np.mean([x["mean_fp_area"] for x in neg_list])),
            "fp_rate_ge1pct": float(np.mean([x["fp_rate_ge1pct"] for x in neg_list])),
        }

    return {
        "n_episodes": len(ep_results),
        "n_sites": len(sites),
        "macro": macro,
        "sites": agg_sites,
        "scenes": agg_scenes,
        "pure_negative": agg_neg,
    }


def compare_methods_paired_bootstrap(
    cand_agg: dict[str, Any],
    ref_agg: dict[str, Any],
    *,
    n_boot: int = 10000,
    seed: int = 20261203,
) -> dict[str, Any]:
    """Paired site-level bootstrap (default 10,000 resamples) returning mean delta, 95% CI, and win ratio."""
    sites = sorted(set(cand_agg["sites"].keys()) & set(ref_agg["sites"].keys()))
    n_s = len(sites)
    assert n_s > 0, "No shared geographic sites between candidate and reference"

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_s, size=(int(n_boot), n_s))

    out: dict[str, Any] = {"n_sites": n_s, "n_boot": int(n_boot)}
    for m in ("dice", "iou", "bf1_1px", "boundary_f1", "recall", "precision"):
        c_vec = np.array([cand_agg["sites"][s][m] for s in sites], dtype=np.float64)
        r_vec = np.array([ref_agg["sites"][s][m] for s in sites], dtype=np.float64)
        diff = c_vec - r_vec
        boot_means = diff[idx].mean(axis=1)
        ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])
        out[m] = {
            "mean_delta": float(diff.mean()),
            "ci95": [float(ci_lo), float(ci_hi)],
            "significant": bool(ci_lo > 0.0 or ci_hi < 0.0),
            "improved_sites": int(np.sum(diff > 1e-9)),
            "tied_sites": int(np.sum(np.abs(diff) <= 1e-9)),
            "total_sites": n_s,
        }
    out["small_lt5pct_recall_delta"] = float(
        cand_agg["macro"]["small_lt5pct_recall"] - ref_agg["macro"]["small_lt5pct_recall"]
    )
    return out
