from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from pvfs.metrics import evaluate_binary_mask_512

CORE_METRICS = ("dice", "iou", "bf1_1px", "boundary_f1", "recall", "precision")
SCENE_METRICS = ("dice", "iou", "bf1_1px", "boundary_f1")
SMALL_TF_THR = 0.05


def evaluate_episode_unified(
    query_records: list[dict[str, Any]],
    pred_masks: dict[str, np.ndarray],
    pred_probs: dict[str, np.ndarray],
    *,
    pure_neg_records: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate one episode on positive query records with strict site-level macro averaging.

    Every metric, including small-target (<5% area) recall, is first averaged inside each
    geographic site and only then averaged across sites (equal site weight).
    """
    by_site: dict[str, list[dict[str, Any]]] = defaultdict(list)
    per_image: dict[str, dict[str, Any]] = {}

    for row in query_records:
        rid = row["id"]
        ev = evaluate_binary_mask_512(row["mask"], pred_masks[rid], pred_probs[rid])
        rec = {m: float(ev[m]) for m in CORE_METRICS}
        rec["target_fraction"] = float(row["target_fraction"])
        rec["scene_type"] = row.get("scene_type", "unknown")
        per_image[rid] = rec
        by_site[row["site"]].append(rec)

    site_scores: dict[str, dict[str, float]] = {}
    site_small: dict[str, float] = {}
    for site, rows in sorted(by_site.items()):
        site_scores[site] = {m: float(np.mean([r[m] for r in rows])) for m in CORE_METRICS}
        small = [r["recall"] for r in rows if r["target_fraction"] < SMALL_TF_THR]
        if small:
            site_small[site] = float(np.mean(small))

    macro = {m: float(np.mean([v[m] for v in site_scores.values()])) for m in CORE_METRICS}
    macro["small_lt5pct_recall"] = float(np.mean(list(site_small.values()))) if site_small else float("nan")
    macro["n_small_sites"] = len(site_small)

    # Per-scene site-macro (image -> site within scene -> scene mean)
    scene_sites: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for row in query_records:
        scene_sites[per_image[row["id"]]["scene_type"]][row["site"]].append(per_image[row["id"]])
    scenes: dict[str, dict[str, float]] = {}
    for sc, sdict in sorted(scene_sites.items()):
        scenes[sc] = {
            "count": float(sum(len(v) for v in sdict.values())),
            "sites": float(len(sdict)),
            **{m: float(np.mean([np.mean([x[m] for x in rows]) for rows in sdict.values()])) for m in SCENE_METRICS},
        }

    neg_eval: dict[str, Any] | None = None
    if pure_neg_records:
        neg_by_site: dict[str, list[float]] = defaultdict(list)
        for nrow in pure_neg_records:
            nrid = nrow["id"]
            if nrid in pred_masks:
                neg_by_site[nrow["site"]].append(float(np.asarray(pred_masks[nrid], dtype=bool).mean()))
        if neg_by_site:
            site_fp = [float(np.mean(v)) for v in neg_by_site.values()]
            site_flag = [float(np.mean([1.0 if a >= 0.01 else 0.0 for a in v])) for v in neg_by_site.values()]
            neg_eval = {
                "n_neg_sites": len(neg_by_site),
                "mean_fp_area": float(np.mean(site_fp)),
                "fp_rate_ge1pct": float(np.mean(site_flag)),
            }

    return {
        "macro": macro,
        "sites": site_scores,
        "sites_small": site_small,
        "scenes": scenes,
        "images": per_image,
        "pure_negative": neg_eval,
    }


def aggregate_episodes_unified(ep_results: list[dict[str, Any]], *, expected_episodes: int = 5) -> dict[str, Any]:
    """Aggregate exactly `expected_episodes` episodes: per-site mean over episodes, then equal-weight site macro."""
    assert len(ep_results) == expected_episodes, f"Expected {expected_episodes} episodes, got {len(ep_results)}"
    sites = sorted(ep_results[0]["sites"].keys())
    for ep in ep_results[1:]:
        assert sorted(ep["sites"].keys()) == sites, "Episodes must share the identical query-site set"

    agg_sites = {s: {m: float(np.mean([ep["sites"][s][m] for ep in ep_results])) for m in CORE_METRICS} for s in sites}
    small_sites = sorted(ep_results[0]["sites_small"].keys())
    agg_small = {s: float(np.mean([ep["sites_small"][s] for ep in ep_results])) for s in small_sites}

    macro = {m: float(np.mean([agg_sites[s][m] for s in sites])) for m in CORE_METRICS}
    macro["small_lt5pct_recall"] = float(np.mean(list(agg_small.values()))) if agg_small else float("nan")
    macro["n_small_sites"] = len(agg_small)

    scenes = sorted(ep_results[0]["scenes"].keys())
    agg_scenes = {
        sc: {
            "count": ep_results[0]["scenes"][sc]["count"],
            "sites": ep_results[0]["scenes"][sc]["sites"],
            **{m: float(np.mean([ep["scenes"][sc][m] for ep in ep_results])) for m in SCENE_METRICS},
        }
        for sc in scenes
    }
    neg_eps = [ep["pure_negative"] for ep in ep_results if ep.get("pure_negative") is not None]
    agg_neg = (
        {
            "n_neg_sites": int(neg_eps[0]["n_neg_sites"]),
            "mean_fp_area": float(np.mean([x["mean_fp_area"] for x in neg_eps])),
            "fp_rate_ge1pct": float(np.mean([x["fp_rate_ge1pct"] for x in neg_eps])),
        }
        if neg_eps
        else None
    )
    return {
        "n_episodes": len(ep_results),
        "n_sites": len(sites),
        "macro": macro,
        "sites": agg_sites,
        "sites_small": agg_small,
        "scenes": agg_scenes,
        "pure_negative": agg_neg,
    }


def _paired_bootstrap(diff: np.ndarray, n_boot: int, rng: np.random.Generator) -> dict[str, Any]:
    n = len(diff)
    idx = rng.integers(0, n, size=(int(n_boot), n))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "mean_delta": float(diff.mean()),
        "ci95": [float(lo), float(hi)],
        "significant": bool(lo > 0.0 or hi < 0.0),
        "improved_sites": int(np.sum(diff > 1e-9)),
        "tied_sites": int(np.sum(np.abs(diff) <= 1e-9)),
        "total_sites": int(n),
    }


def compare_methods_paired_bootstrap(
    cand_agg: dict[str, Any],
    ref_agg: dict[str, Any],
    *,
    n_boot: int = 10000,
    seed: int = 20261203,
) -> dict[str, Any]:
    """Paired site-level bootstrap (default 10,000 resamples): mean delta, 95% CI, and site win counts."""
    sites = sorted(set(cand_agg["sites"]) & set(ref_agg["sites"]))
    assert sites, "No shared geographic sites between candidate and reference"
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {"n_sites": len(sites), "n_boot": int(n_boot)}
    for m in CORE_METRICS:
        diff = np.array([cand_agg["sites"][s][m] - ref_agg["sites"][s][m] for s in sites], dtype=np.float64)
        out[m] = _paired_bootstrap(diff, n_boot, rng)

    small_sites = sorted(set(cand_agg.get("sites_small", {})) & set(ref_agg.get("sites_small", {})))
    if small_sites:
        diff_s = np.array(
            [cand_agg["sites_small"][s] - ref_agg["sites_small"][s] for s in small_sites], dtype=np.float64
        )
        out["small_lt5pct_recall"] = _paired_bootstrap(diff_s, n_boot, rng)
        out["small_lt5pct_recall_delta"] = float(diff_s.mean())
    else:
        out["small_lt5pct_recall"] = None
        out["small_lt5pct_recall_delta"] = float("nan")
    return out
