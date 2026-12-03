from __future__ import annotations

from collections import Counter, defaultdict
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree

EARTH_RADIUS_KM = 6371.0

# Folder-level layout of the ESSD 2021 multi-resolution PV dataset (Jiang et al.).
# NOTE: the dataset contains NO pure-background (negative) tiles; every tile is a PV sample.
SUBSET_SPECS: dict[str, dict[str, Any]] = {
    "PV01": {"resolution_m": 0.1, "platform": "UAV", "native_hw": 256, "regex": r"PV01_(\d+)_(\d+)"},
    "PV03": {"resolution_m": 0.3, "platform": "Aerial", "native_hw": 1024, "regex": r"PV03_(\d+)_(\d+)"},
    "PV08": {"resolution_m": 0.8, "platform": "Satellite", "native_hw": 1024, "regex": r"PV08_(\d+)_(\d+)"},
}

# Four evaluation tiers (external comparison); internal ablation runs on PV08_Ground only.
TIER_SPECS: dict[str, dict[str, Any]] = {
    "PV01_Rooftop": {
        "subset": "PV01",
        "subdirs": (
            ("PV01_Rooftop_Brick", "Brick"),
            ("PV01_Rooftop_FlatConcrete", "FlatConcrete"),
            ("PV01_Rooftop_SteelTile", "SteelTile"),
        ),
        "cluster_km": 0.25,
        "support_ratio": 0.25,
        "min_sup_per_scene": 2,
        "seed": 20261201,
    },
    "PV03_Ground": {
        "subset": "PV03",
        "subdirs": (
            ("PV03_Ground_Cropland", "Cropland"),
            ("PV03_Ground_Grassland", "Grassland"),
            ("PV03_Ground_SalineAlkali", "SalineAlkali"),
            ("PV03_Ground_Shrubwood", "Shrubwood"),
            ("PV03_Ground_WaterSurface", "WaterSurface"),
        ),
        "cluster_km": 5.0,
        "support_ratio": 0.20,
        "min_sup_per_scene": 1,
        "seed": 20261203,
    },
    "PV03_Rooftop": {
        "subset": "PV03",
        "subdirs": (("PV03_Rooftop", "Rooftop"),),
        "cluster_km": 1.0,
        "support_ratio": 0.20,
        "min_sup_per_scene": 6,
        "seed": 20261204,
    },
    "PV08_Ground": {
        "subset": "PV08",
        "subdirs": (("PV08_Ground", "Ground"),),
        "cluster_km": 5.0,
        "support_ratio": 0.20,
        "min_sup_per_scene": 6,
        "seed": 20261208,
    },
}
INTERNAL_ABLATION_TIER = "PV08_Ground"
CANDIDATE_CLUSTER_KM = (0.25, 0.5, 1.0, 2.0, 5.0)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * math.asin(math.sqrt(min(1.0, a)))


def _unit_xyz(lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
    la = np.radians(np.asarray(lats, dtype=np.float64))
    lo = np.radians(np.asarray(lons, dtype=np.float64))
    return np.stack((np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)), axis=1)


def _km_to_chord(km: float) -> float:
    return 2.0 * math.sin(min(math.pi, km / EARTH_RADIUS_KM) / 2.0)


def _chord_to_km(chord: np.ndarray) -> np.ndarray:
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(np.asarray(chord) / 2.0, 0.0, 1.0))


def min_great_circle_km(coords_a: list[tuple[float, float]], coords_b: list[tuple[float, float]]) -> float:
    """Exact minimum great-circle distance between two point sets (KD-tree on the unit sphere)."""
    if not coords_a or not coords_b:
        return float("inf")
    xa = _unit_xyz(np.array([c[0] for c in coords_a]), np.array([c[1] for c in coords_a]))
    xb = _unit_xyz(np.array([c[0] for c in coords_b]), np.array([c[1] for c in coords_b]))
    d_chord, _ = cKDTree(xa).query(xb, k=1)
    return float(_chord_to_km(np.min(d_chord)))


def cluster_geo_sites(lats: np.ndarray, lons: np.ndarray, cluster_km: float) -> np.ndarray:
    """Single-linkage geographic clustering with EXACT great-circle neighbor search.

    Points are embedded on the unit sphere; the chord distance is a monotonic function of the
    great-circle distance, so `query_pairs(chord(cluster_km))` returns every pair within
    `cluster_km` regardless of latitude (fixes the lat/lon grid shortcut that missed pairs).
    Returns integer component labels.
    """
    n = len(lats)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    xyz = _unit_xyz(lats, lons)
    pairs = cKDTree(xyz).query_pairs(_km_to_chord(cluster_km) * (1.0 + 1e-12), output_type="ndarray")
    parent = np.arange(n)

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in pairs:
        ri, rj = _find(int(i)), _find(int(j))
        if ri != rj:
            parent[ri] = rj
    return np.array([_find(i) for i in range(n)], dtype=np.int64)


def resolve_essd_root(explicit_root: Path | None = None) -> Path:
    """Resolve root directory containing PV01, PV03, and PV08 folders."""
    if explicit_root is not None and ((explicit_root / "PV01").is_dir() or (explicit_root / "PV08").is_dir()):
        return explicit_root
    candidates = [
        Path("/kaggle/input/datasets/louisdelignac/pv-segmentation-from-satellite-and-aerial-imagery"),
        Path("/kaggle/input/pv-segmentation-from-satellite-and-aerial-imagery"),
    ]
    for c in candidates:
        if (c / "PV01").is_dir() or (c / "PV08").is_dir():
            return c
    ki = Path("/kaggle/input")
    if ki.is_dir():
        for p in ki.rglob("PV08_Ground"):
            if p.is_dir():
                return p.parent.parent
    raise FileNotFoundError("Could not locate ESSD multi-resolution PV dataset root containing PV01/PV03/PV08.")


def load_mask_binary_512(label_path: Path) -> tuple[np.ndarray, int, tuple[int, int]]:
    """Load binary mask at 512x512 preserving small targets, plus raw positive pixel count & native shape."""
    arr = np.asarray(Image.open(label_path))
    if arr.ndim == 3:
        arr = arr[..., 0]
    native_hw = (int(arr.shape[0]), int(arr.shape[1]))
    raw_pos = int((arr > 0).sum())

    if arr.shape == (1024, 1024):
        m1024 = arr > 0
        m512 = (m1024.astype(np.float32).reshape(512, 2, 512, 2).mean(axis=(1, 3)) >= 0.5).astype(np.uint8)
        if raw_pos > 0 and not m512.any():
            m512 = m1024.reshape(512, 2, 512, 2).any(axis=(1, 3)).astype(np.uint8)
    elif arr.shape == (512, 512):
        m512 = (arr > 0).astype(np.uint8)
    else:
        pil_rs = Image.fromarray((arr > 0).astype(np.uint8) * 255).resize((512, 512), Image.Resampling.NEAREST)
        m512 = (np.asarray(pil_rs, dtype=np.uint8) > 0).astype(np.uint8)
        if raw_pos > 0 and not m512.any():
            pil_bi = Image.fromarray((arr > 0).astype(np.uint8) * 255).resize((512, 512), Image.Resampling.BILINEAR)
            m512 = (np.asarray(pil_bi, dtype=np.uint8) > 0).astype(np.uint8)
    return m512, raw_pos, native_hw


def load_rgb_native_1024_and_512(image_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load RGB as (rgb_1024_hwc, rgb_512_hwc) preserving native 1024x1024 without double-resampling."""
    pil_img = Image.open(image_path).convert("RGB")
    w, h = pil_img.size
    if (w, h) == (1024, 1024):
        rgb_1024 = np.asarray(pil_img, dtype=np.uint8)
        rgb_512 = np.asarray(pil_img.resize((512, 512), Image.Resampling.BILINEAR), dtype=np.uint8)
    elif (w, h) == (512, 512):
        rgb_512 = np.asarray(pil_img, dtype=np.uint8)
        rgb_1024 = np.asarray(pil_img.resize((1024, 1024), Image.Resampling.BILINEAR), dtype=np.uint8)
    else:
        rgb_512 = np.asarray(pil_img.resize((512, 512), Image.Resampling.BILINEAR), dtype=np.uint8)
        rgb_1024 = np.asarray(pil_img.resize((1024, 1024), Image.Resampling.BILINEAR), dtype=np.uint8)
    return rgb_1024, rgb_512


def tier_subset_root(essd_root: Path, tier: str) -> Path:
    return essd_root / TIER_SPECS[tier]["subset"]


def audit_tier_masks(tier: str, essd_root: Path) -> dict[str, Any]:
    """Audit every image/label pair of one evaluation tier.

    The dataset has no pure-background tiles, so any empty label is treated as an annotation
    defect: it is EXCLUDED from evaluation and only reported (never scored as a negative).
    """
    spec = TIER_SPECS[tier]
    subset = spec["subset"]
    sub_root = tier_subset_root(essd_root, tier)
    pat = re.compile(SUBSET_SPECS[subset]["regex"])

    items: list[dict[str, Any]] = []
    excluded_empty: list[dict[str, Any]] = []
    missing_labels: list[str] = []
    by_scene_pos: Counter[str] = Counter()
    native_shapes: Counter[str] = Counter()

    for sd, scene_type in spec["subdirs"]:
        dpath = sub_root / sd
        if not dpath.is_dir():
            continue
        for img_path in sorted(dpath.glob("*.bmp")):
            if img_path.stem.endswith("_label"):
                continue
            lbl_path = dpath / f"{img_path.stem}_label.bmp"
            if not lbl_path.is_file():
                missing_labels.append(str(img_path))
                continue
            m = pat.search(img_path.stem)
            if not m:
                continue
            m512, raw_pos, native_hw = load_mask_binary_512(lbl_path)
            tf = float(m512.mean())
            native_shapes[f"{native_hw[0]}x{native_hw[1]}"] += 1
            rec = {
                "id": f"{scene_type}_{img_path.stem}",
                "tier": tier,
                "subset": subset,
                "scene_type": scene_type,
                "lat": int(m.group(1)) / 10000.0,
                "lon": int(m.group(2)) / 10000.0,
                "raw_pos_pixels": raw_pos,
                "target_fraction": tf,
                "native_hw": list(native_hw),
                "image_rel": f"{sd}/{img_path.name}",
                "label_rel": f"{sd}/{lbl_path.name}",
            }
            if raw_pos > 0 and tf > 0.0:
                items.append(rec)
                by_scene_pos[scene_type] += 1
            else:
                excluded_empty.append(rec)

    return {
        "tier": tier,
        "subset": subset,
        "total_scanned": len(items) + len(excluded_empty),
        "positive_count": len(items),
        "excluded_empty_gt_count": len(excluded_empty),
        "missing_label_count": len(missing_labels),
        "native_shapes": dict(native_shapes),
        "by_scene_positive": dict(by_scene_pos),
        "positive_items": items,
        "excluded_empty_items": excluded_empty,
    }


def site_count_table(items: list[dict[str, Any]], radii_km: tuple[float, ...] = CANDIDATE_CLUSTER_KM) -> dict[str, int]:
    """Number of independent geographic sites for each candidate clustering radius (Step 1 diagnostic)."""
    if not items:
        return {f"{r:g}km": 0 for r in radii_km}
    lats = np.array([x["lat"] for x in items])
    lons = np.array([x["lon"] for x in items])
    return {f"{r:g}km": int(len(np.unique(cluster_geo_sites(lats, lons, r)))) for r in radii_km}


def build_tier_split_lock(
    tier: str,
    essd_root: Path,
    *,
    episodes_per_k: int = 5,
    k_values: tuple[int, ...] = (1, 3, 5),
    cluster_km: float | None = None,
    allow_pure_negatives: bool = False,
    audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Zero-truncation, zero-leakage, site-disjoint split + deterministic 5-episode lock for one tier.

    - For ESSD (`allow_pure_negatives=False` by default, as ESSD has no pure-background images),
      any empty GT mask is excluded as an annotation defect (`excluded_empty_gt_ids`).
    - When `allow_pure_negatives=True` (for datasets with genuine negative tiles), positive and
      negative tiles are clustered JOINTLY into geographic sites so negative query tiles strictly
      satisfy `min_dist_km > cluster_km` from every support tile (never leaking 0 km neighbors).
    """
    spec = TIER_SPECS[tier]
    subset = spec["subset"]
    c_km = float(cluster_km if cluster_km is not None else spec["cluster_km"])
    if audit is None:
        audit = audit_tier_masks(tier, essd_root)
    pos_items = audit["positive_items"]
    empty_items = audit["excluded_empty_items"]
    assert len(pos_items) > 0, f"No positive items found for tier {tier} under {essd_root}"

    pool_items = (
        [{**x, "positive": True} for x in pos_items]
        + ([{**x, "positive": False} for x in empty_items] if allow_pure_negatives else [])
    )
    labels = cluster_geo_sites(
        np.array([x["lat"] for x in pool_items]), np.array([x["lon"] for x in pool_items]), c_km
    )
    comp_map: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for lab, it in zip(labels.tolist(), pool_items):
        comp_map[int(lab)].append(it)
    clusters = [
        sorted(v, key=lambda x: (not x["positive"], x["target_fraction"], x["id"]))
        for _, v in sorted(comp_map.items(), key=lambda kv: (-len(kv[1]), min(x["id"] for x in kv[1])))
    ]

    pos_sites_info: list[dict[str, Any]] = []
    neg_only_sites: list[dict[str, Any]] = []
    for c_idx, items_sorted in enumerate(clusters):
        site_name = f"{tier}_SITE_{c_idx:03d}"
        pos_in_site = [x for x in items_sorted if x["positive"]]
        neg_in_site = [x for x in items_sorted if not x["positive"]]
        if pos_in_site:
            pos_sites_info.append(
                {
                    "site": site_name,
                    "dom_scene": Counter(x["scene_type"] for x in pos_in_site).most_common(1)[0][0],
                    "count": len(pos_in_site),
                    "pos_items": pos_in_site,
                    "neg_items": neg_in_site,
                    "rep": pos_in_site[len(pos_in_site) // 2],
                }
            )
        else:
            neg_only_sites.append({"site": site_name, "neg_items": neg_in_site})

    # Stratified support-site selection per scene among positive sites; largest site per scene stays in query.
    by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in pos_sites_info:
        by_scene[s["dom_scene"]].append(s)
    sup_site_names: set[str] = set()
    for _, slist in sorted(by_scene.items()):
        if len(slist) < 2:
            continue
        slist_sorted = sorted(slist, key=lambda x: (x["count"], x["site"]))
        n_sup = max(int(spec["min_sup_per_scene"]), round(len(slist_sorted) * float(spec["support_ratio"])))
        n_sup = min(n_sup, len(slist_sorted) - 1)
        cand = slist_sorted[:-1]
        step = len(cand) / float(n_sup)
        for j in range(n_sup):
            sup_site_names.add(cand[min(len(cand) - 1, int(j * step + step * 0.5))]["site"])

    records: list[dict[str, Any]] = []
    pure_neg_records: list[dict[str, Any]] = []
    dropped_sup_neg_ids: list[str] = []
    sup_reps: list[dict[str, Any]] = []
    sup_coords: list[tuple[float, float]] = []
    qry_coords: list[tuple[float, float]] = []

    for s in pos_sites_info:
        is_sup = s["site"] in sup_site_names
        part = "support_pool" if is_sup else "query_set"
        for it in s["pos_items"]:
            records.append({**it, "site": s["site"], "partition": part})
            (sup_coords if is_sup else qry_coords).append((it["lat"], it["lon"]))
        if is_sup:
            sup_reps.append({**s["rep"], "site": s["site"]})
            # Negative tiles co-located in a support site are strictly excluded to prevent geo leakage!
            for nit in s["neg_items"]:
                dropped_sup_neg_ids.append(nit["id"])
                sup_coords.append((nit["lat"], nit["lon"]))
        else:
            for nit in s["neg_items"]:
                pure_neg_records.append({**nit, "site": s["site"], "partition": "pure_negative_query"})
                qry_coords.append((nit["lat"], nit["lon"]))

    for ns in neg_only_sites:
        for nit in ns["neg_items"]:
            pure_neg_records.append({**nit, "site": ns["site"], "partition": "pure_negative_query"})
            qry_coords.append((nit["lat"], nit["lon"]))

    max_k = max(k_values)
    min_needed_sup = max_k + 1 if episodes_per_k > 1 else max_k
    assert len(sup_reps) >= min_needed_sup, (
        f"{tier}: need >= {min_needed_sup} support sites for {episodes_per_k} distinct K={max_k} episodes, "
        f"got {len(sup_reps)} (total sites={len(pos_sites_info)} at cluster_km={c_km})."
    )
    assert qry_coords, f"{tier}: empty query set"
    min_dist_km = min_great_circle_km(sup_coords, qry_coords)
    assert min_dist_km > c_km, f"Geo leakage in {tier}: min support-query distance {min_dist_km:.4f} km <= {c_km} km"

    rng = np.random.default_rng(int(spec["seed"]))
    sup_reps.sort(key=lambda x: x["id"])
    episodes: list[dict[str, Any]] = []
    for k in k_values:
        seen_combos: set[tuple[int, ...]] = set()
        ep_i = 0
        attempts = 0
        while ep_i < episodes_per_k:
            attempts += 1
            assert attempts <= 5000, f"{tier}: could not draw {episodes_per_k} unique episodes for K={k}"
            perm = tuple(sorted(int(i) for i in rng.choice(len(sup_reps), size=k, replace=False)))
            if perm in seen_combos:
                continue
            seen_combos.add(perm)
            picked = [sup_reps[i] for i in perm]
            episodes.append(
                {
                    "k": int(k),
                    "episode": int(ep_i),
                    "support_ids": [x["id"] for x in picked],
                    "support_sites": [x["site"] for x in picked],
                }
            )
            ep_i += 1

    q_sites = {r["site"] for r in records if r["partition"] == "query_set"}
    excluded_ids = (
        dropped_sup_neg_ids
        if allow_pure_negatives
        else [x["id"] for x in empty_items]
    )
    return {
        "schema": "tgrs-unified-essd-tier-split-lock-v3",
        "tier": tier,
        "subset": subset,
        "resolution_m": SUBSET_SPECS[subset]["resolution_m"],
        "platform": SUBSET_SPECS[subset]["platform"],
        "cluster_km": c_km,
        "min_dist_km": float(min_dist_km),
        "max_per_site_cap": None,
        "allow_pure_negatives": bool(allow_pure_negatives),
        "total_scanned_images": audit["total_scanned"],
        "positive_images": len(records),
        "pure_negative_query_images": len(pure_neg_records),
        "excluded_empty_gt_images": len(excluded_ids),
        "excluded_empty_gt_ids": excluded_ids,
        "total_sites": len(pos_sites_info),
        "support_sites": len(sup_site_names),
        "support_images": sum(1 for r in records if r["partition"] == "support_pool"),
        "query_sites": len(q_sites),
        "query_images": sum(1 for r in records if r["partition"] == "query_set"),
        "query_sites_by_scene": dict(Counter(r["dom_scene"] for r in pos_sites_info if r["site"] in q_sites)),
        "episodes_per_k": int(episodes_per_k),
        "k_values": list(k_values),
        "by_scene_positive": audit["by_scene_positive"],
        "records": sorted(records, key=lambda x: x["id"]),
        "pure_negative_records": sorted(pure_neg_records, key=lambda x: x["id"]),
        "episodes": episodes,
    }
