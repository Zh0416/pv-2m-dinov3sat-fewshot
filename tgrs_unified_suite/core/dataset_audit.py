from __future__ import annotations

from collections import Counter, defaultdict
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
from PIL import Image

DATASET_SPECS: dict[str, dict[str, Any]] = {
    "PV01": {
        "resolution_m": 0.1,
        "platform": "UAV",
        "native_hw": 256,
        "cluster_km": 0.25,
        "seed": 20261201,
        "regex": r"PV01_(\d+)_(\d+)",
        "subdirs": (
            ("PV01_Rooftop_Brick", "Brick"),
            ("PV01_Rooftop_FlatConcrete", "FlatConcrete"),
            ("PV01_Rooftop_SteelTile", "SteelTile"),
        ),
        "support_ratio": 0.25,
        "min_sup_per_scene": 2,
    },
    "PV03": {
        "resolution_m": 0.3,
        "platform": "Aerial",
        "native_hw": 1024,
        "cluster_km": 5.0,
        "seed": 20261203,
        "regex": r"PV03_(\d+)_(\d+)",
        "subdirs": (
            ("PV03_Ground_Cropland", "Cropland"),
            ("PV03_Ground_Grassland", "Grassland"),
            ("PV03_Ground_SalineAlkali", "SalineAlkali"),
            ("PV03_Ground_Shrubwood", "Shrubwood"),
            ("PV03_Ground_WaterSurface", "WaterSurface"),
            ("PV03_Rooftop", "Rooftop"),
        ),
        "support_ratio": 0.20,
        "min_sup_per_scene": 1,
    },
    "PV08": {
        "resolution_m": 0.8,
        "platform": "Satellite",
        "native_hw": 1024,
        "cluster_km": 5.0,
        "seed": 20261208,
        "regex": r"PV08_(\d+)_(\d+)",
        "subdirs": (
            ("PV08_Ground", "Ground"),
            ("PV08_Rooftop", "Rooftop"),
        ),
        "support_ratio": 0.20,
        "min_sup_per_scene": 2,
    },
}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 2.0 * r * math.asin(math.sqrt(min(1.0, a)))


def resolve_essd_root(explicit_root: Path | None = None) -> Path:
    """Resolve root directory containing PV01, PV03, and PV08 folders."""
    if explicit_root is not None and (explicit_root / "PV01").is_dir():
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
    raise FileNotFoundError(
        "Could not locate ESSD multi-resolution PV dataset root containing PV01/PV03/PV08."
    )


def load_mask_binary_512(label_path: Path) -> tuple[np.ndarray, int, tuple[int, int]]:
    """Load binary mask at 512x512 preserving small targets, plus raw positive pixel count & native shape."""
    pil_msk = Image.open(label_path)
    arr = np.asarray(pil_msk)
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


def audit_subset_masks(subset: str, subset_root: Path) -> dict[str, Any]:
    """Audit every image/label pair in a subset (PV01/PV03/PV08) for empty masks and native sizes."""
    spec = DATASET_SPECS[subset]
    pat = re.compile(spec["regex"])

    items: list[dict[str, Any]] = []
    empty_items: list[dict[str, Any]] = []
    missing_labels: list[str] = []
    by_scene_pos: Counter[str] = Counter()
    by_scene_empty: Counter[str] = Counter()
    native_shapes: Counter[str] = Counter()

    for sd, scene_type in spec["subdirs"]:
        dpath = subset_root / sd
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
            lat = int(m.group(1)) / 10000.0
            lon = int(m.group(2)) / 10000.0
            rid = f"{scene_type}_{img_path.stem}"

            m512, raw_pos, native_hw = load_mask_binary_512(lbl_path)
            tf = float(m512.mean())
            native_shapes[f"{native_hw[0]}x{native_hw[1]}"] += 1

            rec = {
                "id": rid,
                "subset": subset,
                "scene_type": scene_type,
                "lat": lat,
                "lon": lon,
                "positive": bool(raw_pos > 0 and tf > 0.0),
                "raw_pos_pixels": raw_pos,
                "target_fraction": tf,
                "native_hw": list(native_hw),
                "image_rel": f"{sd}/{img_path.name}",
                "label_rel": f"{sd}/{lbl_path.name}",
            }
            if rec["positive"]:
                items.append(rec)
                by_scene_pos[scene_type] += 1
            else:
                empty_items.append(rec)
                by_scene_empty[scene_type] += 1

    return {
        "subset": subset,
        "resolution_m": spec["resolution_m"],
        "platform": spec["platform"],
        "total_scanned": len(items) + len(empty_items),
        "positive_count": len(items),
        "empty_mask_count": len(empty_items),
        "missing_label_count": len(missing_labels),
        "native_shapes": dict(native_shapes),
        "by_scene_positive": dict(by_scene_pos),
        "by_scene_empty": dict(by_scene_empty),
        "positive_items": items,
        "empty_items": empty_items,
    }


def _cluster_geo_sites(items: list[dict[str, Any]], cluster_km: float) -> list[list[dict[str, Any]]]:
    """Grid-accelerated Union-Find geographic clustering (zero distance threshold approximation error)."""
    n = len(items)
    if n == 0:
        return []
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    grid: dict[tuple[int, int], list[int]] = defaultdict(list)
    deg = max(1e-4, cluster_km / 90.0)
    for i, it in enumerate(items):
        grid[(int(math.floor(it["lat"] / deg)), int(math.floor(it["lon"] / deg)))].append(i)

    for (gx, gy), idxs in grid.items():
        nb: list[int] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                nb.extend(grid.get((gx + dx, gy + dy), ()))
        for i in idxs:
            la1, lo1 = items[i]["lat"], items[i]["lon"]
            for j in nb:
                if j > i and haversine_km(la1, lo1, items[j]["lat"], items[j]["lon"]) <= cluster_km:
                    ri, rj = _find(i), _find(j)
                    if ri != rj:
                        parent[ri] = rj

    comp_map: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for i, it in enumerate(items):
        comp_map[_find(i)].append(it)
    return [
        sorted(v, key=lambda x: (x["target_fraction"], x["id"]))
        for _, v in sorted(comp_map.items(), key=lambda kv: (-len(kv[1]), kv[1][0]["id"]))
    ]


def build_full_split_lock(
    subset: str,
    subset_root: Path,
    *,
    episodes_per_k: int = 5,
    k_values: tuple[int, ...] = (1, 3, 5),
) -> dict[str, Any]:
    """Build complete zero-truncation, zero-leakage geo-disjoint split & 5-episode lock.

    - Retains ALL positive images (NO max_per_site cap!).
    - Separates any empty-mask (pure-background) images into `pure_negative_records`
      so they NEVER pollute positive Dice/Recall/BF1 while enabling pure-negative FP evaluation.
    """
    spec = DATASET_SPECS[subset]
    cluster_km = float(spec["cluster_km"])
    audit = audit_subset_masks(subset, subset_root)
    pos_items = audit["positive_items"]
    empty_items = audit["empty_items"]
    assert len(pos_items) > 0, f"No positive items found for {subset} under {subset_root}"

    clusters = _cluster_geo_sites(pos_items, cluster_km=cluster_km)
    sites_info: list[dict[str, Any]] = []
    for c_idx, items_sorted in enumerate(clusters):
        site_name = f"{subset}_SITE_{c_idx:03d}"
        dom_scene = Counter(x["scene_type"] for x in items_sorted).most_common(1)[0][0]
        rep = items_sorted[len(items_sorted) // 2]
        sites_info.append(
            {
                "site": site_name,
                "dom_scene": dom_scene,
                "count": len(items_sorted),
                "mean_tf": float(np.mean([x["target_fraction"] for x in items_sorted])),
                "items": items_sorted,
                "rep": rep,
            }
        )

    # Stratified ~20% support / ~80% query sites across scene types; keep giant mega-sites in query
    by_scene: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in sites_info:
        by_scene[s["dom_scene"]].append(s)

    sup_site_names: set[str] = set()
    for _, slist in sorted(by_scene.items()):
        if len(slist) < 2:
            continue
        slist_sorted = sorted(slist, key=lambda x: (x["count"], x["site"]))
        n_sup = max(int(spec["min_sup_per_scene"]), round(len(slist_sorted) * float(spec["support_ratio"])))
        n_sup = min(n_sup, max(1, len(slist_sorted) - 1))
        cand = slist_sorted[:-1] if len(slist_sorted) > 2 else slist_sorted
        step = len(cand) / float(n_sup)
        for j in range(n_sup):
            sup_site_names.add(cand[min(len(cand) - 1, int(j * step + step * 0.5))]["site"])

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

    # Verify strict geographic separation between ALL support and query images
    min_dist_km = min(
        haversine_km(la1, lo1, la2, lo2)
        for la1, lo1 in sup_coords
        for la2, lo2 in qry_coords
    )
    assert min_dist_km > cluster_km * 0.99, (
        f"Geo leakage detected in {subset}: min_dist={min_dist_km:.4f} km <= {cluster_km} km"
    )
    max_k = max(k_values)
    assert len(sup_reps) >= max_k, f"{subset}: need >= {max_k} support sites, got {len(sup_reps)}"

    # Assign pure-negative (empty GT) items to their own negative-query split (geo-disjoint from support)
    pure_neg_records: list[dict[str, Any]] = []
    for n_idx, it in enumerate(sorted(empty_items, key=lambda x: x["id"])):
        d_sup = min(haversine_km(it["lat"], it["lon"], la, lo) for la, lo in sup_coords)
        pure_neg_records.append(
            {
                **it,
                "site": f"{subset}_NEG_{n_idx:03d}",
                "partition": "pure_negative_query",
                "min_dist_to_support_km": float(d_sup),
            }
        )

    # Deterministic episodes: exactly `episodes_per_k` (default 5) per K, distinct support sites
    rng = np.random.default_rng(int(spec["seed"]))
    sup_reps.sort(key=lambda x: x["id"])
    episodes: list[dict[str, Any]] = []
    for k in k_values:
        for ep_i in range(episodes_per_k):
            perm = sorted(int(i) for i in rng.choice(len(sup_reps), size=k, replace=False))
            picked = [sup_reps[i] for i in perm]
            episodes.append(
                {
                    "k": int(k),
                    "episode": int(ep_i),
                    "support_ids": [x["id"] for x in picked],
                    "support_sites": [x["site"] for x in picked],
                }
            )

    return {
        "schema": "tgrs-unified-essd-split-lock-v2",
        "subset": subset,
        "resolution_m": spec["resolution_m"],
        "platform": spec["platform"],
        "cluster_km": cluster_km,
        "min_dist_km": float(min_dist_km),
        "max_per_site_cap": None,  # Explicitly NO truncation!
        "total_scanned_images": audit["total_scanned"],
        "positive_images": len(records),
        "empty_mask_images": len(pure_neg_records),
        "support_sites": len(sup_site_names),
        "support_images": sum(1 for r in records if r["partition"] == "support_pool"),
        "query_sites": len(sites_info) - len(sup_site_names),
        "query_images": sum(1 for r in records if r["partition"] == "query_set"),
        "episodes_per_k": int(episodes_per_k),
        "k_values": list(k_values),
        "by_scene_positive": audit["by_scene_positive"],
        "by_scene_empty": audit["by_scene_empty"],
        "records": sorted(records, key=lambda x: x["id"]),
        "pure_negative_records": pure_neg_records,
        "episodes": episodes,
    }
