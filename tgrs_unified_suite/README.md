# TGRS Unified Multi-Resolution Evaluation & Ablation Suite (`tgrs_unified_suite`)

Self-contained, IEEE TGRS-compliant experimental codebase for **CorePV** on the **ESSD 2021 Multi-Resolution PV Dataset** (`louisdelignac/pv-segmentation-from-satellite-and-aerial-imagery`, Jiang et al., ESSD 2021).

> **Kaggle Dataset Verification**: The dataset contains **no pure-background (negative) imagery**; any corrupt empty `_label.bmp` is strictly excluded as an annotation defect (`excluded_empty_gt_ids`). External evaluation is structured into **4 dedicated domain/resolution tiers**, and internal mechanism ablation is conducted on **`PV08_Ground`**:
>
> | Tier | Resolution & Platform | Folders Included | Scanned Tiles | Cluster Radius | Geo Sites |
> | :--- | :--- | :--- | :---: | :---: | :---: |
> | **1. `PV01_Rooftop`** | 0.1 m UAV | `Brick` (138) + `FlatConcrete` (413) + `SteelTile` (94) | 645 | 0.25 km | 33 |
> | **2. `PV03_Ground`** | 0.3 m Aerial | `Cropland` (859) + `WaterSurface` (625) + `SalineAlkali` (352) + `Shrubwood` (119) + `Grassland` (117) | 2,072 | 5.0 km | 138 |
> | **3. `PV03_Rooftop`** | 0.3 m Aerial | `PV03_Rooftop` (236) | 236 | 1.0 km | 40 |
> | **4. `PV08_Ground`** *(+ Internal Ablation)* | 0.8 m Satellite | `PV08_Ground` (673) | 673 | 5.0 km | 146 |

## Key Guarantees & Code-Review Fixes

1. **Unified 4-Layer DINOv3-SAT Feature Extraction + Native 1024px Preservation** ([core/features_4layer.py](core/features_4layer.py))
2. **Exact Unit-Sphere Chord `cKDTree` Geographic Clustering** ([core/dataset_audit.py](core/dataset_audit.py)): exact great-circle neighbor search at all latitudes (zero grid boundary misses) + joint site-disjoint isolation (`min_dist_km > cluster_km`) + unique `K`-shot episode combinations.
3. **Strict Site-Level Macro Average Across ALL Metrics (Including `small_lt5pct_recall`) + 10,000-Resample Paired Site Bootstrap** ([core/metrics_unified.py](core/metrics_unified.py)).
4. **Explicit Task-Tuple Config Passing in All Multiprocessing Workers** ([experiments/run_step6_sensitivity.py](experiments/run_step6_sensitivity.py), [experiments/run_step2_pv08_ablation.py](experiments/run_step2_pv08_ablation.py), [experiments/run_external_subset.py](experiments/run_external_subset.py)): zero mutable post-fork globals.

## Execution Order (Steps 1–6)

| Step | Script | Kaggle Kernel | Target Tier & Deliverables |
| :---: | :--- | :--- | :--- |
| **Step 1** | `experiments/run_step1_audit_and_persam.py` | `kaggle/step1_audit_persam_gpu` | Audit all 4 tiers, lock splits, `pydensecrf` probe, PerSAM-F 5-case audit on `PV08_Ground` (**Fig. A2**) |
| **Step 2** | `experiments/run_step2_pv08_ablation.py` | `kaggle/step2_pv08_ablation_gpu` | **`PV08_Ground`** Internal Ablation: Tables 1–3 (`S0–S7`, `I0–I5`, `P0–P10`), timing/VRAM, **Fig. 1–4 & 7** |
| **Step 3** | `experiments/run_external_subset.py --tier PV08_Ground` | `kaggle/step3_pv08_ext_all7_gpu` | **`PV08_Ground`** (673) 7-model external + E2E timing/VRAM + **Fig. 5–7** |
| **Step 4** | `experiments/run_external_subset.py --tier PV01_Rooftop` | `kaggle/step4_pv01_ext_all7_gpu` | **`PV01_Rooftop`** (645) 7-model external + `S0/S4/S5/S7` + **Fig. 2/5/6** |
| **Step 5a/5b** | `experiments/run_external_subset.py --tier PV03_Ground --batch batch1/batch2` | `kaggle/step5a_pv03_ext_batch1_gpu` & `step5b` | **`PV03_Ground`** (2,072, 5 scenes) 7-model external + `S0/S4/S5/S7` + **Fig. 5/6** |
| **Step 5c** | `experiments/run_external_subset.py --tier PV03_Rooftop` | `kaggle/step5c_pv03_rooftop_ext_all7_gpu` | **`PV03_Rooftop`** (236) 7-model external + `S0/S4/S5/S7` + **Fig. 5/6** |
| **Step 6** | `experiments/run_step6_sensitivity.py` | `kaggle/step6_sensitivity_gpu` | **`PV08_Ground`** 6-hyperparameter sensitivity scan (**Fig. A1**) |

## Local Verification

```bash
python -m compileall -q tgrs_unified_suite
python -m unittest discover -s tgrs_unified_suite/tests -v
```
