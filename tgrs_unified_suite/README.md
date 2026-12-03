# TGRS Unified Multi-Resolution Evaluation & Ablation Suite (`tgrs_unified_suite`)

Self-contained, IEEE TGRS-compliant experimental codebase for **CorePV** on the complete **ESSD 2021 Multi-Resolution PV Dataset** (`louisdelignac/pv-segmentation-from-satellite-and-aerial-imagery`: `PV01` 0.1 m, `PV03` 0.3 m, `PV08` 0.8 m; 3,716 images total).

## Key Fixes & Guarantees

1. **Unified 4-Layer DINOv3-SAT Feature Extraction + Native 1024px Preservation** ([core/features_4layer.py](core/features_4layer.py)):
   - `deep_32` (`512×512`, Blocks `20–23` mean + L2 norm)
   - `mid_64` (`1024×1024` native for `PV03`/`PV08`, Blocks `12–15` mean + L2 norm)
   - `deep_64` (`1024×1024` native for `PV03`/`PV08`, Blocks `20–23` mean + L2 norm)
   - Zero `1024→512→1024` double-resampling distortion; optional single-layer keys (`*_s1`) extracted in the same forward pass for `I0`.
2. **Full Dataset Coverage + Empty-Mask Audit & Pure-Negative Separation** ([core/dataset_audit.py](core/dataset_audit.py)):
   - Zero `max_per_site` truncation on `PV03` (all 2,308 images) and complete `PV01` (645) & `PV08` (763).
   - Empty-GT images are cleanly separated into `pure_negative_records` (evaluated via `mean_fp_area` & `fp_rate_ge1pct`) so positive `Dice/Recall/BF1` are never corrupted.
3. **Strict Single-Factor Ablations & 1:1 Manuscript Alignment** ([core/pbdc_ablation.py](core/pbdc_ablation.py), [experiments/run_step2_pv08_ablation.py](experiments/run_step2_pv08_ablation.py)):
   - **Table 1 (`S0 → S7` + `S3_k1CoreOn`)**: decouples `CoreBank` (`S3`) from `SupportCalib` (`S4`).
   - **Table 2 (`I0, I1, I2, I3a, I3b, I3c, I4a, I4b, I5`)**: all $K \in \{1, 3, 5\}$, 5 episodes, site-macro; matches manuscript Eqs. (9)–(10) (`R_col`, `R_sem`) and Appendix A2 (`<=8` control-point contiguous block fallback).
   - **Table 3 (`P0–P10`)**: same-input ($P_{\text{res}}$ & $P_{\text{coarse}}$) boundary refinement comparison (`Morphology`, `RGB Guided Filter`, `DenseCRF` or honest `Bilateral_Filter`, `GrabCut`, `Legacy DeformGrad`, `PBDC`).
4. **Unified Protocol**: 5 deterministic episodes per $K \in \{1, 3, 5\}$, **Site-Level Macro Average**, and **10,000-resample Paired Site Bootstrap 95% CI** ([core/metrics_unified.py](core/metrics_unified.py)).

## Execution Order (Steps 1–6)

| Step | Script | Kaggle Kernel | Main Deliverables |
| :---: | :--- | :--- | :--- |
| **Step 1** | `experiments/run_step1_audit_and_persam.py` | `kaggle/step1_audit_persam_gpu` | Full empty-mask audit, split locks, `pydensecrf` probe, PerSAM-F 5-case audit (**Fig. A2**) |
| **Step 2** | `experiments/run_step2_pv08_ablation.py` | `kaggle/step2_pv08_ablation_gpu` | Complete `PV08` Tables 1–3, per-module timing/VRAM, **Fig. 1–4 & 7** assets |
| **Step 3** | `experiments/run_external_subset.py --subset PV08` | `kaggle/step3_pv08_ext_all7_gpu` | Complete `PV08` 7-model external comparison + E2E timing/VRAM + **Fig. 5–7** assets |
| **Step 4** | `experiments/run_external_subset.py --subset PV01` | `kaggle/step4_pv01_ext_all7_gpu` | Complete `PV01` 7-model external + `S0/S4/S5/S7` cross-res ablation + **Fig. 2/5/6** assets |
| **Step 5a/5b** | `experiments/run_external_subset.py --subset PV03 --batch batch1/batch2` | `kaggle/step5a_pv03_ext_batch1_gpu` & `step5b` | Complete `PV03` (2,308 imgs) 7-model external + `S0/S4/S5/S7` + **Fig. 5/6** assets |
| **Step 6** | `experiments/run_step6_sensitivity.py` | `kaggle/step6_sensitivity_gpu` | Unified 4-layer `PV08` 6-hyperparameter sensitivity scan (**Fig. A1**) |

## Local Verification

```bash
python -m compileall -q tgrs_unified_suite
python -m unittest discover -s tgrs_unified_suite/tests -v
```
