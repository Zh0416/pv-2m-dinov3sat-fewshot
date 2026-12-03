from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pvfs.io import write_json
from pvfs.modules.pbdc_boundary import PBDCConfig, refine_mask_pbdc
from tgrs_unified_suite.core.dataset_audit import (
    build_full_split_lock,
    load_rgb_native_1024_and_512,
)
from tgrs_unified_suite.core.features_4layer import _l2_mean_layers
from tgrs_unified_suite.core.metrics_unified import (
    aggregate_episodes_unified,
    compare_methods_paired_bootstrap,
    evaluate_episode_unified,
)
from tgrs_unified_suite.core.pbdc_ablation import (
    PBDCUnifiedConfig,
    extract_normal_profile_demo,
    refine_mask_pbdc_unified,
)
from tgrs_unified_suite.core.postproc_baselines import (
    probe_pydensecrf,
    refine_densecrf_or_bilateral,
    refine_grabcut,
    refine_guided_filter,
    refine_morphology,
)
from tgrs_unified_suite.experiments.run_step2_pv08_ablation import (
    build_pbdc_ablation_specs,
    build_table1_pipelines,
)
from tgrs_unified_suite.figures.generate_tgrs_figures import (
    plot_fig2_normal_profiles,
    plot_fig3_stepwise_ablation,
    plot_fig4_same_input_postproc,
    plot_fig6_scene_breakdown,
    plot_fig_a1_sensitivity,
)


def _make_synthetic_pv_scene(hw: int = 512) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create a synthetic PV array RGB + GT + coarse prob + coarse mask for deterministic verification."""
    rng = np.random.default_rng(42)
    rgb = rng.integers(110, 140, size=(hw, hw, 3), dtype=np.uint8)
    gt = np.zeros((hw, hw), dtype=bool)
    gt[120:260, 140:320] = True
    # Distinct dark blue PV color inside GT + bright mounting seam
    rgb[gt] = np.array([25, 45, 95], dtype=np.uint8)
    rgb[185:187, 140:320] = np.array([210, 210, 210], dtype=np.uint8)

    # Slightly shifted coarse mask (off by 3px) & smooth probability
    m0 = np.zeros((hw, hw), dtype=bool)
    m0[123:257, 143:317] = True
    prob = np.where(m0, 0.82, 0.15).astype(np.float32)
    prob[118:124, 140:320] = 0.45
    return rgb, gt, m0, prob


class TestTGRSUnifiedSuiteAcceptance(unittest.TestCase):
    def test_step1_dataset_audit_zero_truncation_and_empty_separation(self) -> None:
        """Step 1 acceptance: empty masks isolated, NO max_per_site cap, strict geo separation, native 1024 preserved."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "PV08"
            g_dir = root / "PV08_Ground"
            r_dir = root / "PV08_Rooftop"
            g_dir.mkdir(parents=True)
            r_dir.mkdir(parents=True)

            # Create 10 well-separated sites (>10 km apart); Site 0 has 7 tiles (>5) to verify ZERO truncation!
            # Plus 2 empty-GT images to verify pure-negative separation.
            tile_coords = []
            for s in range(10):
                n_tiles = 7 if s == 0 else 1
                sub = g_dir if s < 6 else r_dir
                for t in range(n_tiles):
                    lat_i = 300000 + s * 2000 + t  # ~22 km between sites, ~11 m inside site 0
                    lon_i = 1200000 + s * 2000
                    tile_coords.append((sub, f"PV08_{lat_i}_{lon_i}", True))
            # 2 empty masks
            tile_coords.append((g_dir, "PV08_390000_1290000", False))
            tile_coords.append((r_dir, "PV08_392000_1292000", False))

            for sub, stem, is_pos in tile_coords:
                img = np.full((1024, 1024, 3), 100, dtype=np.uint8)
                img[0, 0] = [17, 29, 43]  # exact sentinel pixel to verify native 1024 preservation
                Image.fromarray(img).save(sub / f"{stem}.bmp")
                msk = np.zeros((1024, 1024), dtype=np.uint8)
                if is_pos:
                    msk[200:500, 200:500] = 255
                Image.fromarray(msk).save(sub / f"{stem}_label.bmp")

            # Verify native 1024 loading does NOT downsample and re-upsample
            first_img = g_dir / "PV08_300000_1200000.bmp"
            rgb1024, rgb512 = load_rgb_native_1024_and_512(first_img)
            self.assertEqual(rgb1024.shape, (1024, 1024, 3))
            self.assertEqual(rgb512.shape, (512, 512, 3))
            self.assertTrue(np.array_equal(rgb1024[0, 0], np.array([17, 29, 43], dtype=np.uint8)))

            sp = build_full_split_lock("PV08", root, episodes_per_k=5, k_values=(1, 3))
            self.assertIsNone(sp["max_per_site_cap"])
            self.assertEqual(sp["total_scanned_images"], 18)
            self.assertEqual(sp["positive_images"], 16)  # 7 + 9 = 16 (NO truncation of site 0!)
            self.assertEqual(sp["empty_mask_images"], 2)
            self.assertEqual(len(sp["pure_negative_records"]), 2)
            self.assertGreater(sp["min_dist_km"], 5.0)
            self.assertEqual(len([e for e in sp["episodes"] if e["k"] == 1]), 5)
            self.assertEqual(len([e for e in sp["episodes"] if e["k"] == 3]), 5)

    def test_step1_4layer_mean_l2_norm(self) -> None:
        """Step 1 acceptance: 4-layer mean + channel-wise L2 norm produces unit-norm tokens."""
        layers = [torch.randn(1, 64, 8, 8) for _ in range(4)]
        out = _l2_mean_layers(layers)
        self.assertEqual(tuple(out.shape), (64, 8, 8))
        norms = out.norm(dim=0)
        self.assertTrue(torch.allclose(norms, torch.ones_like(norms), atol=1e-5))

    def test_step2_single_factor_table1_decoupling(self) -> None:
        """Step 2 acceptance: Table 1 S0->S6 strictly decouples CoreBank (S3) from SupportCalib (S4)."""
        pipes = build_table1_pipelines()
        c0 = pipes["S0_B0_32_Base"].cfg
        c1 = pipes["S1_DualScale_64"].cfg
        c2 = pipes["S2_MidFusion"].cfg
        c3 = pipes["S3_CoreBank"].cfg
        c4 = pipes["S4_SupportCalib_M1"].cfg
        c5 = pipes["S5_M2_GIIR"].cfg
        c6 = pipes["S6_M3A_Aff"].cfg

        self.assertFalse(c0.use_64)
        self.assertTrue(c1.use_64 and not c1.use_mid_fusion)
        self.assertTrue(c2.use_mid_fusion and not c2.kge2_use_core and not c2.calib_v2)
        # S3 ONLY enables CoreBank + top2_soft; calib_v2 stays False!
        self.assertTrue(c3.kge2_use_core and c3.shot_mode == "top2_soft" and not c3.calib_v2)
        # S4 ONLY enables SupportCalib (calib_v2)
        self.assertTrue(c4.calib_v2 and not c4.use_self_rescue and not c4.use_affinity)
        self.assertTrue(c5.use_self_rescue and not c5.use_affinity)
        self.assertTrue(c6.use_affinity)

    def test_step2_pbdc_unified_bit_identical_and_single_factor_ablations(self) -> None:
        """Step 2 acceptance: PBDCUnifiedConfig matches production PBDC bit-for-bit & all I3a/b/c/I4a/b/I5 switches work."""
        rgb, _, m0, prob = _make_synthetic_pv_scene()
        prod = refine_mask_pbdc(m0, rgb, prob, k_shots=5, cfg=PBDCConfig(enabled=True))
        unif = refine_mask_pbdc_unified(m0, rgb, prob, k_shots=5, cfg=PBDCUnifiedConfig(enabled=True))
        self.assertTrue(np.array_equal(prod["mask"], unif["mask"]))

        specs = build_pbdc_ablation_specs()
        names = [n for n, _ in specs]
        self.assertEqual(
            names,
            [
                "S7_Full_CorePV",
                "I3a_wo_CrossScale_Coh",
                "I3b_wo_Proto_Asym",
                "I3c_Undirected_Grad",
                "I4a_wo_Color_Res_Rcol",
                "I4b_wo_Sem_Res_Rsem",
                "I5_wo_Block_TopoFB",
            ],
        )
        for name, cfg in specs:
            out = refine_mask_pbdc_unified(m0, rgb, prob, k_shots=5, cfg=cfg)
            self.assertEqual(out["mask"].shape, (512, 512), msg=f"Failed shape for {name}")
            self.assertEqual(out["mask"].dtype, bool, msg=f"Failed dtype for {name}")

        prof = extract_normal_profile_demo(m0, rgb, prob)
        self.assertIsNotNone(prof)
        assert prof is not None
        self.assertEqual(len(prof["d_grid"]), len(prof["e_bnd_mean"]))

    def test_step2_table3_same_input_postproc_baselines(self) -> None:
        """Step 2 acceptance: Morphology, Guided Filter, DenseCRF/Bilateral (honest naming), GrabCut all work."""
        rgb, _, _, prob = _make_synthetic_pv_scene()
        has_crf, label = probe_pydensecrf()
        self.assertIn(label, ("DenseCRF", "Bilateral_Filter"))
        self.assertEqual(has_crf, label == "DenseCRF")

        m_morph = refine_morphology(prob)
        m_guided = refine_guided_filter(prob, rgb)
        m_crf, lbl2 = refine_densecrf_or_bilateral(prob, rgb)
        m_gc = refine_grabcut(prob, rgb)
        self.assertEqual(lbl2, label)
        for m in (m_morph, m_guided, m_crf, m_gc):
            self.assertEqual(m.shape, (512, 512))
            self.assertEqual(m.dtype, bool)

    def test_metrics_site_macro_pure_neg_and_10k_bootstrap(self) -> None:
        """Metrics acceptance: equal site weighting, pure-neg FP isolation, 10,000-resample paired bootstrap."""
        gt = np.zeros((512, 512), dtype=np.uint8)
        gt[100:200, 100:200] = 1
        pred_good = gt > 0
        pred_bad = np.zeros((512, 512), dtype=bool)
        pred_bad[100:150, 100:200] = True
        prob = pred_good.astype(np.float32)

        # Site A has 4 identical bad images; Site B has 1 good image -> site-macro must average (SiteA + SiteB)/2!
        q_recs = [
            {"id": f"A{i}", "site": "SITE_A", "scene_type": "Ground", "target_fraction": 0.04, "mask": gt}
            for i in range(4)
        ] + [
            {"id": "B0", "site": "SITE_B", "scene_type": "Rooftop", "target_fraction": 0.04, "mask": gt}
        ]
        neg_recs = [{"id": "N0", "site": "NEG_0", "scene_type": "Ground", "target_fraction": 0.0, "mask": np.zeros((512, 512), dtype=np.uint8)}]
        preds_cand = {f"A{i}": pred_good for i in range(4)} | {"B0": pred_good, "N0": np.zeros((512, 512), dtype=bool)}
        preds_ref = {f"A{i}": pred_bad for i in range(4)} | {"B0": pred_good, "N0": pred_bad}
        probs = {k: prob for k in preds_cand}

        ep_c = [evaluate_episode_unified(q_recs, preds_cand, probs, pure_neg_records=neg_recs) for _ in range(5)]
        ep_r = [evaluate_episode_unified(q_recs, preds_ref, probs, pure_neg_records=neg_recs) for _ in range(5)]
        agg_c = aggregate_episodes_unified(ep_c, expected_episodes=5)
        agg_r = aggregate_episodes_unified(ep_r, expected_episodes=5)

        self.assertAlmostEqual(agg_c["macro"]["dice"], 1.0, places=5)
        # Site A Dice = 2/3, Site B Dice = 1.0 -> Site-Macro = (2/3 + 1)/2 = 5/6 (NOT image-macro 11/15!)
        self.assertAlmostEqual(agg_r["macro"]["dice"], (2.0 / 3.0 + 1.0) / 2.0, places=4)
        self.assertAlmostEqual(agg_c["pure_negative"]["mean_fp_area"], 0.0, places=6)
        self.assertGreater(agg_r["pure_negative"]["mean_fp_area"], 0.01)

        comp = compare_methods_paired_bootstrap(agg_c, agg_r, n_boot=10000)
        self.assertEqual(comp["n_boot"], 10000)
        self.assertGreater(comp["dice"]["mean_delta"], 0.15)
        self.assertLessEqual(comp["dice"]["ci95"][0], comp["dice"]["mean_delta"])
        self.assertGreaterEqual(comp["dice"]["ci95"][1], comp["dice"]["mean_delta"])

    def test_kaggle_kernels_and_figure_generator(self) -> None:
        """Steps 1-6 Kaggle metadata & Figure Generator end-to-end smoke acceptance."""
        k_root = REPO_ROOT / "tgrs_unified_suite" / "kaggle"
        expected_kernels = [
            "step1_audit_persam_gpu",
            "step2_pv08_ablation_gpu",
            "step3_pv08_ext_all7_gpu",
            "step4_pv01_ext_all7_gpu",
            "step5a_pv03_ext_batch1_gpu",
            "step5b_pv03_ext_batch2_gpu",
            "step6_sensitivity_gpu",
        ]
        for kd in expected_kernels:
            meta_p = k_root / kd / "kernel-metadata.json"
            self.assertTrue(meta_p.is_file(), f"Missing {meta_p}")
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            self.assertTrue((k_root / kd / meta["code_file"]).is_file())
            self.assertIn("louisdelignac/pv-segmentation-from-satellite-and-aerial-imagery", meta["dataset_sources"])
            self.assertIn("zh0416/dinov3-sat-geovit-l-14-336", meta["dataset_sources"])

        # Smoke test Figure Generator (Fig. 2, 3, 4, 6, A1)
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            rgb, gt, m0, prob = _make_synthetic_pv_scene()
            prof = extract_normal_profile_demo(m0, rgb, prob)
            assert prof is not None
            p2_json = td / "prof.json"
            write_json(p2_json, prof)
            self.assertTrue(plot_fig2_normal_profiles(p2_json, p2_json, td / "fig2.png").is_file())

            fake_s2 = {
                "meta": {"table3_crf_label": "Bilateral_Filter"},
                "methods": {
                    st: {
                        k: {"macro": {"dice": 0.70 + 0.02 * i, "boundary_f1": 0.30 + 0.04 * i}}
                        for k in ("1", "3", "5")
                    }
                    for i, st in enumerate(
                        [
                            "S0_B0_32_Base",
                            "S1_DualScale_64",
                            "S2_MidFusion",
                            "S3_CoreBank",
                            "S4_SupportCalib_M1",
                            "S5_M2_GIIR",
                            "S6_M3A_Aff",
                            "S7_Full_CorePV",
                        ]
                    )
                },
            }
            s2_json = td / "s2.json"
            write_json(s2_json, fake_s2)
            self.assertTrue(plot_fig3_stepwise_ablation(s2_json, td / "fig3.png").is_file())

            npz_p = td / "case0.npz"
            np.savez_compressed(
                npz_p,
                rgb=rgb,
                gt=gt.astype(np.uint8),
                m_s5=m0.astype(np.uint8),
                m_morph=m0.astype(np.uint8),
                m_guided=m0.astype(np.uint8),
                m_crf=m0.astype(np.uint8),
                m_grabcut=m0.astype(np.uint8),
                m_deform=m0.astype(np.uint8),
                m_s7=gt.astype(np.uint8),
            )
            self.assertTrue(plot_fig4_same_input_postproc([npz_p], "Bilateral_Filter", td / "fig4.png").is_file())

            fake_ext = {
                "methods": {
                    m: {"5": {"scenes": {"Ground": {"dice": 0.85}, "Rooftop": {"dice": 0.78}}}}
                    for m in ("A0_B0_32_Ref", "CorePV_Full_S7")
                }
            }
            ext_json = td / "ext.json"
            write_json(ext_json, fake_ext)
            self.assertTrue(plot_fig6_scene_breakdown({"PV08": ext_json}, td / "fig6.png").is_file())

            fake_s6 = {
                "sweeps": {
                    p: [{"value": v, "dice": 0.85, "boundary_f1": 0.60} for v in (0.1, 0.3, 0.5)]
                    for p in ("lambda_mid", "core_purity", "qsc_weight", "aff_eta", "w_sem", "max_shift_r")
                }
            }
            s6_json = td / "s6.json"
            write_json(s6_json, fake_s6)
            self.assertTrue(plot_fig_a1_sensitivity(s6_json, td / "fig_a1.png").is_file())


if __name__ == "__main__":
    unittest.main()
