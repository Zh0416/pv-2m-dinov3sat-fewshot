from __future__ import annotations

import json
import math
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
    INTERNAL_ABLATION_TIER,
    TIER_SPECS,
    build_tier_split_lock,
    cluster_geo_sites,
    haversine_km,
    load_rgb_native_1024_and_512,
    min_great_circle_km,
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
    refine_mask_pbdc_multi_specs,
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
import tgrs_unified_suite.experiments.run_step6_sensitivity as step6_mod
from tgrs_unified_suite.figures.generate_tgrs_figures import (
    plot_fig2_normal_profiles,
    plot_fig3_stepwise_ablation,
    plot_fig4_same_input_postproc,
    plot_fig6_scene_breakdown,
    plot_fig_a1_sensitivity,
)


def _make_synthetic_pv_scene(hw: int = 512) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    rgb = rng.integers(110, 140, size=(hw, hw, 3), dtype=np.uint8)
    gt = np.zeros((hw, hw), dtype=bool)
    gt[120:260, 140:320] = True
    rgb[gt] = np.array([25, 45, 95], dtype=np.uint8)
    rgb[185:187, 140:320] = np.array([210, 210, 210], dtype=np.uint8)

    m0 = np.zeros((hw, hw), dtype=bool)
    m0[123:257, 143:317] = True
    prob = np.where(m0, 0.82, 0.15).astype(np.float32)
    prob[118:124, 140:320] = 0.45
    return rgb, gt, m0, prob


class TestTGRSUnifiedSuiteAcceptance(unittest.TestCase):
    def test_four_tiers_definition_and_internal_ablation_target(self) -> None:
        """Verify exact 4 external tiers (PV01_Rooftop, PV03_Ground, PV03_Rooftop, PV08_Ground) & internal tier."""
        self.assertEqual(
            tuple(TIER_SPECS.keys()),
            ("PV01_Rooftop", "PV03_Ground", "PV03_Rooftop", "PV08_Ground"),
        )
        self.assertEqual(INTERNAL_ABLATION_TIER, "PV08_Ground")
        self.assertEqual(TIER_SPECS["PV08_Ground"]["subdirs"], (("PV08_Ground", "Ground"),))
        self.assertEqual(TIER_SPECS["PV03_Rooftop"]["subdirs"], (("PV03_Rooftop", "Rooftop"),))
        self.assertEqual(len(TIER_SPECS["PV03_Ground"]["subdirs"]), 5)

    def test_review_p1_step6_worker_receives_w_sem_and_max_shift_r(self) -> None:
        """Regression [P1 #1]: Step 6 _pbdc_sensitivity_worker receives explicit w_sem & max_shift_r (not defaults)."""
        rgb = np.full((512, 512, 3), 135, dtype=np.uint8)
        rgb[118:262, 138:322] = np.array([20, 40, 95], dtype=np.uint8)  # true PV edge extends 5px outside m0
        m0 = np.zeros((512, 512), dtype=bool)
        m0[123:257, 143:317] = True
        # Low exterior probability (0.05) -> strong semantic resistance when w_sem is high, zero when w_sem=0!
        prob = np.where(m0, 0.85, 0.05).astype(np.float32)

        step6_mod._FW_RGB_BY_ID = {"q0": rgb}
        p_f16 = prob.astype(np.float16)

        _, m_wsem_zero = step6_mod._pbdc_sensitivity_worker(
            ("q0", m0, p_f16, PBDCUnifiedConfig(enabled=True, w_sem=0.0, max_shift_r=6), 5)
        )
        _, m_wsem_high = step6_mod._pbdc_sensitivity_worker(
            ("q0", m0, p_f16, PBDCUnifiedConfig(enabled=True, w_sem=2.5, max_shift_r=6), 5)
        )
        self.assertGreater(int(m_wsem_zero.sum()), int(m_wsem_high.sum()))

        _, m_r2 = step6_mod._pbdc_sensitivity_worker(
            ("q0", m0, p_f16, PBDCUnifiedConfig(enabled=True, w_sem=0.0, max_shift_r=2, candidate_shifts=tuple(range(-2, 3))), 5)
        )
        _, m_r6 = step6_mod._pbdc_sensitivity_worker(
            ("q0", m0, p_f16, PBDCUnifiedConfig(enabled=True, w_sem=0.0, max_shift_r=6, candidate_shifts=tuple(range(-6, 7))), 5)
        )
        self.assertGreater(int(m_r6.sum()), int(m_r2.sum()))

    def test_review_p1_negative_geo_isolation_and_essd_empty_exclusion(self) -> None:
        """Regression [P1 #2]: 0 km negative tile next to support is NEVER allowed into query evaluation."""
        with tempfile.TemporaryDirectory() as tmp:
            essd_root = Path(tmp)
            g_dir = essd_root / "PV08" / "PV08_Ground"
            g_dir.mkdir(parents=True)

            # Create 12 positive sites (>20 km apart); Site 0 has 7 tiles (>5) to verify ZERO truncation!
            first_sup_coord = None
            for s in range(12):
                n_tiles = 7 if s == 0 else 1
                for t in range(n_tiles):
                    lat_i = 300000 + s * 2500 + t
                    lon_i = 1200000 + s * 2500
                    stem = f"PV08_{lat_i}_{lon_i}"
                    img = np.full((1024, 1024, 3), 100, dtype=np.uint8)
                    img[0, 0] = [17, 29, 43]
                    Image.fromarray(img).save(g_dir / f"{stem}.bmp")
                    msk = np.zeros((1024, 1024), dtype=np.uint8)
                    msk[200:500, 200:500] = 255
                    Image.fromarray(msk).save(g_dir / f"{stem}_label.bmp")
                    if s == 1 and t == 0:
                        first_sup_coord = (lat_i, lon_i)

            rgb1024, _ = load_rgb_native_1024_and_512(g_dir / "PV08_300000_1200000.bmp")
            self.assertTrue(np.array_equal(rgb1024[0, 0], np.array([17, 29, 43], dtype=np.uint8)))

            # First get default ESSD split to know exact support site coordinates
            sp_base = build_tier_split_lock("PV08_Ground", essd_root, episodes_per_k=5, k_values=(1, 3, 5))
            sup_rec = next(r for r in sp_base["records"] if r["partition"] == "support_pool")
            sup_lat_i = int(round(sup_rec["lat"] * 10000))
            sup_lon_i = int(round(sup_rec["lon"] * 10000))

            # Add ONE 0 km empty-GT tile co-located with support (+1 integer = ~11 meters away!)
            # and ONE far-away (>50 km) empty-GT tile.
            for stem in (f"PV08_{sup_lat_i + 1}_{sup_lon_i}", "PV08_395000_1295000"):
                Image.fromarray(np.full((1024, 1024, 3), 90, dtype=np.uint8)).save(g_dir / f"{stem}.bmp")
                Image.fromarray(np.zeros((1024, 1024), dtype=np.uint8)).save(g_dir / f"{stem}_label.bmp")

            # Mode A (ESSD default allow_pure_negatives=False): ALL empty masks excluded!
            sp_essd = build_tier_split_lock("PV08_Ground", essd_root, episodes_per_k=5, k_values=(1, 3, 5))
            self.assertEqual(sp_essd["positive_images"], 18)  # 7 + 11 = 18 (zero truncation)
            self.assertEqual(sp_essd["pure_negative_query_images"], 0)
            self.assertEqual(sp_essd["excluded_empty_gt_images"], 2)
            # Verify all 5 K=5 episodes are distinct combinations
            k5_eps = [tuple(e["support_ids"]) for e in sp_essd["episodes"] if e["k"] == 5]
            self.assertEqual(len(set(k5_eps)), 5)

            # Mode B (allow_pure_negatives=True): 0 km negative next to support MUST be excluded; far negative kept!
            sp_neg = build_tier_split_lock(
                "PV08_Ground", essd_root, episodes_per_k=5, k_values=(1, 3, 5), allow_pure_negatives=True
            )
            self.assertEqual(sp_neg["pure_negative_query_images"], 1)
            self.assertEqual(sp_neg["pure_negative_records"][0]["id"], "Ground_PV08_395000_1295000")
            sup_coords = [(r["lat"], r["lon"]) for r in sp_neg["records"] if r["partition"] == "support_pool"]
            neg_coords = [(r["lat"], r["lon"]) for r in sp_neg["pure_negative_records"]]
            self.assertGreater(min_great_circle_km(sup_coords, neg_coords), 5.0)

    def test_review_p2_spherical_clustering_at_high_latitude(self) -> None:
        """Regression [P2 #3]: Points 4.940 km apart East-West at 40 deg N MUST cluster together at 5.0 km."""
        lat = 40.0
        # At 40 deg N, 1 deg lon ~= 85.176 km -> dlon = 0.0580 deg gives ~4.940 km (< 5.0 km)
        dlon_inside = 4.940 / (111.1949 * math.cos(math.radians(lat)))
        d_inside = haversine_km(lat, 116.0, lat, 116.0 + dlon_inside)
        self.assertLess(d_inside, 5.0)
        self.assertGreater(d_inside, 4.90)

        labs_in = cluster_geo_sites(np.array([lat, lat]), np.array([116.0, 116.0 + dlon_inside]), cluster_km=5.0)
        self.assertEqual(len(np.unique(labs_in)), 1, "4.940 km pair at 40N was wrongly split into 2 sites!")

        dlon_outside = 5.060 / (111.1949 * math.cos(math.radians(lat)))
        labs_out = cluster_geo_sites(np.array([lat, lat]), np.array([116.0, 116.0 + dlon_outside]), cluster_km=5.0)
        self.assertEqual(len(np.unique(labs_out)), 2)

    def test_review_p2_small_target_recall_is_site_macro(self) -> None:
        """Regression [P2 #4]: Site A (4 small imgs, rec=0) + Site B (1 small img, rec=1) -> Sm<5R = 0.50 (not 0.20)."""
        gt = np.zeros((512, 512), dtype=np.uint8)
        gt[10:60, 10:60] = 1  # area = 2500 / 262144 ~= 0.95% (< 5%)
        m_zero = np.zeros((512, 512), dtype=bool)
        m_one = gt > 0
        prob = m_one.astype(np.float32)

        q_recs = [
            {"id": f"A{i}", "site": "SITE_A", "scene_type": "Ground", "target_fraction": 0.01, "mask": gt}
            for i in range(4)
        ] + [
            {"id": "B0", "site": "SITE_B", "scene_type": "Ground", "target_fraction": 0.01, "mask": gt}
        ]
        preds = {f"A{i}": m_zero for i in range(4)} | {"B0": m_one}
        probs = {k: prob for k in preds}

        eps = [evaluate_episode_unified(q_recs, preds, probs) for _ in range(5)]
        agg = aggregate_episodes_unified(eps, expected_episodes=5)
        self.assertAlmostEqual(agg["macro"]["small_lt5pct_recall"], 0.50, places=6)

        # Also check 10,000-resample paired bootstrap on small_lt5pct_recall
        preds_hi = {k: m_one for k in preds}
        agg_hi = aggregate_episodes_unified(
            [evaluate_episode_unified(q_recs, preds_hi, probs) for _ in range(5)], expected_episodes=5
        )
        comp = compare_methods_paired_bootstrap(agg_hi, agg, n_boot=10000)
        self.assertEqual(comp["n_boot"], 10000)
        self.assertAlmostEqual(comp["small_lt5pct_recall_delta"], 0.50, places=6)

    def test_step2_single_factor_decoupling_pbdc_and_postproc(self) -> None:
        """Step 2 acceptance: Table 1 decoupling, PBDC bit-identical & single-factor switches, Table 3 baselines."""
        pipes = build_table1_pipelines()
        self.assertTrue(pipes["S3_CoreBank"].cfg.kge2_use_core and not pipes["S3_CoreBank"].cfg.calib_v2)
        self.assertTrue(pipes["S4_SupportCalib_M1"].cfg.calib_v2 and not pipes["S4_SupportCalib_M1"].cfg.use_self_rescue)

        rgb, _, m0, prob = _make_synthetic_pv_scene()
        prod = refine_mask_pbdc(m0, rgb, prob, k_shots=5, cfg=PBDCConfig(enabled=True))
        unif = refine_mask_pbdc_unified(m0, rgb, prob, k_shots=5, cfg=PBDCUnifiedConfig(enabled=True))
        self.assertTrue(np.array_equal(prod["mask"], unif["mask"]))

        specs = build_pbdc_ablation_specs()
        multi_masks, _ = refine_mask_pbdc_multi_specs(m0, rgb, prob, k_shots=5, specs=specs)
        for name, cfg in specs:
            out = refine_mask_pbdc_unified(m0, rgb, prob, k_shots=5, cfg=cfg)
            self.assertEqual(out["mask"].shape, (512, 512), msg=name)
            self.assertTrue(np.array_equal(out["mask"], multi_masks[name]), msg=f"Multi-spec mismatch on {name}")

        layers = [torch.randn(1, 64, 8, 8) for _ in range(4)]
        out_l2 = _l2_mean_layers(layers)
        self.assertTrue(torch.allclose(out_l2.norm(dim=0), torch.ones(8, 8), atol=1e-5))

        _, label = probe_pydensecrf()
        self.assertIn(label, ("DenseCRF", "Bilateral_Filter"))
        for m in (
            refine_morphology(prob),
            refine_guided_filter(prob, rgb),
            refine_densecrf_or_bilateral(prob, rgb)[0],
            refine_grabcut(prob, rgb),
        ):
            self.assertEqual(m.shape, (512, 512))

    def test_kaggle_kernels_and_figure_generator(self) -> None:
        """Verify all 8 Kaggle GPU kernel configs (including Step 5c PV03_Rooftop) & 300-DPI figure generation."""
        k_root = REPO_ROOT / "tgrs_unified_suite" / "kaggle"
        expected_kernels = [
            "step1_audit_persam_gpu",
            "step2_pv08_ablation_gpu",
            "step3_pv08_ext_all7_gpu",
            "step4_pv01_ext_all7_gpu",
            "step5a_pv03_ext_batch1_gpu",
            "step5b_pv03_ext_batch2_gpu",
            "step5c_pv03_rooftop_ext_all7_gpu",
            "step6_sensitivity_gpu",
        ]
        for kd in expected_kernels:
            meta_p = k_root / kd / "kernel-metadata.json"
            self.assertTrue(meta_p.is_file(), f"Missing {meta_p}")
            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            self.assertEqual(meta.get("machine_shape"), "NvidiaTeslaT4")
            self.assertTrue((k_root / kd / meta["code_file"]).is_file())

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
                    st: {k: {"macro": {"dice": 0.70 + 0.02 * i, "boundary_f1": 0.30 + 0.04 * i}} for k in ("1", "3", "5")}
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
                    m: {"5": {"scenes": {"Cropland": {"dice": 0.85}, "WaterSurface": {"dice": 0.82}}}}
                    for m in ("A0_B0_32_Ref", "CorePV_Full_S7")
                }
            }
            ext_json = td / "ext.json"
            write_json(ext_json, fake_ext)
            self.assertTrue(plot_fig6_scene_breakdown({"PV03_Ground": ext_json}, td / "fig6.png").is_file())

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
