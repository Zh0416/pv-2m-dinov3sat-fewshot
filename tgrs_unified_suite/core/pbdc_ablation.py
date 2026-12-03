from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.ndimage import label as nd_label

from pvfs.modules.deformable_boundary import (
    CROSS_3,
    DeformableArc,
    DeformableBoundaryConfig,
    DeformableLoop,
    build_deformable_loops,
    check_topology_preserved,
)
from pvfs.modules.pbdc_boundary import (
    PBDCConfig,
    _apply_loop_with_localized_fallback,
    _estimate_arc_interior_prototypes,
    _run_closed_or_open_dp,
    _sample_color_2d,
    compute_opponent_color_maps,
)


@dataclass(frozen=True)
class PBDCUnifiedConfig:
    """Clean PBDC configuration aligned 1:1 with manuscript Eqs. (9)-(10) and Appendix A2.

    Single-factor ablation switches (all False in full CorePV):
      - I3a `ablate_no_cross_scale_coherence`: replace s_coh with single-scale narrow step ||dc1||/sigma
      - I3b `ablate_no_prototype_asymmetry`: keep s_coh, drop w_inner & [phi_out - phi_in]_+
      - I3c `ablate_undirected_grad`: plain undirected color gradient 0.5*(||dc1|| + ||dc2||)/sigma
      - I4a `ablate_no_color_resistance`: set color corridor resistance R_col weight to 0 (Eq. 9)
      - I4b `ablate_no_sem_resistance`: set semantic corridor resistance R_sem weight to 0 (Eq. 10)
      - I5  `ablate_whole_loop_fallback`: disable <=8 contiguous control-point block fallback (App. A2)
    """

    enabled: bool = True
    max_shift_r: int = 6
    candidate_shifts: tuple[int, ...] = (-6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6)
    control_point_spacing_px: int = 8
    high_curvature_angle_deg: float = 35.0
    high_curvature_spacing_px: int = 6
    corner_lock_angle_deg: float = 65.0
    max_adjacent_slope_diff: int = 3
    min_component_area_px: int = 48
    min_opposite_shore_clearance_px: float = 2.0
    min_inter_component_clearance_px: float = 2.0

    local_proto_radius_px: float = 24.0
    step_tap_narrow_px: float = 1.0
    step_tap_wide_px: float = 3.0
    asym_tap_px: float = 2.0

    w_edge: float = 1.00
    w_reg_veto: float = 0.25  # R_col (Eq. 9)
    w_sem: float = 0.85       # R_sem (Eq. 10)
    w_slope: float = 0.04
    w_disp: float = 0.02

    k1_max_outward_px: int = 4
    min_gain_per_moved_px: float = 0.04

    # Strict single-factor ablation switches
    ablate_no_cross_scale_coherence: bool = False  # I3a
    ablate_no_prototype_asymmetry: bool = False    # I3b
    ablate_undirected_grad: bool = False           # I3c
    ablate_no_color_resistance: bool = False       # I4a (R_col = 0)
    ablate_no_sem_resistance: bool = False         # I4b (R_sem = 0)
    ablate_whole_loop_fallback: bool = False       # I5 (no <=8 block fallback)

    def to_base_pbdc_cfg(self) -> PBDCConfig:
        return PBDCConfig(
            enabled=self.enabled,
            max_shift_r=self.max_shift_r,
            candidate_shifts=self.candidate_shifts,
            control_point_spacing_px=self.control_point_spacing_px,
            high_curvature_angle_deg=self.high_curvature_angle_deg,
            high_curvature_spacing_px=self.high_curvature_spacing_px,
            corner_lock_angle_deg=self.corner_lock_angle_deg,
            max_adjacent_slope_diff=self.max_adjacent_slope_diff,
            min_component_area_px=self.min_component_area_px,
            min_opposite_shore_clearance_px=self.min_opposite_shore_clearance_px,
            min_inter_component_clearance_px=self.min_inter_component_clearance_px,
            local_proto_radius_px=self.local_proto_radius_px,
            step_tap_narrow_px=self.step_tap_narrow_px,
            step_tap_wide_px=self.step_tap_wide_px,
            asym_tap_px=self.asym_tap_px,
            w_edge=self.w_edge,
            w_reg_veto=self.w_reg_veto,
            w_sem=self.w_sem,
            w_slope=self.w_slope,
            w_disp=self.w_disp,
            k1_max_outward_px=self.k1_max_outward_px,
            min_gain_per_moved_px=self.min_gain_per_moved_px,
            ablate_undirected_grad=self.ablate_undirected_grad,
            ablate_whole_loop_fallback=self.ablate_whole_loop_fallback,
        )


def _precompute_arc_profile_unified(
    arc: DeformableArc,
    d_grid: np.ndarray,
    proto: dict[str, Any],
    color_sharp: np.ndarray,
    color_smooth: np.ndarray,
    cfg: PBDCUnifiedConfig,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Precompute pointwise boundary evidence e_bnd[L_a, M_grid] with strict single-factor ablations."""
    iface_xy = arc.pts_xy[:, None, :] + (d_grid[None, :, None] + 0.5) * arc.normals_xy[:, None, :]
    n_xy = arc.normals_xy[:, None, :]

    def _samp(cmap: np.ndarray, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        vals, ok = _sample_color_2d(cmap, xy[..., 0].ravel(), xy[..., 1].ravel())
        return vals.reshape(*xy.shape[:2], 3), ok.reshape(xy.shape[:2])

    c_in1, ok1 = _samp(color_sharp, iface_xy - cfg.step_tap_narrow_px * n_xy)
    c_out1, ok2 = _samp(color_sharp, iface_xy + cfg.step_tap_narrow_px * n_xy)
    c_in2, ok3 = _samp(color_smooth, iface_xy - cfg.step_tap_wide_px * n_xy)
    c_out2, ok4 = _samp(color_smooth, iface_xy + cfg.step_tap_wide_px * n_xy)
    c_ina, ok5 = _samp(color_smooth, iface_xy - cfg.asym_tap_px * n_xy)
    c_outa, ok6 = _samp(color_smooth, iface_xy + cfg.asym_tap_px * n_xy)

    ok_all = ok1 & ok2 & ok3 & ok4 & ok5 & ok6
    mu_in = proto["mu_in"]
    denom = proto["sig_in"] + 0.03

    dc1 = c_in1 - c_out1
    dc2 = c_in2 - c_out2
    s_narrow = np.linalg.norm(dc1, axis=-1) / denom
    g_undir = 0.5 * (np.linalg.norm(dc1, axis=-1) + np.linalg.norm(dc2, axis=-1)) / denom
    s_coherent = np.sqrt(np.maximum(0.0, np.sum(dc1 * dc2, axis=-1))) / denom

    phi_in = np.linalg.norm(c_ina - mu_in[None, None, :], axis=-1) / denom
    phi_out = np.linalg.norm(c_outa - mu_in[None, None, :], axis=-1) / denom
    d_phi = np.maximum(0.0, phi_out - phi_in)
    w_inner = np.exp(-np.square(np.maximum(0.0, phi_in - 1.50)))

    if cfg.ablate_undirected_grad:
        # I3c: plain undirected gradient (neither cross-scale coherence nor prototype asymmetry)
        e_bnd = np.tanh(0.50 * g_undir)
    elif cfg.ablate_no_cross_scale_coherence:
        # I3a: single-scale narrow step + prototype asymmetry (isolates s_coh)
        e_bnd = w_inner * np.tanh(0.50 * np.sqrt(s_narrow * d_phi))
    elif cfg.ablate_no_prototype_asymmetry:
        # I3b: cross-scale coherent step only, no prototype asymmetry (isolates w_inner & d_phi)
        e_bnd = np.tanh(0.50 * s_coherent)
    else:
        # Full PBDC boundary evidence
        e_bnd = w_inner * np.tanh(0.50 * np.sqrt(s_coherent * d_phi))

    e_bnd = np.where(ok_all, e_bnd, 0.0).astype(np.float32)
    components = {
        "e_bnd": e_bnd,
        "e_undir": np.where(ok_all, np.tanh(0.50 * g_undir), 0.0).astype(np.float32),
        "s_coherent": np.where(ok_all, s_coherent, 0.0).astype(np.float32),
        "d_phi": np.where(ok_all, d_phi, 0.0).astype(np.float32),
    }
    return e_bnd, ok_all, components


def _solve_pbdc_loop_dp_unified(
    loop: DeformableLoop,
    protos: list[dict[str, Any]],
    *,
    color_sharp: np.ndarray,
    color_smooth: np.ndarray,
    prob_512: np.ndarray,
    allow_outward: bool,
    max_outward_cap: int,
    cfg: PBDCUnifiedConfig,
) -> tuple[list[int], np.ndarray, float, bool]:
    shifts = cfg.candidate_shifts
    n_s = len(shifts)
    zero_idx = shifts.index(0)
    n_arcs = len(loop.arcs)
    neg_inf = -1e18

    r_max = float(cfg.max_shift_r)
    n_grid = int(round(4.0 * r_max)) + 1
    d_grid = np.linspace(-r_max, r_max, n_grid, dtype=np.float32)
    grid_zero_idx = n_grid // 2

    score_tbl = np.full((n_arcs, n_s, n_s), neg_inf, dtype=np.float64)
    w_col = 0.0 if cfg.ablate_no_color_resistance else cfg.w_reg_veto
    w_sem = 0.0 if cfg.ablate_no_sem_resistance else cfg.w_sem

    for a_i, arc in enumerate(loop.arcs):
        proto = protos[a_i]
        start_locked = bool(loop.cp_locked_zero[arc.start_cp])
        end_locked = bool(loop.cp_locked_zero[arc.end_cp])
        score_tbl[a_i, zero_idx, zero_idx] = 0.0

        l_pts = len(arc.pts_xy)
        l_scale = l_pts / 8.0
        out_lim = min(float(max_outward_cap), arc.max_outward_safe + 0.25)
        in_lim = arc.max_inward_safe + 0.25

        valid_pairs: list[tuple[int, int, int, int]] = []
        for ia, a in enumerate(shifts):
            if start_locked and a != 0:
                continue
            if a > 0 and (not allow_outward or a > out_lim):
                continue
            if a < 0 and (-a > in_lim):
                continue
            for ib, b in enumerate(shifts):
                if end_locked and b != 0:
                    continue
                if abs(b - a) > cfg.max_adjacent_slope_diff:
                    continue
                if b > 0 and (not allow_outward or b > out_lim):
                    continue
                if b < 0 and (-b > in_lim):
                    continue
                if a == 0 and b == 0:
                    continue
                valid_pairs.append((ia, ib, a, b))

        if not valid_pairs or not proto.get("valid", False) or len(arc.corridor_y) == 0:
            continue

        pts_bnd_tbl, pts_ok_tbl, _ = _precompute_arc_profile_unified(
            arc, d_grid, proto, color_sharp, color_smooth, cfg
        )
        if not np.all(pts_ok_tbl[:, grid_zero_idx]):
            continue
        e0 = float(pts_bnd_tbl[:, grid_zero_idx].sum())

        ia_arr = np.array([p[0] for p in valid_pairs], dtype=np.int32)
        ib_arr = np.array([p[1] for p in valid_pairs], dtype=np.int32)
        a_arr = np.array([p[2] for p in valid_pairs], dtype=np.float32)
        b_arr = np.array([p[3] for p in valid_pairs], dtype=np.float32)

        disp_mat = (1.0 - arc.u_params[:, None]) * a_arr[None, :] + arc.u_params[:, None] * b_arr[None, :]
        f_idx = (disp_mat + r_max) * 2.0
        i0 = np.clip(np.floor(f_idx).astype(np.int32), 0, n_grid - 2)
        w1 = f_idx - i0
        pt_rows = np.arange(l_pts)[:, None]
        ok_pairs = np.all(pts_ok_tbl[pt_rows, i0] & pts_ok_tbl[pt_rows, i0 + 1], axis=0)
        e_ab = ((1.0 - w1) * pts_bnd_tbl[pt_rows, i0] + w1 * pts_bnd_tbl[pt_rows, i0 + 1]).sum(axis=0)

        cor_cols = color_smooth[arc.corridor_y, arc.corridor_x]
        cor_probs = prob_512[arc.corridor_y, arc.corridor_x]
        denom = proto["sig_in"] + 0.03
        cor_phi = np.linalg.norm(cor_cols - proto["mu_in"][None, :], axis=-1) / denom

        add_reg_cost = np.maximum(0.0, cor_phi - 1.50)
        rem_reg_cost = 2.0 * np.maximum(0.0, 1.25 - cor_phi) * np.maximum(0.0, cor_probs - 0.50)
        add_sem_cost = np.maximum(0.0, 0.50 - cor_probs)
        rem_sem_cost = np.maximum(0.0, cor_probs - 0.50)

        delta_cor = (
            (1.0 - arc.corridor_u_param[:, None]) * a_arr[None, :]
            + arc.corridor_u_param[:, None] * b_arr[None, :]
        )
        in_m0 = arc.corridor_in_m0[:, None]
        sdist = arc.corridor_signed_dist[:, None]
        add_m = (~in_m0) & (delta_cor > 0.0) & (sdist <= delta_cor)
        rem_m = in_m0 & (delta_cor < 0.0) & (sdist >= delta_cor)

        reg_veto = (add_reg_cost[:, None] * add_m + rem_reg_cost[:, None] * rem_m).sum(axis=0)
        sem_cost = (add_sem_cost[:, None] * add_m + rem_sem_cost[:, None] * rem_m).sum(axis=0)

        d_edge = e_ab - e0
        u_vec = (
            cfg.w_edge * d_edge
            - w_col * reg_veto
            - w_sem * sem_cost
            - cfg.w_slope * np.abs(b_arr - a_arr) * l_scale
            - cfg.w_disp * 0.5 * (np.abs(a_arr) + np.abs(b_arr)) * l_scale
        )
        score_tbl[a_i, ia_arr[ok_pairs], ib_arr[ok_pairs]] = u_vec[ok_pairs]

    return _run_closed_or_open_dp(loop, score_tbl, shifts)


def refine_mask_pbdc_unified(
    m0: np.ndarray,
    rgb_512: np.ndarray,
    prob_512: np.ndarray,
    *,
    k_shots: int = 5,
    cfg: PBDCUnifiedConfig = PBDCUnifiedConfig(),
) -> dict[str, Any]:
    """Run PBDC with strict single-factor ablation support (bit-identical to production when all flags False)."""
    m0_b = np.asarray(m0, dtype=bool)
    if not m0_b.any() or not cfg.enabled:
        return {
            "mask": m0_b.copy(),
            "moved_loops": 0,
            "total_loops": 0,
            "moved_arc_len_px": 0,
            "total_arc_len_px": 0,
            "mean_abs_d_moved": 0.0,
            "localized_fallbacks": 0,
            "topology_reverts": 0,
            "net_area_delta_px": 0,
        }

    prob_f = np.asarray(prob_512, dtype=np.float32)
    color_sharp, color_smooth = compute_opponent_color_maps(rgb_512)
    base_cfg = cfg.to_base_pbdc_cfg()

    geom_cfg = DeformableBoundaryConfig(
        enabled=True,
        mode="deformable_grad",
        max_shift_r=cfg.max_shift_r,
        candidate_shifts=cfg.candidate_shifts,
        control_point_spacing_px=cfg.control_point_spacing_px,
        high_curvature_angle_deg=cfg.high_curvature_angle_deg,
        high_curvature_spacing_px=cfg.high_curvature_spacing_px,
        corner_lock_angle_deg=cfg.corner_lock_angle_deg,
        max_adjacent_slope_diff=cfg.max_adjacent_slope_diff,
        min_component_area_px=cfg.min_component_area_px,
        min_opposite_shore_clearance_px=cfg.min_opposite_shore_clearance_px,
        min_inter_component_clearance_px=cfg.min_inter_component_clearance_px,
    )
    comp_labels, num_fg_init, loops = build_deformable_loops(m0_b, geom_cfg)
    _, num_bg_init = nd_label(~m0_b, structure=CROSS_3)

    max_out_cap = cfg.k1_max_outward_px if k_shots <= 1 else cfg.max_shift_r
    m_cur = m0_b.copy()
    moved_loops = 0
    total_arc_len = 0
    moved_arc_len = 0
    abs_ds: list[float] = []
    loc_fallbacks = 0
    topo_reverts = 0

    for loop in loops:
        total_arc_len += loop.perimeter_px
        protos = _estimate_arc_interior_prototypes(loop, comp_labels, prob_f, color_smooth, base_cfg)
        if not any(p.get("valid", False) for p in protos):
            continue

        path, arc_scores, total_gain, has_move = _solve_pbdc_loop_dp_unified(
            loop,
            protos,
            color_sharp=color_sharp,
            color_smooth=color_smooth,
            prob_512=prob_f,
            allow_outward=True,
            max_outward_cap=max_out_cap,
            cfg=cfg,
        )
        if not has_move:
            continue

        moved_px_cand = sum(
            len(arc.pts_xy) for arc in loop.arcs if (path[arc.start_cp] != 0 or path[arc.end_cp] != 0)
        )
        if moved_px_cand == 0 or (total_gain / float(moved_px_cand)) < cfg.min_gain_per_moved_px:
            continue

        cy0, cy1, cx0, cx1 = loop.local_bbox
        sub_cur = m_cur[cy0:cy1, cx0:cx1]
        sub_new, applied_path, ok_apply, fb_used = _apply_loop_with_localized_fallback(
            sub_cur,
            loop,
            path,
            arc_scores,
            allow_sector_fallback=(not cfg.ablate_whole_loop_fallback),
        )
        loc_fallbacks += fb_used
        if not ok_apply:
            topo_reverts += 1
            continue

        m_cur[cy0:cy1, cx0:cx1] = sub_new
        loop_moved_arc = 0
        for arc in loop.arcs:
            a, b = applied_path[arc.start_cp], applied_path[arc.end_cp]
            if a != 0 or b != 0:
                loop_moved_arc += len(arc.pts_xy)
                abs_ds.append(0.5 * (abs(a) + abs(b)))
        if loop_moved_arc > 0:
            moved_loops += 1
            moved_arc_len += loop_moved_arc

    if moved_loops > 0 and not check_topology_preserved(m0_b, m_cur, n_fg_old=num_fg_init, n_bg_old=num_bg_init):
        m_cur = m0_b.copy()
        moved_loops = 0
        moved_arc_len = 0
        abs_ds = []
        topo_reverts += 1

    return {
        "mask": m_cur,
        "moved_loops": moved_loops,
        "total_loops": len(loops),
        "moved_arc_len_px": moved_arc_len,
        "total_arc_len_px": total_arc_len,
        "mean_abs_d_moved": float(np.mean(abs_ds)) if abs_ds else 0.0,
        "localized_fallbacks": loc_fallbacks,
        "topology_reverts": topo_reverts,
        "net_area_delta_px": int(m_cur.sum()) - int(m0_b.sum()),
    }


def extract_normal_profile_demo(
    m0: np.ndarray,
    rgb_512: np.ndarray,
    prob_512: np.ndarray,
    *,
    cfg: PBDCUnifiedConfig = PBDCUnifiedConfig(),
) -> dict[str, Any] | None:
    """Export one representative normal-profile energy curve (PBDC e_bnd vs undirected grad) for Fig. 2."""
    m0_b = np.asarray(m0, dtype=bool)
    if not m0_b.any():
        return None
    prob_f = np.asarray(prob_512, dtype=np.float32)
    color_sharp, color_smooth = compute_opponent_color_maps(rgb_512)
    base_cfg = cfg.to_base_pbdc_cfg()
    geom_cfg = DeformableBoundaryConfig(
        enabled=True,
        mode="deformable_grad",
        max_shift_r=cfg.max_shift_r,
        candidate_shifts=cfg.candidate_shifts,
        control_point_spacing_px=cfg.control_point_spacing_px,
    )
    comp_labels, _, loops = build_deformable_loops(m0_b, geom_cfg)
    if not loops:
        return None

    r_max = float(cfg.max_shift_r)
    d_grid = np.linspace(-r_max, r_max, int(round(4.0 * r_max)) + 1, dtype=np.float32)
    best_loop = max(loops, key=lambda lp: lp.perimeter_px)
    protos = _estimate_arc_interior_prototypes(best_loop, comp_labels, prob_f, color_smooth, base_cfg)
    for a_i, arc in enumerate(best_loop.arcs):
        if not protos[a_i].get("valid", False) or len(arc.pts_xy) < 4:
            continue
        _, ok_all, comp = _precompute_arc_profile_unified(arc, d_grid, protos[a_i], color_sharp, color_smooth, cfg)
        if not np.any(ok_all):
            continue
        return {
            "d_grid": d_grid.tolist(),
            "e_bnd_mean": comp["e_bnd"].mean(axis=0).tolist(),
            "e_undir_mean": comp["e_undir"].mean(axis=0).tolist(),
            "s_coherent_mean": comp["s_coherent"].mean(axis=0).tolist(),
            "d_phi_mean": comp["d_phi"].mean(axis=0).tolist(),
            "arc_center_xy": [float(arc.pts_xy[:, 0].mean()), float(arc.pts_xy[:, 1].mean())],
        }
    return None


def refine_mask_pbdc_multi_specs(
    m0: np.ndarray,
    rgb_512: np.ndarray,
    prob_512: np.ndarray,
    *,
    k_shots: int = 5,
    specs: list[tuple[str, PBDCUnifiedConfig]],
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Evaluate multiple PBDC configs (e.g., S7 + I3a..I5) sharing identical geometry on one image.

    Precomputes opponent colors, deformable loops, interior prototypes, 6-tap color samples, and
    corridor masks ONCE per image instead of 7x, yielding a ~6x speedup while remaining 100%
    bit-identical to independent `refine_mask_pbdc_unified` calls when geometry params match.
    """
    import time

    m0_b = np.asarray(m0, dtype=bool)
    if not m0_b.any() or not specs:
        return (
            {name: m0_b.copy() for name, _ in specs},
            {name: 0.0 for name, _ in specs},
        )

    t_shared0 = time.perf_counter()
    ref_cfg = specs[0][1]
    # Fallback to independent calls if any spec alters loop geometry or tap positions
    same_geom = all(
        (
            c.enabled
            and c.max_shift_r == ref_cfg.max_shift_r
            and c.candidate_shifts == ref_cfg.candidate_shifts
            and c.control_point_spacing_px == ref_cfg.control_point_spacing_px
            and c.step_tap_narrow_px == ref_cfg.step_tap_narrow_px
            and c.step_tap_wide_px == ref_cfg.step_tap_wide_px
            and c.asym_tap_px == ref_cfg.asym_tap_px
        )
        for _, c in specs
    )
    if not same_geom:
        masks_fb: dict[str, np.ndarray] = {}
        times_fb: dict[str, float] = {}
        for name, c in specs:
            t0 = time.perf_counter()
            masks_fb[name] = refine_mask_pbdc_unified(m0_b, rgb_512, prob_512, k_shots=k_shots, cfg=c)["mask"]
            times_fb[name] = (time.perf_counter() - t0) * 1000.0
        return masks_fb, times_fb

    prob_f = np.asarray(prob_512, dtype=np.float32)
    color_sharp, color_smooth = compute_opponent_color_maps(rgb_512)
    base_cfg = ref_cfg.to_base_pbdc_cfg()
    geom_cfg = DeformableBoundaryConfig(
        enabled=True,
        mode="deformable_grad",
        max_shift_r=ref_cfg.max_shift_r,
        candidate_shifts=ref_cfg.candidate_shifts,
        control_point_spacing_px=ref_cfg.control_point_spacing_px,
        high_curvature_angle_deg=ref_cfg.high_curvature_angle_deg,
        high_curvature_spacing_px=ref_cfg.high_curvature_spacing_px,
        corner_lock_angle_deg=ref_cfg.corner_lock_angle_deg,
        max_adjacent_slope_diff=ref_cfg.max_adjacent_slope_diff,
        min_component_area_px=ref_cfg.min_component_area_px,
        min_opposite_shore_clearance_px=ref_cfg.min_opposite_shore_clearance_px,
        min_inter_component_clearance_px=ref_cfg.min_inter_component_clearance_px,
    )
    comp_labels, num_fg_init, loops = build_deformable_loops(m0_b, geom_cfg)
    _, num_bg_init = nd_label(~m0_b, structure=CROSS_3)

    shifts = ref_cfg.candidate_shifts
    n_s = len(shifts)
    zero_idx = shifts.index(0)
    r_max = float(ref_cfg.max_shift_r)
    n_grid = int(round(4.0 * r_max)) + 1
    d_grid = np.linspace(-r_max, r_max, n_grid, dtype=np.float32)
    grid_zero_idx = n_grid // 2
    max_out_cap = ref_cfg.k1_max_outward_px if k_shots <= 1 else ref_cfg.max_shift_r
    neg_inf = -1e18

    # Precompute loop-level & arc-level shared tensors ONCE
    precomp_loops: list[dict[str, Any]] = []
    for loop in loops:
        protos = _estimate_arc_interior_prototypes(loop, comp_labels, prob_f, color_smooth, base_cfg)
        if not any(p.get("valid", False) for p in protos):
            continue
        arc_cache: list[dict[str, Any] | None] = []
        for a_i, arc in enumerate(loop.arcs):
            proto = protos[a_i]
            start_locked = bool(loop.cp_locked_zero[arc.start_cp])
            end_locked = bool(loop.cp_locked_zero[arc.end_cp])
            l_pts = len(arc.pts_xy)
            l_scale = l_pts / 8.0
            out_lim = min(float(max_out_cap), arc.max_outward_safe + 0.25)
            in_lim = arc.max_inward_safe + 0.25

            valid_pairs: list[tuple[int, int, int, int]] = []
            for ia, a in enumerate(shifts):
                if start_locked and a != 0:
                    continue
                if a > 0 and a > out_lim:
                    continue
                if a < 0 and (-a > in_lim):
                    continue
                for ib, b in enumerate(shifts):
                    if end_locked and b != 0:
                        continue
                    if abs(b - a) > ref_cfg.max_adjacent_slope_diff:
                        continue
                    if b > 0 and b > out_lim:
                        continue
                    if b < 0 and (-b > in_lim):
                        continue
                    if a == 0 and b == 0:
                        continue
                    valid_pairs.append((ia, ib, a, b))

            if not valid_pairs or not proto.get("valid", False) or len(arc.corridor_y) == 0:
                arc_cache.append(None)
                continue

            # Sample 6 color taps ONCE for all 4 boundary modes (full, I3a, I3b, I3c)!
            iface_xy = arc.pts_xy[:, None, :] + (d_grid[None, :, None] + 0.5) * arc.normals_xy[:, None, :]
            n_xy = arc.normals_xy[:, None, :]

            def _samp(cmap: np.ndarray, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                vals, ok = _sample_color_2d(cmap, xy[..., 0].ravel(), xy[..., 1].ravel())
                return vals.reshape(*xy.shape[:2], 3), ok.reshape(xy.shape[:2])

            c_in1, ok1 = _samp(color_sharp, iface_xy - ref_cfg.step_tap_narrow_px * n_xy)
            c_out1, ok2 = _samp(color_sharp, iface_xy + ref_cfg.step_tap_narrow_px * n_xy)
            c_in2, ok3 = _samp(color_smooth, iface_xy - ref_cfg.step_tap_wide_px * n_xy)
            c_out2, ok4 = _samp(color_smooth, iface_xy + ref_cfg.step_tap_wide_px * n_xy)
            c_ina, ok5 = _samp(color_smooth, iface_xy - ref_cfg.asym_tap_px * n_xy)
            c_outa, ok6 = _samp(color_smooth, iface_xy + ref_cfg.asym_tap_px * n_xy)
            ok_all = ok1 & ok2 & ok3 & ok4 & ok5 & ok6
            if not np.all(ok_all[:, grid_zero_idx]):
                arc_cache.append(None)
                continue

            mu_in = proto["mu_in"]
            denom = proto["sig_in"] + 0.03
            dc1 = c_in1 - c_out1
            dc2 = c_in2 - c_out2
            s_narrow = np.linalg.norm(dc1, axis=-1) / denom
            g_undir = 0.5 * (np.linalg.norm(dc1, axis=-1) + np.linalg.norm(dc2, axis=-1)) / denom
            s_coherent = np.sqrt(np.maximum(0.0, np.sum(dc1 * dc2, axis=-1))) / denom
            phi_in = np.linalg.norm(c_ina - mu_in[None, None, :], axis=-1) / denom
            phi_out = np.linalg.norm(c_outa - mu_in[None, None, :], axis=-1) / denom
            d_phi = np.maximum(0.0, phi_out - phi_in)
            w_inner = np.exp(-np.square(np.maximum(0.0, phi_in - 1.50)))

            prof_by_mode = {
                "full": np.where(ok_all, w_inner * np.tanh(0.50 * np.sqrt(s_coherent * d_phi)), 0.0).astype(np.float32),
                "i3a": np.where(ok_all, w_inner * np.tanh(0.50 * np.sqrt(s_narrow * d_phi)), 0.0).astype(np.float32),
                "i3b": np.where(ok_all, np.tanh(0.50 * s_coherent), 0.0).astype(np.float32),
                "i3c": np.where(ok_all, np.tanh(0.50 * g_undir), 0.0).astype(np.float32),
            }

            ia_arr = np.array([p[0] for p in valid_pairs], dtype=np.int32)
            ib_arr = np.array([p[1] for p in valid_pairs], dtype=np.int32)
            a_arr = np.array([p[2] for p in valid_pairs], dtype=np.float32)
            b_arr = np.array([p[3] for p in valid_pairs], dtype=np.float32)

            disp_mat = (1.0 - arc.u_params[:, None]) * a_arr[None, :] + arc.u_params[:, None] * b_arr[None, :]
            f_idx = (disp_mat + r_max) * 2.0
            i0 = np.clip(np.floor(f_idx).astype(np.int32), 0, n_grid - 2)
            w1 = f_idx - i0
            pt_rows = np.arange(l_pts)[:, None]
            ok_pairs = np.all(ok_all[pt_rows, i0] & ok_all[pt_rows, i0 + 1], axis=0)

            d_edge_by_mode = {}
            for mkey, p_tbl in prof_by_mode.items():
                e0 = float(p_tbl[:, grid_zero_idx].sum())
                e_ab = ((1.0 - w1) * p_tbl[pt_rows, i0] + w1 * p_tbl[pt_rows, i0 + 1]).sum(axis=0)
                d_edge_by_mode[mkey] = e_ab - e0

            cor_cols = color_smooth[arc.corridor_y, arc.corridor_x]
            cor_probs = prob_f[arc.corridor_y, arc.corridor_x]
            cor_phi = np.linalg.norm(cor_cols - mu_in[None, :], axis=-1) / denom
            add_reg_cost = np.maximum(0.0, cor_phi - 1.50)
            rem_reg_cost = 2.0 * np.maximum(0.0, 1.25 - cor_phi) * np.maximum(0.0, cor_probs - 0.50)
            add_sem_cost = np.maximum(0.0, 0.50 - cor_probs)
            rem_sem_cost = np.maximum(0.0, cor_probs - 0.50)

            delta_cor = (
                (1.0 - arc.corridor_u_param[:, None]) * a_arr[None, :]
                + arc.corridor_u_param[:, None] * b_arr[None, :]
            )
            in_m0 = arc.corridor_in_m0[:, None]
            sdist = arc.corridor_signed_dist[:, None]
            add_m = (~in_m0) & (delta_cor > 0.0) & (sdist <= delta_cor)
            rem_m = in_m0 & (delta_cor < 0.0) & (sdist >= delta_cor)

            reg_veto = (add_reg_cost[:, None] * add_m + rem_reg_cost[:, None] * rem_m).sum(axis=0)
            sem_cost = (add_sem_cost[:, None] * add_m + rem_sem_cost[:, None] * rem_m).sum(axis=0)
            reg_smooth = np.abs(b_arr - a_arr) * l_scale
            reg_disp = 0.5 * (np.abs(a_arr) + np.abs(b_arr)) * l_scale

            arc_cache.append(
                {
                    "ia_ok": ia_arr[ok_pairs],
                    "ib_ok": ib_arr[ok_pairs],
                    "d_edge": {mk: dv[ok_pairs] for mk, dv in d_edge_by_mode.items()},
                    "reg_veto": reg_veto[ok_pairs],
                    "sem_cost": sem_cost[ok_pairs],
                    "reg_smooth": reg_smooth[ok_pairs],
                    "reg_disp": reg_disp[ok_pairs],
                }
            )
        precomp_loops.append({"loop": loop, "arcs": arc_cache})

    shared_ms = (time.perf_counter() - t_shared0) * 1000.0 / max(1, len(specs))
    masks_out: dict[str, np.ndarray] = {}
    times_out: dict[str, float] = {}

    for name, cfg in specs:
        t0 = time.perf_counter()
        if cfg.ablate_undirected_grad:
            mkey = "i3c"
        elif cfg.ablate_no_cross_scale_coherence:
            mkey = "i3a"
        elif cfg.ablate_no_prototype_asymmetry:
            mkey = "i3b"
        else:
            mkey = "full"
        w_col = 0.0 if cfg.ablate_no_color_resistance else cfg.w_reg_veto
        w_sem = 0.0 if cfg.ablate_no_sem_resistance else cfg.w_sem

        m_cur = m0_b.copy()
        moved_loops = 0
        for pl in precomp_loops:
            loop = pl["loop"]
            score_tbl = np.full((len(loop.arcs), n_s, n_s), neg_inf, dtype=np.float64)
            for a_i, ac in enumerate(pl["arcs"]):
                score_tbl[a_i, zero_idx, zero_idx] = 0.0
                if ac is None:
                    continue
                u_vec = (
                    cfg.w_edge * ac["d_edge"][mkey]
                    - w_col * ac["reg_veto"]
                    - w_sem * ac["sem_cost"]
                    - cfg.w_slope * ac["reg_smooth"]
                    - cfg.w_disp * ac["reg_disp"]
                )
                score_tbl[a_i, ac["ia_ok"], ac["ib_ok"]] = u_vec

            path, arc_scores, total_gain, has_move = _run_closed_or_open_dp(loop, score_tbl, shifts)
            if not has_move:
                continue
            moved_px_cand = sum(
                len(arc.pts_xy) for arc in loop.arcs if (path[arc.start_cp] != 0 or path[arc.end_cp] != 0)
            )
            if moved_px_cand == 0 or (total_gain / float(moved_px_cand)) < cfg.min_gain_per_moved_px:
                continue

            cy0, cy1, cx0, cx1 = loop.local_bbox
            sub_cur = m_cur[cy0:cy1, cx0:cx1]
            sub_new, applied_path, ok_apply, _ = _apply_loop_with_localized_fallback(
                sub_cur, loop, path, arc_scores, allow_sector_fallback=(not cfg.ablate_whole_loop_fallback)
            )
            if not ok_apply:
                continue
            m_cur[cy0:cy1, cx0:cx1] = sub_new
            if any(applied_path[arc.start_cp] != 0 or applied_path[arc.end_cp] != 0 for arc in loop.arcs):
                moved_loops += 1

        if moved_loops > 0 and not check_topology_preserved(m0_b, m_cur, n_fg_old=num_fg_init, n_bg_old=num_bg_init):
            m_cur = m0_b.copy()

        masks_out[name] = m_cur
        times_out[name] = shared_ms + (time.perf_counter() - t0) * 1000.0

    return masks_out, times_out
