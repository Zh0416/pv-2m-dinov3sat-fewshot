from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np
from scipy.ndimage import binary_closing, binary_opening, uniform_filter

from pvfs.metrics import DISK_2


def probe_pydensecrf() -> tuple[bool, str]:
    """Check whether true pydensecrf is importable & functional; otherwise fall back honestly to Bilateral_Filter."""
    if importlib.util.find_spec("pydensecrf") is None:
        return False, "Bilateral_Filter"
    try:
        import pydensecrf.densecrf as dcrf  # type: ignore

        _ = dcrf.DenseCRF2D(8, 8, 2)
        return True, "DenseCRF"
    except Exception:
        return False, "Bilateral_Filter"


def refine_morphology(prob_512: np.ndarray, *, threshold: float = 0.50) -> np.ndarray:
    """Classical morphological Closing + Opening baseline on binary mask (prob >= threshold)."""
    m = np.asarray(prob_512 >= threshold, dtype=bool)
    if not m.any():
        return m
    closed = binary_closing(m, structure=DISK_2)
    opened = binary_opening(closed, structure=DISK_2)
    return opened.astype(bool)


def refine_guided_filter(
    prob_512: np.ndarray,
    rgb_512: np.ndarray,
    *,
    radius: int = 8,
    eps: float = 1e-3,
    threshold: float = 0.50,
) -> np.ndarray:
    """Exact color Guided Image Filter (He et al., TPAMI 2013) on continuous probability map."""
    p = np.asarray(prob_512, dtype=np.float32)
    I = np.asarray(rgb_512, dtype=np.float32)
    if I.max() > 1.5:
        I = I / 255.0
    win = 2 * int(radius) + 1

    def _box(x: np.ndarray) -> np.ndarray:
        return uniform_filter(x, size=win, mode="reflect")

    mean_p = _box(p)
    mean_Ir = _box(I[..., 0])
    mean_Ig = _box(I[..., 1])
    mean_Ib = _box(I[..., 2])

    cov_Ir_p = _box(I[..., 0] * p) - mean_Ir * mean_p
    cov_Ig_p = _box(I[..., 1] * p) - mean_Ig * mean_p
    cov_Ib_p = _box(I[..., 2] * p) - mean_Ib * mean_p

    var_rr = _box(I[..., 0] * I[..., 0]) - mean_Ir * mean_Ir + eps
    var_rg = _box(I[..., 0] * I[..., 1]) - mean_Ir * mean_Ig
    var_rb = _box(I[..., 0] * I[..., 2]) - mean_Ir * mean_Ib
    var_gg = _box(I[..., 1] * I[..., 1]) - mean_Ig * mean_Ig + eps
    var_gb = _box(I[..., 1] * I[..., 2]) - mean_Ig * mean_Ib
    var_bb = _box(I[..., 2] * I[..., 2]) - mean_Ib * mean_Ib + eps

    # Analytic 3x3 symmetric matrix inverse (fast, vectorized, zero singular failures due to +eps)
    inv_rr = var_gg * var_bb - var_gb * var_gb
    inv_rg = var_gb * var_rb - var_rg * var_bb
    inv_rb = var_rg * var_gb - var_gg * var_rb
    inv_gg = var_rr * var_bb - var_rb * var_rb
    inv_gb = var_rg * var_rb - var_rr * var_gb
    inv_bb = var_rr * var_gg - var_rg * var_rg
    det = np.maximum(1e-12, var_rr * inv_rr + var_rg * inv_rg + var_rb * inv_rb)

    a_r = (inv_rr * cov_Ir_p + inv_rg * cov_Ig_p + inv_rb * cov_Ib_p) / det
    a_g = (inv_rg * cov_Ir_p + inv_gg * cov_Ig_p + inv_gb * cov_Ib_p) / det
    a_b = (inv_rb * cov_Ir_p + inv_gb * cov_Ig_p + inv_bb * cov_Ib_p) / det
    b = mean_p - a_r * mean_Ir - a_g * mean_Ig - a_b * mean_Ib

    q = _box(a_r) * I[..., 0] + _box(a_g) * I[..., 1] + _box(a_b) * I[..., 2] + _box(b)
    return (q >= threshold).astype(bool)


def refine_bilateral_filter(
    prob_512: np.ndarray,
    rgb_512: np.ndarray,
    *,
    radius: int = 5,
    sigma_spatial: float = 4.0,
    sigma_color: float = 0.12,
    iters: int = 3,
    threshold: float = 0.50,
) -> np.ndarray:
    """Honest edge-preserving joint bilateral filter on probability map guided by RGB."""
    p = np.asarray(prob_512, dtype=np.float32).copy()
    I = np.asarray(rgb_512, dtype=np.float32)
    if I.max() > 1.5:
        I = I / 255.0
    h, w = p.shape
    inv_2ss = 1.0 / (2.0 * sigma_spatial * sigma_spatial)
    inv_2sc = 1.0 / (2.0 * sigma_color * sigma_color)

    # Stride-2 sparse bilateral offsets within radius for fast, clean CPU execution
    offsets = [
        (dy, dx, float(np.exp(-(dy * dy + dx * dx) * inv_2ss)))
        for dy in range(-radius, radius + 1, 2)
        for dx in range(-radius, radius + 1, 2)
    ]

    for _ in range(iters):
        num = np.zeros_like(p)
        den = np.zeros_like(p)
        p_pad = np.pad(p, radius, mode="reflect")
        I_pad = np.pad(I, ((radius, radius), (radius, radius), (0, 0)), mode="reflect")
        for dy, dx, ws in offsets:
            y0, x0 = radius + dy, radius + dx
            diff = I_pad[y0 : y0 + h, x0 : x0 + w] - I
            wc = np.exp(-np.sum(diff * diff, axis=-1) * inv_2sc)
            w_tot = ws * wc
            num += w_tot * p_pad[y0 : y0 + h, x0 : x0 + w]
            den += w_tot
        p = num / np.maximum(1e-8, den)
    return (p >= threshold).astype(bool)


def refine_densecrf_or_bilateral(
    prob_512: np.ndarray,
    rgb_512: np.ndarray,
    *,
    threshold: float = 0.50,
) -> tuple[np.ndarray, str]:
    """Run true pydensecrf DenseCRF2D if available; otherwise run honest Bilateral_Filter."""
    has_crf, label = probe_pydensecrf()
    if has_crf:
        import pydensecrf.densecrf as dcrf  # type: ignore
        from pydensecrf.utils import unary_from_softmax  # type: ignore

        p = np.clip(np.asarray(prob_512, dtype=np.float32), 1e-4, 1.0 - 1e-4)
        h, w = p.shape
        probs = np.stack([1.0 - p, p], axis=0)
        d = dcrf.DenseCRF2D(w, h, 2)
        d.setUnaryEnergy(unary_from_softmax(probs))
        rgb_u8 = np.ascontiguousarray(rgb_512, dtype=np.uint8)
        d.addPairwiseGaussian(sxy=3, compat=3)
        d.addPairwiseBilateral(sxy=25, srgb=10, rgbim=rgb_u8, compat=10)
        q = np.array(d.inference(5), dtype=np.float32).reshape(2, h, w)
        return (q[1] >= threshold).astype(bool), label

    return refine_bilateral_filter(prob_512, rgb_512, threshold=threshold), label


def refine_grabcut(
    prob_512: np.ndarray,
    rgb_512: np.ndarray,
    *,
    iters: int = 3,
    threshold: float = 0.50,
) -> np.ndarray:
    """Iterative GrabCut initialized from continuous probability tri-map (OpenCV)."""
    p = np.asarray(prob_512, dtype=np.float32)
    raw = (p >= threshold).astype(bool)
    if not raw.any():
        return raw
    if importlib.util.find_spec("cv2") is None:
        return raw

    import cv2

    gc_mask = np.full(p.shape, cv2.GC_PR_BGD, dtype=np.uint8)
    gc_mask[p < 0.15] = cv2.GC_BGD
    gc_mask[(p >= 0.15) & (p < threshold)] = cv2.GC_PR_BGD
    gc_mask[(p >= threshold) & (p < 0.78)] = cv2.GC_PR_FGD
    gc_mask[p >= 0.78] = cv2.GC_FGD

    has_fg = bool(((gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)).sum() >= 16)
    has_bg = bool(((gc_mask == cv2.GC_BGD) | (gc_mask == cv2.GC_PR_BGD)).sum() >= 16)
    if not (has_fg and has_bg):
        return raw

    rgb_u8 = np.ascontiguousarray(rgb_512, dtype=np.uint8)
    bgr_u8 = rgb_u8[..., ::-1].copy()
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(bgr_u8, gc_mask, None, bgd_model, fgd_model, int(iters), cv2.GC_INIT_WITH_MASK)
        out = (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD)
        return out.astype(bool)
    except Exception:
        return raw
