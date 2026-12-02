"""Fidelity and rate metrics for (near-)lossless hyperspectral compression.

All image arguments have the public layout (X, Y, B).
"""
from __future__ import annotations

import numpy as np


def max_abs_error(orig: np.ndarray, rec: np.ndarray) -> int:
    return int(np.abs(orig.astype(np.int64) - rec.astype(np.int64)).max())


def psnr_per_band(orig: np.ndarray, rec: np.ndarray, peak: float) -> np.ndarray:
    """PSNR in dB per spectral band: 10 log10(peak^2 / MSE_band); +inf for an exact band."""
    diff = orig.astype(np.float64) - rec.astype(np.float64)
    mse = (diff ** 2).reshape(-1, orig.shape[2]).mean(axis=0)
    with np.errstate(divide="ignore"):
        return 10.0 * np.log10(peak ** 2 / mse)


def sam_degrees(orig: np.ndarray, rec: np.ndarray) -> tuple[float, float]:
    """Spectral Angle Mapper (Kruse et al. 1993): angle between the original and the
    reconstructed spectrum of every pixel.  Returns (mean, max) in degrees."""
    a = orig.reshape(-1, orig.shape[2]).astype(np.float64)
    b = rec.reshape(-1, rec.shape[2]).astype(np.float64)
    dot = (a * b).sum(axis=1)
    norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    cos = np.where(norm > 0, dot / np.where(norm > 0, norm, 1.0), 1.0)
    ang = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    return float(ang.mean()), float(ang.max())


def summarize(orig: np.ndarray, rec: np.ndarray, n_bytes: int, dynamic_range: int) -> dict:
    """Rate and distortion summary.  Ratio is relative to dynamic_range bits per sample."""
    peak = float(2 ** dynamic_range - 1)
    psnr = psnr_per_band(orig, rec, peak)
    finite = psnr[np.isfinite(psnr)]
    sam_mean, sam_max = sam_degrees(orig, rec)
    bps = 8.0 * n_bytes / orig.size
    return dict(
        bytes=n_bytes, bps=bps, ratio=dynamic_range / bps,
        max_err=max_abs_error(orig, rec),
        psnr_mean=float(finite.mean()) if finite.size else float("inf"),
        psnr_min=float(finite.min()) if finite.size else float("inf"),
        sam_mean=sam_mean, sam_max=sam_max,
    )
