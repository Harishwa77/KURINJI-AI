"""Feature hygiene & multimodal encoders for Mission 02.

Audio: PCEN + multi-resolution log-mel energy + segment-level attention pooling
       so faint secondary vocalizations in overlapping clips aren't drowned out.
Vision: Patch-variance occlusion/blur-aware pooling + explicit Laplacian blur_score.
Ecology: Cyclical Fourier lat/lon encoding + habitat/season + missingness masks.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np


def compute_pcen(
    mel_energy: np.ndarray,
    time_constant: float = 0.06,
    gain: float = 0.98,
    bias: float = 2.0,
    power: float = 0.5,
    eps: float = 1e-6,
) -> np.ndarray:
    """Per-Channel Energy Normalization (PCEN) for stationary rain/wind suppression."""
    mel = np.maximum(mel_energy, 0.0).astype(np.float32)
    alpha = float(np.clip(time_constant, 0.005, 0.95))
    smoothed = np.empty_like(mel)
    smoothed[:, 0] = mel[:, 0]
    for t in range(1, mel.shape[1]):
        smoothed[:, t] = (1.0 - alpha) * smoothed[:, t - 1] + alpha * mel[:, t]
    denom = np.power(eps + smoothed, gain)
    return np.power(mel / denom + bias, power) - np.power(bias, power)


def estimate_snr_db(mel_energy: np.ndarray) -> float:
    """Robust frame-percentile SNR estimate (90th bio-peak vs 20th noise floor)."""
    frame_energy = np.mean(np.maximum(mel_energy, 1e-10), axis=0)
    noise_floor = float(np.percentile(frame_energy, 20))
    signal_peak = float(np.percentile(frame_energy, 90))
    ratio = np.clip(signal_peak / max(noise_floor, 1e-10), 1e-3, 1e4)
    return float(np.clip(10.0 * np.log10(ratio), -10.0, 28.0))


def segment_attention_pool(
    segment_embeddings: np.ndarray,
    segment_salience: np.ndarray,
    temperature: float = 0.35,
) -> Tuple[np.ndarray, np.ndarray]:
    """Attention pool over overlapping windows to preserve secondary calls."""
    scores = (segment_salience - np.max(segment_salience)) / max(temperature, 1e-4)
    weights = np.exp(scores)
    weights = weights / (np.sum(weights) + 1e-8)
    pooled = np.sum(segment_embeddings * weights[:, None], axis=0)
    pooled = pooled / (np.linalg.norm(pooled) + 1e-8)
    return pooled.astype(np.float32), weights.astype(np.float32)


def compute_laplacian_blur_score(image_gray: np.ndarray, ref_var: float = 220.0) -> float:
    """Compute normalized sharpness score in [0, 1] via 2D discrete Laplacian variance."""
    img = image_gray.astype(np.float32)
    if img.ndim != 2 or img.shape[0] < 3 or img.shape[1] < 3:
        return 0.0
    lap = (
        -4.0 * img[1:-1, 1:-1]
        + img[:-2, 1:-1]
        + img[2:, 1:-1]
        + img[1:-1, :-2]
        + img[1:-1, 2:]
    )
    var = float(np.var(lap))
    return float(np.clip(var / max(ref_var, 1.0), 0.0, 1.0))


def patch_attention_pool(
    patch_features: np.ndarray,
    patch_sharpness: np.ndarray,
    patch_luma: np.ndarray,
    luma_thresh: float = 0.16,
) -> Tuple[np.ndarray, float]:
    """Downweight occluded, dark, or blurred camera-trap patches during pooling."""
    visibility = np.clip((patch_luma - luma_thresh) / (1.0 - luma_thresh + 1e-6), 0.05, 1.0)
    weights = patch_sharpness * visibility
    if np.sum(weights) < 1e-8:
        weights = np.ones(len(patch_features), dtype=np.float32)
    weights = weights / np.sum(weights)
    pooled = np.sum(patch_features * weights[:, None], axis=0)
    pooled /= (np.linalg.norm(pooled) + 1e-8)
    mean_quality = float(np.clip(np.mean(patch_sharpness * visibility), 0.0, 1.0))
    return pooled.astype(np.float32), mean_quality


def encode_ecology_metadata(
    lat: float | None,
    lon: float | None,
    habitat: str | None,
    season: str | None,
    elevation_m: float | None,
    cfg: Dict[str, Any],
) -> Tuple[np.ndarray, float]:
    """Cyclical Fourier lat/lon + habitat/season one-hot + explicit missingness mask."""
    eco_cfg = cfg["features"]["ecology"]
    habitats = cfg["taxonomy"]["habitats"]
    seasons = cfg["taxonomy"]["seasons"]
    freqs = eco_cfg["fourier_freqs"]

    miss_latlon = 1.0 if (lat is None or np.isnan(lat) or lon is None or np.isnan(lon)) else 0.0
    miss_hab = 1.0 if (habitat is None or habitat not in habitats) else 0.0
    miss_sea = 1.0 if (season is None or season not in seasons) else 0.0

    feats = []
    if miss_latlon == 0.0:
        n_lat = (float(lat) - eco_cfg["lat_center"]) / eco_cfg["lat_scale"]
        n_lon = (float(lon) - eco_cfg["lon_center"]) / eco_cfg["lon_scale"]
        for k in freqs:
            feats.extend([
                np.sin(np.pi * k * n_lat),
                np.cos(np.pi * k * n_lat),
                np.sin(np.pi * k * n_lon),
                np.cos(np.pi * k * n_lon),
            ])
    else:
        feats.extend([0.0] * (4 * len(freqs)))

    feats.extend([1.0 if h == habitat else 0.0 for h in habitats])
    feats.extend([1.0 if s == season else 0.0 for s in seasons])
    elev = 0.0 if (elevation_m is None or np.isnan(elevation_m)) else (float(elevation_m) - 2000.0) / 800.0
    feats.extend([elev, miss_latlon, miss_hab, miss_sea])

    vec = np.array(feats, dtype=np.float32)
    vec /= (np.linalg.norm(vec) + 1e-8)
    completeness = float(1.0 - (miss_latlon + miss_hab + miss_sea) / 3.0)
    return vec, completeness


def l2_normalize(x: np.ndarray, axis: int = -1) -> np.ndarray:
    norm = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(norm, 1e-8)
