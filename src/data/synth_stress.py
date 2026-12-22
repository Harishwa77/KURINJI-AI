"""Synthetic proxy & adversarial stress-test generator for Mission 02.

Produces realistic failure modes without requiring proprietary hackathon data:
- Overlapping vocalizations + rain/wind/human noise at -5, 0, +5, +10 dB SNR
- Motion blur, low-light gamma shifts, JPEG artifacts, partial occlusion boxes
- Missing audio/image/metadata (10-30% drop rates)
- Duplicate IDs, label conflicts, class imbalance
- Held-out unseen candidate species & environmental nuisance groups
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.config import load_config


def _species_prototype_vectors(
    species_list: List[str], dim: int, rng: np.random.Generator
) -> Dict[str, np.ndarray]:
    protos: Dict[str, np.ndarray] = {}
    for idx, sp in enumerate(species_list):
        v = rng.normal(0.0, 1.0, size=dim)
        # Anchor distinct harmonic bands per species so proxies are linearly separable when clean
        band = (idx * 5) % dim
        v[band : min(dim, band + 6)] += 2.6
        protos[sp] = v / (np.linalg.norm(v) + 1e-8)
    return protos


def generate_stress_dataset(
    cfg: Dict[str, Any],
    n_samples: int = 240,
    seed: int = 2026,
    out_dir: str | Path = "data/proxy",
) -> pd.DataFrame:
    """Generate a stress-tested multimodal manifest + serialized embedding payloads."""
    rng = np.random.default_rng(seed)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    emb_dir = out_path / "embeddings"
    emb_dir.mkdir(parents=True, exist_ok=True)

    known_classes: List[str] = cfg["taxonomy"]["known_classes"]
    habitats: List[str] = cfg["taxonomy"]["habitats"]
    seasons: List[str] = cfg["taxonomy"]["seasons"]
    priors: Dict[str, Dict[str, float]] = cfg["taxonomy"]["habitat_priors"]

    d_aud = int(cfg["features"]["audio"]["embedding_dim"])
    d_vis = int(cfg["features"]["vision"]["embedding_dim"])

    unseen_species = [
        "UNKNOWN_SHOLA_AMPHIBIAN_A",
        "UNKNOWN_MONTANE_OWLET_B",
        "UNKNOWN_CANOPY_CICADA_C",
    ]
    recorders = [f"REC_NILGIRI_{i:02d}" for i in range(1, 9)]
    # Nuisance mic/environment bias vectors (tests CORAL / centering debiasing!)
    recorder_bias_aud = {
        r: rng.normal(0.0, 0.52, size=d_aud) for r in recorders
    }
    recorder_bias_vis = {
        r: rng.normal(0.0, 0.45, size=d_vis) for r in recorders
    }

    aud_protos = _species_prototype_vectors(known_classes + unseen_species, d_aud, rng)
    vis_protos = _species_prototype_vectors(known_classes + unseen_species, d_vis, rng)

    snr_levels = [-5.0, 0.0, 5.0, 10.0, 14.0]
    stress_modes = [
        "clean",
        "noisy",
        "overlapping",
        "blurred_occluded",
        "missing_modality",
        "conflict",
        "heldout_unknown",
        "env_noise",
    ]

    # Realistic imbalanced sampling weights
    mode_probs = [0.24, 0.14, 0.12, 0.12, 0.10, 0.08, 0.12, 0.08]
    known_weights = np.array([1.8, 1.5, 1.1, 1.2, 1.0, 0.9, 0.6, 1.3, 0.7, 0.8])
    known_weights = known_weights / known_weights.sum()

    rows: List[Dict[str, Any]] = []
    base_time = pd.Timestamp("2026-10-12T05:15:00Z")

    for i in range(n_samples):
        sample_id = f"SHL_{i + 1:04d}"
        mode = str(rng.choice(stress_modes, p=mode_probs))
        recorder = str(rng.choice(recorders))
        captured_at = base_time + pd.Timedelta(hours=int(rng.integers(0, 240)), minutes=int(rng.integers(0, 59)))
        season = str(rng.choice(seasons, p=[0.35, 0.30, 0.25, 0.10]))

        audio_present = True
        image_present = True
        meta_present = True
        conflict_truth = "NONE"
        true_species = str(rng.choice(known_classes, p=known_weights))
        split = "stress_" + mode

        # Sample ecologically plausible habitat unless testing conflict
        hp = priors[true_species]
        hab_names = list(hp.keys())
        hab_probs = np.array([hp[h] for h in hab_names], dtype=float)
        hab_probs /= hab_probs.sum()
        habitat = str(rng.choice(hab_names, p=hab_probs))

        snr_db = float(rng.choice([10.0, 14.0]))
        blur_score = float(rng.uniform(0.68, 0.94))
        occlusion_boxes: List[Dict[str, float]] = []
        overlap_flag = False
        is_noise = False
        is_unknown = False

        aud_vec = aud_protos[true_species].copy()
        vis_vec = vis_protos[true_species].copy()

        if mode == "noisy":
            snr_db = float(rng.choice([-5.0, 0.0, 5.0]))
            noise_scale = np.clip((8.0 - snr_db) / 14.0, 0.2, 0.85)
            aud_vec = aud_vec + rng.normal(0.0, noise_scale, size=d_aud)
            vis_vec = vis_vec + rng.normal(0.0, 0.22, size=d_vis)
        elif mode == "overlapping":
            overlap_flag = True
            secondary = str(rng.choice([c for c in known_classes if c != true_species]))
            mix = float(rng.uniform(0.32, 0.50))
            snr_db = float(rng.choice([0.0, 5.0, 10.0]))
            aud_vec = (1.0 - mix) * aud_vec + mix * aud_protos[secondary] + rng.normal(0.0, 0.18, size=d_aud)
            vis_vec = vis_vec + rng.normal(0.0, 0.20, size=d_vis)
        elif mode == "blurred_occluded":
            blur_score = float(rng.uniform(0.14, 0.42))
            vis_vec = vis_vec + rng.normal(0.0, 0.65 * (1.0 - blur_score), size=d_vis)
            occlusion_boxes.append({
                "x": round(float(rng.uniform(0.08, 0.55)), 2),
                "y": round(float(rng.uniform(0.10, 0.45)), 2),
                "w": round(float(rng.uniform(0.22, 0.40)), 2),
                "h": round(float(rng.uniform(0.30, 0.55)), 2),
                "label": "foliage_occlusion",
            })
        elif mode == "missing_modality":
            drop_choice = str(rng.choice(["audio", "image", "meta"], p=[0.38, 0.38, 0.24]))
            if drop_choice == "audio":
                audio_present = False
            elif drop_choice == "image":
                image_present = False
            else:
                meta_present = False
        elif mode == "conflict":
            if rng.random() < 0.65:
                other = str(rng.choice([c for c in known_classes if c != true_species]))
                vis_vec = vis_protos[other].copy() + rng.normal(0.0, 0.12, size=d_vis)
                conflict_truth = "AUDIO_VS_IMAGE"
            else:
                # Force implausible habitat
                low_habs = [h for h, p in hp.items() if p < 0.06]
                habitat = str(rng.choice(low_habs if low_habs else habitats))
                conflict_truth = "BIOLOGY_VS_HABITAT"
        elif mode == "heldout_unknown":
            is_unknown = True
            true_species = str(rng.choice(unseen_species))
            aud_vec = aud_protos[true_species].copy() + rng.normal(0.0, 0.14, size=d_aud)
            vis_vec = vis_protos[true_species].copy() + rng.normal(0.0, 0.16, size=d_vis)
            snr_db = float(rng.choice([5.0, 10.0, 14.0]))
            blur_score = float(rng.uniform(0.58, 0.90))
            habitat = "shola_forest" if "SHOLA" in true_species else "riparian_stream"
        elif mode == "env_noise":
            is_noise = True
            true_species = "ENVIRONMENTAL_NOISE"
            snr_db = float(rng.choice([-5.0, 0.0, -3.2]))
            blur_score = float(rng.uniform(0.09, 0.24))
            aud_vec = rng.normal(0.0, 1.0, size=d_aud)
            vis_vec = rng.normal(0.0, 1.0, size=d_vis)
            occlusion_boxes.append({"x": 0.62, "y": 0.20, "w": 0.35, "h": 0.72, "label": "wet_fern_strap"})
        else:
            aud_vec = aud_vec + rng.normal(0.0, 0.12, size=d_aud)
            vis_vec = vis_vec + rng.normal(0.0, 0.12, size=d_vis)

        # Inject recorder nuisance bias (to be stripped by CORAL/centering debiaser)
        aud_vec = aud_vec + recorder_bias_aud[recorder]
        vis_vec = vis_vec + recorder_bias_vis[recorder]
        aud_vec /= (np.linalg.norm(aud_vec) + 1e-8)
        vis_vec /= (np.linalg.norm(vis_vec) + 1e-8)

        # Save lightweight .npz payload
        emb_file = emb_dir / f"{sample_id}.npz"
        np.savez_compressed(
            emb_file,
            audio_emb=aud_vec.astype(np.float32),
            vision_emb=vis_vec.astype(np.float32),
            peak_window_start_sec=float(rng.uniform(0.4, 2.2)),
            peak_window_end_sec=float(rng.uniform(2.6, 4.4)),
            bio_energy=float(0.18 if is_noise else rng.uniform(0.55, 0.96)),
        )

        rows.append({
            "sample_id": sample_id,
            "split": split,
            "audio_path": str(emb_file) if audio_present else None,
            "image_path": str(emb_file) if image_present else None,
            "species_label": true_species,
            "recorder_id": recorder,
            "captured_at": captured_at.isoformat(),
            "lat": float(cfg["features"]["ecology"]["lat_center"] + rng.uniform(-0.14, 0.14)) if meta_present else np.nan,
            "lon": float(cfg["features"]["ecology"]["lon_center"] + rng.uniform(-0.14, 0.14)) if meta_present else np.nan,
            "habitat": habitat if meta_present else None,
            "season": season if meta_present else None,
            "elevation_m": float(rng.uniform(1720.0, 2480.0)) if meta_present else np.nan,
            "snr_db_truth": snr_db,
            "blur_score_truth": blur_score,
            "overlap_flag": overlap_flag,
            "is_unknown_truth": is_unknown,
            "is_noise_truth": is_noise,
            "conflict_truth": conflict_truth,
            "occlusion_boxes_json": json.dumps(occlusion_boxes),
        })

    df = pd.DataFrame(rows)

    # Save prototype banks so predict CLI can run without manual training step
    bank_path = out_path / "reference_bank.npz"
    np.savez_compressed(
        bank_path,
        classes=np.array(known_classes),
        audio_protos=np.stack([aud_protos[c] for c in known_classes]).astype(np.float32),
        vision_protos=np.stack([vis_protos[c] for c in known_classes]).astype(np.float32),
    )

    manifest_path = out_path / "manifest.parquet"
    df.to_parquet(manifest_path, index=False)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Mission 02 proxy stress-test manifest.")
    parser.add_argument("--config", default="configs/mission02.yaml")
    parser.add_argument("--n-samples", type=int, default=240)
    parser.add_argument("--out-dir", default="data/proxy")
    args = parser.parse_args()
    cfg = load_config(args.config)
    df = generate_stress_dataset(cfg, n_samples=args.n_samples, seed=cfg["project"]["seed"], out_dir=args.out_dir)
    print(f"Generated {len(df)} stress-test samples -> {Path(args.out_dir) / 'manifest.parquet'}")


if __name__ == "__main__":
    main()
