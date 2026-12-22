"""Strict CLI inference contract for Mission 02 — Beyond the Canopy.

Usage:
    python -m src.cli.predict --manifest data/proxy/manifest.parquet \
        --config configs/mission02.yaml \
        --out outputs/preds.parquet \
        --cache outputs/cache
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.clustering.discovery import cluster_unknown_pool
from src.config import MANDATORY_OUTPUT_COLUMNS, ensure_output_contract, load_config
from src.eval.metrics import compute_stress_scorecard
from src.features.bio_features import l2_normalize
from src.models.fusion_openset import fuse_and_triage_sample


def _load_reference_bank(manifest_path: Path, cfg: Dict[str, Any]) -> Dict[str, np.ndarray]:
    bank_candidates = [
        manifest_path.parent / "reference_bank.npz",
        Path(cfg["paths"]["known_reference_bank"]),
    ]
    for c in bank_candidates:
        if c.exists():
            data = np.load(c, allow_pickle=True)
            return {
                "classes": [str(x) for x in data["classes"]],
                "audio_protos": l2_normalize(data["audio_protos"].astype(np.float32)),
                "vision_protos": l2_normalize(data["vision_protos"].astype(np.float32)),
            }
    raise FileNotFoundError(
        f"No reference_bank.npz found. Searched: {[str(x) for x in bank_candidates]}"
    )


def _knn_density_novelty(query_vecs: np.ndarray, ref_vecs: np.ndarray, k: int = 5) -> np.ndarray:
    """Normalized cosine k-NN distance against the reference bank."""
    if len(query_vecs) == 0:
        return np.array([], dtype=np.float32)
    sims = query_vecs @ ref_vecs.T
    k_eff = min(k, ref_vecs.shape[0])
    top_sims = np.sort(sims, axis=1)[:, -k_eff:]
    mean_dist = 1.0 - np.mean(top_sims, axis=1)
    return np.clip(mean_dist / 0.85, 0.0, 1.0).astype(np.float32)


def run_predict(
    manifest_path: str | Path,
    config_path: str | Path,
    out_path: str | Path,
    cache_dir: str | Path,
) -> pd.DataFrame:
    cfg = load_config(config_path)
    m_path = Path(manifest_path)
    manifest = pd.read_parquet(m_path) if m_path.suffix == ".parquet" else pd.read_csv(m_path)

    bank = _load_reference_bank(m_path, cfg)
    classes: List[str] = bank["classes"]
    aud_protos = bank["audio_protos"]
    vis_protos = bank["vision_protos"]
    joint_protos = l2_normalize(np.concatenate([aud_protos, vis_protos], axis=1))

    schema = cfg["schema"]
    # Deduplicate sample_ids deterministically while logging count
    before = len(manifest)
    manifest = manifest.drop_duplicates(subset=[schema["id_col"]], keep="first").reset_index(drop=True)
    deduped = before - len(manifest)

    joint_vecs: List[np.ndarray] = []
    loaded_records: List[Dict[str, Any]] = []

    for _, row in manifest.iterrows():
        aud_path = row.get(schema["audio_col"])
        img_path = row.get(schema["image_col"])
        has_aud = pd.notna(aud_path) and str(aud_path) != ""
        has_img = pd.notna(img_path) and str(img_path) != ""

        aud_emb = None
        vis_emb = None
        bio_energy = 0.72
        peak_start, peak_end = 0.8, 2.9

        if has_aud or has_img:
            p = Path(str(aud_path if has_aud else img_path))
            if p.exists():
                payload = np.load(p)
                if has_aud and "audio_emb" in payload:
                    aud_emb = l2_normalize(payload["audio_emb"].astype(np.float32))
                if has_img and "vision_emb" in payload:
                    vis_emb = l2_normalize(payload["vision_emb"].astype(np.float32))
                if "bio_energy" in payload:
                    bio_energy = float(payload["bio_energy"])
                if "peak_window_start_sec" in payload:
                    peak_start = float(payload["peak_window_start_sec"])
                if "peak_window_end_sec" in payload:
                    peak_end = float(payload["peak_window_end_sec"])

        a_part = aud_emb if aud_emb is not None else np.zeros(aud_protos.shape[1], dtype=np.float32)
        v_part = vis_emb if vis_emb is not None else np.zeros(vis_protos.shape[1], dtype=np.float32)
        j_vec = l2_normalize(np.concatenate([a_part, v_part], axis=0))
        joint_vecs.append(j_vec)

        loaded_records.append({
            "row": row,
            "aud_emb": aud_emb,
            "vis_emb": vis_emb,
            "bio_energy": bio_energy,
            "peak_start": peak_start,
            "peak_end": peak_end,
            "snr_db": float(row.get("snr_db_truth", 6.0)),
            "blur_score": float(row.get("blur_score_truth", 0.75)),
            "habitat": row.get(schema["habitat_col"]) if pd.notna(row.get(schema["habitat_col"])) else None,
        })

    knn_dists = _knn_density_novelty(np.stack(joint_vecs), joint_protos, k=3)

    # First pass: calibrated fusion & hard 4-way triage
    results: List[Dict[str, Any]] = []
    for idx, rec in enumerate(loaded_records):
        row = rec["row"]
        res = fuse_and_triage_sample(
            audio_emb=rec["aud_emb"],
            vision_emb=rec["vis_emb"],
            habitat=rec["habitat"],
            snr_db=rec["snr_db"],
            blur_score=rec["blur_score"],
            bio_energy=rec["bio_energy"],
            classes=classes,
            audio_protos=aud_protos,
            vision_protos=vis_protos,
            knn_novelty_dist=float(knn_dists[idx]),
            cfg=cfg,
        )
        res["sample_id"] = str(row[schema["id_col"]])
        res["split"] = str(row.get(schema["split_col"], "inference"))
        res["recorder_id"] = str(row.get(schema["group_col"], "REC_00"))
        res["captured_at"] = str(row.get(schema["timestamp_col"], ""))
        res["peak_window"] = [round(rec["peak_start"], 2), round(rec["peak_end"], 2)]
        res["occlusion_boxes"] = json.loads(row.get("occlusion_boxes_json", "[]"))
        results.append(res)

    # Second pass: nuisance-free clustering STRICTLY over scrubbed UNKNOWN_CLUSTER pool
    unk_indices = [i for i, r in enumerate(results) if r["triage_status"] == "UNKNOWN_CLUSTER"]
    cluster_summaries: Dict[int, Dict[str, Any]] = {}

    if unk_indices:
        unk_vecs = np.stack([joint_vecs[i] for i in unk_indices])
        unk_recs = [results[i]["recorder_id"] for i in unk_indices]
        unk_ts = [results[i]["captured_at"] for i in unk_indices]
        unk_cm = [results[i]["audio_present"] and results[i]["image_present"] for i in unk_indices]
        labels, cluster_summaries = cluster_unknown_pool(
            unk_vecs, unk_recs, unk_ts, unk_cm, joint_protos, cfg
        )
        for local_i, global_i in enumerate(unk_indices):
            cid_num = int(labels[local_i])
            if cid_num > 0 and cid_num in cluster_summaries:
                info = cluster_summaries[cid_num]
                results[global_i]["cluster_id"] = info["cluster_id"]
                results[global_i]["cluster_novelty_type"] = info["novelty_type"]
                results[global_i]["cluster_stability"] = info["stability"]
            else:
                results[global_i]["cluster_id"] = "SINGLETON"
                results[global_i]["cluster_novelty_type"] = "SINGLETON_ANOMALY"
                results[global_i]["cluster_stability"] = 0.0

    # Assemble mandatory 22-column DataFrame + priority ranking
    pw = cfg["priority_weights"]
    out_rows: List[Dict[str, Any]] = []
    for r in results:
        cid = r.get("cluster_id", "NONE")
        ctype = r.get("cluster_novelty_type", "NONE")
        cstab = float(r.get("cluster_stability", 0.0))
        eco_surprise = 1.0 - float(r["eco_plausibility"])
        quality = 0.5 * np.clip((r["snr_db"] + 5.0) / 20.0, 0.0, 1.0) + 0.5 * r["blur_score"]
        priority = (
            pw["novelty"] * r["novelty_score"]
            + pw["stability"] * cstab
            + pw["eco_surprise"] * eco_surprise
            + pw["conflict"] * (1.0 if r["conflict_flag"] else 0.0)
            + pw["quality"] * quality
        )
        if r["triage_status"] == "ENVIRONMENTAL_NOISE":
            priority *= 0.10

        evidence = {
            "weights": r["weights"],
            "audio_conf": r["audio_conf"],
            "image_conf": r["image_conf"],
            "meta_conf": r["meta_conf"],
            "peak_window_sec": r["peak_window"],
            "occlusion_boxes": r["occlusion_boxes"],
            "recorder_id": r["recorder_id"],
            "captured_at": r["captured_at"],
        }

        out_rows.append({
            "sample_id": r["sample_id"],
            "split": r["split"],
            "audio_present": r["audio_present"],
            "image_present": r["image_present"],
            "meta_present": r["meta_present"],
            "triage_status": r["triage_status"],
            "predicted_species": r["predicted_species"],
            "top_k_json": json.dumps(r["top_k"]),
            "cal_confidence": r["cal_confidence"],
            "ood_score": r["ood_score"],
            "novelty_score": r["novelty_score"],
            "snr_db": r["snr_db"],
            "blur_score": r["blur_score"],
            "eco_plausibility": r["eco_plausibility"],
            "conflict_flag": r["conflict_flag"],
            "conflict_type": r["conflict_type"],
            "cluster_id": cid,
            "cluster_novelty_type": ctype,
            "cluster_stability": round(cstab, 3),
            "priority_score": round(float(np.clip(priority, 0.0, 1.0)), 4),
            "explanation_1line": r["explanation_1line"],
            "evidence_json": json.dumps(evidence),
        })

    out_df = pd.DataFrame(out_rows)[MANDATORY_OUTPUT_COLUMNS]
    out_df = out_df.sort_values("priority_score", ascending=False).reset_index(drop=True)
    ensure_output_contract(list(out_df.columns))

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_parquet(out_file, index=False)

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    scorecard = compute_stress_scorecard(out_df, manifest) if "is_unknown_truth" in manifest.columns else []
    (cache_path / "cluster_summaries.json").write_text(json.dumps(list(cluster_summaries.values()), indent=2))
    (cache_path / "scorecard.json").write_text(json.dumps(scorecard, indent=2))
    (cache_path / "run_audit.json").write_text(json.dumps({
        "rows_in": before,
        "deduplicated": deduped,
        "rows_out": len(out_df),
        "triage_counts": out_df["triage_status"].value_counts().to_dict(),
    }, indent=2))

    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Mission 02 — Beyond the Canopy CLI")
    parser.add_argument("--manifest", required=True, help="Input manifest (.parquet or .csv)")
    parser.add_argument("--config", required=True, help="Path to configs/mission02.yaml")
    parser.add_argument("--out", required=True, help="Output predictions parquet path")
    parser.add_argument("--cache", required=True, help="Cache directory for frozen demo artifacts")
    args = parser.parse_args()
    df = run_predict(args.manifest, args.config, args.out, args.cache)
    print(f"Wrote {len(df)} predictions -> {args.out}")
    print(df["triage_status"].value_counts().to_string())


if __name__ == "__main__":
    main()
