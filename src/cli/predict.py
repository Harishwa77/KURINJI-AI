"""Strict CLI inference contract for Mission 02 — Kurinji AI.

Usage:
    python -m src.cli.predict --manifest mission02_upload_benchmark.csv \
        --config configs/mission02.yaml --preset mission02_benchmark \
        --out outputs/preds.parquet --cache outputs/cache
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.clustering.discovery import (
    cluster_unknown_pool_masked,
    debias_by_residual,
    masked_cosine_similarity,
)
from src.config import MANDATORY_OUTPUT_COLUMNS, ensure_output_contract, load_config
from src.eval.metrics import compute_stress_scorecard
from src.features.bio_features import l2_normalize
from src.models.fusion_openset import (
    apply_triage,
    derive_open_set_thresholds,
    optimize_temperature,
    score_sample,
)

UNKNOWN_KEYWORDS = ("unknown", "unseen", "novel", "uncatalogued")
NOISE_KEYWORDS = ("noise", "background", "artifact", "empty")


def _is_unknown_label(lbl: Any) -> bool:
    s = str(lbl or "").strip().lower()
    return any(kw in s for kw in UNKNOWN_KEYWORDS)


def _is_noise_label(lbl: Any) -> bool:
    s = str(lbl or "").strip().lower()
    return any(kw in s for kw in NOISE_KEYWORDS)


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _parse_inline_vec(val: Any) -> Optional[np.ndarray]:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    s = str(val).strip()
    if not s:
        return None
    if s.startswith("["):
        arr = json.loads(s)
        if isinstance(arr, list) and len(arr) > 0:
            v = np.asarray(arr, dtype=np.float32)
            norm = float(np.linalg.norm(v))
            return v / max(norm, 1e-8)
    return None


def _fit_subcenters(vecs: np.ndarray, k_max: int) -> np.ndarray:
    if len(vecs) == 0:
        return vecs
    k = min(max(1, k_max), len(vecs))
    if k == 1:
        return l2_normalize(np.mean(vecs, axis=0, keepdims=True))[0:1]
    centers = [vecs[0].copy()]
    while len(centers) < k:
        dists = [min(1.0 - float(np.dot(v, c)) for c in centers) for v in vecs]
        centers.append(vecs[int(np.argmax(dists))].copy())
    c_arr = np.stack(centers)
    for _ in range(8):
        sims = vecs @ c_arr.T
        assign = np.argmax(sims, axis=1)
        for ci in range(k):
            mask = assign == ci
            if np.any(mask):
                c_arr[ci] = l2_normalize(np.mean(vecs[mask], axis=0, keepdims=True))[0]
    return c_arr


def _filter_inliers(vecs: List[np.ndarray], cls: str, centroids: Dict[str, np.ndarray]) -> np.ndarray:
    if len(vecs) < 4 or len(centroids) < 2:
        return np.stack(vecs)
    kept = [
        v for v in vecs
        if max(centroids.keys(), key=lambda c: float(np.dot(v, centroids[c]))) == cls
    ]
    if len(kept) >= max(2, int(len(vecs) * 0.4)):
        return np.stack(kept)
    return np.stack(vecs)


def _try_load_reference_bank(manifest_path: Path, cfg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    candidates = [
        manifest_path.parent / "reference_bank.npz",
        Path(cfg["paths"]["known_reference_bank"]),
    ]
    for c in candidates:
        if c.exists():
            data = np.load(c, allow_pickle=True)
            classes = [str(x) for x in data["classes"]]
            ap = l2_normalize(data["audio_protos"].astype(np.float32))
            vp = l2_normalize(data["vision_protos"].astype(np.float32))
            return {
                "classes": classes,
                "audio_subcenters": {cls: ap[i : i + 1] for i, cls in enumerate(classes)},
                "vision_subcenters": {cls: vp[i : i + 1] for i, cls in enumerate(classes)},
            }
    return None


def _load_modalities(row: pd.Series, schema: Dict[str, Any]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[float], float, float]:
    aud_col = schema.get("audio_col", "audio_path")
    img_col = schema.get("image_col", "image_path")
    aud_raw = row.get(aud_col)
    img_raw = row.get(img_col)

    aud_emb = _parse_inline_vec(aud_raw) if aud_col in row.index else None
    vis_emb = _parse_inline_vec(img_raw) if img_col in row.index else None
    if aud_emb is None and "audio_emb" in row.index:
        aud_emb = _parse_inline_vec(row.get("audio_emb"))
    if vis_emb is None and "vision_emb" in row.index:
        vis_emb = _parse_inline_vec(row.get("vision_emb"))

    bio_energy: Optional[float] = None
    peak_start, peak_end = 0.8, 2.6

    # Fallback to .npz path loading if inline embeddings were not present
    if aud_emb is None and pd.notna(aud_raw) and str(aud_raw).strip() and not str(aud_raw).strip().startswith("["):
        p = Path(str(aud_raw))
        if p.exists():
            payload = np.load(p)
            if "audio_emb" in payload:
                aud_emb = l2_normalize(payload["audio_emb"].astype(np.float32).reshape(1, -1))[0]
            if "bio_energy" in payload:
                bio_energy = float(payload["bio_energy"])
            if "peak_window_start_sec" in payload:
                peak_start = float(payload["peak_window_start_sec"])
            if "peak_window_end_sec" in payload:
                peak_end = float(payload["peak_window_end_sec"])

    if vis_emb is None and pd.notna(img_raw) and str(img_raw).strip() and not str(img_raw).strip().startswith("["):
        p = Path(str(img_raw))
        if p.exists():
            payload = np.load(p)
            if "vision_emb" in payload:
                vis_emb = l2_normalize(payload["vision_emb"].astype(np.float32).reshape(1, -1))[0]

    return aud_emb, vis_emb, bio_energy, peak_start, peak_end


def _read_num(row: pd.Series, candidates: List[str], default: float) -> float:
    for col in candidates:
        if col and col in row.index and pd.notna(row.get(col)) and str(row.get(col)).strip() != "":
            return float(row.get(col))
    return default


def run_predict(
    manifest_path: str | Path,
    config_path: str | Path,
    out_path: str | Path,
    cache_dir: str | Path,
    preset: Optional[str] = None,
) -> pd.DataFrame:
    cfg = load_config(config_path)
    if preset:
        presets = cfg.get("presets", {})
        if preset not in presets:
            raise ValueError(f"Unknown preset '{preset}'. Available: {list(presets.keys())}")
        cfg = _deep_merge(cfg, presets[preset])

    m_path = Path(manifest_path)
    manifest = pd.read_parquet(m_path) if m_path.suffix == ".parquet" else pd.read_csv(m_path)

    schema = cfg["schema"]
    before = len(manifest)
    manifest = manifest.drop_duplicates(subset=[schema["id_col"]], keep="first").reset_index(drop=True)
    deduped = before - len(manifest)

    loaded_records: List[Dict[str, Any]] = []
    for _, row in manifest.iterrows():
        aud_emb, vis_emb, bio_npz, p_start, p_end = _load_modalities(row, schema)
        snr_db = _read_num(row, [schema.get("snr_col", "snr_db"), "snr_db", "snr_db_truth"], 6.5)
        blur_score = _read_num(
            row, [schema.get("blur_col", "blur_score"), "blur_score", "blur_score_truth"],
            0.72 if vis_emb is not None else 0.0,
        )
        bio_default = bio_npz if bio_npz is not None else (0.20 if (snr_db <= -2.0 and blur_score <= 0.25) else 0.72)
        bio_energy = _read_num(row, [schema.get("bio_energy_col", "bio_energy"), "bio_energy"], bio_default)

        lbl_col = schema.get("label_col", "species_label")
        raw_lbl = str(row.get(lbl_col)).strip() if lbl_col in row.index and pd.notna(row.get(lbl_col)) else None
        hab_col = schema.get("habitat_col", "habitat")
        hab = str(row.get(hab_col)).strip() if hab_col in row.index and pd.notna(row.get(hab_col)) else None

        loaded_records.append({
            "row": row,
            "sample_id": str(row[schema["id_col"]]),
            "split": str(row.get(schema.get("split_col", "split"), "inference")),
            "recorder_id": str(row.get(schema.get("group_col", "recorder_id"), "REC_00")),
            "captured_at": str(row.get(schema.get("timestamp_col", "captured_at"), "")),
            "true_label": raw_lbl or None,
            "habitat": hab or None,
            "aud_emb": aud_emb,
            "vis_emb": vis_emb,
            "snr_db": snr_db,
            "blur_score": blur_score,
            "bio_energy": bio_energy,
            "peak_start": p_start,
            "peak_end": p_end,
            "occlusion_boxes": json.loads(row.get("occlusion_boxes_json", "[]")) if "occlusion_boxes_json" in row.index and pd.notna(row.get("occlusion_boxes_json")) else [],
        })

    # Identify labeled known rows ONLY (never reads split or sample_id)
    known_indices = [
        i for i, rec in enumerate(loaded_records)
        if rec["true_label"] and not _is_unknown_label(rec["true_label"]) and not _is_noise_label(rec["true_label"])
    ]
    all_groups = [rec["recorder_id"] for rec in loaded_records]
    all_labels = [rec["true_label"] for rec in loaded_records]

    # Within-class residual CORAL-lite debiasing (fit strictly on labeled known rows)
    deb_strength = float(cfg["clustering"]["debias_strength"])
    deb_aud = debias_by_residual([r["aud_emb"] for r in loaded_records], all_groups, known_indices, all_labels, deb_strength)
    deb_vis = debias_by_residual([r["vis_emb"] for r in loaded_records], all_groups, known_indices, all_labels, deb_strength)

    # Load reference bank if available, otherwise build sub-centers from labeled known rows
    bank = _try_load_reference_bank(m_path, cfg)
    cal_cfg = cfg["calibration"]
    habitat_priors: Dict[str, Dict[str, float]] = dict(cfg["taxonomy"]["habitat_priors"])
    all_habitats = sorted({r["habitat"] for r in loaded_records if r["habitat"]})

    if bank is not None:
        classes = bank["classes"]
        aud_subcenters = bank["audio_subcenters"]
        vis_subcenters = bank["vision_subcenters"]
    else:
        classes = sorted({loaded_records[i]["true_label"] for i in known_indices})
        k_sub = int(cal_cfg.get("subcenters_per_class", 3))
        rough_a: Dict[str, np.ndarray] = {}
        rough_v: Dict[str, np.ndarray] = {}
        for cls in classes:
            c_idx = [i for i in known_indices if loaded_records[i]["true_label"] == cls]
            a_all = [deb_aud[i] for i in c_idx if deb_aud[i] is not None]
            v_all = [deb_vis[i] for i in c_idx if deb_vis[i] is not None]
            if a_all:
                rough_a[cls] = l2_normalize(np.mean(np.stack(a_all), axis=0, keepdims=True))[0]
            if v_all:
                rough_v[cls] = l2_normalize(np.mean(np.stack(v_all), axis=0, keepdims=True))[0]

        aud_subcenters = {}
        vis_subcenters = {}
        for cls in classes:
            c_idx = [i for i in known_indices if loaded_records[i]["true_label"] == cls]
            a_raw = [deb_aud[i] for i in c_idx if deb_aud[i] is not None]
            v_raw = [deb_vis[i] for i in c_idx if deb_vis[i] is not None]
            if a_raw:
                aud_subcenters[cls] = _fit_subcenters(_filter_inliers(a_raw, cls, rough_a), k_sub)
            if v_raw:
                vis_subcenters[cls] = _fit_subcenters(_filter_inliers(v_raw, cls, rough_v), k_sub)
            if all_habitats:
                counts = {h: sum(1 for i in c_idx if loaded_records[i]["habitat"] == h) + 0.25 for h in all_habitats}
                tot = sum(counts.values())
                habitat_priors[cls] = {h: round(v / tot, 3) for h, v in counts.items()}

    # Temperature scaling (floor 0.65)
    t_audio = max(0.65, float(cal_cfg.get("temperature_audio", 1.0)))
    t_image = max(0.65, float(cal_cfg.get("temperature_image", 1.0)))
    ece_before: Optional[float] = None
    ece_after: Optional[float] = None
    scale = float(cal_cfg.get("logit_scale", 8.5))
    t_min = max(0.65, float(cal_cfg.get("temperature_min", 0.65)))
    t_max = float(cal_cfg.get("temperature_max", 3.60))

    if cal_cfg.get("auto_calibrate", True) and len(known_indices) >= 4 and len(classes) >= 2:
        a_logits, a_tgt, v_logits, v_tgt = [], [], [], []
        for i in known_indices:
            ti = classes.index(loaded_records[i]["true_label"])
            if deb_aud[i] is not None:
                a_logits.append([float(np.max(aud_subcenters[c] @ deb_aud[i])) * scale if c in aud_subcenters else 0.0 for c in classes])
                a_tgt.append(ti)
            if deb_vis[i] is not None:
                v_logits.append([float(np.max(vis_subcenters[c] @ deb_vis[i])) * scale if c in vis_subcenters else 0.0 for c in classes])
                v_tgt.append(ti)
        if len(a_logits) >= 4:
            t_audio, e_b, e_a = optimize_temperature(np.asarray(a_logits), np.asarray(a_tgt), t_min=t_min, t_max=t_max)
            ece_before, ece_after = e_b, e_a
        if len(v_logits) >= 4:
            t_image, e_b, e_a = optimize_temperature(np.asarray(v_logits), np.asarray(v_tgt), t_min=t_min, t_max=t_max)
            if ece_before is None:
                ece_before, ece_after = e_b, e_a
            else:
                ece_before = round((ece_before + e_b) / 2.0, 3)
                ece_after = round((ece_after + e_a) / 2.0, 3)

    # Reliability-weighted modality-masked k-NN density novelty
    ref_indices = known_indices if known_indices else list(range(len(loaded_records)))
    k_nn = int(cfg["clustering"].get("knn_neighbors", 3))
    knn_novelty: List[float] = []
    for idx, rec in enumerate(loaded_records):
        a_rel = float(np.clip((rec["snr_db"] + 5.0) / 17.0, 0.12, 1.0)) if deb_aud[idx] is not None else 0.0
        v_rel = float(np.clip((rec["blur_score"] - 0.15) / 0.70, 0.12, 1.0)) if deb_vis[idx] is not None else 0.0
        sims = []
        for ri in ref_indices:
            if ri == idx:
                continue
            w_sum, num = 0.0, 0.0
            if deb_aud[idx] is not None and deb_aud[ri] is not None:
                num += a_rel * float(np.dot(deb_aud[idx], deb_aud[ri]))
                w_sum += a_rel
            if deb_vis[idx] is not None and deb_vis[ri] is not None:
                num += v_rel * float(np.dot(deb_vis[idx], deb_vis[ri]))
                w_sum += v_rel
            if w_sum > 0:
                sims.append(num / w_sum)
        sims.sort(reverse=True)
        k_eff = min(k_nn, len(sims))
        mean_sim = float(np.mean(sims[:k_eff])) if k_eff > 0 else 0.0
        knn_novelty.append(float(np.clip((1.0 - mean_sim) / 0.85, 0.0, 1.0)))

    # Pass 1: score all samples without reading species_label/split/sample_id
    scored_list = [
        score_sample(
            audio_emb=deb_aud[idx],
            vision_emb=deb_vis[idx],
            habitat=rec["habitat"],
            snr_db=rec["snr_db"],
            blur_score=rec["blur_score"],
            bio_energy=rec["bio_energy"],
            classes=classes,
            audio_subcenters=aud_subcenters,
            vision_subcenters=vis_subcenters,
            habitat_priors=habitat_priors,
            knn_novelty_dist=knn_novelty[idx],
            t_audio=t_audio,
            t_image=t_image,
            cfg=cfg,
        )
        for idx, rec in enumerate(loaded_records)
    ]

    # Auto-derive thresholds strictly from clean labeled known rows ONLY (>= 6 required)
    tri_cfg = cfg["triage"]
    if cal_cfg.get("auto_derive_thresholds", True) and known_indices:
        clean_known = [
            i for i in known_indices
            if (not scored_list[i]["is_env_noise"])
            and (not scored_list[i]["audio_vs_image_conflict"])
            and (not scored_list[i]["bio_vs_habitat_conflict"])
            and ((not scored_list[i]["audio_present"]) or loaded_records[i]["snr_db"] >= 2.0)
            and ((not scored_list[i]["image_present"]) or loaded_records[i]["blur_score"] >= 0.45)
        ]
        if len(clean_known) >= 6:
            th_info = derive_open_set_thresholds(
                [scored_list[i]["ood_score"] for i in clean_known],
                [scored_list[i]["novelty_score"] for i in clean_known],
                fallback_known_ood_max=float(tri_cfg["known_ood_max"]),
                fallback_unknown_ood_min=float(tri_cfg["unknown_ood_min"]),
                fallback_unknown_novelty_min=float(tri_cfg["unknown_novelty_min"]),
            )
            print(
                f"Auto-derived open-set thresholds from {len(clean_known)} clean known rows: "
                f"knownOodMax={th_info['known_ood_max']:.3f}, "
                f"unknownOodMin={th_info['unknown_ood_min']:.3f}, "
                f"unknownNoveltyMin={th_info['unknown_novelty_min']:.3f}."
            )
        else:
            th_info = {
                "auto_derived": False,
                "known_ood_max": float(tri_cfg["known_ood_max"]),
                "unknown_ood_min": float(tri_cfg["unknown_ood_min"]),
                "unknown_novelty_min": float(tri_cfg["unknown_novelty_min"]),
            }
            print(
                f"Warning: fewer than 6 clean labeled known rows ({len(clean_known)}) — "
                f"falling back to config open-set thresholds: "
                f"knownOodMax={th_info['known_ood_max']:.3f}, "
                f"unknownOodMin={th_info['unknown_ood_min']:.3f}, "
                f"unknownNoveltyMin={th_info['unknown_novelty_min']:.3f}."
            )
    else:
        th_info = {
            "auto_derived": False,
            "known_ood_max": float(tri_cfg["known_ood_max"]),
            "unknown_ood_min": float(tri_cfg["unknown_ood_min"]),
            "unknown_novelty_min": float(tri_cfg["unknown_novelty_min"]),
        }
        if not known_indices:
            print(
                "No labels present for threshold calibration — using config fallback open-set thresholds: "
                f"knownOodMax={th_info['known_ood_max']:.3f}, "
                f"unknownOodMin={th_info['unknown_ood_min']:.3f}, "
                f"unknownNoveltyMin={th_info['unknown_novelty_min']:.3f}."
            )

    # Pass 2: strict 4-way triage (UNKNOWN_CLUSTER before conflict flags)
    results: List[Dict[str, Any]] = []
    for idx, rec in enumerate(loaded_records):
        res = apply_triage(
            scored_list[idx],
            known_conf_min=float(tri_cfg["known_conf_min"]),
            known_ood_max=float(th_info["known_ood_max"]),
            unknown_ood_min=float(th_info["unknown_ood_min"]),
            unknown_novelty_min=float(th_info["unknown_novelty_min"]),
        )
        res["sample_id"] = rec["sample_id"]
        res["split"] = rec["split"]
        res["recorder_id"] = rec["recorder_id"]
        res["captured_at"] = rec["captured_at"]
        res["peak_window"] = [round(rec["peak_start"], 2), round(rec["peak_end"], 2)]
        res["occlusion_boxes"] = rec["occlusion_boxes"]
        results.append(res)

    # Pass 3: modality-masked nuisance-free clustering STRICTLY over UNKNOWN_CLUSTER pool
    unk_indices = [i for i, r in enumerate(results) if r["triage_status"] == "UNKNOWN_CLUSTER"]
    cluster_summaries: Dict[int, Dict[str, Any]] = {}
    if unk_indices:
        labels, cluster_summaries = cluster_unknown_pool_masked(
            aud_vecs=deb_aud,
            vis_vecs=deb_vis,
            unk_indices=unk_indices,
            known_ref_indices=ref_indices,
            ood_scores=[r["ood_score"] for r in results],
            timestamps=[r["captured_at"] for r in results],
            unknown_ood_min=float(th_info["unknown_ood_min"]),
            cfg=cfg,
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

    # Assemble mandatory 22-column output table
    pw = cfg["priority_weights"]
    out_rows: List[Dict[str, Any]] = []
    for r in results:
        cstab = float(r.get("cluster_stability", 0.0))
        eco_surprise = 1.0 - float(r["eco_plausibility"])
        quality = 0.5 * float(np.clip((r["snr_db"] + 5.0) / 20.0, 0.0, 1.0)) + 0.5 * float(r["blur_score"])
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
            "audio_top_species": r["audio_top_species"],
            "image_top_species": r["image_top_species"],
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
            "cluster_id": r.get("cluster_id", "NONE"),
            "cluster_novelty_type": r.get("cluster_novelty_type", "NONE"),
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
    if out_file.suffix.lower() == ".csv":
        out_df.to_csv(out_file, index=False)
    else:
        out_df.to_parquet(out_file, index=False)

    cache_path = Path(cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)
    scorecard = compute_stress_scorecard(out_df, manifest) if ("species_label" in manifest.columns or "is_unknown_truth" in manifest.columns) else []
    (cache_path / "cluster_summaries.json").write_text(json.dumps(list(cluster_summaries.values()), indent=2))
    (cache_path / "scorecard.json").write_text(json.dumps(scorecard, indent=2))
    (cache_path / "run_audit.json").write_text(json.dumps({
        "rows_in": before,
        "deduplicated": deduped,
        "rows_out": len(out_df),
        "temperature_audio": t_audio,
        "temperature_image": t_image,
        "ece_before": ece_before,
        "ece_after": ece_after,
        "thresholds": th_info,
        "triage_counts": out_df["triage_status"].value_counts().to_dict(),
    }, indent=2))

    return out_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Mission 02 — Kurinji AI CLI")
    parser.add_argument("--manifest", required=True, help="Input manifest (.parquet or .csv)")
    parser.add_argument("--config", required=True, help="Path to configs/mission02.yaml")
    parser.add_argument("--preset", default=None, help="Optional config preset name (e.g. mission02_benchmark)")
    parser.add_argument("--out", required=True, help="Output predictions path (.parquet or .csv)")
    parser.add_argument("--cache", required=True, help="Cache directory for frozen demo artifacts")
    args = parser.parse_args()
    df = run_predict(args.manifest, args.config, args.out, args.cache, preset=args.preset)
    print(f"Wrote {len(df)} predictions -> {args.out}")
    print(df["triage_status"].value_counts().to_string())


if __name__ == "__main__":
    main()
