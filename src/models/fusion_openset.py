"""Calibration, reliability-weighted fusion, conflict detection, open-set scoring,
and strict 4-way triage for Mission 02 — Beyond the Canopy.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np


def softmax_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = logits / max(temperature, 1e-3)
    shifted = scaled - np.max(scaled)
    exps = np.exp(shifted)
    return exps / np.maximum(np.sum(exps), 1e-12)


def energy_ood_score(logits: np.ndarray, energy_temp: float = 1.0) -> float:
    """Negative free energy mapped monotonically into [0, 1] OOD score."""
    scaled = logits / max(energy_temp, 1e-3)
    m = float(np.max(scaled))
    free_energy = -(m + float(np.log(np.sum(np.exp(scaled - m)) + 1e-12)))
    # Smooth sigmoid calibration anchored around moderate cosine logit energy
    return float(1.0 / (1.0 + np.exp(-0.9 * (free_energy + 2.8))))


def compute_habitat_priors_vec(
    habitat: str | None, classes: List[str], cfg: Dict[str, Any]
) -> np.ndarray:
    priors = cfg["taxonomy"]["habitat_priors"]
    if habitat is None or not isinstance(habitat, str) or habitat == "":
        return np.ones(len(classes), dtype=np.float32) / len(classes)
    raw = np.array([priors.get(c, {}).get(habitat, 0.08) for c in classes], dtype=np.float32)
    return raw / np.maximum(np.sum(raw), 1e-8)


def reliability_weights(
    audio_present: bool,
    image_present: bool,
    meta_present: bool,
    snr_db: float,
    blur_score: float,
    cfg: Dict[str, Any],
) -> Tuple[float, float, float]:
    """Compute modality weights dynamically scaled by signal quality & availability."""
    fcfg = cfg["fusion"]
    w_a = float(fcfg["base_weight_audio"]) if audio_present else 0.0
    w_v = float(fcfg["base_weight_image"]) if image_present else 0.0
    w_m = float(fcfg["base_weight_meta"]) if meta_present else 0.0

    if audio_present:
        q_a = np.clip(
            (snr_db - fcfg["snr_floor_db"]) / max(fcfg["snr_ceil_db"] - fcfg["snr_floor_db"], 1e-6),
            0.12,
            1.0,
        )
        w_a *= float(q_a)
    if image_present:
        q_v = np.clip(
            (blur_score - fcfg["blur_floor"]) / max(fcfg["blur_ceil"] - fcfg["blur_floor"], 1e-6),
            0.12,
            1.0,
        )
        w_v *= float(q_v)

    total = w_a + w_v + w_m
    if total < 1e-8:
        return 0.0, 0.0, 1.0
    return w_a / total, w_v / total, w_m / total


def fuse_and_triage_sample(
    audio_emb: np.ndarray | None,
    vision_emb: np.ndarray | None,
    habitat: str | None,
    snr_db: float,
    blur_score: float,
    bio_energy: float,
    classes: List[str],
    audio_protos: np.ndarray,
    vision_protos: np.ndarray,
    knn_novelty_dist: float,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Run full multimodal calibrated fusion, conflict rules, open-set scoring, and 4-way triage."""
    cal_cfg = cfg["calibration"]
    tri_cfg = cfg["triage"]
    priors = cfg["taxonomy"]["habitat_priors"]

    audio_present = audio_emb is not None
    image_present = vision_emb is not None
    meta_present = habitat is not None and isinstance(habitat, str) and habitat != ""

    scale = 6.2  # Cosine similarity logit sharpening
    aud_probs = None
    vis_probs = None
    aud_logits = np.zeros(len(classes), dtype=np.float32)
    vis_logits = np.zeros(len(classes), dtype=np.float32)
    aud_max_sim = 0.0
    vis_max_sim = 0.0

    if audio_present:
        sims = audio_protos @ audio_emb
        aud_max_sim = float(np.max(sims))
        aud_logits = sims * scale
        aud_probs = softmax_temperature(aud_logits, cal_cfg["temperature_audio"])
    if image_present:
        sims = vision_protos @ vision_emb
        vis_max_sim = float(np.max(sims))
        vis_logits = sims * scale
        vis_probs = softmax_temperature(vis_logits, cal_cfg["temperature_image"])

    meta_probs = compute_habitat_priors_vec(habitat, classes, cfg)
    w_a, w_v, w_m = reliability_weights(
        audio_present, image_present, meta_present, snr_db, blur_score, cfg
    )

    fused_probs = np.zeros(len(classes), dtype=np.float32)
    if audio_present and aud_probs is not None:
        fused_probs += w_a * aud_probs
    if image_present and vis_probs is not None:
        fused_probs += w_v * vis_probs
    if meta_present:
        fused_probs += w_m * meta_probs
    fused_probs /= np.maximum(np.sum(fused_probs), 1e-8)

    top_k_n = int(tri_cfg["top_k"])
    top_idx = np.argsort(-fused_probs)[:top_k_n]
    best_idx = int(top_idx[0])
    pred_species = classes[best_idx]
    cal_conf = float(fused_probs[best_idx])

    top_k_list = [
        {"species": classes[int(i)], "prob": round(float(fused_probs[int(i)]), 4)}
        for i in top_idx
    ]

    # Ecological plausibility P(habitat | predicted_species)
    if meta_present:
        eco_plausibility = float(priors.get(pred_species, {}).get(habitat, 0.05))
    else:
        eco_plausibility = 0.50

    # Multi-signal Open-Set Scoring: (a) Energy/MSP, (b) Sub-center prototype distance, (c) k-NN density novelty
    active_logits = np.zeros(len(classes), dtype=np.float32)
    w_bio = w_a + w_v
    if w_bio > 1e-6:
        if audio_present:
            active_logits += (w_a / w_bio) * aud_logits
        if image_present:
            active_logits += (w_v / w_bio) * vis_logits
    e_ood = energy_ood_score(active_logits, cal_cfg["energy_temp"]) if w_bio > 1e-6 else 0.72
    msp_ood = 1.0 - cal_conf
    proto_dist = 1.0 - max(
        (aud_max_sim if audio_present else 0.0),
        (vis_max_sim if image_present else 0.0),
    )
    proto_ood = float(np.clip(proto_dist / 0.85, 0.0, 1.0))

    ood_score = float(np.clip(0.38 * e_ood + 0.30 * msp_ood + 0.32 * proto_ood, 0.0, 1.0))
    novelty_score = float(np.clip(0.50 * proto_ood + 0.30 * knn_novelty_dist + 0.20 * e_ood, 0.0, 1.0))

    # Explicit conflict rules (never silently average contradictory evidence!)
    conflict_flag = False
    conflict_type = "NONE"

    if audio_present and image_present and aud_probs is not None and vis_probs is not None:
        a_top = int(np.argmax(aud_probs))
        v_top = int(np.argmax(vis_probs))
        a_conf = float(aud_probs[a_top])
        v_conf = float(vis_probs[v_top])
        # Disagreement check on top classes with meaningful confidence
        gap = abs(a_conf - float(aud_probs[v_top])) + abs(v_conf - float(vis_probs[a_top]))
        if (
            a_top != v_top
            and min(a_conf, v_conf) >= float(tri_cfg["conflict_min_single_conf"]) * 0.65
            and gap >= float(tri_cfg["conflict_prob_gap_min"])
        ):
            conflict_flag = True
            conflict_type = "AUDIO_VS_IMAGE"

    if not conflict_flag and meta_present and eco_plausibility < float(tri_cfg["eco_plausibility_min"]):
        if cal_conf >= 0.35 or (audio_present and snr_db >= 2.0):
            conflict_flag = True
            conflict_type = "BIOLOGY_VS_HABITAT"

    # Hard 4-way triage (no forced argmax!)
    is_env_noise = (
        bio_energy <= float(tri_cfg["noise_bio_energy_max"])
        and (
            (not audio_present or snr_db <= float(tri_cfg["noise_snr_max_db"]))
            and (not image_present or blur_score <= float(tri_cfg["noise_blur_max"]))
        )
    )

    if is_env_noise:
        triage_status = "ENVIRONMENTAL_NOISE"
        predicted_out = "ENVIRONMENTAL_NOISE"
        conflict_flag = False
        conflict_type = "NONE"
        explanation = f"Low bio-energy ({bio_energy:.2f}) with degraded signal (SNR {snr_db:+.1f} dB, sharpness {blur_score:.2f}); routed out prior to clustering."
    elif conflict_flag:
        triage_status = "REVIEW_CONFLICT_OR_LOW_CONF"
        predicted_out = pred_species
        if conflict_type == "AUDIO_VS_IMAGE":
            a_sp = classes[int(np.argmax(aud_probs))] if aud_probs is not None else "N/A"
            v_sp = classes[int(np.argmax(vis_probs))] if vis_probs is not None else "N/A"
            explanation = f"Modality conflict: audio indicates {a_sp} while image indicates {v_sp}; held for human review."
        else:
            explanation = f"Habitat mismatch: {pred_species} has low prior ({eco_plausibility:.2f}) in {habitat}."
    elif (
        ood_score >= float(tri_cfg["unknown_ood_min"])
        and novelty_score >= float(tri_cfg["unknown_novelty_min"])
        and (bio_energy > float(tri_cfg["noise_bio_energy_max"]) + 0.08)
    ):
        triage_status = "UNKNOWN_CLUSTER"
        predicted_out = "UNCATALOGUED_TAXA"
        explanation = f"Strong open-set signal (OOD {ood_score:.2f}, novelty {novelty_score:.2f}) distinct from all {len(classes)} known sub-centers."
    elif cal_conf >= float(tri_cfg["known_conf_min"]) and ood_score <= float(tri_cfg["known_ood_max"]):
        triage_status = "KNOWN_SPECIES"
        predicted_out = pred_species
        explanation = f"Verified {pred_species} at {cal_conf * 100:.1f}% calibrated confidence with plausible habitat prior ({eco_plausibility:.2f})."
    else:
        triage_status = "REVIEW_CONFLICT_OR_LOW_CONF"
        predicted_out = pred_species
        if not conflict_flag and cal_conf < float(tri_cfg["low_signal_conf_max"]):
            conflict_flag = True
            conflict_type = "LOW_SIGNAL_AMBIGUITY"
        explanation = f"Ambiguous signal ({cal_conf * 100:.1f}% conf, OOD {ood_score:.2f}, SNR {snr_db:+.1f} dB); abstained from forced classification."

    return {
        "audio_present": audio_present,
        "image_present": image_present,
        "meta_present": meta_present,
        "triage_status": triage_status,
        "predicted_species": predicted_out,
        "top_k": top_k_list,
        "cal_confidence": round(cal_conf, 4),
        "ood_score": round(ood_score, 4),
        "novelty_score": round(novelty_score, 4),
        "snr_db": round(snr_db, 2),
        "blur_score": round(blur_score, 3),
        "eco_plausibility": round(eco_plausibility, 3),
        "conflict_flag": bool(conflict_flag),
        "conflict_type": conflict_type,
        "weights": {"audio": round(w_a, 3), "image": round(w_v, 3), "meta": round(w_m, 3)},
        "audio_conf": round(float(np.max(aud_probs)), 3) if aud_probs is not None else None,
        "image_conf": round(float(np.max(vis_probs)), 3) if vis_probs is not None else None,
        "meta_conf": round(float(np.max(meta_probs)), 3) if meta_present else None,
        "explanation_1line": explanation,
    }
