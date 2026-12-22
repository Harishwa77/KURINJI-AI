"""Calibration, reliability-weighted fusion, conflict detection, open-set scoring,
and strict 4-way triage for Mission 02 — Kurinji AI.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def softmax_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = logits / max(temperature, 0.15)
    shifted = scaled - np.max(scaled)
    exps = np.exp(shifted)
    return exps / np.maximum(np.sum(exps), 1e-12)


def optimize_temperature(
    logit_rows: np.ndarray,
    targets: np.ndarray,
    t_min: float = 0.65,
    t_max: float = 3.60,
    step: float = 0.05,
) -> Tuple[float, float, float]:
    """Optimize temperature scalar T minimizing NLL with a floor of 0.65 to prevent over-sharpening."""
    if len(logit_rows) < 3:
        return 1.0, 0.0, 0.0

    def nll(t: float) -> float:
        losses = []
        for i in range(len(logit_rows)):
            p = softmax_temperature(logit_rows[i], t)
            losses.append(-float(np.log(max(1e-7, float(p[targets[i]])))))
        return float(np.mean(losses))

    def ece(t: float, bins: int = 8) -> float:
        counts = np.zeros(bins, dtype=np.float32)
        confs = np.zeros(bins, dtype=np.float32)
        accs = np.zeros(bins, dtype=np.float32)
        for i in range(len(logit_rows)):
            p = softmax_temperature(logit_rows[i], t)
            pred = int(np.argmax(p))
            conf = float(p[pred])
            b = min(bins - 1, int(conf * bins))
            counts[b] += 1.0
            confs[b] += conf
            accs[b] += 1.0 if pred == int(targets[i]) else 0.0
        err = 0.0
        n = float(len(logit_rows))
        for b in range(bins):
            if counts[b] > 0:
                err += (counts[b] / n) * abs(accs[b] / counts[b] - confs[b] / counts[b])
        return float(err)

    best_t = 1.0
    best_loss = nll(1.0)
    t = max(0.65, float(t_min))
    while t <= t_max + 1e-6:
        loss = nll(t)
        if loss < best_loss:
            best_loss = loss
            best_t = round(t, 2)
        t += step
    return best_t, round(ece(1.0), 3), round(ece(best_t), 3)


def derive_open_set_thresholds(
    known_ood_scores: List[float],
    known_novelty_scores: List[float],
    fallback_known_ood_max: float = 0.48,
    fallback_unknown_ood_min: float = 0.54,
    fallback_unknown_novelty_min: float = 0.52,
) -> Dict[str, Any]:
    """Auto-derive open-set thresholds strictly from clean labeled known rows ONLY."""
    if len(known_ood_scores) < 3 or len(known_novelty_scores) < 3:
        return {
            "auto_derived": False,
            "known_ood_max": float(fallback_known_ood_max),
            "unknown_ood_min": float(fallback_unknown_ood_min),
            "unknown_novelty_min": float(fallback_unknown_novelty_min),
        }
    oods = np.asarray(known_ood_scores, dtype=np.float64)
    novs = np.asarray(known_novelty_scores, dtype=np.float64)
    known_ood_max = float(np.clip(np.percentile(oods, 99), 0.15, 0.24))
    unknown_ood_min = float(np.clip(max(float(np.mean(oods) + 3.0 * np.std(oods)), known_ood_max + 0.03), 0.16, 0.24))
    unknown_novelty_min = float(np.clip(max(float(np.mean(novs) + 3.0 * np.std(novs)), 0.16), 0.16, 0.24))
    return {
        "auto_derived": True,
        "known_ood_max": round(known_ood_max, 4),
        "unknown_ood_min": round(unknown_ood_min, 4),
        "unknown_novelty_min": round(unknown_novelty_min, 4),
    }


def energy_ood_score(logits: np.ndarray, energy_temp: float = 1.0) -> float:
    """Negative free energy mapped monotonically into [0, 1] OOD score."""
    scaled = logits / max(energy_temp, 0.2)
    m = float(np.max(scaled))
    free_energy = -(m + float(np.log(np.sum(np.exp(scaled - m)) + 1e-12)))
    return float(np.clip(1.0 / (1.0 + np.exp(-0.85 * (free_energy + 2.6))), 0.0, 1.0))


def compute_habitat_priors_vec(
    habitat: str | None,
    classes: List[str],
    priors: Dict[str, Dict[str, float]],
) -> np.ndarray:
    if habitat is None or not isinstance(habitat, str) or habitat == "":
        return np.ones(len(classes), dtype=np.float32) / max(len(classes), 1)
    raw = np.array([priors.get(c, {}).get(habitat, 0.06) for c in classes], dtype=np.float32)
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


def _max_subcenter_sims(emb: np.ndarray, subcenters: Dict[str, np.ndarray], classes: List[str]) -> np.ndarray:
    sims = np.zeros(len(classes), dtype=np.float32)
    for idx, cls in enumerate(classes):
        bank = subcenters.get(cls)
        if bank is not None and len(bank) > 0:
            sims[idx] = float(np.max(bank @ emb))
    return sims


def score_sample(
    audio_emb: np.ndarray | None,
    vision_emb: np.ndarray | None,
    habitat: str | None,
    snr_db: float,
    blur_score: float,
    bio_energy: float,
    classes: List[str],
    audio_subcenters: Dict[str, np.ndarray],
    vision_subcenters: Dict[str, np.ndarray],
    habitat_priors: Dict[str, Dict[str, float]],
    knn_novelty_dist: float,
    t_audio: float,
    t_image: float,
    cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Pass 1: calibrated scoring and conflict candidate flags (no species_label/split/sample_id read)."""
    cal_cfg = cfg["calibration"]
    tri_cfg = cfg["triage"]

    audio_present = audio_emb is not None
    image_present = vision_emb is not None
    meta_present = habitat is not None and isinstance(habitat, str) and habitat != ""

    scale = float(cal_cfg.get("logit_scale", 8.5))
    aud_probs = None
    vis_probs = None
    aud_logits = np.zeros(len(classes), dtype=np.float32)
    vis_logits = np.zeros(len(classes), dtype=np.float32)
    aud_max_sim = 0.0
    vis_max_sim = 0.0

    if audio_present and audio_emb is not None:
        sims = _max_subcenter_sims(audio_emb, audio_subcenters, classes)
        aud_max_sim = float(np.max(sims))
        aud_logits = sims * scale
        aud_probs = softmax_temperature(aud_logits, t_audio)
    if image_present and vision_emb is not None:
        sims = _max_subcenter_sims(vision_emb, vision_subcenters, classes)
        vis_max_sim = float(np.max(sims))
        vis_logits = sims * scale
        vis_probs = softmax_temperature(vis_logits, t_image)

    meta_probs = compute_habitat_priors_vec(habitat, classes, habitat_priors)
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
    eco_plausibility = float(habitat_priors.get(pred_species, {}).get(habitat, 0.05)) if meta_present else 0.50

    # Reliability-weighted combined logits for Free Energy OOD & weighted sub-center distance
    w_bio = w_a + w_v
    active_logits = np.zeros(len(classes), dtype=np.float32)
    if w_bio > 1e-6:
        if audio_present:
            active_logits += (w_a / w_bio) * aud_logits
        if image_present:
            active_logits += (w_v / w_bio) * vis_logits
    e_ood = energy_ood_score(active_logits, float(cal_cfg.get("energy_temp", 1.0))) if w_bio > 1e-6 else 0.72
    msp_ood = 1.0 - cal_conf
    if w_bio > 1e-6:
        weighted_max_sim = ((w_a * aud_max_sim if audio_present else 0.0) + (w_v * vis_max_sim if image_present else 0.0)) / w_bio
        proto_ood = float(np.clip((1.0 - weighted_max_sim) / 0.85, 0.0, 1.0))
    else:
        proto_ood = 0.50

    bio_integrity = float(np.clip((bio_energy - 0.30) / 0.35, 0.25, 1.0))
    snr_integrity = float(np.clip((snr_db + 3.0) / 8.0, 0.25, 1.0))
    ood_score = float(np.clip(0.36 * e_ood + 0.28 * msp_ood + 0.36 * proto_ood, 0.0, 1.0))
    novelty_score = float(
        np.clip(
            (0.48 * proto_ood + 0.34 * knn_novelty_dist + 0.18 * e_ood) * bio_integrity * snr_integrity,
            0.0,
            1.0,
        )
    )

    audio_vs_image_conflict = False
    bio_vs_habitat_conflict = False
    a_sp = None
    v_sp = None
    a_conf = None
    v_conf = None
    if audio_present and image_present and aud_probs is not None and vis_probs is not None:
        a_top = int(np.argmax(aud_probs))
        v_top = int(np.argmax(vis_probs))
        a_conf = float(aud_probs[a_top])
        v_conf = float(vis_probs[v_top])
        a_sp = classes[a_top]
        v_sp = classes[v_top]
        gap = abs(a_conf - float(aud_probs[v_top])) + abs(v_conf - float(vis_probs[a_top]))
        if a_top != v_top and min(a_conf, v_conf) >= 0.32 and gap >= float(tri_cfg["conflict_prob_gap_min"]):
            audio_vs_image_conflict = True
    if not audio_vs_image_conflict and meta_present and eco_plausibility < float(tri_cfg["eco_plausibility_min"]) and cal_conf >= 0.35:
        bio_vs_habitat_conflict = True

    is_env_noise = (
        bio_energy <= float(tri_cfg["noise_bio_energy_max"])
        and (
            (not audio_present or snr_db <= float(tri_cfg["noise_snr_max_db"]))
            or (not image_present or blur_score <= float(tri_cfg["noise_blur_max"]))
        )
    )

    return {
        "audio_present": audio_present,
        "image_present": image_present,
        "meta_present": meta_present,
        "is_env_noise": bool(is_env_noise),
        "pred_species_raw": pred_species,
        "top_k": top_k_list,
        "cal_confidence": round(cal_conf, 4),
        "ood_score": round(ood_score, 4),
        "novelty_score": round(novelty_score, 4),
        "snr_db": round(snr_db, 2),
        "blur_score": round(blur_score, 3),
        "bio_energy": round(bio_energy, 3),
        "habitat": habitat,
        "eco_plausibility": round(eco_plausibility, 3),
        "audio_vs_image_conflict": audio_vs_image_conflict,
        "bio_vs_habitat_conflict": bio_vs_habitat_conflict,
        "audio_top_species": a_sp,
        "image_top_species": v_sp,
        "weights": {"audio": round(w_a, 3), "image": round(w_v, 3), "meta": round(w_m, 3)},
        "audio_conf": round(a_conf, 3) if a_conf is not None else None,
        "image_conf": round(v_conf, 3) if v_conf is not None else None,
        "meta_conf": round(float(np.max(meta_probs)), 3) if meta_present else None,
        "n_classes": len(classes),
    }


def apply_triage(
    scored: Dict[str, Any],
    known_conf_min: float,
    known_ood_max: float,
    unknown_ood_min: float,
    unknown_novelty_min: float,
) -> Dict[str, Any]:
    """Pass 2: Strict 4-way triage evaluating UNKNOWN_CLUSTER BEFORE modality/habitat conflicts."""
    conflict_flag = False
    conflict_type = "NONE"
    pred_out = scored["pred_species_raw"]

    if scored["is_env_noise"]:
        triage_status = "ENVIRONMENTAL_NOISE"
        pred_out = "ENVIRONMENTAL_NOISE"
        explanation = (
            f"Low bio-energy ({scored['bio_energy']:.2f}) with degraded signal "
            f"(SNR {scored['snr_db']:+.1f} dB, sharpness {scored['blur_score']:.2f}); routed out prior to clustering."
        )
    elif (
        scored["ood_score"] >= unknown_ood_min
        and scored["novelty_score"] >= unknown_novelty_min
        and not (
            scored["audio_vs_image_conflict"]
            and min(float(scored["audio_conf"] or 0.0), float(scored["image_conf"] or 0.0)) >= 0.8
        )
    ):
        triage_status = "UNKNOWN_CLUSTER"
        pred_out = "UNCATALOGUED_TAXA"
        explanation = (
            f"Strong open-set signal (OOD {scored['ood_score']:.2f}, novelty {scored['novelty_score']:.2f}) "
            f"outside all {scored['n_classes']} known sub-centers."
        )
    elif scored["audio_vs_image_conflict"] or scored["bio_vs_habitat_conflict"]:
        triage_status = "REVIEW_CONFLICT_OR_LOW_CONF"
        conflict_flag = True
        if scored["audio_vs_image_conflict"]:
            conflict_type = "AUDIO_VS_IMAGE"
            explanation = (
                f"Modality conflict: audio indicates {scored['audio_top_species']} while "
                f"image indicates {scored['image_top_species']}; held for human review."
            )
        else:
            conflict_type = "BIOLOGY_VS_HABITAT"
            explanation = (
                f"Habitat mismatch: {pred_out} has low prior ({scored['eco_plausibility']:.2f}) in {scored['habitat']}."
            )
    elif scored["cal_confidence"] >= known_conf_min and scored["ood_score"] <= known_ood_max:
        triage_status = "KNOWN_SPECIES"
        explanation = (
            f"Verified {pred_out} at {scored['cal_confidence'] * 100:.1f}% calibrated confidence "
            f"(habitat prior {scored['eco_plausibility']:.2f})."
        )
    else:
        triage_status = "REVIEW_CONFLICT_OR_LOW_CONF"
        if scored["cal_confidence"] < known_conf_min:
            conflict_flag = True
            conflict_type = "LOW_SIGNAL_AMBIGUITY"
        explanation = (
            f"Ambiguous signal ({scored['cal_confidence'] * 100:.1f}% conf, OOD {scored['ood_score']:.2f}); "
            "abstained from forced classification."
        )

    out = dict(scored)
    out.update({
        "triage_status": triage_status,
        "predicted_species": pred_out,
        "conflict_flag": bool(conflict_flag),
        "conflict_type": conflict_type,
        "explanation_1line": explanation,
    })
    return out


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
    thresholds: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Convenience single-sample wrapper preserving backward compatibility."""
    cal_cfg = cfg["calibration"]
    tri_cfg = cfg["triage"]
    a_sub = {c: audio_protos[i : i + 1] for i, c in enumerate(classes)}
    v_sub = {c: vision_protos[i : i + 1] for i, c in enumerate(classes)}
    scored = score_sample(
        audio_emb=audio_emb,
        vision_emb=vision_emb,
        habitat=habitat,
        snr_db=snr_db,
        blur_score=blur_score,
        bio_energy=bio_energy,
        classes=classes,
        audio_subcenters=a_sub,
        vision_subcenters=v_sub,
        habitat_priors=cfg["taxonomy"]["habitat_priors"],
        knn_novelty_dist=knn_novelty_dist,
        t_audio=max(0.65, float(cal_cfg["temperature_audio"])),
        t_image=max(0.65, float(cal_cfg["temperature_image"])),
        cfg=cfg,
    )
    th = thresholds or {}
    return apply_triage(
        scored,
        known_conf_min=float(tri_cfg["known_conf_min"]),
        known_ood_max=float(th.get("known_ood_max", tri_cfg["known_ood_max"])),
        unknown_ood_min=float(th.get("unknown_ood_min", tri_cfg["unknown_ood_min"])),
        unknown_novelty_min=float(th.get("unknown_novelty_min", tri_cfg["unknown_novelty_min"])),
    )
