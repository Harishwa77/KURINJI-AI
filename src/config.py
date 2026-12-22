"""Config loader and strict schema validation for Mission 02."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import yaml

MANDATORY_OUTPUT_COLUMNS: List[str] = [
    "sample_id",
    "split",
    "audio_present",
    "image_present",
    "meta_present",
    "triage_status",
    "predicted_species",
    "top_k_json",
    "cal_confidence",
    "ood_score",
    "novelty_score",
    "snr_db",
    "blur_score",
    "eco_plausibility",
    "conflict_flag",
    "conflict_type",
    "cluster_id",
    "cluster_novelty_type",
    "cluster_stability",
    "priority_score",
    "explanation_1line",
    "evidence_json",
]

VALID_TRIAGE_STATUSES = {
    "KNOWN_SPECIES",
    "ENVIRONMENTAL_NOISE",
    "UNKNOWN_CLUSTER",
    "REVIEW_CONFLICT_OR_LOW_CONF",
}

VALID_CONFLICT_TYPES = {
    "NONE",
    "AUDIO_VS_IMAGE",
    "BIOLOGY_VS_HABITAT",
    "LOW_SIGNAL_AMBIGUITY",
}

VALID_CLUSTER_NOVELTY_TYPES = {
    "NONE",
    "CANDIDATE_NOVEL_SPECIES",
    "KNOWN_VARIANT_OR_DIALECT",
    "RECURRING_BIO_MOTIF",
    "SINGLETON_ANOMALY",
}


def load_config(config_path: str | Path) -> Dict[str, Any]:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError("Config root must be a YAML mapping.")
    required_sections = [
        "project",
        "schema",
        "taxonomy",
        "features",
        "calibration",
        "fusion",
        "triage",
        "clustering",
        "priority_weights",
    ]
    missing = [s for s in required_sections if s not in cfg]
    if missing:
        raise ValueError(f"Config missing required sections: {missing}")
    cfg.setdefault("output_columns", MANDATORY_OUTPUT_COLUMNS)
    return cfg


def ensure_output_contract(df_columns: List[str]) -> None:
    missing = [c for c in MANDATORY_OUTPUT_COLUMNS if c not in df_columns]
    if missing:
        raise ValueError(
            f"Prediction output violated mandatory column contract. Missing: {missing}"
        )
