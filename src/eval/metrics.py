"""Evaluation scorecard metrics across stress-test regimes for Mission 02."""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

UNKNOWN_KEYWORDS = ("unknown", "unseen", "novel", "uncatalogued")
NOISE_KEYWORDS = ("noise", "background", "artifact", "empty")


def _is_unknown_label(lbl: Any) -> bool:
    s = str(lbl or "").strip().lower()
    return any(kw in s for kw in UNKNOWN_KEYWORDS)


def _is_noise_label(lbl: Any) -> bool:
    s = str(lbl or "").strip().lower()
    return any(kw in s for kw in NOISE_KEYWORDS)


def fpr_at_95_tpr(y_true: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return 0.0
    fpr, tpr, _ = roc_curve(y_true, scores)
    idx = np.where(tpr >= 0.95)[0]
    if len(idx) == 0:
        return 1.0
    return float(fpr[idx[0]])


def compute_stress_scorecard(
    preds: pd.DataFrame, manifest: pd.DataFrame
) -> List[Dict[str, Any]]:
    """Compute AUROC, FPR@95TPR, known accuracy, unknown recall, noise rejection, conflict detection, and cluster counts."""
    cols = ["sample_id"]
    if "species_label" in manifest.columns:
        cols.append("species_label")
    if "is_unknown_truth" in manifest.columns:
        cols.append("is_unknown_truth")
    if "is_noise_truth" in manifest.columns:
        cols.append("is_noise_truth")

    m_dedup = manifest[cols].drop_duplicates(subset=["sample_id"], keep="first")
    merged = preds.merge(m_dedup, on="sample_id", how="left")

    if "is_unknown_truth" not in merged.columns:
        merged["is_unknown_truth"] = merged["species_label"].apply(_is_unknown_label) if "species_label" in merged.columns else False
    if "is_noise_truth" not in merged.columns:
        merged["is_noise_truth"] = merged["species_label"].apply(_is_noise_label) if "species_label" in merged.columns else False

    merged["is_unknown_truth"] = merged["is_unknown_truth"].fillna(False).astype(bool)
    merged["is_noise_truth"] = merged["is_noise_truth"].fillna(False).astype(bool)

    non_noise_global = merged[~merged["is_noise_truth"]]
    global_auroc = None
    global_fpr95 = None
    if len(non_noise_global["is_unknown_truth"].unique()) >= 2:
        yg = non_noise_global["is_unknown_truth"].astype(int).values
        sg = non_noise_global["ood_score"].astype(float).values
        global_auroc = float(roc_auc_score(yg, sg))
        global_fpr95 = fpr_at_95_tpr(yg, sg)

    splits = sorted(merged["split"].dropna().unique())
    rows: List[Dict[str, Any]] = []

    for sp in splits:
        sub = merged[merged["split"] == sp]
        sub_nn = sub[~sub["is_noise_truth"]]
        y_unk = sub_nn["is_unknown_truth"].astype(int).values
        ood = sub_nn["ood_score"].astype(float).values

        if len(np.unique(y_unk)) >= 2:
            auroc = float(roc_auc_score(y_unk, ood))
            fpr95 = fpr_at_95_tpr(y_unk, ood)
        else:
            auroc = global_auroc
            fpr95 = global_fpr95

        known_sub = sub[(~sub["is_unknown_truth"]) & (~sub["is_noise_truth"])]
        unk_sub = sub[sub["is_unknown_truth"]]
        noise_sub = sub[sub["is_noise_truth"]]

        known_acc = (
            float((known_sub["predicted_species"] == known_sub["species_label"]).mean())
            if len(known_sub) > 0 and "species_label" in known_sub.columns
            else None
        )
        unknown_recall = (
            float((unk_sub["triage_status"] == "UNKNOWN_CLUSTER").mean())
            if len(unk_sub) > 0
            else None
        )
        noise_rejection = (
            float((noise_sub["triage_status"] == "ENVIRONMENTAL_NOISE").mean())
            if len(noise_sub) > 0
            else None
        )
        conflict_detection = (
            float((sub["triage_status"] == "REVIEW_CONFLICT_OR_LOW_CONF").mean())
            if sp == "conflict"
            else None
        )

        correct = 0
        for _, r in sub.iterrows():
            if r["is_noise_truth"] and r["triage_status"] == "ENVIRONMENTAL_NOISE":
                correct += 1
            elif r["is_unknown_truth"] and r["triage_status"] == "UNKNOWN_CLUSTER":
                correct += 1
            elif (not r["is_noise_truth"]) and (not r["is_unknown_truth"]):
                if (
                    ("species_label" in sub.columns and r["predicted_species"] == r["species_label"])
                    or r["triage_status"] == "REVIEW_CONFLICT_OR_LOW_CONF"
                ):
                    correct += 1
        abstain_acc = correct / max(len(sub), 1)
        cluster_ids = sorted(
            c for c in sub["cluster_id"].dropna().unique() if c not in ("NONE", "SINGLETON")
        )
        mean_stab = (
            float(sub.loc[sub["cluster_stability"] > 0, "cluster_stability"].mean())
            if (sub["cluster_stability"] > 0).any()
            else None
        )

        rows.append({
            "split": sp,
            "n_samples": int(len(sub)),
            "auroc": round(auroc, 3) if auroc is not None else None,
            "fpr95": round(fpr95, 3) if fpr95 is not None else None,
            "known_accuracy": round(known_acc, 3) if known_acc is not None else None,
            "unknown_recall": round(unknown_recall, 3) if unknown_recall is not None else None,
            "noise_rejection": round(noise_rejection, 3) if noise_rejection is not None else None,
            "conflict_detection": round(conflict_detection, 3) if conflict_detection is not None else None,
            "abstention_accuracy": round(abstain_acc, 3),
            "cluster_count": int(len(cluster_ids)),
            "cluster_stability": round(mean_stab, 3) if mean_stab is not None else None,
            "triage_counts": sub["triage_status"].value_counts().to_dict(),
        })

    return rows
