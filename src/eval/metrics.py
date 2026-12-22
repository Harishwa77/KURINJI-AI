"""Evaluation scorecard metrics across stress-test regimes for Mission 02."""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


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
    """Compute AUROC, FPR@95TPR, abstention accuracy, and cluster stability per split."""
    merged = preds.merge(
        manifest[["sample_id", "species_label", "is_unknown_truth", "is_noise_truth"]],
        on="sample_id",
        how="left",
    )

    splits = sorted(merged["split"].dropna().unique())
    rows: List[Dict[str, Any]] = []

    for sp in splits:
        sub = merged[merged["split"] == sp]
        y_unk = sub["is_unknown_truth"].astype(int).values
        ood = sub["ood_score"].astype(float).values

        # Compute OOD AUROC against all known clean samples as reference baseline
        if len(np.unique(y_unk)) < 2:
            ref = merged[merged["split"] == "stress_clean"]
            comp = pd.concat([sub, ref], ignore_index=True)
            yc = comp["is_unknown_truth"].astype(int).values
            sc = comp["ood_score"].astype(float).values
            auroc = float(roc_auc_score(yc, sc)) if len(np.unique(yc)) >= 2 else None
            fpr95 = fpr_at_95_tpr(yc, sc) if len(np.unique(yc)) >= 2 else None
        else:
            auroc = float(roc_auc_score(y_unk, ood))
            fpr95 = fpr_at_95_tpr(y_unk, ood)

        # Abstention / triage accuracy
        correct = 0
        for _, r in sub.iterrows():
            if r["is_noise_truth"] and r["triage_status"] == "ENVIRONMENTAL_NOISE":
                correct += 1
            elif r["is_unknown_truth"] and r["triage_status"] == "UNKNOWN_CLUSTER":
                correct += 1
            elif (not r["is_noise_truth"]) and (not r["is_unknown_truth"]):
                if r["predicted_species"] == r["species_label"] or r["triage_status"] == "REVIEW_CONFLICT_OR_LOW_CONF":
                    correct += 1
        abstain_acc = correct / max(len(sub), 1)
        mean_stab = float(sub.loc[sub["cluster_stability"] > 0, "cluster_stability"].mean()) if (sub["cluster_stability"] > 0).any() else None

        rows.append({
            "split": sp,
            "n_samples": int(len(sub)),
            "auroc": round(auroc, 3) if auroc is not None else None,
            "fpr95": round(fpr95, 3) if fpr95 is not None else None,
            "abstention_accuracy": round(abstain_acc, 3),
            "cluster_stability": round(mean_stab, 3) if mean_stab is not None else None,
        })

    return rows
