"""Nuisance-free clustering & biological pattern intelligence for Mission 02.

Key safeguards:
1. Pre-cluster scrubbing: confirmed noise/artifacts are excluded.
2. Recorder/environment debiasing: group-mean centering (CORAL-lite) + L2 norm.
3. Cosine graph clustering (connected components / greedy modularity sweep)
   with bootstrap stability scoring.
4. Cluster pattern intelligence: medoid & boundary exemplars, temporal recurrence,
   cross-modal co-occurrence, and taxonomy tag assignment.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.features.bio_features import l2_normalize


def debias_by_group(
    embeddings: np.ndarray, groups: List[str], strength: float = 0.82
) -> np.ndarray:
    """Remove recorder/microphone/lighting shift via group-mean centering + L2 norm."""
    if len(embeddings) == 0:
        return embeddings
    global_mean = np.mean(embeddings, axis=0, keepdims=True)
    debiased = embeddings.copy().astype(np.float32)
    unique_groups = sorted(set(groups))
    for g in unique_groups:
        idx = [i for i, gg in enumerate(groups) if gg == g]
        if len(idx) >= 2:
            g_mean = np.mean(debiased[idx], axis=0, keepdims=True)
            shift = g_mean - global_mean
            debiased[idx] = debiased[idx] - strength * shift
    return l2_normalize(debiased, axis=1)


def _cosine_graph_clusters(
    vecs: np.ndarray, threshold: float, min_cluster_size: int
) -> np.ndarray:
    """Deterministic cosine similarity graph clustering (label propagation / CC)."""
    n = len(vecs)
    if n == 0:
        return np.array([], dtype=int)
    sim = vecs @ vecs.T
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for i in range(n):
        for j in range(i + 1, n):
            if sim[i, j] >= threshold:
                union(i, j)

    comps: Dict[int, List[int]] = {}
    for i in range(n):
        r = find(i)
        comps.setdefault(r, []).append(i)

    labels = np.full(n, -1, dtype=int)
    cid = 1
    for members in sorted(comps.values(), key=len, reverse=True):
        if len(members) >= min_cluster_size:
            for m in members:
                labels[m] = cid
            cid += 1
    return labels


def _adjusted_pair_agreement(base: np.ndarray, sub: np.ndarray, indices: np.ndarray) -> float:
    """Fast pairwise co-clustering consistency across bootstrap subsamples."""
    b = base[indices]
    agree = 0
    total = 0
    m = len(indices)
    for i in range(m):
        for j in range(i + 1, m):
            same_b = (b[i] == b[j]) and b[i] > 0
            same_s = (sub[i] == sub[j]) and sub[i] > 0
            if same_b or same_s:
                total += 1
                if same_b == same_s:
                    agree += 1
    return float(agree / max(total, 1))


def cluster_unknown_pool(
    vecs: np.ndarray,
    recorders: List[str],
    timestamps: List[str],
    cross_modal_flags: List[bool],
    known_protos: np.ndarray,
    cfg: Dict[str, Any],
) -> Tuple[np.ndarray, Dict[int, Dict[str, Any]]]:
    """Run nuisance-scrubbed clustering with bootstrap stability & taxonomy tagging."""
    c_cfg = cfg["clustering"]
    if len(vecs) == 0:
        return np.array([], dtype=int), {}

    debiased = debias_by_group(vecs, recorders, strength=float(c_cfg["debias_strength"]))
    labels = _cosine_graph_clusters(
        debiased,
        threshold=float(c_cfg["cosine_edge_threshold"]),
        min_cluster_size=int(c_cfg["min_cluster_size"]),
    )

    # Bootstrap stability sweep
    rng = np.random.default_rng(cfg["project"]["seed"])
    n_runs = int(c_cfg["bootstrap_runs"])
    frac = float(c_cfg["bootstrap_frac"])
    n = len(debiased)
    sub_n = max(2, int(round(frac * n)))

    cluster_scores: Dict[int, List[float]] = {int(c): [] for c in set(labels) if c > 0}
    for _ in range(n_runs):
        idx = np.sort(rng.choice(n, size=sub_n, replace=False))
        sub_labels = _cosine_graph_clusters(
            debiased[idx],
            threshold=float(c_cfg["cosine_edge_threshold"]),
            min_cluster_size=max(2, int(c_cfg["min_cluster_size"]) - 1),
        )
        for cid in cluster_scores:
            members_mask = labels[idx] == cid
            if np.sum(members_mask) >= 2:
                score = _adjusted_pair_agreement(labels, sub_labels, idx)
                cluster_scores[cid].append(score)

    # Pattern intelligence per cluster
    summaries: Dict[int, Dict[str, Any]] = {}
    parsed_days = pd.to_datetime(timestamps, errors="coerce")

    for cid in sorted(cluster_scores.keys()):
        mem = np.where(labels == cid)[0]
        c_vecs = debiased[mem]
        centroid = l2_normalize(np.mean(c_vecs, axis=0, keepdims=True))[0]
        sims_to_centroid = c_vecs @ centroid
        medoid_local = int(np.argmax(sims_to_centroid))
        boundary_local = int(np.argmin(sims_to_centroid))

        max_known_sim = float(np.max(c_vecs @ known_protos.T))
        stability = float(np.mean(cluster_scores[cid])) if cluster_scores[cid] else 0.55
        cross_modal_rate = float(np.mean([cross_modal_flags[i] for i in mem]))
        unique_days = int(len({d.date() for d in parsed_days[mem] if pd.notna(d)}))

        if max_known_sim >= float(c_cfg["variant_known_sim_min"]):
            novelty_type = "KNOWN_VARIANT_OR_DIALECT"
        elif (
            stability >= float(c_cfg["novel_min_stability"])
            and cross_modal_rate >= float(c_cfg["novel_min_cross_modal_rate"])
        ):
            novelty_type = "CANDIDATE_NOVEL_SPECIES"
        elif unique_days >= int(c_cfg["motif_min_recurrence_days"]):
            novelty_type = "RECURRING_BIO_MOTIF"
        else:
            novelty_type = "SINGLETON_ANOMALY"

        summaries[cid] = {
            "cluster_id": f"CLU_{cid:02d}",
            "size": int(len(mem)),
            "stability": round(stability, 3),
            "novelty_type": novelty_type,
            "max_known_similarity": round(max_known_sim, 3),
            "cross_modal_rate": round(cross_modal_rate, 3),
            "recurrence_days": unique_days,
            "medoid_idx": int(mem[medoid_local]),
            "boundary_idx": int(mem[boundary_local]),
        }

    return labels, summaries
