"""Nuisance-free clustering & biological pattern intelligence for Mission 02.

Key safeguards:
1. Pre-cluster scrubbing: confirmed noise/artifacts are excluded.
2. Within-class residual CORAL-lite debiasing (falls back to group-mean centering when unlabeled).
3. Modality-masked cosine similarity (never zero-pads missing vision/audio into clustering distances).
4. Average-linkage cosine graph clustering with best-match Jaccard bootstrap stability.
5. Novelty tagging: stable high-OOD clusters are tagged CANDIDATE_NOVEL_SPECIES regardless of
   missing-modality drop rate or maxKnownSim.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.features.bio_features import l2_normalize


def debias_by_group(
    embeddings: np.ndarray, groups: List[str], strength: float = 0.82
) -> np.ndarray:
    """Unsupervised recorder/microphone/lighting shift removal via group-mean centering + L2 norm."""
    if len(embeddings) == 0:
        return embeddings
    global_mean = np.mean(embeddings, axis=0, keepdims=True)
    debiased = embeddings.copy().astype(np.float32)
    for g in sorted(set(groups)):
        idx = [i for i, gg in enumerate(groups) if gg == g]
        if len(idx) >= 2:
            g_mean = np.mean(debiased[idx], axis=0, keepdims=True)
            debiased[idx] = debiased[idx] - strength * (g_mean - global_mean)
    return l2_normalize(debiased, axis=1)


def debias_by_residual(
    vecs: Sequence[Optional[np.ndarray]],
    groups: List[str],
    known_indices: List[int],
    labels: Sequence[Optional[str]],
    strength: float = 0.82,
) -> List[Optional[np.ndarray]]:
    """Estimate per-recorder shift from within-class residuals on labeled known rows only."""
    present_known = [i for i in known_indices if vecs[i] is not None and labels[i] is not None]
    present_all = [i for i, v in enumerate(vecs) if v is not None]
    out: List[Optional[np.ndarray]] = [v.copy() if v is not None else None for v in vecs]
    if len(present_all) < 3:
        return out

    if len(present_known) < 6:
        mat = np.stack([vecs[i] for i in present_all]).astype(np.float32)
        deb = debias_by_group(mat, [groups[i] for i in present_all], strength=strength)
        for k, gi in enumerate(present_all):
            out[gi] = deb[k]
        return out

    by_class: Dict[str, List[int]] = {}
    for i in present_known:
        by_class.setdefault(str(labels[i]), []).append(i)
    class_protos = {
        c: l2_normalize(np.mean(np.stack([vecs[i] for i in idxs]), axis=0, keepdims=True))[0]
        for c, idxs in by_class.items()
    }

    res_by_group: Dict[str, List[np.ndarray]] = {}
    for i in present_known:
        v = vecs[i]
        assert v is not None
        lbl = str(labels[i])
        best_c = max(class_protos.keys(), key=lambda c: float(np.dot(v, class_protos[c])))
        if best_c == lbl and float(np.dot(v, class_protos[lbl])) >= 0.4:
            res_by_group.setdefault(groups[i], []).append(v - class_protos[lbl])

    shifts = {
        g: np.mean(np.stack(diffs), axis=0)
        for g, diffs in res_by_group.items()
        if len(diffs) >= 2
    }
    for i, v in enumerate(vecs):
        if v is not None and groups[i] in shifts:
            out[i] = l2_normalize((v - strength * shifts[groups[i]]).reshape(1, -1))[0]
    return out


def masked_cosine_similarity(
    a_list: Sequence[Optional[np.ndarray]],
    v_list: Sequence[Optional[np.ndarray]],
    i: int,
    j: int,
) -> float:
    """Average cosine similarity strictly over shared present modalities (no zero-padding bias)."""
    total = 0.0
    count = 0
    if a_list[i] is not None and a_list[j] is not None:
        total += float(np.dot(a_list[i], a_list[j]))  # type: ignore[arg-type]
        count += 1
    if v_list[i] is not None and v_list[j] is not None:
        total += float(np.dot(v_list[i], v_list[j]))  # type: ignore[arg-type]
        count += 1
    return total / count if count > 0 else 0.0


def _average_linkage_cosine_clusters(
    sim_mat: np.ndarray, threshold: float, min_cluster_size: int
) -> np.ndarray:
    """Deterministic average-linkage cosine clustering (prevents single-edge bridges)."""
    n = sim_mat.shape[0]
    if n == 0:
        return np.array([], dtype=int)
    clusters: List[List[int]] = [[i] for i in range(n)]
    while len(clusters) > 1:
        best_a, best_b, best_sim = -1, -1, -1e9
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                sub = sim_mat[np.ix_(clusters[a], clusters[b])]
                avg = float(np.mean(sub))
                if avg > best_sim:
                    best_sim = avg
                    best_a, best_b = a, b
        if best_sim < threshold or best_a < 0:
            break
        clusters[best_a] = clusters[best_a] + clusters[best_b]
        del clusters[best_b]

    labels = np.full(n, -1, dtype=int)
    cid = 1
    for members in sorted(clusters, key=len, reverse=True):
        if len(members) >= min_cluster_size:
            for m in members:
                labels[m] = cid
            cid += 1
    return labels


def cluster_unknown_pool_masked(
    aud_vecs: Sequence[Optional[np.ndarray]],
    vis_vecs: Sequence[Optional[np.ndarray]],
    unk_indices: List[int],
    known_ref_indices: List[int],
    ood_scores: Sequence[float],
    timestamps: List[str],
    unknown_ood_min: float,
    cfg: Dict[str, Any],
) -> Tuple[np.ndarray, Dict[int, Dict[str, Any]]]:
    """Modality-masked average-linkage clustering with best-match Jaccard bootstrap stability."""
    c_cfg = cfg["clustering"]
    n = len(unk_indices)
    if n == 0:
        return np.array([], dtype=int), {}

    sim_mat = np.eye(n, dtype=np.float32)
    for i in range(n):
        for j in range(i + 1, n):
            s = masked_cosine_similarity(aud_vecs, vis_vecs, unk_indices[i], unk_indices[j])
            sim_mat[i, j] = s
            sim_mat[j, i] = s

    threshold = float(c_cfg["cosine_edge_threshold"])
    min_size = int(c_cfg["min_cluster_size"])
    labels = _average_linkage_cosine_clusters(sim_mat, threshold, min_size)

    rng = np.random.default_rng(int(cfg["project"]["seed"]))
    n_runs = int(c_cfg["bootstrap_runs"])
    sub_n = max(2, int(round(float(c_cfg["bootstrap_frac"]) * n)))
    cluster_scores: Dict[int, List[float]] = {int(c): [] for c in set(labels) if c > 0}

    for _ in range(n_runs):
        sub_local = np.sort(rng.choice(n, size=sub_n, replace=False))
        sub_sim = sim_mat[np.ix_(sub_local, sub_local)]
        sub_labels = _average_linkage_cosine_clusters(sub_sim, threshold, max(2, min_size - 1))
        sub_cids = [int(c) for c in set(sub_labels) if c > 0]
        for cid in cluster_scores:
            base_set = {pos for pos, li in enumerate(sub_local) if labels[li] == cid}
            if not base_set:
                continue
            best_j = 0.0
            for scid in sub_cids:
                sc_set = {pos for pos, sl in enumerate(sub_labels) if sl == scid}
                inter = len(base_set & sc_set)
                union = len(base_set | sc_set)
                if union > 0:
                    best_j = max(best_j, inter / union)
            cluster_scores[cid].append(best_j)

    summaries: Dict[int, Dict[str, Any]] = {}
    parsed_days = pd.to_datetime([timestamps[gi] for gi in unk_indices], errors="coerce")

    for cid in sorted(cluster_scores.keys()):
        local_mem = np.where(labels == cid)[0]
        global_mem = [unk_indices[i] for i in local_mem]

        mean_internal = [
            float(np.mean([sim_mat[i, j] for j in local_mem if j != i])) if len(local_mem) > 1 else 1.0
            for i in local_mem
        ]
        medoid_local = int(local_mem[int(np.argmax(mean_internal))])
        boundary_local = int(local_mem[int(np.argmin(mean_internal))])

        max_known_sim = 0.0
        for gi in global_mem:
            for ki in known_ref_indices:
                if ki == gi:
                    continue
                s = masked_cosine_similarity(aud_vecs, vis_vecs, gi, ki)
                if s > max_known_sim:
                    max_known_sim = s

        mean_ood = float(np.mean([ood_scores[gi] for gi in global_mem]))
        stability = float(np.mean(cluster_scores[cid])) if cluster_scores[cid] else 0.55
        cross_modal_rate = float(
            np.mean([aud_vecs[gi] is not None and vis_vecs[gi] is not None for gi in global_mem])
        )
        unique_days = int(len({d.date() for d in parsed_days[local_mem] if pd.notna(d)}))

        if stability >= float(c_cfg["novel_min_stability"]) and (
            mean_ood >= unknown_ood_min or max_known_sim < float(c_cfg["variant_known_sim_min"])
        ):
            novelty_type = "CANDIDATE_NOVEL_SPECIES"
        elif max_known_sim >= float(c_cfg["variant_known_sim_min"]) and mean_ood < unknown_ood_min:
            novelty_type = "KNOWN_VARIANT_OR_DIALECT"
        elif unique_days >= int(c_cfg["motif_min_recurrence_days"]):
            novelty_type = "RECURRING_BIO_MOTIF"
        else:
            novelty_type = "SINGLETON_ANOMALY"

        summaries[cid] = {
            "cluster_id": f"CLU_{cid:02d}",
            "size": int(len(global_mem)),
            "stability": round(stability, 3),
            "novelty_type": novelty_type,
            "mean_ood": round(mean_ood, 4),
            "max_known_similarity": round(max_known_sim, 3),
            "cross_modal_rate": round(cross_modal_rate, 3),
            "recurrence_days": unique_days,
            "medoid_idx": int(medoid_local),
            "boundary_idx": int(boundary_local),
        }

    return labels, summaries


def cluster_unknown_pool(
    vecs: np.ndarray,
    recorders: List[str],
    timestamps: List[str],
    cross_modal_flags: List[bool],
    known_protos: np.ndarray,
    cfg: Dict[str, Any],
) -> Tuple[np.ndarray, Dict[int, Dict[str, Any]]]:
    """Backwards-compatible dense-matrix clustering entry point."""
    debiased = debias_by_group(vecs, recorders, strength=float(cfg["clustering"]["debias_strength"]))
    n = len(debiased)
    k = len(known_protos)
    all_vecs: List[Optional[np.ndarray]] = [debiased[i] for i in range(n)] + [known_protos[i] for i in range(k)]
    vis_placeholder: List[Optional[np.ndarray]] = [
        debiased[i] if cross_modal_flags[i] else None for i in range(n)
    ] + [None] * k
    all_ts = list(timestamps) + [""] * k
    ood_pad = [1.0] * n + [0.0] * k
    return cluster_unknown_pool_masked(
        aud_vecs=all_vecs,
        vis_vecs=vis_placeholder,
        unk_indices=list(range(n)),
        known_ref_indices=list(range(n, n + k)),
        ood_scores=ood_pad,
        timestamps=all_ts,
        unknown_ood_min=float(cfg["triage"]["unknown_ood_min"]),
        cfg=cfg,
    )
