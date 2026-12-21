"""Objective macro-manifold Wasserstein-1 & micro-DPP diversity auditing."""
from __future__ import annotations

import re
from collections import Counter
from typing import Any, Sequence

import numpy as np
from scipy.stats import wasserstein_distance

from .dpp import HybridDiversityKernel, PROMPT_VERB_STOP
from .manifold import load_bundled_16d_profile
from .synthesizer import SCIFI_RE


def audit_prompts(
    cand_prompts: Sequence[str],
    cand_coords: np.ndarray,
    cand_embs19: np.ndarray,
    ref_coords: np.ndarray,
    archetype_centroids: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute standardized Wasserstein-1, joint correlation MAE, DPP log-det volume, and collision rate."""
    n = len(cand_prompts)
    d = cand_coords.shape[1]
    k_sem = d - 3

    w1_dims = []
    for j in range(d):
        r_col = ref_coords[:, j]
        c_col = cand_coords[:, j]
        r_sd = max(1e-6, float(np.std(r_col)))
        w1_dims.append(float(wasserstein_distance(r_col, c_col) / r_sd))

    corr_ref = np.nan_to_num(np.corrcoef(ref_coords, rowvar=False), nan=0.0)
    corr_c = np.nan_to_num(np.corrcoef(cand_coords, rowvar=False), nan=0.0)
    corr_mae = float(np.mean(np.abs(corr_ref - corr_c)))

    words = np.array([len(p.split()) for p in cand_prompts], dtype=np.float64)
    scifi_hits = sum(1 for p in cand_prompts if SCIFI_RE.search(p))

    kernel = HybridDiversityKernel(rbf_gamma=1.0, rbf_weight=0.7, lexical_weight=0.3)
    K = kernel.compute(cand_prompts, cand_embs19)
    _, logdet = np.linalg.slogdet(K + 1e-3 * np.eye(n))
    global_logdet = float(logdet / n)

    if k_sem >= 3:
        quad_ids = (cand_coords[:, 1] >= 0).astype(int) * 2 + (cand_coords[:, 2] >= 0).astype(int)
    else:
        quad_ids = (cand_coords[:, 0] >= 0).astype(int)
    q_lds = []
    for q in range(4):
        idx = np.where(quad_ids == q)[0]
        if len(idx) >= 4:
            Kq = K[np.ix_(idx, idx)]
            _, ldq = np.linalg.slogdet(Kq + 1e-3 * np.eye(len(idx)))
            q_lds.append(float(ldq / len(idx)))
    within_quad_logdet = float(np.mean(q_lds)) if q_lds else global_logdet

    cos_mat = np.asarray(cand_embs19, dtype=np.float64) @ np.asarray(cand_embs19, dtype=np.float64).T
    np.fill_diagonal(cos_mat, -1.0)
    nn_cos = np.max(cos_mat, axis=1) if n > 1 else np.zeros(n)

    doc_freq: Counter[str] = Counter()
    vocab: set[str] = set()
    for p in cand_prompts:
        toks = {w for w in re.findall(r"[a-z]{4,}", p.lower()) if w not in PROMPT_VERB_STOP}
        vocab.update(toks)
        for w in toks:
            doc_freq[w] += 1

    out: dict[str, Any] = {
        "n_prompts": n,
        "mean_w1_all_stds": round(float(np.mean(w1_dims)), 4),
        "mean_w1_semantic_stds": round(float(np.mean(w1_dims[:k_sem])), 4),
        "w1_per_dim_stds": [round(x, 4) for x in w1_dims],
        "corr_mae": round(corr_mae, 4),
        "mean_words": round(float(words.mean()), 2),
        "median_words": round(float(np.median(words)), 1),
        "pct_over_35_words": round(100.0 * float(np.mean(words > 35)), 1),
        "pct_scifi_fantasy_lexical": round(100.0 * scifi_hits / max(1, n), 1),
        "global_dpp_logdet_per_item": round(global_logdet, 4),
        "within_quadrant_dpp_logdet_per_item": round(within_quad_logdet, 4),
        "mean_nn_l19_cosine": round(float(nn_cos.mean()), 4),
        "nn_collision_rate_cos_gt_0p78_pct": round(100.0 * float(np.mean(nn_cos > 0.78)), 1),
        "unique_content_words": len(vocab),
        "top_repeated_words": doc_freq.most_common(8),
    }

    if archetype_centroids is None and k_sem == 16:
        try:
            archetype_centroids = load_bundled_16d_profile()["archetype_centroids"]
        except Exception:
            archetype_centroids = None

    if archetype_centroids is not None and archetype_centroids.shape[1] == k_sem:
        cen = np.asarray(archetype_centroids, dtype=np.float64)
        n_arch = cen.shape[0]
        zc_u = cand_coords[:, :k_sem] / np.maximum(np.linalg.norm(cand_coords[:, :k_sem], axis=1, keepdims=True), 1e-12)
        zr_u = ref_coords[:, :k_sem] / np.maximum(np.linalg.norm(ref_coords[:, :k_sem], axis=1, keepdims=True), 1e-12)
        ac = np.argmax(zc_u @ cen.T, axis=1)
        ar = np.argmax(zr_u @ cen.T, axis=1)
        pc = np.bincount(ac, minlength=n_arch).astype(np.float64) / max(1, len(ac))
        pr = np.bincount(ar, minlength=n_arch).astype(np.float64) / max(1, len(ar))
        out["archetypes_covered"] = int(np.sum(np.bincount(ac, minlength=n_arch) > 0))
        out["archetypes_total"] = int(n_arch)
        out["archetype_tvd"] = round(0.5 * float(np.sum(np.abs(pc - pr))), 4)
        out["archetype_hist_pct"] = [round(float(x * 100.0), 1) for x in pc]

    return out
