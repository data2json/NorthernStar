"""Determinantal Point Process (DPP) sampling, RBF + Jaccard kernels, and Schur-complement marginal gain."""
from __future__ import annotations

import re
from typing import Sequence

import numpy as np
from scipy.linalg import eigh

STOP_WORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "will", "would",
    "could", "should", "may", "might", "must", "shall", "can", "this",
    "that", "these", "those", "i", "you", "he", "she", "it", "we", "they",
    "what", "which", "who", "whom", "when", "where", "why", "how", "all",
    "each", "every", "both", "few", "more", "most", "other", "some", "such",
    "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very",
    "just", "your", "our", "their", "him", "her", "its", "as", "if", "up",
    "out", "down", "there", "here", "then", "now", "any", "much", "many",
    "one", "two", "three", "first", "second", "third", "new", "old", "good",
    "bad", "best", "worst", "high", "low", "big", "small", "long", "short",
    "fast", "slow", "easy", "hard", "yes",
})

PROMPT_VERB_STOP = STOP_WORDS | frozenset({
    "write", "create", "explain", "describe", "help", "make", "give", "generate",
    "design", "develop", "provide", "compose", "draft", "build", "plan", "using",
    "include", "including", "based", "need", "want", "please", "about", "like",
    "into", "simple", "detailed", "specific", "different", "unique", "example",
})

GENERIC_NOUNS = frozenset({
    "code", "data", "system", "time", "work", "years", "year", "people", "person",
    "friend", "company", "team", "project", "file", "list", "guide", "email",
    "letter", "question", "problem", "issue", "water", "home", "city", "world",
})


def tokenize_content(text: str) -> set[str]:
    return {w for w in re.findall(r"\b\w+\b", text.lower()) if len(w) > 1 and w not in STOP_WORDS}


def rare_stems(text: str) -> set[str]:
    return {
        w[:6]
        for w in re.findall(r"[a-z]{5,}", text.lower())
        if w not in PROMPT_VERB_STOP and w not in GENERIC_NOUNS
    }


class HybridDiversityKernel:
    """Combined `w_rbf * RBF(emb) + w_lex * Jaccard(tokens)` PSD similarity kernel."""

    def __init__(
        self,
        rbf_gamma: float = 1.0,
        rbf_weight: float = 0.7,
        lexical_weight: float = 0.3,
        regularization: float = 1e-6,
    ) -> None:
        if abs((rbf_weight + lexical_weight) - 1.0) > 1e-2:
            raise ValueError("rbf_weight + lexical_weight must equal 1.0")
        self.rbf_gamma = rbf_gamma
        self.rbf_weight = rbf_weight
        self.lexical_weight = lexical_weight
        self.regularization = regularization

    def compute(self, texts: Sequence[str], embeddings: np.ndarray) -> np.ndarray:
        n = len(texts)
        if n == 0:
            return np.zeros((0, 0), dtype=np.float64)
        gram = np.asarray(embeddings, dtype=np.float64) @ np.asarray(embeddings, dtype=np.float64).T
        sq_dists = np.maximum(2.0 - 2.0 * gram, 0.0)
        K_rbf = np.exp(-self.rbf_gamma * sq_dists)

        tok_sets = [tokenize_content(t) for t in texts]
        K_lex = np.eye(n, dtype=np.float64)
        for i in range(n):
            si = tok_sets[i]
            for j in range(i + 1, n):
                sj = tok_sets[j]
                union = len(si | sj)
                sim = (len(si & sj) / union) if union > 0 else (1.0 if not si and not sj else 0.0)
                K_lex[i, j] = K_lex[j, i] = sim

        K = self.rbf_weight * K_rbf + self.lexical_weight * K_lex
        return K + self.regularization * np.eye(n, dtype=np.float64)

    def cross_vector(self, anchor_texts: Sequence[str], anchor_embs: np.ndarray, cand_text: str, cand_emb: np.ndarray) -> np.ndarray:
        """Compute `K_{w, A}` vector (`[len(A)]`) against existing anchors without rebuilding `K_A`."""
        dots = np.asarray(anchor_embs, dtype=np.float64) @ np.asarray(cand_emb, dtype=np.float64)
        sq_dists = np.maximum(2.0 - 2.0 * dots, 0.0)
        k_rbf = np.exp(-self.rbf_gamma * sq_dists)

        sc = tokenize_content(cand_text)
        k_lex = np.zeros(len(anchor_texts), dtype=np.float64)
        for i, at in enumerate(anchor_texts):
            sa = tokenize_content(at)
            u = len(sa | sc)
            k_lex[i] = (len(sa & sc) / u) if u > 0 else 0.0
        return self.rbf_weight * k_rbf + self.lexical_weight * k_lex


def schur_marginal_gain(K_A_inv: np.ndarray, k_wA: np.ndarray, k_ww: float = 1.0) -> float:
    """Exact Schur-complement determinant ratio `det(K_{A u {w}}) / det(K_A) = k_ww - k_wA^T K_A^{-1} k_wA`."""
    if K_A_inv.size == 0:
        return float(k_ww)
    gain = float(k_ww - k_wA @ K_A_inv @ k_wA)
    return max(gain, 1e-10)


def sample_k_dpp(K: np.ndarray, k: int, rng: np.random.Generator | None = None) -> list[int]:
    """Exact eigendecomposition k-DPP sampler (Kulesza & Taskar, 2012) with greedy fallback."""
    n = K.shape[0]
    if k >= n:
        return list(range(n))
    if k <= 0:
        return []
    rng = rng or np.random.default_rng(42)

    try:
        evals, evecs = eigh(K + 1e-6 * np.eye(n))
    except np.linalg.LinAlgError:
        return rng.choice(n, size=k, replace=False).tolist()

    evals = np.maximum(evals, 0.0)
    if float(evals.sum()) < 1e-10:
        return rng.choice(n, size=k, replace=False).tolist()

    # Elementary symmetric polynomials for exact k-eigenvector subset selection
    E = np.zeros((k + 1, n + 1), dtype=np.float64)
    E[0, :] = 1.0
    for l_i in range(1, k + 1):
        for n_i in range(1, n + 1):
            E[l_i, n_i] = E[l_i, n_i - 1] + evals[n_i - 1] * E[l_i - 1, n_i - 1]

    selected_eigs: list[int] = []
    rem = k
    for n_i in range(n, 0, -1):
        if rem == 0:
            break
        denom = E[rem, n_i]
        prob = (evals[n_i - 1] * E[rem - 1, n_i - 1] / denom) if denom > 0 else 0.0
        if rng.random() < min(1.0, max(0.0, prob)):
            selected_eigs.append(n_i - 1)
            rem -= 1
    if len(selected_eigs) < k:
        selected_eigs = np.argsort(evals)[::-1][:k].tolist()

    V = evecs[:, selected_eigs].astype(np.float64).copy()
    chosen: list[int] = []
    for _ in range(k):
        if V.shape[1] == 0:
            break
        probs = np.sum(V * V, axis=1)
        s = float(probs.sum())
        if s <= 1e-12:
            break
        probs /= s
        item = int(rng.choice(n, p=probs))
        chosen.append(item)
        if V.shape[1] > 1:
            j = int(np.argmax(np.abs(V[item, :])))
            piv = V[:, j].copy()
            pn = float(np.linalg.norm(piv))
            if pn > 1e-10:
                piv /= pn
                V = V - np.outer(piv, piv @ V)
            V = np.delete(V, j, axis=1)
        else:
            V = np.delete(V, 0, axis=1)

    if len(chosen) < k:
        pool = [i for i in range(n) if i not in set(chosen)]
        chosen.extend(pool[: k - len(chosen)])
    return chosen[:k]
