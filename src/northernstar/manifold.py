"""Layer-10 manifold profiling, [1, W, log(1+W), 1/W] length deconfounding, Varimax, Löwdin U_sem, and C99 pre-gate."""
from __future__ import annotations

import ctypes
import json
import math
import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .dpp import PROMPT_VERB_STOP

PACKAGE_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PACKAGE_ROOT / "data"
C99_DIR = PACKAGE_ROOT / "c99"

DEFAULT_AXIS_HINTS = [
    ("z1", "concrete practical physical/everyday task", "imaginative fictional/roleplay/what-if premise"),
    ("z2", "humanities, history, linguistics, arts, or culinary lore", "software engineering, debugging, SQL/CLI, or formal equations"),
    ("z3", "interpersonal conflict, family/workplace advice, or ethics", "algorithmic design, data structures, or quantitative systems"),
    ("z4", "institutional law, policy, corporate rules, or economics", "everyday personal hobby, home repair, cooking, or health"),
    ("z5", "drafting a concrete email, letter, proposal, or structured plan", "curious 'why/how does X happen' scientific or physical phenomenon"),
    ("z6", "informal practical how-to guide", "crisp mathematical proof, geometry, or factual premise verification"),
]

RAW_DIM_MAP: dict[int, str] = {
    2: "domain_programming_technical",
    3: "axis_quantitative_analytical",
    7: "axis_formal_vs_personal",
    14: "domain_health_safety",
    19: "axis_inquiry_vs_creative",
    29: "axis_creative_vs_instructional",
    46: "axis_general_vs_specific",
    47: "format_tech_howto",
    55: "domain_lifestyle_domestic",
    59: "axis_technical_vs_interpersonal",
}

ROLEPLAY_PATTERNS = [
    re.compile(p, re.I)
    for p in (
        r"act\s+as", r"imagine\s+you", r"pretend\s+to", r"suppose\s+you",
        r"if\s+you\s+were", r"write\s+as", r"you\s+are\s+a", r"roleplay",
        r"write\s+a\s+story", r"write\s+a\s+poem", r"write\s+a\s+letter",
        r"write\s+an?\s+email", r"write\s+an?\s+essay", r"craft\s+a",
        r"draft\s+a", r"compose\s+a", r"in\s+\d+\s+words", r"in\s+\d+\s+sentences",
        r"without\s+including", r"no\s+more\s+than", r"what\s+if",
    )
]


def load_prompts_from_path(path: Path) -> list[str]:
    """Load seed prompts from `.jsonl`, `.json`, or `.txt`."""
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"Empty seed file: {path}")

    prompts: list[str] = []
    if path.suffix.lower() == ".json":
        obj = json.loads(text)
        items = obj if isinstance(obj, list) else obj.get("prompts", [])
        for it in items:
            if isinstance(it, str) and it.strip():
                prompts.append(it.strip())
            elif isinstance(it, dict):
                p = _extract_prompt_from_dict(it)
                if p:
                    prompts.append(p)
    elif path.suffix.lower() == ".jsonl":
        for ln in text.splitlines():
            if not ln.strip():
                continue
            it = json.loads(ln)
            p = it.strip() if isinstance(it, str) else _extract_prompt_from_dict(it)
            if p:
                prompts.append(p)
    else:
        prompts = [ln.strip() for ln in text.splitlines() if ln.strip()]

    if len(prompts) < 8:
        raise ValueError(f"Expected at least 8 seed prompts in {path}, got {len(prompts)}")
    return prompts


def _extract_prompt_from_dict(d: dict[str, Any]) -> str:
    for k in ("prompt", "instruction", "query", "question", "input"):
        if isinstance(d.get(k), str) and d[k].strip():
            return d[k].strip()
    if isinstance(d.get("messages"), list):
        for m in d["messages"]:
            if isinstance(m, dict) and m.get("role") == "user" and str(m.get("content", "")).strip():
                return str(m["content"]).strip()
    if isinstance(d.get("conversations"), list) and d["conversations"]:
        first = d["conversations"][0]
        return str(first.get("value", first) if isinstance(first, dict) else first).strip()
    return ""


def length_basis(word_lens: np.ndarray) -> np.ndarray:
    w = np.maximum(np.asarray(word_lens, dtype=np.float64), 1.0)
    return np.column_stack([np.ones(len(w), dtype=np.float64), w, np.log1p(w), 1.0 / w])


def length_basis_7(word_lens: np.ndarray, seq_lens: np.ndarray) -> np.ndarray:
    w = np.maximum(np.asarray(word_lens, dtype=np.float64), 1.0)
    t = np.maximum(np.asarray(seq_lens, dtype=np.float64), 1.0)
    return np.column_stack([np.ones(len(w), dtype=np.float64), w, np.log1p(w), 1.0 / w, t, np.log1p(t), 1.0 / t])


def load_bundled_16d_profile() -> dict[str, Any]:
    """Load the full-width (2,560-channel) 16D Layer-10 + 14-Archetype LIMA profile (`0` GPU required)."""
    npz = np.load(DATA_DIR / "lima_train_16d_full2560_profile.npz", allow_pickle=False)
    return {
        "mode": "full2560_16d",
        "k_axes": int(npz["k_axes"].item()),
        "beta_len": npz["beta_len"].astype(np.float64),
        "mu_tr": npz["mu_tr"].astype(np.float64),
        "W_scores": npz["W_scores"].astype(np.float64),
        "D_spatial": npz["D_spatial"].astype(np.float64),
        "U_sem": npz["U_sem"].astype(np.float64),
        "J_response": npz["J_response"].astype(np.float64),
        "mean_h10_norm": float(npz["mean_h10_norm"].item()),
        "target_coords": npz["target_coords"].astype(np.float64),
        "p25": npz["p25"].astype(np.float64),
        "p75": npz["p75"].astype(np.float64),
        "archetype_centroids": npz["archetype_centroids"].astype(np.float64),
        "archetype_names": [str(x) for x in npz["archetype_names"].tolist()],
        "axis_hints": [tuple(x) for x in json.loads(str(npz["axis_hints_json"].item()))],
    }


def project_full2560_16d_coords(
    prompts: Sequence[str],
    mean_h10: np.ndarray,
    seq_lens: Sequence[int] | np.ndarray,
    profile: dict[str, Any],
) -> np.ndarray:
    """Project full 2,560-dim `mean_h10` into `[N, 19]` coordinates (`A01..A16, ch0, ch261, log_in_words`)."""
    acts = np.asarray(mean_h10, dtype=np.float64)
    w_in = np.array([max(1, len(p.split())) for p in prompts], dtype=np.float64)
    t_in = np.maximum(np.asarray(seq_lens, dtype=np.float64), 1.0)
    L7 = length_basis_7(w_in, t_in)
    H_clean = acts - (L7 @ np.asarray(profile["beta_len"], dtype=np.float64)) - np.asarray(profile["mu_tr"], dtype=np.float64)
    Z16 = H_clean @ np.asarray(profile["W_scores"], dtype=np.float64)
    return np.column_stack([Z16, acts[:, 0], acts[:, min(261, acts.shape[1] - 1)], np.log1p(w_in)])


def varimax(Phi: np.ndarray, gamma: float = 1.0, max_iter: int = 200, tol: float = 1e-9) -> tuple[np.ndarray, np.ndarray]:
    """Orthogonal Varimax rotation returning `(rotated_loadings, R)`."""
    p, k = Phi.shape
    R = np.eye(k, dtype=np.float64)
    d = 0.0
    for _ in range(max_iter):
        d_old = d
        Lambda = Phi @ R
        u, s, vt = np.linalg.svd(
            Phi.T @ (Lambda**3 - (gamma / p) * Lambda @ np.diag(np.sum(Lambda**2, axis=0)))
        )
        R = u @ vt
        d = float(np.sum(s))
        if d_old != 0.0 and d / d_old < 1.0 + tol:
            break
    return Phi @ R, R


def lowdin_orthonormalize(M: np.ndarray) -> np.ndarray:
    """Symmetric Löwdin orthonormalization `U = (M M^T)^{-1/2} M` so `U U^T = I_K`."""
    M64 = np.asarray(M, dtype=np.float64)
    M_norm = M64 / np.maximum(np.linalg.norm(M64, axis=1, keepdims=True), 1e-12)
    eigvals, eigvecs = np.linalg.eigh(M_norm @ M_norm.T)
    eigvals = np.maximum(eigvals, 1e-8)
    inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
    U = inv_sqrt @ M_norm
    return U / np.maximum(np.linalg.norm(U, axis=1, keepdims=True), 1e-12)


def fit_custom_subspace(
    mean_h10: np.ndarray,
    last_h10: np.ndarray,
    prompts: Sequence[str],
    n_axes: int = 16,
    top_channels: int = 2560,
) -> dict[str, Any]:
    """Discover a length-deconfounded K-axis Layer-10 Varimax + Löwdin steering profile across full width."""
    n = len(prompts)
    k = min(n_axes, max(2, n // 8))
    acts = np.asarray(mean_h10, dtype=np.float64)
    last = np.asarray(last_h10, dtype=np.float64)

    w_in = np.array([max(1, len(p.split())) for p in prompts], dtype=np.float64)
    log_in = np.log1p(w_in)
    L = length_basis(w_in)

    # Select channels whose variance is NOT >80% explained by surface length (strips 1/T sinks like Ch 261!)
    ch_vars = np.var(acts, axis=0)
    cand_chs = np.argsort(ch_vars)[::-1][: min(acts.shape[1], top_channels * 3)]
    kept_chs: list[int] = []
    for ch in cand_chs:
        v = acts[:, int(ch)]
        v_z = (v - v.mean()) / (v.std() + 1e-12)
        beta, *_ = np.linalg.lstsq(L, v_z, rcond=None)
        pred = L @ beta
        r2 = 1.0 - float(np.var(v_z - pred) / (np.var(v_z) + 1e-12))
        if r2 < 0.80:
            kept_chs.append(int(ch))
            if len(kept_chs) >= top_channels:
                break
    if len(kept_chs) < k + 2:
        kept_chs = [int(c) for c in cand_chs[: max(k + 2, top_channels)]]

    X_sub = acts[:, kept_chs]
    # Use natural residual energy (raw_sd = 1) when reading full width (>=128 chs) so low-variance tail noise isn't inflated 19x
    use_cov = len(kept_chs) >= 128
    raw_mu = X_sub.mean(axis=0)
    raw_sd = np.ones(X_sub.shape[1], dtype=np.float64) if use_cov else (X_sub.std(axis=0) + 1e-12)
    Xz = (X_sub - raw_mu) / raw_sd

    beta_len, *_ = np.linalg.lstsq(L, Xz, rcond=None)
    Xres = Xz - L @ beta_len
    res_mu = Xres.mean(axis=0)
    res_sd = np.ones(X_sub.shape[1], dtype=np.float64) if use_cov else (Xres.std(axis=0) + 1e-12)
    Sz = (Xres - res_mu) / res_sd

    _, s_vals, vt = np.linalg.svd(Sz, full_matrices=False)
    sd_pcs = np.maximum(s_vals[:k] / math.sqrt(max(1, n - 1)), 1e-6)
    if use_cov:
        loadings_rot, R = varimax(vt[:k].T)
    else:
        loadings_rot, R = varimax(vt[:k].T * sd_pcs)
    W_k = (vt[:k].T / sd_pcs) @ R
    Z = Sz @ W_k

    # Canonicalize sign & order by variance
    for j in range(k):
        if loadings_rot[np.argmax(np.abs(loadings_rot[:, j])), j] < 0:
            loadings_rot[:, j] *= -1.0
            W_k[:, j] *= -1.0
            Z[:, j] *= -1.0

    # Lift Z into R^d via symmetric Löwdin orthonormalization
    H_c = last - last.mean(axis=0, keepdims=True)
    M_raw = (Z.T @ H_c) / n
    U_sem = lowdin_orthonormalize(M_raw)
    mean_h10_norm = float(np.linalg.norm(last, axis=1).mean())

    # Auto-summarize +/- pole keywords from extreme seed prompts for textual-gradient guidance
    axis_hints = []
    for j in range(k):
        idx_sorted = np.argsort(Z[:, j])
        neg_kw = _summarize_pole_keywords([prompts[i] for i in idx_sorted[: max(3, n // 10)]])
        pos_kw = _summarize_pole_keywords([prompts[i] for i in idx_sorted[-max(3, n // 10) :]])
        axis_hints.append((f"z{j+1}", neg_kw, pos_kw))

    coords = np.column_stack([Z, acts[:, 0], acts[:, min(261, acts.shape[1] - 1)], log_in])
    return {
        "mode": "custom_subspace",
        "k_axes": k,
        "kept_channels": np.array(kept_chs, dtype=np.int32),
        "raw_mu": raw_mu,
        "raw_sd": raw_sd,
        "beta_len": beta_len,
        "res_mu": res_mu,
        "res_sd": res_sd,
        "W_k": W_k,
        "U_sem": U_sem,
        "J_response": np.diag(np.full(k, 0.50, dtype=np.float64)),
        "mean_h10_norm": mean_h10_norm,
        "target_coords": coords,
        "axis_hints": axis_hints,
    }


def _summarize_pole_keywords(pole_prompts: Sequence[str]) -> str:
    cnt: Counter[str] = Counter()
    for p in pole_prompts:
        for w in re.findall(r"[a-z]{4,}", p.lower()):
            if w not in PROMPT_VERB_STOP:
                cnt[w] += 1
    top = [w for w, _ in cnt.most_common(4)]
    return ("topics like " + ", ".join(top)) if top else "distinct domain framing"


def sample_target_cloud(
    ref_coords: np.ndarray,
    n_target: int,
    jitter_scale: float = 0.08,
    seed: int = 42,
) -> np.ndarray:
    """Stratified resampling of `n_target` target coordinates from `ref_coords` with bounded jitter."""
    rng = np.random.default_rng(seed)
    m, d = ref_coords.shape
    reps = n_target // m
    extra = n_target % m
    idx = np.concatenate([np.tile(np.arange(m), reps), rng.choice(m, size=extra, replace=False)])
    rng.shuffle(idx)
    drawn = ref_coords[idx].astype(np.float64).copy()

    if jitter_scale > 0:
        stds = np.std(ref_coords, axis=0, keepdims=True)
        noise = rng.normal(0.0, jitter_scale * stds, size=drawn.shape)
        k_sem = d - 3
        drawn[:, :k_sem] += noise[:, :k_sem]
        drawn[:, k_sem] = np.clip(
            drawn[:, k_sem] + noise[:, k_sem],
            np.percentile(ref_coords[:, k_sem], 1),
            np.percentile(ref_coords[:, k_sem], 99),
        )
        drawn[:, d - 1] = np.clip(drawn[:, d - 1] + 0.5 * noise[:, d - 1], math.log1p(3), math.log1p(220))
    return drawn


class _CRoutingPrior81(ctypes.Structure):
    _fields_ = [
        ("temperature", ctypes.c_float),
        ("top_p", ctypes.c_float),
        ("budget_log_base", ctypes.c_float),
        ("budget_log_slope", ctypes.c_float),
        ("cot_verbosity_scale", ctypes.c_float),
        ("target_decomp_breadth", ctypes.c_float),
        ("token_budget_p90", ctypes.c_uint16),
        ("cell_id", ctypes.c_uint8),
        ("few_shot_card_id", ctypes.c_uint8),
        ("lora_route_id", ctypes.c_uint8),
        ("solver_route_id", ctypes.c_uint8),
        ("packed_trits", ctypes.c_uint8),
        ("eval_rubric_id", ctypes.c_uint8),
    ]


class C99TritPreGate:
    """Optional `4.1 us` C99 `tr81_route_pre_prefill` wrapper (auto-compiles `c99/trit_router_81.c` if available)."""

    def __init__(self) -> None:
        self.available = False
        self._lib: Any = None
        self._ctx: Any = None

        c_src = C99_DIR / "trit_router_81.c"
        w_bin = C99_DIR / "trit_router_weights.bin"
        so_path = C99_DIR / "libtrit_router_81.so"
        if not w_bin.exists() or not c_src.exists():
            return
        if not so_path.exists():
            try:
                subprocess.run(
                    ["gcc", "-O3", "-mavx2", "-mfma", "-fno-math-errno", "-shared", "-fPIC", str(c_src), "-lm", "-o", str(so_path)],
                    check=True,
                    capture_output=True,
                )
            except Exception:
                return
        try:
            lib = ctypes.CDLL(str(so_path))
            lib.tr81_create.argtypes = [ctypes.c_char_p]
            lib.tr81_create.restype = ctypes.c_void_p
            lib.tr81_free.argtypes = [ctypes.c_void_p]
            lib.tr81_free.restype = None
            lib.tr81_route_pre_prefill.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(_CRoutingPrior81),
                ctypes.POINTER(ctypes.c_uint16),
            ]
            lib.tr81_route_pre_prefill.restype = ctypes.c_int
            ctx_addr = lib.tr81_create(str(w_bin).encode("utf-8"))
            if ctx_addr:
                self._lib = lib
                self._ctx = ctypes.c_void_p(ctx_addr)
                self.available = True
        except Exception:
            self.available = False

    def route_trits_and_prior(self, prompt: str) -> tuple[tuple[int, int, int, int], dict[str, float]] | None:
        if not self.available:
            return None
        b = prompt.encode("utf-8", errors="ignore")
        z4 = (ctypes.c_float * 4)()
        pr = _CRoutingPrior81()
        dyn_bud = ctypes.c_uint16()
        cid = int(self._lib.tr81_route_pre_prefill(self._ctx, b, len(b), z4, ctypes.byref(pr), ctypes.byref(dyn_bud)))
        pt = int(pr.packed_trits)
        trits = (pt & 3, (pt >> 2) & 3, (pt >> 4) & 3, (pt >> 6) & 3)
        return trits, {
            "cell_id": cid,
            "temperature": round(float(pr.temperature), 3),
            "top_p": round(float(pr.top_p), 3),
            "token_budget": int(dyn_bud.value),
            "cot_verbosity_scale": round(float(pr.cot_verbosity_scale), 2),
            "eval_rubric_id": int(pr.eval_rubric_id),
        }

    def __del__(self) -> None:
        if getattr(self, "available", False) and self._lib and self._ctx:
            try:
                self._lib.tr81_free(self._ctx)
            except Exception:
                pass


class C99TritPreGate16D:
    """`7.5 us` Pure-C99 Full-Width `16D` + `14`-Archetype pre-prefill router (`c99/trit_router_16d.c`)."""

    def __init__(self) -> None:
        self.available = False
        self._lib: Any = None
        self._ctx: Any = None

        c_src = C99_DIR / "trit_router_16d.c"
        w_bin = C99_DIR / "trit_router_16d_weights.bin"
        so_path = C99_DIR / "libtrit_router_16d.so"
        if not w_bin.exists() or not c_src.exists():
            return
        if not so_path.exists():
            try:
                subprocess.run(
                    ["gcc", "-std=c99", "-O3", "-mavx2", "-mfma", "-fno-math-errno", "-shared", "-fPIC", str(c_src), "-lm", "-o", str(so_path)],
                    check=True,
                    capture_output=True,
                )
            except Exception:
                return
        try:
            lib = ctypes.CDLL(str(so_path))
            lib.tr16_create.argtypes = [ctypes.c_char_p]
            lib.tr16_create.restype = ctypes.c_void_p
            lib.tr16_free.argtypes = [ctypes.c_void_p]
            lib.tr16_free.restype = None
            lib.tr16_route_pre_prefill.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_size_t,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_uint32),
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(_CRoutingPrior81),
            ]
            lib.tr16_route_pre_prefill.restype = ctypes.c_int
            ctx_addr = lib.tr16_create(str(w_bin).encode("utf-8"))
            if ctx_addr:
                self._lib = lib
                self._ctx = ctypes.c_void_p(ctx_addr)
                self.available = True
        except Exception:
            self.available = False

    def route_16d(self, prompt: str) -> dict[str, Any] | None:
        if not self.available:
            return None
        b = prompt.encode("utf-8", errors="ignore")
        z16 = (ctypes.c_float * 16)()
        pt16 = ctypes.c_uint32(0)
        cid81 = ctypes.c_int(0)
        pr = _CRoutingPrior81()
        arch_id = int(
            self._lib.tr16_route_pre_prefill(
                self._ctx, b, len(b), z16, ctypes.byref(pt16), ctypes.byref(cid81), ctypes.byref(pr)
            )
        )
        pv = int(pt16.value)
        trits16 = tuple((pv >> (2 * a)) & 3 for a in range(16))
        nw = max(1, len(prompt.split()))
        raw_toks = 1.42 * math.expm1(float(pr.budget_log_base) + float(pr.budget_log_slope) * math.log1p(nw)) + 48.0
        dyn_bud = int(min(2048, max(128, round(raw_toks / 16.0) * 16)))
        return {
            "archetype_id": arch_id,
            "z16": tuple(round(float(z16[a]), 5) for a in range(16)),
            "trits16": trits16,
            "routing_prior": {
                "cell_id": int(cid81.value),
                "temperature": round(float(pr.temperature), 3),
                "top_p": round(float(pr.top_p), 3),
                "token_budget": dyn_bud,
                "cot_verbosity_scale": round(float(pr.cot_verbosity_scale), 2),
                "eval_rubric_id": int(pr.eval_rubric_id),
            },
        }

    def __del__(self) -> None:
        if getattr(self, "available", False) and self._lib and self._ctx:
            try:
                self._lib.tr16_free(self._ctx)
            except Exception:
                pass
