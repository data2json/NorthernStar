"""Unit tests for NorthernStar DPP, length-deconfounded Varimax/Löwdin fitting, C99 pre-gate, and prompt hygiene."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from northernstar.audit import audit_prompts
from northernstar.cli import load_profile_npz, save_profile_npz
from northernstar.dpp import HybridDiversityKernel, rare_stems, sample_k_dpp, schur_marginal_gain
from northernstar.manifold import C99TritPreGate, fit_custom_subspace, lowdin_orthonormalize
from northernstar.synthesizer import clean_synthesized_prompt


def test_dpp_kernel_and_schur_complement() -> None:
    texts = [
        "How do I debug a deadlock in PostgreSQL transactions?",
        "How can I resolve a PostgreSQL transaction deadlock?",
        "What is the best substitute for buttermilk in pancakes?",
        "Prove that every finite integral domain is a field.",
    ]
    rng = np.random.default_rng(7)
    embs = rng.normal(size=(4, 32))
    embs[1] = 0.98 * embs[0] + 0.02 * embs[1]
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)

    kern = HybridDiversityKernel()
    K = kern.compute(texts, embs)
    assert K.shape == (4, 4)
    assert np.allclose(K, K.T, atol=1e-8)

    K_A = K[:1, :1]
    K_A_inv = np.linalg.inv(K_A)
    g_dup = schur_marginal_gain(K_A_inv, kern.cross_vector(texts[:1], embs[:1], texts[1], embs[1]))
    g_nov = schur_marginal_gain(K_A_inv, kern.cross_vector(texts[:1], embs[:1], texts[3], embs[3]))
    assert g_nov > g_dup * 2.0

    picked = sample_k_dpp(K, 3, rng=rng)
    assert len(picked) == 3 and len(set(picked)) == 3


def test_custom_subspace_strips_inv_length_sink_and_orthonormalizes(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    prompts = [f"How to solve technical task number {i} " + ("detail " * (i % 18)) for i in range(48)]
    w = np.array([len(p.split()) for p in prompts], dtype=np.float64)

    mean10 = rng.normal(0.0, 0.4, size=(48, 96))
    # Inject massive 1/W attention sink on channel 0 so fit_custom_subspace must strip it
    mean10[:, 0] = 15.0 / w + rng.normal(0.0, 0.01, size=48)
    last10 = rng.normal(0.0, 1.0, size=(48, 96))

    prof = fit_custom_subspace(mean10, last10, prompts, n_axes=4, top_channels=24)
    assert 0 not in set(prof["kept_channels"].tolist()), "1/W sink channel should be dropped!"
    U = prof["U_sem"]
    assert np.allclose(U @ U.T, np.eye(prof["k_axes"]), atol=1e-6)

    z_sem = prof["target_coords"][:, : prof["k_axes"]]
    cov = np.cov(z_sem.T)
    assert np.allclose(cov, np.eye(prof["k_axes"]), atol=1e-5)

    out_npz = tmp_path / "prof.npz"
    save_profile_npz(prof, out_npz)
    loaded = load_profile_npz(out_npz)
    assert loaded["mode"] == "custom_subspace"
    assert np.allclose(loaded["U_sem"], U)


def test_prompt_hygiene_and_c99_pregate() -> None:
    assert clean_synthesized_prompt("Write a realistic prompt for an AI assistant.") == ""
    assert clean_synthesized_prompt("Theft made everything sparkle in the dark.") == ""
    assert clean_synthesized_prompt("How to fold clothes neatly?") == "How to fold clothes neatly?"
    assert "postgr" in rare_stems("PostgreSQL vacuum deadlock tuning")

    gate = C99TritPreGate()
    if gate.available:
        res = gate.route_trits_and_prior("Write a Python function to compute Fibonacci numbers with memoization.")
        assert res is not None
        trits, prior = res
        assert len(trits) == 4 and all(t in (0, 1, 2) for t in trits)
        assert 0 <= prior["cell_id"] < 81


def test_audit_prompts_smoke() -> None:
    rng = np.random.default_rng(9)
    prompts = [f"Explain distinct scientific phenomenon alpha_{i} in thermodynamics?" for i in range(16)]
    c_coords = rng.normal(size=(16, 9))
    r_coords = rng.normal(size=(32, 9))
    embs = rng.normal(size=(16, 32))
    embs /= np.linalg.norm(embs, axis=1, keepdims=True)
    rep = audit_prompts(prompts, c_coords, embs, r_coords)
    assert rep["n_prompts"] == 16
    assert rep["mean_w1_all_stds"] > 0.0
