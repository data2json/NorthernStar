"""CLI entrypoint for NorthernStar (`northernstar fit | generate | complete | audit`)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .audit import audit_prompts
from .engine import NorthernStarEngine
from .manifold import fit_custom_subspace, load_prompts_from_path
from .synthesizer import complete_prompts, synthesize_prompts


def save_profile_npz(profile: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "mode": np.array(str(profile["mode"])),
        "k_axes": np.array(int(profile["k_axes"]), dtype=np.int32),
        "U_sem": np.asarray(profile["U_sem"], dtype=np.float64),
        "J_response": np.asarray(profile["J_response"], dtype=np.float64),
        "mean_h10_norm": np.array(float(profile["mean_h10_norm"]), dtype=np.float64),
        "target_coords": np.asarray(profile["target_coords"], dtype=np.float64),
        "axis_hints_json": np.array(json.dumps(profile["axis_hints"])),
    }
    if str(profile["mode"]) == "custom_subspace":
        for k in ("kept_channels", "raw_mu", "raw_sd", "beta_len", "res_mu", "res_sd", "W_k"):
            payload[k] = np.asarray(profile[k])
    elif str(profile["mode"]) == "full2560_16d":
        for k in ("beta_len", "mu_tr", "W_scores", "D_spatial", "p25", "p75", "archetype_centroids", "archetype_names"):
            if k in profile:
                payload[k] = np.asarray(profile[k])
    np.savez(out_path, **payload)


def load_profile_npz(path: Path) -> dict[str, Any]:
    npz = np.load(path, allow_pickle=False)
    mode = str(npz["mode"].item())
    prof: dict[str, Any] = {
        "mode": mode,
        "k_axes": int(npz["k_axes"].item()),
        "U_sem": npz["U_sem"],
        "J_response": npz["J_response"],
        "mean_h10_norm": float(npz["mean_h10_norm"].item()),
        "target_coords": npz["target_coords"],
        "axis_hints": [tuple(x) for x in json.loads(str(npz["axis_hints_json"].item()))],
    }
    if mode == "custom_subspace":
        for k in ("kept_channels", "raw_mu", "raw_sd", "beta_len", "res_mu", "res_sd", "W_k"):
            prof[k] = npz[k]
    elif mode == "full2560_16d":
        for k in ("beta_len", "mu_tr", "W_scores", "D_spatial", "p25", "p75", "archetype_centroids"):
            if k in npz.files:
                prof[k] = npz[k]
        if "archetype_names" in npz.files:
            prof["archetype_names"] = [str(x) for x in npz["archetype_names"].tolist()]
    return prof


def cmd_fit(args: argparse.Namespace) -> None:
    prompts = load_prompts_from_path(args.seeds)
    engine = NorthernStarEngine(model_id=args.model, device=args.device)
    mean10, last10, _ = engine.extract_raw_l10_l19(prompts, batch_size=args.batch_size, need_l19=False)

    if args.mode == "custom-subspace":
        prof = fit_custom_subspace(mean10, last10, prompts, n_axes=args.axes)
    else:
        prof = engine.default_lima_profile(basis=args.basis)
        prof["target_coords"] = engine.project_coords(prompts, mean10, profile=prof)

    save_profile_npz(prof, args.output)
    print(f"Saved {prof['mode']} manifold profile ({len(prompts)} seeds, k={prof['k_axes']} axes) -> {args.output}")


def cmd_generate(args: argparse.Namespace) -> None:
    engine = NorthernStarEngine(model_id=args.model, device=args.device)
    prof = load_profile_npz(args.profile) if args.profile else engine.default_lima_profile(basis=args.basis)

    records, stats = synthesize_prompts(
        engine,
        prof,
        n_target=args.n,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    if args.with_completions:
        records = complete_prompts(engine, records, batch_size=max(4, args.batch_size // 2), seed=args.seed)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    print(f"Synthesized {len(records)} records -> {args.output}")
    print(json.dumps(stats, indent=2))


def cmd_complete(args: argparse.Namespace) -> None:
    raw_lines = [ln for ln in args.prompts.read_text(encoding="utf-8").splitlines() if ln.strip()]
    records = [json.loads(ln) if ln.lstrip().startswith("{") else {"idx": i, "prompt": ln} for i, ln in enumerate(raw_lines)]
    engine = NorthernStarEngine(model_id=args.model, device=args.device)
    done = complete_prompts(engine, records, batch_size=args.batch_size, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(json.dumps(r) for r in done) + "\n", encoding="utf-8")
    print(f"Wrote {len(done)} completed records -> {args.output}")


def cmd_audit(args: argparse.Namespace) -> None:
    cand_prompts = load_prompts_from_path(args.candidates)
    engine = NorthernStarEngine(model_id=args.model, device=args.device)
    prof = load_profile_npz(args.profile) if args.profile else engine.default_lima_profile(basis=args.basis)
    ref_coords = prof["target_coords"]
    if args.reference:
        ref_prompts = load_prompts_from_path(args.reference)
        ref_coords, _ = engine.encode_prompts(ref_prompts, profile=prof, batch_size=args.batch_size)

    cand_coords, cand_embs19 = engine.encode_prompts(cand_prompts, profile=prof, batch_size=args.batch_size)
    report = audit_prompts(
        cand_prompts, cand_coords, cand_embs19, ref_coords,
        archetype_centroids=prof.get("archetype_centroids"),
    )
    print(json.dumps(report, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(prog="northernstar", description="Manifold-bounded zero-corpus synthetic dataset generator.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_fit = sub.add_parser("fit", help="Fit a Layer-10 manifold & steering profile from a seed file.")
    p_fit.add_argument("--seeds", type=Path, required=True, help="Path to seed prompts (.jsonl, .json, or .txt)")
    p_fit.add_argument("-o", "--output", type=Path, required=True, help="Output .npz profile path")
    p_fit.add_argument("--mode", choices=["calibrated", "custom-subspace"], default="calibrated")
    p_fit.add_argument("--basis", choices=["16d", "6d"], default="16d", help="Bundled full-width 16D (default) or legacy 6D basis")
    p_fit.add_argument("--axes", type=int, default=16)
    p_fit.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p_fit.add_argument("--device", default="cuda")
    p_fit.add_argument("--batch-size", type=int, default=24)
    p_fit.set_defaults(func=cmd_fit)

    p_gen = sub.add_parser("generate", help="Synthesize manifold-matched, DPP-diversified prompts.")
    p_gen.add_argument("--profile", type=Path, default=None, help="Optional .npz profile (defaults to LIMA full-width 16D profile)")
    p_gen.add_argument("--basis", choices=["16d", "6d"], default="16d", help="Bundled full-width 16D (default) or legacy 6D basis")
    p_gen.add_argument("--n", type=int, default=96, help="Number of prompts to synthesize")
    p_gen.add_argument("-o", "--output", type=Path, required=True, help="Output .jsonl path")
    p_gen.add_argument("--with-completions", action="store_true", help="Also generate cell-routed assistant completions")
    p_gen.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p_gen.add_argument("--device", default="cuda")
    p_gen.add_argument("--batch-size", type=int, default=24)
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.set_defaults(func=cmd_generate)

    p_comp = sub.add_parser("complete", help="Generate cell-routed completions for an existing prompt JSONL.")
    p_comp.add_argument("--prompts", type=Path, required=True)
    p_comp.add_argument("-o", "--output", type=Path, required=True)
    p_comp.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p_comp.add_argument("--device", default="cuda")
    p_comp.add_argument("--batch-size", type=int, default=8)
    p_comp.add_argument("--seed", type=int, default=42)
    p_comp.set_defaults(func=cmd_complete)

    p_aud = sub.add_parser("audit", help="Audit W1 manifold fidelity and DPP topical diversity.")
    p_aud.add_argument("--candidates", type=Path, required=True)
    p_aud.add_argument("--profile", type=Path, default=None)
    p_aud.add_argument("--basis", choices=["16d", "6d"], default="16d")
    p_aud.add_argument("--reference", type=Path, default=None)
    p_aud.add_argument("-o", "--output", type=Path, default=None)
    p_aud.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p_aud.add_argument("--device", default="cuda")
    p_aud.add_argument("--batch-size", type=int, default=24)
    p_aud.set_defaults(func=cmd_audit)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
