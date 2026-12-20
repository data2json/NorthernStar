# NorthernStar — Manifold-Bounded Zero-Corpus Synthetic Dataset Generation

**NorthernStar** pairs [DataVOYAGER](https://github.com/data2json/DataVOYAGER)'s training-free Determinantal Point Process (DPP) topical repulsion with [qwen-l10](https://github.com/data2json/qwen-l10)'s length-deconfounded Layer-10 (`layers[10]`) residual manifold and inverse-Jacobian activation steering.

- **Companion writeup:** [NorthernStar: Stopping DataVOYAGER's Sci-Fi Drift with Layer-10 Coordinates](https://logprobs.top/2026/12/northernstar-fixing-datavoyager-scifi-drift/)
- **Zero external topic corpus:** no `no_robots` or scraped web topic banks required.
- **Zero extra embedding model (`-8 GB` VRAM):** extracts macro task/register coordinates at `layers[10]` and dense topical DPP embeddings at `layers[19]` in a single truncated forward pass on `Qwen/Qwen3.5-4B` (`~7.8 GB` BF16 total), with optional `4.1 µs` pure-C99 pre-screening (`c99/trit_router_81.c`).
- **Fixes both failure modes simultaneously:** prevents unsteered LLMs from collapsing onto high-prior clichés (`25%` Python scripts, `7.3%` Kyoto itineraries) *and* prevents unbounded DataVOYAGER from drifting off the human manifold into 45-word surrealist sci-fi (`"quantum entanglement negotiator"`, `"bioluminescent fungi diplomacy"`).

---

## Frozen 4-Arm Benchmark vs. Locked-Out `LIMA-test` (`N = 300`, Zero External Topic Bank)

All arms run locally on `Qwen/Qwen3.5-4B` (`N = 96` prompts per arm, calibrated strictly on `LIMA-train` `N = 1,030` and evaluated on locked-out `LIMA-test` `N = 300`; full dumps in `benchmarks/`):

| Arm (`0` external topic seeds) | Accepted | Wall Time | 9D `W1` ↓ | 6D Sem `W1` ↓ | `9×9` Corr MAE ↓ | Median Words | Within-Quad DPP LogDet ↑ | NN Collision (`cos > 0.78`) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Human `LIMA-train` 96-row floor* | `96/96` | — | *`0.312 σ`* | *`0.286 σ`* | *`0.109`* | *`15.0`* | *`-0.3608`* | *`65.6%`* |
| `unsteered_llm` (`T = 0.90`) | `96/96` | `17.3 s` | `0.640 σ` | `0.451 σ` | `0.224` | `29.0` | `-0.6027` | `97.9%` |
| `stock_voyager` *(unbounded DPP + prose gradients)* | `56/96` *(stalled)* | `474.5 s` | `0.968 σ` | `0.891 σ` | `0.144` | `37.0` | `-0.5152` | `100.0%` |
| `l10_only_no_bank` *(L10 steering, no DPP)* | `96/96` | `65.1 s` | `0.392 σ` | `0.412 σ` | `0.129` | `13.0` | `-0.4603` | `85.4%` |
| **`northernstar` (`v2`)** | **`96/96`** | **`254.0 s`** | **`0.326 σ`** | **`0.318 σ`** | **`0.097`** | **`13.0`** | **`-0.3184`** | **`16.7%`** |

---

## Quickstart & CLI

```bash
pip install -e .
pytest -q
```

### 1. Synthesize directly from the bundled LIMA 6D manifold (out-of-the-box)
```bash
northernstar generate --n 96 -o synth_prompts.jsonl
northernstar generate --n 32 --with-completions -o synth_sft.jsonl
```

### 2. Fit a manifold profile to *your own* seed prompts (`50–1,000+` prompts)
```bash
# Option A: Project your seed distribution onto the audited 6D L10 basis + empirical 6x6 response Jacobian
northernstar fit --seeds my_seeds.jsonl --mode calibrated -o my_profile.npz

# Option B: Discover a custom K-axis length-deconfounded Layer-10 Varimax + Lowdin basis from raw activations
northernstar fit --seeds my_seeds.jsonl --mode custom-subspace --axes 5 -o custom_profile.npz

# Generate & audit against your seed profile
northernstar generate --profile my_profile.npz --n 200 -o my_synth.jsonl
northernstar audit --candidates my_synth.jsonl --profile my_profile.npz
```

---

## How It Works

1. **Length-Deconfounded Layer-10 Reference (`manifold.py`):** Regresses `[1, W, log(1+W), 1/W]` out of `layers[10]` activations (stripping `O(1/T)` position-0 attention-sink channels like `Ch 261`), fits whitened Varimax coordinates `z1..zK` (`Cov(z) = I_K`), and lifts them via symmetric Löwdin orthonormalization `U_sem = (M M^T)^(-1/2) M`.
2. **Stance-Split `Δz` Coordinate Textual Gradients (`synthesizer.py`):** Instead of stock VOYAGER's blind prose critique (*"be more novel"* → sci-fi drift), NorthernStar feeds the exact coordinate residual `Δz = z_target - z_obs` + already-used vocabulary bans into a zero-example explorer refiner split into personal/first-person vs. institutional/technical single-use topic sparks.
3. **Damped Inverse-Jacobian `Δh_10` Steering + `4.1 µs` C99 Pre-Gate:** Preconditions residual steering via `(J^T J + λI)^(-1) J^T` with online integral drift cancellation, then drops opposite-pole `Low ↔ High` misfires on CPU in `4.1 µs` (`c99/trit_router_81.c`) before GPU encoding.
4. **Sequential Within-Wave DPP & Rare-Stem Gate (`dpp.py`):** Evaluates Hungarian matches in ascending manifold-cost order, updating the `0.7 * RBF(L19) + 0.3 * Jaccard` Schur-complement inverse `K_A^(-1)` and rare-stem set *live* inside each wave so cousin prompts cannot slip through in the same batch.

## License

Apache-2.0.
