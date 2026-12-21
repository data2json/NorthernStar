# NorthernStar — Manifold-Bounded Zero-Corpus Synthetic Dataset Generation

**NorthernStar** pairs [DataVOYAGER](https://github.com/data2json/DataVOYAGER)'s training-free Determinantal Point Process (DPP) topical repulsion with [qwen-l10](https://github.com/data2json/qwen-l10)'s length-deconfounded Layer-10 (`layers[10]`) residual manifold and inverse-Jacobian activation steering.

- **Companion writeups:**
  - [NorthernStar: Stopping DataVOYAGER's Sci-Fi Drift with Layer-10 Coordinates](https://logprobs.top/2026/12/northernstar-fixing-datavoyager-scifi-drift/)
  - [Variance-Sorted Residuals and the 16D Layer-10 Prompt Atlas](https://logprobs.top/2026/12/variance-sorted-residuals-and-16d-l10-prompt-atlas/)
- **Full-Width `16D` + `14`-Archetype Manifold (`v0.2.0` default):** reads all `2,560` Layer-10 channels (capturing `29.14%` of unseen `LIMA-test` clean variance across `ch[64..2559]`, `3.0×` the legacy 17-channel `6D` basis) with a **`7.5 µs` (`133,919 prompts/s/core`)** pure-C99 `16D` pre-gate (`c99/trit_router_16d.c`, `r = 0.758` mean across all 16 axes, `98.94%` within-1-trit accuracy).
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

### Blind Full-Width `16D` + `14`-Archetype Audit (`benchmarks/l10_16d_c99_and_synthesis_eval.json`)

Re-auditing the same zero-corpus arms across all **16 full-width Layer-10 axes** (including the 10 tail-heavy axes in `ch[64..2559]` that none of the synthesis runs saw during generation) and **14 empirical prompt archetypes**:

| Arm (`0` external topic seeds) | Full `16D` `W1` ↓ | `10` Unseen Tail Axes `W1` ↓ | `A10` Travel `W1` ↓ | `16×16` Corr MAE ↓ | `14`-Archetype Coverage ↑ | Archetype TVD vs. `LIMA-test` ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Human `LIMA-train` 96-row floor* | *`0.245 σ`* | *`0.217 σ`* | *`0.362 σ`* | *`0.126`* | *`14 / 14`* | *`0.257`* |
| `unsteered_llm` *(`42.7%` travel itineraries!)* | `0.478 σ` | `0.528 σ` | `0.652 σ` | `0.192` | `11 / 14` | `0.558` |
| `stock_voyager` *(`6` archetypes `0.0%`)* | `0.687 σ` | `0.763 σ` | `1.083 σ` | `0.186` | `8 / 14` | `0.584` |
| `l10_only_no_bank` *(6D L10 only, no DPP)* | `0.413 σ` | `0.427 σ` | `0.357 σ` | `0.193` | `11 / 14` | `0.354` |
| **`northernstar` (`v2`)** | **`0.309 σ`** | **`0.297 σ`** | **`0.206 σ`** | **`0.139`** | **`13 / 14`** | **`0.284`** |

---

## Quickstart & CLI

```bash
pip install -e .
pytest -q
```

### 1. Synthesize directly from the bundled LIMA Full-Width 16D manifold (`--basis 16d` default, or `--basis 6d`)
```bash
northernstar generate --n 96 -o synth_prompts.jsonl
northernstar generate --n 32 --with-completions -o synth_sft.jsonl
```

### 2. Fit a manifold profile to *your own* seed prompts (`50–1,000+` prompts)
```bash
# Option A: Project your seed distribution onto the bundled full-width 16D L10 basis (or --basis 6d)
northernstar fit --seeds my_seeds.jsonl --mode calibrated --basis 16d -o my_profile.npz

# Option B: Discover a custom K-axis length-deconfounded full-2560-channel Layer-10 Varimax + Lowdin basis
northernstar fit --seeds my_seeds.jsonl --mode custom-subspace --axes 16 -o custom_profile.npz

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
