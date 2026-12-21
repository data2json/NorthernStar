"""NorthernStar v2 synthesis engine: inverse-Jacobian L10 steering + sequential within-wave DPP + Delta-z explorers."""
from __future__ import annotations

import math
import re
import time
from collections import Counter
from typing import Any, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from .dpp import HybridDiversityKernel, PROMPT_VERB_STOP, rare_stems, sample_k_dpp, schur_marginal_gain
from .engine import NorthernStarEngine
from .manifold import C99TritPreGate, C99TritPreGate16D, DEFAULT_AXIS_HINTS, sample_target_cloud

SCIFI_RE = re.compile(
    r"\b(alien|aliens|spaceship|space station|mars|galaxy|interstellar|time travel|time-travel|"
    r"teleport\w*|superpower\w*|superhero\w*|dragon\w*|wizard\w*|magic\w*|cyberpunk|dystopia\w*|"
    r"futuristic|zero gravity|parallel universe|portal|immortal\w*|sentient ai|twilight city|"
    r"post-apocalyptic|quantum realm|sorcerer|mythical|extraterrestrial)\b",
    re.I,
)

BAD_META_RE = re.compile(
    r"(^(here is|sure[,!]|certainly[,!]|of course[,!])|target length:|subject area:|output only the|"
    r"\b(prompt for an ai|for an ai assistant|realistic prompt|user prompt|example prompt|"
    r"standalone prompt|send to an ai|ask an ai assistant)\b)",
    re.I,
)

REQUEST_SIGNAL_RE = re.compile(
    r"(\?|^(how|what|why|when|where|who|which|can|could|would|should|is|are|do|does|did|"
    r"explain|describe|write|draft|help|give|suggest|list|compare|solve|calculate|design|"
    r"build|plan|fix|debug|tell|recommend|outline|summarize|translate|convert|prove|analyze|"
    r"check|create|make|find|show|imagine|suppose|pretend|act)\b|\b(i'm|i am|my |please|help me)\b)",
    re.I,
)


def clean_synthesized_prompt(raw: str) -> str:
    s = raw.strip()
    for stop in ("\nAssistant:", "\nAI:", "\n---", "\n\nAnswer:", "<|im_end|>"):
        if stop in s:
            s = s.split(stop, 1)[0].strip()
    s = re.sub(r"^(user prompt|prompt|query|user message)\s*:\s*", "", s, flags=re.I).strip()
    s = re.sub(r"^\d+[\.\)]\s+", "", s).strip()
    if len(s) >= 2 and ((s[0] == '"' and s[-1] == '"') or (s[0] == "'" and s[-1] == "'")):
        s = s[1:-1].strip()
    if not s or BAD_META_RE.search(s) or s.count("```") % 2 != 0:
        return ""
    w = len(s.split())
    if w < 4 or w > 180:
        return ""
    if w <= 10 and not REQUEST_SIGNAL_RE.search(s):
        return ""
    return s


def build_elicitation_prefix(
    tokenizer: Any,
    y_target: np.ndarray,
    k_sem: int,
    mode: str,
    axis_hints: Sequence[tuple[str, str, str]],
    topic_spark: str | None,
    variant: int,
) -> str:
    target_w = max(5, min(160, int(round(math.expm1(float(y_target[k_sem + 2]))))))
    seed_line = f"Subject area (use naturally, do not quote verbatim): {topic_spark}\n" if topic_spark else ""

    if mode == "calibrated" and k_sem == 6:
        z1, z2, z3, z4, z5 = (float(y_target[i]) for i in range(5))
        if z1 > 0.75:
            sys_msg = (
                "Output ONLY one standalone creative writing prompt, imaginative 'what-if' scenario, or persona/roleplay "
                "request from a user. Zero preamble or quotes."
            )
        elif target_w <= 10:
            sys_msg = (
                "Output ONLY one brief, natural everyday question or practical how-to question (5-10 words) a person would ask."
                if z4 > 0.10
                else "Output ONLY one concise, direct factual, technical, or analytical question (5-10 words). Zero preamble."
            )
        elif z4 > 0.20:
            sys_msg = (
                "Output ONLY one authentic first-person user question seeking advice on an everyday interpersonal, "
                "family, friendship, workplace, or household situation. Zero preamble or quotes."
                if z3 < -0.20
                else "Output ONLY one practical first-person or everyday user question about a personal hobby, home/kitchen task, "
                "health, parenting, or consumer decision. Zero preamble or quotes."
            )
        elif z5 < -0.55:
            sys_msg = (
                "Output ONLY one realistic request where a user asks an assistant to draft, structure, or revise a "
                "specific document, letter, outline, or plan. Zero preamble or quotes."
            )
        elif z2 > 0.35 or z3 > 0.35:
            sys_msg = (
                "Output ONLY one concrete programming, math, engineering, data, or quantitative troubleshooting question "
                "from a user. Zero preamble or quotes."
            )
        else:
            styles = [
                "Output ONLY one specific, self-contained question about history, science, law, economics, or culture. Zero preamble.",
                "Output ONLY one realistic analytical or 'why/how does this work' question a curious user would ask. Zero preamble.",
            ]
            sys_msg = styles[variant % len(styles)]
    else:
        top2 = np.argsort(np.abs(y_target[:k_sem]))[::-1][: min(2, k_sem)]
        foci = []
        for j in top2:
            if abs(float(y_target[int(j)])) >= 0.35 or not foci:
                _, neg_d, pos_d = axis_hints[int(j)]
                foci.append(pos_d if float(y_target[int(j)]) >= 0 else neg_d)
        sys_msg = (
            f"Output ONLY one realistic, standalone user prompt or question focused on {' and '.join(foci)}. "
            "Zero preamble or quotes."
        )

    usr_msg = f"{seed_line}Length: roughly ~{target_w} words (natural phrasing, NEVER mention word counts).\nOutput ONLY the raw user prompt:"
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": sys_msg}, {"role": "user", "content": usr_msg}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def evolve_explorers(
    engine: NorthernStarEngine,
    unfilled_targets: np.ndarray,
    k_sem: int,
    axis_hints: Sequence[tuple[str, str, str]],
    recent_obs_coords: np.ndarray | None,
    accepted_prompts: Sequence[str],
    used_sparks: set[str],
    seed: int,
) -> tuple[list[str], list[str]]:
    """Zero-example, stance-split Coordinate-Residual Textual Gradients."""
    mean_tgt = unfilled_targets.mean(axis=0)
    delta_z = (
        (mean_tgt[:k_sem] - recent_obs_coords[:, :k_sem].mean(axis=0))
        if (recent_obs_coords is not None and len(recent_obs_coords) > 0)
        else mean_tgt[:k_sem]
    )

    top_axes = np.argsort(np.abs(delta_z))[::-1][: min(2, k_sem)]
    directives = []
    for ax_i in top_axes:
        name, neg_desc, pos_desc = axis_hints[int(ax_i)]
        direction = pos_desc if delta_z[ax_i] >= 0 else neg_desc
        directives.append(f"{name}: shift {delta_z[ax_i]:+.2f} sigma toward {direction}")

    avoid_words: Counter[str] = Counter()
    for a in accepted_prompts:
        for w in re.findall(r"[a-z]{4,}", a.lower()):
            if w not in PROMPT_VERB_STOP:
                avoid_words[w] += 1
    banned_list = ", ".join(w for w, _ in avoid_words.most_common(24)) or "itinerary, python, garden"

    p_personal = (
        f"Manifold residual guidance: {'; '.join(directives)}.\n"
        f"Words already over-used (DO NOT repeat any of these): {banned_list}.\n"
        "List 14 completely distinct everyday personal, household, hobby, culinary, health, parenting, or interpersonal "
        "situations (2 to 4 words each, one per line, strictly real-world, NO sci-fi, NO bullet numbers)."
    )
    p_inst = (
        f"Manifold residual guidance: {'; '.join(directives)}.\n"
        f"Words already over-used (DO NOT repeat any of these): {banned_list}.\n"
        "List 14 completely distinct technical, scientific, historical, mathematical, legal, civic, or software "
        "subjects across unrelated fields (2 to 4 words each, one per line, strictly real-world, NO sci-fi, NO bullet numbers)."
    )
    prefs = [
        engine.tokenizer.apply_chat_template(
            [
                {"role": "system", "content": "Output ONLY 14 distinct 2-4 word topic phrases, one per line. Zero numbering or commentary."},
                {"role": "user", "content": msg},
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for msg in (p_personal, p_inst)
    ]
    outs = engine.generate_batched(prefs, max_new_tokens=150, temperature=0.95, seed=seed)

    def _parse(raw_txt: str) -> list[str]:
        out = []
        for ln in raw_txt.splitlines():
            cl = re.sub(r"^[\-\*\d\.\)\s]+", "", ln).strip().strip("\"'")
            key = cl.lower()
            if 2 <= len(cl.split()) <= 6 and key not in used_sparks and not SCIFI_RE.search(cl):
                used_sparks.add(key)
                out.append(cl)
        return out

    return _parse(outs[0]), _parse(outs[1])


def synthesize_prompts(
    engine: NorthernStarEngine,
    profile: dict[str, Any],
    n_target: int = 96,
    batch_size: int = 24,
    max_cosine: float = 0.755,
    initial_tau: float = 0.24,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Synthesize `n_target` manifold-matched, DPP-diversified prompts with zero external topic bank."""
    t0 = time.perf_counter()
    mode = str(profile.get("mode", "calibrated"))
    k_sem = int(profile.get("k_axes", 6))
    U_sem = np.asarray(profile["U_sem"], dtype=np.float64)
    J = np.asarray(profile["J_response"], dtype=np.float64)
    mean_h10_norm = float(profile["mean_h10_norm"])
    ref_cloud = np.asarray(profile["target_coords"], dtype=np.float64)
    raw_hints = profile.get("axis_hints", DEFAULT_AXIS_HINTS)
    axis_hints = [(str(a[0]), str(a[1]), str(a[2])) for a in raw_hints]

    target_Y = sample_target_cloud(ref_cloud, n_target=n_target, jitter_scale=0.08, seed=seed)
    d_total = target_Y.shape[1]

    col_weights = np.ones(d_total, dtype=np.float64)
    col_weights[0] = 1.15
    if k_sem >= 4:
        col_weights[3] = 1.25
    col_weights[k_sem : k_sem + 3] = [0.75, 0.55, 1.05]

    ref_mean = target_Y.mean(axis=0)
    ref_std = np.maximum(target_Y.std(axis=0), 0.15)

    K_inv = np.linalg.inv(J.T @ J + 0.14 * np.eye(k_sem)) @ J.T
    step_mag = 0.08 * mean_h10_norm
    max_delta_norm = 0.24 * mean_h10_norm
    z_base_ema = np.zeros(k_sem, dtype=np.float64)
    if mode == "calibrated" and k_sem == 6:
        z_base_ema = np.array([-0.55, 0.05, 0.15, 0.45, -0.85, 0.0], dtype=np.float64)

    c99_gate = C99TritPreGate() if (mode == "calibrated" and k_sem == 6) else None
    c99_gate16 = C99TritPreGate16D() if (mode == "full2560_16d" and k_sem == 16) else None
    target_trits4 = None
    target_trits16 = None
    if c99_gate is not None and c99_gate.available:
        orth_cfg = engine.orth_cfg
        w6 = np.column_stack([[ax["score_weights"][d] for d in engine.kept_dims] for ax in orth_cfg["canonical_6d"]["axes"]])
        w4 = np.column_stack([[ax["score_weights"][d] for d in engine.kept_dims] for ax in orth_cfg["compact_4d"]["axes"]])
        T_6to4 = np.linalg.lstsq(w6, w4, rcond=None)[0]
        p25_4 = np.array([ax["p25"] for ax in orth_cfg["compact_4d"]["axes"]])
        p75_4 = np.array([ax["p75"] for ax in orth_cfg["compact_4d"]["axes"]])
        tz4 = target_Y[:, :6] @ T_6to4
        target_trits4 = (tz4 > p25_4[None, :]).astype(int) + (tz4 >= p75_4[None, :]).astype(int)
    elif c99_gate16 is not None and c99_gate16.available and "p25" in profile and "p75" in profile:
        p25_16 = np.asarray(profile["p25"], dtype=np.float64)
        p75_16 = np.asarray(profile["p75"], dtype=np.float64)
        tz16 = target_Y[:, :16]
        target_trits16 = (tz16 > p25_16[None, :]).astype(int) + (tz16 >= p75_16[None, :]).astype(int)

    kernel = HybridDiversityKernel(rbf_gamma=1.0, rbf_weight=0.7, lexical_weight=0.3)
    rng = np.random.default_rng(seed)

    unfilled = list(range(n_target))
    matched: dict[int, tuple[str, np.ndarray]] = {}
    acc_prompts: list[str] = []
    acc_embs19: list[np.ndarray] = []
    acc_stem_sets: list[set[str]] = []
    anchor_samples: list[str] = []
    anchor_embs19: list[np.ndarray] = []
    K_A_inv = np.zeros((0, 0), dtype=np.float64)
    used_sparks: set[str] = set()
    max_anchors = 36

    running_sum = np.zeros(d_total, dtype=np.float64)
    total_generated = 0
    c99_rejected = 0
    dpp_rejected = 0
    grad_steps = 0

    pers_sparks, inst_sparks = evolve_explorers(engine, target_Y, k_sem, axis_hints, None, [], used_sparks, seed=seed)
    grad_steps += 1
    tau = initial_tau
    last_obs_coords: np.ndarray | None = None
    pre_cands: list[str] = []
    coords_c = np.zeros((0, d_total), dtype=np.float64)

    wave = 0
    while unfilled and wave < 26:
        wave += 1
        active_slots = unfilled[: min(len(unfilled), 24)]
        n_gen = max(batch_size, int(math.ceil(len(active_slots) * 1.65)))
        n_done = len(matched)
        drift = ((running_sum[:k_sem] / n_done) - ref_mean[:k_sem]) if n_done >= 10 else np.zeros(k_sem)

        if len(pers_sparks) < n_gen // 2 or len(inst_sparks) < n_gen // 2:
            new_p, new_i = evolve_explorers(
                engine, target_Y[active_slots], k_sem, axis_hints, last_obs_coords, acc_prompts, used_sparks, seed=seed + wave * 131
            )
            pers_sparks.extend(new_p)
            inst_sparks.extend(new_i)
            grad_steps += 1

        prefixes: list[str] = []
        deltas: list[np.ndarray] = []
        for g in range(n_gen):
            tid = active_slots[g % len(active_slots)]
            y_t = target_Y[tid]
            if mode == "full2560_16d" and k_sem == 16:
                is_personal = float(y_t[12] + 0.5 * y_t[9] + 0.5 * y_t[11]) > 0.15
            else:
                stance_idx = 3 if k_sem >= 4 else 0
                is_personal = float(y_t[stance_idx]) > 0.10
            if g % 4 == 0:
                spark = None
            elif is_personal and pers_sparks:
                spark = pers_sparks.pop(0)
            elif inst_sparks:
                spark = inst_sparks.pop(0)
            elif pers_sparks:
                spark = pers_sparks.pop(0)
            else:
                spark = None

            prefixes.append(build_elicitation_prefix(engine.tokenizer, y_t, k_sem, mode, axis_hints, spark, wave + g))
            err = (y_t[:k_sem] - z_base_ema) - 0.65 * drift
            alpha = np.clip(K_inv @ err, -2.6, 2.6)
            d_vec = (alpha * step_mag) @ U_sem
            dn = float(np.linalg.norm(d_vec))
            if dn > max_delta_norm:
                d_vec *= max_delta_norm / dn
            deltas.append(d_vec.astype(np.float32))

        deltas_arr = np.stack(deltas, axis=0)
        raw_outs: list[str] = []
        for s in range(0, n_gen, batch_size):
            raw_outs.extend(
                engine.generate_batched(
                    prefixes[s : s + batch_size],
                    batch_deltas_2560=deltas_arr[s : s + batch_size],
                    max_new_tokens=96,
                    temperature=0.88,
                    seed=seed + wave * 61 + s,
                )
            )
        total_generated += len(raw_outs)

        pre_cands = []
        for o in raw_outs:
            c = clean_synthesized_prompt(o)
            if not c:
                continue
            if target_trits4 is not None and c99_gate is not None and wave < 18:
                routed = c99_gate.route_trits_and_prior(c)
                if routed is not None:
                    t_pre = np.array(routed[0], dtype=int)
                    min_flips = int(np.min(np.sum(np.abs(target_trits4[active_slots] - t_pre[None, :]) == 2, axis=1)))
                    if min_flips >= 2:
                        c99_rejected += 1
                        continue
            elif target_trits16 is not None and c99_gate16 is not None and wave < 18:
                routed16 = c99_gate16.route_16d(c)
                if routed16 is not None:
                    t_pre16 = np.array(routed16["trits16"], dtype=int)
                    min_flips16 = int(np.min(np.sum(np.abs(target_trits16[active_slots] - t_pre16[None, :]) == 2, axis=1)))
                    if min_flips16 >= 5:
                        c99_rejected += 1
                        continue
            pre_cands.append(c)

        if not pre_cands:
            continue

        coords_c, embs19_c = engine.encode_prompts(pre_cands, profile=profile, batch_size=batch_size)
        last_obs_coords = coords_c
        z_base_ema = 0.85 * z_base_ema + 0.15 * np.clip(coords_c[:, :k_sem].mean(axis=0), -1.5, 1.5)

        t_sub = (target_Y[active_slots] - ref_mean) / ref_std
        c_sub = (coords_c - ref_mean) / ref_std
        diff = c_sub[:, None, :] - t_sub[None, :, :]
        cost = np.sqrt(np.mean((diff * col_weights[None, None, :]) ** 2, axis=2))

        row_ind, col_ind = linear_sum_assignment(cost)
        pairs_sorted = sorted(zip(row_ind, col_ind), key=lambda rc: float(cost[rc[0], rc[1]]))
        newly_filled = set()

        for r_i, c_j in pairs_sorted:
            if cost[r_i, c_j] > 1.32 and wave < 20:
                continue
            c_txt = pre_cands[r_i]
            c_emb = embs19_c[r_i]
            c_stems = rare_stems(c_txt)

            if acc_embs19 and wave < 22:
                max_c = float(np.max(np.stack(acc_embs19, axis=0) @ c_emb))
                stem_clash = any(len(c_stems & prev_s) >= 2 for prev_s in acc_stem_sets) if len(c_stems) >= 2 else False
                if max_c > max_cosine or stem_clash:
                    dpp_rejected += 1
                    continue

            if anchor_samples and wave < 22:
                k_wA = kernel.cross_vector(anchor_samples, np.stack(anchor_embs19, axis=0), c_txt, c_emb)
                gain = schur_marginal_gain(K_A_inv, k_wA, k_ww=1.0)
                if gain < tau:
                    dpp_rejected += 1
                    continue

            tid = active_slots[c_j]
            matched[tid] = (c_txt, coords_c[r_i])
            running_sum += coords_c[r_i]
            newly_filled.add(tid)

            acc_prompts.append(c_txt)
            acc_embs19.append(c_emb)
            acc_stem_sets.append(c_stems)
            anchor_samples.append(c_txt)
            anchor_embs19.append(c_emb)
            if len(anchor_samples) > max_anchors:
                K_anc = kernel.compute(anchor_samples, np.stack(anchor_embs19, axis=0))
                keep_idx = sample_k_dpp(K_anc, max_anchors, rng=rng)
                anchor_samples = [anchor_samples[k] for k in keep_idx]
                anchor_embs19 = [anchor_embs19[k] for k in keep_idx]
            K_cur = kernel.compute(anchor_samples, np.stack(anchor_embs19, axis=0))
            K_A_inv = np.linalg.inv(K_cur + 1e-6 * np.eye(len(anchor_samples)))

        unfilled = [u for u in unfilled if u not in newly_filled]
        tau = max(0.14, tau * 0.965)

    if unfilled and pre_cands:
        for tid in list(unfilled):
            j = tid % len(pre_cands)
            matched[tid] = (pre_cands[j], coords_c[j])

    records: list[dict[str, Any]] = []
    for idx_out, tid in enumerate(sorted(matched.keys())):
        p_txt, c_vec = matched[tid]
        rec: dict[str, Any] = {
            "idx": idx_out,
            "prompt": p_txt,
            "word_len": len(p_txt.split()),
            "coords": [round(float(x), 5) for x in c_vec],
        }
        if c99_gate is not None and c99_gate.available:
            routed = c99_gate.route_trits_and_prior(p_txt)
            if routed is not None:
                rec["routing_prior"] = routed[1]
        elif c99_gate16 is not None and c99_gate16.available:
            routed16 = c99_gate16.route_16d(p_txt)
            if routed16 is not None:
                rec["archetype_id"] = routed16["archetype_id"]
                rec["routing_prior"] = routed16["routing_prior"]
        records.append(rec)

    stats = {
        "n_synthesized": len(records),
        "wall_sec": round(time.perf_counter() - t0, 2),
        "raw_rollouts": total_generated,
        "c99_pre_rejected": c99_rejected,
        "dpp_schur_rejected": dpp_rejected,
        "coord_textual_grad_steps": grad_steps,
    }
    return records, stats


def complete_prompts(
    engine: NorthernStarEngine,
    records: Sequence[dict[str, Any]],
    batch_size: int = 8,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Generate cell-routed assistant completions using each prompt's `RoutingPrior81` decoding prior."""
    c99_gate = C99TritPreGate()
    enriched: list[dict[str, Any]] = []

    for start in range(0, len(records), batch_size):
        batch = list(records[start : start + batch_size])
        prefixes: list[str] = []
        temps: list[float] = []
        budgets: list[int] = []
        priors: list[dict[str, float]] = []

        for r in batch:
            p_txt = r["prompt"]
            pr = r.get("routing_prior")
            if pr is None and c99_gate.available:
                routed = c99_gate.route_trits_and_prior(p_txt)
                if routed is not None:
                    pr = routed[1]
            if pr is None:
                pr = {"cell_id": 40, "temperature": 0.45, "top_p": 0.90, "token_budget": 512, "cot_verbosity_scale": 1.0, "eval_rubric_id": 5}
            priors.append(pr)
            temps.append(float(pr["temperature"]))
            budgets.append(int(min(768, max(128, pr["token_budget"]))))
            prefixes.append(
                engine.tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": "You are a direct, knowledgeable assistant. Answer accurately and concisely without meta-commentary."},
                        {"role": "user", "content": p_txt},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            )

        answers = engine.generate_batched(
            prefixes,
            max_new_tokens=max(budgets),
            temperature=float(np.median(temps)),
            seed=seed + start,
        )
        for r, ans, pr in zip(batch, answers, priors):
            item = dict(r)
            item["routing_prior"] = pr
            item["completion"] = ans
            item["messages"] = [
                {"role": "user", "content": r["prompt"]},
                {"role": "assistant", "content": ans},
            ]
            enriched.append(item)
    return enriched
