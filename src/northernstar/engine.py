"""Single-backbone Qwen/Qwen3.5-4B wrapper providing L10 + L19 dual readout and batched L10 residual steering."""
from __future__ import annotations

import gc
import json
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from accelerate import init_empty_weights
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoTokenizer
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

from .manifold import (
    DATA_DIR,
    DEFAULT_AXIS_HINTS,
    RAW_DIM_MAP,
    ROLEPLAY_PATTERNS,
    length_basis,
    load_bundled_16d_profile,
    project_full2560_16d_coords,
)


class _EarlyStopLayer(Exception):
    pass


class NorthernStarEngine:
    """Loads `Qwen/Qwen3.5-4B` text backbone once (`~7.8 GB` BF16) for generation, L10 steering, and L10+L19 readout."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3.5-4B",
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        try:
            ckpt = Path(snapshot_download(model_id, local_files_only=True))
        except Exception:
            ckpt = Path(snapshot_download(model_id))

        self.model_id = model_id
        self.device = torch.device(device)
        self.dtype = dtype
        self.tokenizer = AutoTokenizer.from_pretrained(str(ckpt), local_files_only=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        cfg_raw = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
        tcfg_dict = dict(cfg_raw.get("text_config", cfg_raw))
        tcfg_dict["_attn_implementation"] = "sdpa"
        tcfg = Qwen3_5TextConfig(**tcfg_dict)

        with init_empty_weights():
            model = Qwen3_5ForCausalLM(tcfg)

        idx_path = ckpt / "model.safetensors.index.json"
        if idx_path.exists():
            idx_map = json.loads(idx_path.read_text(encoding="utf-8"))["weight_map"]
            prefix = "model.language_model." if any(k.startswith("model.language_model.") for k in idx_map) else "model."
            shards = sorted({sh for k, sh in idx_map.items() if k.startswith(prefix)})
        else:
            prefix = "model."
            shards = ["model.safetensors"]

        state_dict: dict[str, torch.Tensor] = {}
        for sh in shards:
            with safe_open(str(ckpt / sh), framework="pt", device="cpu") as f:
                for k in f.keys():
                    if not k.startswith(prefix):
                        continue
                    new_k = "model." + k[len(prefix) :]
                    t = f.get_tensor(k)
                    if t.is_floating_point() and not new_k.endswith(("A_log", "dt_bias")):
                        t = t.to(dtype)
                    state_dict[new_k] = t

        model.load_state_dict(state_dict, strict=False, assign=True)
        model.tie_weights()
        del state_dict
        gc.collect()
        self.model = model.to(self.device).eval()

        # Load bundled LIMA 6D/4D calibration
        self.orth_cfg = json.loads((DATA_DIR / "orthogonal_axes_transform.json").read_text(encoding="utf-8"))
        self.pca_cfg = json.loads((DATA_DIR / "pca_weights.json").read_text(encoding="utf-8"))
        cal = np.load(DATA_DIR / "datamix_l10_calibration.npz")
        self.creative_betas = cal["creative_betas"]
        self.rp_max = float(cal["rp_max"])
        self.default_U_sem = cal["U_sem"].astype(np.float64)
        self.default_mean_h10_norm = float(cal["mean_h10_norm"])
        self.default_J_response = cal["J_response"].astype(np.float64)

        self.kept_dims: list[str] = self.orth_cfg["kept_dims"]
        self.creative_ids: list[int] = self.pca_cfg["meta_query_complexity"]["creative_ids"]
        self.mc_mean = np.array(self.pca_cfg["meta_query_complexity"]["pca_mean"], dtype=np.float64)
        self.mc_std = np.array(self.pca_cfg["meta_query_complexity"]["pca_std"], dtype=np.float64)
        self.mc_comp = np.array(self.pca_cfg["meta_query_complexity"]["pca_components"], dtype=np.float64)
        self.ab_comp = np.array(self.pca_cfg["axis_abstract_vs_practical"]["pca_components"], dtype=np.float64)

        prep = self.orth_cfg["preprocessing"]
        self.raw_mean = prep["raw_mean"]
        self.raw_std = prep["raw_std"]
        self.length_beta = {k: np.array(v, dtype=np.float64) for k, v in prep["length_beta"].items()}
        self.res_mean = prep["residual_mean"]
        self.res_std = prep["residual_std"]

        self.W_6d = np.zeros((len(self.kept_dims), 6), dtype=np.float64)
        for j, ax in enumerate(self.orth_cfg["canonical_6d"]["axes"]):
            for i, dname in enumerate(self.kept_dims):
                self.W_6d[i, j] = float(ax["score_weights"][dname])

    @torch.inference_mode()
    def extract_raw_l10_l19(
        self,
        texts: Sequence[str],
        batch_size: int = 24,
        max_length: int = 256,
        need_l19: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Truncated forward pass returning `(mean_h10, last_h10, unit_mean_h19)`."""
        stop_layer = 19 if need_l19 else 10
        mean10_list, last10_list, emb19_list = [], [], []
        cap: dict[str, torch.Tensor] = {}

        def _hook10(_mod, _inp, out):
            cap["h10"] = (out[0] if isinstance(out, tuple) else out).detach()
            if stop_layer == 10:
                raise _EarlyStopLayer()

        def _hook19(_mod, _inp, out):
            cap["h19"] = (out[0] if isinstance(out, tuple) else out).detach()
            raise _EarlyStopLayer()

        h10 = self.model.model.layers[10].register_forward_hook(_hook10)
        h19 = self.model.model.layers[19].register_forward_hook(_hook19) if need_l19 else None
        try:
            for start in range(0, len(texts), batch_size):
                batch = [t if t.strip() else "." for t in texts[start : start + batch_size]]
                enc = self.tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_attention_mask=True,
                )
                input_ids = enc.input_ids.to(self.device)
                attn_mask = enc.attention_mask.to(self.device)
                try:
                    self.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                except _EarlyStopLayer:
                    pass
                mask_f = attn_mask.unsqueeze(-1).float()
                denom = mask_f.sum(dim=1).clamp(min=1.0)
                t10 = cap["h10"].float()
                mean10_list.append(((t10 * mask_f).sum(dim=1) / denom).cpu().numpy())
                last10_list.append(t10[:, -1, :].cpu().numpy())
                if need_l19:
                    m19 = (cap["h19"].float() * mask_f).sum(dim=1) / denom
                    m19 = m19 / m19.norm(dim=1, keepdim=True).clamp(min=1e-8)
                    emb19_list.append(m19.cpu().numpy())
        finally:
            h10.remove()
            if h19 is not None:
                h19.remove()

        mean10 = np.concatenate(mean10_list, axis=0)
        last10 = np.concatenate(last10_list, axis=0)
        emb19 = np.concatenate(emb19_list, axis=0).astype(np.float32) if need_l19 else None
        return mean10, last10, emb19

    def project_coords(
        self,
        prompts: Sequence[str],
        mean_h10: np.ndarray,
        profile: dict[str, Any] | None = None,
        seq_lens: Sequence[int] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Project `mean_h10` into `[N, K + 3]` coordinates (`z1..zK, ch0, ch261, log_in_words`)."""
        acts = np.asarray(mean_h10, dtype=np.float64)
        n = len(prompts)
        w_in = np.array([max(1, len(p.split())) for p in prompts], dtype=np.float64)
        log_in = np.log1p(w_in)
        L = length_basis(w_in)

        if profile is not None and str(profile.get("mode", "calibrated")) == "full2560_16d":
            if seq_lens is None:
                seq_lens = [max(1, len(self.tokenizer.encode(p, add_special_tokens=False))) for p in prompts]
            return project_full2560_16d_coords(prompts, acts, seq_lens, profile)

        if profile is not None and str(profile.get("mode", "calibrated")) == "custom_subspace":
            kept_chs = profile["kept_channels"]
            X_sub = acts[:, kept_chs]
            Xz = (X_sub - profile["raw_mu"]) / profile["raw_sd"]
            Xres = Xz - L @ profile["beta_len"]
            Sz = (Xres - profile["res_mu"]) / profile["res_sd"]
            Z = Sz @ profile["W_k"]
            return np.column_stack([Z, acts[:, 0], acts[:, min(261, acts.shape[1] - 1)], log_in])

        ch0 = acts[:, 0]
        ch261 = acts[:, 261]
        raw_cols: dict[str, np.ndarray] = {dname: acts[:, cidx] for cidx, dname in RAW_DIM_MAP.items()}
        c_vals = acts[:, self.creative_ids]
        raw_cols["meta_query_complexity"] = ((c_vals - self.mc_mean) / (self.mc_std + 1e-8)) @ self.mc_comp
        c_res = c_vals - (np.column_stack([np.ones(n), ch0]) @ self.creative_betas)
        raw_cols["axis_abstract_vs_practical"] = c_res @ self.ab_comp
        rp_counts = np.array([sum(1 for pat in ROLEPLAY_PATTERNS if pat.search(p)) for p in prompts], dtype=np.float64)
        raw_cols["format_roleplay_framing"] = rp_counts / self.rp_max

        Sz = np.zeros((n, len(self.kept_dims)), dtype=np.float64)
        for i, dname in enumerate(self.kept_dims):
            z0 = (raw_cols[dname] - self.raw_mean[dname]) / self.raw_std[dname]
            res = z0 - (L @ self.length_beta[dname])
            Sz[:, i] = (res - self.res_mean[dname]) / self.res_std[dname]

        Z_6d = Sz @ self.W_6d
        return np.column_stack([Z_6d, ch0, ch261, log_in])

    def encode_prompts(
        self,
        prompts: Sequence[str],
        profile: dict[str, Any] | None = None,
        batch_size: int = 24,
    ) -> tuple[np.ndarray, np.ndarray]:
        mean10, _, emb19 = self.extract_raw_l10_l19(prompts, batch_size=batch_size, need_l19=True)
        coords = self.project_coords(prompts, mean10, profile=profile)
        assert emb19 is not None
        return coords, emb19

    def default_lima_profile(self, basis: str = "16d") -> dict[str, Any]:
        if basis == "16d":
            return load_bundled_16d_profile()
        prof = np.load(DATA_DIR / "lima_train_11d_profile.npz")
        coords9 = prof["coords_11d"][:, :9].astype(np.float64)
        return {
            "mode": "calibrated",
            "k_axes": 6,
            "U_sem": self.default_U_sem,
            "J_response": self.default_J_response,
            "mean_h10_norm": self.default_mean_h10_norm,
            "target_coords": coords9,
            "axis_hints": DEFAULT_AXIS_HINTS,
        }

    @torch.inference_mode()
    def generate_batched(
        self,
        chat_prefixes: Sequence[str],
        batch_deltas_2560: np.ndarray | None = None,
        max_new_tokens: int = 96,
        temperature: float = 0.88,
        top_p: float = 0.92,
        seed: int = 42,
    ) -> list[str]:
        if not chat_prefixes:
            return []
        handle = None
        if batch_deltas_2560 is not None:
            delta_t = torch.tensor(batch_deltas_2560, device=self.device, dtype=self.dtype).unsqueeze(1)

            def _steer_hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                if h.shape[0] == delta_t.shape[0]:
                    h_s = h + delta_t
                else:
                    h_s = h
                return (h_s,) + out[1:] if isinstance(out, tuple) else h_s

            handle = self.model.model.layers[10].register_forward_hook(_steer_hook)

        try:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
            enc = self.tokenizer(
                list(chat_prefixes), return_tensors="pt", padding=True, truncation=True, max_length=1536
            ).to(self.device)
            p_len = enc.input_ids.shape[1]
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
                "repetition_penalty": 1.05,
            }
            if temperature > 0:
                gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": top_p})
            else:
                gen_kwargs.update({"do_sample": False})
            out_ids = self.model.generate(**enc, **gen_kwargs)
            decoded = self.tokenizer.batch_decode(out_ids[:, p_len:], skip_special_tokens=True)
            return [re.sub(r"^\s*<think>.*?</think>\s*", "", d, flags=re.S).strip() for d in decoded]
        finally:
            if handle is not None:
                handle.remove()
