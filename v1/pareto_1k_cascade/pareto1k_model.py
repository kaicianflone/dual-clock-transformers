"""Option 1K-Lite Unified Model:
  - Supports both `arch_mode="d4h"` (exact match to Option 1J Dual-Clock D4H) and
    `arch_mode="full_rope"` (matched 30M standard Full-RoPE Transformer baseline, zero SSMax, zero Fourier Ring).
  - Adds `generate_cached_with_patch(...)` supporting single-step prefill activation patching
    + optional `force_first_token` for 3-way multi-column carry propagation dissociation:
      (1) Free-running DAS cascade (`patch_fn=DAS`, `force_first_token=None`)
      (2) Forced-output-digit control (`patch_fn=None`, `force_first_token=d_target`)
      (3) Internal-only KV propagation probe (`patch_fn=DAS`, `force_first_token=d_clean`)
"""
from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
V1_DIR = THIS_DIR.parent
for p in (THIS_DIR, V1_DIR / "pareto_digit_rope", V1_DIR / "beam_sw_ssmax"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from beam_model import RMSNorm, build_doc_masks, compute_doc_ids_and_pos
from pareto_model import (
    SwiGLU,
    apply_rope_with_optional_digit_mask,
    build_digit_masked_rope_pos,
    precompute_rope_tables,
)
from pareto1k_config import Option1KRunSpec, ScaleSpec, VOCAB_SIZE


def causal_digit_run_zero_based(is_digit: torch.Tensor) -> torch.Tensor:
    d = is_digit.to(torch.long)
    cs = d.cumsum(dim=1)
    run_1based = cs - (cs * (1 - d)).cummax(dim=1).values
    return (run_1based - 1).clamp_min(0)


def apply_rope_subset_heads(
    x: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    pos_idx: torch.Tensor,
    is_digit: torch.Tensor,
) -> torch.Tensor:
    cos = cos_table[pos_idx].unsqueeze(1)
    sin = sin_table[pos_idx].unsqueeze(1)
    m = is_digit.unsqueeze(1).unsqueeze(-1)
    cos = torch.where(m, cos, torch.ones_like(cos))
    sin = torch.where(m, sin, torch.zeros_like(sin))
    x1, x2 = x[..., ::2], x[..., 1::2]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.stack((y1, y2), dim=-1).flatten(-2)


class UnifiedDualOrRopeBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        arch_mode: str,
        is_text_rope_layer: bool,
        n_digit_rope_heads: int,
        isolate_digit_rope_heads: bool,
        use_ssmax: bool,
        ssmax_init: float = 0.35,
    ):
        super().__init__()
        self.arch_mode = arch_mode
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.is_text_rope_layer = is_text_rope_layer
        self.n_digit_rope_heads = 0 if (arch_mode == "full_rope" or is_text_rope_layer) else int(n_digit_rope_heads)
        self.isolate_digit_rope_heads = bool(isolate_digit_rope_heads) and (arch_mode != "full_rope")
        self.use_ssmax = bool(use_ssmax)

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)
        if self.use_ssmax:
            self.ssmax_s = nn.Parameter(torch.full((1, n_heads, 1, 1), float(ssmax_init)))
        else:
            self.register_parameter("ssmax_s", None)

    def forward(
        self,
        x: torch.Tensor,
        text_cos: torch.Tensor,
        text_sin: torch.Tensor,
        digit_cos: torch.Tensor,
        digit_sin: torch.Tensor,
        doc_pos: torch.Tensor,
        text_rope_pos: torch.Tensor,
        digit_rope_pos: torch.Tensor,
        is_digit: torch.Tensor,
        global_mask: Optional[torch.Tensor],
        iso_mask: Optional[torch.Tensor],
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, T, C = x.shape
        qkv = self.qkv(self.norm1(x)).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.arch_mode == "full_rope":
            # Standard textbook RoPE on every token (text & digits alike), 0-based per-document position!
            full_pos = (doc_pos - 1).clamp(0, text_cos.shape[0] - 1)
            q = apply_rope_with_optional_digit_mask(q, text_cos, text_sin, full_pos, is_digit=None)
            k = apply_rope_with_optional_digit_mask(k, text_cos, text_sin, full_pos, is_digit=None)
        elif self.is_text_rope_layer:
            q = apply_rope_with_optional_digit_mask(q, text_cos, text_sin, text_rope_pos, is_digit=is_digit)
            k = apply_rope_with_optional_digit_mask(k, text_cos, text_sin, text_rope_pos, is_digit=is_digit)
        elif self.n_digit_rope_heads > 0:
            hd = self.n_digit_rope_heads
            q_d = apply_rope_subset_heads(q[:, :hd], digit_cos, digit_sin, digit_rope_pos, is_digit=is_digit)
            k_d = apply_rope_subset_heads(k[:, :hd], digit_cos, digit_sin, digit_rope_pos, is_digit=is_digit)
            q = torch.cat([q_d, q[:, hd:]], dim=1)
            k = torch.cat([k_d, k[:, hd:]], dim=1)

        if self.use_ssmax and self.ssmax_s is not None:
            log_n = torch.log(doc_pos.to(q.dtype)).unsqueeze(1).unsqueeze(-1)
            scale = 1.0 + self.ssmax_s.to(q.dtype).clamp(min=0.0, max=2.0) * log_n
            q = q * scale

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)
        new_cache = (k, v)

        if self.arch_mode != "full_rope" and (not self.is_text_rope_layer) and self.n_digit_rope_heads > 0 and self.isolate_digit_rope_heads:
            hd = self.n_digit_rope_heads
            y_d = F.scaled_dot_product_attention(q[:, :hd], k[:, :hd], v[:, :hd], attn_mask=iso_mask, is_causal=False)
            if global_mask is not None:
                y_g = F.scaled_dot_product_attention(q[:, hd:], k[:, hd:], v[:, hd:], attn_mask=global_mask, is_causal=False)
            else:
                y_g = F.scaled_dot_product_attention(q[:, hd:], k[:, hd:], v[:, hd:], is_causal=(kv_cache is None))
            y = torch.cat([y_d, y_g], dim=1)
        else:
            if global_mask is not None:
                y = F.scaled_dot_product_attention(q, k, v, attn_mask=global_mask, is_causal=False)
            else:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=(kv_cache is None))

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(y)
        x = x + self.ffn(self.norm2(x))
        return x, new_cache


class FourierRingAbacus(nn.Module):
    def __init__(self, d_model: int, period_m: int = 24):
        super().__init__()
        self.period_m = int(period_m)
        s = torch.arange(self.period_m, dtype=torch.float32)
        n_harm = self.period_m // 2
        feats = []
        for m in range(1, n_harm + 1):
            ang = (2.0 * math.pi * m / self.period_m) * s
            feats.append(torch.cos(ang))
            feats.append(torch.sin(ang))
        basis = torch.stack(feats, dim=-1) / math.sqrt(float(n_harm))
        self.register_buffer("basis", basis, persistent=True)
        self.proj = nn.Linear(basis.shape[1], d_model, bias=False)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)

    def forward(self, digit_rope_pos: torch.Tensor, is_digit: torch.Tensor) -> torch.Tensor:
        idx = torch.remainder(digit_rope_pos, self.period_m)
        f = self.basis[idx].to(self.proj.weight.dtype)
        vec = self.proj(f)
        return vec * is_digit.unsqueeze(-1).to(vec.dtype)


class Pareto1KLoomNanoModel(nn.Module):
    def __init__(
        self,
        spec: ScaleSpec,
        run_spec: Option1KRunSpec,
        eos_id: int,
        digit_token_ids: Sequence[int],
        vocab_size: int = VOCAB_SIZE,
        max_seq_len: int = 1024,
        max_digit_pos: int = 1024,
    ):
        super().__init__()
        self.spec = spec
        self.run_spec = run_spec
        self.arch_mode = run_spec.arch_mode
        self.eos_id = int(eos_id)
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.max_digit_pos = max_digit_pos

        dids = [int(t) for t in digit_token_ids]
        assert len(dids) == 10 and len(set(dids)) == 10

        self.tok_emb = nn.Embedding(vocab_size, spec.d_model)
        self.fourier_abacus = (
            FourierRingAbacus(spec.d_model, period_m=run_spec.fourier_period_m)
            if (run_spec.arch_mode != "full_rope" and run_spec.use_fourier_ring_abacus)
            else None
        )
        lut = torch.zeros(vocab_size, dtype=torch.bool)
        for tid in dids:
            if 0 <= tid < vocab_size:
                lut[tid] = True
        self.register_buffer("digit_lut", lut, persistent=True)

        self.layers = nn.ModuleList([
            UnifiedDualOrRopeBlock(
                d_model=spec.d_model,
                n_heads=spec.n_heads,
                d_ff=spec.d_ff,
                arch_mode=run_spec.arch_mode,
                is_text_rope_layer=(i < run_spec.n_text_rope_layers),
                n_digit_rope_heads=run_spec.n_digit_rope_heads,
                isolate_digit_rope_heads=run_spec.isolate_digit_rope_heads,
                use_ssmax=run_spec.use_ssmax,
                ssmax_init=(0.20 if i < run_spec.n_text_rope_layers else 0.35),
            )
            for i in range(spec.n_layers)
        ])
        self.norm_f = RMSNorm(spec.d_model)
        self.lm_head = nn.Linear(spec.d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        dh = spec.d_model // spec.n_heads
        t_cos, t_sin = precompute_rope_tables(dh, max_seq_len, theta=10000.0)
        d_cos, d_sin = precompute_rope_tables(dh, max_digit_pos, theta=run_spec.digit_rope_theta)
        self.register_buffer("text_cos", t_cos, persistent=False)
        self.register_buffer("text_sin", t_sin, persistent=False)
        self.register_buffer("digit_cos", d_cos, persistent=False)
        self.register_buffer("digit_sin", d_sin, persistent=False)

        self._k_gen: Optional[torch.Generator] = None
        self._k_gen_device: Optional[torch.device] = None

        self.apply(self._init_weights)
        res_std = 0.02 / math.sqrt(2.0 * spec.n_layers)
        for layer in self.layers:
            nn.init.normal_(layer.proj.weight, mean=0.0, std=res_std)
            nn.init.normal_(layer.ffn.w2.weight, mean=0.0, std=res_std)

    def reset_k_generator(self, k_seed: int, device: torch.device) -> None:
        g = torch.Generator(device=device)
        g.manual_seed(int(k_seed) * 2654435761 + 17)
        self._k_gen = g
        self._k_gen_device = device

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> Tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        return total, total - self.tok_emb.weight.numel()

    def _resolve_digit_shift(
        self, B: int, T: int, device: torch.device, doc_ids: Optional[torch.Tensor], digit_k_shift: Optional[Union[int, torch.Tensor]]
    ) -> torch.Tensor:
        if self.arch_mode == "full_rope":
            return torch.zeros((B, T), dtype=torch.long, device=device)
        if digit_k_shift is not None:
            if isinstance(digit_k_shift, torch.Tensor):
                k = digit_k_shift.to(device=device, dtype=torch.long)
                if k.ndim == 1:
                    return k.unsqueeze(1).expand(B, T)
                if k.ndim == 0:
                    return k.view(1, 1).expand(B, T)
                return k
            return torch.full((B, T), int(digit_k_shift), dtype=torch.long, device=device)
        if self.training and self.run_spec.train_random_k_max > 0:
            if self._k_gen is None or self._k_gen_device != device:
                self.reset_k_generator(self.run_spec.k_seed, device)
            if doc_ids is not None:
                max_doc = int(doc_ids.max().item()) + 1
                k_tab = torch.randint(0, self.run_spec.train_random_k_max, (B, max_doc), dtype=torch.long, device=device, generator=self._k_gen)
                return k_tab.gather(1, doc_ids)
            return torch.randint(0, self.run_spec.train_random_k_max, (B, 1), dtype=torch.long, device=device, generator=self._k_gen).expand(B, T)
        return torch.zeros((B, T), dtype=torch.long, device=device)

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        digit_k_shift: Optional[Union[int, torch.Tensor]] = None,
        use_doc_mask: bool = True,
        return_hiddens: bool = False,
        patch_layer_idx: Optional[int] = None,
        patch_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ):
        B, T = input_ids.shape
        doc_ids, doc_pos = compute_doc_ids_and_pos(input_ids, self.eos_id)
        global_mask, _ = build_doc_masks(doc_ids, 0) if use_doc_mask else (None, None)

        text_rope_pos, is_digit = build_digit_masked_rope_pos(input_ids, self.eos_id, self.digit_lut)
        k_shift = self._resolve_digit_shift(B, T, input_ids.device, doc_ids if use_doc_mask else None, digit_k_shift)
        digit_rope_pos = (causal_digit_run_zero_based(is_digit) + k_shift).clamp(0, self.max_digit_pos - 1)

        iso_mask = None
        if self.arch_mode != "full_rope":
            same_mod = (is_digit.unsqueeze(2) == is_digit.unsqueeze(1)).unsqueeze(1)
            if global_mask is not None:
                iso_mask = global_mask & same_mod
            else:
                idx = torch.arange(T, device=input_ids.device)
                causal = (idx.unsqueeze(1) >= idx.unsqueeze(0)).unsqueeze(0).unsqueeze(0)
                iso_mask = causal & same_mod

        x = self.tok_emb(input_ids)
        if self.fourier_abacus is not None:
            x = x + self.fourier_abacus(digit_rope_pos, is_digit)

        t_cos, t_sin = self.text_cos.to(x.dtype), self.text_sin.to(x.dtype)
        d_cos, d_sin = self.digit_cos.to(x.dtype), self.digit_sin.to(x.dtype)

        hiddens: List[torch.Tensor] = []
        for li, layer in enumerate(self.layers):
            x, _ = layer(
                x, t_cos, t_sin, d_cos, d_sin,
                doc_pos, text_rope_pos, digit_rope_pos, is_digit,
                global_mask, iso_mask, kv_cache=None,
            )
            if patch_layer_idx is not None and li == patch_layer_idx and patch_fn is not None:
                x = patch_fn(x)
            if return_hiddens:
                hiddens.append(x)

        logits = self.lm_head(self.norm_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1))
        if return_hiddens:
            return logits, loss, hiddens
        return logits, loss

    @torch.no_grad()
    def generate_cached_with_patch(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        digit_k_shift: Optional[Union[int, torch.Tensor]] = None,
        patch_layer_idx: Optional[int] = None,
        patch_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        force_first_token: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Autoregressive KV-cached generation with optional ONE-SHOT prefill activation patch
        at `patch_layer_idx` (zero patches applied on subsequent decode steps!) and optional
        `force_first_token` (B,) overriding step-0 emitted token for propagation dissociation.
        """
        B, _T0 = prompt_ids.shape
        device = prompt_ids.device
        doc_ids, doc_pos = compute_doc_ids_and_pos(prompt_ids, self.eos_id)
        global_mask, _ = build_doc_masks(doc_ids, 0)
        text_rope_pos, is_digit = build_digit_masked_rope_pos(prompt_ids, self.eos_id, self.digit_lut)
        k_vec = self._resolve_digit_shift(B, 1, device, None, digit_k_shift)
        digit_run_0 = causal_digit_run_zero_based(is_digit)
        digit_rope_pos = (digit_run_0 + k_vec).clamp(0, self.max_digit_pos - 1)
        iso_mask = (
            global_mask & (is_digit.unsqueeze(2) == is_digit.unsqueeze(1)).unsqueeze(1)
            if self.arch_mode != "full_rope"
            else None
        )

        x = self.tok_emb(prompt_ids)
        if self.fourier_abacus is not None:
            x = x + self.fourier_abacus(digit_rope_pos, is_digit)
        t_cos, t_sin = self.text_cos.to(x.dtype), self.text_sin.to(x.dtype)
        d_cos, d_sin = self.digit_cos.to(x.dtype), self.digit_sin.to(x.dtype)

        caches: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for li, layer in enumerate(self.layers):
            x, c_new = layer(
                x, t_cos, t_sin, d_cos, d_sin,
                doc_pos, text_rope_pos, digit_rope_pos, is_digit,
                global_mask, iso_mask, kv_cache=None,
            )
            caches.append(c_new)
            if patch_layer_idx is not None and li == patch_layer_idx and patch_fn is not None:
                x = patch_fn(x)

        lg = self.lm_head(self.norm_f(x[:, -1:, :]))[:, 0, :]
        first_logits = lg.clone()
        if force_first_token is not None:
            nxt = force_first_token.to(device=device, dtype=torch.long)
        else:
            nxt = lg.argmax(dim=-1)

        cur_doc_pos = doc_pos[:, -1:]
        cur_text_rp = text_rope_pos[:, -1:]
        cur_is_dig_hist = is_digit
        cur_dig_run = torch.where(is_digit[:, -1:], digit_run_0[:, -1:] + 1, torch.zeros_like(digit_run_0[:, -1:]))

        finished = (nxt == self.eos_id)
        gen_steps = [nxt]

        for _ in range(max_new_tokens - 1):
            if finished.all():
                break
            step_ids = nxt.unsqueeze(1)
            step_is_dig = self.digit_lut[step_ids.clamp(0, self.digit_lut.numel() - 1)]
            cur_doc_pos = cur_doc_pos + 1
            cur_text_rp = cur_text_rp + (~step_is_dig).to(torch.long)
            step_d_zero = torch.where(step_is_dig, cur_dig_run, torch.zeros_like(cur_dig_run))
            cur_dig_run = torch.where(step_is_dig, cur_dig_run + 1, torch.zeros_like(cur_dig_run))
            step_d_pos = (step_d_zero + k_vec).clamp(0, self.max_digit_pos - 1)

            cur_is_dig_hist = torch.cat([cur_is_dig_hist, step_is_dig], dim=1)
            step_iso_mask = (
                (step_is_dig.unsqueeze(2) == cur_is_dig_hist.unsqueeze(1)).unsqueeze(1)
                if self.arch_mode != "full_rope"
                else None
            )

            xs = self.tok_emb(step_ids)
            if self.fourier_abacus is not None:
                xs = xs + self.fourier_abacus(step_d_pos, step_is_dig)
            t_cos, t_sin = self.text_cos.to(xs.dtype), self.text_sin.to(xs.dtype)
            d_cos, d_sin = self.digit_cos.to(xs.dtype), self.digit_sin.to(xs.dtype)
            for li, layer in enumerate(self.layers):
                xs, caches[li] = layer(
                    xs, t_cos, t_sin, d_cos, d_sin,
                    cur_doc_pos, cur_text_rp, step_d_pos, step_is_dig,
                    global_mask=None, iso_mask=step_iso_mask, kv_cache=caches[li],
                )
            lg = self.lm_head(self.norm_f(xs))[:, 0, :]
            nxt = torch.where(finished, torch.full_like(nxt, self.eos_id), lg.argmax(dim=-1))
            finished = finished | (nxt == self.eos_id)
            gen_steps.append(nxt)

        return torch.stack(gen_steps, dim=1), first_logits

    @torch.no_grad()
    def generate_cached(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        digit_k_shift: Optional[Union[int, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.generate_cached_with_patch(
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            digit_k_shift=digit_k_shift,
            patch_layer_idx=None,
            patch_fn=None,
            force_first_token=None,
        )


def model_fingerprint(model: nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode("utf-8"))
        h.update(p.detach().float().cpu().numpy().tobytes()[:4096])
    return h.hexdigest()[:16]
