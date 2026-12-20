"""Beam Sec. 2.1.1 LM: Sliding-Window Local RoPE + Global NoPE with SSMax + Dense Abacus."""
from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple
import torch
from torch import nn
from torch.nn import functional as F

from beam_config import (
    ABACUS_MAX_POS,
    ABACUS_TRAIN_MAX_K,
    ROPE_THETA,
    SEQ_LEN,
    VOCAB_SIZE,
    BeamArmConfig,
    ScaleSpec,
)


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return y.to(x.dtype) * self.weight.to(x.dtype)


def compute_doc_ids_and_pos(ids: torch.Tensor, eos_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Strictly causal (doc_id, doc_pos) resetting immediately AFTER every eos_id token.

    doc_pos is 1-indexed within each isolated document: [1, 2, 3, ..., 1, 2, ...].
    """
    b, t = ids.shape
    is_eos = ids == eos_id
    prev_eos = F.pad(is_eos[:, :-1], (1, 0), value=False)
    doc_ids = prev_eos.to(torch.long).cumsum(dim=1)

    t_idx = torch.arange(t, device=ids.device, dtype=torch.long).unsqueeze(0).expand(b, t)
    is_start = F.pad(doc_ids[:, 1:] != doc_ids[:, :-1], (1, 0), value=True)
    doc_start = (t_idx * is_start.to(torch.long)).cummax(dim=1).values
    doc_pos = (t_idx - doc_start) + 1  # >= 1
    return doc_ids, doc_pos


def build_doc_masks(doc_ids: torch.Tensor, sliding_window: int) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Return (global_doc_mask [B,1,T,T], local_sw_doc_mask [B,1,T,T] or None)."""
    t = doc_ids.shape[1]
    idx = torch.arange(t, device=doc_ids.device)
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # i - j
    causal = diff >= 0
    same_doc = doc_ids.unsqueeze(2) == doc_ids.unsqueeze(1)
    global_mask = (same_doc & causal.unsqueeze(0)).unsqueeze(1)

    sw_mask = None
    if sliding_window > 0:
        local_band = causal & (diff < sliding_window)
        sw_mask = (same_doc & local_band.unsqueeze(0)).unsqueeze(1)
    return global_mask, sw_mask


class DenseAbacusEmbedding(nn.Module):
    """Causal per-document Abacus Digit Embeddings with dense train_max_k=16."""

    def __init__(
        self,
        d_model: int,
        digit_token_ids: Sequence[int],
        vocab_size: int = VOCAB_SIZE,
        max_pos: int = ABACUS_MAX_POS,
        train_max_k: int = ABACUS_TRAIN_MAX_K,
    ):
        super().__init__()
        assert len(digit_token_ids) == 10
        self.max_pos = max_pos
        self.train_max_k = train_max_k
        self.emb = nn.Embedding(max_pos, d_model)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)

        lut = torch.zeros(vocab_size, dtype=torch.bool)
        for tid in digit_token_ids:
            lut[int(tid)] = True
        self.register_buffer("is_digit_lut", lut, persistent=True)

    @staticmethod
    def causal_digit_run_positions(is_digit: torch.Tensor) -> torch.Tensor:
        d = is_digit.to(torch.long)
        cs = d.cumsum(dim=1)
        return cs - (cs * (1 - d)).cummax(dim=1).values

    def forward(
        self,
        ids: torch.Tensor,
        doc_ids: Optional[torch.Tensor] = None,
        fixed_offset: Optional[int] = None,
    ) -> torch.Tensor:
        b, t = ids.shape
        is_digit = self.is_digit_lut[ids]
        zero_based = (self.causal_digit_run_positions(is_digit) - 1).clamp_min(0)
        if fixed_offset is not None:
            k = torch.full((b, t), int(fixed_offset), dtype=torch.long, device=ids.device)
        elif self.training:
            if doc_ids is not None:
                max_doc = int(doc_ids.max().item()) + 1
                k_tab = torch.randint(0, self.train_max_k + 1, (b, max_doc), dtype=torch.long, device=ids.device)
                k = k_tab.gather(1, doc_ids)
            else:
                k = torch.randint(0, self.train_max_k + 1, (b, 1), dtype=torch.long, device=ids.device).expand(b, t)
        else:
            k = torch.zeros((b, t), dtype=torch.long, device=ids.device)

        vec = self.emb((zero_based + k).clamp(0, self.max_pos - 1))
        return vec * is_digit.unsqueeze(-1).to(vec.dtype)


class BeamBlock(nn.Module):
    """Transformer block: either Local Sliding-Window RoPE OR Global NoPE + SSMax."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, use_rope: bool, ssmax_mode: str):
        super().__init__()
        assert d_model % n_heads == 0 and (d_model // n_heads) % 2 == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_rope = use_rope
        self.ssmax_mode = ssmax_mode if not use_rope else "none"

        self.attn_norm = RMSNorm(d_model, eps=1e-6)
        self.ff_norm = RMSNorm(d_model, eps=1e-6)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

        # Learnable per-head SSMax parameters on global NoPE layers
        if self.ssmax_mode == "log":
            # Nakanishi (2025): q_n *= (1 + s_h * log(n))
            self.ssmax_s = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.35))
        elif self.ssmax_mode == "root":
            # Beam (arXiv:2611.26358) root-compressed: q_n *= (1 + (n-1)/32)^alpha_h
            self.ssmax_alpha = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.15))

    @staticmethod
    def _rotate(z: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        a, b = z.chunk(2, dim=-1)
        return z * cos + torch.cat((-b, a), dim=-1) * sin

    def forward(
        self,
        x: torch.Tensor,
        cos: Optional[torch.Tensor],
        sin: Optional[torch.Tensor],
        doc_pos: torch.Tensor,
        attn_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        b, t, d = x.shape
        qkv = self.qkv(self.attn_norm(x)).view(b, t, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)

        if self.use_rope:
            assert cos is not None and sin is not None
            # cos, sin have shape [B, 1, T, head_dim] (per-document reset positions!)
            q = self._rotate(q, cos, sin)
            k = self._rotate(k, cos, sin)
        elif self.ssmax_mode == "log":
            # Per-document 1-indexed n -> log(n) >= 0; at n=1 scale is exactly 1.0
            log_n = torch.log(doc_pos.float()).view(b, 1, t, 1)
            scale = (1.0 + self.ssmax_s.float().clamp(0.0, 2.0) * log_n).to(q.dtype)
            q = q * scale
        elif self.ssmax_mode == "root":
            # Beam root-compressed scaling (1 + (n - 1) / 32)^alpha_h
            base = (1.0 + (doc_pos.float() - 1.0) / 32.0).view(b, 1, t, 1)
            scale = torch.pow(base, self.ssmax_alpha.float().clamp(0.0, 0.6)).to(q.dtype)
            q = q * scale

        if attn_mask is not None:
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        else:
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        x = x + self.out(attn.transpose(1, 2).reshape(b, t, d))
        g, u = self.gate_up(self.ff_norm(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(g) * u)


class BeamNoPELM(nn.Module):
    """Beam-style Hybrid Sliding-Window Local RoPE + Global NoPE + SSMax + Dense Abacus LM."""

    def __init__(
        self,
        spec: ScaleSpec,
        arm: BeamArmConfig,
        eos_id: int,
        digit_token_ids: Optional[Sequence[int]] = None,
        vocab_size: int = VOCAB_SIZE,
        max_seq_len: int = SEQ_LEN,
        rope_theta: float = ROPE_THETA,
    ):
        super().__init__()
        self.spec = spec
        self.arm = arm
        self.eos_id = int(eos_id)
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.d_model = spec.d_model
        self.n_layers = spec.n_layers

        self.tokens = nn.Embedding(vocab_size, spec.d_model)
        self.abacus: Optional[DenseAbacusEmbedding] = None
        if arm.use_abacus:
            if digit_token_ids is None:
                raise ValueError("digit_token_ids required when use_abacus=True")
            self.abacus = DenseAbacusEmbedding(spec.d_model, digit_token_ids, vocab_size=vocab_size)

        self.layers = nn.ModuleList(
            [
                BeamBlock(
                    spec.d_model,
                    spec.n_heads,
                    spec.d_ff,
                    use_rope=(i < arm.local_rope_layers),
                    ssmax_mode=arm.ssmax_mode,
                )
                for i in range(spec.n_layers)
            ]
        )
        self.norm = RMSNorm(spec.d_model, eps=1e-6)
        self.head = nn.Linear(spec.d_model, vocab_size, bias=False)
        self.head.weight = self.tokens.weight

        head_dim = spec.d_model // spec.n_heads
        freq = rope_theta ** (-torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        angle = torch.outer(torch.arange(max_seq_len, dtype=torch.float32), freq).repeat(1, 2)
        self.register_buffer("cos_tab", angle.cos(), persistent=False)
        self.register_buffer("sin_tab", angle.sin(), persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        resid_std = std / math.sqrt(2.0 * self.n_layers)
        nn.init.normal_(self.tokens.weight, mean=0.0, std=std)
        for layer in self.layers:
            nn.init.normal_(layer.qkv.weight, mean=0.0, std=std)
            nn.init.normal_(layer.out.weight, mean=0.0, std=resid_std)
            nn.init.normal_(layer.gate_up.weight, mean=0.0, std=std)
            nn.init.normal_(layer.down.weight, mean=0.0, std=resid_std)

    def param_counts(self) -> Tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        return total, total - self.tokens.weight.numel()

    def forward(
        self,
        ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        use_doc_mask: bool = True,
        abacus_offset: Optional[int] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        b, t = ids.shape
        if use_doc_mask:
            doc_ids, doc_pos = compute_doc_ids_and_pos(ids, self.eos_id)
        else:
            doc_ids = torch.zeros((b, t), dtype=torch.long, device=ids.device)
            doc_pos = torch.arange(1, t + 1, dtype=torch.long, device=ids.device).unsqueeze(0).expand(b, t)

        has_eos = use_doc_mask and bool((doc_ids[:, -1] > 0).any().item())
        need_sw = self.arm.local_rope_layers > 0 and self.arm.sliding_window > 0
        global_mask = None
        sw_mask = None
        if has_eos or need_sw:
            g_m, s_m = build_doc_masks(doc_ids, self.arm.sliding_window if need_sw else 0)
            global_mask = g_m if has_eos else None
            sw_mask = s_m

        x = self.tokens(ids)
        if self.abacus is not None:
            x = x + self.abacus(ids, doc_ids=doc_ids if use_doc_mask else None, fixed_offset=abacus_offset).to(x.dtype)

        dtype = torch.get_autocast_dtype("cuda") if (ids.is_cuda and torch.is_autocast_enabled()) else x.dtype
        # Per-document reset RoPE table indexing: [B, 1, T, head_dim]
        rope_pos = (doc_pos - 1).clamp(0, self.max_seq_len - 1)
        cos = self.cos_tab[rope_pos].unsqueeze(1).to(dtype)
        sin = self.sin_tab[rope_pos].unsqueeze(1).to(dtype)

        for layer in self.layers:
            if layer.use_rope:
                mask = sw_mask if sw_mask is not None else global_mask
            else:
                mask = global_mask
            x = layer(x, cos, sin, doc_pos, mask)

        logits = self.head(self.norm(x))
        loss = None
        if targets is not None:
            t_flat = targets.reshape(-1)
            if use_doc_mask:
                eos_src = (ids == self.eos_id).reshape(-1)
                if bool(eos_src.any().item()):
                    t_flat = t_flat.masked_fill(eos_src, -100)
            loss = F.cross_entropy(logits.float().reshape(-1, self.vocab_size), t_flat, ignore_index=-100)
        return logits, loss
