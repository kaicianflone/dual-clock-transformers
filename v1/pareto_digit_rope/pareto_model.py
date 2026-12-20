"""Option 1D Transformer: Digit-Masked RoPE (frozen clock on digits) vs 1L Ultra-Local w=2 SW-RoPE + Log-SSMax + Dense Abacus16."""
from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

THIS_DIR = Path(__file__).resolve().parent
PR14_DIR = THIS_DIR.parent / "beam_sw_ssmax"
for p in (THIS_DIR, PR14_DIR):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from beam_model import (
    DenseAbacusEmbedding,
    RMSNorm,
    build_doc_masks,
    compute_doc_ids_and_pos,
)
from pareto_config import ParetoArmSpec, ScaleSpec, VOCAB_SIZE


def precompute_rope_tables(head_dim: int, max_seq_len: int, theta: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_seq_len, dtype=torch.float32)
    ang = torch.outer(t, freqs)
    return torch.cos(ang), torch.sin(ang)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w13 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w13(x).chunk(2, dim=-1)
        return self.w2(F.silu(a) * b)


def build_digit_masked_rope_pos(
    input_ids: torch.Tensor,
    eos_id: int,
    digit_lut: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-document frozen-on-digits RoPE positions and boolean is_digit mask.

    Invariant:
      - Within each <|eos|>-delimited document, `rope_pos` increments ONLY on non-digit tokens.
      - Digit tokens (`0`-`9`) receive `is_digit=True` (identity rotation: cos=1, sin=0 -> exact NoPE).
      - Consequently, in `Add: 1234567 + 7654321 = ...`, operators `+` and `=` have IDENTICAL
        RoPE positions regardless of operand digit length (4d == 7d == 8d == 11d == 15d)!
      - On English prose (>98.5% non-digit tokens), `rope_pos` behaves as standard RoPE.
    """
    _, T = input_ids.shape
    is_digit = digit_lut[input_ids.clamp(0, digit_lut.numel() - 1)]  # (B, T) bool
    non_digit = (~is_digit).to(torch.long)

    is_eos = (input_ids == eos_id)
    doc_starts = torch.zeros_like(is_eos)
    doc_starts[:, 0] = True
    if T > 1:
        doc_starts[:, 1:] = is_eos[:, :-1]

    cum = torch.cumsum(non_digit, dim=1)
    prev_cum = torch.zeros_like(cum)
    if T > 1:
        prev_cum[:, 1:] = cum[:, :-1]
    base = torch.where(doc_starts, prev_cum, torch.zeros_like(prev_cum))
    doc_base = torch.cummax(base, dim=1).values
    rope_pos = (cum - doc_base).clamp(min=0)
    return rope_pos, is_digit


def apply_rope_with_optional_digit_mask(
    x: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    pos_idx: torch.Tensor,
    is_digit: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Apply rotary embedding at `pos_idx` (B, T); if `is_digit` is set, digit positions use identity (cos=1, sin=0)."""
    cos = cos_table[pos_idx].unsqueeze(1)  # (B, 1, T, Dh/2)
    sin = sin_table[pos_idx].unsqueeze(1)
    if is_digit is not None:
        m = is_digit.unsqueeze(1).unsqueeze(-1)
        cos = torch.where(m, torch.ones_like(cos), cos)
        sin = torch.where(m, torch.zeros_like(sin), sin)
    x1, x2 = x[..., ::2], x[..., 1::2]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return torch.stack((y1, y2), dim=-1).flatten(-2)


class ParetoTransformerBlock(nn.Module):
    """Unified block supporting Digit-Masked RoPE, Ultra-Local SW-RoPE (w=2), and Global NoPE + Log-SSMax."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        use_rope: bool,
        sw_window: int,
        digit_mask_rope: bool,
        use_ssmax: bool,
        ssmax_init: float = 0.35,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.use_rope = use_rope
        self.sw_window = sw_window
        self.digit_mask_rope = digit_mask_rope
        self.use_ssmax = use_ssmax

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

        if use_ssmax:
            self.ssmax_s = nn.Parameter(torch.full((1, n_heads, 1, 1), float(ssmax_init)))

    def forward(
        self,
        x: torch.Tensor,
        cos_table: torch.Tensor,
        sin_table: torch.Tensor,
        doc_pos: torch.Tensor,
        rope_pos: torch.Tensor,
        is_digit: Optional[torch.Tensor],
        global_mask: Optional[torch.Tensor],
        sw_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(self.norm1(x)).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if self.use_rope:
            if self.digit_mask_rope:
                q = apply_rope_with_optional_digit_mask(q, cos_table, sin_table, rope_pos, is_digit=is_digit)
                k = apply_rope_with_optional_digit_mask(k, cos_table, sin_table, rope_pos, is_digit=is_digit)
            else:
                pos0 = (doc_pos - 1).clamp(min=0)
                q = apply_rope_with_optional_digit_mask(q, cos_table, sin_table, pos0, is_digit=None)
                k = apply_rope_with_optional_digit_mask(k, cos_table, sin_table, pos0, is_digit=None)

        if self.use_ssmax:
            log_n = torch.log(doc_pos.to(q.dtype)).unsqueeze(1).unsqueeze(-1)
            scale = 1.0 + self.ssmax_s.to(q.dtype).clamp(min=0.0, max=2.0) * log_n
            q = q * scale

        attn_mask = sw_mask if (self.sw_window > 0 and sw_mask is not None) else global_mask
        if attn_mask is not None:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        else:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(y)
        x = x + self.ffn(self.norm2(x))
        return x


class ParetoLoomNanoModel(nn.Module):
    def __init__(
        self,
        spec: ScaleSpec,
        arm: ParetoArmSpec,
        eos_id: int,
        digit_token_ids: Sequence[int],
        vocab_size: int = VOCAB_SIZE,
        max_seq_len: int = 1024,
    ):
        super().__init__()
        self.spec = spec
        self.arm = arm
        self.eos_id = int(eos_id)
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len

        if isinstance(digit_token_ids, dict):
            raise TypeError(
                "digit_token_ids must be a Sequence[int] of real tokenizer IDs (e.g. list(get_digit_token_ids(tok).values())), not a dict!"
            )
        digit_id_list = [int(tid) for tid in digit_token_ids]
        assert len(digit_id_list) == 10 and len(set(digit_id_list)) == 10, f"Expected 10 distinct digit token IDs, got {digit_id_list}"

        self.tok_emb = nn.Embedding(vocab_size, spec.d_model)
        self.abacus = (
            DenseAbacusEmbedding(
                d_model=spec.d_model,
                digit_token_ids=digit_id_list,
                vocab_size=vocab_size,
                max_pos=128,
                train_max_k=arm.abacus_train_max_k,
            )
            if arm.use_abacus
            else None
        )

        lut = torch.zeros(vocab_size, dtype=torch.bool)
        for tid in digit_id_list:
            if 0 <= tid < vocab_size:
                lut[tid] = True
        self.register_buffer("digit_lut", lut, persistent=False)

        self.layers = nn.ModuleList([
            ParetoTransformerBlock(
                d_model=spec.d_model,
                n_heads=spec.n_heads,
                d_ff=spec.d_ff,
                use_rope=(i < arm.n_rope_layers),
                sw_window=(arm.sw_window if i < arm.n_rope_layers else 0),
                digit_mask_rope=(arm.digit_mask_rope if i < arm.n_rope_layers else False),
                use_ssmax=(arm.use_ssmax_all_layers or i >= arm.n_rope_layers),
                ssmax_init=(0.20 if i < arm.n_rope_layers else 0.35),
            )
            for i in range(spec.n_layers)
        ])
        self.norm_f = RMSNorm(spec.d_model)
        self.lm_head = nn.Linear(spec.d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope_tables(spec.d_model // spec.n_heads, max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        res_std = 0.02 / math.sqrt(2.0 * spec.n_layers)
        for layer in self.layers:
            nn.init.normal_(layer.proj.weight, mean=0.0, std=res_std)
            nn.init.normal_(layer.ffn.w2.weight, mean=0.0, std=res_std)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> Tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        non_emb = total - self.tok_emb.weight.numel()
        return total, non_emb

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        abacus_k_override: Optional[int] = None,
        use_doc_mask: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, T = input_ids.shape
        if use_doc_mask:
            doc_ids, doc_pos = compute_doc_ids_and_pos(input_ids, self.eos_id)
            global_mask, sw_mask = build_doc_masks(doc_ids, self.arm.sw_window)
        else:
            doc_ids = None
            doc_pos = torch.arange(1, T + 1, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(B, T)
            global_mask = None
            sw_mask = None
            if self.arm.sw_window > 0:
                idx = torch.arange(T, device=input_ids.device)
                d = idx[:, None] - idx[None, :]
                sw_mask = ((d >= 0) & (d < self.arm.sw_window)).unsqueeze(0).unsqueeze(0).expand(B, 1, T, T)

        x = self.tok_emb(input_ids)
        if self.abacus is not None:
            x = x + self.abacus(input_ids, doc_ids=doc_ids, fixed_offset=abacus_k_override)

        if self.arm.digit_mask_rope:
            rope_pos, is_digit = build_digit_masked_rope_pos(input_ids, self.eos_id, self.digit_lut)
        else:
            rope_pos = (doc_pos - 1).clamp(min=0)
            is_digit = None

        cos = self.rope_cos.to(x.dtype)
        sin = self.rope_sin.to(x.dtype)
        for layer in self.layers:
            x = layer(x, cos, sin, doc_pos, rope_pos, is_digit, global_mask, sw_mask)

        logits = self.lm_head(self.norm_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss


def model_fingerprint(model: nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        h.update(name.encode("utf-8"))
        h.update(p.detach().cpu().float().numpy().tobytes()[:4096])
    return h.hexdigest()[:16]
