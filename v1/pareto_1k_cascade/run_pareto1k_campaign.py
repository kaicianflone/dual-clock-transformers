"""Option 1K-Lite Multi-GPU Campaign Runner (6 Complete 30M Runs = 3 per H100 GPU, 100% Load-Balanced):
  - 3 paired 30M Dual-Clock D4H runs (`4201`, `4208`, `4209`) — checkpoints saved & synced locally for Hugging Face!
  - 3 matched 30M Full-RoPE + LSD controls (`4201`, `4208`, `4209`) on identical 600M-token `proc_fc` shard!
  - Runs full ID/OOD (8d..16d) + TF/AR exact reconciliation + PPL + Option 1K Mechanistic Suite:
      (A) Multi-Column Causal Carry Cascade (m in {0,1,2,3,4}, 6 conditions incl. 3-way propagation dissociation!)
      (B) Full Layer Sweep L1..L8 x Ranks r in {1,2,4,8}
      (C) Multi-Length Frozen-6d DAS Transfer (6d -> 8d, 9d, 10d, 12d, 16d, stratified j<=5 vs j>=6)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

THIS_DIR = Path(__file__).resolve().parent
V1_DIR = THIS_DIR.parent
for sub in (
    "pareto_1k_cascade",
    "pareto_1j_das_seed4201",
    "pareto_digit_rope",
    "beam_sw_ssmax",
    "ood_nope_abacus",
    "ood_length_gen",
    "arith_scaling_30m",
):
    p = str(V1_DIR / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from nope_data import prepare_nope_data
from ood_data import unrev_digits
from tokenizer_util import EOS_TOKEN, get_digit_token_ids, load_tokenizer
from routed_proc_data import build_option1j_eval_panels, sample_paired_proc_fc_texts
from das_carry_transplant_and_reconcile import reconcile_tf_and_ar
from pareto1k_config import (
    BATCH_SIZE,
    EVAL_SHIFT_KS,
    MATH_FRACTION,
    OPTION1K_BY_ID,
    OPTION1K_RUNS,
    Option1KRunSpec,
    SCALE_30M,
    SEQ_LEN,
    TOKENS_PER_STEP,
)
from pareto1k_model import Pareto1KLoomNanoModel, model_fingerprint
from cascade_and_das_suite import run_option1k_mechanistic_suite
from ssmax_factorial_harness import build_ssmax_factorial_specs

ALL_RUN_SPECS: Dict[str, Option1KRunSpec] = {
    r.run_id: r for r in (list(OPTION1K_RUNS) + list(build_ssmax_factorial_specs(include_d4h_no_ssmax=True)))
}


def _unrouted_shard_worker(args_tuple):
    take, seed, tok_path_str, eos_id = args_tuple
    tok_local = load_tokenizer(tok_path_str)
    u_txts, _ = sample_paired_proc_fc_texts(take, seed=seed)
    u_flat = []
    for e in tok_local.encode_batch(u_txts):
        u_flat.extend(e.ids)
        u_flat.append(eos_id)
    return np.asarray(u_flat, dtype=np.uint16)


def prepare_unrouted_proc_fc_shard(data_dir: Path, math_train_examples: int = 4_800_000, smoke_mode: bool = False) -> Path:
    """Generate byte-identical unrouted 4-7d `proc_fc` math shard to Option 1J (skips unused routed shard)."""
    u_path = data_dir / "math_train_proc_fc_lsd_eos.bin"
    if u_path.exists():
        return u_path
    tok_path = data_dir / "tokenizer.json"
    tok = load_tokenizer(tok_path)
    eos_id = tok.token_to_id(EOS_TOKEN)
    assert eos_id is not None

    n_ex = min(math_train_examples, 200_000) if smoke_mode else math_train_examples
    t0 = time.time()
    print(f"[prepare] Generating unrouted 4-7d proc_fc shard ({n_ex:,} ex)...", flush=True)
    jobs = []
    done = 0
    cidx = 0
    while done < n_ex:
        take = min(50_000, n_ex - done)
        jobs.append((take, 202801 + cidx * 107, str(tok_path), eos_id))
        done += take
        cidx += 1
    n_workers = min(16, max(1, (os.cpu_count() or 8)))
    chunks = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for i, ua in enumerate(ex.map(_unrouted_shard_worker, jobs), start=1):
            chunks.append(ua)
            if i % 16 == 0 or i == len(jobs):
                print(f"  [PROC-FC] {i}/{len(jobs)} chunks ({time.time()-t0:.1f}s)", flush=True)
    np.concatenate(chunks).tofile(u_path)
    print(f"[prepare] Wrote {u_path.name} ({u_path.stat().st_size//2:,} tok) in {time.time()-t0:.1f}s", flush=True)
    return u_path


class UniformIsoSampler:
    def __init__(self, en_tokens: np.memmap, math_tokens: np.memmap, total_steps: int, data_seed: int):
        self.en = en_tokens
        self.math = math_tokens
        self.en_max = len(en_tokens) - SEQ_LEN - 2
        self.math_max = len(math_tokens) - SEQ_LEN - 2
        self.rng = np.random.default_rng(data_seed * 1_000_003 + 7919)
        self.math_per_step = int(round(BATCH_SIZE * MATH_FRACTION))
        self.en_per_step = BATCH_SIZE - self.math_per_step
        assert total_steps > 0

    def sample(self) -> Tuple[np.ndarray, np.ndarray]:
        ms = self.rng.integers(0, self.math_max, size=self.math_per_step)
        es = self.rng.integers(0, self.en_max, size=self.en_per_step)
        xb = np.empty((BATCH_SIZE, SEQ_LEN), dtype=np.int64)
        yb = np.empty((BATCH_SIZE, SEQ_LEN), dtype=np.int64)
        for i, s in enumerate(ms):
            ch = self.math[s : s + SEQ_LEN + 1]
            xb[i], yb[i] = ch[:-1], ch[1:]
        off = self.math_per_step
        for i, s in enumerate(es):
            ch = self.en[s : s + SEQ_LEN + 1]
            xb[off + i], yb[off + i] = ch[:-1], ch[1:]
        perm = self.rng.permutation(BATCH_SIZE)
        return xb[perm], yb[perm]


def cosine_lr(step: int, total_steps: int, peak_lr: float) -> float:
    warm = max(50, int(0.05 * total_steps))
    if step < warm:
        return peak_lr * float(step + 1) / float(warm)
    p = min(1.0, max(0.0, (step - warm) / max(1, total_steps - warm)))
    return peak_lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * p)))


def train_one_run(run_spec: Option1KRunSpec, data_dir: Path, runs_dir: Path) -> Dict:
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    spec = SCALE_30M
    steps = spec.steps
    run_id = run_spec.run_id
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "final.pt"
    sum_path = run_dir / "train_summary.json"
    if ckpt_path.exists() and sum_path.exists():
        print(f"[train] SKIP existing {run_id}", flush=True)
        return json.loads(sum_path.read_text(encoding="utf-8"))

    tok = load_tokenizer(data_dir / "tokenizer.json")
    eos_id = tok.token_to_id(EOS_TOKEN)
    assert eos_id is not None
    digit_map = get_digit_token_ids(tok)
    digit_ids = [int(digit_map[str(d)]) for d in range(10)]

    torch.manual_seed(run_spec.init_seed)
    torch.cuda.manual_seed_all(run_spec.init_seed)
    model = Pareto1KLoomNanoModel(spec, run_spec, eos_id=eos_id, digit_token_ids=digit_ids).to(device)
    init_fp = model_fingerprint(model)
    tot_p, non_emb_p = model.count_parameters()
    model.reset_k_generator(run_spec.k_seed, device)

    en_tokens = np.memmap(data_dir / "en_train.bin", dtype=np.uint16, mode="r")
    math_tokens = np.memmap(data_dir / "math_train_proc_fc_lsd_eos.bin", dtype=np.uint16, mode="r")
    sampler = UniformIsoSampler(en_tokens, math_tokens, steps, data_seed=run_spec.data_seed)

    decay, no_decay, seen = [], [], set()
    for n, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim < 2 or "norm" in n or "emb" in n or "ssmax" in n:
            no_decay.append(p)
        else:
            decay.append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
        lr=spec.peak_lr, betas=(0.9, 0.95), eps=1e-8, fused=True,
    )

    print(
        f"[train] START {run_id} | arch={run_spec.arch_mode} | init={run_spec.init_seed} data={run_spec.data_seed} k={run_spec.k_seed} | "
        f"init_fp={init_fp} | params={tot_p:,} | steps={steps}",
        flush=True,
    )
    model.train()
    t0 = time.time()
    t_win = t0
    win_steps = 0
    loss_ema = None
    step_toks = []
    log_f = (run_dir / "train_log.jsonl").open("w", encoding="utf-8")
    try:
        for step in range(steps):
            lr = cosine_lr(step, steps, spec.peak_lr)
            for pg in opt.param_groups:
                pg["lr"] = lr
            xb_np, yb_np = sampler.sample()
            xb = torch.from_numpy(xb_np).to(device, non_blocking=True)
            yb = torch.from_numpy(yb_np).to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, loss = model(xb, yb, use_doc_mask=True)
            lv = float(loss.item())
            if not math.isfinite(lv):
                raise RuntimeError(f"Non-finite loss at step {step} in {run_id}: {lv}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            loss_ema = lv if loss_ema is None else (0.98 * loss_ema + 0.02 * lv)
            win_steps += 1
            if (step + 1) % 250 == 0 or step == steps - 1:
                torch.cuda.synchronize()
                now = time.time()
                tps = (win_steps * TOKENS_PER_STEP) / max(1e-6, now - t_win)
                if step >= 250:
                    step_toks.append(tps)
                log_f.write(json.dumps({
                    "step": step + 1, "tokens_seen": (step + 1) * TOKENS_PER_STEP,
                    "loss": round(lv, 5), "loss_ema": round(loss_ema, 5),
                    "lr": round(lr, 8), "tok_per_sec": round(tps, 1), "elapsed_sec": round(now - t0, 2),
                }) + "\n")
                log_f.flush()
                if (step + 1) % 2500 == 0 or step == steps - 1:
                    print(f"  [{run_id}] step {step+1}/{steps} | loss={lv:.4f} ema={loss_ema:.4f} | {tps:,.0f} tok/s | {(now-t0)/60:.1f}m", flush=True)
                t_win = now
                win_steps = 0
    finally:
        log_f.close()

    torch.cuda.synchronize()
    elapsed = time.time() - t0
    steady = float(np.median(step_toks)) if step_toks else ((steps * TOKENS_PER_STEP) / max(1e-6, elapsed))
    final_fp = model_fingerprint(model)

    torch.save({
        "run_id": run_id, "arch_mode": run_spec.arch_mode, "group": run_spec.group,
        "init_seed": run_spec.init_seed, "data_seed": run_spec.data_seed, "k_seed": run_spec.k_seed,
        "steps": steps, "eos_id": eos_id, "digit_token_ids": digit_ids,
        "spec": {"n_layers": spec.n_layers, "d_model": spec.d_model, "n_heads": spec.n_heads, "d_ff": spec.d_ff},
        "init_fingerprint": init_fp, "final_fingerprint": final_fp,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }, ckpt_path)

    summary = {
        "run_id": run_id, "arch_mode": run_spec.arch_mode, "group": run_spec.group,
        "init_seed": run_spec.init_seed, "data_seed": run_spec.data_seed, "k_seed": run_spec.k_seed,
        "total_params": tot_p, "non_emb_params": non_emb_p,
        "steps": steps, "total_tokens": steps * TOKENS_PER_STEP, "elapsed_sec": round(elapsed, 2),
        "steady_tok_per_sec": round(steady, 1), "final_loss_ema": round(float(loss_ema or 0.0), 5),
        "nan_events": 0, "init_fingerprint": init_fp, "final_fingerprint": final_fp,
        "checkpoint_path": str(ckpt_path),
    }
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[train] DONE {run_id} | ema={summary['final_loss_ema']:.4f} | {elapsed:.1f}s | {steady:,.0f} tok/s", flush=True)
    return summary


@torch.no_grad()
def _greedy_gen_cached(model, tok, prompts: List[str], device: torch.device, max_new: int = 18, batch_size: int = 256, k_shift: int = 0) -> List[str]:
    model.eval()
    eos_id = model.eos_id
    by_len: Dict[int, List[int]] = {}
    enc = [tok.encode(p).ids for p in prompts]
    for i, ids in enumerate(enc):
        by_len.setdefault(len(ids), []).append(i)
    outs = [""] * len(prompts)
    for _plen, idxs in by_len.items():
        for s in range(0, len(idxs), batch_size):
            bi = idxs[s : s + batch_size]
            cur = torch.tensor([enc[i] for i in bi], dtype=torch.long, device=device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                gen_t, _ = model.generate_cached(cur, max_new_tokens=max_new, digit_k_shift=k_shift)
            gen_np = gen_t.cpu().tolist()
            for r, orig in enumerate(bi):
                toks = []
                for tid in gen_np[r]:
                    if tid == eos_id:
                        break
                    toks.append(tid)
                txt = tok.decode(toks, skip_special_tokens=True).split("\n")[0].strip()
                outs[orig] = txt.split()[0] if txt.split() else ""
    return outs


def _score_lsd(items: List[Dict], preds: List[str]):
    flags = []
    dm = dt = 0
    for it, rp in zip(items, preds):
        pm = unrev_digits(rp)
        ts = str(it["answer"])
        ex = int(pm == ts)
        flags.append(ex)
        tr, pr = ts[::-1], pm[::-1]
        dt += len(tr)
        for j, ch in enumerate(tr):
            if j < len(pr) and pr[j] == ch:
                dm += 1
    n = max(1, len(items))
    return {"n": len(items), "n_correct": sum(flags), "exact_acc": round(100.0 * sum(flags) / n, 4), "digit_acc": round(100.0 * dm / max(1, dt), 4)}, flags


@torch.no_grad()
def _eval_ppl(model, bin_path: Path, device: torch.device, max_tokens: int = 2_000_000) -> Dict[str, float]:
    model.eval()
    arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
    n = min(len(arr) - 1, max_tokens)
    n_seq = n // SEQ_LEN
    tot_nll = 0.0
    tot_tok = 0
    for i in range(0, n_seq, 64):
        c = min(64, n_seq - i)
        x = np.stack([arr[(i + j) * SEQ_LEN : (i + j + 1) * SEQ_LEN] for j in range(c)]).astype(np.int64)
        y = np.stack([arr[(i + j) * SEQ_LEN + 1 : (i + j + 1) * SEQ_LEN + 1] for j in range(c)]).astype(np.int64)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(torch.from_numpy(x).to(device), torch.from_numpy(y).to(device), digit_k_shift=0, use_doc_mask=True)
        tot_nll += float(loss.item()) * (c * SEQ_LEN)
        tot_tok += c * SEQ_LEN
    avg = tot_nll / max(1, tot_tok)
    return {"avg_nll": round(avg, 6), "ppl": round(math.exp(min(20.0, avg)), 4), "n_tokens": tot_tok}


def evaluate_checkpoint(ckpt_path: Path, data_dir: Path, ext_panels: Dict[str, List[Dict]], out_path: Path, das_bases_dir: Path) -> Dict:
    device = torch.device("cuda")
    t0 = time.time()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    run_id = ckpt["run_id"]
    run_spec = ALL_RUN_SPECS[run_id]
    digit_ids = [int(t) for t in ckpt["digit_token_ids"]]
    model = Pareto1KLoomNanoModel(SCALE_30M, run_spec, eos_id=ckpt["eos_id"], digit_token_ids=digit_ids).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    tok = load_tokenizer(data_dir / "tokenizer.json")
    panels = json.loads((data_dir / "nope_eval_panels.json").read_text(encoding="utf-8"))

    # 1. Standard ID & OOD 8d..11d
    arith, all_fl = {}, {}
    for pn in ("carry_cliff_add", "borrow_chain_sub", "word_arith", "ood_plus1_8d", "ood_plus2_9d", "ood_plus3_10d", "ood_plus4_11d"):
        items = panels[pn]
        preds = _greedy_gen_cached(model, tok, [x["prompt_lsd"] for x in items], device, max_new=14)
        arith[pn], all_fl[pn] = _score_lsd(items, preds)

    # 2. Extended 12d, 16d & carry controls
    ext_res = {}
    for pn in ("ext_12d", "ext_16d", "ctrl_no_carry", "ctrl_equal_len_full_carry", "ctrl_asym_9s_full_carry"):
        items = ext_panels[pn]
        max_ans_len = max(len(x["answer_lsd"]) for x in items) + 4
        preds = _greedy_gen_cached(model, tok, [x["prompt_lsd"] for x in items], device, max_new=max_ans_len, batch_size=128)
        ext_res[pn], _ = _score_lsd(items, preds)

    # 3. Exact TF/AR reconciliation on 12d and 16d
    reconcile = {
        "ext_12d": reconcile_tf_and_ar(model, tok, ext_panels["ext_12d"], device, routed=False),
        "ext_16d": reconcile_tf_and_ar(model, tok, ext_panels["ext_16d"], device, routed=False),
    }

    # 4. Option 1K Mechanistic Suite (Experiments A, B, C!)
    mech_1k, q_bases = run_option1k_mechanistic_suite(model, tok, digit_ids, device, seed=20261224, smoke_mode=False)
    das_bases_dir.mkdir(parents=True, exist_ok=True)
    torch.save(q_bases, das_bases_dir / f"{run_id}_das_bases.pt")

    # 5. Digit-offset shift sensitivity (k in {0, 17, 53, 137} on 8d OOD)
    shift_8d = {}
    items_8d = panels["ood_plus1_8d"]
    prompts_8d = [x["prompt_lsd"] for x in items_8d]
    for ks in EVAL_SHIFT_KS:
        if ks == 0:
            shift_8d[str(ks)] = arith["ood_plus1_8d"]["exact_acc"]
        else:
            p_k = _greedy_gen_cached(model, tok, prompts_8d, device, max_new=14, k_shift=ks)
            sc_k, _ = _score_lsd(items_8d, p_k)
            shift_8d[str(ks)] = sc_k["exact_acc"]
    shift_spread_pp = round(max(shift_8d.values()) - min(shift_8d.values()), 4)

    # 6. Language PPL
    id_fl = all_fl["carry_cliff_add"] + all_fl["borrow_chain_sub"]
    ppl_fw = _eval_ppl(model, data_dir / "en_val.bin", device)
    ppl_wt2 = _eval_ppl(model, data_dir / "wikitext2_test.bin", device)

    # Extract concise headline numbers
    cl = f"L{mech_1k['canon_layer_1based']}"
    r_prim = str(mech_1k["best_id_rank_at_canon"])
    ls_c = mech_1k["layer_sweep"][cl]
    mc6 = mech_1k["multicascade"]["6d"]
    mc9 = mech_1k["multicascade"]["9d"]
    mc12 = mech_1k["multicascade"]["12d"]
    mc16 = mech_1k["multicascade"]["16d"]
    lt9 = mech_1k["length_transfer"]["9d"]["by_layer"][cl]["by_rank"]["8"]
    lt12 = mech_1k["length_transfer"]["12d"]["by_layer"][cl]["by_rank"]["8"]
    lt16 = mech_1k["length_transfer"]["16d"]["by_layer"][cl]["by_rank"]["8"]

    hl = {
        "id_carry_cliff_acc": round(100.0 * sum(id_fl) / len(id_fl), 4),
        "id_word_acc": arith["word_arith"]["exact_acc"],
        "ood_8d_ar": arith["ood_plus1_8d"]["exact_acc"],
        "ood_9d_ar": arith["ood_plus2_9d"]["exact_acc"],
        "ood_10d_ar": arith["ood_plus3_10d"]["exact_acc"],
        "ood_11d_ar": arith["ood_plus4_11d"]["exact_acc"],
        "ext_12d_ar": reconcile["ext_12d"]["ar_exact_acc"],
        "ext_12d_tf_digits": reconcile["ext_12d"]["tf_digits_only_exact_acc"],
        "ext_12d_tf_with_stop": reconcile["ext_12d"]["tf_with_stop_exact_acc"],
        "ext_16d_ar": reconcile["ext_16d"]["ar_exact_acc"],
        "ext_16d_tf_digits": reconcile["ext_16d"]["tf_digits_only_exact_acc"],
        "ext_16d_tf_with_stop": reconcile["ext_16d"]["tf_with_stop_exact_acc"],
        "max_shift_spread_pp": shift_spread_pp,
        "ctrl_equal_len_full_carry_acc": ext_res["ctrl_equal_len_full_carry"]["exact_acc"],
        "canon_layer_1based": mech_1k["canon_layer_1based"],
        "best_id_layer_1based": mech_1k["best_id_layer_1based"],
        "primary_rank_at_canon": mech_1k["best_id_rank_at_canon"],
        "l4_full_copy_6d": ls_c["full_res_6d_valid"]["all"]["copy_pct"],
        "l4_full_copy_9d": ls_c["full_res_9d_valid"]["all"]["copy_pct"],
        "l4_das_r1_6d": ls_c["by_rank"]["1"]["das_6d_valid"]["all"]["flip_pct"],
        "l4_das_r8_6d": ls_c["by_rank"]["8"]["das_6d_valid"]["all"]["flip_pct"],
        "l4_das_r1_9d": ls_c["by_rank"]["1"]["das_9d_valid"]["all"]["flip_pct"],
        "l4_das_r8_9d": ls_c["by_rank"]["8"]["das_9d_valid"]["all"]["flip_pct"],
        "l4_das_r8_9d_j_le_5": lt9["das_valid"]["j_le_5"]["flip_pct"],
        "l4_das_r8_9d_j_ge_6": lt9["das_valid"]["j_ge_6"]["flip_pct"],
        "l4_das_r8_9d_unfilt_j_ge_6": lt9["das_unfiltered"]["j_ge_6"]["flip_pct"],
        "l4_das_r8_12d_valid": lt12["das_valid"]["all"]["flip_pct"],
        "l4_das_r8_12d_j_ge_6": lt12["das_valid"]["j_ge_6"]["flip_pct"],
        "l4_das_r8_16d_valid": lt16["das_valid"]["all"]["flip_pct"],
        "l4_same_carry_9d_flip": ls_c["by_rank"][r_prim]["same_carry_9d_valid"]["all"]["flip_pct"],
        "casc_6d_m1_das": mc6["m1"]["conditions"]["das_ar"]["all"]["full_cascade_exact_pct"],
        "casc_6d_m2_das": mc6["m2"]["conditions"]["das_ar"]["all"]["full_cascade_exact_pct"],
        "casc_6d_m3_das": mc6["m3"]["conditions"]["das_ar"]["all"]["full_cascade_exact_pct"],
        "casc_6d_m2_forced_digit": mc6["m2"]["conditions"]["forced_digit_no_patch"]["all"]["full_cascade_exact_pct"],
        "casc_6d_m2_das_clean_down": mc6["m2"]["conditions"]["das_forced_clean_digit"]["all"]["downstream_only_pct"],
        "casc_9d_m0_spec_given_col0": mc9["m0"]["conditions"]["das_ar"]["all"]["downstream_given_col0_pct"],
        "casc_9d_m1_das": mc9["m1"]["conditions"]["das_ar"]["all"]["full_cascade_exact_pct"],
        "casc_9d_m2_das": mc9["m2"]["conditions"]["das_ar"]["all"]["full_cascade_exact_pct"],
        "casc_9d_m3_das": mc9["m3"]["conditions"]["das_ar"]["all"]["full_cascade_exact_pct"],
        "casc_9d_m4_das": mc9["m4"]["conditions"]["das_ar"]["all"]["full_cascade_exact_pct"],
        "casc_9d_m2_forced_digit": mc9["m2"]["conditions"]["forced_digit_no_patch"]["all"]["full_cascade_exact_pct"],
        "casc_9d_m2_das_clean_down": mc9["m2"]["conditions"]["das_forced_clean_digit"]["all"]["downstream_only_pct"],
        "casc_9d_m2_same_carry_unch": mc9["m2"]["conditions"]["same_carry_das"]["all"]["unchanged_clean_pct"],
        "casc_9d_m2_rand_ctrl": mc9["m2"]["conditions"]["rand_orth_ctrl"]["all"]["full_cascade_exact_pct"],
        "casc_12d_m2_das": mc12["m2"]["conditions"]["das_ar"]["all"]["full_cascade_exact_pct"],
        "casc_12d_m3_das": mc12["m3"]["conditions"]["das_ar"]["all"]["full_cascade_exact_pct"],
        "casc_16d_m2_das": mc16["m2"]["conditions"]["das_ar"]["all"]["full_cascade_exact_pct"],
        "fineweb_edu_val_ppl": ppl_fw["ppl"],
        "wikitext2_test_ppl": ppl_wt2["ppl"],
    }

    res = {
        "run_id": run_id, "arch_mode": run_spec.arch_mode, "group": run_spec.group,
        "init_seed": run_spec.init_seed, "data_seed": run_spec.data_seed, "k_seed": run_spec.k_seed,
        "init_fingerprint": ckpt["init_fingerprint"], "final_fingerprint": ckpt["final_fingerprint"],
        "headline": hl,
        "arithmetic": arith,
        "extended_ood": ext_res,
        "tf_ar_reconciliation": reconcile,
        "offset_spread_8d": {"by_k": shift_8d, "max_spread_pp": shift_spread_pp},
        "option1k_mechanistic": mech_1k,
        "perplexity": {"fineweb_edu_val": ppl_fw, "wikitext2_test": ppl_wt2},
        "eval_elapsed_sec": round(time.time() - t0, 2),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(
        f"[eval] {run_id} ({run_spec.arch_mode}) | 8/9/12/16d={hl['ood_8d_ar']:.1f}/{hl['ood_9d_ar']:.1f}/{hl['ext_12d_ar']:.1f}/{hl['ext_16d_ar']:.1f}% | "
        f"DAS L4 r8 6d={hl['l4_das_r8_6d']:.0f}% 9d(all/j>=6)={hl['l4_das_r8_9d']:.0f}/{hl['l4_das_r8_9d_j_ge_6']:.0f}% 12d={hl['l4_das_r8_12d_valid']:.0f}% | "
        f"9d Casc(m1/m2/m3/m4)={hl['casc_9d_m1_das']:.0f}/{hl['casc_9d_m2_das']:.0f}/{hl['casc_9d_m3_das']:.0f}/{hl['casc_9d_m4_das']:.0f}% "
        f"(Forced={hl['casc_9d_m2_forced_digit']:.0f}% CleanDown={hl['casc_9d_m2_das_clean_down']:.0f}% SpecM0={hl['casc_9d_m0_spec_given_col0']:.0f}% SameUnch={hl['casc_9d_m2_same_carry_unch']:.0f}%) | "
        f"FW={hl['fineweb_edu_val_ppl']:.2f} WT2={hl['wikitext2_test_ppl']:.2f} ({res['eval_elapsed_sec']:.1f}s)",
        flush=True,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=Path("/workspace/pareto1k"))
    ap.add_argument("--manifest", choices=("option1k", "ssmax_2x2"), default="option1k")
    ap.add_argument("--mode", choices=("prepare", "worker", "finalize", "all"), default="all")
    ap.add_argument("--worker-id", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=1)
    a = ap.parse_args()

    active_runs = OPTION1K_RUNS if a.manifest == "option1k" else build_ssmax_factorial_specs(include_d4h_no_ssmax=True)

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    dd = a.work_dir / "data_full"
    runs_dir = a.work_dir / "runs"
    eval_dir = a.work_dir / "eval"
    das_bases_dir = a.work_dir / "das_bases"
    panels_cache = a.work_dir / "option1k_eval_panels.json"

    if a.mode in ("prepare", "all"):
        prepare_nope_data(dd, smoke_mode=False)
        prepare_unrouted_proc_fc_shard(dd, smoke_mode=False)
        if not panels_cache.exists():
            panels_cache.write_text(json.dumps(build_option1j_eval_panels()), encoding="utf-8")
        print("[prepare] Data + unrouted proc_fc shard + Option 1K eval panels ready!", flush=True)
        if a.mode == "prepare":
            return

    ext_panels = json.loads(panels_cache.read_text(encoding="utf-8"))

    if a.mode in ("worker", "all"):
        my_runs = [r for idx, r in enumerate(active_runs) if (idx % a.num_workers) == a.worker_id]
        print(f"[worker {a.worker_id}/{a.num_workers}] Assigned {len(my_runs)}/{len(active_runs)} runs ({a.manifest}): {[r.run_id for r in my_runs]}", flush=True)
        for rs in my_runs:
            ep = eval_dir / f"{rs.run_id}_eval.json"
            if ep.exists():
                print(f"[worker {a.worker_id}] SKIP completed {rs.run_id}", flush=True)
                continue
            tr = train_one_run(rs, dd, runs_dir)
            evaluate_checkpoint(Path(tr["checkpoint_path"]), dd, ext_panels, ep, das_bases_dir)
        print(f"[worker {a.worker_id}/{a.num_workers}] ALL ASSIGNED RUNS COMPLETE!", flush=True)

    if a.mode in ("finalize", "all"):
        done_evals = sorted([p.name.replace("_eval.json", "") for p in eval_dir.glob("*_eval.json")])
        status = {"stage": "option1k_cascade_rope_control_complete", "n_runs_total": len(done_evals), "completed_runs": done_evals}
        (a.work_dir / "campaign_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
        print(f"[campaign] ALL {len(done_evals)} OPTION 1K-LITE RUNS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
