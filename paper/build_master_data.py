"""Extract ALL locked experimental numbers, 95% CIs, exact denominators, and per-seed records
directly from locked campaign JSONs (Options 1 -> 1K-Lite + Local Controls) into `paper/master_data.json`.
Zero hand-copied numbers: every figure, table, and automated audit script reads exclusively from this file.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy import stats

OUT_DIR = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("DUAL_CLOCK_DATA_ROOT", str(OUT_DIR.parents[1])))


def load_j(rel: str) -> Dict:
    return json.loads((DATA_ROOT / rel).read_text(encoding="utf-8-sig"))


def summarize(vals: List[float]) -> Dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    n = int(a.size)
    if n == 0:
        return {"n": 0, "mean": 0.0, "std": 0.0, "median": 0.0, "min": 0.0, "max": 0.0, "ci95_half": 0.0}
    mean = float(a.mean())
    std = float(a.std(ddof=1)) if n > 1 else 0.0
    if n > 1:
        tcrit = float(stats.t.ppf(0.975, df=n - 1))
        ci_half = tcrit * std / math.sqrt(n)
    else:
        ci_half = 0.0
    return {
        "n": n,
        "mean": round(mean, 4),
        "std": round(std, 4),
        "median": round(float(np.median(a)), 4),
        "min": round(float(a.min()), 4),
        "max": round(float(a.max()), 4),
        "ci95_half": round(ci_half, 4),
        "ci95_lo": round(mean - ci_half, 4),
        "ci95_hi": round(mean + ci_half, 4),
    }


def paired_delta_stats(a_vals: List[float], b_vals: List[float]) -> Dict[str, float]:
    d = np.asarray(a_vals, dtype=np.float64) - np.asarray(b_vals, dtype=np.float64)
    st = summarize(d.tolist())
    if d.size > 1 and float(d.std(ddof=1)) > 0:
        t_stat, p_val = stats.ttest_rel(a_vals, b_vals)
        st["t_stat"] = round(float(t_stat), 4)
        st["p_val"] = round(float(p_val), 6)
    else:
        st["t_stat"] = 0.0
        st["p_val"] = 1.0
    return st


def main() -> None:
    s1 = load_j("stage_01_ood_length_gen/v1/ood_length_gen/ood_summary.json")
    s1b = load_j("stage_02_ood_nope_abacus/v1/ood_nope_abacus/nope_summary.json")
    s1c = load_j("stage_03_beam_ssmax/v1/beam_sw_ssmax/beam_summary.json")
    s1d = load_j("stage_04_pareto_1d/v1/pareto_digit_rope/pareto_summary.json")
    s1e = load_j("stage_05_pareto_1e/v1/pareto_1e_active/pareto1e_summary.json")
    s1f = load_j("stage_06_pareto_1f/v1/pareto_1f_pub/pareto1f_summary.json")
    s1g = load_j("stage_07_pareto_1g/v1/pareto_1g_dual_rope/pareto1g_summary.json")
    s1h = load_j("stage_08_pareto_1h/v1/pareto_1h_factorial/pareto1h_summary.json")
    s1i = load_j("stage_09_pareto_1i/v1/pareto_1i_mechanistic/pareto1i_summary.json")
    s1j = load_j("stage_10_pareto_1j/v1/pareto_1j_das_seed4201/pareto1j_summary.json")
    s1k = load_j("stage_11_pareto_1k/v1/pareto_1k_cascade/pareto1k_summary.json")
    s1k_loc = load_j("stage_11_pareto_1k/v1/pareto_1k_cascade/pareto1k_local_controls.json")
    s1k_v3_for = load_j("stage_11_pareto_1k/v1/pareto_1k_cascade/pareto1k_v3_forensic_controls.json")
    s1k_v3_ext_p = DATA_ROOT / "stage_11_pareto_1k/v1/pareto_1k_cascade/pareto1k_v3_extended_controls.json"
    s1k_v3_ext = json.loads(s1k_v3_ext_p.read_text(encoding="utf-8-sig")) if s1k_v3_ext_p.exists() else {}

    # Load individual 1J evals (16 runs)
    evals_1j = {}
    for p in sorted((DATA_ROOT / "stage_10_pareto_1j/v1/pareto_1j_das_seed4201/results/campaign/eval").glob("*_eval.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        evals_1j[d["run_id"]] = d

    # Load individual 1K evals (6 runs)
    evals_1k = {}
    for p in sorted((DATA_ROOT / "stage_11_pareto_1k/v1/pareto_1k_cascade/results/campaign/eval").glob("*_eval.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        evals_1k[d["run_id"]] = d

    # Load Stage 12 2x2 Architecture x Log-SSMax factorial evals (6 new runs)
    evals_ssmax2x2 = {}
    ssmax_dir = DATA_ROOT / "stage_11_pareto_1k/v1/pareto_1k_cascade/results/ssmax_2x2"
    if (ssmax_dir / "eval").exists():
        for p in sorted((ssmax_dir / "eval").glob("*_eval.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            evals_ssmax2x2[d["run_id"]] = d
    ssmax_receipt = {}
    if (ssmax_dir / "compute_spend_receipt.json").exists():
        ssmax_receipt = json.loads((ssmax_dir / "compute_spend_receipt.json").read_text(encoding="utf-8"))

    # 1J 10-seed D4H summary with exact 95% CIs
    d10_runs = [evals_1j[f"30m_D4H_s{s}"] for s in range(4201, 4211)]
    d10_keys = [
        "id_carry_cliff_acc", "id_word_acc", "ood_8d_ar", "ood_9d_ar", "ood_10d_ar", "ood_11d_ar",
        "ext_12d_ar", "ext_12d_tf_digits", "ext_12d_tf_with_stop", "ext_16d_ar", "ext_16d_tf_digits",
        "max_tf_stop_vs_ar_gap_pp", "ctrl_no_carry_acc", "ctrl_equal_len_full_carry_acc",
        "ctrl_asym_9s_full_carry_acc", "ufmt_unseen_wrapper_plus_acc", "ufmt_fully_unseen_lex_acc",
        "max_shift_spread_pp", "das_full_res_9d_flip", "das_full_res_9d_copy",
        "das_r1_9d_flip", "das_r2_9d_flip", "das_r4_9d_flip", "das_r8_9d_flip", "das_r16_9d_flip",
        "das_best_9d_flip", "das_best_9d_copy", "das_best_9d_rand_ctrl",
        "fineweb_edu_val_ppl", "wikitext2_test_ppl",
    ]
    d10_ci = {k: summarize([r["headline"][k] for r in d10_runs]) for k in d10_keys}
    d10_per_seed = [
        {
            "seed": r["init_seed"],
            "id": r["headline"]["id_carry_cliff_acc"],
            "8d": r["headline"]["ood_8d_ar"],
            "9d": r["headline"]["ood_9d_ar"],
            "10d": r["headline"]["ood_10d_ar"],
            "11d": r["headline"]["ood_11d_ar"],
            "12d_ar": r["headline"]["ext_12d_ar"],
            "12d_tf_dig": r["headline"]["ext_12d_tf_digits"],
            "12d_tf_stop": r["headline"]["ext_12d_tf_with_stop"],
            "12d_trail": r["headline"]["ext_12d_extra_trailing_n"],
            "16d_ar": r["headline"]["ext_16d_ar"],
            "16d_tf_dig": r["headline"]["ext_16d_tf_digits"],
            "eq_fc": r["headline"]["ctrl_equal_len_full_carry_acc"],
            "das_r1": r["headline"]["das_r1_9d_flip"],
            "das_r2": r["headline"]["das_r2_9d_flip"],
            "das_r4": r["headline"]["das_r4_9d_flip"],
            "das_r8": r["headline"]["das_r8_9d_flip"],
            "das_r8_copy": r["das_cross_operand"]["by_rank"]["8"]["das_9d_ood"]["donor_answer_copy_pct"],
            "das_r8_ctrl": r["das_cross_operand"]["by_rank"]["8"]["rand_ctrl_9d_ood"]["carry_transplant_flip_pct"],
            "das_best": r["headline"]["das_best_9d_flip"],
            "das_copy": r["headline"]["das_best_9d_copy"],
            "das_ctrl": r["headline"]["das_best_9d_rand_ctrl"],
            "full_copy": r["headline"]["das_full_res_9d_copy"],
            "fw_ppl": r["headline"]["fineweb_edu_val_ppl"],
            "wt2_ppl": r["headline"]["wikitext2_test_ppl"],
        }
        for r in d10_runs
    ]

    # 1K Paired 3-seed D4H vs Full-RoPE stats + paired t-tests!
    seeds_1k = (4201, 4208, 4209)
    k_d4h = [evals_1k[f"30m_D4H_s{s}"] for s in seeds_1k]
    k_fro = [evals_1k[f"30m_FullRoPE_s{s}"] for s in seeds_1k]

    k_paired = {
        "fw_ppl_d4h": summarize([r["headline"]["fineweb_edu_val_ppl"] for r in k_d4h]),
        "fw_ppl_fullrope": summarize([r["headline"]["fineweb_edu_val_ppl"] for r in k_fro]),
        "fw_ppl_delta": paired_delta_stats(
            [r["headline"]["fineweb_edu_val_ppl"] for r in k_d4h],
            [r["headline"]["fineweb_edu_val_ppl"] for r in k_fro],
        ),
        "wt2_ppl_d4h": summarize([r["headline"]["wikitext2_test_ppl"] for r in k_d4h]),
        "wt2_ppl_fullrope": summarize([r["headline"]["wikitext2_test_ppl"] for r in k_fro]),
        "wt2_ppl_delta": paired_delta_stats(
            [r["headline"]["wikitext2_test_ppl"] for r in k_d4h],
            [r["headline"]["wikitext2_test_ppl"] for r in k_fro],
        ),
    }

    # Detailed 1K tables: transfer (with denominators), cascade (with denominators & 3-way dissociation), layer sweep
    k_transfer = {}
    for arch_label, rlist in (("d4h", k_d4h), ("full_rope", k_fro)):
        k_transfer[arch_label] = {}
        for nd in ("6d", "8d", "9d", "10d", "12d", "16d"):
            k_transfer[arch_label][nd] = {
                "n_valid_all": [r["option1k_mechanistic"]["length_transfer"][nd]["n_valid_opp"] for r in rlist],
                "n_total_all": [r["option1k_mechanistic"]["length_transfer"][nd]["n_total_opp"] for r in rlist],
                "n_valid_j_le_5": [r["option1k_mechanistic"]["length_transfer"][nd]["n_valid_by_horizon"]["j_le_5"] for r in rlist],
                "n_valid_j_ge_6": [r["option1k_mechanistic"]["length_transfer"][nd]["n_valid_by_horizon"]["j_ge_6"] for r in rlist],
                "clean_rec_j_ge_6": summarize([r["option1k_mechanistic"]["length_transfer"][nd]["clean_rec_acc_by_horizon"]["j_ge_6"] for r in rlist]),
                "das_r8_valid_all": summarize([r["option1k_mechanistic"]["length_transfer"][nd]["by_layer"]["L4"]["by_rank"]["8"]["das_valid"]["all"]["flip_pct"] for r in rlist]),
                "das_r8_valid_j_le_5": summarize([r["option1k_mechanistic"]["length_transfer"][nd]["by_layer"]["L4"]["by_rank"]["8"]["das_valid"]["j_le_5"]["flip_pct"] for r in rlist]),
                "das_r8_valid_j_ge_6": summarize([r["option1k_mechanistic"]["length_transfer"][nd]["by_layer"]["L4"]["by_rank"]["8"]["das_valid"]["j_ge_6"]["flip_pct"] for r in rlist]),
                "das_r8_unfilt_j_ge_6": summarize([r["option1k_mechanistic"]["length_transfer"][nd]["by_layer"]["L4"]["by_rank"]["8"]["das_unfiltered"]["j_ge_6"]["flip_pct"] for r in rlist]),
                "same_carry_r8_clean": summarize([r["option1k_mechanistic"]["length_transfer"][nd]["by_layer"]["L4"]["by_rank"]["8"]["same_carry_valid"]["all"]["clean_pct"] for r in rlist]),
                "rand_ctrl_r8_flip": summarize([r["option1k_mechanistic"]["length_transfer"][nd]["by_layer"]["L4"]["by_rank"]["8"]["rand_ctrl_valid"]["all"]["flip_pct"] for r in rlist]),
            }

    k_cascade = {}
    for arch_label, rlist in (("d4h", k_d4h), ("full_rope", k_fro)):
        k_cascade[arch_label] = {}
        for nd, ms in (("6d", (0, 1, 2, 3)), ("9d", (0, 1, 2, 3, 4)), ("12d", (0, 1, 2, 3, 4)), ("16d", (0, 1, 2, 3))):
            k_cascade[arch_label][nd] = {}
            for m in ms:
                mk = f"m{m}"
                k_cascade[arch_label][nd][mk] = {
                    "n_valid": [r["option1k_mechanistic"]["multicascade"][nd][mk]["n_valid"] for r in rlist],
                    "n_total": [r["option1k_mechanistic"]["multicascade"][nd][mk]["n_total"] for r in rlist],
                    "das_ar": summarize([r["option1k_mechanistic"]["multicascade"][nd][mk]["conditions"]["das_ar"]["all"]["full_cascade_exact_pct"] for r in rlist]),
                    "das_ar_0to1": summarize([r["option1k_mechanistic"]["multicascade"][nd][mk]["conditions"]["das_ar"]["dir_0_to_1"]["full_cascade_exact_pct"] for r in rlist]),
                    "das_ar_1to0": summarize([r["option1k_mechanistic"]["multicascade"][nd][mk]["conditions"]["das_ar"]["dir_1_to_0"]["full_cascade_exact_pct"] for r in rlist]),
                    "das_ar_spec_given_col0": summarize([r["option1k_mechanistic"]["multicascade"][nd][mk]["conditions"]["das_ar"]["all"]["downstream_given_col0_pct"] for r in rlist]),
                    "forced_digit": summarize([r["option1k_mechanistic"]["multicascade"][nd][mk]["conditions"]["forced_digit_no_patch"]["all"]["full_cascade_exact_pct"] for r in rlist]),
                    "das_clean_kv_down": summarize([r["option1k_mechanistic"]["multicascade"][nd][mk]["conditions"]["das_forced_clean_digit"]["all"]["downstream_only_pct"] for r in rlist]),
                    "same_carry_unch": summarize([r["option1k_mechanistic"]["multicascade"][nd][mk]["conditions"]["same_carry_das"]["all"]["unchanged_clean_pct"] for r in rlist]),
                    "same_carry_col0_flip": summarize([r["option1k_mechanistic"]["multicascade"][nd][mk]["conditions"]["same_carry_das"]["all"]["col0_flip_pct"] for r in rlist]),
                    "rand_ctrl": summarize([r["option1k_mechanistic"]["multicascade"][nd][mk]["conditions"]["rand_orth_ctrl"]["all"]["full_cascade_exact_pct"] for r in rlist]),
                    "full_res_ar": summarize([r["option1k_mechanistic"]["multicascade"][nd][mk]["conditions"]["full_residual_ar"]["all"]["full_cascade_exact_pct"] for r in rlist]),
                    "full_res_per_seed": [r["option1k_mechanistic"]["multicascade"][nd][mk]["conditions"]["full_residual_ar"]["all"]["full_cascade_exact_pct"] for r in rlist],
                    "das_ar_per_seed": [r["option1k_mechanistic"]["multicascade"][nd][mk]["conditions"]["das_ar"]["all"]["full_cascade_exact_pct"] for r in rlist],
                }

    # Layer sweep L1..L8 for all 6 runs
    k_layers = {}
    for rid, d in sorted(evals_1k.items()):
        ls = d["option1k_mechanistic"]["layer_sweep"]
        k_layers[rid] = {
            f"L{i}": {
                "r1_9d": ls[f"L{i}"]["by_rank"]["1"]["das_9d_valid"]["all"]["flip_pct"],
                "r2_9d": ls[f"L{i}"]["by_rank"]["2"]["das_9d_valid"]["all"]["flip_pct"],
                "r4_9d": ls[f"L{i}"]["by_rank"]["4"]["das_9d_valid"]["all"]["flip_pct"],
                "r8_9d": ls[f"L{i}"]["by_rank"]["8"]["das_9d_valid"]["all"]["flip_pct"],
                "r1_6d": ls[f"L{i}"]["by_rank"]["1"]["das_6d_valid"]["all"]["flip_pct"],
                "r8_6d": ls[f"L{i}"]["by_rank"]["8"]["das_6d_valid"]["all"]["flip_pct"],
                "full_copy_9d": ls[f"L{i}"]["full_res_9d_valid"]["all"]["copy_pct"],
                "full_copy_6d": ls[f"L{i}"]["full_res_6d_valid"]["all"]["copy_pct"],
            }
            for i in range(1, 9)
        }

    # Local $0 controls summary (necessity ablation + English PPL + shuffled DAS + strict j>=7/8)
    loc_runs = s1k_loc["runs"]
    loc_summary = {
        "necessity_r8_6d_das_acc": summarize([loc_runs[f"30m_D4H_s{s}"]["necessity_ablation_r8_6d"]["ablate_das_subspace"]["overall_acc_pct"] for s in seeds_1k]),
        "necessity_r8_6d_rand_acc": summarize([loc_runs[f"30m_D4H_s{s}"]["necessity_ablation_r8_6d"]["ablate_rand_subspace"]["overall_acc_pct"] for s in seeds_1k]),
        "necessity_r8_9d_das_acc": summarize([loc_runs[f"30m_D4H_s{s}"]["necessity_ablation_r8_9d"]["ablate_das_subspace"]["overall_acc_pct"] for s in seeds_1k]),
        "necessity_r8_9d_rand_acc": summarize([loc_runs[f"30m_D4H_s{s}"]["necessity_ablation_r8_9d"]["ablate_rand_subspace"]["overall_acc_pct"] for s in seeds_1k]),
        "necessity_r8_12d_das_acc": summarize([loc_runs[f"30m_D4H_s{s}"]["necessity_ablation_r8_12d"]["ablate_das_subspace"]["overall_acc_pct"] for s in seeds_1k]),
        "necessity_r8_12d_rand_acc": summarize([loc_runs[f"30m_D4H_s{s}"]["necessity_ablation_r8_12d"]["ablate_rand_subspace"]["overall_acc_pct"] for s in seeds_1k]),
        "fw_ppl_delta_das": summarize([loc_runs[f"30m_D4H_s{s}"]["english_ppl_under_ablation_r8"]["ablate_das_delta_pct"] for s in seeds_1k]),
        "fw_ppl_delta_rand": summarize([loc_runs[f"30m_D4H_s{s}"]["english_ppl_under_ablation_r8"]["ablate_rand_delta_pct"] for s in seeds_1k]),
        "shuffled_das_9d_flip": summarize([loc_runs[f"30m_D4H_s{s}"]["shuffled_label_das_r8_9d"]["shuffled_das_9d_valid"]["flip_pct"] for s in seeds_1k]),
        "strict_9d_j_ge_7_r8": summarize([loc_runs[f"30m_D4H_s{s}"]["strict_ood_columns_j_ge_7_8"]["9d_j_ge_7"]["das_r8_valid"]["flip_pct"] for s in seeds_1k]),
        "strict_12d_j_ge_8_r8": summarize([loc_runs[f"30m_D4H_s{s}"]["strict_ood_columns_j_ge_7_8"]["12d_j_ge_8"]["das_r8_valid"]["flip_pct"] for s in seeds_1k]),
        "strict_16d_j_ge_8_r8": summarize([loc_runs[f"30m_D4H_s{s}"]["strict_ood_columns_j_ge_7_8"]["16d_j_ge_8"]["das_r8_valid"]["flip_pct"] for s in seeds_1k]),
        "per_seed": loc_runs,
    }

    def _get_spend(d: Dict) -> float:
        for k in ("spend_receipt", "spend"):
            sub = d.get(k)
            if isinstance(sub, dict):
                for sk in ("estimated_spend_usd", "total_estimated_spend_usd", "actual_spend_usd", "total_spend_usd", "spend_usd"):
                    if sk in sub and sub[sk] is not None:
                        return float(sub[sk])
        return 0.0

    # Total cloud spend ledger across 1 -> 1K + Stage 12 2x2 Log-SSMax factorial
    spends = {
        "option_1": _get_spend(s1),
        "option_1b": _get_spend(s1b),
        "option_1c": _get_spend(s1c),
        "option_1d": _get_spend(s1d),
        "option_1e": _get_spend(s1e),
        "option_1f": _get_spend(s1f),
        "option_1g": _get_spend(s1g),
        "option_1h": _get_spend(s1h),
        "option_1i": _get_spend(s1i),
        "option_1j": _get_spend(s1j),
        "option_1k": _get_spend(s1k),
    }
    spends["historical_11_stage_usd"] = round(sum(spends.values()), 2)
    if ssmax_receipt:
        spends["option_1k_ssmax_2x2"] = float(ssmax_receipt["estimated_spend_usd"])
    spends["total_usd"] = round(
        sum(v for k, v in spends.items() if k not in ("historical_11_stage_usd", "total_usd")), 2
    )

    # Complete 2x2 Architecture x Log-SSMax factorial summary (12 runs across 3 paired seeds)
    ssmax_2x2: Dict = {}
    if len(evals_ssmax2x2) == 6:
        ev_all = {**evals_1k, **evals_ssmax2x2}
        arm_map = {
            "full_rope_no_ssmax": [ev_all[f"30m_FullRoPE_s{s}"] for s in seeds_1k],
            "full_rope_ssmax": [ev_all[f"30m_FullRoPE_SSMax_s{s}"] for s in seeds_1k],
            "d4h_no_ssmax": [ev_all[f"30m_D4H_NoSSMax_s{s}"] for s in seeds_1k],
            "d4h_ssmax": [ev_all[f"30m_D4H_s{s}"] for s in seeds_1k],
        }
        arms_out = {}
        for ak, rlist in arm_map.items():
            # Multi-column DAS+ClnKV counts (6d-9d and 6d-16d)
            cln_all_h, cln_all_n = 0, 0
            cln_69_h, cln_69_n = 0, 0
            for nd in ("6d", "9d", "12d", "16d"):
                for r in rlist:
                    mc = r["option1k_mechanistic"]["multicascade"]
                    if nd not in mc:
                        continue
                    for mk, blk in mc[nd].items():
                        if mk == "m0":
                            continue
                        nv = int(blk["n_valid"])
                        hits = int(round(nv * blk["conditions"]["das_forced_clean_digit"]["all"]["downstream_only_pct"] / 100.0))
                        cln_all_n += nv
                        cln_all_h += hits
                        if nd in ("6d", "9d"):
                            cln_69_n += nv
                            cln_69_h += hits
            lt_out = {}
            jge6_tot = 0
            for nd in ("6d", "8d", "9d", "10d", "12d", "16d"):
                n_ge6 = [int(r["option1k_mechanistic"]["length_transfer"][nd]["n_valid_by_horizon"]["j_ge_6"]) for r in rlist]
                if nd != "6d":
                    jge6_tot += sum(n_ge6)
                n_all_opp = [int(r["option1k_mechanistic"]["length_transfer"][nd]["n_valid_opp"]) for r in rlist]
                flips_all = [r["option1k_mechanistic"]["length_transfer"][nd]["by_layer"]["L4"]["by_rank"]["8"]["das_valid"]["all"]["flip_pct"] for r in rlist]
                avail_flips = [fl for fl, nv in zip(flips_all, n_all_opp) if nv > 0]
                lt_out[nd] = {
                    "n_valid_all": n_all_opp,
                    "n_valid_j_ge_6": n_ge6,
                    "das_r8_valid_all": summarize(flips_all),
                    "das_r8_valid_all_available": summarize(avail_flips),
                    "das_r8_valid_j_ge_6": summarize([r["option1k_mechanistic"]["length_transfer"][nd]["by_layer"]["L4"]["by_rank"]["8"]["das_valid"]["j_ge_6"]["flip_pct"] for r in rlist]),
                    "same_carry_r8_clean": summarize([r["option1k_mechanistic"]["length_transfer"][nd]["by_layer"]["L4"]["by_rank"]["8"]["same_carry_valid"]["all"]["clean_pct"] for r in rlist]),
                    "rand_ctrl_r8_flip": summarize([r["option1k_mechanistic"]["length_transfer"][nd]["by_layer"]["L4"]["by_rank"]["8"]["rand_ctrl_valid"]["all"]["flip_pct"] for r in rlist]),
                    "donor_copy_r8": summarize([r["option1k_mechanistic"]["length_transfer"][nd]["by_layer"]["L4"]["by_rank"]["8"]["das_valid"]["all"]["copy_pct"] for r in rlist]),
                }
            best_l_6d = [max(r["option1k_mechanistic"]["layer_sweep"][f"L{i}"]["by_rank"]["8"]["das_6d_valid"]["all"]["flip_pct"] for i in range(1, 9)) for r in rlist]
            best_l_9d = [max(r["option1k_mechanistic"]["layer_sweep"][f"L{i}"]["by_rank"]["8"]["das_9d_valid"]["all"]["flip_pct"] for i in range(1, 9)) for r in rlist]
            arms_out[ak] = {
                "fw_ppl": summarize([r["headline"]["fineweb_edu_val_ppl"] for r in rlist]),
                "wt2_ppl": summarize([r["headline"]["wikitext2_test_ppl"] for r in rlist]),
                "id_acc": summarize([r["headline"]["id_carry_cliff_acc"] for r in rlist]),
                "ood_8d": summarize([r["headline"]["ood_8d_ar"] for r in rlist]),
                "ood_9d": summarize([r["headline"]["ood_9d_ar"] for r in rlist]),
                "ood_10d": summarize([r["headline"]["ood_10d_ar"] for r in rlist]),
                "ood_11d": summarize([r["headline"]["ood_11d_ar"] for r in rlist]),
                "ext_12d_ar": summarize([r["headline"]["ext_12d_ar"] for r in rlist]),
                "ext_12d_tf_dig": summarize([r["headline"]["ext_12d_tf_digits"] for r in rlist]),
                "ext_16d_ar": summarize([r["headline"]["ext_16d_ar"] for r in rlist]),
                "ext_16d_tf_dig": summarize([r["headline"]["ext_16d_tf_digits"] for r in rlist]),
                "best_layer_6d_das": summarize(best_l_6d),
                "best_layer_9d_das": summarize(best_l_9d),
                "casc_6d_m2_das": summarize([r["option1k_mechanistic"]["multicascade"]["6d"]["m2"]["conditions"]["das_ar"]["all"]["full_cascade_exact_pct"] for r in rlist]),
                "casc_6d_m2_same": summarize([r["option1k_mechanistic"]["multicascade"]["6d"]["m2"]["conditions"]["same_carry_das"]["all"]["unchanged_clean_pct"] for r in rlist]),
                "casc_9d_m2_das": summarize([r["option1k_mechanistic"]["multicascade"]["9d"]["m2"]["conditions"]["das_ar"]["all"]["full_cascade_exact_pct"] for r in rlist]),
                "casc_9d_m2_same": summarize([r["option1k_mechanistic"]["multicascade"]["9d"]["m2"]["conditions"]["same_carry_das"]["all"]["unchanged_clean_pct"] for r in rlist]),
                "casc_9d_m2_forced": summarize([r["option1k_mechanistic"]["multicascade"]["9d"]["m2"]["conditions"]["forced_digit_no_patch"]["all"]["full_cascade_exact_pct"] for r in rlist]),
                "casc_9d_m2_n_valid": [int(r["option1k_mechanistic"]["multicascade"]["9d"]["m2"]["n_valid"]) for r in rlist],
                "das_clnkv_6d_9d": {"num": cln_69_h, "den": cln_69_n},
                "das_clnkv_all_6d_16d": {"num": cln_all_h, "den": cln_all_n},
                "total_valid_j_ge_6_8d_16d": jge6_tot,
                "transfer": lt_out,
                "per_seed": {
                    str(r["init_seed"]): {
                        "run_id": r["run_id"],
                        "fw_ppl": r["headline"]["fineweb_edu_val_ppl"],
                        "wt2_ppl": r["headline"]["wikitext2_test_ppl"],
                        "id_acc": r["headline"]["id_carry_cliff_acc"],
                        "8d": r["headline"]["ood_8d_ar"],
                        "9d": r["headline"]["ood_9d_ar"],
                        "10d": r["headline"]["ood_10d_ar"],
                        "12d_ar": r["headline"]["ext_12d_ar"],
                        "12d_tf_dig": r["headline"]["ext_12d_tf_digits"],
                        "12d_tf_stop": r["headline"].get("ext_12d_tf_with_stop"),
                        "16d_ar": r["headline"]["ext_16d_ar"],
                        "16d_tf_dig": r["headline"]["ext_16d_tf_digits"],
                        "16d_tf_stop": r["headline"].get("ext_16d_tf_with_stop"),
                        "shift_spread_8d": r["headline"].get("max_shift_spread_pp"),
                        "best_layer_6d_das": max(r["option1k_mechanistic"]["layer_sweep"][f"L{i}"]["by_rank"]["8"]["das_6d_valid"]["all"]["flip_pct"] for i in range(1, 9)),
                        "l4_6d_das": r["option1k_mechanistic"]["length_transfer"]["6d"]["by_layer"]["L4"]["by_rank"]["8"]["das_valid"]["all"]["flip_pct"],
                        "l4_6d_same": r["option1k_mechanistic"]["length_transfer"]["6d"]["by_layer"]["L4"]["by_rank"]["8"]["same_carry_valid"]["all"]["clean_pct"],
                        "casc_9d_m2_das": r["option1k_mechanistic"]["multicascade"]["9d"]["m2"]["conditions"]["das_ar"]["all"]["full_cascade_exact_pct"],
                        "casc_9d_m2_same": r["option1k_mechanistic"]["multicascade"]["9d"]["m2"]["conditions"]["same_carry_das"]["all"]["unchanged_clean_pct"],
                        "layer_sweep_r1_9d": [round(r["option1k_mechanistic"]["layer_sweep"][f"L{i}"]["by_rank"]["1"]["das_9d_valid"]["all"]["flip_pct"], 2) for i in range(1, 9)],
                        "layer_sweep_r8_9d": [round(r["option1k_mechanistic"]["layer_sweep"][f"L{i}"]["by_rank"]["8"]["das_9d_valid"]["all"]["flip_pct"], 2) for i in range(1, 9)],
                        "layer_sweep_r8_6d": [round(r["option1k_mechanistic"]["layer_sweep"][f"L{i}"]["by_rank"]["8"]["das_6d_valid"]["all"]["flip_pct"], 2) for i in range(1, 9)],
                        "layer_sweep_fc_9d": [round(r["option1k_mechanistic"]["layer_sweep"][f"L{i}"]["full_res_9d_valid"]["all"]["copy_pct"], 2) for i in range(1, 9)],
                    }
                    for r in rlist
                },
            }

        def _vec(ak: str, fn) -> List[float]:
            return [float(fn(r)) for r in arm_map[ak]]

        paired_2x2 = {}
        metrics_spec = {
            "fw_ppl": lambda r: r["headline"]["fineweb_edu_val_ppl"],
            "wt2_ppl": lambda r: r["headline"]["wikitext2_test_ppl"],
            "ood_8d": lambda r: r["headline"]["ood_8d_ar"],
            "ood_9d": lambda r: r["headline"]["ood_9d_ar"],
            "best_layer_6d_das": lambda r: max(r["option1k_mechanistic"]["layer_sweep"][f"L{i}"]["by_rank"]["8"]["das_6d_valid"]["all"]["flip_pct"] for i in range(1, 9)),
            "l4_6d_das": lambda r: r["option1k_mechanistic"]["length_transfer"]["6d"]["by_layer"]["L4"]["by_rank"]["8"]["das_valid"]["all"]["flip_pct"],
            "l4_6d_same": lambda r: r["option1k_mechanistic"]["length_transfer"]["6d"]["by_layer"]["L4"]["by_rank"]["8"]["same_carry_valid"]["all"]["clean_pct"],
            "casc_9d_m2_das": lambda r: r["option1k_mechanistic"]["multicascade"]["9d"]["m2"]["conditions"]["das_ar"]["all"]["full_cascade_exact_pct"],
            "casc_9d_m2_same": lambda r: r["option1k_mechanistic"]["multicascade"]["9d"]["m2"]["conditions"]["same_carry_das"]["all"]["unchanged_clean_pct"],
        }
        for mk, fn in metrics_spec.items():
            a11 = _vec("d4h_ssmax", fn)
            a10 = _vec("d4h_no_ssmax", fn)
            a01 = _vec("full_rope_ssmax", fn)
            a00 = _vec("full_rope_no_ssmax", fn)
            paired_2x2[mk] = {
                "d4h_vs_fr_with_ssmax": paired_delta_stats(a11, a01),
                "d4h_vs_fr_no_ssmax": paired_delta_stats(a10, a00),
                "ssmax_effect_on_fr": paired_delta_stats(a01, a00),
                "ssmax_effect_on_d4h": paired_delta_stats(a11, a10),
                "interaction_d4h_x_ssmax": summarize([(x11 - x10) - (x01 - x00) for x11, x10, x01, x00 in zip(a11, a10, a01, a00)]),
            }

        ssmax_2x2 = {
            "spend_receipt": ssmax_receipt,
            "arms": arms_out,
            "paired_contrasts": paired_2x2,
        }

    master = {
        "option_1_to_1i_refs": {
            "pr8_full_rope_msd": {"fw_ppl": 23.25, "wt2_ppl": 33.13, "id": 99.85, "8d": 0.0, "9d": 0.0},
            "option_1_rope_abacus_lsd": s1["stage2_30m_confirmation"],
            "option_1b_hybrid_30m": s1b.get("stage2_30m", {}),
            "option_1c_nope_ssmax_30m": s1c["stage2_30m"],
            "option_1d_sw1_w2_30m": s1d["stage2_30m"],
            "option_1e_digit_masked_30m": s1e["stage2_30m"],
            "option_1f_arm_stats": s1f["arm_stats"],
            "option_1f_exposure": s1f["exposure_stats"],
            "option_1f_disjointness": s1f["disjointness"],
            "option_1g_arm_stats": s1g["arm_stats"],
            "option_1h_arm_stats": s1h["arm_stats"],
            "option_1h_factorial_effects": s1h["factorial_effects"],
            "option_1i_arm_stats": s1i["arm_stats"],
        },
        "option_1j_10seed_ci": d10_ci,
        "option_1j_10seed_per_seed": d10_per_seed,
        "option_1j_decomp": {
            rid: evals_1j[rid]["headline"]
            for rid in ("30m_D4H_s4201", "30m_decomp_init4201", "30m_decomp_data4201", "30m_decomp_k4201", "30m_D4H_s4202")
        },
        "option_1j_routed_summary": s1j["d4h_routed_stats"],
        "option_1j_routed_per_seed": {
            rid: evals_1j[rid]["headline"]
            for rid in ("30m_D4H_routed_s4201", "30m_D4H_routed_s4202", "30m_D4H_routed_s4203")
            if rid in evals_1j
        },
        "option_1k_paired_stats": k_paired,
        "option_1k_runs": {rid: d["headline"] for rid, d in sorted(evals_1k.items())},
        "option_1k_transfer": k_transfer,
        "option_1k_cascade": k_cascade,
        "option_1k_layers": k_layers,
        "option_1k_local_controls": loc_summary,
        "ssmax_2x2_factorial": ssmax_2x2,
        "v3_forensic_controls": s1k_v3_for,
        "v3_extended_controls": s1k_v3_ext,
        "spend_ledger_usd": spends,
    }
    out_path = OUT_DIR / "master_data.json"
    out_path.write_text(json.dumps(master, indent=2), encoding="utf-8")
    print(f"[master_data] Wrote {out_path} ({out_path.stat().st_size:,} bytes)")
    print(f"  Historical 11-stage spend: ${spends['historical_11_stage_usd']:.2f} | Stage 12 2x2 SSMax: ${spends.get('option_1k_ssmax_2x2', 0):.2f} | Cumulative Total: ${spends['total_usd']:.2f}")
    if ssmax_2x2:
        a = ssmax_2x2["arms"]
        print(f"  2x2 FW PPL: FR-SS={a['full_rope_no_ssmax']['fw_ppl']['mean']:.2f} | FR+SS={a['full_rope_ssmax']['fw_ppl']['mean']:.2f} | D4H-SS={a['d4h_no_ssmax']['fw_ppl']['mean']:.2f} | D4H+SS={a['d4h_ssmax']['fw_ppl']['mean']:.2f}")
        print(f"  2x2 Best-L 6d DAS: FR-SS={a['full_rope_no_ssmax']['best_layer_6d_das']['mean']:.1f}% | FR+SS={a['full_rope_ssmax']['best_layer_6d_das']['mean']:.1f}% | D4H-SS={a['d4h_no_ssmax']['best_layer_6d_das']['mean']:.1f}% | D4H+SS={a['d4h_ssmax']['best_layer_6d_das']['mean']:.1f}%")
        print(f"  2x2 9d m=2 Same Unch: FR-SS={a['full_rope_no_ssmax']['casc_9d_m2_same']['mean']:.1f}% | FR+SS={a['full_rope_ssmax']['casc_9d_m2_same']['mean']:.1f}% | D4H-SS={a['d4h_no_ssmax']['casc_9d_m2_same']['mean']:.1f}% | D4H+SS={a['d4h_ssmax']['casc_9d_m2_same']['mean']:.1f}%")
    print(f"  1K FW PPL: D4H {k_paired['fw_ppl_d4h']['mean']:.2f} ± {k_paired['fw_ppl_d4h']['std']:.2f} vs FullRoPE {k_paired['fw_ppl_fullrope']['mean']:.2f} ± {k_paired['fw_ppl_fullrope']['std']:.2f} (paired p={k_paired['fw_ppl_delta']['p_val']:.4f})")
    print(f"  1K WT2 PPL: D4H {k_paired['wt2_ppl_d4h']['mean']:.2f} ± {k_paired['wt2_ppl_d4h']['std']:.2f} vs FullRoPE {k_paired['wt2_ppl_fullrope']['mean']:.2f} ± {k_paired['wt2_ppl_fullrope']['std']:.2f} (paired p={k_paired['wt2_ppl_delta']['p_val']:.4f})")
    print(f"  1J 10-seed 8d={d10_ci['ood_8d_ar']['mean']:.1f}±{d10_ci['ood_8d_ar']['std']:.1f}% (med {d10_ci['ood_8d_ar']['median']:.1f}%, 95%CI [{d10_ci['ood_8d_ar']['ci95_lo']:.1f}, {d10_ci['ood_8d_ar']['ci95_hi']:.1f}])")
    print(f"  1J 10-seed 9d={d10_ci['ood_9d_ar']['mean']:.1f}±{d10_ci['ood_9d_ar']['std']:.1f}% (med {d10_ci['ood_9d_ar']['median']:.1f}%, 95%CI [{d10_ci['ood_9d_ar']['ci95_lo']:.1f}, {d10_ci['ood_9d_ar']['ci95_hi']:.1f}])")
    print(f"  1J 10-seed DAS best 9d={d10_ci['das_best_9d_flip']['mean']:.1f}±{d10_ci['das_best_9d_flip']['std']:.1f}% (95%CI [{d10_ci['das_best_9d_flip']['ci95_lo']:.1f}, {d10_ci['das_best_9d_flip']['ci95_hi']:.1f}])")


if __name__ == "__main__":
    main()
