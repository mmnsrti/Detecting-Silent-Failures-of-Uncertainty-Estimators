"""
Build the self-contained Kaggle pilot notebook (`kaggle/qwen3_4b_pilot/qwen3_4b_pilot.ipynb`)
and `kernel-metadata.json` from the verified repository config, 40-item sample, and tested
parsing/metrics module.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "experiments" / "configs" / "qwen3_4b_pilot.json"
SAMPLE_PATH = PROJECT_ROOT / "experiments" / "configs" / "pilot_sample_40.json"
PARSING_MODULE_PATH = PROJECT_ROOT / "experiments" / "parsing_and_metrics.py"
OUT_DIR = PROJECT_ROOT / "kaggle" / "qwen3_4b_pilot"

RUNNER_CODE_TEMPLATE = '''
import gc
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

# === Embedded Pilot Config & 40 Labeled Questions ===
PILOT_CONFIG = __PILOT_CONFIG_JSON__
PILOT_SAMPLE = __PILOT_SAMPLE_JSON__

# === Embedded Tested Parsing & Metrics Module ===
__PARSING_AND_METRICS_CODE__


def get_nvidia_smi_snapshot() -> Dict[str, Any]:
    try:
        res = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total,memory.used,memory.free,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        lines = [ln.strip() for ln in res.stdout.strip().splitlines() if ln.strip()]
        return {"ok": res.returncode == 0 and len(lines) > 0, "lines": lines, "stderr": res.stderr.strip()}
    except Exception as exc:
        return {"ok": False, "lines": [], "error": str(exc)}


def compute_binary_auroc(y_true: Sequence[int], scores: Sequence[float]) -> Optional[float]:
    pairs = [(int(y), float(s)) for y, s in zip(y_true, scores) if s is not None and not math.isnan(float(s))]
    pos = sum(1 for y, _ in pairs if y == 1)
    neg = sum(1 for y, _ in pairs if y == 0)
    if pos == 0 or neg == 0:
        return None
    # Rank-based Mann-Whitney U with tie averaging
    sorted_pairs = sorted(pairs, key=lambda x: x[1])
    ranks = np.zeros(len(sorted_pairs), dtype=np.float64)
    i = 0
    while i < len(sorted_pairs):
        j = i + 1
        while j < len(sorted_pairs) and sorted_pairs[j][1] == sorted_pairs[i][1]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            ranks[k] = avg_rank
        i = j
    pos_rank_sum = sum(r for (y, _), r in zip(sorted_pairs, ranks) if y == 1)
    return float((pos_rank_sum - pos * (pos + 1) / 2.0) / (pos * neg))


def compute_ece(y_true: Sequence[int], probs: Sequence[float], n_bins: int = 10) -> Optional[float]:
    valid = [(int(y), float(p)) for y, p in zip(y_true, probs) if p is not None and not math.isnan(float(p))]
    if not valid:
        return None
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    total = len(valid)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        in_bin = [
            (y, p)
            for y, p in valid
            if ((p >= lo and p <= hi) if b == n_bins - 1 else (p >= lo and p < hi))
        ]
        if in_bin:
            acc = sum(y for y, _ in in_bin) / len(in_bin)
            conf = sum(p for _, p in in_bin) / len(in_bin)
            ece += (len(in_bin) / total) * abs(acc - conf)
    return float(ece)


def find_subspan_token_mask(
    tokenizer: Any,
    full_text: str,
    subtext: str,
    seq_len: int,
) -> np.ndarray:
    mask = np.zeros(seq_len, dtype=bool)
    start_char = full_text.find(subtext)
    if start_char < 0:
        return mask
    end_char = start_char + len(subtext)
    try:
        enc = tokenizer(full_text, return_offsets_mapping=True, add_special_tokens=False)
        offsets = enc.get("offset_mapping", [])
        for idx, (tok_s, tok_e) in enumerate(offsets[:seq_len]):
            if tok_e > start_char and tok_s < end_char:
                mask[idx] = True
    except Exception:
        pass
    return mask


def run_pilot() -> None:
    t_start = time.perf_counter()
    assert torch.cuda.is_available(), "CUDA is required for the Kaggle GPU pilot."

    smi_before = get_nvidia_smi_snapshot()
    device = torch.device("cuda:0")
    gpu_props = torch.cuda.get_device_properties(0)
    torch.cuda.reset_peak_memory_stats(0)

    model_id = PILOT_CONFIG["model_id"]
    seed = int(PILOT_CONFIG["seed"])
    k_samples = int(PILOT_CONFIG["k_stochastic_samples"])
    max_new_tokens = int(PILOT_CONFIG["max_new_tokens"])
    gen_cfg = PILOT_CONFIG["generation"]
    max_runtime = float(PILOT_CONFIG["max_runtime_seconds"])

    torch.manual_seed(seed)
    np.random.seed(seed)

    print(f"Loading tokenizer & FP16 model: {model_id}")
    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        attn_implementation=PILOT_CONFIG["attn_implementation"],
        device_map={"": 0},
    )
    model.eval()
    torch.cuda.synchronize()
    t_load1 = time.perf_counter()

    # Validate FP16 & no quantization
    first_param_dtype = str(next(model.parameters()).dtype)
    assert first_param_dtype == "torch.float16", f"Expected torch.float16, got {first_param_dtype}"
    assert not getattr(model, "is_loaded_in_8bit", False), "Unexpected 8-bit quantization"
    assert not getattr(model, "is_loaded_in_4bit", False), "Unexpected 4-bit quantization"

    smi_after_load = get_nvidia_smi_snapshot()
    vram_after_load_alloc_gb = float(torch.cuda.memory_allocated(0) / (1024 ** 3))
    vram_after_load_res_gb = float(torch.cuda.memory_reserved(0) / (1024 ** 3))

    num_layers = int(model.config.num_hidden_layers)
    num_heads = int(model.config.num_attention_heads)
    hidden_size = int(model.config.hidden_size)
    intermediate_size = int(model.config.intermediate_size)
    selected_hs_layers = [0, num_layers // 4, num_layers // 2, (3 * num_layers) // 4, num_layers - 1, num_layers]
    hooked_mlp_layers = [0, num_layers // 2, num_layers - 1]

    items = PILOT_SAMPLE["items"]
    n_items = len(items)
    print(
        f"Loaded {model_id} in {t_load1 - t_load0:.1f}s | dtype={first_param_dtype} | "
        f"VRAM alloc={vram_after_load_alloc_gb:.2f}GB | layers={num_layers}, heads={num_heads}, items={n_items}"
    )

    records: List[Dict[str, Any]] = []
    # Compact tensor buffers
    hs_buf = np.zeros((n_items, len(selected_hs_layers), hidden_size), dtype=np.float16)
    mlp_out_buf = np.zeros((n_items, len(hooked_mlp_layers), hidden_size), dtype=np.float16)
    mlp_act_buf = np.zeros((n_items, len(hooked_mlp_layers), intermediate_size), dtype=np.float16)
    attn_entropy_buf = np.zeros((n_items, num_layers, num_heads), dtype=np.float32)
    attn_sink_buf = np.zeros((n_items, num_layers, num_heads), dtype=np.float32)
    attn_question_buf = np.zeros((n_items, num_layers, num_heads), dtype=np.float32)
    attn_options_buf = np.zeros((n_items, num_layers, num_heads), dtype=np.float32)
    opt_probs_buf = np.full((n_items, 5), np.nan, dtype=np.float32)

    total_gen_tokens = 0
    total_gen_seconds = 0.0
    total_probe_seconds = 0.0
    tokenizer_variants_seen = Counter()

    for idx, item in enumerate(items):
        elapsed = time.perf_counter() - t_start
        if elapsed > max_runtime:
            print(f"Stopping early at item {idx}/{n_items} due to runtime guard ({elapsed:.1f}s > {max_runtime}s)")
            break

        t_item0 = time.perf_counter()
        letters = item["canonical_letters"]
        gold = item["normalized_answer_key"]

        # ------------------------------------------------------------------
        # 1. BLACK-BOX GREEDY + GENERATION SCORES (GREY-BOX SEQUENCE SCORES)
        # ------------------------------------------------------------------
        bb_prompt = tokenizer.apply_chat_template(
            build_blackbox_messages(item),
            tokenize=False,
            add_generation_prompt=True,
        )
        bb_inputs = tokenizer(bb_prompt, return_tensors="pt", add_special_tokens=False).to(device)
        bb_prompt_len = int(bb_inputs["input_ids"].shape[1])

        t_g0 = time.perf_counter()
        with torch.no_grad():
            greedy_out = model.generate(
                **bb_inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
                return_dict_in_generate=True,
                output_scores=True,
            )
        torch.cuda.synchronize()
        t_g1 = time.perf_counter()

        greedy_gen_ids = greedy_out.sequences[0, bb_prompt_len:]
        greedy_n_toks = int(greedy_gen_ids.shape[0])
        greedy_text = tokenizer.decode(greedy_gen_ids, skip_special_tokens=True).strip()
        greedy_parsed = parse_answer_and_confidence(greedy_text, letters)

        # Sequence-level token uncertainty from greedy generation scores
        seq_entropies = []
        seq_logprobs = []
        seq_probs = []
        for step_idx, step_scores in enumerate(greedy_out.scores):
            if step_idx >= greedy_n_toks:
                break
            logits_1d = step_scores[0].float()
            log_probs_1d = torch.log_softmax(logits_1d, dim=-1)
            probs_1d = torch.exp(log_probs_1d)
            tok_id = int(greedy_gen_ids[step_idx].item())
            tok_lp = float(log_probs_1d[tok_id].item())
            tok_p = float(probs_1d[tok_id].item())
            ent = float(-(probs_1d * log_probs_1d).sum().item())
            seq_logprobs.append(tok_lp)
            seq_probs.append(tok_p)
            seq_entropies.append(max(0.0, ent))

        del greedy_out

        # ------------------------------------------------------------------
        # 2. BLACK-BOX STOCHASTIC CONSISTENCY (K=3 BATCHED)
        # ------------------------------------------------------------------
        torch.manual_seed(seed + idx)
        batch_inputs = {
            "input_ids": bb_inputs["input_ids"].repeat(k_samples, 1),
            "attention_mask": bb_inputs["attention_mask"].repeat(k_samples, 1),
        }
        t_s0 = time.perf_counter()
        with torch.no_grad():
            samp_out = model.generate(
                **batch_inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=float(gen_cfg["temperature"]),
                top_p=float(gen_cfg["top_p"]),
                top_k=int(gen_cfg["top_k"]),
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        torch.cuda.synchronize()
        t_s1 = time.perf_counter()

        samp_n_toks = 0
        sampled_texts: List[str] = []
        sampled_answers: List[Optional[str]] = []
        sampled_confs: List[Optional[float]] = []
        for b in range(k_samples):
            gen_slice = samp_out[b, bb_prompt_len:]
            # Count non-pad tokens
            non_pad = int((gen_slice != tokenizer.pad_token_id).sum().item())
            samp_n_toks += max(1, non_pad)
            txt = tokenizer.decode(gen_slice, skip_special_tokens=True).strip()
            parsed = parse_answer_and_confidence(txt, letters)
            sampled_texts.append(txt)
            sampled_answers.append(parsed["answer"])
            sampled_confs.append(parsed["confidence"])

        del samp_out, bb_inputs, batch_inputs

        gen_sec = (t_g1 - t_g0) + (t_s1 - t_s0)
        total_gen_tokens += greedy_n_toks + samp_n_toks
        total_gen_seconds += gen_sec

        consistency = compute_consistency_metrics(greedy_parsed["answer"], sampled_answers)
        valid_samp_confs = [c for c in sampled_confs if c is not None]

        # ------------------------------------------------------------------
        # 3. GREY-BOX + WHITE-BOX FORCED-PREFIX DECISION PROBE
        # ------------------------------------------------------------------
        probe_base = tokenizer.apply_chat_template(
            build_probe_messages(item),
            tokenize=False,
            add_generation_prompt=True,
        )
        probe_prompt = probe_base + "Answer: "
        opt_token_map, tok_variant = resolve_option_token_ids(tokenizer, probe_prompt, letters)
        tokenizer_variants_seen[tok_variant] += 1

        probe_inputs = tokenizer(probe_prompt, return_tensors="pt", add_special_tokens=False).to(device)
        probe_seq_len = int(probe_inputs["input_ids"].shape[1])

        q_mask = find_subspan_token_mask(tokenizer, probe_prompt, item["question"], probe_seq_len)
        opt_block = format_choices_block(letters, item["choice_texts"])
        o_mask = find_subspan_token_mask(tokenizer, probe_prompt, opt_block, probe_seq_len)

        captured_mlp_acts: Dict[int, Dict[str, np.ndarray]] = {}
        hook_handles = []

        def make_hook(layer_idx: int):
            def _hook(_module, inp, out):
                x_in = inp[0][0, -1, :].detach().float().cpu().numpy()
                x_out = out[0, -1, :].detach().float().cpu().numpy()
                captured_mlp_acts[layer_idx] = {"gated_in": x_in, "mlp_out": x_out}
            return _hook

        for l_idx in hooked_mlp_layers:
            handle = model.model.layers[l_idx].mlp.down_proj.register_forward_hook(make_hook(l_idx))
            hook_handles.append(handle)

        t_p0 = time.perf_counter()
        try:
            with torch.no_grad():
                probe_out = model(
                    **probe_inputs,
                    output_hidden_states=True,
                    output_attentions=True,
                    use_cache=False,
                )
            torch.cuda.synchronize()
        finally:
            for h in hook_handles:
                h.remove()
        t_p1 = time.perf_counter()
        total_probe_seconds += (t_p1 - t_p0)

        # Grey-box logits/probs/entropy/margin at last token
        last_vocab_logits = probe_out.logits[0, -1, :].detach().float().cpu().numpy()
        opt_logits = {l: float(last_vocab_logits[tid]) for l, tid in opt_token_map.items()}
        gb_metrics = compute_option_distribution_metrics(
            opt_logits,
            gold_letter=gold,
            full_vocab_logits=last_vocab_logits,
        )
        for j, l in enumerate(letters):
            opt_probs_buf[idx, j] = float(gb_metrics["option_probs"][l])

        # White-box hidden states
        hs_last = torch.stack([h[0, -1, :] for h in probe_out.hidden_states], dim=0).detach().float().cpu().numpy()
        hs_norms = np.linalg.norm(hs_last, axis=1)
        denom = (hs_norms[:-1] * hs_norms[1:]) + 1e-12
        hs_cos_adj = np.sum(hs_last[:-1] * hs_last[1:], axis=1) / denom
        hs_buf[idx] = hs_last[selected_hs_layers].astype(np.float16)

        # White-box MLP activations
        mlp_summary: Dict[str, float] = {}
        for h_pos, l_idx in enumerate(hooked_mlp_layers):
            act = captured_mlp_acts[l_idx]
            g_in = act["gated_in"]
            m_out = act["mlp_out"]
            mlp_act_buf[idx, h_pos] = g_in.astype(np.float16)
            mlp_out_buf[idx, h_pos] = m_out.astype(np.float16)
            mlp_summary[f"mlp_l{l_idx}_gated_l2"] = float(np.linalg.norm(g_in))
            mlp_summary[f"mlp_l{l_idx}_gated_frac_pos"] = float(np.mean(g_in > 0))
            mlp_summary[f"mlp_l{l_idx}_out_l2"] = float(np.linalg.norm(m_out))
            mlp_summary[f"mlp_l{l_idx}_out_max_abs"] = float(np.max(np.abs(m_out)))

        # White-box attention weights (last query token across all 36 layers x 32 heads)
        for l_idx, attn_tensor in enumerate(probe_out.attentions):
            a_last = attn_tensor[0, :, -1, :].detach().float().cpu().numpy()  # [32, seq_len]
            a_clip = np.clip(a_last, 1e-12, 1.0)
            ent = -np.sum(a_last * np.log(a_clip), axis=-1)
            attn_entropy_buf[idx, l_idx] = np.maximum(0.0, ent)
            attn_sink_buf[idx, l_idx] = a_last[:, 0]
            if q_mask.any():
                attn_question_buf[idx, l_idx] = np.sum(a_last[:, q_mask], axis=-1)
            if o_mask.any():
                attn_options_buf[idx, l_idx] = np.sum(a_last[:, o_mask], axis=-1)

        del probe_out, probe_inputs, last_vocab_logits
        if idx % 10 == 9:
            gc.collect()
            torch.cuda.empty_cache()

        t_item1 = time.perf_counter()

        rec = {
            "sample_uid": item["sample_uid"],
            "dataset": item["dataset"],
            "split": item["split"],
            "id": item["id"],
            "num_choices": len(letters),
            "raw_answer_key": item["raw_answer_key"],
            "gold_answer": gold,
            # Black-box
            "bb_greedy_text": greedy_text,
            "bb_greedy_answer": greedy_parsed["answer"],
            "bb_greedy_parse_ok": greedy_parsed["parse_ok"],
            "bb_greedy_correct": bool(greedy_parsed["answer"] == gold),
            "bb_verbal_confidence": greedy_parsed["confidence"],
            "bb_confidence_parse_ok": greedy_parsed["confidence_parse_ok"],
            "bb_majority_answer": consistency["majority_answer"],
            "bb_majority_correct": bool(consistency["majority_answer"] == gold),
            "bb_consistency_majority": consistency["consistency_majority"],
            "bb_consistency_greedy": consistency["consistency_greedy"],
            "bb_sample_answer_entropy": consistency["sample_answer_entropy"],
            "bb_valid_sample_rate": consistency["valid_sample_rate"],
            "bb_sampled_mean_confidence": float(np.mean(valid_samp_confs)) if valid_samp_confs else None,
            "bb_sampled_answers": sampled_answers,
            # Grey-box
            "gb_token_variant": tok_variant,
            "gb_argmax_answer": gb_metrics["argmax_answer"],
            "gb_argmax_correct": bool(gb_metrics["argmax_answer"] == gold),
            "gb_max_prob": gb_metrics["max_prob"],
            "gb_prob_margin": gb_metrics["prob_margin"],
            "gb_logit_margin": gb_metrics["logit_margin"],
            "gb_entropy": gb_metrics["entropy"],
            "gb_normalized_entropy": gb_metrics["normalized_entropy"],
            "gb_gold_prob": gb_metrics["gold_prob"],
            "gb_gold_nll": gb_metrics["gold_nll"],
            "gb_full_vocab_entropy": gb_metrics["full_vocab_entropy"],
            "gb_full_vocab_top1_prob": gb_metrics["full_vocab_top1_prob"],
            "gb_option_mass_in_vocab": gb_metrics["option_mass_in_vocab"],
            "gb_option_probs": gb_metrics["option_probs"],
            "gb_option_logits": gb_metrics["option_logits"],
            "gb_gen_mean_token_entropy": float(np.mean(seq_entropies)) if seq_entropies else None,
            "gb_gen_mean_token_logprob": float(np.mean(seq_logprobs)) if seq_logprobs else None,
            "gb_gen_min_token_prob": float(np.min(seq_probs)) if seq_probs else None,
            # White-box summaries
            "wb_probe_seq_len": probe_seq_len,
            "wb_q_tokens": int(q_mask.sum()),
            "wb_opt_tokens": int(o_mask.sum()),
            "wb_hs_l0_norm": float(hs_norms[0]),
            "wb_hs_mid_norm": float(hs_norms[num_layers // 2]),
            "wb_hs_last_norm": float(hs_norms[-1]),
            "wb_hs_mean_adj_cosine": float(np.mean(hs_cos_adj)),
            "wb_hs_last_adj_cosine": float(hs_cos_adj[-1]),
            "wb_attn_mean_entropy": float(np.mean(attn_entropy_buf[idx])),
            "wb_attn_last_layer_entropy": float(np.mean(attn_entropy_buf[idx, -1])),
            "wb_attn_mean_sink_mass": float(np.mean(attn_sink_buf[idx])),
            "wb_attn_mean_question_mass": float(np.mean(attn_question_buf[idx])),
            "wb_attn_mean_options_mass": float(np.mean(attn_options_buf[idx])),
            **mlp_summary,
            # Runtime telemetry
            "greedy_new_tokens": greedy_n_toks,
            "stochastic_new_tokens": samp_n_toks,
            "item_wall_seconds": float(t_item1 - t_item0),
        }
        records.append(rec)

        if (idx + 1) % 5 == 0 or idx == 0:
            print(
                f"[{idx + 1}/{n_items}] {item['sample_uid']} | "
                f"BB={rec['bb_greedy_answer']}({rec['bb_verbal_confidence']}) "
                f"GB={rec['gb_argmax_answer']}(p={rec['gb_max_prob']:.3f}, mass={rec['gb_option_mass_in_vocab']:.3f}) "
                f"gold={gold} | {rec['item_wall_seconds']:.2f}s"
            )

    torch.cuda.synchronize()
    t_end = time.perf_counter()
    peak_alloc_gb = float(torch.cuda.max_memory_allocated(0) / (1024 ** 3))
    peak_res_gb = float(torch.cuda.max_memory_reserved(0) / (1024 ** 3))
    smi_end = get_nvidia_smi_snapshot()

    # Save records JSONL & CSV
    with open("pilot_records.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\\n")

    flat_rows = []
    for r in records:
        flat = {k: v for k, v in r.items() if not isinstance(v, (dict, list))}
        flat_rows.append(flat)
    df_out = pd.DataFrame(flat_rows)
    df_out.to_csv("pilot_records.csv", index=False)

    n_done = len(records)
    np.savez_compressed(
        "pilot_tensors.npz",
        sample_uids=np.array([r["sample_uid"] for r in records]),
        selected_hs_layers=np.array(selected_hs_layers, dtype=np.int32),
        hooked_mlp_layers=np.array(hooked_mlp_layers, dtype=np.int32),
        hidden_states=hs_buf[:n_done],
        mlp_outputs=mlp_out_buf[:n_done],
        mlp_gated_activations=mlp_act_buf[:n_done],
        attn_entropy=attn_entropy_buf[:n_done],
        attn_sink_mass=attn_sink_buf[:n_done],
        attn_question_mass=attn_question_buf[:n_done],
        attn_options_mass=attn_options_buf[:n_done],
        option_probs=opt_probs_buf[:n_done],
    )

    # Summary metrics
    def summarize_subset(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not sub:
            return {}
        y_bb = [1 if r["bb_greedy_correct"] else 0 for r in sub]
        y_gb = [1 if r["gb_argmax_correct"] else 0 for r in sub]
        confs = [r["bb_verbal_confidence"] if r["bb_verbal_confidence"] is not None else float("nan") for r in sub]
        cons = [r["bb_consistency_majority"] for r in sub]
        maxp = [r["gb_max_prob"] for r in sub]
        neg_ent = [-r["gb_normalized_entropy"] for r in sub]
        margin = [r["gb_prob_margin"] for r in sub]
        return {
            "count": len(sub),
            "bb_greedy_accuracy": float(np.mean(y_bb)),
            "bb_majority_accuracy": float(np.mean([1 if r["bb_majority_correct"] else 0 for r in sub])),
            "gb_argmax_accuracy": float(np.mean(y_gb)),
            "bb_answer_parse_rate": float(np.mean([1 if r["bb_greedy_parse_ok"] else 0 for r in sub])),
            "bb_confidence_parse_rate": float(np.mean([1 if r["bb_confidence_parse_ok"] else 0 for r in sub])),
            "mean_verbal_confidence": float(np.nanmean(confs)) if not np.all(np.isnan(confs)) else None,
            "mean_consistency_majority": float(np.mean(cons)),
            "mean_gb_max_prob": float(np.mean(maxp)),
            "mean_gb_entropy": float(np.mean([r["gb_entropy"] for r in sub])),
            "mean_gb_prob_margin": float(np.mean(margin)),
            "mean_gb_option_mass_in_vocab": float(np.mean([r["gb_option_mass_in_vocab"] for r in sub])),
            "auroc_bb_verbal_conf": compute_binary_auroc(y_bb, confs),
            "auroc_bb_consistency": compute_binary_auroc(y_bb, cons),
            "auroc_gb_max_prob": compute_binary_auroc(y_gb, maxp),
            "auroc_gb_margin": compute_binary_auroc(y_gb, margin),
            "auroc_gb_neg_entropy": compute_binary_auroc(y_gb, neg_ent),
            "ece_gb_max_prob": compute_ece(y_gb, maxp),
        }

    by_dataset = {}
    for ds_name in sorted({r["dataset"] for r in records}):
        by_dataset[ds_name] = summarize_subset([r for r in records if r["dataset"] == ds_name])

    summary = {
        "experiment_name": PILOT_CONFIG["experiment_name"],
        "model_id": model_id,
        "dtype": first_param_dtype,
        "quantization": None,
        "attn_implementation": PILOT_CONFIG["attn_implementation"],
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "python_version": sys.version.split()[0],
        "gpu": {
            "device_count": int(torch.cuda.device_count()),
            "primary_device_name": gpu_props.name,
            "primary_total_vram_gb": float(gpu_props.total_memory / (1024 ** 3)),
            "vram_after_load_allocated_gb": vram_after_load_alloc_gb,
            "vram_after_load_reserved_gb": vram_after_load_res_gb,
            "peak_allocated_vram_gb": peak_alloc_gb,
            "peak_reserved_vram_gb": peak_res_gb,
            "nvidia_smi_before": smi_before,
            "nvidia_smi_after_load": smi_after_load,
            "nvidia_smi_end": smi_end,
        },
        "throughput": {
            "items_completed": n_done,
            "items_requested": n_items,
            "model_load_seconds": float(t_load1 - t_load0),
            "total_wall_seconds": float(t_end - t_start),
            "total_gen_tokens": int(total_gen_tokens),
            "total_gen_seconds": float(total_gen_seconds),
            "gen_tokens_per_sec": float(total_gen_tokens / total_gen_seconds) if total_gen_seconds > 0 else 0.0,
            "mean_probe_seconds": float(total_probe_seconds / n_done) if n_done > 0 else 0.0,
            "mean_item_seconds": float(np.mean([r["item_wall_seconds"] for r in records])) if records else 0.0,
        },
        "access_verification": {
            "blackbox_ok": n_done == n_items and all(r["bb_greedy_parse_ok"] for r in records),
            "greybox_ok": n_done == n_items and all(r["gb_option_mass_in_vocab"] > 0 for r in records),
            "whitebox_hidden_states_ok": hs_buf[:n_done].shape == (n_done, len(selected_hs_layers), hidden_size),
            "whitebox_mlp_activations_ok": mlp_out_buf[:n_done].shape == (n_done, len(hooked_mlp_layers), hidden_size),
            "whitebox_attentions_ok": bool(np.all(np.isfinite(attn_entropy_buf[:n_done]))),
            "tokenizer_variants_seen": dict(tokenizer_variants_seen),
        },
        "overall": summarize_subset(records),
        "by_dataset": by_dataset,
    }

    with open("pilot_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("PILOT_SUMMARY:", json.dumps({
        "items_completed": n_done,
        "peak_allocated_vram_gb": round(peak_alloc_gb, 3),
        "gen_tokens_per_sec": round(summary["throughput"]["gen_tokens_per_sec"], 2),
        "total_wall_seconds": round(summary["throughput"]["total_wall_seconds"], 2),
        "access_verification": summary["access_verification"],
        "overall_bb_acc": summary["overall"].get("bb_greedy_accuracy"),
        "overall_gb_acc": summary["overall"].get("gb_argmax_accuracy"),
    }, indent=2))


if __name__ == "__main__":
    run_pilot()
'''


def build_notebook() -> Path:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    sample = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
    parsing_code = PARSING_MODULE_PATH.read_text(encoding="utf-8")

    # Strip __future__ import from embedded module body so it can live anywhere in cell
    parsing_lines = [
        ln for ln in parsing_code.splitlines() if ln.strip() != "from __future__ import annotations"
    ]
    clean_parsing_code = "\n".join(parsing_lines)

    code_body = (
        RUNNER_CODE_TEMPLATE.replace("__PILOT_CONFIG_JSON__", repr(cfg))
        .replace("__PILOT_SAMPLE_JSON__", repr(sample))
        .replace("__PARSING_AND_METRICS_CODE__", clean_parsing_code)
        .lstrip("\n")
    )

    nb: Dict[str, Any] = {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line + "\n" for line in code_body.splitlines()],
            }
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.13.0",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nb_path = OUT_DIR / "qwen3_4b_pilot.ipynb"
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")

    meta = {
        "id": "mmnosrati/qwen3-4b-uncertainty-pilot",
        "title": "Qwen3-4B Uncertainty Pilot",
        "code_file": "qwen3_4b_pilot.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "docker_image_pinning_type": "original",
        "docker_image": "gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    meta_path = OUT_DIR / "kernel-metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return nb_path


if __name__ == "__main__":
    nb_file = build_notebook()
    print(f"Generated {nb_file} and kernel-metadata.json")
