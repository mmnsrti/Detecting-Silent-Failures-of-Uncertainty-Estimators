"""
Build the self-contained dual-GPU checkpointed Kaggle development experiment notebook
(`kaggle/qwen3_4b_dev1000/qwen3_4b_dev1000.ipynb`) and `kernel-metadata.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "experiments" / "configs" / "qwen3_4b_dev1000.json"
SAMPLE_PATH = PROJECT_ROOT / "experiments" / "configs" / "dev_sample_1000.json"
PARSING_MODULE_PATH = PROJECT_ROOT / "experiments" / "parsing_and_metrics.py"
OUT_DIR = PROJECT_ROOT / "kaggle" / "qwen3_4b_dev1000"

WORKER_SCRIPT_TEMPLATE = '''
import argparse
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
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

DEV_CONFIG = __DEV_CONFIG_JSON__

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
        return {"ok": res.returncode == 0 and len(lines) > 0, "lines": lines}
    except Exception as exc:
        return {"ok": False, "lines": [], "error": str(exc)}


def find_subspan_token_mask(tokenizer: Any, full_text: str, subtext: str, seq_len: int) -> np.ndarray:
    mask = np.zeros(seq_len, dtype=bool)
    start_char = full_text.find(subtext)
    if start_char < 0:
        return mask
    end_char = start_char + len(subtext)
    try:
        enc = tokenizer(full_text, return_offsets_mapping=True, add_special_tokens=False)
        for idx, (tok_s, tok_e) in enumerate(enc.get("offset_mapping", [])[:seq_len]):
            if tok_e > start_char and tok_s < end_char:
                mask[idx] = True
    except Exception:
        pass
    return mask


def find_greedy_answer_token_step(
    tokenizer: Any,
    gen_ids: torch.Tensor,
    scores: Sequence[torch.Tensor],
    ref_answer: Optional[str],
) -> Tuple[Optional[float], Optional[float]]:
    if ref_answer is None or not scores:
        return None, None
    tok_ids = [int(t.item()) for t in gen_ids]
    cand_ids = set()
    for s in (ref_answer, " " + ref_answer):
        enc = tokenizer.encode(s, add_special_tokens=False)
        if len(enc) == 1:
            cand_ids.add(int(enc[0]))
    for step_idx, tid in enumerate(tok_ids):
        if step_idx >= len(scores):
            break
        if tid in cand_ids:
            logits_1d = scores[step_idx][0].float()
            log_probs_1d = torch.log_softmax(logits_1d, dim=-1)
            probs_1d = torch.exp(log_probs_1d)
            ent = float(-(probs_1d * log_probs_1d).sum().item())
            return float(probs_1d[tid].item()), max(0.0, ent)
    return None, None


def load_dedup_checkpoint(ckpt_path: Path) -> Dict[str, Dict[str, Any]]:
    seen: Dict[str, Dict[str, Any]] = {}
    if not ckpt_path.is_file():
        return seen
    with ckpt_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                uid = obj.get("sample_uid")
                if uid and uid not in seen and "target_record" in obj:
                    seen[uid] = obj
            except Exception:
                continue
    return seen


def save_shard_tensors_atomic(
    path: Path,
    uids: List[str],
    hs_list: List[np.ndarray],
    mlp_out_list: List[np.ndarray],
    attn_ent_list: List[np.ndarray],
    attn_sink_list: List[np.ndarray],
    attn_q_list: List[np.ndarray],
    attn_o_list: List[np.ndarray],
    selected_hs_layers: List[int],
    hooked_mlp_layers: List[int],
) -> None:
    tmp_path = path.with_suffix(".tmp.npz")
    np.savez(
        tmp_path,
        sample_uids=np.array(uids),
        selected_hs_layers=np.array(selected_hs_layers, dtype=np.int32),
        hooked_mlp_layers=np.array(hooked_mlp_layers, dtype=np.int32),
        hidden_states=np.stack(hs_list, axis=0) if hs_list else np.zeros((0,), dtype=np.float16),
        mlp_outputs=np.stack(mlp_out_list, axis=0) if mlp_out_list else np.zeros((0,), dtype=np.float16),
        attn_entropy=np.stack(attn_ent_list, axis=0) if attn_ent_list else np.zeros((0,), dtype=np.float16),
        attn_sink_mass=np.stack(attn_sink_list, axis=0) if attn_sink_list else np.zeros((0,), dtype=np.float16),
        attn_question_mass=np.stack(attn_q_list, axis=0) if attn_q_list else np.zeros((0,), dtype=np.float16),
        attn_options_mass=np.stack(attn_o_list, axis=0) if attn_o_list else np.zeros((0,), dtype=np.float16),
    )
    os.replace(tmp_path, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-id", type=int, required=True)
    parser.add_argument("--items-json", type=Path, required=True)
    parser.add_argument("--local-model-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    t_start = time.perf_counter()
    assert torch.cuda.is_available(), f"Shard {args.shard_id}: CUDA unavailable"
    torch.cuda.set_device(0)
    _ = torch.empty(1, device="cuda:0")
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(0)

    items = json.loads(args.items_json.read_text(encoding="utf-8"))
    seed = int(DEV_CONFIG["seed"])
    k_samples = int(DEV_CONFIG["k_stochastic_samples"])
    max_new_tokens = int(DEV_CONFIG["max_new_tokens"])
    gen_cfg = DEV_CONFIG["generation"]
    ckpt_every = int(DEV_CONFIG["checkpoint_every"])
    max_runtime = float(DEV_CONFIG["max_runtime_seconds"])
    thresholds = list(DEV_CONFIG["threshold_grid"])

    torch.manual_seed(seed + args.shard_id * 10000)
    np.random.seed(seed + args.shard_id * 10000)

    t_load0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.local_model_dir, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.local_model_dir,
        local_files_only=True,
        torch_dtype=torch.float16,
        attn_implementation=DEV_CONFIG["attn_implementation"],
        device_map={"": 0},
    )
    model.eval()
    torch.cuda.synchronize()
    t_load1 = time.perf_counter()

    assert str(next(model.parameters()).dtype) == "torch.float16"
    assert not getattr(model, "is_loaded_in_8bit", False)
    assert not getattr(model, "is_loaded_in_4bit", False)

    num_layers = int(model.config.num_hidden_layers)
    selected_hs_layers = [0, num_layers // 4, num_layers // 2, (3 * num_layers) // 4, num_layers - 1, num_layers]
    hooked_mlp_layers = [0, num_layers // 2, num_layers - 1]
    early_end = num_layers // 3
    mid_end = (2 * num_layers) // 3

    ckpt_jsonl = args.out_dir / f"checkpoint_shard_{args.shard_id}.jsonl"
    ckpt_npz = args.out_dir / f"tensors_shard_{args.shard_id}.npz"
    telemetry_path = args.out_dir / f"telemetry_shard_{args.shard_id}.json"

    existing = load_dedup_checkpoint(ckpt_jsonl)
    # Load existing tensors if resuming from a partial checkpoint
    tensor_uids: List[str] = []
    hs_list: List[np.ndarray] = []
    mlp_out_list: List[np.ndarray] = []
    attn_ent_list: List[np.ndarray] = []
    attn_sink_list: List[np.ndarray] = []
    attn_q_list: List[np.ndarray] = []
    attn_o_list: List[np.ndarray] = []
    if ckpt_npz.is_file() and existing:
        prev = np.load(ckpt_npz)
        prev_uids = [str(u) for u in prev["sample_uids"]]
        keep_uids = set(existing.keys()) & set(prev_uids)
        existing = {u: existing[u] for u in prev_uids if u in keep_uids}
        for i_u, u in enumerate(prev_uids):
            if u in keep_uids:
                tensor_uids.append(u)
                hs_list.append(prev["hidden_states"][i_u])
                mlp_out_list.append(prev["mlp_outputs"][i_u])
                attn_ent_list.append(prev["attn_entropy"][i_u])
                attn_sink_list.append(prev["attn_sink_mass"][i_u])
                attn_q_list.append(prev["attn_question_mass"][i_u])
                attn_o_list.append(prev["attn_options_mass"][i_u])
        # Rewrite clean deduplicated checkpoint aligned with tensors
        with ckpt_jsonl.open("w", encoding="utf-8") as f:
            for u in tensor_uids:
                f.write(json.dumps(existing[u], ensure_ascii=False) + "\\n")
    else:
        existing = {}

    vram_after_load_gb = float(torch.cuda.memory_allocated(0) / (1024 ** 3))
    print(
        f"[Shard {args.shard_id}] Loaded FP16 model in {t_load1 - t_load0:.1f}s | "
        f"VRAM={vram_after_load_gb:.2f}GB | total={len(items)} | resumed={len(existing)}",
        flush=True,
    )

    total_gen_tokens = 0
    total_gen_seconds = 0.0
    total_probe_seconds = 0.0
    quota_guard_triggered = False

    pending_lines: List[str] = []
    ckpt_f = ckpt_jsonl.open("a", encoding="utf-8")
    try:
        for item in items:
            uid = item["sample_uid"]
            if uid in existing:
                continue

            elapsed = time.perf_counter() - t_start
            if elapsed > max_runtime:
                quota_guard_triggered = True
                print(f"[Shard {args.shard_id}] Quota guard stop at {elapsed:.1f}s", flush=True)
                break

            t_item0 = time.perf_counter()
            letters = item["canonical_letters"]
            gold = item["normalized_answer_key"]
            global_idx = int(item["global_index"])

            # Unified prompt used across all 3 tiers
            unified_prompt = tokenizer.apply_chat_template(
                build_unified_mcq_messages(item),
                tokenize=False,
                add_generation_prompt=True,
            )
            bb_inputs = tokenizer(unified_prompt, return_tensors="pt", add_special_tokens=False).to(device)
            bb_prompt_len = int(bb_inputs["input_ids"].shape[1])

            # 1. Greedy generation + sequence scores
            t_g0 = time.perf_counter()
            with torch.no_grad():
                greedy_out = model.generate(
                    **bb_inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                    top_k=None,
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

            seq_entropies: List[float] = []
            seq_logprobs: List[float] = []
            seq_probs: List[float] = []
            for step_idx, step_scores in enumerate(greedy_out.scores):
                if step_idx >= greedy_n_toks:
                    break
                logits_1d = step_scores[0].float()
                log_probs_1d = torch.log_softmax(logits_1d, dim=-1)
                probs_1d = torch.exp(log_probs_1d)
                tid = int(greedy_gen_ids[step_idx].item())
                seq_logprobs.append(float(log_probs_1d[tid].item()))
                seq_probs.append(float(probs_1d[tid].item()))
                seq_entropies.append(max(0.0, float(-(probs_1d * log_probs_1d).sum().item())))

            # 2. K=10 stochastic samples in a single batched generate call
            torch.manual_seed(seed + global_idx)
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
                non_pad = int((gen_slice != tokenizer.pad_token_id).sum().item())
                samp_n_toks += max(1, non_pad)
                txt = tokenizer.decode(gen_slice, skip_special_tokens=True).strip()
                parsed = parse_answer_and_confidence(txt, letters)
                sampled_texts.append(txt)
                sampled_answers.append(parsed["answer"])
                sampled_confs.append(parsed["confidence"])

            gen_sec = (t_g1 - t_g0) + (t_s1 - t_s0)
            total_gen_tokens += greedy_n_toks + samp_n_toks
            total_gen_seconds += gen_sec

            # 3. Unified Grey-box + White-box forward pass
            probe_prompt = unified_prompt + "Answer: "
            opt_token_map, tok_variant = resolve_option_token_ids(tokenizer, probe_prompt, letters)
            probe_inputs = tokenizer(probe_prompt, return_tensors="pt", add_special_tokens=False).to(device)
            probe_seq_len = int(probe_inputs["input_ids"].shape[1])

            q_mask = find_subspan_token_mask(tokenizer, probe_prompt, item["question"], probe_seq_len)
            opt_block = format_choices_block(letters, item["choice_texts"])
            o_mask = find_subspan_token_mask(tokenizer, probe_prompt, opt_block, probe_seq_len)

            captured_mlp: Dict[int, Dict[str, np.ndarray]] = {}
            hook_handles = []

            def make_hook(l_idx: int):
                def _hook(_mod, inp, out):
                    x_in = inp[0][0, -1, :].detach().float().cpu().numpy()
                    x_out = out[0, -1, :].detach().float().cpu().numpy()
                    captured_mlp[l_idx] = {"gated_in": x_in, "mlp_out": x_out}
                return _hook

            for l_idx in hooked_mlp_layers:
                hook_handles.append(model.model.layers[l_idx].mlp.down_proj.register_forward_hook(make_hook(l_idx)))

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

            last_vocab_logits = probe_out.logits[0, -1, :].detach().float().cpu().numpy()
            opt_logits = {l: float(last_vocab_logits[tid]) for l, tid in opt_token_map.items()}
            probe_argmax = max(opt_logits.items(), key=lambda kv: kv[1])[0]

            # Single fixed reference answer across all 3 tiers
            if greedy_parsed["parse_ok"] and greedy_parsed["answer"] in letters:
                ref_answer = str(greedy_parsed["answer"])
                ref_source = "greedy"
            else:
                ref_answer = probe_argmax
                ref_source = "probe_argmax_fallback"

            ans_tok_prob, ans_tok_ent = find_greedy_answer_token_step(
                tokenizer, greedy_gen_ids, greedy_out.scores, ref_answer
            )
            del greedy_out, samp_out, bb_inputs, batch_inputs

            consistency = compute_consistency_metrics_with_ref(ref_answer, sampled_answers, len(letters))
            valid_confs = [c for c in sampled_confs if c is not None]
            gb = compute_ref_anchored_greybox_metrics(opt_logits, ref_letter=ref_answer, full_vocab_logits=last_vocab_logits)

            # White-box hidden states
            hs_last = torch.stack([h[0, -1, :] for h in probe_out.hidden_states], dim=0).detach().float().cpu().numpy()
            hs_norms = np.linalg.norm(hs_last, axis=1)
            denom = (hs_norms[:-1] * hs_norms[1:]) + 1e-12
            hs_cos_adj = np.sum(hs_last[:-1] * hs_last[1:], axis=1) / denom

            # White-box attention weights
            attn_ent = np.zeros((num_layers, int(model.config.num_attention_heads)), dtype=np.float32)
            attn_sink = np.zeros_like(attn_ent)
            attn_q = np.zeros_like(attn_ent)
            attn_o = np.zeros_like(attn_ent)
            for l_idx, attn_tensor in enumerate(probe_out.attentions):
                a_last = attn_tensor[0, :, -1, :].detach().float().cpu().numpy()
                a_clip = np.clip(a_last, 1e-12, 1.0)
                attn_ent[l_idx] = np.maximum(0.0, -np.sum(a_last * np.log(a_clip), axis=-1))
                attn_sink[l_idx] = a_last[:, 0]
                if q_mask.any():
                    attn_q[l_idx] = np.sum(a_last[:, q_mask], axis=-1)
                if o_mask.any():
                    attn_o[l_idx] = np.sum(a_last[:, o_mask], axis=-1)

            del probe_out, probe_inputs, last_vocab_logits

            # Build strictly separated feature & target records
            bb_feat = {
                "sample_uid": uid,
                "dataset": item["dataset"],
                "split": item["split"],
                "bb_greedy_parse_ok": int(greedy_parsed["parse_ok"]),
                "bb_confidence_parse_ok": int(greedy_parsed["confidence_parse_ok"]),
                "bb_verbal_conf": greedy_parsed["confidence"],
                "bb_consistency_ref": consistency["consistency_ref"],
                "bb_consistency_majority": consistency["consistency_majority"],
                "bb_sample_answer_entropy": consistency["sample_answer_entropy"],
                "bb_norm_sample_entropy": consistency["norm_sample_entropy"],
                "bb_inv_sample_entropy": consistency["inv_sample_entropy"],
                "bb_unique_answer_count": consistency["unique_answer_count"],
                "bb_valid_sample_rate": consistency["valid_sample_rate"],
                "bb_sampled_conf_mean": float(np.mean(valid_confs)) if valid_confs else None,
                "bb_sampled_conf_std": float(np.std(valid_confs)) if valid_confs else None,
                "bb_sampled_conf_min": float(np.min(valid_confs)) if valid_confs else None,
                "bb_sampled_conf_max": float(np.max(valid_confs)) if valid_confs else None,
                "bb_greedy_char_len": len(greedy_text),
                "bb_greedy_token_len": greedy_n_toks,
            }

            gb_feat = {
                "sample_uid": uid,
                "dataset": item["dataset"],
                "split": item["split"],
                "gb_matches_ref": gb["gb_matches_ref"],
                "gb_ref_prob": gb["ref_prob"],
                "gb_ref_logit": gb["ref_logit"],
                "gb_ref_prob_margin": gb["ref_prob_margin"],
                "gb_ref_logit_margin": gb["ref_logit_margin"],
                "gb_max_prob": gb["max_prob"],
                "gb_second_prob": gb["second_prob"],
                "gb_prob_margin": gb["prob_margin"],
                "gb_logit_margin": gb["logit_margin"],
                "gb_entropy": gb["entropy"],
                "gb_normalized_entropy": gb["normalized_entropy"],
                "gb_neg_norm_entropy": gb["neg_norm_entropy"],
                "gb_full_vocab_entropy": gb["full_vocab_entropy"],
                "gb_full_vocab_top1_prob": gb["full_vocab_top1_prob"],
                "gb_option_mass_in_vocab": gb["option_mass_in_vocab"],
                "gb_greedy_ans_tok_prob": ans_tok_prob,
                "gb_greedy_ans_tok_entropy": ans_tok_ent,
                "gb_seq_mean_entropy": float(np.mean(seq_entropies)) if seq_entropies else None,
                "gb_seq_mean_logprob": float(np.mean(seq_logprobs)) if seq_logprobs else None,
                "gb_seq_min_prob": float(np.min(seq_probs)) if seq_probs else None,
            }

            wb_feat: Dict[str, Any] = {
                "sample_uid": uid,
                "dataset": item["dataset"],
                "split": item["split"],
                "wb_probe_seq_len": probe_seq_len,
                "wb_q_tokens": int(q_mask.sum()),
                "wb_opt_tokens": int(o_mask.sum()),
                "wb_hs_l0_norm": float(hs_norms[0]),
                "wb_hs_l9_norm": float(hs_norms[num_layers // 4]),
                "wb_hs_l18_norm": float(hs_norms[num_layers // 2]),
                "wb_hs_l27_norm": float(hs_norms[(3 * num_layers) // 4]),
                "wb_hs_l35_norm": float(hs_norms[num_layers - 1]),
                "wb_hs_l36_norm": float(hs_norms[num_layers]),
                "wb_hs_mean_adj_cosine": float(np.mean(hs_cos_adj)),
                "wb_hs_last_adj_cosine": float(hs_cos_adj[-1]),
                "wb_attn_mean_entropy": float(np.mean(attn_ent)),
                "wb_attn_early_entropy": float(np.mean(attn_ent[:early_end])),
                "wb_attn_mid_entropy": float(np.mean(attn_ent[early_end:mid_end])),
                "wb_attn_last_entropy": float(np.mean(attn_ent[mid_end:])),
                "wb_attn_mean_sink_mass": float(np.mean(attn_sink)),
                "wb_attn_mean_question_mass": float(np.mean(attn_q)),
                "wb_attn_mean_options_mass": float(np.mean(attn_o)),
            }
            mlp_outs_stacked = []
            for l_idx in hooked_mlp_layers:
                g_in = captured_mlp[l_idx]["gated_in"]
                m_out = captured_mlp[l_idx]["mlp_out"]
                mlp_outs_stacked.append(m_out.astype(np.float16))
                wb_feat[f"wb_mlp_l{l_idx}_gated_l2"] = float(np.linalg.norm(g_in))
                wb_feat[f"wb_mlp_l{l_idx}_gated_frac_pos"] = float(np.mean(g_in > 0))
                wb_feat[f"wb_mlp_l{l_idx}_out_l2"] = float(np.linalg.norm(m_out))
                wb_feat[f"wb_mlp_l{l_idx}_out_max_abs"] = float(np.max(np.abs(m_out)))

            struct_feat = {"sample_uid": uid, "dataset": item["dataset"], "split": item["split"]}
            struct_feat.update(compute_structural_features(item, len(unified_prompt), probe_seq_len))

            estimator_confs = {
                "bb_verbal_conf": bb_feat["bb_verbal_conf"],
                "bb_consistency_ref": bb_feat["bb_consistency_ref"],
                "bb_consistency_majority": bb_feat["bb_consistency_majority"],
                "bb_inv_sample_entropy": bb_feat["bb_inv_sample_entropy"],
                "gb_ref_prob": gb_feat["gb_ref_prob"],
                "gb_max_prob": gb_feat["gb_max_prob"],
                "gb_prob_margin": gb_feat["gb_prob_margin"],
                "gb_neg_norm_entropy": gb_feat["gb_neg_norm_entropy"],
                "gb_greedy_ans_tok_prob": gb_feat["gb_greedy_ans_tok_prob"],
            }
            target_rec = {
                "sample_uid": uid,
                "dataset": item["dataset"],
                "split": item["split"],
                "id": item["id"],
                "global_index": global_idx,
                "ref_source": ref_source,
            }
            target_rec.update(
                compute_silent_failure_targets(ref_answer, gold, estimator_confs, thresholds=thresholds)
            )

            t_item1 = time.perf_counter()
            raw_rec = {
                "sample_uid": uid,
                "id": item["id"],
                "dataset": item["dataset"],
                "split": item["split"],
                "global_index": global_idx,
                "ref_answer": ref_answer,
                "ref_source": ref_source,
                "greedy_text": greedy_text,
                "sampled_texts": sampled_texts,
                "sampled_answers": sampled_answers,
                "sampled_confidences": sampled_confs,
                "option_logits": gb["option_logits"],
                "option_probs": gb["option_probs"],
                "token_variant": tok_variant,
                "greedy_new_tokens": greedy_n_toks,
                "stochastic_new_tokens": samp_n_toks,
                "item_wall_seconds": float(t_item1 - t_item0),
            }

            # Store tensors
            tensor_uids.append(uid)
            hs_list.append(hs_last[selected_hs_layers].astype(np.float16))
            mlp_out_list.append(np.stack(mlp_outs_stacked, axis=0))
            attn_ent_list.append(attn_ent.astype(np.float16))
            attn_sink_list.append(attn_sink.astype(np.float16))
            attn_q_list.append(attn_q.astype(np.float16))
            attn_o_list.append(attn_o.astype(np.float16))

            bundle = {
                "sample_uid": uid,
                "global_index": global_idx,
                "blackbox_features": bb_feat,
                "greybox_features": gb_feat,
                "whitebox_features": wb_feat,
                "structural_features": struct_feat,
                "target_record": target_rec,
                "raw_record": raw_rec,
            }
            existing[uid] = bundle
            pending_lines.append(json.dumps(bundle, ensure_ascii=False) + "\\n")

            if len(pending_lines) >= ckpt_every:
                ckpt_f.writelines(pending_lines)
                ckpt_f.flush()
                os.fsync(ckpt_f.fileno())
                pending_lines.clear()

            if len(tensor_uids) % 50 == 0:
                save_shard_tensors_atomic(
                    ckpt_npz,
                    tensor_uids,
                    hs_list,
                    mlp_out_list,
                    attn_ent_list,
                    attn_sink_list,
                    attn_q_list,
                    attn_o_list,
                    selected_hs_layers,
                    hooked_mlp_layers,
                )
                gc.collect()
                torch.cuda.empty_cache()
                print(
                    f"[Shard {args.shard_id}] Progress {len(tensor_uids)}/{len(items)} | "
                    f"elapsed={time.perf_counter() - t_start:.1f}s | "
                    f"peak_vram={torch.cuda.max_memory_allocated(0) / (1024 ** 3):.2f}GB",
                    flush=True,
                )

        if pending_lines:
            ckpt_f.writelines(pending_lines)
            ckpt_f.flush()
            os.fsync(ckpt_f.fileno())
            pending_lines.clear()
    finally:
        ckpt_f.close()

    save_shard_tensors_atomic(
        ckpt_npz,
        tensor_uids,
        hs_list,
        mlp_out_list,
        attn_ent_list,
        attn_sink_list,
        attn_q_list,
        attn_o_list,
        selected_hs_layers,
        hooked_mlp_layers,
    )

    torch.cuda.synchronize()
    t_end = time.perf_counter()
    telemetry = {
        "shard_id": args.shard_id,
        "device_name": torch.cuda.get_device_name(0),
        "items_assigned": len(items),
        "items_completed": len(tensor_uids),
        "quota_guard_triggered": quota_guard_triggered,
        "model_load_seconds": float(t_load1 - t_load0),
        "total_wall_seconds": float(t_end - t_start),
        "total_gen_tokens": int(total_gen_tokens),
        "total_gen_seconds": float(total_gen_seconds),
        "gen_tokens_per_sec": float(total_gen_tokens / total_gen_seconds) if total_gen_seconds > 0 else 0.0,
        "mean_probe_seconds": float(total_probe_seconds / max(1, len(tensor_uids))),
        "vram_after_load_gb": vram_after_load_gb,
        "peak_allocated_vram_gb": float(torch.cuda.max_memory_allocated(0) / (1024 ** 3)),
        "peak_reserved_vram_gb": float(torch.cuda.max_memory_reserved(0) / (1024 ** 3)),
        "nvidia_smi_end": get_nvidia_smi_snapshot(),
    }
    telemetry_path.write_text(json.dumps(telemetry, indent=2), encoding="utf-8")
    print(f"[Shard {args.shard_id}] Finished {len(tensor_uids)}/{len(items)} in {t_end - t_start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

ORCHESTRATOR_CODE_TEMPLATE = '''
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch
import transformers
from huggingface_hub import snapshot_download

DEV_CONFIG = __DEV_CONFIG_JSON__
DEV_SAMPLE = __DEV_SAMPLE_JSON__
WORKER_SOURCE = __WORKER_SOURCE_REPR__

__PARSING_AND_METRICS_CODE__


def compute_binary_auroc(y_true: Sequence[int], scores: Sequence[Optional[float]]) -> Optional[float]:
    pairs = [(int(y), float(s)) for y, s in zip(y_true, scores) if s is not None and not math.isnan(float(s))]
    pos = sum(1 for y, _ in pairs if y == 1)
    neg = sum(1 for y, _ in pairs if y == 0)
    if pos == 0 or neg == 0:
        return None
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


def compute_ece(y_true: Sequence[int], probs: Sequence[Optional[float]], n_bins: int = 10) -> Optional[float]:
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


def main() -> None:
    t0 = time.perf_counter()
    work_dir = Path(".").resolve()
    ckpt_dir = work_dir / "dev_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    worker_path = work_dir / "worker_runner.py"
    worker_path.write_text(WORKER_SOURCE, encoding="utf-8")

    n_gpus = torch.cuda.device_count()
    print(f"Orchestrator starting | GPUs={n_gpus} | torch={torch.__version__} | transformers={transformers.__version__}")
    assert n_gpus >= 1, "At least 1 GPU is required."

    # 1. Pre-download pinned model revision once before launching worker processes
    t_dl0 = time.perf_counter()
    local_model_dir = snapshot_download(
        repo_id=DEV_CONFIG["model_id"],
        revision=DEV_CONFIG["model_revision"],
    )
    t_dl1 = time.perf_counter()
    print(f"Downloaded/verified pinned revision {DEV_CONFIG['model_revision']} in {t_dl1 - t_dl0:.1f}s -> {local_model_dir}")

    # 2. Tag global index & build balanced shards (250 CSQA + 250 ARC per GPU when n_gpus >= 2)
    all_items = DEV_SAMPLE["items"]
    for idx, it in enumerate(all_items):
        it["global_index"] = idx

    n_workers = 2 if n_gpus >= 2 else 1
    shards: List[List[Dict[str, Any]]] = [[] for _ in range(n_workers)]
    by_ds: Dict[str, List[Dict[str, Any]]] = {}
    for it in all_items:
        by_ds.setdefault(it["dataset"], []).append(it)
    for ds_items in by_ds.values():
        for i_item, it in enumerate(ds_items):
            shards[i_item % n_workers].append(it)

    procs = []
    for s_id in range(n_workers):
        shard_json = ckpt_dir / f"shard_{s_id}_items.json"
        shard_json.write_text(json.dumps(shards[s_id], ensure_ascii=False), encoding="utf-8")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(s_id)
        env["TOKENIZERS_PARALLELISM"] = "false"
        cmd = [
            sys.executable,
            str(worker_path),
            "--shard-id",
            str(s_id),
            "--items-json",
            str(shard_json),
            "--local-model-dir",
            local_model_dir,
            "--out-dir",
            str(ckpt_dir),
        ]
        print(f"Launching worker shard {s_id} on GPU {s_id} ({len(shards[s_id])} items)...")
        procs.append((s_id, subprocess.Popen(cmd, env=env)))

    exit_codes = {}
    for s_id, proc in procs:
        exit_codes[s_id] = proc.wait()
        print(f"Worker shard {s_id} exited with code {exit_codes[s_id]}")
    if any(rc != 0 for rc in exit_codes.values()):
        raise RuntimeError(f"Worker failed: {exit_codes}")

    # 3. Merge shards in canonical global_index order with deduplication
    merged_bundles: Dict[str, Dict[str, Any]] = {}
    hs_by_uid: Dict[str, np.ndarray] = {}
    mlp_by_uid: Dict[str, np.ndarray] = {}
    ent_by_uid: Dict[str, np.ndarray] = {}
    sink_by_uid: Dict[str, np.ndarray] = {}
    q_by_uid: Dict[str, np.ndarray] = {}
    o_by_uid: Dict[str, np.ndarray] = {}
    selected_hs_layers = None
    hooked_mlp_layers = None
    shard_telemetry = []

    for s_id in range(n_workers):
        t_path = ckpt_dir / f"telemetry_shard_{s_id}.json"
        if t_path.is_file():
            shard_telemetry.append(json.loads(t_path.read_text(encoding="utf-8")))
        c_path = ckpt_dir / f"checkpoint_shard_{s_id}.jsonl"
        with c_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                uid = obj["sample_uid"]
                if uid not in merged_bundles:
                    merged_bundles[uid] = obj
        npz_path = ckpt_dir / f"tensors_shard_{s_id}.npz"
        npz = np.load(npz_path)
        selected_hs_layers = npz["selected_hs_layers"]
        hooked_mlp_layers = npz["hooked_mlp_layers"]
        for i_u, uid_raw in enumerate(npz["sample_uids"]):
            uid = str(uid_raw)
            if uid not in hs_by_uid:
                hs_by_uid[uid] = npz["hidden_states"][i_u]
                mlp_by_uid[uid] = npz["mlp_outputs"][i_u]
                ent_by_uid[uid] = npz["attn_entropy"][i_u]
                sink_by_uid[uid] = npz["attn_sink_mass"][i_u]
                q_by_uid[uid] = npz["attn_question_mass"][i_u]
                o_by_uid[uid] = npz["attn_options_mass"][i_u]

    ordered = sorted(merged_bundles.values(), key=lambda x: int(x["global_index"]))
    ordered_uids = [b["sample_uid"] for b in ordered]
    assert len(ordered_uids) == len(set(ordered_uids))

    # 4. Build separated dataframes & enforce anti-leakage contract
    df_bb = pd.DataFrame([b["blackbox_features"] for b in ordered])
    df_gb = pd.DataFrame([b["greybox_features"] for b in ordered])
    df_wb = pd.DataFrame([b["whitebox_features"] for b in ordered])
    df_st = pd.DataFrame([b["structural_features"] for b in ordered])
    df_tg = pd.DataFrame([b["target_record"] for b in ordered])

    validate_no_target_leakage(df_bb.columns, "features_blackbox")
    validate_no_target_leakage(df_gb.columns, "features_greybox")
    validate_no_target_leakage(df_wb.columns, "features_whitebox")
    validate_no_target_leakage(df_st.columns, "features_structural")

    df_bb.to_parquet("features_blackbox.parquet", index=False)
    df_bb.to_csv("features_blackbox.csv", index=False)
    df_gb.to_parquet("features_greybox.parquet", index=False)
    df_gb.to_csv("features_greybox.csv", index=False)
    df_wb.to_parquet("features_whitebox.parquet", index=False)
    df_wb.to_csv("features_whitebox.csv", index=False)
    df_st.to_parquet("features_structural.parquet", index=False)
    df_st.to_csv("features_structural.csv", index=False)
    df_tg.to_parquet("targets.parquet", index=False)
    df_tg.to_csv("targets.csv", index=False)

    with open("raw_responses.jsonl", "w", encoding="utf-8") as f:
        for b in ordered:
            f.write(json.dumps(b["raw_record"], ensure_ascii=False) + "\\n")

    np.savez_compressed(
        "whitebox_tensors.npz",
        sample_uids=np.array(ordered_uids),
        selected_hs_layers=selected_hs_layers,
        hooked_mlp_layers=hooked_mlp_layers,
        hidden_states=np.stack([hs_by_uid[u] for u in ordered_uids], axis=0),
        mlp_outputs=np.stack([mlp_by_uid[u] for u in ordered_uids], axis=0),
        attn_entropy=np.stack([ent_by_uid[u] for u in ordered_uids], axis=0),
        attn_sink_mass=np.stack([sink_by_uid[u] for u in ordered_uids], axis=0),
        attn_question_mass=np.stack([q_by_uid[u] for u in ordered_uids], axis=0),
        attn_options_mass=np.stack([o_by_uid[u] for u in ordered_uids], axis=0),
    )

    # 5. Summarize class distributions, data quality, and estimator AUROCs
    def summarize_group(mask: pd.Series) -> Dict[str, Any]:
        sub_tg = df_tg[mask]
        sub_bb = df_bb[mask]
        sub_gb = df_gb[mask]
        if len(sub_tg) == 0:
            return {}
        y_corr = sub_tg["is_correct"].tolist()
        sf_counts = {c: int(sub_tg[c].sum()) for c in sub_tg.columns if c.startswith("sf_")}
        return {
            "count": int(len(sub_tg)),
            "correct_count": int(sub_tg["is_correct"].sum()),
            "error_count": int(sub_tg["is_error"].sum()),
            "accuracy": float(sub_tg["is_correct"].mean()),
            "error_rate": float(sub_tg["is_error"].mean()),
            "bb_answer_parse_rate": float(sub_bb["bb_greedy_parse_ok"].mean()),
            "bb_conf_parse_rate": float(sub_bb["bb_confidence_parse_ok"].mean()),
            "gb_matches_ref_rate": float(sub_gb["gb_matches_ref"].mean()),
            "mean_gb_option_mass_in_vocab": float(sub_gb["gb_option_mass_in_vocab"].mean()),
            "min_gb_option_mass_in_vocab": float(sub_gb["gb_option_mass_in_vocab"].min()),
            "mean_bb_verbal_conf": float(sub_bb["bb_verbal_conf"].dropna().mean()),
            "mean_bb_consistency_ref": float(sub_bb["bb_consistency_ref"].mean()),
            "mean_gb_ref_prob": float(sub_gb["gb_ref_prob"].mean()),
            "mean_gb_prob_margin": float(sub_gb["gb_prob_margin"].mean()),
            "auroc_bb_verbal_conf": compute_binary_auroc(y_corr, sub_bb["bb_verbal_conf"].tolist()),
            "auroc_bb_consistency_ref": compute_binary_auroc(y_corr, sub_bb["bb_consistency_ref"].tolist()),
            "auroc_bb_inv_sample_entropy": compute_binary_auroc(y_corr, sub_bb["bb_inv_sample_entropy"].tolist()),
            "auroc_gb_ref_prob": compute_binary_auroc(y_corr, sub_gb["gb_ref_prob"].tolist()),
            "auroc_gb_prob_margin": compute_binary_auroc(y_corr, sub_gb["gb_prob_margin"].tolist()),
            "auroc_gb_neg_norm_entropy": compute_binary_auroc(y_corr, sub_gb["gb_neg_norm_entropy"].tolist()),
            "auroc_gb_greedy_ans_tok_prob": compute_binary_auroc(y_corr, sub_gb["gb_greedy_ans_tok_prob"].tolist()),
            "ece_bb_verbal_conf": compute_ece(y_corr, sub_bb["bb_verbal_conf"].tolist()),
            "ece_gb_ref_prob": compute_ece(y_corr, sub_gb["gb_ref_prob"].tolist()),
            "silent_failure_counts": sf_counts,
        }

    t1 = time.perf_counter()
    summary = {
        "experiment_name": DEV_CONFIG["experiment_name"],
        "model_id": DEV_CONFIG["model_id"],
        "model_revision": DEV_CONFIG["model_revision"],
        "dtype": "torch.float16",
        "quantization": None,
        "attn_implementation": DEV_CONFIG["attn_implementation"],
        "runtime_versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "items_requested": len(all_items),
        "items_completed": len(ordered_uids),
        "download_seconds": float(t_dl1 - t_dl0),
        "total_wall_seconds": float(t1 - t0),
        "n_gpus_used": n_workers,
        "shard_telemetry": shard_telemetry,
        "anti_leakage_verified": True,
        "overall": summarize_group(pd.Series([True] * len(df_tg))),
        "by_dataset": {
            ds: summarize_group(df_tg["dataset"] == ds) for ds in sorted(df_tg["dataset"].unique().tolist())
        },
    }
    Path("dev_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # Clean up redundant shard checkpoint blobs only when full 1,000-item merge succeeded
    if len(ordered_uids) == len(all_items):
        for p in list(ckpt_dir.glob("checkpoint_shard_*.jsonl")) + list(ckpt_dir.glob("tensors_shard_*.npz")):
            p.unlink(missing_ok=True)

    print(
        "DEV1000_COMPLETE:",
        json.dumps(
            {
                "items_completed": len(ordered_uids),
                "total_wall_seconds": round(t1 - t0, 1),
                "n_gpus_used": n_workers,
                "overall_acc": summary["overall"].get("accuracy"),
                "overall_err": summary["overall"].get("error_count"),
                "gb_matches_ref_rate": summary["overall"].get("gb_matches_ref_rate"),
            },
            indent=2,
        ),
    )


if __name__ == "__main__":
    main()
'''


def build_dev_notebook() -> Path:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    sample = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
    parsing_code = PARSING_MODULE_PATH.read_text(encoding="utf-8")
    clean_parsing = "\n".join(
        ln for ln in parsing_code.splitlines() if ln.strip() != "from __future__ import annotations"
    )

    worker_source = (
        WORKER_SCRIPT_TEMPLATE.replace("__DEV_CONFIG_JSON__", repr(cfg))
        .replace("__PARSING_AND_METRICS_CODE__", clean_parsing)
        .lstrip("\n")
    )
    orch_source = (
        ORCHESTRATOR_CODE_TEMPLATE.replace("__DEV_CONFIG_JSON__", repr(cfg))
        .replace("__DEV_SAMPLE_JSON__", repr(sample))
        .replace("__WORKER_SOURCE_REPR__", repr(worker_source))
        .replace("__PARSING_AND_METRICS_CODE__", clean_parsing)
        .lstrip("\n")
    )

    nb: Dict[str, Any] = {
        "cells": [
            {
                "cell_type": "code",
                "execution_count": None,
                "metadata": {},
                "outputs": [],
                "source": [line + "\n" for line in orch_source.splitlines()],
            }
        ],
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 4,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nb_path = OUT_DIR / "qwen3_4b_dev1000.ipynb"
    nb_path.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")

    meta = {
        "id": "mmnosrati/qwen3-4b-uncertainty-dev1000",
        "title": "Qwen3-4B Uncertainty Dev1000",
        "code_file": "qwen3_4b_dev1000.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "docker_image_pinning_type": "original",
        "docker_image": cfg["pinned_runtime"]["docker_image"],
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (OUT_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return nb_path


if __name__ == "__main__":
    p = build_dev_notebook()
    print(f"Generated {p} and kernel-metadata.json")
