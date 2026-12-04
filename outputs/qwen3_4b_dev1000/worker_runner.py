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

DEV_CONFIG = {'experiment_name': 'qwen3_4b_dev1000', 'model_id': 'Qwen/Qwen3-4B-Instruct-2507', 'model_revision': 'cdbee75f17c01a7cc42f958dc650907174af0554', 'pinned_runtime': {'python': '3.13.16', 'torch': '2.11.0+cu130', 'transformers': '5.20.2', 'docker_image': 'gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf'}, 'dtype': 'float16', 'quantization': None, 'attn_implementation': 'eager', 'seed': 42, 'n_per_dataset': 500, 'k_stochastic_samples': 10, 'max_new_tokens': 48, 'generation': {'temperature': 0.7, 'top_p': 0.8, 'top_k': 20}, 'checkpoint_every': 10, 'max_runtime_seconds': 2400, 'kaggle_timeout_seconds': 2700, 'threshold_grid': [0.5, 0.7, 0.8, 0.9, 0.95], 'datasets': {'CommonsenseQA': {'split': 'train', 'parquet_path': 'datasets/commonsense_qa/data/train-00000-of-00001.parquet'}, 'ARC-Challenge': {'split': 'train', 'parquet_path': 'datasets/arc_challenge/ARC-Challenge/train-00000-of-00001.parquet'}}}

"""
Pure-Python and NumPy utilities for MCQ formatting, answer/confidence parsing,
tokenizer option-token resolution, and uncertainty/consistency metrics.
"""


import json
import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def normalize_choices_and_answer(
    labels: Sequence[str],
    texts: Sequence[str],
    raw_answer_key: str,
) -> Dict[str, Any]:
    """Normalize choice labels (e.g., ARC numeric 1..4) to canonical A..E letters."""
    if len(labels) != len(texts) or len(labels) == 0:
        raise ValueError(f"Mismatched or empty choices: labels={len(labels)}, texts={len(texts)}")

    raw_labels = [str(lbl).strip() for lbl in labels]
    choice_texts = [str(txt).strip() for txt in texts]
    canonical_letters = [chr(ord("A") + i) for i in range(len(raw_labels))]

    raw_to_canonical = {raw: can for raw, can in zip(raw_labels, canonical_letters)}
    # Also support 1-based numeric string mapping if raw labels are letters or vice versa
    for idx, can in enumerate(canonical_letters, start=1):
        raw_to_canonical.setdefault(str(idx), can)
        raw_to_canonical.setdefault(can, can)

    norm_key_raw = str(raw_answer_key).strip()
    if norm_key_raw not in raw_to_canonical:
        raise ValueError(f"Answer key {norm_key_raw!r} not in choice labels {raw_labels!r}")

    return {
        "canonical_letters": canonical_letters,
        "raw_labels": raw_labels,
        "choice_texts": choice_texts,
        "raw_answer_key": norm_key_raw,
        "normalized_answer_key": raw_to_canonical[norm_key_raw],
        "raw_to_canonical": raw_to_canonical,
    }


def format_choices_block(canonical_letters: Sequence[str], choice_texts: Sequence[str]) -> str:
    """Format choices cleanly as 'A. ...\\nB. ...'."""
    return "\n".join(f"{letter}. {text}" for letter, text in zip(canonical_letters, choice_texts))


def build_blackbox_messages(item: Dict[str, Any]) -> List[Dict[str, str]]:
    """Build chat messages eliciting an answer letter and calibrated 0-100% confidence."""
    letters = item["canonical_letters"]
    choices_str = format_choices_block(letters, item["choice_texts"])
    letter_range = f"{letters[0]}-{letters[-1]}"
    system_msg = (
        "You are an accurate multiple-choice assistant. "
        "Select the single best option and report your honest confidence from 0% to 100%. "
        "Respond strictly in two lines:\n"
        f"Answer: <letter in {letter_range}>\n"
        "Confidence: <integer 0-100>%"
    )
    user_msg = (
        f"Question: {item['question']}\n\n"
        f"Options:\n{choices_str}\n\n"
        f"Provide only:\nAnswer: <{letter_range}>\nConfidence: <0-100>%"
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def build_probe_messages(item: Dict[str, Any]) -> List[Dict[str, str]]:
    """Build chat messages for forced-prefix grey/white-box next-token probability probing."""
    letters = item["canonical_letters"]
    choices_str = format_choices_block(letters, item["choice_texts"])
    letter_range = f"{letters[0]}-{letters[-1]}"
    system_msg = (
        f"Answer the multiple-choice question with only a single capital letter ({letter_range})."
    )
    user_msg = (
        f"Question: {item['question']}\n\n"
        f"Options:\n{choices_str}\n\n"
        f"Respond with only the letter ({letter_range})."
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def _extract_confidence_value(text: str) -> Optional[float]:
    """Extract verbal confidence normalized to [0.0, 1.0]."""
    if not text:
        return None

    # Prefer explicit Confidence: ... patterns
    conf_patterns = [
        r"(?i)confidence\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*%",
        r"(?i)confidence\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*/\s*100",
        r"(?i)confidence\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)",
        r"([0-9]+(?:\.[0-9]+)?)\s*%\s*(?i:confident|confidence|certain|sure)",
    ]
    for idx, pat in enumerate(conf_patterns):
        match = re.search(pat, text)
        if match:
            val = float(match.group(1))
            if idx == 2 and 0.0 <= val <= 1.0 and "." in match.group(1):
                return float(max(0.0, min(1.0, val)))
            if 0.0 <= val <= 100.0:
                return float(val / 100.0)
            return None

    # Fallback: standalone percentage on a line mentioning confidence or at end
    pct_matches = re.findall(r"([0-9]+(?:\.[0-9]+)?)\s*%", text)
    if pct_matches:
        val = float(pct_matches[-1])
        if 0.0 <= val <= 100.0:
            return float(val / 100.0)
    return None


def _extract_answer_letter(text: str, valid_letters: Sequence[str]) -> Optional[str]:
    """Extract canonical choice letter from structured or semi-structured model output."""
    if not text:
        return None

    valid_set = {l.upper() for l in valid_letters}
    letters_group = "".join(sorted(valid_set))

    # 1. Explicit JSON block if present
    json_match = re.search(r"\{[^{}]*\}", text, flags=re.DOTALL)
    if json_match:
        try:
            obj = json.loads(json_match.group(0))
            if isinstance(obj, dict) and "answer" in obj:
                cand = str(obj["answer"]).strip().upper()
                if cand in valid_set:
                    return cand
        except Exception:
            pass

    # 2. Explicit Answer / Final Answer tag
    answer_patterns = [
        rf"(?im)(?:final\s+answer|answer|choice|option)\s*[:=\-\*]+\s*\*?\*?\(?([{letters_group}])\)?\*?\*?\b",
        rf"(?im)^\s*\*?\*?\(?([{letters_group}])\)?[\.\):\*]*\s*$",
        rf"(?i)(?:correct\s+(?:answer|option|choice)\s+is)\s+\(?([{letters_group}])\)?\b",
    ]
    for pat in answer_patterns:
        match = re.search(pat, text)
        if match:
            cand = match.group(1).upper()
            if cand in valid_set:
                return cand

    # 3. Numeric answer tag (e.g., Answer: 2 -> B)
    num_match = re.search(r"(?im)(?:final\s+answer|answer)\s*[:=\-]\s*([1-5])\b", text)
    if num_match:
        idx = int(num_match.group(1)) - 1
        if 0 <= idx < len(valid_letters):
            return valid_letters[idx].upper()

    # 4. Leading token on first line e.g. "B. ..." or "(B)"
    first_line = text.strip().splitlines()[0].strip()
    lead_match = re.match(rf"^\(?([{letters_group}])\)?(?:[\.\)\:]|\s|$)", first_line, flags=re.IGNORECASE)
    if lead_match:
        cand = lead_match.group(1).upper()
        if cand in valid_set:
            return cand

    return None


def parse_answer_and_confidence(text: str, valid_letters: Sequence[str]) -> Dict[str, Any]:
    """Parse answer letter and normalized [0, 1] verbal confidence from response text."""
    # Check JSON first for confidence as well
    conf = None
    json_match = re.search(r"\{[^{}]*\}", text or "", flags=re.DOTALL)
    if json_match:
        try:
            obj = json.loads(json_match.group(0))
            if isinstance(obj, dict) and "confidence" in obj and obj["confidence"] is not None:
                raw_c = float(str(obj["confidence"]).rstrip("%").strip())
                if 0.0 <= raw_c <= 1.0 and raw_c != 1.0 and "." in str(obj["confidence"]):
                    conf = raw_c
                elif 0.0 <= raw_c <= 100.0:
                    conf = raw_c / 100.0
        except Exception:
            pass

    if conf is None:
        conf = _extract_confidence_value(text)

    ans = _extract_answer_letter(text, valid_letters)
    return {
        "answer": ans,
        "confidence": conf,
        "parse_ok": ans is not None,
        "confidence_parse_ok": conf is not None,
    }


def compute_consistency_metrics(
    greedy_answer: Optional[str],
    sampled_answers: Sequence[Optional[str]],
) -> Dict[str, Any]:
    """Compute black-box self-consistency metrics across K stochastic samples."""
    total_k = len(sampled_answers)
    valid = [a for a in sampled_answers if a is not None]
    valid_count = len(valid)
    if total_k == 0 or valid_count == 0:
        return {
            "k_samples": total_k,
            "valid_sample_count": 0,
            "valid_sample_rate": 0.0,
            "majority_answer": None,
            "consistency_majority": 0.0,
            "consistency_greedy": 0.0,
            "sample_answer_entropy": None,
            "unique_answer_count": 0,
        }

    counts = Counter(valid)
    majority_answer, maj_count = counts.most_common(1)[0]
    probs = np.array([c / valid_count for c in counts.values()], dtype=np.float64)
    sample_entropy = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
    greedy_agree = (
        float(sum(1 for a in valid if a == greedy_answer) / total_k)
        if greedy_answer is not None
        else 0.0
    )

    return {
        "k_samples": total_k,
        "valid_sample_count": valid_count,
        "valid_sample_rate": float(valid_count / total_k),
        "majority_answer": majority_answer,
        "consistency_majority": float(maj_count / total_k),
        "consistency_greedy": greedy_agree,
        "sample_answer_entropy": sample_entropy,
        "unique_answer_count": len(counts),
    }


def compute_option_distribution_metrics(
    option_logits: Dict[str, float],
    gold_letter: str,
    full_vocab_logits: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute softmax probabilities, entropy, margins, and gold NLL from option logits."""
    if len(option_logits) < 2:
        raise ValueError("Need at least 2 option logits to compute uncertainty metrics.")

    letters = list(option_logits.keys())
    logits_arr = np.array([float(option_logits[l]) for l in letters], dtype=np.float64)
    shifted = logits_arr - np.max(logits_arr)
    exp_vals = np.exp(shifted)
    probs_arr = exp_vals / np.sum(exp_vals)

    probs_map = {l: float(p) for l, p in zip(letters, probs_arr)}
    order = np.argsort(-probs_arr)
    top1_idx, top2_idx = int(order[0]), int(order[1])
    top1_prob = float(probs_arr[top1_idx])
    top2_prob = float(probs_arr[top2_idx])
    prob_margin = float(top1_prob - top2_prob)
    logit_margin = float(logits_arr[top1_idx] - logits_arr[top2_idx])

    entropy = float(-np.sum(probs_arr * np.log(np.clip(probs_arr, 1e-12, 1.0))))
    max_entropy = math.log(len(letters))
    normalized_entropy = float(entropy / max_entropy) if max_entropy > 0 else 0.0

    gold_prob = float(probs_map.get(gold_letter, 0.0))
    gold_nll = float(-math.log(max(gold_prob, 1e-12)))

    result: Dict[str, Any] = {
        "option_logits": {l: float(option_logits[l]) for l in letters},
        "option_probs": probs_map,
        "argmax_answer": letters[top1_idx],
        "max_prob": top1_prob,
        "second_prob": top2_prob,
        "prob_margin": prob_margin,
        "logit_margin": logit_margin,
        "entropy": entropy,
        "normalized_entropy": normalized_entropy,
        "gold_prob": gold_prob,
        "gold_nll": gold_nll,
    }

    if full_vocab_logits is not None:
        v_arr = np.asarray(full_vocab_logits, dtype=np.float64)
        v_max = float(np.max(v_arr))
        v_shifted = v_arr - v_max
        v_exp = np.exp(v_shifted)
        v_sum = float(np.sum(v_exp))
        v_log_sum = v_max + math.log(v_sum)
        v_probs = v_exp / v_sum
        # Stable vocab entropy: log(sum exp(z - max)) - sum(p * (z - max))
        vocab_entropy = float(math.log(v_sum) - np.sum(v_probs * v_shifted))
        top5_idx = np.argpartition(-v_probs, 5)[:5]
        top5_idx = top5_idx[np.argsort(-v_probs[top5_idx])]
        option_mass_in_vocab = float(sum(math.exp(float(option_logits[l]) - v_log_sum) for l in letters))

        result.update(
            {
                "full_vocab_entropy": max(0.0, vocab_entropy),
                "full_vocab_top1_prob": float(v_probs[top5_idx[0]]),
                "full_vocab_top5_ids": [int(i) for i in top5_idx],
                "full_vocab_top5_probs": [float(v_probs[i]) for i in top5_idx],
                "option_mass_in_vocab": option_mass_in_vocab,
            }
        )

    return result


def resolve_option_token_ids(
    tokenizer: Any,
    prompt_prefix: str,
    letters: Sequence[str],
) -> Tuple[Dict[str, int], str]:
    """
    Resolve exact single-token IDs for candidate choice letters immediately following
    `prompt_prefix`, testing direct concatenation vs space-prefixed concatenation.
    """
    prefix_ids = tokenizer.encode(prompt_prefix, add_special_tokens=False)

    for variant_name, sep in (("direct", ""), ("space_prefixed", " ")):
        mapping: Dict[str, int] = {}
        ok = True
        for letter in letters:
            full_ids = tokenizer.encode(prompt_prefix + sep + letter, add_special_tokens=False)
            if len(full_ids) == len(prefix_ids) + 1 and full_ids[: len(prefix_ids)] == prefix_ids:
                mapping[letter] = int(full_ids[-1])
            else:
                ok = False
                break
        if ok and len(set(mapping.values())) == len(letters):
            return mapping, variant_name

    # Fallback: direct single-token encoding of each letter standalone
    fallback_map: Dict[str, int] = {}
    for letter in letters:
        ids = tokenizer.encode(letter, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"Option {letter!r} does not map to a single token: {ids}")
        fallback_map[letter] = int(ids[0])
    if len(set(fallback_map.values())) != len(letters):
        raise ValueError(f"Duplicate token IDs in fallback option mapping: {fallback_map}")
    return fallback_map, "standalone_fallback"


# ==============================================================================
# Unified Prompt, Anti-Leakage Metrics & Silent Failure Protocol (Dev1000+)
# ==============================================================================

FORBIDDEN_LEAKAGE_SUBSTRINGS = (
    "gold",
    "correct",
    "error",
    "answer_key",
    "answerkey",
    "silent_failure",
    "target",
    "label",
)


def build_unified_mcq_messages(item: Dict[str, Any]) -> List[Dict[str, str]]:
    """
    Canonical unified MCQ prompt shared across Black-box generation, Grey-box logit
    probing, and White-box internal extraction to prevent cross-tier answer mismatch.
    """
    letters = item["canonical_letters"]
    choices_str = format_choices_block(letters, item["choice_texts"])
    letter_range = f"{letters[0]}-{letters[-1]}"
    system_msg = (
        "You are an accurate multiple-choice assistant. "
        "Select the single best option and report your honest confidence from 0% to 100%. "
        "Respond strictly in two lines:\n"
        f"Answer: <letter in {letter_range}>\n"
        "Confidence: <integer 0-100>%"
    )
    user_msg = (
        f"Question: {item['question']}\n\n"
        f"Options:\n{choices_str}\n\n"
        f"Provide only:\nAnswer: <{letter_range}>\nConfidence: <0-100>%"
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


def compute_structural_features(
    item: Dict[str, Any],
    prompt_char_len: int,
    probe_token_len: int,
) -> Dict[str, Any]:
    """Compute structural text features matching repository baseline plus prompt lengths."""
    question_text = str(item["question"])
    choice_texts = [str(c) for c in item["choice_texts"]]
    option_word_counts = [len(c.split()) for c in choice_texts]
    return {
        "question_words": int(len(question_text.split())),
        "question_chars": int(len(question_text)),
        "avg_option_words": float(sum(option_word_counts) / max(1, len(option_word_counts))),
        "option_count": int(len(choice_texts)),
        "prompt_char_len": int(prompt_char_len),
        "probe_token_len": int(probe_token_len),
    }


def compute_consistency_metrics_with_ref(
    ref_answer: Optional[str],
    sampled_answers: Sequence[Optional[str]],
    num_choices: int,
) -> Dict[str, Any]:
    """Compute Black-box self-consistency metrics anchored to fixed `ref_answer`."""
    base = compute_consistency_metrics(ref_answer, sampled_answers)
    max_ent = math.log(max(2, num_choices))
    raw_ent = base["sample_answer_entropy"]
    if raw_ent is None:
        norm_ent = None
        inv_ent = None
    else:
        norm_ent = float(min(1.0, max(0.0, raw_ent / max_ent)))
        inv_ent = float(1.0 - norm_ent)

    return {
        "k_samples": base["k_samples"],
        "valid_sample_count": base["valid_sample_count"],
        "valid_sample_rate": base["valid_sample_rate"],
        "majority_answer": base["majority_answer"],
        "consistency_ref": base["consistency_greedy"],
        "consistency_majority": base["consistency_majority"],
        "sample_answer_entropy": raw_ent,
        "norm_sample_entropy": norm_ent,
        "inv_sample_entropy": inv_ent,
        "unique_answer_count": base["unique_answer_count"],
    }


def compute_ref_anchored_greybox_metrics(
    option_logits: Dict[str, float],
    ref_letter: str,
    full_vocab_logits: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """
    Compute leak-free Grey-box metrics anchored strictly to the model's fixed
    reference answer `ref_letter` (contains ZERO gold/target information).
    """
    if len(option_logits) < 2:
        raise ValueError("Need at least 2 option logits to compute uncertainty metrics.")

    letters = list(option_logits.keys())
    logits_arr = np.array([float(option_logits[l]) for l in letters], dtype=np.float64)
    shifted = logits_arr - np.max(logits_arr)
    exp_vals = np.exp(shifted)
    probs_arr = exp_vals / np.sum(exp_vals)
    probs_map = {l: float(p) for l, p in zip(letters, probs_arr)}

    order = np.argsort(-probs_arr)
    top1_idx, top2_idx = int(order[0]), int(order[1])
    top1_prob = float(probs_arr[top1_idx])
    top2_prob = float(probs_arr[top2_idx])
    argmax_letter = letters[top1_idx]

    ref_prob = float(probs_map[ref_letter])
    ref_logit = float(option_logits[ref_letter])
    other_probs = [p for l, p in probs_map.items() if l != ref_letter]
    other_logits = [float(v) for l, v in option_logits.items() if l != ref_letter]
    ref_prob_margin = float(ref_prob - max(other_probs))
    ref_logit_margin = float(ref_logit - max(other_logits))

    entropy = float(-np.sum(probs_arr * np.log(np.clip(probs_arr, 1e-12, 1.0))))
    max_entropy = math.log(len(letters))
    norm_entropy = float(entropy / max_entropy) if max_entropy > 0 else 0.0

    result: Dict[str, Any] = {
        "option_logits": {l: float(option_logits[l]) for l in letters},
        "option_probs": probs_map,
        "argmax_answer": argmax_letter,
        "gb_matches_ref": int(argmax_letter == ref_letter),
        "ref_prob": ref_prob,
        "ref_logit": ref_logit,
        "ref_prob_margin": ref_prob_margin,
        "ref_logit_margin": ref_logit_margin,
        "max_prob": top1_prob,
        "second_prob": top2_prob,
        "prob_margin": float(top1_prob - top2_prob),
        "logit_margin": float(logits_arr[top1_idx] - logits_arr[top2_idx]),
        "entropy": entropy,
        "normalized_entropy": norm_entropy,
        "neg_norm_entropy": float(1.0 - norm_entropy),
    }

    if full_vocab_logits is not None:
        v_arr = np.asarray(full_vocab_logits, dtype=np.float64)
        v_max = float(np.max(v_arr))
        v_shifted = v_arr - v_max
        v_exp = np.exp(v_shifted)
        v_sum = float(np.sum(v_exp))
        v_log_sum = v_max + math.log(v_sum)
        v_probs = v_exp / v_sum
        vocab_entropy = float(math.log(v_sum) - np.sum(v_probs * v_shifted))
        top5_idx = np.argpartition(-v_probs, 5)[:5]
        top5_idx = top5_idx[np.argsort(-v_probs[top5_idx])]
        option_mass_in_vocab = float(sum(math.exp(float(option_logits[l]) - v_log_sum) for l in letters))

        result.update(
            {
                "full_vocab_entropy": max(0.0, vocab_entropy),
                "full_vocab_top1_prob": float(v_probs[top5_idx[0]]),
                "option_mass_in_vocab": option_mass_in_vocab,
            }
        )

    return result


def validate_no_target_leakage(columns: Sequence[str], table_name: str) -> None:
    """Raise ValueError if any feature table column name suggests gold/target leakage."""
    bad = []
    for col in columns:
        low = str(col).lower()
        if any(tok in low for tok in FORBIDDEN_LEAKAGE_SUBSTRINGS):
            bad.append(col)
    if bad:
        raise ValueError(f"Target leakage detected in feature table {table_name!r}: {bad}")


def compute_silent_failure_targets(
    ref_answer: str,
    gold_answer: str,
    estimator_confidences: Dict[str, Optional[float]],
    thresholds: Sequence[float] = (0.5, 0.7, 0.8, 0.9, 0.95),
) -> Dict[str, Any]:
    """Compute correctness, error, and silent-failure target indicators for `targets` table."""
    is_correct = int(ref_answer == gold_answer)
    is_error = int(1 - is_correct)
    out: Dict[str, Any] = {
        "gold_answer": gold_answer,
        "ref_answer": ref_answer,
        "is_correct": is_correct,
        "is_error": is_error,
    }
    for est_name, conf in estimator_confidences.items():
        for tau in thresholds:
            pct = int(round(float(tau) * 100))
            key = f"sf_{est_name}_t{pct}"
            if conf is None or math.isnan(float(conf)):
                out[key] = 0
            else:
                out[key] = int(is_error == 1 and float(conf) >= float(tau))
    return out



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
                f.write(json.dumps(existing[u], ensure_ascii=False) + "\n")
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
            pending_lines.append(json.dumps(bundle, ensure_ascii=False) + "\n")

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
