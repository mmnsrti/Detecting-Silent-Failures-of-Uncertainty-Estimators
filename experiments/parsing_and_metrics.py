"""
Pure-Python and NumPy utilities for MCQ formatting, answer/confidence parsing,
tokenizer option-token resolution, and uncertainty/consistency metrics.
"""

from __future__ import annotations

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

