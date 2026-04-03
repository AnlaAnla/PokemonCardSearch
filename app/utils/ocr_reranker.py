from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image

CARD_NUM_PATTERN = re.compile(r"(\d{1,4})\s*[/\\_|-]\s*(\d{1,4})")
OCR_CHAR_MAP = str.maketrans({
    "O": "0",
    "Q": "0",
    "D": "0",
    "I": "1",
    "L": "1",
    "|": "1",
    "!": "1",
    "S": "5",
    "B": "8",
})


def rerank_results_with_ocr(
    card_image: np.ndarray,
    results: Sequence[Dict[str, Any]],
    ocr_engine: Any,
    ocr_weight: float = 0.12,
    scan_limit: int = 6,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    reranked_results = [dict(item) for item in results]
    rerank_info: Dict[str, Any] = {
        "enabled": True,
        "applied": False,
        "reason": "",
    }

    if not reranked_results:
        rerank_info["reason"] = "no_results"
        return reranked_results, rerank_info

    if ocr_engine is None:
        rerank_info["reason"] = "ocr_unavailable"
        return reranked_results, rerank_info

    # 只处理前几名里连续出现的同名卡，避免 OCR 误识别影响无关结果。
    group_indices = find_name_streak_group(reranked_results, scan_limit=scan_limit)
    if not group_indices:
        rerank_info["reason"] = "no_name_streak"
        return reranked_results, rerank_info

    ocr_result = extract_card_number_text(card_image, ocr_engine)
    rerank_info["ocr_text"] = ocr_result.get("raw_text", "")
    rerank_info["normalized_text"] = ocr_result.get("normalized_text", "")
    rerank_info["target_name"] = reranked_results[group_indices[0]].get("card_name", "")
    rerank_info["candidate_indices"] = group_indices

    query_text = rerank_info["normalized_text"]
    if not query_text:
        rerank_info["reason"] = ocr_result.get("reason", "invalid_ocr_text")
        return reranked_results, rerank_info

    weight = sanitize_ocr_weight(ocr_weight)
    matched_items = 0
    for index in group_indices:
        item = reranked_results[index]
        # OCR 更像一个细粒度 tie-breaker，只给同名候选做适度加分。
        similarity = compare_card_numbers(query_text, item.get("card_num", ""))
        if similarity < 0.55:
            continue

        boost = round(weight * similarity, 6)
        item["score"] = float(item.get("score", 0.0)) + boost
        item["ocr_similarity"] = round(similarity, 4)
        item["ocr_boost"] = boost
        matched_items += 1

    if matched_items == 0:
        rerank_info["reason"] = "no_card_num_match"
        return reranked_results, rerank_info

    reranked_results.sort(key=lambda row: float(row.get("score", 0.0)), reverse=True)
    rerank_info["applied"] = True
    rerank_info["reason"] = "reranked"
    rerank_info["matched_items"] = matched_items
    rerank_info["weight"] = weight
    return reranked_results, rerank_info


def find_name_streak_group(
    results: Sequence[Dict[str, Any]],
    scan_limit: int = 6,
    min_group_size: int = 2,
) -> List[int]:
    upper_bound = min(len(results), max(scan_limit, min_group_size))
    best_group: List[int] = []
    index = 0

    while index < upper_bound:
        current_name = normalize_name(results[index].get("card_name", ""))
        streak_end = index + 1
        while streak_end < upper_bound:
            next_name = normalize_name(results[streak_end].get("card_name", ""))
            if not current_name or next_name != current_name:
                break
            streak_end += 1

        streak = list(range(index, streak_end))
        if len(streak) >= min_group_size and len(streak) > len(best_group):
            best_group = streak

        index = streak_end

    return best_group


def extract_card_number_text(card_image: np.ndarray, ocr_engine: Any) -> Dict[str, Any]:
    # 只截左下角编号区域，并对多种预处理版本分别尝试 OCR。
    crop = crop_bottom_left(card_image)
    if crop.size == 0:
        return {"raw_text": "", "normalized_text": "", "reason": "empty_crop"}

    candidates: List[Tuple[float, str, str]] = []
    for _variant_name, variant, quality_bonus in build_ocr_variants(crop):
        texts = run_ocr(ocr_engine, variant)
        if not texts:
            continue

        merged_text = " ".join(text for text, _score in texts if text).strip()
        for raw_text, confidence in collect_candidate_texts(texts, merged_text):
            normalized_text = normalize_card_number_text(raw_text)
            if not normalized_text:
                continue

            quality = quality_bonus + confidence + format_bonus(normalized_text)
            candidates.append((quality, raw_text, normalized_text))

    if not candidates:
        return {"raw_text": "", "normalized_text": "", "reason": "no_valid_ocr_text"}

    best_quality, raw_text, normalized_text = max(candidates, key=lambda item: item[0])
    return {
        "raw_text": raw_text,
        "normalized_text": normalized_text,
        "quality": round(best_quality, 4),
        "reason": "ok",
    }


def crop_bottom_left(card_image: np.ndarray, width_ratio: float = 0.5, height_ratio: float = 0.2) -> np.ndarray:
    if card_image is None or card_image.size == 0:
        return np.zeros((0, 0, 3), dtype=np.uint8)

    height, width = card_image.shape[:2]
    crop_width = max(1, int(width * width_ratio))
    crop_height = max(1, int(height * height_ratio))
    x1 = 0
    y1 = max(0, height - crop_height)
    x2 = min(width, crop_width)
    y2 = height
    return card_image[y1:y2, x1:x2].copy()


def build_ocr_variants(crop: np.ndarray) -> List[Tuple[str, Any, float]]:
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    upscale = cv2.resize(gray, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
    blur = cv2.GaussianBlur(upscale, (3, 3), 0)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(blur)
    _, otsu = cv2.threshold(clahe, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    adaptive = cv2.adaptiveThreshold(
        clahe,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        7,
    )

    # 先尽量贴近测试脚本的原始裁图 OCR，再逐步尝试增强版本。
    return [
        ("raw_pil", Image.fromarray(crop), 0.24),
        ("raw_rgb", crop, 0.22),
        ("rgb_upscaled", cv2.cvtColor(cv2.resize(crop, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC), cv2.COLOR_RGB2BGR), 0.10),
        ("gray_clahe", clahe, 0.14),
        ("otsu", otsu, 0.18),
        ("adaptive", adaptive, 0.16),
    ]


def run_ocr(ocr_engine: Any, image: Any) -> List[Tuple[str, float]]:
    # Reuse the shared RapidOCR instance in its default mode only.
    # The extra rec-only call can poison the instance state across requests.
    try:
        result = ocr_engine(image)
    except Exception:
        return []

    outputs = parse_ocr_output(result)

    deduplicated: Dict[str, float] = {}
    for text, score in outputs:
        normalized = text.strip()
        if not normalized:
            continue
        deduplicated[normalized] = max(score, deduplicated.get(normalized, 0.0))
    return [(text, score) for text, score in deduplicated.items()]


def parse_ocr_output(result: Any) -> List[Tuple[str, float]]:
    if result is None:
        return []

    if hasattr(result, "txts"):
        txts = list(getattr(result, "txts", []) or [])
        scores = list(getattr(result, "scores", []) or [])
        parsed = []
        for index, text in enumerate(txts):
            if isinstance(text, (list, tuple)):
                if len(text) >= 2:
                    text = text[1]
                elif len(text) == 1:
                    text = text[0]
            score = scores[index] if index < len(scores) else 0.0
            parsed.append((str(text), float(score or 0.0)))
        return parsed

    if isinstance(result, tuple):
        parsed: List[Tuple[str, float]] = []
        for item in result:
            parsed.extend(parse_ocr_output(item))
        return parsed

    if isinstance(result, list):
        parsed = []
        for item in result:
            if isinstance(item, (list, tuple)) and len(item) >= 2 and isinstance(item[0], str):
                parsed.append((item[0], float(item[1] or 0.0)))
            elif isinstance(item, str):
                parsed.append((item, 0.0))
            else:
                parsed.extend(parse_ocr_output(item))
        return parsed

    if isinstance(result, str):
        return [(result, 0.0)]

    return []


def collect_candidate_texts(
    texts: Iterable[Tuple[str, float]],
    merged_text: str,
) -> List[Tuple[str, float]]:
    candidates = list(texts)
    if merged_text:
        merged_score = sum(score for _text, score in candidates) / max(len(candidates), 1)
        candidates.append((merged_text, merged_score))
    return candidates


def normalize_card_number_text(text: str) -> str:
    if not text:
        return ""

    # 先做常见 OCR 混淆字符纠正，再把各种分隔符统一成可比较格式。
    cleaned = text.upper().translate(OCR_CHAR_MAP)
    cleaned = re.sub(r"\s+", "", cleaned)
    matches = CARD_NUM_PATTERN.findall(cleaned)
    if matches:
        left, right = matches[0]
        return f"{left}/{right}"

    digits = re.findall(r"\d+", cleaned)
    if len(digits) >= 2:
        return f"{digits[0]}/{digits[1]}"

    return ""


def compare_card_numbers(query_text: str, candidate_text: str) -> float:
    query = normalize_card_number_text(query_text)
    candidate = normalize_card_number_text(candidate_text)
    if not query or not candidate:
        return 0.0

    query_left, query_right = query.split("/", 1)
    candidate_left, candidate_right = candidate.split("/", 1)
    compact_query = f"{query_left}{query_right}"
    compact_candidate = f"{candidate_left}{candidate_right}"
    trimmed_query_left = trim_leading_zeros(query_left)
    trimmed_query_right = trim_leading_zeros(query_right)
    trimmed_candidate_left = trim_leading_zeros(candidate_left)
    trimmed_candidate_right = trim_leading_zeros(candidate_right)
    trimmed_compact_query = f"{trimmed_query_left}{trimmed_query_right}"
    trimmed_compact_candidate = f"{trimmed_candidate_left}{trimmed_candidate_right}"

    # 优先处理完全一致或仅前导零不同的情况。
    if (
        trimmed_query_left == trimmed_candidate_left
        and trimmed_query_right == trimmed_candidate_right
    ):
        return 1.0

    if compact_query == compact_candidate or trimmed_compact_query == trimmed_compact_candidate:
        return 0.96

    left_ratio = max(
        SequenceMatcher(None, query_left, candidate_left).ratio(),
        SequenceMatcher(None, trimmed_query_left, trimmed_candidate_left).ratio(),
    )
    right_ratio = max(
        SequenceMatcher(None, query_right, candidate_right).ratio(),
        SequenceMatcher(None, trimmed_query_right, trimmed_candidate_right).ratio(),
    )
    compact_ratio = max(
        SequenceMatcher(None, compact_query, compact_candidate).ratio(),
        SequenceMatcher(None, trimmed_compact_query, trimmed_compact_candidate).ratio(),
    )

    # 左半段通常是卡号主体，右半段多为总卡数；两边命中时权重不同。
    if trimmed_query_left == trimmed_candidate_left:
        return max(0.82, 0.65 * left_ratio + 0.20 * right_ratio + 0.15 * compact_ratio)

    if trimmed_query_right == trimmed_candidate_right:
        return max(0.72, 0.25 * left_ratio + 0.55 * right_ratio + 0.20 * compact_ratio)

    return 0.20 * left_ratio + 0.20 * right_ratio + 0.60 * compact_ratio


def format_bonus(card_num: str) -> float:
    left, right = card_num.split("/", 1)
    if len(left) >= 2 and len(right) >= 2:
        return 0.12
    return 0.04


def normalize_name(name: str) -> str:
    return re.sub(r"\s+", "", str(name or "")).lower()


def sanitize_ocr_weight(weight: float) -> float:
    try:
        value = float(weight)
    except (TypeError, ValueError):
        value = 0.12
    return max(0.0, min(value, 0.35))


def trim_leading_zeros(value: str) -> str:
    stripped = value.lstrip("0")
    return stripped or "0"
