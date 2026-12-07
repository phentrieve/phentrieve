"""Fast character n-gram lexical rescoring and alias normalization.

Provides lightweight stdlib-only Unicode/case alias normalization and
word-boundary character 3-5 n-gram cosine rescoring over dense top-K
candidates without maintaining an in-memory corpus matrix.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

_WHITESPACE_RE = re.compile(r"\s+")


def _is_edge_trim_char(char: str) -> bool:
    """Return True if char is whitespace or Unicode punctuation."""
    return char.isspace() or unicodedata.category(char).startswith("P")


def normalize_alias_text(text: str) -> str:
    """Normalize text for case- and Unicode-invariant alias matching.

    Applies NFKC normalization, Unicode casefolding, internal whitespace
    collapsing, and leading/trailing whitespace and punctuation stripping.
    """
    if not text:
        return ""
    normalized = _WHITESPACE_RE.sub(" ", unicodedata.normalize("NFKC", text).casefold())
    start = 0
    end = len(normalized)
    while start < end and _is_edge_trim_char(normalized[start]):
        start += 1
    while end > start and _is_edge_trim_char(normalized[end - 1]):
        end -= 1
    return normalized[start:end]


def char_ngram_counts(
    text: str,
    n_min: int = 3,
    n_max: int = 5,
) -> Counter[str]:
    """Extract padded word-boundary character n-gram counts (char_wb style)."""
    if n_min < 1 or n_max < n_min:
        raise ValueError(
            f"Invalid n-gram range: n_min={n_min}, n_max={n_max} (require 1 <= n_min <= n_max)"
        )
    normalized = normalize_alias_text(text)
    if not normalized:
        return Counter()

    counts: Counter[str] = Counter()
    for word in normalized.split():
        padded = f" {word} "
        length = len(padded)
        upper = min(n_max, length)
        for n in range(n_min, upper + 1):
            for i in range(length - n + 1):
                counts[padded[i : i + n]] += 1
    return counts


def char_ngram_norm(
    ngrams: Mapping[str, int],
    idf: Mapping[str, float] | None = None,
) -> float:
    """Compute L2 norm of an n-gram count mapping with optional IDF weights."""
    if not ngrams:
        return 0.0
    if idf is None:
        return math.sqrt(sum(v * v for v in ngrams.values()))
    return math.sqrt(sum((v * idf.get(ng, 1.0)) ** 2 for ng, v in ngrams.items()))


def char_ngram_cosine(
    query_ngrams: Counter[str],
    query_norm: float,
    candidate_text: str,
    *,
    n_min: int = 3,
    n_max: int = 5,
    idf: Mapping[str, float] | None = None,
) -> float:
    """Compute L2-normalized char_wb n-gram cosine similarity in [0.0, 1.0]."""
    if query_norm <= 0.0 or not query_ngrams or not candidate_text:
        return 0.0

    cand_ngrams = char_ngram_counts(candidate_text, n_min=n_min, n_max=n_max)
    if not cand_ngrams:
        return 0.0

    smaller, larger = (
        (query_ngrams, cand_ngrams)
        if len(query_ngrams) <= len(cand_ngrams)
        else (cand_ngrams, query_ngrams)
    )

    dot: float
    if idf is None:
        dot = float(
            sum(val * larger[ng] for ng, val in smaller.items() if ng in larger)
        )
        if dot <= 0.0:
            return 0.0
        cand_norm = math.sqrt(sum(v * v for v in cand_ngrams.values()))
    else:
        dot = 0.0
        for ng, val in smaller.items():
            other = larger.get(ng)
            if other is not None:
                weight = idf.get(ng, 1.0)
                dot += (val * weight) * (other * weight)
        if dot <= 0.0:
            return 0.0
        cand_norm = char_ngram_norm(cand_ngrams, idf=idf)

    if cand_norm <= 0.0:
        return 0.0
    score = dot / (query_norm * cand_norm)
    return min(1.0, max(0.0, score))


def rescore_candidates_with_char_ngrams(
    query: str,
    candidates: list[dict[str, Any]],
    *,
    alpha: float = 0.05,
    preserve_dense_score: bool = True,
    extra_aliases_by_hpo: Mapping[str, Sequence[str]] | None = None,
    idf: Mapping[str, float] | None = None,
    n_min: int = 3,
    n_max: int = 5,
) -> list[dict[str, Any]]:
    """Rescore dense candidates by blending dense similarity with char n-gram cosine.

    When ``preserve_dense_score`` is True (default), each returned candidate keeps
    its original ``similarity`` value intact so downstream similarity thresholds do
    not drift, while recording ``lexical_score`` and ``blend_score`` on shallow
    copies without mutating the input list or dicts.
    """
    if not math.isfinite(alpha) or alpha < 0.0 or alpha > 1.0:
        raise ValueError(f"alpha must be finite and in [0.0, 1.0], got {alpha!r}")

    if alpha == 0.0 or not candidates or not query.strip():
        return candidates

    query_ngrams = char_ngram_counts(query, n_min=n_min, n_max=n_max)
    query_norm = char_ngram_norm(query_ngrams, idf=idf)
    if query_norm <= 0.0:
        return candidates

    one_minus_alpha = 1.0 - alpha
    scored: list[tuple[float, float, str, dict[str, Any]]] = []

    for candidate in candidates:
        hpo_id = str(candidate.get("hpo_id", ""))
        dense_sim = float(candidate.get("similarity", 0.0))

        best_char_sim = 0.0
        seen_texts: set[str] = set()
        candidate_texts: list[Any] = [
            candidate.get("label"),
            candidate.get("matched_text"),
        ]
        if extra_aliases_by_hpo is not None:
            candidate_texts.extend(extra_aliases_by_hpo.get(hpo_id, ()))

        for raw_text in candidate_texts:
            if not isinstance(raw_text, str) or not raw_text or raw_text in seen_texts:
                continue
            seen_texts.add(raw_text)
            sim = char_ngram_cosine(
                query_ngrams,
                query_norm,
                raw_text,
                n_min=n_min,
                n_max=n_max,
                idf=idf,
            )
            if sim > best_char_sim:
                best_char_sim = sim

        blend_score = one_minus_alpha * dense_sim + alpha * best_char_sim
        updated = dict(candidate)
        updated["lexical_score"] = best_char_sim
        updated["blend_score"] = blend_score
        if not preserve_dense_score:
            updated["similarity"] = blend_score

        scored.append((blend_score, dense_sim, hpo_id, updated))

    scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    return [item[3] for item in scored]
