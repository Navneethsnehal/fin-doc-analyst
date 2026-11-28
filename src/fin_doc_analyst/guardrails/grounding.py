"""Check that an answer is supported by retrieved text or a recorded tool result."""

from __future__ import annotations

import json
import re

from fin_doc_analyst.textutil import find_money, stem, tokenize

# Template words the agent may add around verbatim excerpts and tool totals.
# Stored stemmed so "calculated" (stem "calculat") is ignored consistently.
_TEMPLATE_WORDS = {
    "calculated",
    "computed",
    "using",
    "result",
    "review",
    "following",
    "source",
    "page",
    "section",
    "clause",
    "severity",
    "high",
    "medium",
    "low",
    "tool",
    "sum",
    "equals",
    "stated",
    "inputs",
}
TEMPLATE_TOKENS = {stem(word) for word in _TEMPLATE_WORDS}

_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_CENTS = re.compile(r"(?<![\d.])-?\d+\.\d{2}(?!\d)")
_CITATION_LINE = re.compile(r"(?im)^source:.*$")


def _currency_forms(text: str) -> set[str]:
    """Signed currency amounts.

    `($50.00)` and `-$50.00` are `-50.00`. A bare `-50.00` in tool JSON is kept.
    The digits inside a currency span are not also recorded without their sign,
    so a positive `$50.00` does not count as support for a reversal.
    """
    # Drop thousands separators only. A comma between amounts ("-$50.00, -$12.50")
    # has to stay, or the second minus is read as a range and the sign is lost.
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", text)
    covered = [False] * len(cleaned)
    forms: set[str] = set()
    for start, end, amount in find_money(cleaned):
        forms.add(amount)
        for index in range(max(0, start), min(end, len(cleaned))):
            covered[index] = True
    for match in _CENTS.finditer(cleaned):
        if any(covered[index] for index in range(match.start(), match.end())):
            continue
        forms.add(match.group(0))
    return forms


def _signed_amounts_supported(
    answer: str,
    contexts: list[str],
    tool_results: list[dict[str, object]] | None,
) -> bool:
    needed = _currency_forms(answer)
    if not needed:
        return True
    available: set[str] = set()
    for text in contexts:
        available.update(_currency_forms(text))
    available.update(_currency_forms(json.dumps(tool_results or [], default=str)))
    return needed <= available


def answer_body(answer: str) -> str:
    return _CITATION_LINE.sub("", answer).strip()


def _number_forms(text: str) -> set[str]:
    return set(_NUMBER.findall(text.lower().replace(",", "")))


def grounding_score(
    answer: str,
    contexts: list[str],
    tool_results: list[dict[str, object]] | None = None,
) -> float:
    body = answer_body(answer)
    if not _signed_amounts_supported(body, contexts, tool_results):
        return 0.0
    tokens = [token for token in tokenize(body) if token not in TEMPLATE_TOKENS]
    if not tokens:
        return 1.0
    context_blob = " ".join(contexts)
    tool_blob = json.dumps(tool_results or [], default=str)
    supported_tokens = set(tokenize(context_blob)) | set(tokenize(tool_blob))
    context_numbers = _number_forms(context_blob) | _number_forms(tool_blob)
    supported = 0
    for token in tokens:
        if token in supported_tokens or token in context_numbers:
            supported += 1
    return supported / len(tokens)


def numbers_supported(
    answer: str,
    contexts: list[str],
    tool_results: list[dict[str, object]] | None = None,
) -> bool:
    body = answer_body(answer)
    if not _signed_amounts_supported(body, contexts, tool_results):
        return False
    needed = _number_forms(body)
    if not needed:
        return True
    available = _number_forms(" ".join(contexts)) | _number_forms(
        json.dumps(tool_results or [], default=str)
    )
    return needed <= available


def is_grounded(
    answer: str,
    contexts: list[str],
    tool_results: list[dict[str, object]] | None = None,
    min_score: float = 0.72,
) -> bool:
    if not answer_body(answer):
        return False
    if not numbers_supported(answer, contexts, tool_results):
        return False
    return grounding_score(answer, contexts, tool_results) >= min_score
