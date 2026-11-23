"""Tokenization and sentence splitting shared by retrieval, grading, and evals."""

from __future__ import annotations

import re
from collections.abc import Iterable

STOPWORDS = {
    "a",
    "an",
    "the",
    "of",
    "to",
    "and",
    "or",
    "for",
    "on",
    "in",
    "is",
    "are",
    "was",
    "were",
    "what",
    "which",
    "who",
    "whom",
    "whose",
    "why",
    "how",
    "when",
    "where",
    "do",
    "does",
    "did",
    "be",
    "been",
    "being",
    "it",
    "this",
    "that",
    "these",
    "those",
    "with",
    "from",
    "by",
    "as",
    "at",
    "into",
    "over",
    "under",
    "about",
    "please",
    "tell",
    "me",
    "any",
    "all",
    "can",
    "you",
    "your",
    "my",
    "our",
    "their",
    "should",
    "would",
    "could",
    "if",
    "then",
    "than",
    "not",
    "no",
    "yes",
    "there",
    "here",
    "also",
    "just",
    "have",
    "has",
    "had",
    "i",
    "we",
}

# Words that show up in almost every question but do not identify a passage.
QUERY_IGNORE = STOPWORDS | {
    "harborview",
    "lumenshield",
    "lumen",
    "alex",
    "morgan",
    "northwind",
    "bank",
    "statement",
    "loan",
    "policy",
    "insurance",
    "document",
    "documents",
    "auto",
    "home",
    "homeowner",
    "homeowners",
    "account",
    "customer",
    "show",
    "find",
    "give",
    "amount",
    "amounts",
    "list",
    "month",
    "period",
    "september",
    "agreement",
    "contract",
    "community",
    "lending",
    "company",
    "according",
    "uploaded",
    "file",
    "files",
    "doc",
    "docs",
    "synthetic",
}

SYNONYMS: dict[str, set[str]] = {
    "money": {"balance"},
    "balance": {"money"},
    "end": {"ending"},
    "ending": {"end"},
    "covered": {"coverage", "cover", "exclud", "exclusion"},
    "cover": {"coverage", "exclud", "exclusion"},
    "coverage": {"cover", "exclud", "exclusion"},
    "excluded": {"cover", "coverage", "exclud", "exclusion"},
    "exclud": {"cover", "coverage", "exclusion"},
    "exclusion": {"exclud", "cover"},
    "fee": {"fees"},
    "fees": {"fee"},
    "charge": {"charged", "charges"},
    "charged": {"charge"},
    "apr": {"percentage"},
    "instruct": {"instruction"},
    "instruction": {"instruct"},
}

_TOKEN = re.compile(r"\d+(?:\.\d+)?|[a-z]+")
# Grouped thousands must be tried before a bare digit run. Otherwise "$1,500"
# stops at the comma, and a space-grouped "$1 500" used to stop at "$1".
_SPACE = set(" \t\u00a0\u202f\u2009")
_MINUS = set("-−–")
_DOLLARS_RE = re.compile(r"\d{1,3}(?:(?:,|[ \u00a0\u202f\u2009])\d{3})+|\d+")


def stem(token: str) -> str:
    """Light suffix trim so 'ending' and 'end' meet without a stemmer dependency."""
    if not token.isalpha():
        return token
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 4 and token.endswith("es"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def normalize_text(text: str) -> str:
    return text.lower().replace(",", "").replace("$", "")


def tokenize(text: str) -> list[str]:
    cleaned = text.lower().replace(",", "")
    tokens: list[str] = []
    for raw in _TOKEN.findall(cleaned):
        if raw in STOPWORDS or len(raw) <= 1:
            continue
        tokens.append(stem(raw) if raw.isalpha() else raw)
    return tokens


def query_tokens(text: str) -> list[str]:
    return [token for token in tokenize(text) if token not in QUERY_IGNORE]


def expand(tokens: list[str]) -> set[str]:
    expanded: set[str] = set()
    for token in tokens:
        expanded.add(token)
        expanded.update(stem(item) if item.isalpha() else item for item in SYNONYMS.get(token, ()))
        expanded.update(SYNONYMS.get(token, ()))
    return expanded


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [part.strip() for part in parts if part.strip()]


def _skip_left(text: str, index: int) -> int:
    while index > 0 and text[index - 1] in _SPACE:
        index -= 1
    return index


def _skip_right(text: str, index: int) -> int:
    while index < len(text) and text[index] in _SPACE:
        index += 1
    return index


def _money_at(text: str, dollar: int) -> tuple[int, int, str] | None:
    """Parse the currency amount that uses the `$` at `dollar`.

    Parentheses and a minus glued to the amount are negative. A minus sitting
    between two amounts (`$12.00 - $5.00`) is not a sign. Thousands may be
    grouped with commas or spaces, and PDF text may put a space after `$`.
    """
    n = len(text)
    cursor = _skip_right(text, dollar + 1)
    inner_minus = False
    if cursor < n and text[cursor] in _MINUS:
        inner_minus = True
        cursor = _skip_right(text, cursor + 1)
    number = _DOLLARS_RE.match(text, cursor)
    if number is None:
        return None
    end = number.end()
    cents = "00"
    if end + 2 < n and text[end] == "." and text[end + 1 : end + 3].isdigit():
        cents = text[end + 1 : end + 3]
        end += 3
    trail_minus = False
    if end < n and text[end] in _MINUS and (end + 1 >= n or text[end + 1] != "$"):
        trail_minus = True
        end += 1

    start = dollar
    lead_minus = False
    left = _skip_left(text, dollar)
    if left > 0 and text[left - 1] in _MINUS:
        before = _skip_left(text, left - 1)
        prev = text[before - 1] if before > 0 else ""
        if not (prev.isdigit() or prev == "."):
            lead_minus = True
            start = left - 1

    wrapped = False
    paren = _skip_left(text, start)
    if paren > 0 and text[paren - 1] == "(":
        close = _skip_right(text, end)
        if close < n and text[close] == ")":
            wrapped = True
            start = paren - 1
            end = close + 1

    digits = re.sub(r"[^\d]", "", number.group(0))
    negative = wrapped or lead_minus or inner_minus or trail_minus
    if negative and not (int(digits) == 0 and cents == "00"):
        amount = f"-{int(digits)}.{cents}"
    else:
        amount = f"{int(digits)}.{cents}"
    return start, end, amount


def find_money(text: str) -> list[tuple[int, int, str]]:
    """Currency spans as `(start, end, signed decimal)`.

    `"$1,500.00"`, `"$1 500.00"`, and `"$ 1,500.00"` are `1500.00`.
    `"($50.00)"`, `"-$50.00"`, `"$-50.00"`, and `"$50.00-"` are `-50.00`.
    """
    found: list[tuple[int, int, str]] = []
    for marker in re.finditer(r"\$", text):
        parsed = _money_at(text, marker.start())
        if parsed is None:
            continue
        start, end, amount = parsed
        if found and start < found[-1][1]:
            continue
        found.append((start, end, amount))
    return found


def extract_money(text: str) -> list[str]:
    """Return currency amounts as signed decimal strings, without group separators."""
    return [amount for _start, _end, amount in find_money(text)]


def contains_fact(text: str, fact: str) -> bool:
    if not fact:
        return True
    return normalize_text(fact) in normalize_text(text)


def corpus_token_set(texts: Iterable[str]) -> set[str]:
    tokens: set[str] = set()
    for text in texts:
        tokens.update(tokenize(text))
    return tokens


def overlap_score(
    query: str,
    text: str,
    corpus_tokens: set[str] | None = None,
) -> float:
    """Share of discriminative query tokens supported by `text`.

    Tokens that never occur in the corpus are dropped first. "Is flood damage
    covered?" can then match "Flood is excluded." even though the documents
    never use the word "damage".
    """
    tokens = query_tokens(query)
    if corpus_tokens is not None:
        present = [token for token in tokens if expand([token]) & corpus_tokens]
        if present:
            tokens = present
    if not tokens:
        return 0.0
    haystack = set(tokenize(text))
    hits = sum(1 for token in tokens if expand([token]) & haystack)
    return hits / len(tokens)
