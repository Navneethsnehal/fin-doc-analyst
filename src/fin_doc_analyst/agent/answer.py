"""Extractive answers for the offline provider, and tool planning for both providers."""

from __future__ import annotations

import re
from decimal import Decimal

from fin_doc_analyst.agent.tools import amortized_payment, sum_currency
from fin_doc_analyst.schemas import Citation
from fin_doc_analyst.textutil import (
    extract_money,
    find_money,
    overlap_score,
    query_tokens,
    sentences,
)

_DATE = re.compile(r"\b\d{2}/\d{2}/\d{4}\b")
_PRINCIPAL = re.compile(r"Principal amount:\s*\$([0-9,]+\.\d{2})", re.I)
_APR = re.compile(r"APR is\s*([0-9]+(?:\.[0-9]+)?)%", re.I)
_TERM = re.compile(r"Term:\s*(\d+)\s+months", re.I)


def format_sources(citations: list[Citation]) -> str:
    lines: list[str] = []
    seen: set[tuple[str, int, str]] = set()
    for citation in citations:
        key = (citation.doc_name, citation.page, citation.section)
        if key in seen:
            continue
        seen.add(key)
        lines.append(
            f"Source: {citation.doc_name}, page {citation.page}, section {citation.section}."
        )
    return "\n".join(lines)


def citations_for(chunks: list[dict[str, object]]) -> list[Citation]:
    citations: list[Citation] = []
    seen: set[str] = set()
    for chunk in chunks:
        chunk_id = str(chunk["chunk_id"])
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        text = str(chunk["text"]).strip().replace("\n", " ")
        citations.append(
            Citation(
                chunk_id=chunk_id,
                doc_id=str(chunk["doc_id"]),
                doc_name=str(chunk["doc_name"]),
                page=int(chunk["page"]),
                section=str(chunk["section"]),
                excerpt=text[:240],
            )
        )
    return citations


def extractive_answer(
    question: str,
    chunks: list[dict[str, object]],
    corpus_tokens: set[str] | None = None,
    min_score: float = 0.75,
) -> tuple[str, list[Citation], bool]:
    """Copy supporting sentences. Refuse when no sentence covers the question."""
    from fin_doc_analyst.agent.state import NOT_FOUND

    ranked: list[tuple[float, str, dict[str, object]]] = []
    for chunk in chunks:
        for sentence in sentences(str(chunk["text"])):
            score = overlap_score(question, sentence, corpus_tokens=corpus_tokens)
            if score > 0:
                ranked.append((score, sentence, chunk))
    ranked.sort(key=lambda item: item[0], reverse=True)
    if not ranked or ranked[0][0] < min_score:
        return NOT_FOUND, [], True
    chosen_sentences: list[str] = []
    chosen_chunks: list[dict[str, object]] = []
    seen: set[str] = set()
    for score, sentence, chunk in ranked:
        if score < min_score or sentence in seen:
            continue
        seen.add(sentence)
        chosen_sentences.append(sentence)
        chosen_chunks.append(chunk)
        if len(chosen_sentences) == 3:
            break
    citations = citations_for(chosen_chunks)
    body = " ".join(chosen_sentences)
    sources = format_sources(citations)
    answer = f"{body}\n{sources}" if sources else body
    return answer, citations, False


def plan_tools(question: str, chunks: list[dict[str, object]]) -> list[dict[str, object]]:
    """Choose a tool from the question and the figures actually present in chunks."""
    text = question.lower()
    blob = "\n".join(str(chunk["text"]) for chunk in chunks)
    if "monthly payment" in text:
        principal = _PRINCIPAL.search(blob)
        apr = _APR.search(blob)
        term = _TERM.search(blob)
        if principal and apr and term:
            # Decimal division. float(6.125) / 100 rounds to 0.0612 and the payment is off by cents.
            rate = Decimal(apr.group(1)) / Decimal(100)
            try:
                output = amortized_payment(
                    principal.group(1).replace(",", ""),
                    format(rate, "f"),
                    int(term.group(1)),
                )
            except (ValueError, ArithmeticError):
                return []
            return [
                {
                    "name": "amortized_payment",
                    "arguments": {
                        "principal": output["principal"],
                        "annual_rate": output["annual_rate"],
                        "months": output["months"],
                    },
                    "output": output,
                }
            ]
    # Keep this list aligned with classify_question. "how much altogether"
    # is a compute route; omitting it here used to refuse a sum the router asked for.
    if any(
        phrase in text
        for phrase in ("calculate", "compute", "total of", "sum of", "how much altogether")
    ):
        amounts = _amounts_for_total(question, chunks)
        if len(amounts) >= 2:
            output = sum_currency(amounts)
            return [
                {
                    "name": "sum_currency",
                    "arguments": {"amounts": output["amounts"]},
                    "output": output,
                }
            ]
    return []


# A bare "total of the fees" is not a list of line names. Those questions still
# sum every posted fee. A name with its own words ("overdraft fee", "ATM
# withdrawal") has to match that line and only that line.
_GENERIC_AMOUNT_WORDS = (
    "fee",
    "fees",
    "deposit",
    "deposits",
    "withdrawal",
    "withdrawals",
    "charge",
    "charges",
    "charged",
    "amount",
    "amounts",
    "payment",
    "payments",
    "transaction",
    "transactions",
)
_GENERIC_AMOUNT_TOKENS = {
    token for phrase in _GENERIC_AMOUNT_WORDS for token in query_tokens(phrase)
}
_TOTAL_OF = re.compile(
    r"\b(?:(?:total|sum)\s+of|how much altogether(?:\s+(?:are|is))?)\s+(.+)$",
    re.I,
)
_TRAILING_SCOPE = re.compile(
    r"\s+\b(?:on|in|from|for)\s+the\s+"
    r"(?:bank|loan|policy|statement|agreement|document|documents)\b.*$",
    re.I,
)
_ITEM_SPLIT = re.compile(r"\s*(?:,|&|\band\b)\s*", re.I)
_LEADING_ARTICLE = re.compile(r"^(?:the|a|an)\s+", re.I)


def _amounts_for_total(question: str, chunks: list[dict[str, object]]) -> list[str]:
    return [amount for _sentence, amount in _sum_lines(question, chunks)]


def _sum_lines(question: str, chunks: list[dict[str, object]]) -> list[tuple[str, str]]:
    """(sentence, amount) pairs that belong in the sum.

    A named line matches only a label with those words, so a longer similar
    name is a different line. Every posted line with that label is included.
    A descriptive clause is used only when no posting of that name is present.
    If any requested name is missing, the whole sum is dropped. A question
    that does not name lines sums one category (fees, deposits, withdrawals,
    or payments) and refuses when it names none.
    """
    phrases = _named_sum_phrases(question)
    if phrases:
        return _lines_for_phrases(phrases, chunks)
    return _lines_for_keyword(question, chunks)


def _named_sum_phrases(question: str) -> list[str]:
    cleaned = question.strip().rstrip(".?!")
    match = _TOTAL_OF.search(cleaned)
    if not match:
        return []
    body = _TRAILING_SCOPE.sub("", match.group(1).strip())
    phrases: list[str] = []
    for part in _ITEM_SPLIT.split(body):
        phrase = _LEADING_ARTICLE.sub("", part.strip(" ."))
        if phrase:
            phrases.append(phrase)
    if not phrases:
        return []
    for phrase in phrases:
        tokens = query_tokens(phrase)
        if not tokens or not any(token not in _GENERIC_AMOUNT_TOKENS for token in tokens):
            return []
    return phrases


_ASIDE = re.compile(r"\([^)]*\)|\[[^\]]*\]")


def _label_tokens(text: str) -> list[str]:
    """Content words of a line label, in order.

    Dates and amounts are dropped. A parenthetical memo such as "(NSF)" is
    not part of the line name, so "Overdraft fee (NSF)" is still "overdraft fee".
    """
    return [token for token in query_tokens(_ASIDE.sub(" ", text)) if token.isalpha()]


def _amount_for_label(sentence: str, phrase: str) -> str | None:
    """Amount whose preceding words are exactly this line name.

    "overdraft fee" matches "Overdraft fee $35.00" and "An overdraft fee of
    $35.00 ...". It does not match "Overdraft protection fee $15.00": that
    label has an extra word, so it is a different line.
    """
    wanted = _label_tokens(phrase)
    if not wanted:
        return None
    previous = 0
    for start, end, amount in find_money(sentence):
        if _label_tokens(sentence[previous:start]) == wanted:
            return amount
        previous = end
    return None


def _is_posted_line(sentence: str, phrase: str) -> bool:
    """True when the sentence is a posting rather than a fee schedule.

    A date marks a posting. So does a line that is only the name and the
    amount. A clause keeps explaining after the figure.
    """
    if _DATE.search(sentence):
        return True
    wanted = _label_tokens(phrase)
    previous = 0
    for start, end, _amount in find_money(sentence):
        if _label_tokens(sentence[previous:start]) == wanted:
            return not _label_tokens(sentence[end:])
        previous = end
    return False


def _lines_for_phrases(
    phrases: list[str], chunks: list[dict[str, object]]
) -> list[tuple[str, str]]:
    catalog: list[str] = []
    seen: set[str] = set()
    for chunk in chunks:
        for sentence in sentences(str(chunk["text"])):
            if sentence in seen or re.search(r"\btotal\b", sentence, re.I):
                continue
            if not extract_money(sentence):
                continue
            seen.add(sentence)
            catalog.append(sentence)
    catalog = _drop_truncated_copies(catalog)
    chosen: list[tuple[str, str]] = []
    used: set[str] = set()
    for phrase in phrases:
        hits: list[tuple[str, str]] = []
        for sentence in catalog:
            if sentence in used:
                continue
            amount = _amount_for_label(sentence, phrase)
            if amount is None:
                continue
            hits.append((sentence, amount))
        if not hits:
            return []
        # Postings are the figures that hit the account. A clause that restates
        # the same name is the fallback, not a second hit. Every posting with
        # this label counts: two payroll deposits are both added.
        posted = [hit for hit in hits if _is_posted_line(hit[0], phrase)]
        for sentence, amount in posted or hits:
            used.add(sentence)
            chosen.append((sentence, amount))
    return chosen


def _amount_near_phrase(sentence: str, phrase: str) -> str | None:
    """The figure that belongs to this category line.

    Fee clauses often mention a second number, the balance that triggers the
    fee. The amount next to the category word is the one that goes into the total.
    """
    found = find_money(sentence)
    if not found:
        return None
    if len(found) == 1:
        return found[0][2]
    anchors = query_tokens(phrase)
    anchor = anchors[-1] if anchors else ""
    origin = sentence.lower().rfind(anchor) if anchor else 0
    if origin < 0:
        origin = 0
    _start, _end, amount = min(found, key=lambda hit: (abs(hit[0] - origin), hit[0]))
    return amount


# First match wins, so "fee" is tested before "payment" ("fee" does not contain "payment").
_SUM_KEYWORDS = ("fee", "deposit", "withdrawal", "payment")


def _mentions(text: str, keyword: str) -> bool:
    """Whole-word category match. "prepayment" is not a payment; "fees" is a fee."""
    return re.search(rf"\b{re.escape(keyword)}s?\b", text, re.I) is not None


def _keyword_for(question: str) -> str:
    for keyword in _SUM_KEYWORDS:
        if _mentions(question, keyword):
            return keyword
    return ""


def _section_matches(section: str, keyword: str) -> bool:
    """True when the chunk heading is the category, e.g. Withdrawals / withdrawal."""
    title = section.strip().lower()
    return bool(keyword and title.startswith(keyword))


def _lines_for_keyword(question: str, chunks: list[dict[str, object]]) -> list[tuple[str, str]]:
    """Sum one category. An unnamed 'calculate the total' sums nothing.

    Dated postings beat undated clauses. Each sentence contributes the amount
    next to the category word, so a balance threshold on a fee clause is not
    added. The same sentence copied into an overlapping chunk is counted once.
    Lines under a matching section count even when they do not repeat the word
    (deposit lines often do not say 'deposit').
    """
    keyword = _keyword_for(question)
    if not keyword:
        return []
    matched: list[str] = []
    seen: set[str] = set()
    for chunk in chunks:
        section = str(chunk.get("section") or "")
        for sentence in sentences(str(chunk["text"])):
            if sentence in seen or re.search(r"\btotal\b", sentence, re.I):
                continue
            if not extract_money(sentence):
                continue
            in_text = _mentions(sentence, keyword)
            if not in_text and not _section_matches(section, keyword):
                continue
            seen.add(sentence)
            matched.append(sentence)
    matched = _drop_truncated_copies(matched)
    dated = [sentence for sentence in matched if _DATE.search(sentence)]
    lines: list[tuple[str, str]] = []
    for sentence in dated or matched:
        amount = _amount_near_phrase(sentence, keyword)
        if amount is None:
            continue
        lines.append((sentence, amount))
    return lines


def support_sentences(
    question: str, chunks: list[dict[str, object]]
) -> tuple[list[str], list[dict[str, object]]]:
    """Sentences that carry the figures a tool just used."""
    tool_calls = plan_tools(question, chunks)
    if not tool_calls:
        return [], []
    name = str(tool_calls[0]["name"])
    sources = _source_sentences(question, chunks) if name == "sum_currency" else set()
    picked: list[str] = []
    owners: list[dict[str, object]] = []
    for chunk in chunks:
        for sentence in sentences(str(chunk["text"])):
            keep = False
            if name == "sum_currency" and sentence in sources:
                keep = True
            if name == "amortized_payment" and (
                _PRINCIPAL.search(sentence) or _APR.search(sentence) or _TERM.search(sentence)
            ):
                keep = True
            if keep:
                picked.append(sentence)
                owners.append(chunk)
    return picked, owners


def _drop_truncated_copies(lines: list[str]) -> list[str]:
    """Drop a line that is only the cut-off head of a longer copy of itself.

    A character-window overlap keeps both "…fee $35.00 after the" and the full
    posting. They are not the same string, so sentence dedupe counted the fee twice.
    """
    return [
        line
        for line in lines
        if not any(len(other) > len(line) and other.startswith(line) for other in lines)
    ]


def _source_sentences(question: str, chunks: list[dict[str, object]]) -> set[str]:
    return {sentence for sentence, _amount in _sum_lines(question, chunks)}


def _format_usd(amount: object) -> str:
    """Render a signed decimal with the minus in front of the dollar sign."""
    text = str(amount)
    if text.startswith("-"):
        return f"-${text[1:]}"
    return f"${text}"


def compose_tool_answer(
    question: str, chunks: list[dict[str, object]], tool_results: list[dict[str, object]]
) -> tuple[str, list[Citation], bool]:
    from fin_doc_analyst.agent.state import NOT_FOUND

    if not tool_results:
        return extractive_answer(question, chunks)
    lines: list[str] = []
    for tool in tool_results:
        output = tool["output"]
        if not isinstance(output, dict):
            continue
        if tool["name"] == "sum_currency":
            rendered = ", ".join(_format_usd(amount) for amount in output["amounts"])
            lines.append(
                f"Calculated total is {_format_usd(output['total'])} using amounts {rendered}."
            )
        elif tool["name"] == "amortized_payment":
            lines.append(
                "Calculated monthly payment is "
                f"${output['monthly_payment']} using principal ${output['principal']}, "
                f"annual rate {output['annual_rate']}, and term {output['months']} months."
            )
    supporting, owners = support_sentences(question, chunks)
    citations = citations_for(owners)
    body_parts = lines + supporting
    if not body_parts:
        return NOT_FOUND, [], True
    body = " ".join(body_parts)
    sources = format_sources(citations)
    answer = f"{body}\n{sources}" if sources else body
    return answer, citations, False
