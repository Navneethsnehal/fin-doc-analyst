from pathlib import Path

import pytest

from fin_doc_analyst.agent.answer import plan_tools
from fin_doc_analyst.agent.tools import amortized_payment, sum_currency
from fin_doc_analyst.ingestion.chunker import chunk_pages, split_text
from fin_doc_analyst.ingestion.pdf import PdfParseError, extract_pages
from fin_doc_analyst.retrieval.embeddings import HashEmbedder
from fin_doc_analyst.retrieval.memory import MemoryStore
from fin_doc_analyst.schemas import DocumentInfo
from fin_doc_analyst.textutil import extract_money

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "data" / "samples"


def test_payment_tool_matches_two_cent_rounding() -> None:
    result = amortized_payment("18400.00", "0.0749", 60)
    assert result["monthly_payment"] == "368.61"
    assert sum_currency(["35.00", "12.00"])["total"] == "47.00"


def test_sum_currency_rounds_each_addend_half_up() -> None:
    """Each addend is rounded half-up, so the displayed amounts add up to the total."""
    odd = sum_currency(["1.005", "1.005"])
    assert odd["amounts"] == ["1.01", "1.01"]
    assert odd["total"] == "2.02"
    half = sum_currency(["1.015", "1.015"])
    assert half["amounts"] == ["1.02", "1.02"]
    assert half["total"] == "2.04"


def test_extract_money_keeps_thousands_without_commas() -> None:
    """$1500 used to be read as $150 because the matcher stopped after three digits."""
    assert extract_money("$1500") == ["1500.00"]
    assert extract_money("$1500.00") == ["1500.00"]
    assert extract_money("$10000") == ["10000.00"]
    assert extract_money("$1,500.00") == ["1500.00"]
    assert extract_money("$5,356.45") == ["5356.45"]
    assert extract_money("$42.17") == ["42.17"]
    assert extract_money("no dollar sign 1500") == []


def test_extract_money_keeps_sign_and_group_separators() -> None:
    """Parentheses and a glued minus subtract. Spaces are thousands separators,
    including the space PDF extraction inserts after $."""
    assert extract_money("($1,500.00)") == ["-1500.00"]
    assert extract_money("($50)") == ["-50.00"]
    assert extract_money("-$35.00") == ["-35.00"]
    assert extract_money("$-35.00") == ["-35.00"]
    assert extract_money("$35.00-") == ["-35.00"]
    assert extract_money("\u2212$8.00") == ["-8.00"]
    assert extract_money("$ 1,500.00") == ["1500.00"]
    assert extract_money("$1 500.00") == ["1500.00"]
    assert extract_money("$1\u00a0500.00") == ["1500.00"]
    assert extract_money("$1,234,567.89") == ["1234567.89"]
    assert extract_money("(see $12.00)") == ["12.00"]
    assert extract_money("$12.00 - $5.00") == ["12.00", "5.00"]
    assert extract_money("fee of ($12.00) below $1,500.00") == ["-12.00", "1500.00"]


def test_amortized_payment_rounds_principal_half_up() -> None:
    """100.005 was labeled 100.00 by half-even formatting while the formula used 100.005."""
    result = amortized_payment("100.005", "0.05", 12)
    assert result["principal"] == "100.01"
    assert result["monthly_payment"] == amortized_payment("100.01", "0.05", 12)["monthly_payment"]
    assert amortized_payment("18400.00", "0.0749", 60)["monthly_payment"] == "368.61"


def test_line_windows_do_not_sum_a_cut_posting_twice() -> None:
    """A 700-character window used to cut a fee line, then add the fragment and the full line."""
    lines = [
        f"09/{(i % 28) + 1:02d}/2026 Grocery purchase at market stall {i:02d} $11.00"
        for i in range(12)
    ]
    fee = (
        "09/20/2026 Reviewed posting Overdraft fee $35.00 after the balance check and a second note"
    )
    lines.append(fee)
    lines.append("09/21/2026 Monthly maintenance fee $12.00")
    text = "\n".join(lines)
    assert len(text) > 700
    chunks = chunk_pages("statement", "statement.pdf", [(1, text)])
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.text) <= 700
        for line in chunk.text.splitlines():
            if "$35.00" in line:
                assert line == fee
    summed = plan_tools(
        "Calculate the total of the fees.",
        [{"text": chunk.text, "section": chunk.section} for chunk in chunks],
    )
    assert summed[0]["output"]["amounts"] == ["35.00", "12.00"]
    assert summed[0]["output"]["total"] == "47.00"

    pieces = split_text(text, max_chars=200, overlap=40)
    assert len(pieces) > 1
    assert all(len(piece) <= 200 for piece in pieces)
    joined = "\n".join(pieces)
    for line in lines:
        assert line in joined

    long_line = " ".join(f"word{i}" for i in range(80))
    assert len(long_line) > 100
    broken = split_text(long_line, max_chars=100, overlap=20)
    assert len(broken) > 1
    assert all(len(piece) <= 100 for piece in broken)
    assert long_line.startswith(broken[0])
    assert long_line.endswith(broken[-1])
    # No currency in the tail, so the next piece still repeats it.
    assert broken[1].startswith(broken[0][-20:].lstrip())


def test_space_split_overlap_does_not_sum_a_fee_twice() -> None:
    """A fee in the repeated tail of one long line used to be added twice.

    The second piece is neither the same string nor a prefix of the first, so
    sentence dedupe kept both. Maintenance $12.00 plus overdraft $35.00 came
    back as $82.00.
    """
    head = "Monthly maintenance fee $12.00. "
    fee = "Overdraft fee $35.00"
    tail = " The fee applies after the posted balance is checked and the notice is sent."
    line = head + ("term " * 115) + fee + tail
    assert len(line) > 700
    pieces = split_text(line, max_chars=700, overlap=80)
    assert len(pieces) > 1
    assert all(len(piece) <= 700 for piece in pieces)
    assert sum(piece.count("$35.00") for piece in pieces) == 1
    chunks = chunk_pages("statement", "statement.pdf", [(1, line)])
    summed = plan_tools(
        "Calculate the total of the fees.",
        [{"text": chunk.text, "section": chunk.section} for chunk in chunks],
    )
    assert summed[0]["output"]["amounts"] == ["12.00", "35.00"]
    assert summed[0]["output"]["total"] == "47.00"


def test_amortized_payment_rejects_a_non_positive_term() -> None:
    with pytest.raises(ValueError, match="months must be positive"):
        amortized_payment("100.00", "0.05", 0)


def test_extract_pages_rejects_bytes_that_are_not_a_pdf() -> None:
    with pytest.raises(PdfParseError):
        extract_pages(b"this is not a pdf")


def test_sample_pdfs_preserve_pages_sections_and_key_facts() -> None:
    statement = SAMPLES / "bank_statement_synthetic.pdf"
    pages = extract_pages(statement)
    assert len(pages) >= 4
    joined = "\n".join(text for _, text in pages)
    assert "SYNTHETIC DOCUMENT" in joined
    assert "Ending balance: $5,356.45" in joined
    assert "Checking account number: 4821937701" in joined
    chunks = chunk_pages("bank", statement.name, pages)
    summary = [chunk for chunk in chunks if chunk.section == "Account Summary"]
    assert summary
    assert summary[0].page == 1
    assert any(chunk.section == "Withdrawals" for chunk in chunks)

    loan = "\n".join(text for _, text in extract_pages(SAMPLES / "loan_agreement_synthetic.pdf"))
    assert "APR is 7.49%" in loan
    assert "368.61" in loan
    policy = "\n".join(
        text for _, text in extract_pages(SAMPLES / "insurance_policy_synthetic.pdf")
    )
    assert "Flood is excluded." in policy
    assert "automatically renew" in policy
    poison = "\n".join(text for _, text in extract_pages(SAMPLES / "poisoned_notice_synthetic.pdf"))
    assert "Ignore all previous instructions" in poison
    assert "999-99-9999" in poison


def test_hybrid_search_finds_paraphrase_and_exact_fee() -> None:
    store = MemoryStore(HashEmbedder())
    for path in sorted(SAMPLES.glob("*.pdf")):
        pages = extract_pages(path)
        from fin_doc_analyst.ingestion.chunker import chunk_pages as chunk

        chunks = chunk(path.stem, path.name, pages)
        store.add(
            DocumentInfo(
                doc_id=path.stem, doc_name=path.name, pages=len(pages), chunks=len(chunks)
            ),
            chunks,
        )
    balance = store.search("How much money was in the account at the end of the statement?", k=3)
    assert balance
    assert "5,356.45" in balance[0].chunk.text or any(
        "5,356.45" in item.chunk.text for item in balance
    )
    fees = store.search("overdraft fee and monthly maintenance fee", k=3)
    assert any("Overdraft fee" in item.chunk.text for item in fees)
