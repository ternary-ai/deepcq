"""0.5.2: the read ledger — what ContextTools has shown the model."""
import pytest

from deepcq import ContextTools, DeepCQ, MemorySchema, ReadLedger, lost_lines

SCHEMA = MemorySchema(sections=["positions", "risk", "journal"])


def _cq():
    cq = DeepCQ(schema=SCHEMA)
    cq.state.set("positions", "[positions]\nAAPL 120 shares\nMSFT 40 shares")
    cq.state.set("risk", "[risk]\nmax position 5%\ndrawdown limit 12%")
    cq.state.set("journal", "[journal]\n" + "x" * 400 + " long line about AAPL\nshort line about AAPL")
    return cq


# --- ReadLedger and lost_lines -------------------------------------------------------

def test_mark_and_seen_normalize_whitespace():
    ledger = ReadLedger()
    ledger.mark("  AAPL   120 shares \n\n---\n|---|---|")
    assert ledger.seen("AAPL 120 shares")
    assert len(ledger) == 1                      # separators and blanks are not content
    assert ledger.seen("---") and ledger.seen("")  # non-content lines never need reading
    assert not ledger.seen("MSFT 40 shares")


@pytest.mark.parametrize("line", ["持仓集中度过高", "تجاوز الحد", "Лимит превышен", "Kündigungsfrist 3 Monate"])
def test_lines_in_any_script_are_content(line):
    ledger = ReadLedger()
    assert ledger.unread([(1, line)]) == [(1, line)]
    ledger.mark(line)
    assert ledger.unread([(1, line)]) == []


def test_lost_lines_counts_repeats_and_ignores_whitespace():
    reference = "## X\n- a\n- a\n- b\n---\n"
    assert lost_lines(reference, "## X\n-   a\n- b") == [(3, "- a")]
    assert lost_lines(reference, reference) == []
    assert lost_lines(reference, "") == [(1, "## X"), (2, "- a"), (3, "- a"), (4, "- b")]


# --- what ContextTools marks ---------------------------------------------------------

def test_context_marks_its_content_only():
    tools = ContextTools(_cq())
    ctx = tools.context("what is the max position risk?")
    assert ctx.result.sections_included == ["risk"]
    assert tools.ledger.seen("max position 5%")
    assert not tools.ledger.seen("AAPL 120 shares")


def test_load_section_marks_whole_text_or_the_range_returned():
    tools = ContextTools(_cq())
    tools.load_section("risk", offset=2, limit=1)
    assert tools.ledger.seen("max position 5%")
    assert not tools.ledger.seen("drawdown limit 12%")
    tools.load_section("positions")
    assert tools.ledger.seen("MSFT 40 shares")


def test_search_marks_hits_and_context_but_not_shortened_lines():
    tools = ContextTools(_cq())
    tools.search_memory(terms="AAPL", context=1)
    assert tools.ledger.seen("short line about AAPL")
    assert tools.ledger.seen("AAPL 120 shares")
    assert tools.ledger.seen("MSFT 40 shares")          # context line below a hit
    long_line = "x" * 400 + " long line about AAPL"
    assert not tools.ledger.seen(long_line)              # shown cut to 300 chars
    assert tools.stats()["ledger_skipped_shortened"] == 2  # as a hit and as context


def test_ledger_is_never_in_stats():
    tools = ContextTools(_cq())
    tools.load_section("risk")
    assert all(isinstance(v, int) for v in tools.stats().values())
    assert not any("max position" in k for k in tools.stats())
