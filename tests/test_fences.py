"""0.5.2: header lines inside fenced code blocks don't split sections."""
import logging

import pytest

from deepcq import (
    DeepCQ, MemorySchema, fallback_counts, locate, reset_fallback_counts, search_memory,
    split_sections,
)
from deepcq.fences import scan_fences
from deepcq.search import memory_units

MD = MemorySchema(sections=["Summary", "Risks", "Runbook"], section_header_format="## {name}")
BRACKET = MemorySchema(sections=["config", "errors", "status"])

FENCED_DOC = (
    "# Report\n"
    "## Summary\n"
    "Quarterly summary.\n"
    "## Risks\n"
    "- liquidity\n"
    "```md\n"
    "## Risks\n"
    "example of a risk table\n"
    "## Summary\n"
    "```\n"
    "- concentration in one supplier\n"
    "## Runbook\n"
    "restart the service\n"
)


def _md(*entries):
    cq = DeepCQ(schema=MD)
    for i, text in enumerate(entries):
        cq.state.set(f"e{i}", text)
    return cq


# --- the scanner -------------------------------------------------------------------

@pytest.mark.parametrize("text, spans, unclosed", [
    ("a\n```\n## x\n```\nb", 1, 0),
    ("a\n~~~\n## x\n~~~\nb", 1, 0),
    ("````\n```\n## x\n````", 1, 0),          # a shorter run doesn't close
    ("```\n## x\n```python\n## y\n```", 1, 0),  # an info string doesn't close
    ("```\n## x\n~~~\n## y\n```", 1, 0),       # the other character doesn't close
    ("   ```\n## x\n   ```", 1, 0),             # up to 3 spaces of indent
    ("    ```\n## x\n    ```", 0, 0),           # 4 spaces: not a fence
    ("```code``` inline\n## x", 0, 0),          # backticks after the run: not a fence
    ("```\n## x\nno close", 0, 1),
    ("```\nopen\n~~~\nfenced\n~~~\n", 1, 1),    # unclosed opener ignored, next fence found
])
def test_scan_fences(text, spans, unclosed):
    scan = scan_fences(text)
    assert len(scan.spans) == spans and scan.unclosed == unclosed


def test_no_fence_marker_is_the_empty_scan():
    assert scan_fences("## x\nplain text").spans == ()
    assert scan_fences("").unclosed == 0


# --- sections ------------------------------------------------------------------------

def test_header_inside_fence_stays_in_its_section():
    cq = _md(FENCED_DOC)
    risks = cq.get_section("Risks")
    assert risks.endswith("- concentration in one supplier")
    assert "example of a risk table" in risks
    split = split_sections(cq.state.as_text(), MD)
    assert [s.name for s in split.sections] == ["Summary", "Risks", "Runbook"]


def test_fenced_header_is_not_a_duplicate():
    reset_fallback_counts()
    cq = _md(FENCED_DOC)
    result = cq.query("supplier concentration risks")
    assert "Risks" in result.sections_included
    assert result.duplicate_sections == {}
    assert "duplicate_section" not in fallback_counts()
    assert "- concentration in one supplier" in result.content
    assert cq.health_report(min_queries=1).duplicates == {}


def test_summary_is_not_extended_by_a_fenced_copy():
    cq = _md(FENCED_DOC)
    assert cq.get_section("Summary") == "## Summary\nQuarterly summary."


def test_bracket_format_toml_example_is_not_a_header():
    cq = DeepCQ(schema=BRACKET)
    cq.state.set("config", "[config]\nuse this file:\n```toml\n[server]\nport = 8080\n```\nthen restart")
    cq.state.set("status", "[status]\nall green")
    result = cq.query("which port does the server config use?")
    assert result.unknown_sections == []
    assert cq.get_section("config").endswith("then restart")
    assert "port = 8080" in result.content


def test_notes_and_reference_tiers_are_fence_aware():
    cq = DeepCQ(schema=BRACKET)
    cq.notes.append("ops", "[errors]\nseen twice:\n```\n[status]\nlog line\n```\nfixed by restart")
    cq.reference.set("example", "```\n[errors]\nsample\n```")
    errors = cq.get_section("errors")
    assert errors.endswith("fixed by restart")
    assert cq.query("errors fixed by restart").duplicate_sections == {}


def test_memory_units_and_search_skip_fenced_headers():
    cq = _md(FENCED_DOC)
    names = [n for n, _ in memory_units(cq)]
    assert names == ["state", "Summary", "Risks", "Runbook"]
    hits = search_memory(cq, terms="risk table")
    assert {h.unit for h in hits.hits} == {"Risks"}


# --- unclosed fences -------------------------------------------------------------------

def test_unclosed_fence_hides_nothing_and_is_counted_and_logged_once(caplog):
    reset_fallback_counts()
    cq = _md("## Summary\ntext\n```\nnever closed\n## Risks\nliquidity\n## Runbook\nrestart")
    with caplog.at_level(logging.WARNING, logger="deepcq"):
        first = cq.query("liquidity risks")
        cq.query("liquidity risks")
    assert "Risks" in first.sections_included
    assert cq.get_section("Risks") == "## Risks\nliquidity"
    assert fallback_counts()["unclosed_fence"] == 2       # counted per query
    warnings = [r for r in caplog.records if "never close" in r.getMessage()]
    assert len(warnings) == 1                              # logged once per tier version
    assert cq.usage().fallbacks["unclosed_fence"] == 2


def test_fences_never_run_from_one_entry_into_the_next():
    # Entry 0 opens a fence it never closes; entry 2 holds a closed fence.
    # Joined, the ``` lines would pair up and hide the headers between them.
    cq = DeepCQ(schema=BRACKET)
    cq.state.set("errors", "[errors]\n```\ntraceback cut off")
    cq.state.set("config", "[config]\nport 8080")
    cq.state.set("status", "[status]\n```\nok\n```")
    result = cq.query("config port 8080")
    assert result.sections_included == ["config"]
    assert cq.get_section("config") == "[config]\nport 8080"
    assert cq.state._fence_scan(cq.state.as_text()).unclosed == 1


def test_locate_is_unchanged_by_unclosed_fences_in_items():
    reset_fallback_counts()
    items = ["```\ninvoice 4411 overdue", "payment received", "```\ninvoice 4412 paid\n```"]
    found = locate(items, "invoice overdue")
    assert [c.index for c in found] == [0, 2]
    assert "unclosed_fence" not in fallback_counts()


# --- unchanged without fences --------------------------------------------------------------

@pytest.mark.parametrize("schema, text", [
    (MD, "# T\n## Summary\na\n## Risks\nb\n## Risks\nc\n## Other\nd"),
    (BRACKET, "[config]\na\n[errors]\nb\n[AAPL, MSFT]\n[status]\nc"),
])
def test_without_fences_blocks_equal_the_extraction_regex(schema, text):
    for section in schema.sections:
        expected = [m.span() for m in schema.extraction_pattern(section).finditer(text)]
        assert list(schema.section_blocks(text, section)) == expected


def test_fences_without_headers_give_the_regex_blocks():
    text = "## Summary\n```\ncode\n```\nmore\n## Risks\n~~~\nx\n~~~\n## Runbook\nend"
    for section in MD.sections:
        expected = [m.span() for m in MD.extraction_pattern(section).finditer(text)]
        assert list(MD.section_blocks(text, section)) == expected


def test_a_text_that_is_not_the_tiers_own_is_scanned_whole_and_counted(caplog):
    reset_fallback_counts()
    cq = DeepCQ(schema=BRACKET)
    cq.state.set("errors", "[errors]\nok")
    with caplog.at_level(logging.WARNING, logger="deepcq"):
        scan = cq.state._fence_scan("```\n[status]\n```")
    assert len(scan.spans) == 1
    assert fallback_counts()["fence_scan_whole_text"] == 1
    assert any("isn't its current as_text()" in r.getMessage() for r in caplog.records)


# --- the scan stays fast on crafted text -------------------------------------------------------

def _reference_scan(text):
    """The rules written directly, looking ahead from every opener: the
    0.5.2 draft's quadratic scan, kept to check the fast one against."""
    import re
    lines = list(re.compile(r"^ {0,3}(`{3,}|~{3,})([^\n]*)$", re.MULTILINE).finditer(text))
    spans, unclosed, i = [], 0, 0
    while i < len(lines):
        run, rest = lines[i].group(1), lines[i].group(2)
        if run[0] == "`" and "`" in rest:
            i += 1
            continue
        close = next((j for j in range(i + 1, len(lines))
                      if lines[j].group(1)[0] == run[0] and len(lines[j].group(1)) >= len(run)
                      and not lines[j].group(2).strip()), None)
        if close is None:
            unclosed, i = unclosed + 1, i + 1
            continue
        spans.append((lines[i].start(), lines[close].end()))
        i = close + 1
    return tuple(spans), unclosed


def test_fast_scan_equals_the_rules_on_random_text():
    import random
    rng = random.Random(52)
    pieces = ["```", "````", "~~~", "~~~~~", "```py", "~~~x", "   ```", "    ```", "```a`b",
              "## Risks", "text", "", "[status]"]
    for _ in range(500):
        text = "\n".join(rng.choice(pieces) for _ in range(rng.randint(1, 40)))
        scan = scan_fences(text)
        assert (scan.spans, scan.unclosed) == _reference_scan(text), text


def test_many_unclosed_fences_scan_quickly():
    import time
    for text in ("```x\n" * 20000, "".join("`" * n + "\n" for n in range(1500, 2, -1)) + "~~~x\n" * 20000):
        start = time.perf_counter()
        scan = scan_fences(text)
        assert time.perf_counter() - start < 1.0     # the quadratic scan took minutes
        assert scan.spans == ()
