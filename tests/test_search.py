"""0.5.0: grep over memory with deepcq's dynamic regex (search_memory) and
partial reads, so the agent finds what a question needs like Claude Code
finds code to edit."""
import logging

import pytest

from deepcq import ContextTools, DeepCQ, MemorySchema, fallback_counts
from deepcq.search import build_search_pattern, memory_units, search_memory
from tests.precision_scenarios import _build


def _hits(cq, **kw):
    return [(h.unit, h.line) for h in search_memory(cq, **kw).hits]


# --- dynamic regex from terms ------------------------------------------------------------

@pytest.mark.parametrize("term,found,not_found", [
    ("concentrated", ["concentration", "concentrate", "concentrating"], ["concentric"]),
    ("Kündigungen", ["Kündigung", "Kündigungen"], ["Kunde"]),
    ("Kündigung", ["Kündigungen"], ["Kündigungsfrist"]),  # compounds: use a pattern
    ("positions", ["position", "positioned"], ["post"]),
    ("limit", ["limits", "limited"], ["limitlessness"]),
    ("rate", ["rates", "rated"], ["ratio", "pirate"]),
])
def test_terms_match_other_endings_of_a_word(term, found, not_found):
    pat = build_search_pattern(term)
    assert all(pat.search(w) for w in found), pat.pattern
    assert not any(pat.search(w) for w in not_found), pat.pattern


@pytest.mark.parametrize("term,text,hit", [
    ("10", "revenue 10 bn", True), ("10", "revenue 100 bn", False), ("10", "Form 10-K", False),
    ("10-K", "the form 10-k is due", True), ("15%", "up 115%", False), ("15%", "down -15%", False),
    ("12.4%", "drawdown 12.4%", True), ('"position limit"', "Position limit 40%", True),
    ('"position limit"', "position limits", False),
])
def test_figures_identifiers_and_phrases_match_exactly(term, text, hit):
    assert bool(build_search_pattern(term).search(text)) is hit


def test_compounds_are_found_with_a_pattern():
    cq = DeepCQ(schema=MemorySchema(sections=["vertrag"]))
    cq.state.set("vertrag", "[vertrag]\nKündigungsfrist 3 Monate\n")
    assert _hits(cq, terms="Kündigung") == []
    assert _hits(cq, pattern=r"kündigung\w*") == [("vertrag", 2)]


def test_whole_words_excludes_longer_words():
    assert build_search_pattern("plan").search("two planes")
    assert not build_search_pattern("plan", whole_words=True).search("two planes")
    assert build_search_pattern("plan", whole_words=True).search("the plan")


def test_scripts_without_spaces_match_as_substrings():
    cq = DeepCQ(schema=MemorySchema(sections=["持仓", "风险"]))
    cq.state.set("持仓", "[持仓]\n苹果占投资组合的40%\n")
    cq.state.set("风险", "[风险]\n最大回撤12.4%\n")
    assert _hits(cq, terms="风险") == [("风险", 1)]
    assert _hits(cq, terms="投资组合") == [("持仓", 2)]
    assert _hits(cq, terms="回撤") == [("风险", 2)]


def test_pattern_is_deterministic_and_reported():
    a, b = build_search_pattern("limit weight 40%"), build_search_pattern("40% weight limit")
    assert a.pattern == b.pattern
    assert search_memory(_build(), terms="limit").pattern == build_search_pattern("limit").pattern


def test_terms_without_anything_to_find_raise():
    with pytest.raises(ValueError):
        build_search_pattern("  ?! ")


# --- user patterns -----------------------------------------------------------------------

def test_user_pattern_is_case_insensitive_regex():
    assert _hits(_build(), pattern=r"aapl.*\d+%") == [("positions", 2), ("decisions", 2)]


@pytest.mark.parametrize("pattern,msg", [
    ("", "empty"), ("(a+)+", "nested quantifier"), (r"(\w*)*x", "nested quantifier"),
    ("[unclosed", "not a valid"), ("a" * 301, "longer than"),
])
def test_bad_user_patterns_are_refused(pattern, msg):
    with pytest.raises(ValueError, match=msg):
        search_memory(_build(), pattern=pattern)


def test_exactly_one_of_terms_or_pattern():
    with pytest.raises(ValueError):
        search_memory(_build())
    with pytest.raises(ValueError):
        search_memory(_build(), terms="x", pattern="x")


# --- units, lines and caps ----------------------------------------------------------------

def test_every_tier_is_searched_with_unit_names_and_lines():
    cq = _build()
    names = [n for n, _ in memory_units(cq)]
    assert names == ["positions", "risk", "news", "theses", "decisions", "compliance",
                     "notes:client", "reference:benchmark", "cache:quote:NVDA", "history:1", "history:2"]
    assert _hits(cq, terms="NVDA") == [("positions", 4), ("news", 3), ("decisions", 3), ("cache:quote:NVDA", 1),
                                       ("cache:quote:NVDA", 2)]
    assert _hits(cq, terms="quarterly") == [("notes:client", 2)]
    assert _hits(cq, terms="MSCI") == [("reference:benchmark", 2)]
    assert _hits(cq, terms="concentration") == [("decisions", 2), ("history:2", 1)]


def test_undeclared_and_duplicate_headers_are_searchable():
    cq = DeepCQ(schema=MemorySchema(sections=["a"]))
    cq.state.set("a", "[a]\nalpha\n")
    cq.state.set("x", "[lobbying]\nalpha lobby\n")
    cq.state.set("y", "[a]\nalpha again\n")
    assert _hits(cq, terms="alpha") == [("a", 2), ("lobbying", 2), ("a#2", 2)]


def test_cap_context_and_unit_filter():
    cq = DeepCQ(schema=MemorySchema(sections=["log"]))
    cq.state.set("log", "[log]\n" + "\n".join(f"error {i}" for i in range(50)) + "\n")
    r = search_memory(cq, terms="error", max_hits=5, context=1)
    assert len(r.hits) == 5 and r.total_hits == 50 and r.truncated
    assert r.hits[0].before == ["[log]"] and r.hits[0].after == ["error 1"]
    assert search_memory(cq, terms="error", unit="LOG").total_hits == 50
    assert search_memory(cq, terms="error", unit="other").total_hits == 0


def test_long_lines_are_shortened_around_the_match():
    cq = DeepCQ(schema=MemorySchema(sections=["doc"]))
    cq.state.set("doc", "[doc]\n" + "x " * 500 + "needle " + "y " * 500 + "\n")
    hit = search_memory(cq, terms="needle", max_line_chars=60).hits[0]
    assert "needle" in hit.text and len(hit.text) <= 62 and hit.text.startswith("…")


def test_search_never_changes_query_results():
    cq = _build()
    before = cq.query("why did we trim AAPL?")
    search_memory(cq, terms="concentration")
    after = cq.query("why did we trim AAPL?")
    assert before.content == after.content and before.intent == after.intent


# --- ContextTools: the agent's grep and partial reads ---------------------------------------

def _tools():
    cq = _build()
    return cq, ContextTools(cq)


def test_tool_reply_lists_hits_pattern_and_context_status():
    _, tools = _tools()
    tools.context("why did we trim AAPL?")
    reply = tools.handle("search_memory", {"terms": "concentrated"})
    assert reply.startswith("2 matching line(s) in 2 of 11 sections and entries (pattern: ")
    assert "- decisions, line 2: 2026-10-02 trimmed AAPL from 45% to 40% (concentration)" in reply
    assert "- history:2, line 1: ASSISTANT: the trim was for concentration risk" in reply
    assert "Already in the context: decisions." in reply


def test_tool_reply_when_nothing_matches_suggests_other_words(caplog):
    _, tools = _tools()
    with caplog.at_level(logging.INFO, logger="deepcq"):
        reply = tools.handle("search_memory", {"terms": "Kündigung"})
    assert reply.startswith("No lines match")
    assert "synonyms" in reply and "language memory is written in" in reply
    assert tools.stats()["memory_search_empty"] == 1
    assert "found no line" in caplog.text


def test_tool_reports_capped_results():
    cq = DeepCQ(schema=MemorySchema(sections=["log"]))
    cq.state.set("log", "[log]\n" + "\n".join(f"error {i}" for i in range(50)) + "\n")
    tools = ContextTools(cq, search_max_hits=3)
    reply = tools.search_memory(terms="error")
    assert "Showing 3 of 50." in reply and tools.stats()["memory_search_capped"] == 1


def test_bad_search_calls_are_counted_and_answered():
    _, tools = _tools()
    before = fallback_counts().get("tool_bad_call", 0)
    assert tools.handle("search_memory", {"pattern": "(a+)+"}).startswith("Error: tool 'search_memory': pattern has a nested")
    assert tools.handle("search_memory", {}).startswith("Error: tool 'search_memory': give exactly one")
    assert tools.handle("search_memory", {"terms": "x", "context": "lots"}).startswith("Error:")
    assert fallback_counts()["tool_bad_call"] == before + 3


def test_load_section_reads_any_unit_and_parts():
    _, tools = _tools()
    assert tools.load_section("cache:quote:NVDA") == "[cache:quote:NVDA]\nNVDA last 1,042.10"
    assert tools.load_section("history:2") == "ASSISTANT: the trim was for concentration risk"
    assert tools.load_section("risk", offset=2, limit=2) == (
        "risk, lines 2-3 of 4:\nMax drawdown 12.4% (2026-03)\nPosition limit 40% per name"
    )
    assert tools.handle("load_section", {"name": "risk", "offset": 4}) == "risk, lines 4-4 of 4:\nVaR 95% 1.2M"
    assert tools.stats()["load_part"] == 2


def test_hit_line_numbers_match_partial_reads():
    _, tools = _tools()
    for hit in search_memory(tools.cq, terms="AAPL").hits:
        part = tools.load_section(hit.unit, offset=hit.line, limit=1)
        assert part.split("\n", 1)[1] == hit.text


def test_out_of_range_reads_are_refused_and_counted():
    _, tools = _tools()
    before = fallback_counts().get("tool_bad_call", 0)
    assert tools.load_section("risk", offset=9).startswith("Error: 'risk' has 4 lines")
    assert tools.load_section("risk", offset=1, limit=0).startswith("Error:")
    assert fallback_counts()["tool_bad_call"] == before + 2


def test_partial_load_counts_as_a_reload():
    cq, tools = _tools()
    cq.track_usage = True
    cq.reset_usage()
    tools.context("why did we trim AAPL?")
    tools.load_section("risk", offset=2, limit=1)
    assert cq.usage().sections["risk"].reloaded_after_omit == 1


def test_instructions_tell_the_agent_to_judge_and_search():
    text = ContextTools(_build()).instructions()
    assert "Decide yourself what the question needs" in text
    assert "search_memory" in text and "synonyms" in text and "memory's language" in text


def test_concentration_example_is_reachable_through_search():
    """The agent's path for "how concentrated is the portfolio?": the first
    selection misses positions and risk, a search for related terms finds
    them."""
    _, tools = _tools()
    ctx = tools.context("how concentrated is the portfolio?")
    assert "positions" not in ctx.result.sections_included
    reply = tools.handle("search_memory", {"terms": "weight limit book"})
    assert "- positions, line 2: AAPL 40% of book" in reply
    assert "- risk, line 3: Position limit 40% per name" in reply


def test_tool_description_regex_example_has_a_single_backslash():
    desc = ContextTools(_build()).specs()[1]["description"]
    assert '"kündigung\\w*" finds "Kündigungsfrist"' in desc


# --- notes entries whose text holds header lines ---------------------------------------

def _cq_with_sectioned_note():
    cq = DeepCQ(schema=MemorySchema(sections=["Thesis", "Risks"]))
    cq.notes.append("thesis", "[Thesis]\nrates fall, growth stocks rally\n[Risks]\ninflation sticks")
    return cq


def test_entry_with_headers_in_its_text_is_one_whole_unit():
    cq = _cq_with_sectioned_note()
    units = dict(memory_units(cq))
    assert units["notes:thesis"] == (
        "[notes:thesis]\n[Thesis]\nrates fall, growth stocks rally\n[Risks]\ninflation sticks"
    )
    assert cq.get_section("NOTES: Thesis") == units["notes:thesis"]


def test_entry_with_headers_in_its_text_is_searchable():
    cq = _cq_with_sectioned_note()
    assert _hits(cq, terms="inflation") == [("notes:thesis", 5)]
    assert _hits(cq, terms="inflation", unit="notes:thesis") == [("notes:thesis", 5)]


def test_bare_header_name_still_finds_the_header_inside_a_note():
    cq = _cq_with_sectioned_note()
    assert cq.get_section("Risks") == "[Risks]\ninflation sticks"
