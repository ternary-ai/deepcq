"""0.5.0: read-only context tools, reload feedback, compaction plans,
fingerprints and the net-saving guard."""
import dataclasses
import logging

import pytest

from deepcq import (
    ContextTools, DeepCQ, History, MemorySchema, fallback_counts, plan_compaction,
)
from tests.precision_scenarios import CHUNKS, QUERIES, _build


def _tools(**kwargs):
    cq = _build(descriptions={"risk": "drawdown, VaR and position limits"})
    cq.track_usage = True
    cq.reset_usage()
    return cq, ContextTools(cq, **kwargs)


# --- precision: the tools never change what query() selects --------------------

@pytest.mark.parametrize("query", QUERIES)
def test_context_content_equals_query_content(query):
    cq, tools = _tools()
    expected = _build(descriptions={"risk": "drawdown, VaR and position limits"}).query(query)
    ctx = tools.context(query)
    assert ctx.content == expected.content
    assert ctx.result.sections_included == expected.sections_included
    assert ctx.result.intent == expected.intent
    assert ctx.text.startswith(ctx.content)


def test_no_match_loads_nothing_and_note_lists_everything():
    _, tools = _tools()
    ctx = tools.context("what is the weather tomorrow?")
    assert ctx.content == "" and not ctx.result.fallback_used
    assert ctx.note.startswith("Nothing in memory matched this question.")
    assert "unfiltered" not in ctx.note
    assert "- positions (" in ctx.note and "- decisions (" in ctx.note


def test_schema_opt_in_fallback_is_passed_through():
    cq = _build(fallback_include_all=True)
    ctx = ContextTools(cq).context("what is the weather tomorrow?")
    assert ctx.result.fallback_used and ctx.content == ctx.result.content != ""
    assert "the memory shown is unfiltered" in ctx.note


# --- note --------------------------------------------------------------------------

def test_note_names_omitted_sections_and_entries_not_included_ones():
    _, tools = _tools()
    ctx = tools.context("why did we trim AAPL?")
    assert ctx.result.sections_included == ["positions", "decisions"]
    assert "- risk (76 chars): drawdown, VaR and position limits" in ctx.note
    assert "- notes:client (" in ctx.note and "- reference:benchmark (" in ctx.note
    assert "- positions (" not in ctx.note and "- decisions (" not in ctx.note
    assert ctx.note.endswith(
        'Load one with load_section(name="<name>"), or find where something is '
        'mentioned with search_memory(terms="<words>").'
    )


def test_note_entry_cap():
    cq, _ = _tools()
    for i in range(5):
        cq.reference.set(f"k{i}", "v")
    tools = ContextTools(cq, max_note_entries=2)
    note = tools.context("why did we trim AAPL?").note
    assert "- notes:client (" in note and "- reference:benchmark (" in note
    assert "- reference:k0 (" not in note
    assert "… and 5 more (list_sections lists all)" in note


def test_no_net_saving_is_flagged_logged_and_counted(caplog):
    cq = DeepCQ(schema=MemorySchema(sections=["a", "b"]))
    cq.state.set("a", "[a]\nalpha\n")
    cq.state.set("b", "[b]\nbeta\n")
    tools = ContextTools(cq)
    before = fallback_counts().get("no_net_saving", 0)
    with caplog.at_level(logging.WARNING, logger="deepcq"):
        ctx = tools.context("alpha")
    assert ctx.net.regressed and ctx.net.net_chars <= 0
    assert fallback_counts()["no_net_saving"] == before + 1
    assert "no_net_saving" in caplog.text


def test_net_saving_method_is_pure_and_flags_only_real_overhead():
    cq, _ = _tools()
    r = cq.query("why did we trim AAPL?")
    before = dict(fallback_counts())
    assert not r.net_saving(0).regressed
    huge = r.net_saving(10_000)
    assert huge.regressed and huge.saved_chars == r.metrics.original_chars - r.metrics.filtered_chars
    assert dict(fallback_counts()) == before
    with pytest.raises(ValueError):
        r.net_saving(-1)


# --- tools ---------------------------------------------------------------------------

def test_load_section_counts_after_omission_and_while_included_once_per_context():
    cq, tools = _tools()
    tools.context("why did we trim AAPL?")
    tools.load_section("risk")
    tools.load_section("RISK")          # second load of the same section: not counted again
    tools.load_section("positions")
    risk, pos = cq.usage().sections["risk"], cq.usage().sections["positions"]
    assert (risk.reloaded_after_omit, risk.reloaded_while_included) == (1, 0)
    assert (pos.reloaded_after_omit, pos.reloaded_while_included) == (0, 1)
    report = cq.health_report(min_queries=1)
    assert report.reloaded_after_omit == {"risk": 1}
    assert report.reloaded_while_included == {"positions": 1}
    assert "reloaded after omission" in report.summary()


def test_load_before_any_context_is_not_counted():
    cq, tools = _tools()
    assert tools.load_section("risk").startswith("[risk]")
    assert cq.usage().sections["risk"].reloaded_after_omit == 0


def test_reload_counts_respect_min_count():
    cq, tools = _tools()
    tools.context("why did we trim AAPL?")
    tools.load_section("risk")
    report = cq.health_report(min_queries=1, min_count=2)
    assert report.reloaded_after_omit == {}
    assert any("withheld" in s for s in report.skipped)


def test_load_section_miss_is_counted_and_lists_what_is_stored(caplog):
    _, tools = _tools()
    before = fallback_counts().get("tool_miss", 0)
    with caplog.at_level(logging.WARNING, logger="deepcq"):
        reply = tools.load_section("lobbying")
    assert reply.startswith("No memory section or entry named 'lobbying'.")
    assert "notes:client" in reply and "client," not in reply.replace("notes:client", "")
    assert fallback_counts()["tool_miss"] == before + 1
    assert tools.stats()["load_miss"] == 1


def test_get_section_finds_notes_and_reference_entries_by_key():
    cq = _build()
    assert cq.get_section("client") == "[notes:client]\nprefers quarterly reports, low turnover"
    assert cq.get_section("notes:CLIENT") == "[notes:client]\nprefers quarterly reports, low turnover"
    assert cq.get_section("benchmark") == "[reference]\nbenchmark: MSCI World"
    assert cq.get_section("reference:benchmark") == "[reference]\nbenchmark: MSCI World"
    assert cq.get_section("notes:benchmark") is None
    assert cq.get_section("bench") is None   # keys match exactly, no prefix
    assert cq.entry_names() == ["notes:client", "reference:benchmark"]


def test_header_lookup_still_wins_over_entry_keys():
    cq = _build()
    cq.notes.append("positions", "old copy")
    assert cq.get_section("positions").startswith("[positions]\nAAPL 40%")


def test_list_sections_marks_what_the_last_context_loaded():
    _, tools = _tools()
    assert "- positions (59 chars, not loaded)" in tools.list_sections()
    tools.context("why did we trim AAPL?")
    listing = tools.list_sections()
    assert "- positions (in context)" in listing
    assert "- risk (76 chars, not loaded): drawdown, VaR and position limits" in listing
    assert "- client" not in listing.replace("notes:client", "")  # absent declared section not listed
    assert "- notes:client (" in listing


def test_search_archive_uses_locate_and_reports_empty_results():
    _, tools = _tools(archive=lambda: CHUNKS, search_max_results=1)
    assert tools.search_archive("drawdown limit").count("\n") == 0
    assert tools.search_archive("drawdown limit").startswith("[")
    assert tools.search_archive("weather in Paris") == "No archived item matched (7 searched)."
    assert tools.stats()["search_empty"] == 1
    with pytest.raises(RuntimeError):
        ContextTools(_build()).search_archive("x")


def test_handle_dispatches_and_counts_bad_calls():
    _, tools = _tools(archive=lambda: CHUNKS)
    assert tools.handle("list_sections").startswith("Memory sections:")
    assert tools.handle("load_section", {"name": "risk"}).startswith("[risk]")
    assert tools.handle("search_archive", {"query": "NVDA news"}).startswith("[")
    before = fallback_counts().get("tool_bad_call", 0)
    assert tools.handle("load_section", {}) == "Error: tool 'load_section' is missing argument 'name'."
    assert tools.handle("drop_table") == "Error: unknown tool 'drop_table'."
    assert fallback_counts()["tool_bad_call"] == before + 2
    no_archive = ContextTools(_build())
    assert no_archive.handle("search_archive", {"query": "x"}).startswith("Error: unknown tool")


@pytest.mark.parametrize("fmt", ["generic", "anthropic", "openai"])
def test_specs_formats_are_stable_and_hold_no_memory_content(fmt):
    cq, tools = _tools(archive=lambda: CHUNKS)
    specs = tools.specs(fmt)
    assert len(specs) == 4
    cq.state.set("news", "[news]\nsomething new\n")
    assert tools.specs(fmt) == specs
    text = repr(specs)
    assert "AAPL" not in text and "MSCI" not in text
    if fmt == "anthropic":
        assert set(specs[2]) == {"name", "description", "input_schema"}
    elif fmt == "openai":
        assert specs[2]["type"] == "function" and specs[2]["function"]["name"] == "load_section"
    else:
        assert specs[2]["parameters"]["required"] == ["name"]
        assert specs[1]["name"] == "search_memory"
    with pytest.raises(ValueError):
        tools.specs("xml")
    assert len(ContextTools(cq).specs(fmt)) == 3


def test_reload_log_needs_opt_in_and_records_reloads():
    _, tools = _tools()
    with pytest.raises(RuntimeError):
        tools.reload_log()
    _, tools = _tools(record_queries=True)
    tools.context("why did we trim AAPL?")
    tools.load_section("risk")
    tools.context("what is the max drawdown?")
    log = tools.reload_log()
    assert [r.query for r in log] == ["why did we trim AAPL?", "what is the max drawdown?"]
    assert log[0].reloaded_after_omit == ["risk"] and log[1].reloaded_after_omit == []
    log[0].reloaded_after_omit.append("x")
    assert tools.reload_log()[0].reloaded_after_omit == ["risk"]


def test_usage_privacy_holds_with_tools():
    cq, tools = _tools()
    tools.context("why did we trim AAPL?")
    tools.load_section("risk")
    for usage in cq.usage().sections.values():
        assert all(isinstance(v, int) for v in dataclasses.asdict(usage).values())


# --- fingerprints and changed_since ----------------------------------------------------

def test_fingerprints_follow_content_order_and_detect_changes():
    cq = _build()
    r1 = cq.query("why did we trim AAPL?")
    assert list(r1.fingerprints) == ["positions", "decisions", "history"]
    assert cq.query("why did we trim AAPL?").changed_since(r1).changed == []
    same = cq.query("why did we trim AAPL?").changed_since(r1)
    assert same.common_prefix_chars == len(r1.content)
    cq.state.set("decisions", "[decisions]\n2026-10-02 trimmed AAPL from 45% to 40%\n")
    change = cq.query("why did we trim AAPL?").changed_since(r1)
    assert change.changed == ["decisions"] and change.unchanged == ["positions", "history"]
    assert 0 < change.common_prefix_chars < len(r1.content)


def test_fingerprints_cover_unfiltered_fallback():
    cq = _build(fallback_include_all=True)
    r = cq.query("what is the weather tomorrow?")
    assert r.fallback_used
    assert set(r.fingerprints) == set(r.sections_included) | {"cache", "history"}


def test_content_is_byte_identical_and_schema_ordered_for_identical_input():
    a = _build().query("summarize everything about risk and decisions")
    b = _build().query("summarize everything about risk and decisions")
    assert a.content == b.content and a.fingerprints == b.fingerprints
    order = [s for s in _build().schema.sections if s in a.sections_included]
    assert a.sections_included == order
    positions = [a.content.index(f"[{s}]") for s in order]
    assert positions == sorted(positions)


# --- plan_compaction -------------------------------------------------------------------

def test_plan_compaction_keeps_recent_and_relevant_older_turns():
    plan = plan_compaction(CHUNKS, "drawdown limit", keep_recent=2, max_relevant=4)
    assert plan.recent == [5, 6]
    assert plan.relevant == [2, 3]
    assert plan.keep == [2, 3, 5, 6]
    assert plan.drop == [0, 1, 4]       # 4 is the blank turn
    assert sorted(plan.keep + plan.drop) == list(range(len(CHUNKS)))


def test_plan_compaction_caps_are_reported(caplog):
    with caplog.at_level(logging.INFO, logger="deepcq"):
        plan = plan_compaction(CHUNKS, "drawdown limit", keep_recent=2, max_relevant=1)
    assert len(plan.relevant) == 1 and len(plan.relevant_dropped) == 1
    assert set(plan.scores) == set(plan.relevant) | set(plan.relevant_dropped)
    assert "left out 1 relevant older turn" in caplog.text


def test_plan_compaction_accepts_history_turns_and_is_deterministic():
    h = History(max_turns=10)
    for i, text in enumerate(["AAPL weight?", "40%", "drawdown?", "12.4%", "thanks"]):
        h.add("user" if i % 2 == 0 else "assistant", text)
    a = plan_compaction(h.turns(), "drawdown", keep_recent=1, max_relevant=2)
    b = plan_compaction(h.turns(), "drawdown", keep_recent=1, max_relevant=2)
    assert a == b and a.recent == [4] and 2 in a.relevant


def test_plan_compaction_edge_cases():
    assert plan_compaction([], "x").keep == []
    assert plan_compaction(["a", "b"], "x", keep_recent=5).keep == [0, 1]
    assert plan_compaction(CHUNKS, "drawdown", keep_recent=0, max_relevant=0).keep == []
    with pytest.raises(ValueError):
        plan_compaction(CHUNKS, "x", keep_recent=-1)


# --- word families ---------------------------------------------------------------------

from deepcq.tokens import family_keys, same_family  # noqa: E402


@pytest.mark.parametrize("words", [
    ["concentrated", "concentration", "concentrate", "concentrating", "concentrations"],
    ["position", "positions", "positioned"],
    ["limit", "limited", "limits", "limitation"],
    ["estimate", "estimated", "estimates", "estimation"],
    ["prefer", "preferred", "preference"],
    ["trim", "trimmed", "trimming"],
    ["earn", "earned", "earnings"],
    ["allocate", "allocated", "allocation"],
    ["diversify", "diversified", "diversifies"],
    ["regulate", "regulated", "regulation"],
    ["trade", "traded", "trading", "trades"],
    ["price", "priced", "pricing"],
    ["share", "shared", "sharing"],
    ["close", "closed", "closing"],
    ["hedge", "hedged", "hedging"],
    ["issue", "issued", "issuing"],
    ["value", "valued", "valuing"],
    ["rate", "rated", "rating"],
    ["note", "noted"],
    ["plan", "planned", "planning", "plans"],
    ["add", "added"],
    ["bet", "betting"],
])
def test_family_joins_forms_of_one_word(words):
    assert all(same_family(words[0], w) for w in words[1:]), {w: family_keys(w) for w in words}


@pytest.mark.parametrize("a,b", [
    # different base words that differ by a final -e: never one family
    ("plan", "plane"), ("cast", "caste"), ("spit", "spite"), ("born", "borne"),
    ("stat", "state"), ("rat", "rate"), ("car", "care"), ("cod", "code"), ("bit", "bite"),
    # and their inflections don't cross over
    ("plane", "planning"), ("plane", "planned"), ("car", "caring"), ("cod", "coding"),
    ("bit", "biting"), ("rat", "rated"), ("bar", "bared"),
    # other look-alikes
    ("state", "station"), ("rate", "ration"), ("general", "generation"),
    ("organ", "organization"), ("nation", "national"), ("million", "mill"),
    ("section", "sect"), ("portion", "port"), ("news", "new"), ("sentence", "sent"),
    ("question", "quest"), ("conference", "confer"), ("bill", "billion"),
    ("act", "action"), ("status", "stat"), ("basis", "base"), ("mention", "ment"),
    ("bear", "bearing"),
])
def test_family_keeps_different_words_apart(a, b):
    assert not same_family(a, b), (family_keys(a), family_keys(b))


def test_family_leaves_non_words_alone():
    assert all(family_keys(w) == {w} for w in ("10-k", "q3", "aapl"))


def test_plan_and_plane_never_match_in_query():
    cq = DeepCQ(schema=MemorySchema(sections=["fleet", "strategy"], word_families=True))
    cq.state.set("fleet", "[fleet]\ntwo planes leased to the airline\n")
    cq.state.set("strategy", "[strategy]\nplanned capex cut\n")
    r = cq.query("what is the plan?")
    assert r.sections_included == ["strategy"]
    assert r.explanations["fleet"].matched_families == []


def test_concentrated_reaches_the_section_that_says_concentration():
    r = _build(word_families=True).query("how concentrated is the portfolio?")
    assert r.sections_included == ["decisions"]
    exp = r.explanations["decisions"]
    assert exp.matched_families == ["concentrat~concentration", "concentrated~concentration"]
    assert exp.matched_tokens == []


def test_word_families_are_off_by_default_and_then_match_0_4_scores():
    from deepcq import MemorySchema
    assert MemorySchema(sections=["a"]).word_families is False
    r = _build().query("how concentrated is the portfolio?")
    assert r.sections_included == [] and r.explanations["decisions"].matched_families == []


def test_direct_matches_never_listed_as_families():
    exp = _build(word_families=True).query("why did we trim AAPL?").explanations["decisions"]
    assert "trim" in exp.matched_tokens
    assert not any(f.startswith("trim~") for f in exp.matched_families)


def test_family_match_counts_as_lexical_hit_in_calibration():
    from deepcq import LabeledExample, calibrate
    report = calibrate([LabeledExample(build=lambda: _build(word_families=True),
                                       query="how concentrated is the portfolio?",
                                       expected_sections={"decisions"})])
    assert report.lexical_misses == 0


# --- for_prompt(): the model always learns that nothing matched ----------------------

def test_for_prompt_is_content_when_memory_was_returned():
    r = _build().query("why did we trim AAPL?")
    assert r.for_prompt() == r.content != ""


def test_for_prompt_explains_an_empty_result():
    text = _build().query("what is the weather tomorrow?").for_prompt()
    assert text.startswith("Nothing in memory matched this question.\nNot loaded")
    assert "- positions (59 chars, not loaded)" in text


def test_for_prompt_names_absent_sections():
    text = _build().query("what does the client prefer?").for_prompt()
    assert text.startswith("Not in memory: client.")


def test_adapters_pass_the_explanation_to_the_model():
    from deepcq.integrations.ternary import LangChainMemoryAdapter, ToolContextProvider
    assert ToolContextProvider(_build()).get_context("what is the weather tomorrow?").startswith("Nothing in memory")
    out = LangChainMemoryAdapter(_build()).load_memory_variables({"input": "what is the weather tomorrow?"})
    assert next(iter(out.values())).startswith("Nothing in memory")


# --- 0.5.1: word families are opt-in everywhere; reload check never looks clean unrun ---

def test_locate_word_families_switch():
    from deepcq import locate
    chunks = ["the trim was for concentration", "weather is fine"]
    assert locate(chunks, "how concentrated?") == []
    assert [c.index for c in locate(chunks, "how concentrated?", word_families=True)] == [0]


def test_plan_compaction_word_families_switch():
    turns = ["concentration was too high", "x", "y", "z"]
    assert plan_compaction(turns, "concentrated", keep_recent=1).relevant == []
    assert plan_compaction(turns, "concentrated", keep_recent=1, word_families=True).relevant == [0]


def test_search_archive_word_families_switch():
    archive = ["the trim was for concentration"]
    assert ContextTools(_build(), archive=lambda: archive).search_archive("concentrated").startswith("No archived")
    on = ContextTools(_build(), archive=lambda: archive, search_word_families=True)
    assert on.search_archive("concentrated").startswith("[0]")


def test_health_report_skips_reload_check_without_tool_contexts():
    cq = _build()
    cq.track_usage = True
    cq.reset_usage()
    cq.query("why did we trim AAPL?")
    report = cq.health_report(min_queries=1)
    assert report.reloaded_after_omit == {}
    assert any(s.startswith("reloads: no ContextTools context") for s in report.skipped)
    ContextTools(cq).context("why did we trim AAPL?")
    assert not any(s.startswith("reloads:") for s in cq.health_report(min_queries=1).skipped)
    cq.reset_usage()
    assert any(s.startswith("reloads:") for s in cq.health_report(min_queries=1).skipped)
