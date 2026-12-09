"""0.5.2: write tools — a model may only overwrite what it has read."""
import json
import logging
import threading
from pathlib import Path

import pytest

from deepcq import (
    ApplyResult, ContextTools, DeepCQ, MemorySchema, fallback_counts, reset_fallback_counts,
)

MD = MemorySchema(sections=["Summary", "Timeline", "Actions"], section_header_format="## {name}")
BRACKET = MemorySchema(sections=["Summary", "Timeline", "Actions"])

# One entry holding a whole document, in each header format.
DOC = {
    "md": (
        "# Incident 42\n2026-12-01\n\n"
        "## Summary\nDatabase failover took 14 minutes.\n\n"
        "## Timeline\n| time | event |\n|---|---|\n| 02:10 | primary down |\n| 02:24 | replica promoted |\n\n"
        "## Actions\n- add a failover alarm\n"
    ),
    "bracket": (
        "Incident 42\n2026-12-01\n\n"
        "[Summary]\nDatabase failover took 14 minutes.\n\n"
        "[Timeline]\n02:10 primary down\n02:24 replica promoted\n\n"
        "[Actions]\n- add a failover alarm\n"
    ),
}
SCHEMAS = {"md": MD, "bracket": BRACKET}


def _doc(fmt="md", **kwargs):
    cq = DeepCQ(schema=SCHEMAS[fmt])
    cq.state.set("report", DOC[fmt])
    return cq, ContextTools(cq, writable=True, write_key="report", **kwargs)


def _per_section(**kwargs):
    """One state entry per section, as in the README."""
    cq = DeepCQ(schema=BRACKET)
    cq.state.set("Summary", "[Summary]\nDatabase failover took 14 minutes.")
    cq.state.set("Timeline", "[Timeline]\n02:10 primary down\n02:24 replica promoted")
    cq.state.set("Actions", "[Actions]\n- add a failover alarm")
    return cq, ContextTools(cq, writable=True, **kwargs)


def _header(fmt, name):
    return SCHEMAS[fmt].section_header_format.format(name=name)


# --- the read rule ------------------------------------------------------------------------

@pytest.mark.parametrize("fmt", ["md", "bracket"])
def test_replacing_an_unread_section_is_refused_until_it_is_loaded(fmt):
    reset_fallback_counts()
    cq, tools = _doc(fmt)
    tools.context("what was the failover summary?")
    before = cq.state.get("report")
    reply = tools.replace_section("Timeline", "02:10 primary down")
    assert reply.startswith("Error: replace_section refused for 'Timeline': it would remove")
    assert 'load_section(name="Timeline")' in reply
    assert cq.state.get("report") == before
    assert fallback_counts()["write_refused_unread"] == 1
    tools.load_section("Timeline")
    assert tools.replace_section("Timeline", "02:10 primary down").startswith("Replaced 'Timeline'")
    assert "replica promoted" not in cq.state.get("report")


def test_adding_lines_to_an_unread_section_is_allowed():
    cq, tools = _doc()
    tools.context("failover summary")
    old = cq.get_section("Timeline")
    assert tools.replace_section("Timeline", old + "\n| 02:30 | traffic restored |").startswith("Replaced")


def test_another_writers_new_line_is_protected():
    cq = DeepCQ(schema=BRACKET)
    cq.state.set("Actions", "[Actions]\n- add a failover alarm")
    a, b = ContextTools(cq, writable=True), ContextTools(cq, writable=True)
    a.load_section("Actions")
    b.load_section("Actions")
    b.replace_section("Actions", "- add a failover alarm\n- page the on-call (from B)")
    reply = a.replace_section("Actions", "- add a failover alarm\n- test failover monthly (from A)")
    assert reply.startswith("Error:") and "(from B)" in reply
    assert "(from B)" in cq.state.get("Actions")


# --- byte for byte ----------------------------------------------------------------------------

@pytest.mark.parametrize("fmt", ["md", "bracket"])
def test_replacing_one_section_keeps_every_other_byte(fmt):
    cq, tools = _doc(fmt)
    tools.load_section("Summary")
    old = cq.get_section("Summary")
    new_block = f"{_header(fmt, 'Summary')}\nFailover took 14 minutes; no data lost."
    tools.replace_section("Summary", "Failover took 14 minutes; no data lost.")
    assert cq.state.get("report") == DOC[fmt].replace(old, new_block)


def test_per_section_layout_writes_only_that_entry():
    cq, tools = _per_section()
    tools.load_section("Timeline")
    tools.replace_section("Timeline", "02:10 primary down")
    assert cq.state.get("Timeline") == "[Timeline]\n02:10 primary down"
    assert cq.state.get("Summary") == "[Summary]\nDatabase failover took 14 minutes."
    assert tools.changes().entries == {"Timeline": "[Timeline]\n02:10 primary down"}


# --- delete and add -----------------------------------------------------------------------------

@pytest.mark.parametrize("fmt", ["md", "bracket"])
def test_empty_text_deletes_a_read_section(fmt):
    cq, tools = _doc(fmt)
    tools.load_section("Timeline")
    assert tools.replace_section("Timeline", "").startswith("Deleted 'Timeline'")
    doc = cq.state.get("report")
    assert "Timeline" not in doc and "replica" not in doc
    assert f"{_header(fmt, 'Summary')}\nDatabase failover took 14 minutes.\n\n{_header(fmt, 'Actions')}" in doc


def test_deleting_an_unread_section_is_refused():
    cq, tools = _doc()
    assert tools.replace_section("Actions", "").startswith("Error: replace_section refused")
    assert "## Actions" in cq.state.get("report")


def test_new_name_with_write_key_appends_to_that_entry():
    cq, tools = _doc()
    assert tools.replace_section("Follow-ups", "- review in January") == "Added section 'Follow-ups' (2 line(s))."
    assert cq.state.get("report").endswith("- add a failover alarm\n\n## Follow-ups\n- review in January\n")


def test_new_name_without_write_key_is_refused_by_default():
    cq, tools = _per_section()
    reply = tools.replace_section("Risks", "[Risks]\n- alarm may be noisy")
    assert reply.startswith("Error: memory has no section named 'Risks'")
    assert "Risks" not in cq.state.sections()
    assert fallback_counts()["write_refused_new_section"] >= 1
    assert tools.stats()["add_refused"] == 1
    result = tools.apply_sections("[Risks]\n- alarm may be noisy")
    assert "Risks" in result.failed and not result.added
    assert tools.changes().new_entries == []


def test_new_name_without_write_key_is_a_new_entry():
    cq, tools = _per_section(allow_new_entries=True)
    tools.replace_section("Risks", "[Risks]\n- alarm may be noisy")
    assert tools.changes().new_entries == ["Risks"]
    assert cq.state.get("Risks") == "[Risks]\n- alarm may be noisy"
    assert "noisy" not in cq.query("is the alarm noisy?").content   # undeclared: query() never returns it
    assert cq.get_section("Risks") == "[Risks]\n- alarm may be noisy"


def test_a_name_that_only_resembles_a_section_is_a_new_section():
    cq, tools = _doc()
    tools.replace_section("Summary (re-audit #2)", "Failover took 15 minutes.")
    doc = cq.state.get("report")
    assert "## Summary\nDatabase failover took 14 minutes." in doc
    assert "## Summary (re-audit #2)\nFailover took 15 minutes." in doc


def test_preamble_name_inserts_or_replaces_the_text_before_the_first_header():
    cq = DeepCQ(schema=MD)
    cq.state.set("report", "## Summary\nok")
    tools = ContextTools(cq, writable=True, write_key="report")
    assert tools.replace_section("state", "# Incident 43").startswith("Replaced the text before the first section")
    assert cq.state.get("report") == "# Incident 43\n## Summary\nok"
    reply = tools.replace_section("state", "# Incident 43 (final)")
    assert reply.startswith("Replaced") and cq.state.get("report") == "# Incident 43 (final)\n## Summary\nok"


def test_second_copy_of_a_header_is_addressed_as_name_2():
    cq = DeepCQ(schema=MD)
    cq.state.set("report", "## Summary\nfirst\n## Summary\nsecond")
    tools = ContextTools(cq, writable=True, write_key="report")
    tools.load_section("Summary#2")
    tools.replace_section("Summary#2", "second, revised")
    assert cq.state.get("report") == "## Summary\nfirst\n## Summary\nsecond, revised"


# --- edit_memory --------------------------------------------------------------------------------

def test_edit_memory_replaces_a_unique_match():
    cq, tools = _doc()
    reply = tools.edit_memory("| 02:24 | replica promoted |", "| 02:24 | replica 2 promoted |")
    assert reply == "Edited 'Timeline': 1 line(s) → 1."
    assert "| 02:24 | replica 2 promoted |" in cq.state.get("report")


def test_edit_memory_ambiguous_and_missing():
    reset_fallback_counts()
    cq, tools = _doc()
    assert tools.edit_memory("02:", "03:").startswith("Error: old_text appears 2 times")
    assert tools.edit_memory("nothing like this", "x").startswith("Error: edit_memory found no exact match")
    assert tools.edit_memory("14 minutes", "x", section="Actions").startswith("Error: edit_memory found no")
    counts = fallback_counts()
    assert counts["edit_ambiguous"] == 1 and counts["edit_miss"] == 2
    assert cq.state.get("report") == DOC["md"]


def test_edit_memory_strips_search_prefixes():
    reset_fallback_counts()
    cq, tools = _doc()
    hit = next(l for l in tools.search_memory(terms="replica").split("\n") if l.startswith("- "))
    assert hit == "- Timeline, line 5: | 02:24 | replica promoted |"
    reply = tools.edit_memory(hit, "- Timeline, line 5: | 02:25 | replica promoted |")
    assert reply.endswith("(Matched after removing the search_memory line prefixes.)")
    assert "| 02:25 | replica promoted |" in cq.state.get("report")
    assert "line 5:" not in cq.state.get("report")
    assert fallback_counts()["edit_prefix_stripped"] == 1


def test_edit_memory_with_an_unknown_section():
    _, tools = _doc()
    assert tools.edit_memory("x", "y", section="Nope").startswith("Error: no section named 'Nope'")


# --- apply_sections -----------------------------------------------------------------------------

def test_apply_sections_applies_what_was_read_and_refuses_the_rest():
    cq, tools = _doc()
    tools.load_section("Summary")
    result = tools.apply_sections(
        "# Incident 42\n2026-12-01\n"
        "## Summary\nFailover took 14 minutes; no data lost.\n"
        "## Timeline\n| 02:10 | primary down |\n"
        "## Actions\n- add a failover alarm\n"
    )
    assert result.replaced == ["Summary"]
    assert result.unchanged == ["state", "Actions"]
    assert [r.unit for r in result.refused] == ["Timeline"]
    doc = cq.state.get("report")
    assert "no data lost" in doc and "| 02:24 | replica promoted |" in doc


def test_apply_sections_rebuild_from_fragments_keeps_the_stored_table():
    cq, tools = _doc()
    tools.context("failover summary")                  # Timeline is never shown
    rebuilt = DOC["md"].replace(
        "| time | event |\n|---|---|\n| 02:10 | primary down |\n| 02:24 | replica promoted |",
        "[truncated in source]",
    )
    result = tools.apply_sections(rebuilt)
    assert [r.unit for r in result.refused] == ["Timeline"]
    assert cq.state.get("report") == DOC["md"]
    assert tools.changes().changed is False


def test_apply_sections_adds_new_sections_and_never_deletes_missing_ones():
    cq, tools = _doc()
    result = tools.apply_sections("## Follow-ups\n- review in January")
    assert result.added == ["Follow-ups"] and result.refused == []
    assert "## Timeline" in cq.state.get("report")


def test_apply_sections_on_empty_memory():
    cq = DeepCQ(schema=MD)
    tools = ContextTools(cq, writable=True, write_key="report")
    result = tools.apply_sections("# New\n## Summary\nok")
    assert result == ApplyResult(added=["state", "Summary"])
    assert cq.state.get("report") == "# New\n## Summary\nok"
    with pytest.raises(ValueError, match="write_key"):
        ContextTools(DeepCQ(schema=MD), writable=True).apply_sections("## Summary\nok")


# --- fences -------------------------------------------------------------------------------------

def test_a_fenced_header_stays_inside_the_section_being_replaced():
    cq = DeepCQ(schema=MD)
    cq.state.set("report", "## Summary\nok\n## Actions\nrun:\n```md\n## Summary\nexample\n```\ndone")
    tools = ContextTools(cq, writable=True, write_key="report")
    tools.load_section("Actions")
    tools.replace_section("Actions", "nothing left to do")
    assert cq.state.get("report") == "## Summary\nok\n## Actions\nnothing left to do"


# --- bad calls ------------------------------------------------------------------------------------

@pytest.mark.parametrize("name, text, message", [
    ("Summary", "## Actions\nx", "starts with the header of 'Actions'"),
    ("Summary", "## Summary\nx\n## Actions\ny", "2 section headers"),
    ("Nope", "", "no section named 'Nope' to delete"),
    ("a\nb", "x", "one non-empty line"),
])
def test_bad_writes_are_error_replies(name, text, message):
    reset_fallback_counts()
    cq, tools = _doc()
    reply = tools.handle("replace_section", {"name": name, "text": text})
    assert reply.startswith("Error:") and message in reply
    assert fallback_counts()["tool_bad_call"] == 1
    assert cq.state.get("report") == DOC["md"]


def test_a_name_that_cant_be_a_bracket_header_is_refused():
    _, tools = _per_section(allow_new_entries=True)
    assert "can't be a section name" in tools.handle("replace_section", {"name": "a, b", "text": "x"})


def test_non_text_arguments_are_bad_calls():
    _, tools = _doc()
    assert tools.handle("replace_section", {"name": "Summary", "text": None}).startswith("Error:")
    assert tools.handle("edit_memory", {"old_text": "x"}).startswith("Error:")


def test_write_key_scope_refuses_sections_of_other_entries():
    cq = DeepCQ(schema=BRACKET)
    cq.state.set("report", "[Summary]\nok")
    cq.state.set("other", "[Actions]\n- a")
    tools = ContextTools(cq, writable=True, write_key="report")
    assert "these tools don't edit" in tools.handle("replace_section", {"name": "Actions", "text": "b"})


def test_tool_names_must_differ():
    with pytest.raises(ValueError, match="tool names must differ"):
        ContextTools(DeepCQ(schema=MD), writable=True, edit_name="search_memory")


# --- compatibility -------------------------------------------------------------------------------

GOLDEN = json.loads((Path(__file__).parent / "golden" / "tools_051.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("key", sorted(GOLDEN))
def test_read_only_tools_are_byte_identical_to_051(key):
    label, archive = key.split("/archive=")
    schema = MemorySchema(sections=["positions", "risk", "decisions"]) if label == "default" else \
        MemorySchema(sections=["Summary", "Risks"], section_header_format="## {name}")
    tools = ContextTools(DeepCQ(schema=schema), archive=(lambda: ["a"]) if archive == "True" else None)
    assert tools.instructions() == GOLDEN[key]["instructions"]
    for fmt, specs in GOLDEN[key]["specs"].items():
        assert tools.specs(fmt) == specs


def test_write_tools_are_unknown_when_not_writable():
    cq, _ = _doc()
    tools = ContextTools(cq)
    assert tools.handle("replace_section", {"name": "Summary", "text": "x"}) == "Error: unknown tool 'replace_section'."
    with pytest.raises(RuntimeError, match="writable=True"):
        tools.replace_section("Summary", "x")


def test_writable_specs_and_instructions():
    _, tools = _doc()
    names = [s["name"] for s in tools.specs("anthropic")]
    assert names == ["list_sections", "search_memory", "load_section", "replace_section", "edit_memory"]
    assert tools.instructions().endswith("never add a second copy of it.")
    assert "replace_section or edit_memory" in tools.instructions()


# --- context(include_preamble=True) ---------------------------------------------------------------

def test_include_preamble_puts_it_first_and_counts_it_against_the_budget():
    cq, tools = _doc()
    ctx = tools.context("failover summary", include_preamble=True, max_chars=80)
    assert ctx.content.startswith("# Incident 42\n2026-12-01\n## Summary")
    assert len(ctx.content) <= 80
    assert ctx.result.max_chars == 80 - len("# Incident 42\n2026-12-01") - 1
    assert tools.ledger.seen("2026-12-01")


def test_a_preamble_that_does_not_fit_is_left_out_counted_and_named():
    reset_fallback_counts()
    cq, tools = _doc()
    ctx = tools.context("failover summary", include_preamble=True, max_chars=20)
    assert not ctx.content.startswith("# Incident")
    assert "The text before the first section (24 chars) was left out" in ctx.note
    assert fallback_counts()["budget_cut"] >= 1


def test_without_include_preamble_the_content_is_query_content():
    cq, tools = _doc()
    assert tools.context("failover summary").content == cq.query("failover summary").content


# --- counters, usage and changes ---------------------------------------------------------------------

def test_counters_usage_and_health_report(caplog):
    cq, tools = _doc()
    with caplog.at_level(logging.WARNING, logger="deepcq"):
        tools.replace_section("Timeline", "x")          # refused
        tools.load_section("Actions")
        tools.replace_section("Actions", "- add a failover alarm\n- test monthly")
        tools.replace_section("Follow-ups", "- review")
        tools.edit_memory("14 minutes", "15 minutes")
    stats = tools.stats()
    assert stats["write_refused"] == 1 and stats["replace"] == 1
    assert stats["add"] == 1 and stats["edit"] == 1
    usage = cq.usage().sections
    assert usage["Timeline"].write_refused == 1
    assert usage["Actions"].written == 1 and usage["Summary"].written == 1
    report = cq.health_report(min_queries=1)
    assert report.write_refused == {"Timeline": 1}
    assert "writes refused (model replaced it without reading it?): Timeline (1x)" in report.summary()
    # Log records name declared sections and counts, never memory text.
    logged = " ".join(r.getMessage() for r in caplog.records)
    assert "'Timeline'" in logged and "replica promoted" not in logged and "02:10" not in logged


def test_changes_reports_changed_entries_and_ops():
    cq, tools = _doc()
    assert tools.changes().changed is False
    tools.load_section("Actions")
    tools.replace_section("Actions", "- add a failover alarm\n- test monthly")
    ch = tools.changes()
    assert ch.changed and set(ch.entries) == {"report"} and ch.text == cq.state.get("report")
    assert ch.ops == ["replaced 'Actions'"]
    assert ch.chars - ch.original_chars == len("\n- test monthly")


def test_a_write_is_seen_by_the_next_query():
    cq, tools = _doc()
    tools.load_section("Actions")
    tools.replace_section("Actions", "- add a failover alarm\n- rotate the pager")
    assert "rotate the pager" in tools.context("which actions involve the pager?").content


def test_concurrent_edits_do_not_interleave():
    cq = DeepCQ(schema=BRACKET)
    cq.state.set("Actions", "[Actions]\n" + "\n".join(f"- item {i}" for i in range(50)))
    tools = ContextTools(cq, writable=True)

    def edit(i):
        tools.edit_memory(f"- item {i}\n", f"- item {i} done\n")

    threads = [threading.Thread(target=edit, args=(i,)) for i in range(49)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert cq.state.get("Actions").count("done") == 49


def test_tools_on_one_deepcq_never_lose_each_others_edits():
    """Several agents, each with its own ContextTools, edit one document from
    threads: the DeepCQ's lock serializes their read-modify-writes."""
    import sys
    import threading
    cq = DeepCQ(schema=MD)
    cq.state.set("report", "## Log\nstart\n## Notes\nnone")
    agents = [ContextTools(cq, writable=True, write_key="report") for _ in range(8)]
    for tools in agents:
        tools.load_section("Log")
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        def work(i, tools):
            for k in range(25):
                assert tools.edit_memory("start", f"start\nagent {i} edit {k}").startswith("Edited")
        threads = [threading.Thread(target=work, args=(i, t)) for i, t in enumerate(agents)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        sys.setswitchinterval(interval)
    doc = cq.state.get("report")
    assert sum(f"agent {i} edit {k}" in doc for i in range(8) for k in range(25)) == 200
