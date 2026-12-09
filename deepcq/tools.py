"""Context tools for an agent whose model manages its own context, and,
with writable=True, edits memory.

The agent finds the memory relevant to a question the way Claude Code finds
the code to edit: it gets a first selection (query()), sees what else is
stored (list_sections), greps memory with a few words or a regex
(search_memory), and reads what is relevant (load_section, whole or in
parts). The model judges relevance to the question's intent and chooses
what to search for, in any language; deepcq finds and returns text,
deterministically, and reports back how the model used the tools.

With writable=True the model can also change sectioned state text, the way
Claude Code edits a file: replace one section (replace_section) or one
piece of text (edit_memory), and the integrator can apply a model's whole
sectioned output (apply_sections()). One rule holds for every write: a
model may only overwrite what it has read. The instance's ReadLedger records
every line the tools showed the model, and a change that would remove a
line it never saw is refused. deepcq never decides what to write and never
saves anything: the integrator saves what changes() returns. Notes,
reference data, the cache and history are never written.

No model is called, and nothing here changes how query() scores or selects:
the same memory and question give the same content as query() does.

Example::

    tools = ContextTools(cq)
    ctx = tools.context("what is our AAPL position?")
    system_prompt = f"{tools.instructions()}\\n\\nMemory:\\n{ctx.text}"
    tool_defs = tools.specs("anthropic")
    # when the model calls a tool:
    reply = tools.handle(call.name, call.input)
"""
from __future__ import annotations

import functools
import logging
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Callable, Sequence

from .core import DeepCQ, _UNSET
from .editing import (
    PREAMBLE, ApplyResult, ChangeSummary, RefusedWrite, WriteUnit, append_block, build_block,
    build_preamble, find_all, find_unit, header_line_of, splice, write_units,
)
from .ledger import ReadLedger, is_content_line, lost_lines, normalize_line
from .locate import locate
from .result import NetSaving, QueryResult
from .schema import validate_max_chars
from .search import (
    SearchResult, context_line, hit_line, memory_units, search_memory, strip_search_prefixes,
)
from .sections import split_sections

logger = logging.getLogger("deepcq")

_FORMATS = ("generic", "anthropic", "openai")
# Longest excerpt of an unread line quoted back in a refusal.
_QUOTE_CHARS = 80


def _locked(method):
    """Run the method under the DeepCQ's lock, shared by every ContextTools
    on it: several agents (threads) may edit one memory, and a write's
    read-modify-write of a state entry must not interleave with another's.
    The app's own cq.state.set() calls don't take it."""
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self.cq._lock:
            return method(self, *args, **kwargs)
    return wrapper


@dataclass
class _Outcome:
    """What one section write did (internal)."""
    kind: str               # "replaced" | "added" | "deleted" | "unchanged" | "refused" | "refused_new"
    unit: str               # the section's name
    header: str             # its header's name; "" for the preamble
    before: int = 0         # lines before and after
    after: int = 0
    refused: RefusedWrite | None = None


def _line_count(text: str) -> int:
    return text.count("\n") + 1 if text else 0


def _content_lines(text: str) -> list[str]:
    """The content lines of `text`, normalized, in order."""
    return [normalize_line(line) for line in text.split("\n") if is_content_line(line)]


@dataclass
class ToolContext:
    """What ContextTools.context() built for one model call."""
    text: str            # put this in the prompt: content, then note
    content: str         # the memory part of `text`
    note: str            # gaps, what was left out and how to load it ("" if nothing)
    result: QueryResult  # the underlying query() result, unchanged
    net: NetSaving       # saving once the note is counted


@dataclass
class ReloadRecord:
    """One context and the declared sections the model loaded after it.
    Kept only with ContextTools(record_queries=True), since it holds the
    query text. Review before using it as calibration data: a reload shows
    the model wanted a section, not that the answer needed it."""
    query: str
    included: list[str]
    reloaded_after_omit: list[str] = field(default_factory=list)


class ContextTools:
    """
    Tools over one DeepCQ: `list_sections`, `search_memory`, `load_section`,
    `search_archive` when an `archive` is given, and `replace_section` and
    `edit_memory` when `writable`. Use one instance per conversation: it
    remembers the last context it built, so a load can be counted as "after
    omission" or "while included", and what the model has read (`ledger`),
    so a write can be refused when it would remove what the model never saw.

    writable:
        Add the write tools (default False: the tools, specs and
        instructions are exactly those of 0.5.1). See replace_section(),
        edit_memory(), apply_sections() and changes().
    write_key:
        The state entry the write tools edit. None (default): any state
        entry; a section is found in the entry holding its header. Set it
        when one entry holds a whole sectioned document; new sections are
        then appended to that entry.
    allow_new_entries:
        Without write_key, a new section would become a new state entry
        named after it: a key the model chose. False (default): such a
        section is refused, logged and counted as
        "write_refused_new_section". True: it is added, and
        changes().new_entries lists the keys, so check them before using a
        key as a file name or path.

    archive:
        Optional callable returning the items to search (e.g. earlier turns
        or tool results the agent archived). deepcq searches them with
        locate() and never stores them.
    When nothing in memory matches, query() returns no content (unless
    the schema sets fallback_include_all=True); the note then says so and
    lists every stored section and entry, so the model loads what it needs.
    search_word_families:
        Passed to locate() for search_archive (default False).
    search_max_hits:
        At most this many matching lines per search_memory call; the reply
        says how many more there were.
    max_note_entries:
        At most this many notes/reference entries are named in the note
        (the rest are summarised as a count); list_sections() names all.
    record_queries:
        Keep a ReloadRecord (query text included) per context that was
        followed by loads; see reload_log(). Off by default.
    """

    def __init__(
        self,
        cq: DeepCQ,
        archive: Callable[[], Sequence[str]] | None = None,
        record_queries: bool = False,
        search_max_results: int = 5,
        search_max_chars: int | None = None,
        search_threshold: float = 0.3,
        search_word_families: bool = False,
        max_note_entries: int = 20,
        search_max_hits: int = 30,
        list_name: str = "list_sections",
        load_name: str = "load_section",
        search_name: str = "search_archive",
        grep_name: str = "search_memory",
        writable: bool = False,
        write_key: str | None = None,
        allow_new_entries: bool = False,
        replace_name: str = "replace_section",
        edit_name: str = "edit_memory",
    ) -> None:
        if search_max_results < 1 or search_max_hits < 1:
            raise ValueError("search_max_results and search_max_hits must be >= 1")
        if write_key is not None and (not isinstance(write_key, str) or not write_key):
            raise ValueError("write_key must be a non-empty string or None")
        names = [list_name, load_name, grep_name]
        names += [search_name] if archive is not None else []
        names += [replace_name, edit_name] if writable else []
        if len(set(names)) != len(names):
            raise ValueError(f"tool names must differ, got {names}")
        self.cq = cq
        self.archive = archive
        self.record_queries = record_queries
        self.search_max_results = search_max_results
        self.search_max_chars = search_max_chars
        self.search_threshold = search_threshold
        self.search_word_families = search_word_families
        self.max_note_entries = max_note_entries
        self.search_max_hits = search_max_hits
        self.list_name, self.load_name, self.search_name = list_name, load_name, search_name
        self.grep_name = grep_name
        self.writable = writable
        self.write_key = write_key
        self.allow_new_entries = allow_new_entries
        self.replace_name, self.edit_name = replace_name, edit_name
        # What the model has been shown (see ReadLedger). Always on: it only
        # affects writes.
        self.ledger = ReadLedger()
        # Counts of what this instance did, by kind (see stats()).
        self._stats: Counter[str] = Counter()
        self._last_included: set[str] | None = None
        self._last_reloaded: set[str] = set()
        self._records: list[ReloadRecord] = []
        # Writes: each written entry's text before this instance first wrote
        # it (None: it didn't exist), what was done, and what was refused.
        self._originals: dict[str, str | None] = {}
        self._ops: list[str] = []
        self._refused: list[RefusedWrite] = []

    # -- context -------------------------------------------------------------

    @_locked
    def context(
        self, query: str, max_chars: int | None = _UNSET,  # type: ignore[assignment]
        include_preamble: bool = False, **query_kwargs,
    ) -> ToolContext:
        """
        query() plus a note: what memory lacks (gap_note), which sections and
        entries were left out, and how to load one. When the note makes the
        prompt no smaller than all of memory, that is logged and counted as
        "no_net_saving". `max_chars` and other keywords go to query().

        `include_preamble`: put the state text before the first header (a
        title, date or byline, never in query()'s content) first in the
        content. It counts against the budget: query() gets what is left. A
        preamble that doesn't fit is left out, counted as "budget_cut" and
        named in the note.

        Every line of the content is marked as read in `ledger`.
        """
        cq = self.cq
        kwargs = dict(query_kwargs)
        if max_chars is not _UNSET:
            kwargs["max_chars"] = max_chars
        preamble = self._preamble_text() if include_preamble else ""
        preamble_left_out = False
        if preamble:
            budget = cq.schema.max_chars if max_chars is _UNSET else max_chars
            validate_max_chars(budget)
            if budget is not None:
                if len(preamble) + 1 >= budget:
                    preamble_left_out = True
                    total = cq._count_fallback("budget_cut")
                    logger.warning(
                        "deepcq: context budget max_chars=%d left out the text before the first "
                        "header (%d chars) (process total budget_cut: %d)", budget, len(preamble), total,
                    )
                else:
                    kwargs["max_chars"] = budget - len(preamble) - 1
        result = cq.query(query, **kwargs)
        self._stats["context"] += 1
        cq._tool_contexts += 1

        content = result.content
        if preamble and not preamble_left_out and preamble not in content:
            content = f"{preamble}\n{content}" if content else preamble
        self.ledger.mark(content)
        included = set(result.sections_included)
        gap_text = result.gap_note()

        self._last_included = included
        self._last_reloaded = set()
        if self.record_queries:
            self._records.append(ReloadRecord(query=query, included=sorted(included)))

        note_parts = [gap_text] if gap_text else []
        if preamble_left_out:
            note_parts.append(
                f'The text before the first section ({len(preamble):,} chars) was left out: it '
                f'doesn\'t fit the context budget. Load it with {self.load_name}(name="{PREAMBLE}").'
            )
        omitted = self._omitted_lines(result, content)
        if omitted:
            note_parts.append("\n".join([
                "Not loaded (ask for any of these by name):", *omitted,
                f'Load one with {self.load_name}(name="<name>"), or find where something is '
                f'mentioned with {self.grep_name}(terms="<words>").',
            ]))
        note = "\n\n".join(note_parts)
        text = f"{content}\n\n{note}" if content and note else (content or note)

        original = result.metrics.original_chars
        saved = original - len(content)
        overhead = len(text) - len(content)
        net = NetSaving(
            saved_chars=saved, overhead_chars=overhead, net_chars=saved - overhead,
            regressed=overhead > 0 and saved - overhead <= 0,
        )
        if net.regressed:
            total = cq._count_fallback("no_net_saving")
            logger.warning(
                "deepcq: context note (%d chars) cancels the filtering saving (%d chars); the "
                "prompt is no smaller than all memory (process total no_net_saving: %d)",
                overhead, saved, total,
            )
        return ToolContext(text=text, content=content, note=note, result=result, net=net)

    def _omitted_lines(self, result: QueryResult, content: str) -> list[str]:
        lines = []
        for info in result.sections.values():
            if info.status in ("absent", "included"):
                continue
            line = f"- {info.name} ({info.chars:,} chars)"
            if info.description:
                line += f": {info.description}"
            lines.append(line)
        entries = []
        for name in self.cq.entry_names():
            text = self.cq.get_section(name) or ""
            if text and text not in content:
                entries.append(f"- {name} ({len(text):,} chars)")
        if len(entries) > self.max_note_entries:
            more = len(entries) - self.max_note_entries
            entries = entries[: self.max_note_entries] + [f"- … and {more} more ({self.list_name} lists all)"]
        return lines + entries

    def _preamble_text(self) -> str:
        """The state text before the first header, as load_section("state")
        returns it; "" when it holds no letter or digit."""
        state = self.cq.state
        text = state.as_text()
        preamble = split_sections(text, self.cq.schema, fences=state._fence_scan(text)).preamble.strip("\n")
        return preamble if is_content_line(preamble) else ""

    # -- tools ---------------------------------------------------------------

    @_locked
    def list_sections(self) -> str:
        """Every stored section and entry with its size, description and
        whether the last context included it. Loads no content."""
        cq = self.cq
        tier_texts = cq._tier_texts()
        lines = []
        for sec in cq.schema.sections:
            size = len("\n".join(cq._section_pieces(sec, tier_texts)))
            if not size:
                continue
            loaded = self._last_included is not None and sec in self._last_included
            line = f"- {sec} ({'in context' if loaded else f'{size:,} chars, not loaded'})"
            desc = cq.schema.descriptions.get(sec)
            if desc:
                line += f": {desc}"
            lines.append(line)
        for name in cq.entry_names():
            lines.append(f"- {name} ({len(cq.get_section(name) or ''):,} chars)")
        self._stats["list"] += 1
        if not lines:
            return "Memory is empty."
        return "\n".join(["Memory sections:", *lines])

    @_locked
    def load_section(self, name: str, offset: int | None = None, limit: int | None = None) -> str:
        """
        One section's or entry's stored text, by any name search_memory()
        shows ("positions", "notes:client", "cache:quote:NVDA", "history:2"),
        case-insensitively, then by section-name prefix. `offset` (1-based
        line) and `limit` (lines) read part of it, with line numbers as
        search_memory() reports them. An unknown name is logged and counted
        as "tool_miss"; a line range outside the text as "tool_bad_call".
        The lines returned are marked as read in `ledger`.
        """
        cq = self.cq
        wanted = name.strip().lower()
        text = next((t for n, t in memory_units(cq) if n.lower() == wanted), None)
        if text is None:
            text = cq.get_section(name)
        if text is None:
            self._stats["load_miss"] += 1
            total = cq._count_fallback("tool_miss")
            logger.warning(
                "deepcq: %s asked for a section memory doesn't hold (process total tool_miss: %d)",
                self.load_name, total,
            )
            names = [s for s in cq.schema.sections if cq._section_pieces(s, cq._tier_texts())]
            names += cq.entry_names()
            return f"No memory section or entry named {name!r}. Stored: {', '.join(names) or 'nothing'}."
        if offset is not None or limit is not None:
            lines = text.split("\n")
            start = 1 if offset is None else offset
            if start < 1 or start > len(lines) or (limit is not None and limit < 1):
                total = cq._count_fallback("tool_bad_call")
                logger.warning("deepcq: %s asked for lines outside the text (process total "
                               "tool_bad_call: %d)", self.load_name, total)
                self._stats["bad_call"] += 1
                return f"Error: {name!r} has {len(lines)} lines; offset must be 1 to {len(lines)} and limit >= 1."
            end = len(lines) if limit is None else min(len(lines), start + limit - 1)
            self._stats["load_part"] += 1
            self._count_reload(text)
            self.ledger.mark("\n".join(lines[start - 1:end]))
            return "\n".join([f"{name}, lines {start}-{end} of {len(lines)}:", *lines[start - 1:end]])
        self._stats["load"] += 1
        self._count_reload(text)
        self.ledger.mark(text)
        return text

    def _count_reload(self, text: str) -> None:
        cq = self.cq
        split = split_sections(text, cq.schema)
        canonical = {s.lower(): s for s in cq.schema.sections}
        section = canonical.get(split.sections[0].name.lower()) if split.sections else None
        if section is not None and self._last_included is not None and section not in self._last_reloaded:
            self._last_reloaded.add(section)
            omitted = section not in self._last_included
            cq._note_reload(section, after_omission=omitted)
            if omitted and self.record_queries and self._records:
                self._records[-1].reloaded_after_omit.append(section)

    @_locked
    def search_memory(
        self,
        terms: str | None = None,
        pattern: str | None = None,
        whole_words: bool = False,
        context: int = 0,
        section: str | None = None,
    ) -> str:
        """
        Grep memory: the lines matching `terms` (deepcq builds the regex
        from the words, see search.build_search_pattern) or `pattern` (a
        regex), as "unit, line N: text", with the regex that ran, which
        units are already in the context, and how many hits were cut.
        Raises ValueError for a bad pattern or argument; handle() turns that
        into an error reply. The hits and context lines shown whole are
        marked as read in `ledger`; lines shortened to fit are not, and are
        counted in stats() as "ledger_skipped_shortened".
        """
        result = search_memory(
            self.cq, terms=terms, pattern=pattern, whole_words=whole_words,
            context=context, max_hits=self.search_max_hits, unit=section,
        )
        self._stats["memory_search"] += 1
        skipped = 0
        for hit in result.hits:
            first = hit.line - len(hit.before)
            for k, text in enumerate([*hit.before, hit.text, *hit.after]):
                if first + k in hit.shortened_lines:
                    skipped += 1
                else:
                    self.ledger.mark(text)
        if skipped:
            self._stats["ledger_skipped_shortened"] += skipped
        return self._render_search(result)

    def _render_search(self, result: SearchResult) -> str:
        shown = result.pattern if len(result.pattern) <= 200 else result.pattern[:200] + "…"
        if not result.hits:
            self._stats["memory_search_empty"] += 1
            logger.info("deepcq: %s found no line (%d units searched)", self.grep_name, result.units_searched)
            return (
                f"No lines match (pattern: {shown}; {result.units_searched} sections and entries "
                "searched). Try other forms of the words, word stems, synonyms, related terms, "
                "or the language memory is written in."
            )
        lines = [
            f"{result.total_hits} matching line(s) in {len(result.units_with_hits)} of "
            f"{result.units_searched} sections and entries (pattern: {shown}):"
        ]
        for hit in result.hits:
            for k, text in enumerate(hit.before):
                lines.append(context_line(hit.line - len(hit.before) + k, text))
            lines.append(hit_line(hit.unit, hit.line, hit.text))
            for k, text in enumerate(hit.after):
                lines.append(context_line(hit.line + 1 + k, text))
        if result.truncated:
            self._stats["memory_search_capped"] += 1
            lines.append(
                f"Showing {len(result.hits)} of {result.total_hits}. Search more narrowly, or "
                f'limit to one section with section="<name>".'
            )
        loaded = self._last_included or set()
        in_context = [u for u in result.units_with_hits if u in loaded]
        if in_context:
            lines.append(f"Already in the context: {', '.join(in_context)}.")
        lines.append(
            f'Read one with {self.load_name}(name="<name>"), or part of a long one with '
            "offset and limit."
        )
        return "\n".join(lines)

    @_locked
    def search_archive(self, query: str) -> str:
        """The archived items most relevant to `query` (locate() over
        archive()), as "[index] text" lines. Needs `archive`."""
        if self.archive is None:
            raise RuntimeError("search_archive needs ContextTools(archive=...)")
        items = list(self.archive())
        found = locate(
            items, query, confidence_threshold=self.search_threshold,
            max_candidates=self.search_max_results, max_chars=self.search_max_chars,
            word_families=self.search_word_families,
        )
        self._stats["search"] += 1
        if not found:
            self._stats["search_empty"] += 1
            logger.info("deepcq: %s found no archived item for the query (%d searched)",
                        self.search_name, len(items))
            return f"No archived item matched ({len(items)} searched)."
        return "\n".join(f"[{c.index}] {c.text}" for c in found)

    # -- writes (writable=True) ------------------------------------------------

    @_locked
    def replace_section(self, name: str, text: str) -> str:
        """
        Tool: replace one state section with `text`, delete it (`text` ""),
        or add it when no section has that name. Returns the reply for the
        model.

        - `name` is the section's exact name as load_section() and
          search_memory() show it ("X", "X#2" for a second copy, "state" for
          the text before the first header), case-insensitive. No prefix
          matching.
        - `text` may start with the section's header; without one, the
          stored header is kept (or a new one is made).
        - The read rule: a replacement or delete that would remove a content
          line the model hasn't read (see `ledger`) is refused, memory is
          left unchanged, and the refusal is logged and counted as
          "write_refused_unread".
        - Text outside the section is kept byte for byte, including the
          section's trailing blank lines.
        Raises ValueError for a call that can't be applied (another
        section's header in `text`, a name that can't be a header, deleting
        a section that doesn't exist); handle() turns that into an error
        reply.
        """
        self._require_writable()
        out = self._write_section(name, text)
        self._record(out)
        if out.kind == "refused":
            return self._refusal_reply(out.refused)
        if out.kind == "refused_new":
            return (f"Error: memory has no section named {out.unit!r}, and these tools can't add "
                    f"sections. Use the name of an existing section; {self.list_name} lists them.")
        label = "the text before the first section" if out.unit == PREAMBLE else repr(out.unit)
        if out.kind == "replaced":
            return f"Replaced {label}: {out.before} line(s) → {out.after}."
        if out.kind == "added":
            return f"Added section {label} ({out.after} line(s))."
        if out.kind == "deleted":
            return f"Deleted {label} ({out.before} line(s))."
        return f"No change: {label} already holds this text."

    @_locked
    def edit_memory(self, old_text: str, new_text: str, section: str | None = None) -> str:
        """
        Tool: replace `old_text` with `new_text` ("" deletes it) in state
        text. `old_text` must occur exactly once in the write_key entry, in
        `section` when given, or else in all state entries; it isn't
        subject to the read rule, since the model quotes what it removes.

        - Not found: reply with an error, logged and counted as "edit_miss".
        - Found more than once: reply asking for more surrounding text,
          counted as "edit_ambiguous".
        - Models copy lines from search_memory output. When `old_text` only
          matches once the "- NAME, line N: " and "    line N: " prefixes
          are removed, that match is used (the same prefixes are removed
          from `new_text`), counted as "edit_prefix_stripped".
        """
        self._require_writable()
        cq = self.cq
        if not old_text:
            raise ValueError("old_text is empty")
        entries, all_units = self._units()
        units = self._in_scope(all_units)
        if section is not None:
            unit = find_unit(units, section)
            if unit is None:
                self._stats["edit_miss"] += 1
                total = cq._count_fallback("tool_miss")
                logger.warning("deepcq: %s named a section memory doesn't hold (process total tool_miss: %d)",
                               self.edit_name, total)
                names = [u.name for u in units if u.name != PREAMBLE or u.end > u.start]
                return f"Error: no section named {section!r}. Sections: {', '.join(names) or 'none'}."
            regions = [(unit.entry, unit.start, unit.end)]
        elif self.write_key is not None:
            regions = [(self.write_key, 0, len(entries.get(self.write_key, "")))]
        else:
            regions = [(key, 0, len(text)) for key, text in entries.items()]

        def matches(needle: str) -> list[tuple[str, int]]:
            return [(key, pos) for key, start, end in regions
                    for pos in find_all(entries.get(key, ""), needle, start, end)]

        hits = matches(old_text)
        stripped = False
        if not hits:
            alt_old = strip_search_prefixes(old_text)
            if alt_old and alt_old != old_text:
                alt_hits = matches(alt_old)
                if alt_hits:
                    hits, stripped = alt_hits, True
                    old_text, new_text = alt_old, strip_search_prefixes(new_text)
        where = f" in {section!r}" if section is not None else ""
        if not hits:
            self._stats["edit_miss"] += 1
            total = cq._count_fallback("edit_miss")
            logger.warning("deepcq: %s found no exact match for old_text (process total edit_miss: %d)",
                           self.edit_name, total)
            return (
                f"Error: {self.edit_name} found no exact match for old_text{where}. Copy the text "
                f"exactly as {self.load_name} shows it, without the \"name, line N:\" prefixes of "
                f"{self.grep_name}, or replace the whole section with {self.replace_name}."
            )
        if len(hits) > 1:
            self._stats["edit_ambiguous"] += 1
            total = cq._count_fallback("edit_ambiguous")
            logger.warning("deepcq: %s got old_text that occurs %d times (process total edit_ambiguous: %d)",
                           self.edit_name, len(hits), total)
            return (f"Error: old_text appears {len(hits)} times{where}. Add surrounding text so it "
                    "appears exactly once.")
        if stripped:
            self._stats["edit_prefix_stripped"] += 1
            total = cq._count_fallback("edit_prefix_stripped")
            logger.warning(
                "deepcq: %s matched old_text only without search_memory line prefixes; used that "
                "match (process total edit_prefix_stripped: %d)", self.edit_name, total,
            )
        key, pos = hits[0]
        unit = self._unit_at(all_units, key, pos)
        label = PREAMBLE if unit is None else unit.name
        if old_text == new_text:
            self._stats["write_unchanged"] += 1
            return f"No change: new_text is the same as old_text in {label!r}."
        text = entries[key]
        self._store(key, text[:pos] + new_text + text[pos + len(old_text):], entries)
        self.ledger.mark(old_text)
        self.ledger.mark(new_text)
        before, after = _line_count(old_text), _line_count(new_text)
        self._stats["edit"] += 1
        self._ops.append(f"edited {before} line(s) → {after} in {label!r}")
        if unit is not None and unit.header:
            cq._note_write(unit.header, refused=False)
        reply = f"Edited {label!r}: {before} line(s) → {after}."
        if stripped:
            reply += f" (Matched after removing the {self.grep_name} line prefixes.)"
        return reply

    @_locked
    def apply_sections(self, text: str) -> ApplyResult:
        """
        Apply a model's whole sectioned output (e.g. a document it returned
        as its final answer) section by section, under the read rule. Never
        raises on the model's text: what can't be applied is collected.

        - The text before the first header: unchanged when each of its
          content lines is already in memory; otherwise it replaces "state".
        - A section whose content lines equal the stored ones: unchanged.
        - Any other section: replace_section() semantics. A refusal is
          collected in `refused`, and memory keeps the stored section.
        - A section memory doesn't hold is added.
        - A stored section the text doesn't mention is kept: leaving a
          section out never deletes it.
        - Empty memory: the text becomes the write_key entry as given.
          Without write_key there is nowhere to put it: ValueError (an
          integrator error, not a problem with the model's text).
        """
        self._require_writable()
        cq = self.cq
        self._stats["apply_sections"] += 1
        result = ApplyResult()
        entries = cq.state.as_dict()
        target_text = (entries.get(self.write_key, "") if self.write_key is not None
                       else "\n".join(entries.values()))
        split = split_sections(text, cq.schema)
        if not target_text.strip():
            if self.write_key is None:
                raise ValueError("apply_sections on empty memory needs ContextTools(write_key=...): "
                                 "there is no state entry to put the text in")
            self._store(self.write_key, text, entries)
            self.ledger.mark(text)
            if is_content_line(split.preamble):
                result.added.append(PREAMBLE)
            for sec in split.sections:
                result.added.append(sec.name)
                cq._note_write(sec.name, refused=False)
            self._stats["add"] += len(result.added)
            self._ops.append(f"added {len(result.added)} section(s) to empty memory")
            return result

        preamble_lines = [normalize_line(l) for l in split.preamble.split("\n") if is_content_line(l)]
        if preamble_lines:
            held = {normalize_line(l) for l in target_text.split("\n") if is_content_line(l)}
            if all(line in held for line in preamble_lines):
                result.unchanged.append(PREAMBLE)
            else:
                self._apply_one(PREAMBLE, split.preamble, result)

        counts: dict[str, int] = {}
        for sec in split.sections:
            k = sec.name.lower()
            counts[k] = counts.get(k, 0) + 1
            name = sec.name if counts[k] == 1 else f"{sec.name}#{counts[k]}"
            entries, units = self._units()
            unit = find_unit(self._in_scope(units), name)
            if unit is None and counts[k] > 1:
                # A further copy of a header in the output, beyond the copies
                # memory holds: added as written.
                self._apply_one(sec.name, sec.text, result, force_add=True)
                continue
            if unit is not None and (_content_lines(entries[unit.entry][unit.start:unit.end])
                                     == _content_lines(sec.text)):
                result.unchanged.append(name)
                continue
            self._apply_one(name, sec.text, result)
        return result

    def _apply_one(self, name: str, text: str, result: ApplyResult, force_add: bool = False) -> None:
        try:
            out = self._write_section(name, text, force_add=force_add)
        except ValueError as exc:
            result.failed[name] = str(exc)
            total = self.cq._count_fallback("tool_bad_call")
            logger.warning("deepcq: apply_sections couldn't apply %s: %s (process total tool_bad_call: %d)",
                           self._label(name, name), exc, total)
            return
        self._record(out)
        if out.kind == "refused":
            result.refused.append(out.refused)
        elif out.kind == "refused_new":
            result.failed[name] = ("memory has no such section, and new sections can't be added "
                                   "without write_key or allow_new_entries=True")
        elif out.kind == "added":
            result.added.append(out.unit)
        elif out.kind in ("replaced", "deleted"):
            result.replaced.append(out.unit)
        else:
            result.unchanged.append(out.unit)

    @_locked
    def changes(self) -> ChangeSummary:
        """What this instance's writes changed. The integrator saves
        `entries` (state entry key -> new text) when `changed`; deepcq
        never saves anything itself."""
        current = self.cq.state.as_dict()
        entries = {
            key: current.get(key, "") for key, original in self._originals.items()
            if current.get(key, "") != (original or "")
        }
        return ChangeSummary(
            changed=bool(entries),
            entries=entries,
            text=None if self.write_key is None else current.get(self.write_key, ""),
            original_chars=sum(len(o or "") for o in self._originals.values()),
            chars=sum(len(current.get(key, "")) for key in self._originals),
            ops=list(self._ops),
            refused=list(self._refused),
            new_entries=[key for key, original in self._originals.items()
                         if original is None and key in entries],
        )

    # -- write internals --

    def _require_writable(self) -> None:
        if not self.writable:
            raise RuntimeError("the write tools need ContextTools(writable=True)")

    def _units(self) -> tuple[dict[str, str], list[WriteUnit]]:
        """The state entries and every writable section in them, numbered
        as load_section() names them. The preamble ("state") is that of the
        write_key entry, or of the first entry."""
        entries = self.cq.state.as_dict()
        preamble_entry = self.write_key if self.write_key is not None else next(iter(entries), None)
        return entries, write_units(entries, self.cq.schema, preamble_entry)

    def _in_scope(self, units: list[WriteUnit]) -> list[WriteUnit]:
        return units if self.write_key is None else [u for u in units if u.entry == self.write_key]

    @staticmethod
    def _unit_at(units: list[WriteUnit], entry: str, pos: int) -> WriteUnit | None:
        """The section of `entry` holding position `pos` (its preamble when
        before the first header), or None."""
        found = None
        for unit in units:
            if unit.entry != entry:
                continue
            if unit.name == PREAMBLE:
                if pos < unit.span_end:
                    return unit
            elif unit.start <= pos:
                found = unit
        return found

    def _write_section(self, name: str, text: str, force_add: bool = False) -> _Outcome:
        """Replace, delete or add one section. `force_add` adds a further
        copy of an existing header (apply_sections only)."""
        cq = self.cq
        name = name.strip()
        if not name:
            raise ValueError("name is empty")
        delete = not text.strip()
        entries, all_units = self._units()
        unit = None if force_add else find_unit(self._in_scope(all_units), name)
        if (unit is None and not force_add and self.write_key is not None
                and find_unit(all_units, name) is not None):
            raise ValueError(f"section {name!r} is in a state entry these tools don't edit")
        if unit is None and name.lower() == PREAMBLE:
            # No entry holds a preamble yet: insert one.
            unit = WriteUnit(PREAMBLE, "", self.write_key or next(iter(entries), PREAMBLE), 0, 0, 0)

        if unit is None:
            if delete:
                raise ValueError(f"memory has no section named {name!r} to delete")
            if self.write_key is None and not self.allow_new_entries:
                # The new entry's key would be the model's choice.
                return _Outcome("refused_new", name, "")
            block = build_block(cq.schema, text, name, None)
            header = split_sections(block, cq.schema).sections[0].name
            key = self.write_key if self.write_key is not None else header
            self._store(key, append_block(entries.get(key, ""), block), entries)
            self.ledger.mark(block)
            return _Outcome("added", header, header, 0, _line_count(block))

        entry_text = entries.get(unit.entry, "")
        old = entry_text[unit.start:unit.end]
        if delete:
            new = ""
        elif unit.name == PREAMBLE:
            new = build_preamble(cq.schema, text)
        else:
            new = build_block(cq.schema, text, unit.header, header_line_of(entry_text, unit))
        if new == old:
            return _Outcome("unchanged", unit.name, unit.header, _line_count(old), _line_count(new))
        unread = self.ledger.unread(lost_lines(old, new))
        if unread:
            refused = RefusedWrite(unit=unit.name, unread=unread, text=text)
            return _Outcome("refused", unit.name, unit.header, refused=refused)
        self._store(unit.entry, splice(entry_text, unit, new), entries)
        self.ledger.mark(new)
        return _Outcome("deleted" if not new else "replaced", unit.name, unit.header,
                        _line_count(old), _line_count(new))

    def _store(self, key: str, text: str, entries: dict[str, str]) -> None:
        """Write one state entry, remembering its text before this
        instance's first write (for changes())."""
        if key not in self._originals:
            self._originals[key] = entries.get(key)
        self.cq.state.set(key, text)

    def _record(self, out: _Outcome) -> None:
        """Count one section write: stats, ops, section usage, and for a
        refusal the fallback count and a log record."""
        cq = self.cq
        label = "the preamble" if out.unit == PREAMBLE else repr(out.unit)
        if out.kind == "refused":
            self._refused.append(out.refused)
            self._stats["write_refused"] += 1
            if out.header:
                cq._note_write(out.header, refused=True)
            total = cq._count_fallback("write_refused_unread")
            logger.warning(
                "deepcq: refused to replace %s: it would remove %d line(s) the model has not read "
                "(process total write_refused_unread: %d)",
                self._label(out.unit, out.header), len(out.refused.unread), total,
            )
        elif out.kind == "refused_new":
            self._stats["add_refused"] += 1
            total = cq._count_fallback("write_refused_new_section")
            logger.warning(
                "deepcq: refused to add a section as a new state entry: its key would be the "
                "model's choice (ContextTools(allow_new_entries=False)) (process total "
                "write_refused_new_section: %d)", total,
            )
        elif out.kind == "unchanged":
            self._stats["write_unchanged"] += 1
        else:
            self._stats[{"replaced": "replace", "added": "add", "deleted": "delete"}[out.kind]] += 1
            self._ops.append(f"{out.kind} {label}")
            if out.header:
                cq._note_write(out.header, refused=False)

    def _label(self, unit: str, header: str) -> str:
        """A section for a log record: its name when the schema declares it
        (or with log_query_text), since other names come from memory."""
        if unit == PREAMBLE:
            return "the preamble"
        declared = {s.lower() for s in self.cq.schema.sections}
        if self.cq.log_query_text or header.strip().lower() in declared:
            return repr(unit)
        return "an undeclared section"

    def _refusal_reply(self, refused: RefusedWrite) -> str:
        first = refused.unread[0][1].strip()
        if len(first) > _QUOTE_CHARS:
            first = first[:_QUOTE_CHARS] + "…"
        return (
            f"Error: {self.replace_name} refused for {refused.unit!r}: it would remove "
            f"{len(refused.unread)} line(s) you have not read in this conversation (first: {first!r}). "
            f'Read the section with {self.load_name}(name="{refused.unit}") and try again, or '
            f"change only specific text with {self.edit_name}."
        )

    # -- function calling ------------------------------------------------------

    def specs(self, format: str = "generic") -> list[dict]:
        """Tool definitions for the model. Fixed for a given schema and
        options (no memory content in them), so they cache well.
        format: "generic" (name/description/parameters), "anthropic"
        (input_schema) or "openai" ({"type": "function", ...})."""
        if format not in _FORMATS:
            raise ValueError(f"format must be one of {_FORMATS}")
        sections = ", ".join(self.cq.schema.sections)
        tools = [
            (self.list_name,
             "List the memory sections and entries that are stored, with their sizes, "
             "descriptions and whether they are in the context. Loads no content. Use it to "
             "see what memory holds before searching or loading.",
             {"type": "object", "properties": {}}),
            (self.grep_name,
             "Search all of memory for the lines that mention something, like grep. Use it to "
             "find which sections are relevant to the question before loading them. Give "
             "`terms`: the words to look for, not a sentence. Each word also matches other "
             "endings of itself (\"concentrat\" finds \"concentration\"), figures and "
             "identifiers match exactly (\"10-K\", \"12.4%\"), quoted phrases match as a "
             "phrase. A short word matches longer words that start with it (\"plan\" also "
             "finds \"plane\"); set whole_words to avoid that. Works in any language: use the "
             "language memory is written in. If a search misses, search again with other "
             "forms, word stems, synonyms or related terms (for concentration, also weight, "
             "exposure, limit). Or give `pattern`: your own regular expression, "
             "case-insensitive, e.g. for compound words (\"kündigung\\w*\" finds "
             "\"Kündigungsfrist\"). Returns matching lines as \"name, line N: text\".",
             {"type": "object",
              "properties": {
                  "terms": {"type": "string", "description": "Words, figures or quoted phrases to find"},
                  "pattern": {"type": "string", "description": "A regular expression, instead of terms"},
                  "whole_words": {"type": "boolean", "description": "Match whole words only"},
                  "context": {"type": "integer", "description": "Lines to show around each hit (0-3)"},
                  "section": {"type": "string", "description": "Search only this section or entry"},
              }}),
            (self.load_name,
             "Read one memory section or entry, by a name list_sections or search_memory "
             f"shows. Declared sections: {sections}. Entries are named notes:<key>, "
             "reference:<key>, cache:<key> or history:<n>. Load only what the question "
             "needs. For a long one, read part with offset (first line, 1-based, as "
             "search_memory numbers them) and limit (number of lines).",
             {"type": "object",
              "properties": {
                  "name": {"type": "string", "description": "Section or entry name"},
                  "offset": {"type": "integer", "description": "First line to read (1-based)"},
                  "limit": {"type": "integer", "description": "Number of lines to read"},
              },
              "required": ["name"]}),
        ]
        if self.archive is not None:
            tools.append((
                self.search_name,
                "Search archived items (earlier turns and results) for ones relevant to a "
                f"query. Returns up to {self.search_max_results} as [index] text.",
                {"type": "object",
                 "properties": {"query": {"type": "string", "description": "What to look for"}},
                 "required": ["query"]},
            ))
        if self.writable:
            tools.append((
                self.replace_name,
                "Replace one memory section with new text, delete it with empty text, or add a "
                "section under a new name. `name`: the section's exact name as "
                f"{self.list_name} or {self.grep_name} shows it (\"{PREAMBLE}\" is the text before "
                "the first section). `text`: the section's complete new content, with or without "
                "its header line. A replacement that would remove lines you have not read in this "
                f"conversation is refused: read the section with {self.load_name} first. To change "
                f"a few lines, use {self.edit_name}.",
                {"type": "object",
                 "properties": {
                     "name": {"type": "string", "description": "The section's exact name"},
                     "text": {"type": "string", "description": "Its complete new content; empty to delete it"},
                 },
                 "required": ["name", "text"]},
            ))
            tools.append((
                self.edit_name,
                "Change specific text in memory: `old_text`, copied exactly from "
                f"{self.load_name} or {self.grep_name} output, is replaced with `new_text` (empty "
                "to delete it). `old_text` must appear exactly once; if it appears more often, "
                "add surrounding lines. `section` limits the search to one section.",
                {"type": "object",
                 "properties": {
                     "old_text": {"type": "string", "description": "The exact text to replace"},
                     "new_text": {"type": "string", "description": "The text to put in its place"},
                     "section": {"type": "string", "description": "Look for old_text only in this section"},
                 },
                 "required": ["old_text", "new_text"]},
            ))
        out = []
        for name, description, params in tools:
            if format == "anthropic":
                out.append({"name": name, "description": description, "input_schema": params})
            elif format == "openai":
                out.append({"type": "function",
                            "function": {"name": name, "description": description, "parameters": params}})
            else:
                out.append({"name": name, "description": description, "parameters": params})
        return out

    @_locked
    def handle(self, name: str, arguments: dict | None = None) -> str:
        """Run one tool call by name and return its text reply. An unknown
        tool or a missing argument is logged, counted as "tool_bad_call",
        and answered with an error text the model can read."""
        args = arguments or {}
        try:
            if name == self.list_name:
                return self.list_sections()
            if name == self.load_name:
                return self.load_section(
                    str(args["name"]),
                    offset=_int_or_none(args.get("offset")), limit=_int_or_none(args.get("limit")),
                )
            if name == self.grep_name:
                terms, pattern = args.get("terms"), args.get("pattern")
                return self.search_memory(
                    terms=None if terms in (None, "") else str(terms),
                    pattern=None if pattern in (None, "") else str(pattern),
                    whole_words=bool(args.get("whole_words", False)),
                    context=_int_or_none(args.get("context")) or 0,
                    section=None if not args.get("section") else str(args["section"]),
                )
            if name == self.search_name and self.archive is not None:
                return self.search_archive(str(args["query"]))
            if name == self.replace_name and self.writable:
                return self.replace_section(_text_arg(args, "name"), _text_arg(args, "text"))
            if name == self.edit_name and self.writable:
                section = args.get("section")
                return self.edit_memory(
                    _text_arg(args, "old_text"), _text_arg(args, "new_text"),
                    section=None if section in (None, "") else _text_arg(args, "section"),
                )
            problem = f"unknown tool {name!r}"
        except KeyError as missing:
            problem = f"tool {name!r} is missing argument {missing}"
        except ValueError as exc:
            problem = f"tool {name!r}: {exc}"
        total = self.cq._count_fallback("tool_bad_call")
        logger.warning("deepcq: %s (process total tool_bad_call: %d)", problem, total)
        self._stats["bad_call"] += 1
        return f"Error: {problem}."

    # -- reporting -------------------------------------------------------------

    def instructions(self) -> str:
        """A short paragraph for the system prompt: how to find the memory a
        question needs with these tools, and with writable=True how to
        change it. Fixed text, so it caches well."""
        text = (
            "Memory below was selected for the question and may be incomplete. Decide "
            "yourself what the question needs. If something is missing, use "
            f"{self.list_name} to see what is stored and {self.grep_name} to find where a topic "
            "is mentioned: search for the words memory would use, other forms of them, "
            "synonyms and related terms, in memory's language, and search again if the first "
            f"search misses. Then read only the relevant parts with {self.load_name}. Don't "
            "assume memory lacks something until a search has found nothing."
        )
        if self.writable:
            text += (
                f" Change memory with {self.replace_name} or {self.edit_name}. Replace only "
                "sections you have read in this conversation; a replacement that removes lines "
                "you have not read is refused. Update a section in place under its existing "
                "name; never add a second copy of it."
            )
        return text

    def stats(self) -> dict[str, int]:
        """What this instance did: context, list, load, load_part,
        load_miss, memory_search, memory_search_empty, memory_search_capped,
        search (archive), search_empty (archive), bad_call; with the ledger,
        ledger_skipped_shortened; with writes, replace, add, delete, edit,
        write_unchanged, apply_sections, write_refused, add_refused, edit_miss,
        edit_ambiguous, edit_prefix_stripped. Counts only."""
        return dict(self._stats)

    def reload_log(self) -> list[ReloadRecord]:
        """Per context, the declared sections loaded after it had left them
        out. Raises RuntimeError unless record_queries=True."""
        if not self.record_queries:
            raise RuntimeError("reload_log needs ContextTools(record_queries=True)")
        return [replace(r, included=list(r.included), reloaded_after_omit=list(r.reloaded_after_omit))
                for r in self._records]


def _text_arg(args: dict, key: str) -> str:
    """A required text argument: KeyError when missing, ValueError when it
    isn't text (str(None) would store the word "None")."""
    value = args[key]
    if not isinstance(value, str):
        raise ValueError(f"{key} must be text, got {type(value).__name__}")
    return value


def _int_or_none(value) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError("expected a whole number")
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ValueError(f"expected a whole number, got {value!r}") from None
