"""Read-only context tools for an agent whose model manages its own context.

The agent finds the memory relevant to a question the way Claude Code finds
the code to edit: it gets a first selection (query()), sees what else is
stored (list_sections), greps memory with a few words or a regex
(search_memory), and reads what is relevant (load_section, whole or in
parts). The model judges relevance to the question's intent and chooses
what to search for, in any language; deepcq finds and returns text,
deterministically, and reports back how the model used the tools.

Every tool reads; none writes, edits, compacts or archives memory. That
stays with the agent and its memory system. No model is called, and
nothing here changes how query() scores or selects: the same memory and
question give the same content as query() does.

Example::

    tools = ContextTools(cq)
    ctx = tools.context("what is our AAPL position?")
    system_prompt = f"{tools.instructions()}\\n\\nMemory:\\n{ctx.text}"
    tool_defs = tools.specs("anthropic")
    # when the model calls a tool:
    reply = tools.handle(call.name, call.input)
"""
from __future__ import annotations

import logging
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Callable, Sequence

from .core import DeepCQ, _UNSET
from .locate import locate
from .result import NetSaving, QueryResult
from .search import SearchResult, memory_units, search_memory
from .sections import split_sections

logger = logging.getLogger("deepcq")

_FORMATS = ("generic", "anthropic", "openai")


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
    Read-only tools over one DeepCQ: `list_sections`, `search_memory`,
    `load_section` and, when an `archive` is given, `search_archive`. Use one instance per
    conversation: it remembers the last context it built, so a load can be
    counted as "after omission" or "while included".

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
    ) -> None:
        if search_max_results < 1 or search_max_hits < 1:
            raise ValueError("search_max_results and search_max_hits must be >= 1")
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
        # Counts of what this instance did, by kind (see stats()).
        self._stats: Counter[str] = Counter()
        self._last_included: set[str] | None = None
        self._last_reloaded: set[str] = set()
        self._records: list[ReloadRecord] = []

    # -- context -------------------------------------------------------------

    def context(
        self, query: str, max_chars: int | None = _UNSET, **query_kwargs  # type: ignore[assignment]
    ) -> ToolContext:
        """
        query() plus a note: what memory lacks (gap_note), which sections and
        entries were left out, and how to load one. When the note makes the
        prompt no smaller than all of memory, that is logged and counted as
        "no_net_saving". `max_chars` and other keywords go to query().
        """
        cq = self.cq
        kwargs = dict(query_kwargs)
        if max_chars is not _UNSET:
            kwargs["max_chars"] = max_chars
        result = cq.query(query, **kwargs)
        self._stats["context"] += 1
        cq._tool_contexts += 1

        content = result.content
        included = set(result.sections_included)
        gap_text = result.gap_note()

        self._last_included = included
        self._last_reloaded = set()
        if self.record_queries:
            self._records.append(ReloadRecord(query=query, included=sorted(included)))

        note_parts = [gap_text] if gap_text else []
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

    # -- tools ---------------------------------------------------------------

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

    def load_section(self, name: str, offset: int | None = None, limit: int | None = None) -> str:
        """
        One section's or entry's stored text, by any name search_memory()
        shows ("positions", "notes:client", "cache:quote:NVDA", "history:2"),
        case-insensitively, then by section-name prefix. `offset` (1-based
        line) and `limit` (lines) read part of it, with line numbers as
        search_memory() reports them. An unknown name is logged and counted
        as "tool_miss"; a line range outside the text as "tool_bad_call".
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
            return "\n".join([f"{name}, lines {start}-{end} of {len(lines)}:", *lines[start - 1:end]])
        self._stats["load"] += 1
        self._count_reload(text)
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
        into an error reply.
        """
        result = search_memory(
            self.cq, terms=terms, pattern=pattern, whole_words=whole_words,
            context=context, max_hits=self.search_max_hits, unit=section,
        )
        self._stats["memory_search"] += 1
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
                lines.append(f"    line {hit.line - len(hit.before) + k}: {text}")
            lines.append(f"- {hit.unit}, line {hit.line}: {hit.text}")
            for k, text in enumerate(hit.after):
                lines.append(f"    line {hit.line + 1 + k}: {text}")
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
        question needs with these tools. Fixed text, so it caches well."""
        return (
            "Memory below was selected for the question and may be incomplete. Decide "
            "yourself what the question needs. If something is missing, use "
            f"{self.list_name} to see what is stored and {self.grep_name} to find where a topic "
            "is mentioned: search for the words memory would use, other forms of them, "
            "synonyms and related terms, in memory's language, and search again if the first "
            f"search misses. Then read only the relevant parts with {self.load_name}. Don't "
            "assume memory lacks something until a search has found nothing."
        )

    def stats(self) -> dict[str, int]:
        """What this instance did: context, list, load, load_part,
        load_miss, memory_search, memory_search_empty, memory_search_capped,
        search (archive), search_empty (archive), bad_call."""
        return dict(self._stats)

    def reload_log(self) -> list[ReloadRecord]:
        """Per context, the declared sections loaded after it had left them
        out. Raises RuntimeError unless record_queries=True."""
        if not self.record_queries:
            raise RuntimeError("reload_log needs ContextTools(record_queries=True)")
        return [replace(r, included=list(r.included), reloaded_after_omit=list(r.reloaded_after_omit))
                for r in self._records]


def _int_or_none(value) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise ValueError("expected a whole number")
    try:
        return int(value)
    except (TypeError, ValueError):
        raise ValueError(f"expected a whole number, got {value!r}") from None
