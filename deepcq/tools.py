"""Read-only context tools for an agent whose model manages its own context.

deepcq selects what memory reaches the context. When the model also manages
that context (it can inspect what exists, load what was left out, search
an archive), it needs tools to do so. ContextTools provides them on top of
a DeepCQ instance, and reports back how the model used them.

Every tool reads; none writes, edits, compacts or archives memory. That
stays with the agent and its memory system. No model is called, and
nothing here changes how query() scores or selects: the same memory and
question give the same context as query() does, apart from the
map-only fallback described in ContextTools.context().

Example::

    tools = ContextTools(cq)
    ctx = tools.context("what is our AAPL position?")
    system_prompt = f"Memory:\\n{ctx.text}"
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
    map_only: bool = False  # the include-all fallback was replaced by the section map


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
    Read-only tools over one DeepCQ: `list_sections`, `load_section` and,
    when an `archive` is given, `search_archive`. Use one instance per
    conversation: it remembers the last context it built, so a load can be
    counted as "after omission" or "while included".

    archive:
        Optional callable returning the items to search (e.g. earlier turns
        or tool results the agent archived). deepcq searches them with
        locate() and never stores them.
    unfiltered_fallback:
        False (default): when nothing in memory matches the question, put
        the section map in the context instead of all of memory, so the
        model loads what it needs. Logged and counted as "fallback_map_only".
        True: return query()'s include-all fallback unchanged.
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
        unfiltered_fallback: bool = False,
        record_queries: bool = False,
        search_max_results: int = 5,
        search_max_chars: int | None = None,
        search_threshold: float = 0.3,
        max_note_entries: int = 20,
        list_name: str = "list_sections",
        load_name: str = "load_section",
        search_name: str = "search_archive",
    ) -> None:
        if search_max_results < 1:
            raise ValueError("search_max_results must be >= 1")
        self.cq = cq
        self.archive = archive
        self.unfiltered_fallback = unfiltered_fallback
        self.record_queries = record_queries
        self.search_max_results = search_max_results
        self.search_max_chars = search_max_chars
        self.search_threshold = search_threshold
        self.max_note_entries = max_note_entries
        self.list_name, self.load_name, self.search_name = list_name, load_name, search_name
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

        map_only = result.fallback_used and not self.unfiltered_fallback
        if map_only:
            total = cq._count_fallback("fallback_map_only")
            logger.warning(
                "deepcq: no memory matched; ContextTools put the section map in the context "
                "instead of all memory (process total fallback_map_only: %d)", total,
            )
            content = ""
            included: set[str] = set()
            gap_text = replace(result, fallback_used=False).gap_note()
        else:
            content = result.content
            included = set(result.sections_included)
            gap_text = result.gap_note()

        self._last_included = included
        self._last_reloaded = set()
        if self.record_queries:
            self._records.append(ReloadRecord(query=query, included=sorted(included)))

        note_parts = [gap_text] if gap_text else []
        omitted = self._omitted_lines(result, content, map_only)
        if omitted:
            note_parts.append("\n".join([
                "Not loaded (ask for any of these by name):", *omitted,
                f'Load one with {self.load_name}(name="<name>").',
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
        return ToolContext(text=text, content=content, note=note, result=result, net=net, map_only=map_only)

    def _omitted_lines(self, result: QueryResult, content: str, map_only: bool) -> list[str]:
        lines = []
        for info in result.sections.values():
            if info.status == "absent" or (info.status == "included" and not map_only):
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

    def load_section(self, name: str) -> str:
        """One section's or entry's stored text, by name (case-insensitive,
        then prefix) or as "notes:<key>" / "reference:<key>". An unknown
        name is logged and counted as "tool_miss"."""
        cq = self.cq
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
        self._stats["load"] += 1
        split = split_sections(text, cq.schema)
        canonical = {s.lower(): s for s in cq.schema.sections}
        section = canonical.get(split.sections[0].name.lower()) if split.sections else None
        if section is not None and self._last_included is not None and section not in self._last_reloaded:
            self._last_reloaded.add(section)
            omitted = section not in self._last_included
            cq._note_reload(section, after_omission=omitted)
            if omitted and self.record_queries and self._records:
                self._records[-1].reloaded_after_omit.append(section)
        return text

    def search_archive(self, query: str) -> str:
        """The archived items most relevant to `query` (locate() over
        archive()), as "[index] text" lines. Needs `archive`."""
        if self.archive is None:
            raise RuntimeError("search_archive needs ContextTools(archive=...)")
        items = list(self.archive())
        found = locate(
            items, query, confidence_threshold=self.search_threshold,
            max_candidates=self.search_max_results, max_chars=self.search_max_chars,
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
             "List the memory sections and entries that are stored, with their sizes and "
             "whether they are in the context. Loads no content.",
             {"type": "object", "properties": {}}),
            (self.load_name,
             "Load one memory section or entry that is stored but not in the context. "
             f"Declared sections: {sections}. Other entries are named notes:<key> or "
             "reference:<key>. Names match case-insensitively, sections also by prefix.",
             {"type": "object",
              "properties": {"name": {"type": "string", "description": "Section or entry name"}},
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
                return self.load_section(str(args["name"]))
            if name == self.search_name and self.archive is not None:
                return self.search_archive(str(args["query"]))
            problem = f"unknown tool {name!r}"
        except KeyError as missing:
            problem = f"tool {name!r} is missing argument {missing}"
        total = self.cq._count_fallback("tool_bad_call")
        logger.warning("deepcq: %s (process total tool_bad_call: %d)", problem, total)
        self._stats["bad_call"] += 1
        return f"Error: {problem}."

    # -- reporting -------------------------------------------------------------

    def stats(self) -> dict[str, int]:
        """What this instance did: context, list, load, load_miss, search,
        search_empty, bad_call."""
        return dict(self._stats)

    def reload_log(self) -> list[ReloadRecord]:
        """Per context, the declared sections loaded after it had left them
        out. Raises RuntimeError unless record_queries=True."""
        if not self.record_queries:
            raise RuntimeError("reload_log needs ContextTools(record_queries=True)")
        return [replace(r, included=list(r.included), reloaded_after_omit=list(r.reloaded_after_omit))
                for r in self._records]
