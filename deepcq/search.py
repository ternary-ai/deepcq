"""Grep over memory: find the lines that mention something, in any tier.

This is the search an agent uses the way Claude Code greps a codebase: look
for a few words, read the hits, try other words, then load what is relevant.
The agent's model judges relevance and picks the words (synonyms, word
stems, other languages); deepcq finds the lines, deterministically.

Two ways to search:

- `terms`: the words to look for. deepcq builds the regex from them, as it
  does for query() (see build_search_pattern()): each word also matches
  other endings of itself, figures and identifiers match exactly, and
  terms in scripts written without spaces (Chinese, Japanese, Thai) match
  anywhere. No language rules are involved, so it works in any language.
- `pattern`: the agent's own regular expression.

Matching is by line, case-insensitive. Each hit names the unit it is in, a
section ("positions"), an entry ("notes:client", "reference:benchmark",
"cache:quote:NVDA") or a turn ("history:2"), and a 1-based line number
within the unit's text as load_section()/get_section() return it.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .anchors import _anchor_regex, extract_literal_anchors
from .sections import split_sections

if TYPE_CHECKING:
    from .core import DeepCQ

logger = logging.getLogger("deepcq")

# A word: a letter, then letters/digits, in any script (as tokens.py).
_WORD = re.compile(r"[^\W\d_][^\W_]*")
# Scripts written without spaces between words: a term in them matches as a
# substring, since there are no word boundaries to anchor on.
_NO_SPACE_SCRIPTS = re.compile(
    "[぀-ヿ㐀-䶿一-鿿豈-﫿฀-๿຀-໿က-႟ក-៿]"
)
# A word matches when it starts with the term's root and ends within this
# many more letters: "Kündigung" finds "Kündigungen", "concentrat" finds
# "concentration", but "limit" doesn't find "limitlessness".
MAX_EXTRA_LETTERS = 5
# Roots keep at least this many letters when a longer term is trimmed.
_MIN_ROOT = 5
MAX_PATTERN_CHARS = 300
# Nested quantifiers ("(a+)+", "(\w*)*") can make a regex run for minutes.
_NESTED_QUANTIFIER = re.compile(r"\([^()]*[+*][^()]*\)\s*[+*{]")


@dataclass
class SearchHit:
    unit: str                 # section, entry ("notes:client") or turn ("history:2")
    line: int                 # 1-based, in the unit's text as load_section() returns it
    text: str                 # the line, shortened around the match if long
    matched: list[str] = field(default_factory=list)   # what the pattern matched, in order
    before: list[str] = field(default_factory=list)    # context lines above
    after: list[str] = field(default_factory=list)     # context lines below
    # Line numbers (as `line` counts them) of the hit and context lines that
    # were cut to max_line_chars: the model didn't see those lines whole.
    shortened_lines: list[int] = field(default_factory=list)


@dataclass
class SearchResult:
    pattern: str              # the regex that was run (generated from terms, or given)
    hits: list[SearchHit]     # in memory order, at most max_hits
    total_hits: int           # matching lines before the max_hits cap
    units_searched: int
    units_with_hits: list[str] = field(default_factory=list)  # all, also past the cap

    @property
    def truncated(self) -> bool:
        return self.total_hits > len(self.hits)


def hit_line(unit: str, line: int, text: str) -> str:
    """A search hit as ContextTools.search_memory() renders it."""
    return f"- {unit}, line {line}: {text}"


def context_line(line: int, text: str) -> str:
    """A context line around a hit, as ContextTools.search_memory() renders it."""
    return f"    line {line}: {text}"


# The prefixes hit_line() and context_line() put before memory text. Models
# copy lines from search output into edits; the write tools strip these.
SEARCH_PREFIX_RE = re.compile(r"^(?:- [^\n]+?, line \d+: |    line \d+: )", re.MULTILINE)


def strip_search_prefixes(text: str) -> str:
    """`text` without the search-output prefixes at the start of its lines."""
    return SEARCH_PREFIX_RE.sub("", text)


def _word_pattern(word: str, whole_words: bool) -> str:
    if _NO_SPACE_SCRIPTS.search(word):
        return re.escape(word)
    if whole_words:
        return rf"(?<!\w){re.escape(word)}(?!\w)"
    trim = min(2, len(word) - _MIN_ROOT) if len(word) > _MIN_ROOT else 0
    root = word[: len(word) - trim]
    return rf"(?<!\w){re.escape(root)}\w{{0,{MAX_EXTRA_LETTERS + trim}}}(?!\w)"


def build_search_pattern(terms: str, whole_words: bool = False) -> re.Pattern[str]:
    """
    The regex search_memory() runs for `terms`, built from the terms
    themselves (deepcq's dynamic regex, as for query()):

    - figures, identifiers and quoted phrases ("10-K", "12.4%", "position
      limit" in quotes) match exactly, with the same boundaries as query()
      anchors: "10" never matches "100" or "10-K";
    - each other word matches at a word start and may continue by up to
      MAX_EXTRA_LETTERS letters; a word over 5 letters also drops up to its
      last 2, so other endings match both ways ("Kündigungen" finds
      "Kündigung", "concentrated" finds "concentration"). `whole_words`
      matches exact words only;
    - a word in a script without spaces (Chinese, Japanese, Thai) matches
      anywhere.

    Case-insensitive. No language rules: the agent supplies the words, in
    whatever language memory is written in.
    """
    anchors = extract_literal_anchors(terms)
    alternatives = [_anchor_regex(anchor).pattern for anchor in anchors]
    # Words that aren't part of an anchor.
    rest = terms
    for anchor in anchors:
        rest = rest.replace(anchor, " ")
    rest = re.sub(r"[\"'“”]", " ", rest)
    for word in dict.fromkeys(w.lower() for w in _WORD.findall(rest)):
        if len(word) >= 2 or _NO_SPACE_SCRIPTS.search(word):
            alternatives.append(_word_pattern(word, whole_words))
    if not alternatives:
        raise ValueError("search terms hold no word, figure or identifier to look for")
    ordered = sorted(dict.fromkeys(alternatives), key=lambda p: (-len(p), p))
    return re.compile("|".join(f"(?:{p})" for p in ordered), re.IGNORECASE)


def compile_user_pattern(pattern: str) -> re.Pattern[str]:
    """An agent-written regex, case-insensitive. Raises ValueError when it
    is empty, too long, uses nested quantifiers, or doesn't compile."""
    if not pattern or not pattern.strip():
        raise ValueError("pattern is empty")
    if len(pattern) > MAX_PATTERN_CHARS:
        raise ValueError(f"pattern is longer than {MAX_PATTERN_CHARS} characters")
    if _NESTED_QUANTIFIER.search(pattern):
        raise ValueError("pattern has a nested quantifier such as (a+)+; write it without one")
    try:
        return re.compile(pattern, re.IGNORECASE)
    except re.error as exc:
        raise ValueError(f"pattern is not a valid regular expression: {exc}") from None


def memory_units(cq: "DeepCQ") -> list[tuple[str, str]]:
    """Every searchable unit of memory as (name, text), in a fixed order:
    state sections (as stored; declared or not, a second copy of a header
    as "name#2", text before the first header as "state"), then notes and
    reference entries, cache entries, history turns. Each text is what
    get_section(name) returns for it."""
    units: list[tuple[str, str]] = []
    state_text = cq.state.as_text()
    split = split_sections(state_text, cq.schema, fences=cq.state._fence_scan(state_text))
    if split.preamble.strip():
        units.append(("state", split.preamble.strip("\n")))
    seen: dict[str, int] = {}
    for section in split.sections:
        key = section.name.lower()
        seen[key] = seen.get(key, 0) + 1
        name = section.name if seen[key] == 1 else f"{section.name}#{seen[key]}"
        units.append((name, section.text))
    for name in cq.entry_names():
        units.append((name, cq.get_section(name) or ""))
    for key, value in cq.cache.items():
        units.append((f"cache:{key}", f"[cache:{key}]\n{value}"))
    for i, turn in enumerate(cq.history.turns(), start=1):
        units.append((f"history:{i}", f"{turn.role.upper()}: {turn.text}"))
    return units


def _shorten(line: str, match: re.Match[str], max_chars: int) -> str:
    if len(line) <= max_chars:
        return line
    half = max(0, (max_chars - (match.end() - match.start())) // 2)
    start = max(0, match.start() - half)
    end = min(len(line), start + max_chars)
    start = max(0, end - max_chars)
    return ("…" if start else "") + line[start:end] + ("…" if end < len(line) else "")


def search_memory(
    cq: "DeepCQ",
    terms: str | None = None,
    pattern: str | None = None,
    whole_words: bool = False,
    context: int = 0,
    max_hits: int = 30,
    max_line_chars: int = 300,
    unit: str | None = None,
) -> SearchResult:
    """
    Lines of memory matching `terms` (deepcq builds the regex, see
    build_search_pattern()) or `pattern` (your own regex), in memory order.
    Give exactly one of the two. `context` adds up to 3 lines above and
    below each hit; `unit` limits the search to one section or entry
    (exact name, case-insensitive). At most `max_hits` hits are returned;
    `total_hits` counts all of them.
    """
    if (terms is None) == (pattern is None):
        raise ValueError("give exactly one of terms or pattern")
    if not 0 <= context <= 3:
        raise ValueError("context must be between 0 and 3")
    if max_hits < 1 or max_line_chars < 20:
        raise ValueError("max_hits must be >= 1 and max_line_chars >= 20")
    regex = build_search_pattern(terms, whole_words) if terms is not None else compile_user_pattern(pattern)

    units = memory_units(cq)
    if unit is not None:
        units = [(n, t) for n, t in units if n.lower() == unit.strip().lower()]
    hits: list[SearchHit] = []
    total = 0
    with_hits: list[str] = []
    for name, text in units:
        lines = text.split("\n")
        found = False
        for i, line in enumerate(lines):
            matches = list(regex.finditer(line))
            matches = [m for m in matches if m.group(0)]
            if not matches:
                continue
            total += 1
            found = True
            if len(hits) < max_hits:
                first = max(0, i - context)
                last = min(len(lines), i + 1 + context)
                hits.append(SearchHit(
                    unit=name,
                    line=i + 1,
                    text=_shorten(line, matches[0], max_line_chars),
                    matched=list(dict.fromkeys(m.group(0) for m in matches)),
                    before=[l[:max_line_chars] for l in lines[first:i]],
                    after=[l[:max_line_chars] for l in lines[i + 1:last]],
                    shortened_lines=[k + 1 for k in range(first, last) if len(lines[k]) > max_line_chars],
                ))
        if found:
            with_hits.append(name)
    return SearchResult(
        pattern=regex.pattern, hits=hits, total_hits=total,
        units_searched=len(units), units_with_hits=with_hits,
    )
