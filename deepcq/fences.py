"""Fenced code blocks in stored memory text.

A header line inside a fenced block is code, not a section header: a
markdown example in a report, or a TOML snippet in a runbook, must not split
the section it sits in. scan_fences() finds the fenced spans; the schema and
split_sections() skip header lines inside them.

Rules, close to CommonMark:

- A fence opens on a line of 3 or more backticks or tildes, indented by at
  most 3 spaces. After a backtick run, the rest of the line may not contain a
  backtick, so "```code```" on one line is not a fence.
- It closes on a line of the same character, at least as long, indented by
  at most 3 spaces, with nothing after it but whitespace.
- A fence that never closes hides nothing: its opening line is ordinary
  text, so the headers after it still start sections. It is counted in
  FenceScan.unclosed, and query() reports it as the "unclosed_fence"
  fallback.
- In a tier built from several entries (state entries, notes), fences are
  found per entry: a fence never runs from one entry into the next.
"""
from __future__ import annotations

import bisect
import re
from dataclasses import dataclass
from typing import Sequence

# A line that could open or close a fence: the run of fence characters, then
# the rest of the line.
_FENCE_LINE = re.compile(r"^ {0,3}(`{3,}|~{3,})([^\n]*)$", re.MULTILINE)


@dataclass(frozen=True)
class FenceScan:
    """The fenced spans of one text: (start of the opening line, end of the
    closing line), in order. `unclosed` counts fences that never closed and
    were therefore ignored."""
    spans: tuple[tuple[int, int], ...] = ()
    unclosed: int = 0

    def inside(self, pos: int) -> bool:
        """True when `pos` lies in a fenced span (its fence lines included)."""
        if not self.spans:
            return False
        i = bisect.bisect_right(self.spans, pos, key=lambda span: span[0]) - 1
        return i >= 0 and pos < self.spans[i][1]


NO_FENCES = FenceScan()


def has_fence_marker(text: str) -> bool:
    """Cheap check: can `text` hold a fence at all?"""
    return "```" in text or "~~~" in text


def scan_fences(text: str) -> FenceScan:
    """The fenced spans of `text`, treated as one entry.

    Runs in O(n log n) for n fence-like lines, whatever the text: memory
    may hold text a model or a user wrote, and a scan that looked ahead
    from every unclosed opener would make many of them (```x lines that
    never close) cost seconds on every query."""
    if not text or not has_fence_marker(text):
        return NO_FENCES
    lines = list(_FENCE_LINE.finditer(text))
    # Lines that can close a fence, per fence character: their positions in
    # `lines`, run lengths, and the longest run at or after each of them.
    closer_at: dict[str, list[int]] = {"`": [], "~": []}
    closer_len: dict[str, list[int]] = {"`": [], "~": []}
    for j, m in enumerate(lines):
        if not m.group(2).strip():
            run = m.group(1)
            closer_at[run[0]].append(j)
            closer_len[run[0]].append(len(run))
    longest_from: dict[str, list[int]] = {}
    for char, lengths in closer_len.items():
        suffix = [0] * (len(lengths) + 1)
        for q in range(len(lengths) - 1, -1, -1):
            suffix[q] = max(lengths[q], suffix[q + 1])
        longest_from[char] = suffix

    spans: list[tuple[int, int]] = []
    unclosed = 0
    i = 0
    while i < len(lines):
        opener = lines[i]
        run, rest = opener.group(1), opener.group(2)
        char, length = run[0], len(run)
        if char == "`" and "`" in rest:
            i += 1
            continue
        positions, lengths = closer_at[char], closer_len[char]
        q = bisect.bisect_right(positions, i)
        if longest_from[char][q] < length:
            # Never closed: the opening line is ordinary text. Look for the
            # next opener after it.
            unclosed += 1
            i += 1
            continue
        # The first closer at least as long. The closers skipped here lie
        # before the next opener, so each is skipped once in the whole scan.
        while lengths[q] < length:
            q += 1
        close = positions[q]
        spans.append((opener.start(), lines[close].end()))
        i = close + 1
    return FenceScan(spans=tuple(spans), unclosed=unclosed) if spans or unclosed else NO_FENCES


def scan_fence_parts(parts: Sequence[str], sep: str = "\n") -> FenceScan:
    """The fenced spans of `sep.join(parts)`, found in each part on its own,
    so no fence runs from one part into the next."""
    spans: list[tuple[int, int]] = []
    unclosed = 0
    offset = 0
    for part in parts:
        scan = scan_fences(part)
        spans.extend((start + offset, end + offset) for start, end in scan.spans)
        unclosed += scan.unclosed
        offset += len(part) + len(sep)
    return FenceScan(spans=tuple(spans), unclosed=unclosed) if spans or unclosed else NO_FENCES
