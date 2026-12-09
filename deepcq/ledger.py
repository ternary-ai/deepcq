"""What the model has read in this conversation, so it may only overwrite
what it has read.

ContextTools keeps one ReadLedger per instance and feeds it everything it
shows the model: the context, loaded sections and search hits. Its write
tools refuse a change that would remove a line the ledger doesn't hold.
This applies to writes the principle deepcq applies to reads: select, don't
reconstruct. A model that was shown part of a document must not replace the
whole of it from the parts it saw.

- Lines are keyed by their text, with whitespace collapsed, not by line
  number: line numbers shift with every edit, the text doesn't. A line seen
  in one section therefore counts as seen wherever it appears. That matters
  only for repeated boilerplate ("- None", "TBD"), which costs little to
  lose.
- Only content lines count: a line with no letter or digit, in any script
  ("---", "|---|---|", a blank line), is ignored.
- The ledger holds memory text in process only. It is never logged and
  never part of stats().
"""
from __future__ import annotations

from collections import Counter
from typing import Iterable


def normalize_line(line: str) -> str:
    """A line as the ledger keys it: whitespace collapsed and stripped."""
    return " ".join(line.split())


def is_content_line(line: str) -> bool:
    """True when the line holds a letter or digit, in any script."""
    return any(c.isalnum() for c in line)


class ReadLedger:
    """The content lines shown to the model, by normalized text."""

    def __init__(self) -> None:
        self._seen: set[str] = set()

    def mark(self, text: str) -> None:
        """Record every content line of `text` as seen. Call it for anything
        shown to the model outside ContextTools, e.g. a prompt that held all
        of memory because it was short."""
        for line in text.split("\n"):
            if is_content_line(line):
                self._seen.add(normalize_line(line))

    def seen(self, line: str) -> bool:
        """True when the line was seen, or isn't a content line."""
        return not is_content_line(line) or normalize_line(line) in self._seen

    def unread(self, lines: Iterable[tuple[int, str]]) -> list[tuple[int, str]]:
        """The (line number, text) pairs whose content line wasn't seen."""
        return [(n, line) for n, line in lines if not self.seen(line)]

    def __len__(self) -> int:
        return len(self._seen)


def lost_lines(reference: str, new: str) -> list[tuple[int, str]]:
    """The content lines of `reference` that `new` no longer contains, as
    (1-based line number in `reference`, line). Lines compare with
    whitespace collapsed. Repeats count: a line present twice in
    `reference` and once in `new` is lost once (its later copy)."""
    kept = Counter(normalize_line(line) for line in new.split("\n") if is_content_line(line))
    lost: list[tuple[int, str]] = []
    for n, line in enumerate(reference.split("\n"), start=1):
        if not is_content_line(line):
            continue
        key = normalize_line(line)
        if kept[key] > 0:
            kept[key] -= 1
        else:
            lost.append((n, line))
    return lost
