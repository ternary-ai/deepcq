"""Applying a model's edits to sectioned state text.

The pure part of ContextTools(writable=True): find a section by name across
the state entries, build the block to store, and splice it into its entry
byte for byte. ContextTools adds the read rule (a model may only overwrite
what it has read), the counters and the tool replies.

Two layouts of the state tier are supported, and mixes of them:

- one entry per section: state.set("errors", "[errors]\\n...");
- one entry holding a whole sectioned document: state.set("report", doc).

A section is named as memory_units() and load_section() name it: "Name",
"Name#2" for a second copy of the header, and "state" for the text before
the first header. A state entry that doesn't start with a header is not part
of the previous entry's section when writing, although query() and
load_section() read the entries joined.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .schema import MemorySchema
from .sections import split_sections

# memory_units()' name for the text before the first header.
PREAMBLE = "state"


@dataclass
class RefusedWrite:
    """A replacement the read rule refused: memory was left unchanged."""
    unit: str                        # the section's name
    unread: list[tuple[int, str]]    # (line in the stored section, line) the model hadn't read
    text: str                        # the text the model wanted to store


@dataclass
class ApplyResult:
    """ContextTools.apply_sections(): what happened to each section of the
    model's output, by name ("state" for the preamble)."""
    replaced: list[str] = field(default_factory=list)
    added: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    refused: list[RefusedWrite] = field(default_factory=list)
    # Sections that couldn't be applied for another reason -> the reason.
    failed: dict[str, str] = field(default_factory=dict)


@dataclass
class ChangeSummary:
    """ContextTools.changes(): what this instance's write tools changed.
    Save `entries` (state entry key -> its new text) when `changed`."""
    changed: bool
    entries: dict[str, str]
    text: str | None           # the write_key entry's current text; None without write_key
    original_chars: int        # size of the entries written to, before the first write
    chars: int                 # their size now
    ops: list[str]             # "replaced 'X'", "added 'Y'", "edited 3 line(s) → 2 in 'Z'", ...
    refused: list[RefusedWrite]
    # Keys of entries this instance created (only with allow_new_entries,
    # write_key, or a first preamble). A key not given by write_key was
    # chosen by the model: check it before using it as a file name or path.
    new_entries: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class WriteUnit:
    """One writable section in one state entry."""
    name: str       # as load_section() names it: "X", "X#2", or "state"
    header: str     # the header's name ("X"); "" for the preamble
    entry: str      # the state entry holding it
    start: int      # the block in the entry's text, trailing newlines excluded
    end: int
    span_end: int   # where the next header, or the entry's end, is


def write_units(entries: dict[str, str], schema: MemorySchema, preamble_entry: str | None) -> list[WriteUnit]:
    """Every section of every state entry, in state order, numbered as
    memory_units() numbers them, plus the preamble of `preamble_entry`
    (always present when that entry is given, possibly empty)."""
    units: list[WriteUnit] = []
    counts: dict[str, int] = {}
    for key, text in entries.items():
        split = split_sections(text, schema)
        if key == preamble_entry:
            pre = split.preamble
            units.append(WriteUnit(PREAMBLE, "", key, 0, len(pre.rstrip("\n")), len(pre)))
        for i, sec in enumerate(split.sections):
            k = sec.name.lower()
            counts[k] = counts.get(k, 0) + 1
            name = sec.name if counts[k] == 1 else f"{sec.name}#{counts[k]}"
            span_end = split.sections[i + 1].start if i + 1 < len(split.sections) else len(text)
            units.append(WriteUnit(name, sec.name, key, sec.start, sec.end, span_end))
    return units


def find_unit(units: list[WriteUnit], name: str) -> WriteUnit | None:
    """The unit named exactly `name`, case-insensitive. No prefix matching:
    a write must name the section it changes."""
    wanted = name.strip().lower()
    if wanted == PREAMBLE:
        found = next((u for u in units if u.name == PREAMBLE), None)
        if found is not None:
            return found
    return next((u for u in units if u.name.lower() == wanted), None)


def header_line_for(schema: MemorySchema, name: str) -> str:
    """The header line for a new section `name`. Raises ValueError when the
    name can't be a header in this schema's format (it would be read back
    as data, or as another name)."""
    name = name.strip()
    if not name or "\n" in name or "\r" in name:
        raise ValueError("a section name must be one non-empty line")
    line = schema.section_header_format.format(name=name)
    m = schema.header_pattern().match(line)
    if m is None or m.end() != len(line) or m.group("name").strip().lower() != name.lower():
        raise ValueError(f"{name!r} can't be a section name in this memory's header format")
    return line


def build_block(schema: MemorySchema, text: str, header: str, header_line: str | None) -> str:
    """The section block to store for the model's `text`: `text` itself when
    it starts with the section's header, else `header_line` (or a new header
    for `header`) and `text`. Leading and trailing newlines are dropped.
    Raises ValueError when `text` holds another section's header, or more
    than one header."""
    body = text.strip("\n")
    split = split_sections(body, schema)
    if split.sections:
        first = split.sections[0]
        if split.preamble.strip():
            raise ValueError(
                f"text holds the header {first.name!r} after other text; give one section, "
                "starting with its header or without one"
            )
        if len(split.sections) > 1:
            names = ", ".join(repr(s.name) for s in split.sections)
            raise ValueError(f"text holds {len(split.sections)} section headers ({names}); "
                             "replace one section at a time")
        if first.name.strip().lower() != header.strip().lower():
            raise ValueError(f"text starts with the header of {first.name!r}, not {header!r}")
        return body[first.start:]
    line = header_line if header_line is not None else header_line_for(schema, header)
    return f"{line}\n{body}" if body else line


def build_preamble(schema: MemorySchema, text: str) -> str:
    """The preamble to store: `text` without leading and trailing newlines.
    Raises ValueError when it holds a section header."""
    body = text.strip("\n")
    split = split_sections(body, schema)
    if split.sections:
        raise ValueError(f"the text before the first header can't hold a section header "
                         f"({split.sections[0].name!r})")
    return body


def header_line_of(entry_text: str, unit: WriteUnit) -> str:
    """The stored header line of a section unit."""
    end = entry_text.find("\n", unit.start, unit.end)
    return entry_text[unit.start:unit.end if end == -1 else end]


def splice(entry_text: str, unit: WriteUnit, block: str) -> str:
    """`entry_text` with the unit's block replaced by `block`; "" deletes it
    with its trailing blank lines. Every other byte is kept."""
    if not block:
        return entry_text[:unit.start] + entry_text[unit.span_end:]
    if unit.name == PREAMBLE and unit.start == unit.end:
        rest = entry_text[unit.span_end:]
        return f"{block}\n{rest}" if rest else block
    return entry_text[:unit.start] + block + entry_text[unit.end:]


def append_block(entry_text: str, block: str) -> str:
    """`entry_text` with a new section block at its end, after a blank line."""
    if not entry_text.strip():
        return block
    base = entry_text.rstrip("\n")
    return f"{base}\n\n{block}" + ("\n" if len(base) < len(entry_text) else "")


def find_all(text: str, needle: str, start: int = 0, end: int | None = None) -> list[int]:
    """Every position of `needle` in text[start:end], overlapping ones too."""
    end = len(text) if end is None else end
    found = []
    i = text.find(needle, start, end)
    while i != -1:
        found.append(i)
        i = text.find(needle, i + 1, end)
    return found
