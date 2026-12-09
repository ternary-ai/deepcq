"""Split stored text into its sections — the parser behind
DeepCQ.get_section() and QueryResult.unknown_sections, exposed for callers
that rebuild filtered text themselves."""
from __future__ import annotations
from dataclasses import dataclass, field
from .fences import FenceScan, scan_fences
from .schema import MemorySchema


@dataclass
class Section:
    name: str
    text: str        # the block as stored, header line included
    known: bool      # True if `name` is one of the schema's sections
    # Where `text` sits in the split text: text == source[start:end]. The
    # block's trailing newlines follow `end` and are not part of `text`.
    start: int = field(default=0, compare=False)
    end: int = field(default=0, compare=False)


@dataclass
class SectionSplit:
    preamble: str                                   # text before the first header
    sections: list[Section] = field(default_factory=list)

    @property
    def unknown(self) -> list[str]:
        """Names of headers in the text that the schema doesn't declare."""
        return [s.name for s in self.sections if not s.known]

    def find(self, name: str, prefix: bool = True) -> Section | None:
        """Case-insensitive lookup by full name, then (if `prefix`) by name prefix."""
        wanted = name.strip().lower()
        for s in self.sections:
            if s.name.lower() == wanted:
                return s
        if prefix and wanted:
            for s in self.sections:
                if s.name.lower().startswith(wanted):
                    return s
        return None


def split_sections(text: str, schema: MemorySchema, *, fences: FenceScan | None = None) -> SectionSplit:
    """
    Split `text` at every line-start header in `schema.section_header_format`
    (known to the schema or not). Each Section's text runs up to the next
    header, trailing newlines stripped; joining preamble and section texts
    with newlines reproduces the original modulo blank lines between blocks.

    Header lines inside fenced code blocks (``` or ~~~) are code, not
    headers: they stay inside their section. `fences` defaults to
    scan_fences(text); a memory tier passes its own scan, found per entry.
    """
    text = text or ""
    if fences is None:
        fences = scan_fences(text)
    headers = [m for m in schema.header_pattern().finditer(text) if not fences.inside(m.start())]
    if not headers:
        return SectionSplit(preamble=text)
    known = {s.lower() for s in schema.sections}
    split = SectionSplit(preamble=text[: headers[0].start()])
    for i, m in enumerate(headers):
        end = headers[i + 1].start() if i + 1 < len(headers) else len(text)
        name = m.group("name").strip()
        block = text[m.start():end].rstrip("\n")
        split.sections.append(Section(
            name=name, text=block, known=name.lower() in known,
            start=m.start(), end=m.start() + len(block),
        ))
    return split
