"""Per-tier cache of section-extraction + tokenization results."""
from __future__ import annotations
import logging
from typing import Callable

from ..fences import NO_FENCES, FenceScan, has_fence_marker, scan_fence_parts, scan_fences

logger = logging.getLogger("deepcq")

# (matched_text, vocab_tokens, copies): copies is 1, or 2 when the tier holds
# more than one line-start copy of the section (only the first is used).
VocabEntry = tuple[str, list[str], int]


class VocabCache:
    """
    Mixin for memory tiers: a monotonic `_version` bumped by every mutating
    method, plus a cache of `(matched_text, vocab_tokens, copies)` keyed by
    `(schema_id, section)` that is recomputed only when the version moved.

    The key space is schema × section — small and stable for a given
    integration — so no eviction is needed.
    """

    def __init__(self) -> None:
        self._version = 0
        self._vocab_cache: dict[tuple[int, str], VocabEntry] = {}
        self._vocab_version_seen: dict[tuple[int, str], int] = {}
        # (version, text, scan) of the last fence scan, and the version whose
        # unclosed fences were last logged.
        self._fence_cache: tuple[int, str, FenceScan] | None = None
        self._fence_warned_version = -1

    def _bump(self) -> None:
        self._version += 1

    @property
    def version(self) -> int:
        return self._version

    def _text_parts(self) -> list[str] | None:
        """The entries as_text() joins with newlines, so fences can be found
        per entry. None: the tier is free text (fences don't apply)."""
        return None

    def _fence_scan(self, text: str) -> FenceScan:
        """Fenced spans of `text`, this tier's as_text(), found per entry.
        Cached for the current version and text."""
        cached = self._fence_cache
        if cached is not None and cached[0] == self._version and cached[1] is text:
            return cached[2]
        if not has_fence_marker(text):
            scan = NO_FENCES
        else:
            parts = self._text_parts()
            if parts is not None and "\n".join(parts) == text:
                scan = scan_fence_parts(parts)
            else:
                if parts is not None:
                    # The text isn't this tier's as_text(): fences can't be
                    # found per entry, so a fence may span two entries.
                    from ..core import _FALLBACK_COUNTS
                    _FALLBACK_COUNTS["fence_scan_whole_text"] += 1
                    logger.warning(
                        "deepcq: %s got text that isn't its current as_text(); code fences were "
                        "found in the whole text instead of per entry (process total "
                        "fence_scan_whole_text: %d)",
                        type(self).__name__, _FALLBACK_COUNTS["fence_scan_whole_text"],
                    )
                scan = scan_fences(text)
        self._fence_cache = (self._version, text, scan)
        return scan

    def _fresh_entry(self, schema_id: int, section: str) -> VocabEntry | None:
        """The cached entry if it is current for this tier's version, else None."""
        key = (schema_id, section)
        if self._vocab_version_seen.get(key) == self._version:
            return self._vocab_cache[key]
        return None

    def _vocab_entry(
        self, schema_id: int, section: str, compute: Callable[[], VocabEntry]
    ) -> VocabEntry:
        key = (schema_id, section)
        if self._vocab_version_seen.get(key) != self._version:
            self._vocab_cache[key] = compute()
            self._vocab_version_seen[key] = self._version
        return self._vocab_cache[key]
