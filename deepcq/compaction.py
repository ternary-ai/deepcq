"""Compaction plans for chat history: which turns to keep verbatim.

deepcq doesn't compact anything. plan_compaction() says which turns the
current question still needs word for word: the most recent ones, plus the
older turns locate() finds relevant. The agent (or its model) summarises
or archives the rest its own way, and can override the plan. Deterministic:
the same turns and question give the same plan.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Sequence

from .locate import locate
from .memory.session import Turn

logger = logging.getLogger("deepcq")


@dataclass
class CompactionPlan:
    """Turn indices (positions in the input). keep = recent + relevant,
    sorted; drop = everything else, blank turns included."""
    keep: list[int]
    drop: list[int]
    recent: list[int]
    relevant: list[int]
    # Older turns that passed the threshold -> score, including any cut by
    # max_relevant or max_chars (those are in `drop`).
    scores: dict[int, float] = field(default_factory=dict)
    # Relevant older turns dropped by max_relevant or max_chars.
    relevant_dropped: list[int] = field(default_factory=list)


def _turn_text(turn: str | Turn) -> str:
    if isinstance(turn, str):
        return turn
    return f"{turn.role}: {turn.text}"


def plan_compaction(
    turns: Sequence[str | Turn],
    query: str,
    keep_recent: int = 4,
    max_relevant: int = 4,
    confidence_threshold: float = 0.3,
    max_chars: int | None = None,
    word_families: bool = False,
) -> CompactionPlan:
    """
    Plan which `turns` (strings, or History Turns rendered "role: text")
    to keep verbatim for `query`: the last `keep_recent`, plus up to
    `max_relevant` older turns scoring >= `confidence_threshold`, highest
    score first. `max_chars` caps the older turns kept (recent turns are
    always kept). Relevant turns cut by either cap are listed in
    `relevant_dropped` and logged. `word_families` goes to locate().
    """
    if keep_recent < 0 or max_relevant < 0:
        raise ValueError("keep_recent and max_relevant must be >= 0")
    texts = [_turn_text(t) for t in turns]
    n = len(texts)
    recent = list(range(max(0, n - keep_recent), n))
    older = texts[: n - len(recent)]

    scored = locate(older, query, confidence_threshold=confidence_threshold,
                    word_families=word_families) if older else []
    scores = {c.index: c.score for c in scored}
    relevant: list[int] = []
    if max_relevant and scored:
        capped = locate(
            older, query, confidence_threshold=confidence_threshold,
            max_candidates=max_relevant, max_chars=max_chars, word_families=word_families,
        )
        relevant = [c.index for c in capped]
    relevant_dropped = sorted(set(scores) - set(relevant))
    if relevant_dropped:
        logger.info(
            "deepcq: plan_compaction left out %d relevant older turn(s) at indices %s "
            "(max_relevant=%d, max_chars=%s)", len(relevant_dropped), relevant_dropped,
            max_relevant, max_chars,
        )
    keep = sorted(set(recent) | set(relevant))
    drop = [i for i in range(n) if i not in set(keep)]
    return CompactionPlan(
        keep=keep, drop=drop, recent=recent, relevant=sorted(relevant),
        scores=scores, relevant_dropped=relevant_dropped,
    )
