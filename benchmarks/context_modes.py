"""Compare what reaches the model under different context modes.

Run from the repository root:  python -m benchmarks.context_modes

Modes, on the fixed memory of tests/precision_scenarios.py:
  full          all of memory, every call
  deepcq        query() as shipped (include-all fallback on)
  deepcq+tools  ContextTools.context() (map-only fallback), then an oracle
                model that loads exactly the needed items the note offers
  model-managed not run here: it needs a model. Plug a real agent into
                ContextTools.handle() to measure it.

The oracle is an upper bound for deepcq+tools, not a measurement of a real
model: a model may load too much or too little. Labels (NEEDED) were
written by the deepcq maintainer, so this is an illustration of the
mechanism, not the public benchmark (open-features 3.3). Precision and
recall are over memory items (declared sections, notes:/reference:
entries) that reach the model; chars count everything sent, notes and
loaded text included. No answer quality is measured.
"""
from __future__ import annotations

import logging

from deepcq import ContextTools
from tests.precision_scenarios import _build

NEEDED: dict[str, set[str]] = {
    "what is our AAPL position?": {"positions"},
    "how concentrated is the portfolio?": {"positions", "risk"},
    "what is the max drawdown?": {"risk"},
    "any news on NVDA?": {"news"},
    "why did we trim AAPL?": {"decisions"},
    "what is the thesis on MSFT cloud?": {"theses"},
    "when is the 10-K review due?": {"compliance"},
    "what does the client prefer?": {"notes:client"},
    "show me VaR and position limits": {"risk"},
    "did NVDA beat Q3 FY2026 estimates?": {"news"},
    "what happened on 2026-10-02?": {"decisions"},
    "is 1,250,000 in the book?": {"positions"},
    "restricted list and compliance status": {"compliance"},
    "summarize everything about risk and decisions": {"risk", "decisions"},
    "Fed rates": {"news"},
    "cash weight 14.5%": {"positions"},
    "what is the weather tomorrow?": set(),
}


def _score(loaded: set[str], needed: set[str]) -> tuple[float, float]:
    hit = len(loaded & needed)
    precision = hit / len(loaded) if loaded else (1.0 if not needed else 0.0)
    recall = hit / len(needed) if needed else 1.0
    return precision, recall


def run() -> dict[str, dict[str, float]]:
    rows: dict[str, list[tuple[int, float, float, int]]] = {"full": [], "deepcq": [], "deepcq+tools": []}
    for query, needed in NEEDED.items():
        cq = _build()
        everything = {s for s in cq.schema.sections if cq.get_section(s, prefix=False)} | set(cq.entry_names())
        full_text = "\n".join(t for t in cq._tier_texts().values() if t)
        rows["full"].append((len(full_text), *_score(everything, needed), 0))

        r = cq.query(query)
        loaded = set(r.sections_included)
        rows["deepcq"].append((len(r.content), *_score(loaded, needed), 0))

        tools = ContextTools(_build())
        ctx = tools.context(query)
        loaded = set(ctx.result.sections_included) if not ctx.map_only else set()
        sent = len(ctx.text)
        calls = 0
        for name in sorted(needed - loaded):
            if f"- {name} (" in ctx.note:           # the oracle only loads what it was offered
                sent += len(tools.load_section(name))
                loaded.add(name)
                calls += 1
        rows["deepcq+tools"].append((sent, *_score(loaded, needed), calls))

    summary = {}
    for mode, values in rows.items():
        n = len(values)
        summary[mode] = {
            "avg_chars": sum(v[0] for v in values) / n,
            "precision": sum(v[1] for v in values) / n,
            "recall": sum(v[2] for v in values) / n,
            "tool_calls": sum(v[3] for v in values),
        }
    return summary


if __name__ == "__main__":
    logging.getLogger("deepcq").setLevel(logging.ERROR)
    print(f"{len(NEEDED)} questions; oracle reloads; author-written labels (illustrative)\n")
    print(f"{'mode':<14} {'avg chars':>9} {'precision':>9} {'recall':>7} {'tool calls':>10}")
    for mode, s in run().items():
        print(f"{mode:<14} {s['avg_chars']:9.0f} {s['precision']:9.3f} {s['recall']:7.3f} {s['tool_calls']:10d}")
