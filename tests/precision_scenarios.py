"""Fixed retrieval scenarios for the precision regression test.

`snapshot()` runs every scenario and returns, for each query, what deepcq
selected: included / excluded / over-budget sections, every score, a hash
of the returned content, gaps and the fallback flag; for locate(), the
returned chunk indices and scores. tests/golden/precision.json holds the
snapshot taken from 0.4.1 before 0.5.0 was built, updated once in 0.5.0 for
the no-match default (fallback_include_all=False): the 13 no-match cases
now return nothing instead of all memory (only pinned sections), with
every score unchanged; and again for word families (MemorySchema.
word_families): 21 query() and 2 locate() cases changed, all by a word
matching another form of itself ("concentrated"/"concentration",
"position"/"positions", "limits"/"limit"). test_precision_golden.py fails
if any later change moves a single selection or score.

Regenerate only when a scoring change is intended:
    python -m tests.precision_scenarios > tests/golden/precision.json
"""
from __future__ import annotations

import hashlib
import json

from deepcq import DeepCQ, MemorySchema, locate

SECTIONS = ["positions", "risk", "news", "theses", "decisions", "client", "compliance"]

STATE = {
    "positions": "[positions]\nAAPL 40% of book\nMSFT 30%\nNVDA 15.5%\nCash 14.5%\n",
    "risk": "[risk]\nMax drawdown 12.4% (2026-03)\nPosition limit 40% per name\nVaR 95% 1.2M\n",
    "news": "[news]\nFed holds rates at 4.25%\nNVDA beats Q3 FY2026 estimates\n",
    "theses": "[theses]\nAI capex cycle lasts through 2028\nMSFT cloud margin expansion\n",
    "decisions": "[decisions]\n2026-10-02 trimmed AAPL from 45% to 40% (concentration)\n"
                 "2026-11-01 added NVDA after earnings\n",
    "compliance": "[compliance]\nForm 10-K review due 2027-02\nNo trading in restricted list names\n",
}

QUERIES = [
    "what is our AAPL position?",
    "how concentrated is the portfolio?",
    "what is the max drawdown?",
    "any news on NVDA?",
    "why did we trim AAPL?",
    "what is the thesis on MSFT cloud?",
    "when is the 10-K review due?",
    "what does the client prefer?",
    "what is the weather tomorrow?",
    "show me VaR and position limits",
    "did NVDA beat Q3 FY2026 estimates?",
    "what happened on 2026-10-02?",
    "is 1,250,000 in the book?",
    "what's the user's plan for rates",
    "restricted list and compliance status",
    "summarize everything about risk and decisions",
    "Fed rates",
    "cash weight 14.5%",
]


def _build(**schema_kwargs) -> DeepCQ:
    schema_kwargs.setdefault("sections", SECTIONS)
    cq = DeepCQ(schema=MemorySchema(**schema_kwargs), track_usage=False)
    for name, text in STATE.items():
        cq.state.set(name, text)
    cq.history.add("user", "we discussed the AAPL trim last week")
    cq.history.add("assistant", "the trim was for concentration risk")
    cq.cache.put("quote:NVDA", "NVDA last 1,042.10")
    cq.notes.append("client", "prefers quarterly reports, low turnover")
    cq.reference.set("benchmark", "MSCI World")
    return cq


CONFIGS = {
    "default": {},
    "described": {"descriptions": {
        "positions": "current holdings and weights",
        "risk": "drawdown, VaR and position limits",
        "client": "client preferences and mandate",
    }},
    "keywords": {"keywords": {"positions": ["book", "holdings", "concentrated"]}},
    "budget": {"max_chars": 160},
    "pinned": {"pinned": ["compliance"]},
    "no_fallback": {"fallback_include_all": False},
    "strict": {"confidence_threshold": 0.5},
}

CHUNKS = [
    "user: what is our AAPL weight?",
    "assistant: AAPL is 40% of the book.",
    "user: and the drawdown limit?",
    "assistant: max drawdown is 12.4%; position limit 40%.",
    "",
    "user: thanks, any NVDA news?",
    "assistant: NVDA beat Q3 FY2026 estimates.",
]


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def snapshot() -> dict:
    out: dict = {"query": {}, "locate": {}}
    for config_name, kwargs in CONFIGS.items():
        cq = _build(**kwargs)
        for q in QUERIES:
            r = cq.query(q)
            out["query"][f"{config_name} | {q}"] = {
                "included": r.sections_included,
                "excluded": r.sections_excluded,
                "over_budget": r.sections_over_budget,
                "tiers_over_budget": r.tiers_over_budget,
                "scores": {k: repr(v) for k, v in r.intent.items()},
                "content": _digest(r.content),
                "gaps": [g.kind for g in r.gaps],
                "fallback": r.fallback_used,
            }
    blob = "\n\n".join(c for c in CHUNKS if c)
    for q in QUERIES:
        for name, text in (("list", CHUNKS), ("string", blob)):
            cands = locate(text, q)
            out["locate"][f"{name} | {q}"] = [[c.index, repr(c.score)] for c in cands]
    return out


if __name__ == "__main__":
    print(json.dumps(snapshot(), indent=1, sort_keys=True))
