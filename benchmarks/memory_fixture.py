"""Benchmark memory and questions for benchmarks/real_model.py.

The memory extends tests/precision_scenarios.py with unrelated sections
that share words with the questions (AAPL, NVDA, limit, fee), so selection
matters, plus German sections and German/Chinese questions, so the agent
path is measured across languages.

Labels (`required` sections, `gold` facts) were written by the deepcq
maintainer, not blind and not by a third party: see docs/open-features.md
1.1 and 1.2. Treat results as an indication, not a benchmark.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from deepcq import DeepCQ, MemorySchema
from tests.precision_scenarios import STATE as BASE_STATE

EXTRA_STATE = {
    "fund_b_positions": "[fund_b_positions]\nTSLA 25% of Fund B\nAMZN 20% of Fund B\nGOOGL 18% of Fund B\n",
    "watchlist": "[watchlist]\nAAPL: wait for a pullback below 180\nAMD: earnings on 2026-11-04\n",
    "meeting_2026_09": "[meeting_2026_09]\nDiscussed hiring a junior analyst\nOffice move planned for Q1 2027\n",
    "macro_notes": "[macro_notes]\nECB expected to cut in December\nOil range-bound at 70-80 USD\n",
    "research_queue": "[research_queue]\nInitiate coverage on ASML\nUpdate the model for the NVDA data center segment\n",
    "fees": "[fees]\nManagement fee 1.5%\nPerformance fee above a 6% hurdle\n",
    "counterparties": "[counterparties]\nPrime broker: Morgan Stanley\nCustodian: BNY Mellon\n",
    "esg_policy": "[esg_policy]\nExclude companies with thermal coal above 10% of revenue\nEngagement priority: board diversity\n",
    "trading_rules": "[trading_rules]\nNo single order above 5% of daily volume\nBlackout two weeks before earnings for holdings\n",
    "kuendigungen": "[kuendigungen]\nIm dritten Quartal wurden 3 Mandate gekündigt\nHauptgrund: zu hohe Gebühren\n",
    "zinsausblick": "[zinsausblick]\nDie Fed belässt den Leitzins vorerst unverändert\nErste Senkung frühestens im März\n",
}

DESCRIPTIONS = {
    "positions": "current holdings and weights of the main book",
    "risk": "drawdown, VaR and position limits",
    "decisions": "dated trades and their rationale",
    "fund_b_positions": "holdings of Fund B, a separate fund",
}


def build_memory() -> DeepCQ:
    sections = [*BASE_STATE, "client", *EXTRA_STATE]
    cq = DeepCQ(schema=MemorySchema(sections=sections, descriptions=DESCRIPTIONS))
    for name, text in {**BASE_STATE, **EXTRA_STATE}.items():
        cq.state.set(name, text)
    cq.history.add("user", "we discussed the AAPL trim last week")
    cq.history.add("assistant", "the trim was for concentration risk")
    cq.cache.put("quote:NVDA", "NVDA last 1,042.10")
    cq.notes.append("client", "prefers quarterly reports, low turnover")
    cq.reference.set("benchmark", "MSCI World")
    return cq


@dataclass
class Question:
    text: str
    required: set[str]               # sections/entries needed to answer
    gold: list[str] = field(default_factory=list)  # facts the answer must contain
    answerable: bool = True
    language: str = "en"


QUESTIONS: list[Question] = [
    Question("What is our AAPL position?", {"positions"}, ["40%"]),
    Question("How concentrated is the portfolio?", {"positions", "risk"}, ["40%"]),
    Question("What is the max drawdown?", {"risk"}, ["12.4%"]),
    Question("Any news on NVDA?", {"news"}, ["beat"]),
    Question("Why did we trim AAPL?", {"decisions"}, ["concentration"]),
    Question("What is the thesis on MSFT cloud?", {"theses"}, ["margin"]),
    Question("When is the 10-K review due?", {"compliance"}, ["2027-02"]),
    Question("What does the client prefer?", {"notes:client"}, ["quarterly"]),
    Question("Show me VaR and position limits.", {"risk"}, ["1.2M", "40%"]),
    Question("Did NVDA beat Q3 FY2026 estimates?", {"news"}, ["beat"]),
    Question("What happened on 2026-10-02?", {"decisions"}, ["trim"]),
    Question("Is the cash weight 14.5%?", {"positions"}, ["14.5%"]),
    Question("Which rules apply to restricted names?", {"compliance"}, ["restricted"]),
    Question("Summarize our risk and recent decisions.", {"risk", "decisions"}, ["12.4%", "trim"]),
    Question("Where are Fed rates?", {"news"}, ["4.25%"]),
    Question("How large can a single position be?", {"risk"}, ["40%"]),
    Question("What is the weather in Paris tomorrow?", set(), answerable=False),
    Question("Wie viele Mandate wurden im dritten Quartal gekündigt?", {"kuendigungen"}, ["3"], language="de"),
    Question("Was war der Hauptgrund für die Kündigungen?", {"kuendigungen"}, ["Gebühr"], language="de"),
    Question("Wann wird die erste Zinssenkung erwartet?", {"zinsausblick"}, ["März"], language="de"),
    Question("投资组合中苹果的权重是多少？", {"positions"}, ["40%"], language="zh"),
]
