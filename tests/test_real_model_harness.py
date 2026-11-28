"""The real-model benchmark harness, driven by a scripted fake client: no
API call, no key, no cost. Checks the tool loop, bookkeeping and scoring."""
from types import SimpleNamespace as NS

import pytest

from benchmarks.memory_fixture import QUESTIONS, Question, build_memory
from benchmarks.real_model import MODES, Run, _fact_in, estimate, run_one, score, summarize


def _usage(i=100, o=20):
    return NS(input_tokens=i, output_tokens=o, cache_creation_input_tokens=0, cache_read_input_tokens=0)


def _text(t):
    return NS(type="text", text=t)


def _tool(name, args, i):
    return NS(type="tool_use", name=name, input=args, id=f"t{i}")


class FakeClient:
    """Replays a script of responses; records every request."""

    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        self.beta = NS(messages=NS(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        content, stop = self.script.pop(0)
        return NS(content=content, stop_reason=stop, usage=_usage(), model="claude-opus-5-5")


def test_agent_searches_loads_and_answers():
    q = QUESTIONS[1]  # How concentrated is the portfolio?
    client = FakeClient([
        ([_tool("search_memory", {"terms": "weight limit book"}, 1)], "tool_use"),
        ([_tool("load_section", {"name": "positions"}, 2), _tool("load_section", {"name": "risk"}, 3)], "tool_use"),
        ([_text("AAPL is the largest holding at 40% of the book, at the 40% limit.")], "end_turn"),
    ])
    run = run_one(client, "claude-opus-5-5", "medium", "agent", q)
    assert run.correct and not run.error and run.turns == 3
    assert run.calls == {"search_memory": 1, "load_section": 2}
    assert {"positions", "risk"} <= set(run.seen) and run.recall == 1.0
    assert run.input_tokens == 300 and run.output_tokens == 60
    # tool results were sent back, all in one user message per turn
    second = client.requests[2]["messages"]
    assert second[-1]["role"] == "user" and len(second[-1]["content"]) == 2
    assert "AAPL 40% of book" in second[-1]["content"][0]["content"]
    assert client.requests[0]["fallbacks"] == "default"
    assert [t["name"] for t in client.requests[0]["tools"]] == ["list_sections", "search_memory", "load_section"]


def test_full_and_first_modes_send_no_tools():
    for mode in ("full", "first"):
        client = FakeClient([([_text("40%")], "end_turn")])
        run = run_one(client, "m", "medium", mode, QUESTIONS[0])
        assert "tools" not in client.requests[0] and run.correct and run.turns == 1
    full = FakeClient([([_text("x")], "end_turn")])
    run_one(full, "m", "medium", "full", QUESTIONS[0])
    assert "Kündigungen" in full.requests[0]["system"].replace("gekündigt", "Kündigungen")


def test_tools_only_starts_without_memory():
    client = FakeClient([([_text("not in memory")], "end_turn")])
    run = run_one(client, "m", "medium", "tools_only", QUESTIONS[0])
    assert "No memory was loaded yet" in client.requests[0]["system"]
    assert run.seen == [] and run.gave_up and not run.correct


def test_turn_cap_and_exceptions_are_recorded_not_silent():
    loop = FakeClient([([_tool("list_sections", {}, i)], "tool_use") for i in range(20)])
    run = run_one(loop, "m", "medium", "agent", QUESTIONS[0])
    assert run.error == "turn cap 8 reached" and run.turns == 8

    class Boom:
        beta = NS(messages=NS(create=lambda **k: (_ for _ in ()).throw(RuntimeError("down"))))
    run = run_one(Boom(), "m", "medium", "agent", QUESTIONS[0])
    assert run.error == "RuntimeError: down" and not run.correct


def test_refusal_stops_the_loop():
    client = FakeClient([([], "refusal")])
    run = run_one(client, "m", "medium", "agent", QUESTIONS[0])
    assert run.stop_reason == "refusal" and run.turns == 1 and not run.correct


@pytest.mark.parametrize("fact,answer,hit", [
    ("40%", "AAPL is 40% of the book", True), ("40%", "it is 140%", False),
    ("3", "3 Mandate wurden gekündigt", True), ("3", "13 Mandate", False), ("3", "3.5 Mandate", False),
    ("trim", "we trimmed AAPL", True), ("trim", "a pretrimmed list", False),
    ("Gebühr", "zu hohe Gebühren", True), ("2027-02", "due 2027-02", True),
])
def test_fact_matching(fact, answer, hit):
    assert _fact_in(fact, answer) is hit


def test_unanswerable_question_is_correct_when_the_model_says_so():
    q = Question("weather?", set(), answerable=False)
    run = Run(mode="agent", question=q.text, language="en", answer="Memory doesn't contain the weather.")
    score(run, q)
    assert run.correct and run.recall == 1.0


def test_summary_and_estimate_run_without_api():
    runs = [Run(mode="agent", question="q", language="de", correct=True, recall=1, precision=0.5)]
    text = summarize(runs)
    assert "agent" in text and "agent/de 1/1" in text
    assert "input tokens" in estimate(["first"], QUESTIONS[:2])


def test_every_required_label_names_a_real_unit():
    names = {n.lower() for n, _ in __import__("deepcq.search", fromlist=["memory_units"]).memory_units(build_memory())}
    for q in QUESTIONS:
        assert {r.lower() for r in q.required} <= names, q.text
    assert set(MODES) == {"full", "first", "agent", "agent_strict", "tools_only"}
