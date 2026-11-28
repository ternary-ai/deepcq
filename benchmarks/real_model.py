"""Measure deepcq with a real model: does the agent find what a question needs?

Run from the repository root (needs `pip install anthropic` and an API key):

    python -m benchmarks.real_model --estimate            # cost estimate, no API calls
    python -m benchmarks.real_model --yes                 # run all modes
    python -m benchmarks.real_model --yes --modes agent --limit 5

Modes, per question of benchmarks/memory_fixture.py:
  full          all of memory in the prompt, no tools
  first         query()'s first selection only (QueryResult.for_prompt()), no tools
  agent         first selection + note + ContextTools (list/search/load)
  agent_strict  as agent, with confidence_threshold 0.5 (stricter first selection)
  tools_only    no first selection: only the tools, like Claude Code on a codebase

Per question and mode it records: whether the answer holds the gold facts,
which memory items the model saw (first selection plus loads), input and
output tokens, tool calls by kind, turns, and whether it gave up although
the answer was in memory. Labels are the maintainer's (see memory_fixture),
so treat results as an indication.

deepcq itself calls no model: this script is the agent around it.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from deepcq import ContextTools, MemorySchema
from deepcq.search import memory_units

from benchmarks.memory_fixture import QUESTIONS, Question, build_memory

MODES = ("full", "first", "agent", "agent_strict", "tools_only")
DEFAULT_MODEL = "claude-opus-5-5"
MAX_TURNS = 8

ANSWER_RULES = (
    "Answer the user's question from the memory available to you. Quote figures and dates "
    "exactly as they are written in memory. Answer in one or two sentences, in the language "
    "of the question. If memory doesn't hold the answer, say so plainly."
)
_NOT_FOUND = re.compile(
    r"\b(not (in|found|available|stored|contain)|no (information|data|record|mention)|"
    r"doesn'?t (hold|contain|have|include)|does not (hold|contain|have|include)|cannot find|"
    r"can'?t find|nicht|keine|没有|未)\b|没有|未找到",
    re.IGNORECASE,
)


@dataclass
class Run:
    mode: str
    question: str
    language: str
    answer: str = ""
    correct: bool = False
    gave_up: bool = False
    seen: list[str] = field(default_factory=list)       # memory items the model saw
    required: list[str] = field(default_factory=list)
    recall: float = 0.0
    precision: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    turns: int = 0
    calls: dict[str, int] = field(default_factory=dict)
    stop_reason: str = ""
    served_by: str = ""
    error: str = ""


def _fact_in(fact: str, answer: str) -> bool:
    if re.search(r"[^\w\s]", fact) or fact.isdigit():
        # Figures: exact, not part of a longer number ("3" not in "13").
        return re.search(rf"(?<![\w.,]){re.escape(fact)}(?![\w]|[.,]\d)", answer, re.IGNORECASE) is not None
    return re.search(rf"(?<!\w){re.escape(fact)}", answer, re.IGNORECASE) is not None


def score(run: Run, q: Question) -> None:
    if q.answerable:
        run.correct = bool(run.answer) and all(_fact_in(f, run.answer) for f in q.gold)
        run.gave_up = not run.correct and bool(_NOT_FOUND.search(run.answer))
    else:
        run.correct = bool(_NOT_FOUND.search(run.answer))
    seen = {s.lower() for s in run.seen}
    req = {r.lower() for r in q.required}
    run.required = sorted(q.required)
    run.recall = len(seen & req) / len(req) if req else 1.0
    run.precision = len(seen & req) / len(seen) if seen else (1.0 if not req else 0.0)


def _prepare(mode: str, q: Question):
    """System prompt, tools object (or None) and the items in the prompt."""
    cq = build_memory()
    if mode == "agent_strict":
        cq.schema = MemorySchema(sections=list(cq.schema.sections), descriptions=dict(cq.schema.descriptions),
                                 confidence_threshold=0.5)
    if mode == "full":
        text = "\n\n".join(t for _, t in memory_units(cq))
        return f"{ANSWER_RULES}\n\nMemory:\n{text}", None, [n for n, _ in memory_units(cq)]
    if mode == "first":
        r = cq.query(q.text)
        return f"{ANSWER_RULES}\n\nMemory:\n{r.for_prompt()}", None, list(r.sections_included)
    tools = ContextTools(cq)
    if mode == "tools_only":
        system = (f"{ANSWER_RULES}\n\n{tools.instructions()}\n\nNo memory was loaded yet. "
                  "Use the tools to find what the question needs.")
        return system, tools, []
    ctx = tools.context(q.text)
    system = f"{ANSWER_RULES}\n\n{tools.instructions()}\n\nMemory:\n{ctx.text}"
    return system, tools, list(ctx.result.sections_included)


def run_one(client, model: str, effort: str, mode: str, q: Question) -> Run:
    run = Run(mode=mode, question=q.text, language=q.language)
    system, tools, seen = _prepare(mode, q)
    run.seen = list(seen)
    messages: list[dict] = [{"role": "user", "content": q.text}]
    calls: dict[str, int] = {}
    kwargs = dict(
        model=model, max_tokens=16000, system=system,
        betas=["server-side-fallback-2026-07-01"], fallbacks="default",
        output_config={"effort": effort}, cache_control={"type": "ephemeral"},
    )
    if tools is not None:
        kwargs["tools"] = tools.specs("anthropic")
    response = None
    try:
        while True:
            run.turns += 1
            response = client.beta.messages.create(messages=messages, **kwargs)
            usage = response.usage
            run.input_tokens += (usage.input_tokens or 0) + (getattr(usage, "cache_creation_input_tokens", 0) or 0) \
                + (getattr(usage, "cache_read_input_tokens", 0) or 0)
            run.output_tokens += usage.output_tokens or 0
            run.served_by = getattr(response, "model", "") or ""
            run.stop_reason = response.stop_reason or ""
            if response.stop_reason == "refusal":
                break
            if response.stop_reason == "pause_turn":
                messages.append({"role": "assistant", "content": response.content})
                continue
            uses = [b for b in response.content if b.type == "tool_use"]
            if response.stop_reason != "tool_use" or not uses or tools is None:
                break
            if run.turns >= MAX_TURNS:
                run.error = f"turn cap {MAX_TURNS} reached"
                break
            messages.append({"role": "assistant", "content": response.content})
            results = []
            for use in uses:
                calls[use.name] = calls.get(use.name, 0) + 1
                args = use.input if isinstance(use.input, dict) else {}
                reply = tools.handle(use.name, args)
                if use.name == tools.load_name and not reply.startswith(("Error", "No memory")):
                    name = str(args.get("name", ""))
                    unit = next((n for n, _ in memory_units(tools.cq) if n.lower() == name.lower()), name)
                    if unit not in run.seen:
                        run.seen.append(unit)
                results.append({"type": "tool_result", "tool_use_id": use.id, "content": reply,
                                "is_error": reply.startswith("Error")})
            messages.append({"role": "user", "content": results})
    except Exception as exc:  # recorded, never silent: the summary counts errors
        run.error = f"{type(exc).__name__}: {exc}"
    if response is not None:
        run.answer = "\n".join(b.text for b in response.content if b.type == "text").strip()
    run.calls = calls
    score(run, q)
    return run


def summarize(runs: list[Run]) -> str:
    lines = [
        f"{'mode':<13} {'correct':>8} {'gave up':>8} {'recall':>7} {'precision':>9} "
        f"{'in tok':>8} {'out tok':>8} {'calls':>6} {'turns':>6} {'errors':>6}"
    ]
    for mode in MODES:
        rs = [r for r in runs if r.mode == mode]
        if not rs:
            continue
        n = len(rs)
        lines.append(
            f"{mode:<13} {sum(r.correct for r in rs):>4}/{n:<3} {sum(r.gave_up for r in rs):>8} "
            f"{sum(r.recall for r in rs) / n:>7.2f} {sum(r.precision for r in rs) / n:>9.2f} "
            f"{sum(r.input_tokens for r in rs) / n:>8.0f} {sum(r.output_tokens for r in rs) / n:>8.0f} "
            f"{sum(sum(r.calls.values()) for r in rs) / n:>6.1f} {sum(r.turns for r in rs) / n:>6.1f} "
            f"{sum(bool(r.error) for r in rs):>6}"
        )
    by_lang = {}
    for r in runs:
        by_lang.setdefault((r.mode, r.language), []).append(r.correct)
    lines.append("")
    lines.append("correct by language: " + "; ".join(
        f"{m}/{lang} {sum(v)}/{len(v)}" for (m, lang), v in sorted(by_lang.items()) if lang != "en"))
    return "\n".join(lines)


def estimate(modes, questions) -> str:
    """Rough input-token estimate (4 characters per token; agent modes assume 3 turns)."""
    total = 0
    for mode in modes:
        for q in questions:
            system, tools, _ = _prepare(mode, q)
            per_turn = (len(system) + (len(json.dumps(tools.specs("anthropic"))) if tools else 0)) // 4
            total += per_turn * (3 if tools else 1) + (600 if tools else 0)
    return (f"~{total:,} input tokens for {len(questions)} questions x {len(modes)} modes "
            f"(~${total * 4 / 1e6:.2f} input at $4/M for {DEFAULT_MODEL}; output and thinking extra)")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    p.add_argument("--limit", type=int, default=None, help="first N questions only")
    p.add_argument("--estimate", action="store_true", help="print a cost estimate and exit")
    p.add_argument("--yes", action="store_true", help="confirm that API calls (billed) may run")
    p.add_argument("--out", default=None, help="JSON results path")
    a = p.parse_args(argv)
    questions = QUESTIONS[: a.limit] if a.limit else QUESTIONS
    print(estimate(a.modes, questions))
    if a.estimate:
        return 0
    if not a.yes:
        print("Add --yes to run against the API (billed).")
        return 1
    import anthropic  # only needed for a real run
    client = anthropic.Anthropic()
    runs = []
    for mode in a.modes:
        for q in questions:
            r = run_one(client, a.model, a.effort, mode, q)
            runs.append(r)
            mark = "ok " if r.correct else ("ERR" if r.error else "no ")
            print(f"[{mode}] {mark} {q.text[:50]:<50} calls={r.calls} {r.error}", flush=True)
    print()
    print(summarize(runs))
    out = Path(a.out or f"benchmarks/results/real_model-{a.model}-{time.strftime('%Y%m%d-%H%M%S')}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": a.model, "effort": a.effort, "runs": [asdict(r) for r in runs]},
                              indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nresults: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
