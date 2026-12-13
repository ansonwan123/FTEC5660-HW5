#!/usr/bin/env python3
"""FTEC5660 HW5 starter: a self-improving analyst for an equity research desk.

How this file works
-------------------
Step 1. You run:  python3 hw5.py --desk public_desk
Step 2. The provided code loads the desk's three files:
          learn.json  last quarter's questions WITH the desk's answers
          check.json  more answered questions, to test a new version
          test.json   new questions (used only at the end, to score you)
Step 3. improve() (YOUR CODE) starts from INITIAL_INSTRUCTIONS, finds the
        analyst's mistakes on learn.json, asks an LLM to rewrite the
        instructions, keeps a new version only if it is better, and repeats.
Step 4. The provided code answers test.json with your best instructions,
        writes best_instructions.txt, history.csv and results.csv, and
        prints your score.

You write the part marked ### YOUR CODE HERE. You may also change
INITIAL_INSTRUCTIONS and answer(). Everything below the line
"Everything below is provided" is ready to use: read it to see what the
helpers do.

Grading: we run YOUR improve() on a DIFFERENT desk whose house style is not
the same as this desk's. Rules you copy from this desk's answers will not
help there: only a loop that really learns will.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import operator
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

MODEL_NAME = "deepseek-v4-flash"
MAX_ROUNDS = 5      # improve() may rewrite the instructions at most this often
MAX_CALLS = 1500    # model calls improve() may make (about US$0.40)
WORKERS = 16        # questions answered at the same time

# The analyst's first instructions. You may change them, but remember: we
# grade on another desk, so do not write this desk's house style here.
INITIAL_INSTRUCTIONS = (
    "You are an analyst at an equity research desk. Answer from the table "
    "and the notes. If instructions below define the desk's house style, "
    "follow those formulas exactly. Otherwise choose the reading that the "
    "question's wording most naturally asks for, and apply it the same way "
    "to every question of that kind. Do not round."
)

# The reply format is added after the instructions on every call.
ANSWER_FORMAT = """
Reply with JSON only: {"answer": <a number>}
Give amounts in the units of the table (no $ or commas) and percentages as a
number (12.5 means 12.5%). Do not round to fewer than 4 decimals."""


def answer(llm: Any, instructions: str, item: dict) -> float | None:
    """Answer ONE question with the given instructions; return a number.

    ``item`` has "id", "report" (the table and the text) and "question".
    This simple version makes one call. You may change it, e.g. ask for a
    formula and compute it with calc(formula), the provided calculator.
    """
    # The calculator, not the model, evaluates the formula. One call only.
    system = instructions + """

Read the numbers from the table. Apply the house-style rules above.
Reply with JSON only: {"formula": "<arithmetic>", "answer": <number>}
formula may use only the table's numbers and + - * / ** ( ) round abs.
Do not round to fewer than 4 decimal places.
A percentage is a plain number (12.5 means 12.5%)."""
    reply = ask(llm, system, item["report"] + "\n\nQUESTION: " + item["question"])
    data = parse_json(reply)
    computed = _evaluate_formula(data.get("formula"))
    if computed is not None:
        return computed
    return to_float(data.get("answer"))


def _evaluate_formula(formula: Any) -> float | None:
    """Pull a pure arithmetic expression out of a formula the model annotated."""
    text = str(formula or "").strip()
    if not text:
        return None
    candidates = [text]
    if "=" in text:
        candidates.append(text.split("=")[-1])
    candidates.extend(re.findall(r"[0-9][0-9,.\s+\-*/()]{2,}", text))
    for candidate in candidates:
        if not any(symbol in candidate for symbol in "+-*/"):
            continue
        value = calc(candidate)
        if value is not None:
            return value
    return None


_KIND_MARKERS = (
    ("share", "as a share"),
    ("by how much", "by how much"),
    ("growth", "growth"),
    ("average", "average"),
    ("ratio", "ratio"),
    ("change", "change"),
)


def _kind(question: str) -> str:
    text = question.lower()
    for name, marker in _KIND_MARKERS:
        if marker in text:
            return name
    return "other"


def _clean_instructions(text: str) -> str:
    """The optimizer sometimes wraps the instructions in a fence or a JSON object."""
    text = str(text or "").strip()
    fenced = re.search(r"```(?:\w+)?\s*(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1).strip()
    if text.startswith("{"):
        parsed = parse_json(text)
        for key in ("instructions", "new_instructions", "text"):
            if isinstance(parsed.get(key), str) and parsed[key].strip():
                return parsed[key].strip()
    return text


def _pick_mistakes(rows: list[dict], limit: int = 6) -> list[dict]:
    """One short mistake from each kind, so the optimizer does not see ten of one kind."""
    wrong = [row for row in rows if not row["correct"]]
    by_kind: dict[str, list[dict]] = {}
    for row in wrong:
        by_kind.setdefault(_kind(row["question"]), []).append(row)
    chosen = []
    for kind in sorted(by_kind, key=lambda name: -len(by_kind[name])):
        shortest = min(by_kind[kind], key=lambda row: len(row["report"]))
        chosen.append(shortest)
        if len(chosen) >= limit:
            break
    return chosen


def _pick_anchors(rows: list[dict], mistakes: list[dict]) -> list[dict]:
    """One correct answer for every kind that has no mistake in this sample.

    Otherwise the optimizer writes "keep the old convention" and the formula
    is never stated.
    """
    covered = {_kind(row["question"]) for row in mistakes}
    by_kind: dict[str, list[dict]] = {}
    for row in rows:
        if row["correct"]:
            by_kind.setdefault(_kind(row["question"]), []).append(row)
    anchors = []
    for kind, group in sorted(by_kind.items()):
        if kind in covered:
            continue
        anchors.append(min(group, key=lambda row: len(row["report"])))
    return anchors


_OPTIMIZER_SYSTEM = """You rewrite the instructions of an equity-research analyst.

The desk answers every question of a kind with one fixed formula. The formula is not written down. You can see it only by comparing the table, the analyst's number and the desk's number.

Write the COMPLETE new instructions in plain prose. For every kind that is still wrong, state one general formula. A kind is the wording of the question (change, growth, a share of a total, by how much, average, ratio), not a company and not a row name.

Rules:
- For every kind, write the formula explicitly. A kind with no mistakes still needs its formula, copied from a correct example. Never write "keep the existing convention" or "unchanged".
- Do not name a company, a year, or a line item from the examples.
- Do not tell the analyst to round, to use fewer decimals, or to drop a remainder.
- Percentages are plain numbers: 12.5 means 12.5 percent, not 0.125, unless the desk's own number shows otherwise.
- The analyst's calculator will evaluate the formula, so write the formula with symbols, for example (later - earlier) / earlier * 100.
- No markdown fence and no JSON. Instructions only."""


def _optimizer_prompt(instructions: str, rows: list[dict], mistakes: list[dict], anchors: list[dict]) -> str:
    counts: dict[str, list[int]] = {}
    for row in rows:
        bucket = counts.setdefault(_kind(row["question"]), [0, 0])
        bucket[1] += 1
        bucket[0] += row["correct"]
    summary = "\n".join(
        f"- {kind}: {hit}/{total} correct"
        for kind, (hit, total) in sorted(counts.items())
    )
    examples = "\n\n".join(mistake_text(row) for row in mistakes)
    solved = "\n\n".join(mistake_text(row) for row in anchors)
    return (
        f"CURRENT INSTRUCTIONS:\n{instructions}\n\n"
        f"SCORE BY KIND ON LAST QUARTER:\n{summary}\n\n"
        f"MISTAKES (one of each kind that is still wrong):\n{examples}\n\n"
        f"ALREADY CORRECT (write the formula for these kinds too):\n{solved}\n\n"
        "Rewrite the complete instructions."
    )


def improve(llm: Any, llm_creative: Any, learn: list[dict], check: list[dict],
            max_rounds: int = MAX_ROUNDS) -> tuple[str, list[dict]]:
    """Your self-improving loop. Return (best instructions, history).

    ``learn`` and ``check`` are lists of answered questions: each item has
    "id", "report", "question" and "answer" (the desk's correct number).

    Useful helpers (provided below):
        score(llm, instructions, items)  -> (accuracy %, rows), one row per
            question: "id", "question", "report", "model_answer",
            "correct_answer", "correct" (1 or 0)
        mistake_text(row)  -> one wrong row as text for the optimizer
        ask(llm, system, user)  -> the model's reply as text

    Suggested steps (Tutorial 11, Part 3):
        1. score INITIAL_INSTRUCTIONS on learn and on check
        2. show some mistakes to llm_creative (your optimizer prompt) and
           ask for better instructions
        3. score the new instructions on check; keep them only if better
        4. repeat up to max_rounds times

    history: one dictionary per round, e.g.
        {"round": 1, "check_score": 71.0, "kept": True, "instructions": "..."}
    """
    ### YOUR CODE HERE
    # One question on check.json is 1 point. A gain of one question can be luck,
    # so a rewrite is kept only when it gains at least two.
    keep_margin = 2.0
    best = INITIAL_INSTRUCTIONS
    best_check, _ = score(llm, best, check)
    history: list[dict] = [{
        "round": 0,
        "check_score": round(best_check, 2),
        "kept": True,
        "instructions": best,
    }]
    print(f"  start check {best_check:.1f}%  ({llm.calls()} calls)")
    idle = 0

    for round_number in range(1, max_rounds + 1):
        # 80 + 1 + 100 calls per round. Stop before the shared 1,500 limit.
        if llm.calls() > MAX_CALLS - (len(learn) + len(check) + 5):
            break
        _, learn_rows = score(llm, best, learn)
        mistakes = _pick_mistakes(learn_rows)
        anchors = _pick_anchors(learn_rows, mistakes)
        if (not mistakes and not anchors) or best_check >= 97:
            history.append({
                "round": round_number,
                "check_score": round(best_check, 2),
                "kept": False,
                "instructions": best,
            })
            break
        proposal = _clean_instructions(ask(
            llm_creative, _OPTIMIZER_SYSTEM,
            _optimizer_prompt(best, learn_rows, mistakes, anchors),
        ))
        if len(proposal) < 80:
            history.append({
                "round": round_number,
                "check_score": round(best_check, 2),
                "kept": False,
                "instructions": best,
            })
            idle += 1
            if idle >= 2:
                break
            continue
        new_check, _ = score(llm, proposal, check)
        kept = new_check >= best_check + keep_margin
        print(f"  round {round_number}: check {new_check:.1f}%  "
              f"{'kept' if kept else 'discarded'}  ({llm.calls()} calls)")
        history.append({
            "round": round_number,
            "check_score": round(new_check, 2),
            "kept": kept,
            "instructions": proposal,
        })
        if kept:
            best, best_check = proposal, new_check
            idle = 0
        else:
            idle += 1
            if idle >= 2:
                break
    return best, history


# Everything below is provided. No edits are needed.


def load_env_file(path: Path = Path(".env")) -> None:
    """Load the simple KEY=VALUE entries used by this homework."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class LimitedLLM:
    """A DeepSeek model that counts its calls and tokens.

    After ``limit`` calls it stops calling DeepSeek and returns an empty
    reply, so a loop that runs too long cannot cost a lot of money.
    Use it like the usual model: llm.invoke(messages) or
    llm.with_structured_output(MyClass).invoke(messages).
    """

    def __init__(self, model: Any, limit: int, counter: dict | None = None,
                 structured: bool = False):
        from langchain_core.callbacks import UsageMetadataCallbackHandler

        self._model = model
        self._structured = structured
        self.limit = limit
        self.counter = counter if counter is not None else {
            "calls": 0, "lock": threading.Lock(),
            "usage": UsageMetadataCallbackHandler()}

    def invoke(self, messages: Any, config: dict | None = None, **kwargs: Any):
        from langchain_core.messages import AIMessage

        with self.counter["lock"]:
            self.counter["calls"] += 1
            over = self.counter["calls"] > self.limit
        if over:
            return None if self._structured else AIMessage(content="")
        config = dict(config or {})
        config["callbacks"] = list(config.get("callbacks") or []) + [
            self.counter["usage"]]
        return self._model.invoke(messages, config=config, **kwargs)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "LimitedLLM":
        inner = self._model.with_structured_output(schema, **kwargs)
        return LimitedLLM(inner, self.limit, self.counter, structured=True)

    def calls(self) -> int:
        return min(self.counter["calls"], self.limit)

    def tokens(self) -> tuple[int, int]:
        meta = self.counter["usage"].usage_metadata.values()
        return (sum(m.get("input_tokens", 0) for m in meta),
                sum(m.get("output_tokens", 0) for m in meta))


def make_llms(limit: int) -> tuple[LimitedLLM, LimitedLLM]:
    """llm (temperature 0) does the work; llm_creative (0.8) rewrites.

    Both share one call counter and one limit.
    """
    from langchain_deepseek import ChatDeepSeek

    kw: dict[str, Any] = dict(model=os.environ.get("HW5_MODEL", MODEL_NAME),
                              timeout=60, max_retries=2)
    if os.environ.get("DEEPSEEK_API_BASE"):
        kw["api_base"] = os.environ["DEEPSEEK_API_BASE"]
    llm = LimitedLLM(ChatDeepSeek(temperature=0, **kw), limit)
    creative = LimitedLLM(ChatDeepSeek(temperature=0.8, **kw), limit, llm.counter)
    return llm, creative


def ask(llm: Any, system: str, user: str) -> str:
    """One call: a system message and a user message; returns the reply text."""
    try:
        reply = llm.invoke([("system", system), ("user", user)])
    except Exception as exc:  # a failed call counts as an empty reply
        print(f"  (model call failed: {str(exc)[:80]})")
        return ""
    return str(getattr(reply, "content", reply) or "")


def parse_json(text: str) -> dict:
    """The first {...} in the text as a dictionary ({} if there is none)."""
    match = re.search(r"\{.*\}", str(text), re.S)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def to_float(value: Any) -> float | None:
    """12.5, '12.5', '12.5%', '$1,452.4', '(135)' -> a float; else None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "").replace("$", "").replace("%", "")
    negative = text.startswith("(") and text.endswith(")")
    try:
        number = float(text.strip("()"))
    except ValueError:
        return None
    return -number if negative else number


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def calc(formula: str) -> float | None:
    """A safe calculator: + - * / ** ( ), round() and abs() on numbers.

    calc("(1496.5 - 1202.9) / 1202.9 * 100") -> 24.408...
    Returns None if the formula is not valid.
    """

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            right = ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("power too large")
            return _OPS[type(node.op)](ev(node.left), right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("round", "abs") and not node.keywords):
            return {"round": round, "abs": abs}[node.func.id](*map(ev, node.args))
        raise ValueError("not allowed")

    try:
        text = re.sub(r"(?<=\d),(?=\d{3})", "", str(formula))  # 1,452.4 -> 1452.4
        return float(ev(ast.parse(text, mode="eval")))
    except Exception:
        return None


def is_correct(model_answer: float | None, correct_answer: float) -> int:
    """1 if within 0.5% of the correct number (or within 0.01), else 0."""
    if model_answer is None:
        return 0
    tolerance = max(0.005 * abs(correct_answer), 0.01)
    return int(abs(model_answer - correct_answer) <= tolerance)


def question_only(item: dict) -> dict:
    """The item without its answer: what answer() is allowed to see."""
    return {"id": item["id"], "report": item["report"], "question": item["question"]}


def score(llm: Any, instructions: str, items: list[dict],
          answer_fn: Any = None) -> tuple[float, list[dict]]:
    """Answer every item (WORKERS at a time); return (accuracy %, rows)."""
    answer_fn = answer_fn or answer

    def one(item: dict) -> float | None:
        try:
            return answer_fn(llm, instructions, question_only(item))
        except Exception as exc:
            print(f"  (answer() failed on {item['id']}: {str(exc)[:80]})")
            return None

    with ThreadPoolExecutor(WORKERS) as pool:
        answers = list(pool.map(one, items))
    rows = []
    for item, model_answer in zip(items, answers):
        rows.append({"id": item["id"], "question": item["question"],
                     "report": item["report"], "model_answer": model_answer,
                     "correct_answer": item["answer"],
                     "correct": is_correct(model_answer, item["answer"])})
    accuracy = 100 * sum(r["correct"] for r in rows) / max(len(rows), 1)
    return accuracy, rows


def mistake_text(row: dict) -> str:
    """One wrong answer as text, ready to paste into an optimizer prompt."""
    return (f"--- {row['id']}\n{row['report']}\n\nQUESTION: {row['question']}\n"
            f"ANALYST ANSWERED: {row['model_answer']}\n"
            f"CORRECT ANSWER: {row['correct_answer']}")


def load_desk(folder: Path) -> dict[str, Any]:
    """The desk's name and its learn, check and test questions."""
    desk = json.loads((folder / "desk.json").read_text(encoding="utf-8"))
    for name in ("learn", "check", "test"):
        desk[name] = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    return desk


def write_history(history: Any, path: Path) -> None:
    rows = [h for h in (history or []) if isinstance(h, dict)]
    keys = sorted({k for h in rows for k in h}, key=lambda k: (k == "instructions", k))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys or ["round"])
        writer.writeheader()
        writer.writerows(rows)


def write_results(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "question", "model_answer", "correct_answer", "correct"])
        for r in rows:
            writer.writerow([r["id"], r["question"], r["model_answer"],
                             r["correct_answer"], r["correct"]])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FTEC5660 HW5 on one desk")
    parser.add_argument("--desk", required=True, type=Path,
                        help="folder with desk.json, learn.json, check.json, test.json")
    parser.add_argument("--rounds", type=int, default=MAX_ROUNDS,
                        help=f"rounds for improve() (at most {MAX_ROUNDS})")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_env_file()                                        # read the API key
    desk = load_desk(args.desk)                            # Step 2
    print(f"Desk: {desk['desk']}  learn {len(desk['learn'])}, "
          f"check {len(desk['check'])}, test {len(desk['test'])}")
    start = time.time()

    llm, creative = make_llms(MAX_CALLS)                   # Step 3: your loop
    instructions, history = improve(llm, creative, desk["learn"], desk["check"],
                                    min(args.rounds, MAX_ROUNDS))
    if not isinstance(instructions, str) or not instructions.strip():
        raise SystemExit("improve() must return the instructions as text")
    t_in, t_out = llm.tokens()
    print(f"improve(): {llm.calls()} model calls, {t_in:,} / {t_out:,} tokens"
          + ("  (call limit reached!)" if llm.calls() >= MAX_CALLS else ""))
    Path("best_instructions.txt").write_text(instructions, encoding="utf-8")
    write_history(history, Path("history.csv"))

    test_llm, _ = make_llms(5 * len(desk["test"]))         # Step 4: the test
    accuracy, rows = score(test_llm, instructions, desk["test"])
    write_results(rows, Path("results.csv"))
    minutes = (time.time() - start) / 60
    print(f"Wrote best_instructions.txt, history.csv, results.csv ({minutes:.1f} min).")
    print(f"Test score: {sum(r['correct'] for r in rows)}/{len(rows)} "
          f"({accuracy:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
