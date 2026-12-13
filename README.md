# FTEC5660 Homework 5: A Self-Improving Analyst

An equity research desk answers questions about company annual reports in its
own **house style**. For example, it may always answer "the change in revenue"
as a percentage, or "growth over three years" as an average per year. The
house style is **not written down anywhere**. New analysts learn it by being
corrected.

In this homework your LLM analyst learns the house style the same way. You
build a **self-improving loop** (Pattern 16, Learning and Adaptation; Tutorial
11, Part 3):

```
   instructions ──► answer last quarter's questions ──► compare with the desk
        ▲                                                       │
        │ keep the new version only if it scores better         ▼
   new instructions ◄────────── an optimizer LLM reads the mistakes
```

**We grade your loop, not your instructions.** Task 1 runs your `improve()`
on a different desk (also a research desk, with the same kinds of questions)
whose house style is different. Rules you copy by hand from this desk's
answers will not help there: only a loop that really learns will.

## The data

`public_desk/` is the Harbour Equity Research desk:

| File | Questions | What it is for |
| --- | --- | --- |
| `learn.json` | 80 | last quarter's questions **with the desk's answers**: find the mistakes here |
| `check.json` | 100 | more answered questions: test a new version here before you keep it |
| `test.json` | 100 | new questions, used only at the end to print your score |

Each question is about a **real** table and its notes from a company's annual
report (from the TAT-QA dataset, see below). One item looks like this (shortened):

```json
{
  "id": "L000",
  "report": "TABLE\n | 2019 | 2018\nPackaging | 110 | 102\n...\n\nTEXT\n[1] ...",
  "question": "What was the average Packaging over 2018 and 2019?",
  "answer": 106.0
}
```

`answer` is always a number: an amount in the units of the table, or a
percentage written as a number (12.5 means 12.5%). An answer is **correct** if
it is within 0.5% of the desk's number (or within 0.01). So **do not round**:
3.0 for 3.0221 is wrong. Watch for optimizer rules like "round to one decimal".

## Setup

You need **Python 3.10 or newer** (on a Mac, the built-in `python3` may be 3.9:
install a newer Python, e.g. from python.org, and use `python3.12 -m venv .venv`).

```bash
git clone <your fork's url>
cd FTEC5660-HW5
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
echo "DEEPSEEK_API_KEY=your_key_here" > .env
python3 hw5.py --desk public_desk
```

The starter runs as it is, without learning anything. It prints the score of
`INITIAL_INSTRUCTIONS` on `test.json` and writes:

- `best_instructions.txt`: the instructions your loop kept,
- `history.csv`: one row per round of your loop,
- `results.csv`: every test question with your answer and the desk's answer.

A full run with a working loop takes about 5-15 minutes and about US$0.30-0.50
of DeepSeek credit.

## What you write

In `hw5.py`:

| Part | Must you change it? | What it is |
| --- | --- | --- |
| `improve(llm, llm_creative, learn, check, max_rounds)` | **yes** (`### YOUR CODE HERE`) | your self-improving loop; returns `(best_instructions, history)` |
| `INITIAL_INSTRUCTIONS` | optional | where the loop starts (do **not** write this desk's house style here) |
| `answer(llm, instructions, item)` | optional | how the analyst answers one question; e.g. ask for a formula and compute it with `calc()` |

`llm` (temperature 0) answers the questions. `llm_creative` (temperature 0.8)
is for your optimizer, which writes new instructions. Useful helpers, all
provided:

| Helper | What it does |
| --- | --- |
| `score(llm, instructions, items)` | answers every item, returns `(accuracy %, rows)`; each row has `id`, `question`, `report`, `model_answer`, `correct_answer`, `correct` |
| `mistake_text(row)` | one wrong row as text, ready for your optimizer prompt |
| `ask(llm, system, user)` | one model call, returns the reply text |
| `parse_json(text)`, `to_float(x)` | read the model's JSON reply / a number |
| `calc(formula)` | a safe calculator: `calc("(169.8 - 157.5) / 157.5 * 100")` |

Limits (set in `hw5.py`, the same when we grade): at most **5 rounds** and
**1,500 model calls** in `improve()`. After 1,500 calls the model returns empty
replies, so stop before that. One `score()` on `check.json` is 100 calls.

## Data source

The tables and their notes come from TAT-QA (Zhu et al., "TAT-QA: A Question
Answering Benchmark on a Hybrid of Tabular and Textual Content in Finance",
ACL 2021, <https://github.com/NExTplusplus/TAT-QA>), licence CC BY 4.0. The
questions and the desks' answers were written for this course.

## Homework 5 solution

```mermaid
flowchart TD
    start[Plain instructions] --> check0[Score on check.json]
    check0 --> learn[Score on learn.json]
    learn --> sample[One mistake per wrong kind, and one correct example per kind that is already right]
    sample --> opt[llm_creative rewrites the full instructions as formulas]
    opt --> check1[Score the rewrite on check.json]
    check1 --> keep{At least 2 points higher?}
    keep -->|yes| best[Keep the rewrite]
    keep -->|no| old[Discard it]
    best --> learn
    old --> learn
    best --> stop[Stop if check is at least 97, or two rounds in a row are not kept]
    stop --> calc[On each question the analyst returns a formula]
    calc --> exact[calc evaluates it]
```

The loop starts from instructions that name no house style. Each round scores those instructions on last quarter's 80 questions and shows the optimizer one mistake from each kind that is still wrong, plus one correct answer for every kind that is already right. The optimizer must write a formula for every kind. It is not allowed to say "keep the old convention", to name a company, or to add a rounding rule. A rewrite is kept only when its score on `check.json` is at least 2 points higher. The loop stops when that score is at least 97, or when two rounds in a row are not kept, and never runs past 5 rounds. The analyst does not do the arithmetic. It returns a formula, and `calc()` evaluates it. One model call per question.

### Check score by round

| Round | Check score | Kept |
| --- | --- | --- |
| 0, the start | 56.0% | starting point |
| 1 | 98.0% | yes |
| 2 | 98.0% | no new rewrite; stopped because check was already above 97 |

```text
check %
100 |            *
 80 |            *
 60 |  *
 40 |
     +--+--+--+
       0  1  2
```

`test.json`: 100/100, 100.0%. A second pass over `check.json` with the same instructions was also 100/100. The 98% in round 1 is two answers that slipped on that pass; the formulas themselves were not changed afterwards. `improve()` used 361 calls.

### What the loop found

`best_instructions.txt` states one formula per wording, and it does not mention a company:

- **Change** is a percentage of the earlier value, `(later - earlier) / earlier * 100`, sign kept.
- **Growth** is a compound annual rate, `((later / earlier) ^ (1 / n) - 1) * 100`. One step means `n = 1`, which is the same as a percentage change.
- **Share** is `part / total * 100`. A change in a share is the difference of the two shares, in percentage points, not the percentage change rule.
- **By how much** is an amount: `later - earlier` for an increase, `earlier - later` for a decrease.
- **Average** is the sum divided by the count.
- **Ratio** is `part / total` with no `* 100`.

The split between ratio and share is the easy one to get slightly wrong, and the loop kept it: ratio stays a plain quotient, share is in percent. Growth's `n` is the other soft spot. "The number of periods between the dates" can be read as the number of steps or as the number of columns included. On this desk a one-year step is `n = 1`, and the test answers follow that. Nothing in the file tells the analyst to round.

### A remaining miss

This run of `test.json` has no wrong answer. The miss the loop is still exposed to showed up as the two check answers that failed on the first pass and were right when the same instructions were scored again. Both times the formula was already the desk's formula. The analyst had read the wrong cell, or counted `n` one step off, and `calc()` then did that wrong arithmetic exactly. A second sample of the same kind is what would catch it. The keep rule does not, because two questions out of 100 are inside the noise the margin was built to ignore.

## Task 3: Reflection

A good partnership is a split of jobs. The person decides what counts as done, what may be signed, and when silence is the right answer. The model drafts, searches, and proposes. It does not get to be the record.

Four rules follow from that.

1. The model may propose a number. A calculator, a table, or a second source has to produce it. In this homework the model writes the formula and `calc()` evaluates it. The three test answers that were wrong in an earlier run were wrong because the sentence said "keep the old habit" and the model then picked a percentage for an amount. An explicit formula, evaluated outside the model, is the fix.

2. A new version is kept only when it beats the old one by more than one lucky question. The person sets that margin before the run. The model does not get to declare its own rewrite a success.

3. Reliance has a budget. Use the model on the part you can check quickly, and keep doing the part you would otherwise forget how to do. If I never read a row against a question, I cannot tell a right formula on the wrong cell from a right answer.

4. The agent should make a person harder to fool, not easier to impress. Building the loop did that in a small way: the first draft of the instructions sounded finished and was wrong on almost half the questions. The useful object was the list of mistakes, not the prose.

Tomorrow that means I read the disagreement before I accept the rewrite, and I leave a rule unstated only when I am willing to be graded on the guess.
