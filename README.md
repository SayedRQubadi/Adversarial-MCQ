# Adversarial MCQ — a zero-sum game between two Cursor CLI agents

Two Cursor CLI agents play a zero-sum match:

- **Generator** designs a multiple-choice question about a 5×5 bimatrix
  strategic-form game with no pure Nash equilibrium and exactly one
  mixed Nash equilibrium of support ≥3 for both players. The question
  asks about that equilibrium (a specific mixing probability, the value
  of the game, or the equilibrium support). It also provides
  self-contained PyGambit verification code that enumerates every NE,
  asserts the structural properties, computes the targeted quantity,
  and prints `ANSWER: X`. This printed letter is the ground truth.
- **Solver** is a *pure-reasoning* LLM agent. It reads the question
  (rendered via `format.txt`) and must reply with `<<< X >>>`. It runs as
  `agent --print --mode ask`, so it has **no shell, no internet, no
  PyGambit, no Python**. Whatever it computes it has to compute in its
  head. Questions on which this solver fails are the adversarially-hard
  ones we care about.

By default the two roles use **different models**: a strong "thinking"
generator (`claude-opus-4-7-high`) is paired with a cheaper pure-reasoning
solver (`claude-opus-4-7`). Override with `--generator-model` /
`--solver-model`, or set both at once with `--model`.

Per round:

| Outcome                              | Generator | Solver |
| ------------------------------------ | --------- | ------ |
| Solver answers correctly             | −1        | +1     |
| Solver answers incorrectly           | +1        | −1     |
| Generator's verification code fails  | −1        | +1     |

Both agents see the running match history, so the generator can hunt the
solver's weaknesses across rounds.

## Setup

```bash
cd /Users/maziarraissi/adversarial_mcq
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The Cursor CLI (`agent`) must be installed and authenticated. Verify:

```bash
agent --version
agent --list-models | grep -Ei "auto|claude-4.6-opus"
```

## Run a match

```bash
# Defaults: generator=claude-opus-4-7-high, solver=claude-opus-4-7,
# 1 solver attempt per question (single-trial verification).
python arena.py --rounds 10

# Override per-side models:
python arena.py --rounds 10 \
                --generator-model claude-opus-4-7-high \
                --solver-model    claude-opus-4-7

# Run multiple independent solver trials per question, and only add
# questions to verified.jsonl if the solver fails >= 2 of 3 trials.
# (Trial 1 still drives the per-round scoreboard.)
python arena.py --rounds 10 --verify-trials 3 --verify-fail-threshold 2

# Back-compat: --model sets BOTH generator and solver to the same slug.
python arena.py --rounds 10 --model claude-opus-4-7

# Optional non-binding hint to the generator:
python arena.py --rounds 5 --topic-hint "asymmetric payoffs"

# Longer per-call agent timeout (e.g. for thinking models):
python arena.py --rounds 10 --agent-timeout 1800
```

`match` is the default subcommand, so `python arena.py --rounds 10` and
`python arena.py match --rounds 10` are equivalent.

Tip: when piping to `tee`, prefix with `python -u` (or set
`PYTHONUNBUFFERED=1`), or you'll see no output until the end.

Match logs are written to `logs/match_<timestamp>.jsonl` (one JSON object
per line: a meta header, one `round` record per round, a final summary).

## Question database

Every round, the orchestrator records:

- the question itself in `db/questions.jsonl` (deduplicated by SHA-256 of
  the canonicalized question + four options),
- one record per solver trial in `db/attempts.jsonl` (each carries
  `trial` and `trials_total`; with `--verify-trials N`, you'll see N
  attempt records per round), and
- if the question is well-defined and the solver failed at least
  `--verify-fail-threshold` of `--verify-trials` independent attempts,
  the question is also appended to `db/verified.jsonl` -- the curated
  bank of *adversarially hard* questions (deduplicated by question id).

A question record carries a **`well_defined`** boolean. A question is
well-defined iff its verification code ran cleanly *and* printed exactly
one parseable `ANSWER: <A|B|C|D>` line. Failure modes (timeout, non-zero
exit, no answer line, conflicting answer lines, missing options, …) are
captured in `ill_defined_reasons`. Generator-forfeit rounds with at least
a question + 4 options are still recorded, flagged as ill-defined.

Browse the DB:

```bash
# Most recent 20 questions, with attempt counts:
python arena.py list

# Only well-defined ones (these are the "real" question bank):
python arena.py list --well-defined-only --limit 50

# Inspect ill-defined entries to debug bad generator outputs:
python arena.py list --ill-defined-only

# Just the verified (adversarially-hard) bank:
python arena.py list --verified-only --limit 50

# Markdown dump (e.g. share / review):
python arena.py export bank.md
python arena.py export well-defined.md --well-defined-only
python arena.py export verified.md --verified-only
```

The JSONL files are line-delimited JSON, so trivially greppable:

```bash
jq -c 'select(.well_defined)' db/questions.jsonl | wc -l
jq -c 'select(.correct == false)' db/attempts.jsonl
```

## Files

- `arena.py` — orchestrator + `match` / `list` / `export` subcommands.
- `db.py` — append-only JSONL database (hashing, dedup, well-defined gate).
- `prompts/generator.txt` — generator system prompt + tagged-block spec.
- `format.txt` — solver-prompt template (your existing file).
- `example.txt` — example of the original question template style.
- `requirements.txt` — scientific Python deps for the verification venv.
- `db/questions.jsonl`, `db/attempts.jsonl` — the persistent question bank.
- `db/verified.jsonl` — adversarially-hard questions the pure-reasoning
  solver could not solve (deduplicated by question id).
- `logs/` — per-match JSONL logs and per-round verification scripts.
