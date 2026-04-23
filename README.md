# Adversarial MCQ — a zero-sum game between two Cursor CLI agents

Two Cursor CLI agents play a zero-sum match:

- **Generator** designs a multiple-choice question whose correct answer
  realistically requires *executing software* (Python + numpy/scipy/sympy/
  scikit-learn) to determine. It also provides self-contained verification
  code that prints `ANSWER: X`. This printed letter is the ground truth.
- **Solver** reads the question (rendered via `format.txt`) and must reply
  with `<<< X >>>`. It runs in an isolated git worktree with full shell
  access (`--force --worktree solver_r<N>`) and may execute its own code.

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
agent --list-models | grep claude-4.6-opus
```

## Run a match

```bash
python arena.py --rounds 10
# or with the thinking variant + a longer timeout:
python arena.py --rounds 10 --model claude-4.6-opus-high-thinking \
                --agent-timeout 1800
# optional non-binding hint to the generator:
python arena.py --rounds 5 --topic-hint "numerical linear algebra"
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
  the canonicalized question + four options), and
- the solver's attempt against it in `db/attempts.jsonl` (always appended,
  one record per attempt).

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

# Markdown dump (e.g. share / review):
python arena.py export bank.md
python arena.py export well-defined.md --well-defined-only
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
- `logs/` — per-match JSONL logs and per-round verification scripts.
