"""
Adversarial MCQ arena: a zero-sum game between two Cursor CLI agents.

  - GENERATOR: produces a multiple-choice question + self-contained Python
    verification code (in a tagged-block format). Runs as `agent --print
    --mode ask` (read-only -- it only emits text).

  - SOLVER:    receives the question rendered through `format.txt` and must
    answer with `<<< X >>>`. Runs as `agent --print --force --worktree
    solver_r<N>` so it has full shell access in an isolated git worktree.

Ground truth for each round is taken from the verification code's printed
`ANSWER: X` line (this overrides the generator's own declaration).

Scoring (per round):
    solver correct  -> solver +1, generator -1
    solver wrong    -> solver -1, generator +1
    generator code fails / unparseable -> generator forfeits (gen -1, solver +1)
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import re
import shutil
import subprocess
import sys
import textwrap
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import db

ROOT = Path(__file__).resolve().parent
VENV_PY = ROOT / ".venv" / "bin" / "python"
PROMPTS_DIR = ROOT / "prompts"
LOGS_DIR = ROOT / "logs"
FORMAT_TEMPLATE = ROOT / "format.txt"
GENERATOR_TEMPLATE = PROMPTS_DIR / "generator.txt"

DEFAULT_MODEL = "claude-4.6-opus-high-thinking"
AGENT_BIN = shutil.which("agent") or "agent"

# How long to wait for each agent invocation. Opus 4.6 *thinking* variants
# can spend many minutes reasoning on a hard problem; give them headroom.
AGENT_TIMEOUT_S = 1800
# How long the generator's verification code is allowed to run.
CODE_TIMEOUT_S = 60


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------


@dataclass
class RoundResult:
    round: int
    question: str
    options: dict           # {"A": ..., "B": ..., "C": ..., "D": ...}
    declared_answer: Optional[str]
    ground_truth: Optional[str]      # from verification code
    solver_answer: Optional[str]
    solver_correct: Optional[bool]
    generator_forfeit: bool
    gen_score_delta: int
    solver_score_delta: int
    code: str
    code_stdout: str
    code_stderr: str
    generator_raw: str
    solver_raw: str
    notes: str = ""


# ---------------------------------------------------------------------------
# Pretty printing
# ---------------------------------------------------------------------------


_BOLD = "\033[1m"
_DIM = "\033[2m"
_RED = "\033[31m"
_GREEN = "\033[32m"
_YELLOW = "\033[33m"
_BLUE = "\033[34m"
_MAGENTA = "\033[35m"
_CYAN = "\033[36m"
_RESET = "\033[0m"


def _c(s: str, color: str) -> str:
    if not sys.stdout.isatty():
        return s
    return f"{color}{s}{_RESET}"


def banner(text: str, color: str = _CYAN) -> None:
    line = "=" * max(8, len(text) + 4)
    print()
    print(_c(line, color))
    print(_c(f"  {text}", color))
    print(_c(line, color))


# ---------------------------------------------------------------------------
# Tagged-block parsing
# ---------------------------------------------------------------------------

_TAG_RE_CACHE: dict[str, re.Pattern[str]] = {}


def _tag_re(name: str) -> re.Pattern[str]:
    if name not in _TAG_RE_CACHE:
        # Match <<<NAME>>> ... <<</NAME>>> non-greedy across lines.
        _TAG_RE_CACHE[name] = re.compile(
            rf"<<<{re.escape(name)}>>>\s*(.*?)\s*<<</{re.escape(name)}>>>",
            re.DOTALL,
        )
    return _TAG_RE_CACHE[name]


def extract_block(text: str, name: str) -> Optional[str]:
    m = _tag_re(name).search(text)
    return m.group(1) if m else None


_ANSWER_LINE_RE = re.compile(r"^\s*ANSWER:\s*([ABCD])\s*$", re.MULTILINE)
_SOLVER_ANSWER_RE = re.compile(r"<<<\s*([ABCD])\s*>>>")


def parse_code_answer(stdout: str) -> Optional[str]:
    """Return the *last* `ANSWER: X` line from the verification code's stdout."""
    matches = _ANSWER_LINE_RE.findall(stdout)
    return matches[-1] if matches else None


def parse_solver_answer(text: str) -> Optional[str]:
    """Return the *last* `<<< X >>>` letter the solver emitted."""
    matches = _SOLVER_ANSWER_RE.findall(text)
    return matches[-1] if matches else None


# ---------------------------------------------------------------------------
# Cursor agent invocation
# ---------------------------------------------------------------------------


def cleanup_worktree(name: str) -> None:
    """Best-effort removal of a Cursor-CLI-managed worktree + its branch."""
    wt_root = Path.home() / ".cursor" / "worktrees" / ROOT.name / name
    try:
        subprocess.run(
            ["git", "-C", str(ROOT), "worktree", "remove", "--force", str(wt_root)],
            capture_output=True, text=True, check=False, timeout=30,
        )
    except Exception:
        pass
    try:
        subprocess.run(
            ["git", "-C", str(ROOT), "branch", "-D", name],
            capture_output=True, text=True, check=False, timeout=30,
        )
    except Exception:
        pass
    try:
        subprocess.run(
            ["git", "-C", str(ROOT), "worktree", "prune"],
            capture_output=True, text=True, check=False, timeout=30,
        )
    except Exception:
        pass


def run_agent(
    prompt: str,
    *,
    model: str,
    mode: Optional[str] = None,           # None | "ask" | "plan"
    worktree: Optional[str] = None,       # name for --worktree
    workspace: Optional[Path] = None,
    force: bool = False,
    timeout: Optional[int] = None,
) -> tuple[str, str, int]:
    """Invoke `agent --print` and return (stdout, stderr, returncode)."""
    cmd: list[str] = [
        AGENT_BIN,
        "--print",
        "--trust",
        "--model", model,
        "--output-format", "text",
    ]
    if mode:
        cmd += ["--mode", mode]
    if force:
        cmd.append("--force")
    if worktree:
        cmd += ["--worktree", worktree]
    if workspace:
        cmd += ["--workspace", str(workspace)]
    cmd.append(prompt)

    effective_timeout = timeout if timeout is not None else AGENT_TIMEOUT_S
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=effective_timeout,
            check=False,
        )
        return proc.stdout, proc.stderr, proc.returncode
    except subprocess.TimeoutExpired as e:
        partial = e.stdout if isinstance(e.stdout, str) else ""
        return partial or "", \
               f"[arena] agent timed out after {effective_timeout}s", 124


# ---------------------------------------------------------------------------
# Verification-code execution
# ---------------------------------------------------------------------------


def run_verification_code(code: str, round_num: int) -> tuple[str, str, int]:
    """Run the generator's code in our venv. Returns (stdout, stderr, rc)."""
    work_dir = LOGS_DIR / "code_runs"
    work_dir.mkdir(parents=True, exist_ok=True)
    script_path = work_dir / f"round_{round_num:03d}.py"
    script_path.write_text(code)

    if not VENV_PY.exists():
        return "", f"[arena] venv python missing at {VENV_PY}", 127

    try:
        proc = subprocess.run(
            [str(VENV_PY), str(script_path)],
            capture_output=True,
            text=True,
            timeout=CODE_TIMEOUT_S,
            cwd=str(work_dir),
            check=False,
        )
        return proc.stdout, proc.stderr, proc.returncode
    except subprocess.TimeoutExpired as e:
        return (e.stdout or ""), \
               f"[arena] code timed out after {CODE_TIMEOUT_S}s", 124


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------


def load_format_template() -> str:
    """Load format.txt and extract the literal triple-quoted template body."""
    raw = FORMAT_TEMPLATE.read_text()
    m = re.search(r'"""\s*\n(.*?)\n"""', raw, re.DOTALL)
    if not m:
        raise RuntimeError(
            "Could not locate the triple-quoted template inside format.txt"
        )
    return m.group(1)


def build_solver_prompt(question: str, options: dict[str, str]) -> str:
    template = load_format_template()
    return template.format(
        QUESTION=question.strip(),
        OPTION_A=options["A"].strip(),
        OPTION_B=options["B"].strip(),
        OPTION_C=options["C"].strip(),
        OPTION_D=options["D"].strip(),
    )


def render_history(history: list[RoundResult]) -> str:
    if not history:
        return "(no rounds yet -- this is round 1)"
    chunks: list[str] = []
    for r in history:
        gt = r.ground_truth or "?"
        sa = r.solver_answer or "?"
        outcome = (
            "GENERATOR FORFEIT" if r.generator_forfeit
            else ("SOLVER CORRECT" if r.solver_correct else "SOLVER WRONG")
        )
        q_short = r.question.strip().splitlines()[0][:160]
        chunks.append(textwrap.dedent(f"""\
            Round {r.round}: {outcome}
              question (first line): {q_short}
              ground truth: {gt}    solver answered: {sa}
        """))
    return "\n".join(chunks)


def build_generator_prompt(history: list[RoundResult],
                           topic_hint: Optional[str]) -> str:
    template = GENERATOR_TEMPLATE.read_text()
    prompt = template.replace("{HISTORY}", render_history(history))
    if topic_hint:
        prompt += (
            "\n\nAdditional designer note for this round (non-binding hint):\n"
            f"  {topic_hint}\n"
        )
    return prompt


# ---------------------------------------------------------------------------
# One round
# ---------------------------------------------------------------------------


def play_round(
    round_num: int,
    history: list[RoundResult],
    *,
    model: str,
    topic_hint: Optional[str],
    match_log_name: str,
    db_index: dict,
) -> RoundResult:
    banner(f"ROUND {round_num} -- GENERATOR (model={model})", _MAGENTA)

    gen_prompt = build_generator_prompt(history, topic_hint)
    gen_stdout, gen_stderr, gen_rc = run_agent(
        gen_prompt, model=model, mode="ask",
    )
    if gen_rc != 0:
        print(_c(f"[generator exited with code {gen_rc}]", _YELLOW))
        if gen_stderr.strip():
            print(_c(gen_stderr.strip()[:2000], _DIM))

    question = extract_block(gen_stdout, "QUESTION")
    opt_a = extract_block(gen_stdout, "OPTION_A")
    opt_b = extract_block(gen_stdout, "OPTION_B")
    opt_c = extract_block(gen_stdout, "OPTION_C")
    opt_d = extract_block(gen_stdout, "OPTION_D")
    code = extract_block(gen_stdout, "CODE")
    declared = extract_block(gen_stdout, "ANSWER")
    if declared:
        declared = declared.strip().upper()[:1] if declared.strip() else None

    options = {"A": opt_a or "", "B": opt_b or "",
               "C": opt_c or "", "D": opt_d or ""}

    notes_parts: list[str] = []

    have_min_blocks = bool(question) and all(
        options[k] for k in ("A", "B", "C", "D")
    )
    missing = [
        n for n, v in [("QUESTION", question), ("OPTION_A", opt_a),
                       ("OPTION_B", opt_b), ("OPTION_C", opt_c),
                       ("OPTION_D", opt_d), ("CODE", code)]
        if not v
    ]

    code_stdout = code_stderr = ""
    code_rc = 0
    code_timed_out = False
    ground_truth: Optional[str] = None

    if code:
        print(_c("Generator produced a question. Running verification code...",
                 _DIM))
        code_stdout, code_stderr, code_rc = run_verification_code(
            code, round_num,
        )
        # subprocess.TimeoutExpired -> our wrapper returns rc=124 with a
        # diagnostic on stderr. Use that to flag a timeout to the DB layer.
        if code_rc == 124 and "timed out" in code_stderr:
            code_timed_out = True
        ground_truth = parse_code_answer(code_stdout)
    elif missing:
        notes_parts.append(f"generator omitted blocks: {missing}")

    well_defined, ill_reasons = db.evaluate_well_defined(
        question=question,
        options=options,
        code=code,
        code_stdout=code_stdout,
        code_stderr=code_stderr,
        code_returncode=code_rc,
        code_timed_out=code_timed_out,
    )

    forfeit = ground_truth is None
    if forfeit:
        if ill_reasons:
            notes_parts.append("forfeit: " + "; ".join(ill_reasons))
        print(_c(f"GENERATOR FORFEIT: {ill_reasons or ['no parseable ground truth']}",
                 _RED))
        if code_stderr.strip():
            print(_c(textwrap.indent(code_stderr.strip()[:1500], "  "), _DIM))
    else:
        if declared and declared != ground_truth:
            notes_parts.append(
                f"declared answer {declared!r} != code-derived "
                f"{ground_truth!r} (using code as ground truth)"
            )
        print(_c(f"Ground truth (from code): {ground_truth}", _GREEN))
        print(_c(f"Well-defined: {well_defined}", _DIM))

    if question:
        print(_c("Question preview:", _DIM))
        preview = question.strip().splitlines()
        for line in preview[:6]:
            print("  " + line)
        if len(preview) > 6:
            print(_c(f"  ... ({len(preview)-6} more lines)", _DIM))

    # ---- Solver phase (only if we have something fair to ask) ----
    solver_stdout = ""
    solver_answer: Optional[str] = None
    correct: Optional[bool] = None
    worktree_name: Optional[str] = None

    if forfeit:
        gen_delta, solver_delta = -1, +1
    else:
        banner(f"ROUND {round_num} -- SOLVER (model={model})", _BLUE)
        solver_prompt = build_solver_prompt(question or "", options)
        worktree_name = f"solver_r{round_num:03d}"
        solver_stdout, solver_stderr, solver_rc = run_agent(
            solver_prompt,
            model=model,
            force=True,
            worktree=worktree_name,
        )
        if solver_rc != 0:
            print(_c(f"[solver exited with code {solver_rc}]", _YELLOW))
            if solver_stderr.strip():
                print(_c(solver_stderr.strip()[:2000], _DIM))

        solver_answer = parse_solver_answer(solver_stdout)
        if solver_answer is None:
            notes_parts.append(
                "solver did not emit a parseable <<< X >>> answer"
            )
            correct = False
        else:
            correct = (solver_answer == ground_truth)

        if correct:
            gen_delta, solver_delta = -1, +1
            print(_c(
                f"SOLVER CORRECT  (answered {solver_answer}, "
                f"truth {ground_truth})",
                _GREEN,
            ))
        else:
            gen_delta, solver_delta = +1, -1
            print(_c(
                f"SOLVER WRONG    (answered {solver_answer}, "
                f"truth {ground_truth})",
                _RED,
            ))

        cleanup_worktree(worktree_name)

    # ---- Persist to the question + attempt database ----
    if have_min_blocks:
        try:
            qid, was_new = db.record_question(
                question=question or "",
                options=options,
                code=code or "",
                declared_answer=declared,
                ground_truth=ground_truth,
                code_stdout=code_stdout,
                code_stderr=code_stderr,
                code_returncode=code_rc,
                code_timed_out=code_timed_out,
                well_defined=well_defined,
                well_defined_reasons=ill_reasons,
                match_log=match_log_name,
                round_num=round_num,
                generator_model=model,
                topic_hint=topic_hint,
                existing_index=db_index,
            )
            tag = "new" if was_new else "duplicate of existing"
            print(_c(
                f"DB: question {qid[:12]} ({tag}); well_defined={well_defined}",
                _DIM,
            ))
            db.record_attempt(
                question_id=qid,
                solver_model=model,
                solver_answer=solver_answer,
                ground_truth=ground_truth,
                correct=correct,
                generator_forfeit=forfeit,
                match_log=match_log_name,
                round_num=round_num,
                solver_raw_excerpt=solver_stdout,
            )
        except Exception as e:  # pragma: no cover -- defensive
            print(_c(f"[db] failed to persist round: {e!r}", _YELLOW))
    else:
        print(_c(
            "DB: skipped (generator did not produce question + 4 options)",
            _DIM,
        ))

    return RoundResult(
        round=round_num,
        question=question or "",
        options=options,
        declared_answer=declared,
        ground_truth=ground_truth,
        solver_answer=solver_answer,
        solver_correct=correct,
        generator_forfeit=forfeit,
        gen_score_delta=gen_delta,
        solver_score_delta=solver_delta,
        code=code or "",
        code_stdout=code_stdout,
        code_stderr=code_stderr,
        generator_raw=gen_stdout,
        solver_raw=solver_stdout,
        notes="; ".join(notes_parts),
    )


# ---------------------------------------------------------------------------
# Match driver
# ---------------------------------------------------------------------------


def run_match(rounds: int, model: str, topic_hint: Optional[str]) -> None:
    if not VENV_PY.exists():
        print(_c(
            f"ERROR: venv python not found at {VENV_PY}.\n"
            "Run:  python3 -m venv .venv && "
            ".venv/bin/pip install -r requirements.txt",
            _RED,
        ))
        sys.exit(1)
    if not GENERATOR_TEMPLATE.exists():
        print(_c(f"ERROR: missing prompt template {GENERATOR_TEMPLATE}", _RED))
        sys.exit(1)
    if not FORMAT_TEMPLATE.exists():
        print(_c(f"ERROR: missing {FORMAT_TEMPLATE}", _RED))
        sys.exit(1)

    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = LOGS_DIR / f"match_{ts}.jsonl"

    banner(
        f"ADVERSARIAL MCQ MATCH  rounds={rounds}  model={model}",
        _CYAN,
    )
    print(_c(f"Logging to {log_path}", _DIM))
    db_index = db.load_question_index()
    print(_c(
        f"Question DB: {len(db_index)} unique questions on file at "
        f"{db.QUESTIONS_PATH}",
        _DIM,
    ))

    history: list[RoundResult] = []
    gen_score = 0
    solver_score = 0

    with log_path.open("w") as logf:
        meta = {
            "type": "match_meta",
            "timestamp": ts,
            "model": model,
            "rounds": rounds,
            "topic_hint": topic_hint,
        }
        logf.write(json.dumps(meta) + "\n")
        logf.flush()

        for r in range(1, rounds + 1):
            try:
                result = play_round(
                    r, history,
                    model=model, topic_hint=topic_hint,
                    match_log_name=log_path.name,
                    db_index=db_index,
                )
            except KeyboardInterrupt:
                print(_c("\n[interrupted by user]", _YELLOW))
                break
            except Exception as e:  # pragma: no cover -- defensive
                print(_c(f"[round {r} crashed: {e!r}]", _RED))
                continue

            history.append(result)
            gen_score += result.gen_score_delta
            solver_score += result.solver_score_delta

            record = {"type": "round", **asdict(result),
                      "running_gen_score": gen_score,
                      "running_solver_score": solver_score}
            logf.write(json.dumps(record) + "\n")
            logf.flush()

            print(_c(
                f"Running score after round {r}:  "
                f"GENERATOR {gen_score:+d}   SOLVER {solver_score:+d}",
                _BOLD,
            ))

        final = {
            "type": "match_final",
            "rounds_played": len(history),
            "gen_score": gen_score,
            "solver_score": solver_score,
        }
        logf.write(json.dumps(final) + "\n")

    banner("MATCH COMPLETE", _CYAN)
    print(_c(f"Rounds played: {len(history)}", _BOLD))
    print(_c(f"  GENERATOR final score: {gen_score:+d}", _MAGENTA))
    print(_c(f"  SOLVER    final score: {solver_score:+d}", _BLUE))
    if gen_score > solver_score:
        print(_c("Winner: GENERATOR", _MAGENTA + _BOLD))
    elif solver_score > gen_score:
        print(_c("Winner: SOLVER", _BLUE + _BOLD))
    else:
        print(_c("Result: DRAW", _YELLOW + _BOLD))
    print(_c(f"Full log: {log_path}", _DIM))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _add_match_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--rounds", type=int, default=10,
                   help="Number of rounds in the match (default: 10).")
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help=f"Cursor model slug (default: {DEFAULT_MODEL}).")
    p.add_argument("--topic-hint", default=None,
                   help="Optional non-binding hint shown to the generator "
                        "(e.g. 'numerical linear algebra').")
    p.add_argument("--agent-timeout", type=int, default=AGENT_TIMEOUT_S,
                   help=f"Per-agent-invocation timeout in seconds "
                        f"(default: {AGENT_TIMEOUT_S}).")


def cmd_list(args: argparse.Namespace) -> None:
    """Print recent questions from the database."""
    qs = list(db.filter_questions(
        well_defined_only=args.well_defined_only,
        ill_defined_only=args.ill_defined_only,
    ))
    if args.limit:
        qs = qs[-args.limit:]

    if not qs:
        print(_c("No questions match those filters.", _YELLOW))
        return

    n_total = sum(1 for _ in db.iter_questions())
    n_well = sum(1 for q in db.iter_questions() if q.get("well_defined"))
    print(_c(
        f"Database: {n_total} unique questions  "
        f"({n_well} well-defined, {n_total - n_well} ill-defined)",
        _BOLD,
    ))
    print(_c(f"Showing {len(qs)} entr{'y' if len(qs) == 1 else 'ies'}\n", _DIM))

    for q in qs:
        wd = q.get("well_defined")
        wd_color = _GREEN if wd else _RED
        wd_label = "WELL-DEFINED" if wd else "ILL-DEFINED"
        first_line = (q.get("question") or "").strip().splitlines()
        first_line = first_line[0][:140] if first_line else "(no question text)"
        stats = db.question_stats(q["id"])
        print(_c(f"[{q['id'][:12]}] {wd_label}", wd_color + _BOLD), end="  ")
        print(_c(
            f"first_seen={q.get('first_seen','?')[:19]}  "
            f"truth={q.get('ground_truth') or '?'}  "
            f"declared={q.get('declared_answer') or '?'}  "
            f"attempts={stats['attempts']} solver_correct={stats['solver_correct']}",
            _DIM,
        ))
        print(f"  Q: {first_line}")
        if not wd:
            for r in q.get("ill_defined_reasons", []):
                print(_c(f"     - {r}", _RED))
        print()


def cmd_export(args: argparse.Namespace) -> None:
    """Write a Markdown dump of the question DB."""
    out_path = Path(args.output).expanduser().resolve()
    qs = list(db.filter_questions(
        well_defined_only=args.well_defined_only,
        ill_defined_only=args.ill_defined_only,
    ))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w") as f:
        f.write("# Adversarial MCQ -- question bank\n\n")
        f.write(f"_Exported: {_dt.datetime.now().isoformat(timespec='seconds')}_\n\n")
        f.write(f"Total entries in this export: **{len(qs)}**\n\n")
        f.write("---\n\n")
        for i, q in enumerate(qs, 1):
            stats = db.question_stats(q["id"])
            wd = "WELL-DEFINED" if q.get("well_defined") else "ILL-DEFINED"
            f.write(f"## {i}. `{q['id'][:12]}` -- {wd}\n\n")
            f.write(f"- First seen: `{q.get('first_seen','?')}` "
                    f"(round {q.get('first_seen_round','?')} of "
                    f"`{q.get('first_seen_match','?')}`)\n")
            f.write(f"- Generator model: `{q.get('generator_model','?')}`\n")
            if q.get("topic_hint"):
                f.write(f"- Topic hint: {q['topic_hint']}\n")
            f.write(f"- Ground truth (from code): **{q.get('ground_truth') or '?'}**  "
                    f"Declared: {q.get('declared_answer') or '?'}\n")
            f.write(f"- Solver attempts: {stats['attempts']}  "
                    f"correct: {stats['solver_correct']}\n")
            if not q.get("well_defined"):
                f.write("- Ill-defined reasons:\n")
                for r in q.get("ill_defined_reasons", []):
                    f.write(f"  - {r}\n")
            f.write("\n### Question\n\n")
            f.write(q.get("question", "").strip() + "\n\n")
            f.write("### Options\n\n")
            for k in ("A", "B", "C", "D"):
                f.write(f"- **{k}.** {q['options'].get(k,'').strip()}\n")
            f.write("\n### Verification code\n\n")
            f.write("```python\n")
            f.write(q.get("code", "").rstrip() + "\n")
            f.write("```\n\n")
            if q.get("code_stdout"):
                f.write("### Code stdout\n\n```\n")
                f.write(q["code_stdout"].rstrip() + "\n```\n\n")
            f.write("---\n\n")

    print(_c(f"Wrote {len(qs)} question(s) to {out_path}", _GREEN))


def main() -> None:
    p = argparse.ArgumentParser(
        description=(
            "Run a zero-sum adversarial MCQ match between two Cursor CLI "
            "agents, or inspect the question database."
        ),
    )
    sub = p.add_subparsers(dest="cmd")

    pm = sub.add_parser("match", help="Run a match (default).")
    _add_match_args(pm)

    pl = sub.add_parser("list", help="List questions in the database.")
    pl.add_argument("--limit", type=int, default=20,
                    help="Show the most recent N entries (default: 20). "
                         "Use 0 for unlimited.")
    g = pl.add_mutually_exclusive_group()
    g.add_argument("--well-defined-only", action="store_true",
                   help="Only show well-defined questions.")
    g.add_argument("--ill-defined-only", action="store_true",
                   help="Only show ill-defined questions.")

    pe = sub.add_parser("export", help="Export the database to Markdown.")
    pe.add_argument("output", help="Output path (e.g. bank.md).")
    g2 = pe.add_mutually_exclusive_group()
    g2.add_argument("--well-defined-only", action="store_true",
                    help="Only export well-defined questions.")
    g2.add_argument("--ill-defined-only", action="store_true",
                    help="Only export ill-defined questions.")

    # Allow legacy: `python arena.py --rounds N` -> implicit `match` subcommand.
    raw = sys.argv[1:]
    known = {"match", "list", "export", "-h", "--help"}
    if raw and raw[0] not in known and not raw[0].startswith("-h"):
        # First positional isn't a subcommand -> assume match.
        if raw[0].startswith("-"):
            raw = ["match", *raw]
    elif not raw:
        raw = ["match"]

    args = p.parse_args(raw)

    if args.cmd == "list":
        cmd_list(args)
        return
    if args.cmd == "export":
        cmd_export(args)
        return

    # Default: run a match.
    global AGENT_TIMEOUT_S
    AGENT_TIMEOUT_S = args.agent_timeout
    run_match(args.rounds, args.model, args.topic_hint)


if __name__ == "__main__":
    main()
