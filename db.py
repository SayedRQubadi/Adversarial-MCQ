"""
Append-only JSONL database for the adversarial-MCQ arena.

Three files live under `db/`:

  - `questions.jsonl`  -- one JSON record per *unique* question (deduplicated
    by SHA-256 of the canonicalized question text + the four option strings).
    Each record carries a `well_defined` boolean: True iff the generator's
    verification code ran cleanly (returncode 0, no timeout) AND printed
    exactly one parseable `ANSWER: <A|B|C|D>` line.

  - `attempts.jsonl` -- one JSON record per solver attempt, linked to a
    question by `question_id`. Always appended (no dedupe), so we can study
    how often a given question fools the solver across matches.

  - `verified.jsonl` -- the curated bank of *adversarially hard* questions:
    well-defined questions on which the pure-reasoning (no-tools) solver
    failed at least once. Deduplicated by `question_id`.

All three files are line-delimited JSON ("JSON Lines"), so they're trivially
greppable, easy to back up, and crash-safe to append to.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

ROOT = Path(__file__).resolve().parent
DB_DIR = ROOT / "db"
QUESTIONS_PATH = DB_DIR / "questions.jsonl"
ATTEMPTS_PATH = DB_DIR / "attempts.jsonl"
VERIFIED_PATH = DB_DIR / "verified.jsonl"

_ANSWER_LINE_RE = re.compile(r"^\s*ANSWER:\s*([ABCD])\s*$", re.MULTILINE)
_PYGAMBIT_USAGE_RE = re.compile(r"\b(?:pygambit|gambit)\b", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Hashing / canonicalization
# ---------------------------------------------------------------------------


def _normalize_ws(s: str) -> str:
    """Collapse runs of whitespace; strip leading/trailing whitespace."""
    return re.sub(r"\s+", " ", s).strip()


def question_hash(question: str, options: dict[str, str]) -> str:
    """Stable SHA-256 hex digest over (question + four options).

    Whitespace is normalized so that trivial reformatting of the same question
    does not produce a different hash.
    """
    parts = [_normalize_ws(question)]
    for letter in ("A", "B", "C", "D"):
        parts.append(f"{letter}:{_normalize_ws(options.get(letter, ''))}")
    canonical = "\n".join(parts)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Well-definedness check
# ---------------------------------------------------------------------------


def evaluate_well_defined(
    *,
    question: Optional[str],
    options: dict[str, str],
    code: Optional[str],
    code_stdout: str,
    code_stderr: str,
    code_returncode: int,
    code_timed_out: bool,
) -> tuple[bool, list[str]]:
    """Return (is_well_defined, list_of_failure_reasons).

    Per the project spec, well-defined means: the generator produced a
    question + four options + verification code, and the code ran cleanly
    and printed exactly one parseable `ANSWER: <A|B|C|D>` line.
    """
    reasons: list[str] = []
    if not question or not question.strip():
        reasons.append("missing question text")
    for letter in ("A", "B", "C", "D"):
        if not options.get(letter, "").strip():
            reasons.append(f"missing option {letter}")
    if not code or not code.strip():
        reasons.append("missing verification code")
    elif not _PYGAMBIT_USAGE_RE.search(code):
        reasons.append("verification code does not appear to use PyGambit")
    if code_timed_out:
        reasons.append("verification code timed out")
    elif code_returncode != 0:
        reasons.append(
            f"verification code exited with non-zero status {code_returncode}"
        )

    answer_lines = _ANSWER_LINE_RE.findall(code_stdout or "")
    if len(answer_lines) == 0:
        reasons.append(
            "verification code did not print any 'ANSWER: <A|B|C|D>' line"
        )
    elif len(answer_lines) > 1:
        # If the code prints multiple answer lines, the ground truth is
        # ambiguous unless they all agree. Even then we treat it as a
        # smell -- the generator should print exactly one.
        unique = sorted(set(answer_lines))
        if len(unique) == 1:
            reasons.append(
                f"verification code printed multiple ANSWER lines "
                f"(all '{unique[0]}', but still ambiguous form)"
            )
        else:
            reasons.append(
                f"verification code printed conflicting ANSWER lines: "
                f"{unique}"
            )

    # Suppress noisy stderr from the well-defined gate (warnings are OK as
    # long as returncode is 0 and the answer line is unique).
    _ = code_stderr

    return (len(reasons) == 0), reasons


# ---------------------------------------------------------------------------
# IO helpers
# ---------------------------------------------------------------------------


def _ensure_dir() -> None:
    DB_DIR.mkdir(parents=True, exist_ok=True)


def _iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    if not path.exists():
        return
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def load_question_index() -> dict[str, dict[str, Any]]:
    """Return {question_id: latest_record} for fast dedup checks."""
    index: dict[str, dict[str, Any]] = {}
    for rec in _iter_jsonl(QUESTIONS_PATH):
        qid = rec.get("id")
        if qid:
            index[qid] = rec
    return index


def iter_questions() -> Iterator[dict[str, Any]]:
    yield from _iter_jsonl(QUESTIONS_PATH)


def iter_attempts() -> Iterator[dict[str, Any]]:
    yield from _iter_jsonl(ATTEMPTS_PATH)


def attempts_for(question_id: str) -> list[dict[str, Any]]:
    return [a for a in iter_attempts() if a.get("question_id") == question_id]


def iter_verified() -> Iterator[dict[str, Any]]:
    yield from _iter_jsonl(VERIFIED_PATH)


def load_verified_index() -> dict[str, dict[str, Any]]:
    """Return {question_id: latest_verified_record} for fast dedup checks."""
    index: dict[str, dict[str, Any]] = {}
    for rec in _iter_jsonl(VERIFIED_PATH):
        qid = rec.get("id")
        if qid:
            index[qid] = rec
    return index


# ---------------------------------------------------------------------------
# Recording
# ---------------------------------------------------------------------------


def _now_iso() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


def record_question(
    *,
    question: str,
    options: dict[str, str],
    code: str,
    declared_answer: Optional[str],
    ground_truth: Optional[str],
    code_stdout: str,
    code_stderr: str,
    code_returncode: int,
    code_timed_out: bool,
    well_defined: bool,
    well_defined_reasons: list[str],
    match_log: str,
    round_num: int,
    generator_model: str,
    topic_hint: Optional[str],
    existing_index: Optional[dict[str, dict[str, Any]]] = None,
) -> tuple[str, bool]:
    """Append the question to `questions.jsonl` if it isn't already present.

    Returns (question_id, was_new_insert).
    """
    _ensure_dir()
    qid = question_hash(question, options)
    index = existing_index if existing_index is not None else load_question_index()
    if qid in index:
        return qid, False

    record: dict[str, Any] = {
        "type": "question",
        "id": qid,
        "first_seen": _now_iso(),
        "first_seen_match": match_log,
        "first_seen_round": round_num,
        "generator_model": generator_model,
        "topic_hint": topic_hint,
        "question": question,
        "options": {k: options.get(k, "") for k in ("A", "B", "C", "D")},
        "code": code,
        "declared_answer": declared_answer,
        "ground_truth": ground_truth,
        "code_returncode": code_returncode,
        "code_timed_out": code_timed_out,
        "code_stdout": code_stdout,
        "code_stderr": code_stderr,
        "well_defined": well_defined,
        "well_defined_reason": (
            "code ran cleanly and printed a single ANSWER line"
            if well_defined else None
        ),
        "ill_defined_reasons": [] if well_defined else well_defined_reasons,
    }
    with QUESTIONS_PATH.open("a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    if existing_index is not None:
        existing_index[qid] = record
    return qid, True


def record_attempt(
    *,
    question_id: str,
    solver_model: str,
    solver_answer: Optional[str],
    ground_truth: Optional[str],
    correct: Optional[bool],
    generator_forfeit: bool,
    match_log: str,
    round_num: int,
    solver_raw_excerpt: str = "",
    trial: int = 1,
    trials_total: int = 1,
) -> None:
    """Append a single solver-attempt record to `attempts.jsonl`.

    `trial` is the 1-indexed trial number within this round (0 is reserved
    for forfeit pseudo-attempts), and `trials_total` is how many trials
    were planned for the round.
    """
    _ensure_dir()
    record = {
        "type": "attempt",
        "timestamp": _now_iso(),
        "question_id": question_id,
        "match_log": match_log,
        "round": round_num,
        "trial": trial,
        "trials_total": trials_total,
        "solver_model": solver_model,
        "solver_answer": solver_answer,
        "ground_truth": ground_truth,
        "correct": correct,
        "generator_forfeit": generator_forfeit,
        "solver_raw_excerpt": solver_raw_excerpt[:500],
    }
    with ATTEMPTS_PATH.open("a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def record_verified(
    *,
    question_record: dict[str, Any],
    solver_model: str,
    solver_answer: Optional[str],
    match_log: str,
    round_num: int,
    existing_index: Optional[dict[str, dict[str, Any]]] = None,
    trials_total: int = 1,
    trials_wrong: int = 1,
    fail_threshold: int = 1,
) -> tuple[str, bool]:
    """Append the question to `verified.jsonl` if it isn't already present.

    A "verified" question is a well-defined question on which the
    pure-reasoning solver failed at least `fail_threshold` of
    `trials_total` independent attempts -- i.e. an adversarially hard one.
    Returns (question_id, was_new_insert).
    """
    _ensure_dir()
    qid = question_record.get("id")
    if not qid:
        return "", False
    index = existing_index if existing_index is not None else load_verified_index()
    if qid in index:
        return qid, False

    record = {
        "type": "verified",
        "id": qid,
        "verified_at": _now_iso(),
        "verified_in_match": match_log,
        "verified_in_round": round_num,
        "solver_model": solver_model,
        "solver_answer": solver_answer,
        "trials_total": trials_total,
        "trials_wrong": trials_wrong,
        "fail_threshold": fail_threshold,
        "ground_truth": question_record.get("ground_truth"),
        "declared_answer": question_record.get("declared_answer"),
        "generator_model": question_record.get("generator_model"),
        "topic_hint": question_record.get("topic_hint"),
        "question": question_record.get("question", ""),
        "options": question_record.get("options", {}),
        "code": question_record.get("code", ""),
        "code_stdout": question_record.get("code_stdout", ""),
    }
    with VERIFIED_PATH.open("a") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    if existing_index is not None:
        existing_index[qid] = record
    return qid, True


# ---------------------------------------------------------------------------
# Rollups for `list` / `export` commands
# ---------------------------------------------------------------------------


def question_stats(question_id: str) -> dict[str, int]:
    """Aggregate solver attempts for a given question.

    `attempts` / `solver_correct` count only round-headline attempts
    (`trial == 1`, defaulted for legacy records that predate multi-trial
    verification). `total_attempts` and `total_correct` count every
    attempt across all trials.
    """
    n_total = 0
    n_correct = 0
    n_total_all = 0
    n_correct_all = 0
    for a in iter_attempts():
        if a.get("question_id") != question_id:
            continue
        if a.get("generator_forfeit"):
            continue
        n_total_all += 1
        if a.get("correct"):
            n_correct_all += 1
        if int(a.get("trial", 1)) == 1:
            n_total += 1
            if a.get("correct"):
                n_correct += 1
    return {
        "attempts": n_total,
        "solver_correct": n_correct,
        "total_attempts": n_total_all,
        "total_correct": n_correct_all,
    }


def filter_questions(
    *,
    well_defined_only: bool = False,
    ill_defined_only: bool = False,
    verified_only: bool = False,
) -> Iterable[dict[str, Any]]:
    """Iterate questions, optionally filtered by well-definedness or by
    membership in the verified (adversarially-hard) bank."""
    if well_defined_only and ill_defined_only:
        return iter([])  # mutually exclusive
    verified_ids = (
        set(load_verified_index().keys()) if verified_only else None
    )
    out: list[dict[str, Any]] = []
    for q in iter_questions():
        if well_defined_only and not q.get("well_defined"):
            continue
        if ill_defined_only and q.get("well_defined"):
            continue
        if verified_ids is not None and q.get("id") not in verified_ids:
            continue
        out.append(q)
    return out
