"""Run, review and verify the assignment against the live Python HTTP service."""

import argparse
import csv
import hashlib
import io
import json
import os
import statistics
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path

import httpx

from src.policies import ROOT, compose_answer, load_sections
from src.reranker import MODEL, REVISION

RESULTS = ROOT / "results"
QUESTIONS = ROOT / "Test_questions.csv"
FIELDS = ("id", "question", "answered", "answer", "citations", "outcome", "notes")
OUTCOMES = {
    "correct",
    "correct_refusal",
    "partially_correct",
    "incorrect",
    "wrong_refusal",
    "missed_refusal",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as stream:
            stream.write(content)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def save_json(path, data):
    write(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def csv_text(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=FIELDS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue()


def signature(row):
    payload = [row["question"], row["http_status"], row["response"], row.get("error")]
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def question_list():
    rows = read_csv(QUESTIONS)
    if len(rows) != 15 or len({r["id"] for r in rows}) != 15:
        raise ValueError("Expected 15 unique questions")
    return rows


def post(client, case):
    start = time.monotonic()
    status, response, error = None, None, None
    try:
        r = client.post("ask", json={"question": case["question"]})
        status = r.status_code
        response = r.json()
        if status != 200:
            detail = response.get("error") if isinstance(response, dict) else None
            error = f"HTTP {status}: {detail or 'request failed'}"
    except (httpx.HTTPError, ValueError) as exc:
        error = str(exc) or type(exc).__name__
    return {
        "id": case["id"],
        "question": case["question"],
        "http_status": status,
        "elapsed_ms": round((time.monotonic() - start) * 1000),
        "response": response,
        "error": error,
    }


def check_reply(row, sections):
    response = row["response"]
    if (
        row["http_status"] != 200
        or not isinstance(response, dict)
        or set(response) != {"question", "answered", "answer", "citations"}
    ):
        raise ValueError("Invalid HTTP response or response fields")
    if (
        response["question"] != row["question"]
        or type(response["answered"]) is not bool
    ):
        raise ValueError("Invalid question echo or decision")
    if not isinstance(response["answer"], str) or not response["answer"].strip():
        raise ValueError("Empty or invalid answer")
    citations = response["citations"]
    if not isinstance(citations, list) or bool(citations) != response["answered"]:
        raise ValueError("Invalid citations for decision")
    selected = []
    for citation in citations:
        if set(citation) != {"doc_id", "section", "quote"}:
            raise ValueError("Invalid citation fields")
        passage = sections.get((citation["doc_id"], citation["section"]))
        if not passage or not citation["quote"] or citation["quote"] != passage.body:
            raise ValueError("Unverified source quote")
        selected.append(passage)
    if selected and response["answer"] != compose_answer(row["question"], selected):
        raise ValueError("Answer does not match its cited sources and calculations")


def csv_row(row):
    r = row["response"]
    returned = not row["error"]
    return {
        "id": row["id"],
        "question": row["question"],
        "answered": str(r["answered"]).lower() if returned else "",
        "answer": r["answer"] if returned else "",
        "citations": ";".join(c["doc_id"] + "#" + c["section"] for c in r["citations"])
        if returned
        else "",
        "outcome": "" if returned else "incorrect",
        "notes": row["error"] or "Pending manual review",
    }


def source_map():
    return {
        (s.doc_id, s.section): s
        for s in load_sections(os.getenv("POLICY_DIR", ROOT / "policies"))
    }


def collect(client, folder):
    rows, draft, sections = [], {}, source_map()
    raw = {
        "implementation": "python",
        "date": datetime.now(UTC).isoformat(),
        "api_url": str(client.base_url),
        "model": os.getenv("CHAT_MODEL", "qwen2.5:3b"),
        "embedding_model": os.getenv("EMBED_MODEL", "nomic-embed-text"),
        "reranker": MODEL,
        "reranker_revision": REVISION,
        "rows": rows,
    }
    for case in question_list():
        row = post(client, case)
        if not row["error"]:
            try:
                check_reply(row, sections)
            except (TypeError, KeyError, ValueError) as exc:
                row["error"] = f"Response verification failed: {exc}"
        rows.append(row)
        draft[row["id"]] = {
            "response_sha256": signature(row),
            "outcome": "incorrect" if row["error"] else "",
            "notes": row["error"] or "",
        }
        save_json(folder / "raw.json", raw)
        write(folder / "unreviewed.csv", csv_text([csv_row(r) for r in rows]))
        save_json(folder / "review-draft.json", draft)
        print(
            f"Question {row['id']}: {row['error'] or ('answered' if row['response']['answered'] else 'refused')} ({row['elapsed_ms']} ms)",
            flush=True,
        )
    times = [r["elapsed_ms"] for r in rows]
    save_json(
        folder / "latency.json",
        {
            "requests": len(rows),
            "http_errors": sum(r["http_status"] != 200 for r in rows),
            "min_ms": min(times),
            "max_ms": max(times),
            "median_ms": statistics.median(times),
            "total_ms": sum(times),
        },
    )


def grade(folder, final, verify_only):
    rows = read_json(folder / "raw.json")["rows"]
    expected = [(r["id"], r["question"]) for r in question_list()]
    if [(r["id"], r["question"]) for r in rows] != expected:
        raise ValueError("Incomplete or mismatched question set")
    decisions, output, sections = read_json(folder / "review.json"), [], source_map()
    for r in rows:
        item = csv_row(r)
        review = decisions[r["id"]]
        outcome = review["outcome"]
        if review.get("response_sha256") != signature(r):
            raise ValueError(f"Question {r['id']} needs review of its current response")
        if outcome not in OUTCOMES or (
            outcome not in {"correct", "correct_refusal"}
            and not review["notes"].strip()
        ):
            raise ValueError(f"Incomplete review for {r['id']}")
        if r["error"]:
            if outcome != "incorrect":
                raise ValueError("Failed requests must be graded incorrect")
        else:
            check_reply(r, sections)
            valid = (
                {"correct", "partially_correct", "incorrect", "missed_refusal"}
                if r["response"]["answered"]
                else {"correct_refusal", "wrong_refusal", "incorrect"}
            )
            if outcome not in valid:
                raise ValueError("Outcome contradicts response")
        item.update(outcome=outcome, notes=review["notes"])
        output.append(item)
    correct = sum(r["outcome"] == "correct" for r in output)
    refused = sum(r["outcome"] == "correct_refusal" for r in output)
    counts = {
        "correct_answers": correct,
        "correct_refusals": refused,
        "failures": len(output) - correct - refused,
    }
    if verify_only:
        if read_csv(final) != output or read_json(folder / "summary.json") != counts:
            raise ValueError("Final CSV or summary differs from reviewed responses")
    else:
        write(final, csv_text(output))
        save_json(folder / "summary.json", counts)
    print(json.dumps(counts))


def additional(client, folder):
    rows, sections = [], source_map()
    for case in read_json(ROOT / "tests/additional-cases.json"):
        row = post(client, case)
        r = row["response"]
        passed = False
        if not row["error"]:
            try:
                check_reply(row, sections)
                if case["should_refuse"]:
                    passed = not r["answered"]
                else:
                    docs = {c["doc_id"] for c in r["citations"]}
                    passed = (
                        r["answered"]
                        and set(case["documents"]) <= docs
                        and all(
                            text.casefold() in r["answer"].casefold()
                            for text in case["contains"]
                        )
                    )
            except (TypeError, KeyError, ValueError) as exc:
                row["error"] = str(exc)
        rows.append({**case, **row, "passed": passed})
        save_json(
            folder / "additional-checks.json",
            {"grading": "Automatic regression checks", "rows": rows},
        )
        print(f"{case['id']}: {'PASS' if passed else 'FAIL'}", flush=True)
    return all(r["passed"] for r in rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        nargs="?",
        default="run",
        choices=["run", "review", "verify", "additional"],
    )
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--csv", type=Path, default=ROOT / "results.csv")
    args = parser.parse_args()
    if args.command in {"review", "verify"}:
        grade(args.results_dir, args.csv, args.command == "verify")
    else:
        with httpx.Client(
            base_url=os.getenv("API_URL", "http://127.0.0.1:8000"),
            timeout=59,
            trust_env=False,
        ) as client:
            if args.command == "run":
                collect(client, args.results_dir)
            elif not additional(client, args.results_dir):
                raise SystemExit(1)
