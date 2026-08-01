"""Functional eval: runs eval/questions.json through the agent and scores per node.

Run with: make eval (or python -m arag.evaluate)
"""

import json
import re
import time
import uuid
from pathlib import Path

from arag.graph import run_agent

QUESTIONS = Path("eval/questions.json")
RESULTS = Path("results/eval.json")


def _digits(text: str) -> str:
    return re.sub(r"[,\s]", "", text)


def score(q: dict, out: dict, took: float) -> dict:
    answer = out["final_answer"]
    checks = {"route": out["route"] == q["route"]}
    if q.get("number"):
        checks["number"] = q["number"] in _digits(answer)
    if q.get("must_contain"):
        checks["text"] = all(s.lower() in answer.lower() for s in q["must_contain"])
    if q.get("uses_web"):
        checks["web"] = any(r["action"] == "web_search" for r in out["step_results"])
    return {
        "id": q["id"],
        "category": q["category"],
        "checks": checks,
        "passed": all(checks.values()),
        "took_s": round(took, 1),
        "retries": out["retry_count"],
        "answer": answer[:300],
    }


def main() -> None:
    rows = []
    for q in json.loads(QUESTIONS.read_text()):
        t0 = time.time()
        out = run_agent(q["question"], thread_id=str(uuid.uuid4()))
        row = score(q, out, time.time() - t0)
        rows.append(row)
        marks = " ".join(f"{k}={'Y' if v else 'N'}" for k, v in row["checks"].items())
        print(f"{'PASS' if row['passed'] else 'FAIL'} {q['id']:10s} {row['took_s']:6.1f}s  {marks}")

    total = sum(r["passed"] for r in rows)
    by_cat: dict[str, list[bool]] = {}
    for r in rows:
        by_cat.setdefault(r["category"], []).append(r["passed"])
    print(f"\noverall: {total}/{len(rows)}")
    for cat, passed in by_cat.items():
        print(f"  {cat}: {sum(passed)}/{len(passed)}")
    router_ok = sum(r["checks"]["route"] for r in rows)
    print(f"  router accuracy: {router_ok}/{len(rows)}")

    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps(rows, indent=2))
    print(f"written to {RESULTS}")


if __name__ == "__main__":
    main()
