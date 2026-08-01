"""Load test: sequential closed-loop queries with per-node time attribution.

Run with: make loadtest (or python -m arag.loadtest [n])
"""

import json
import statistics
import sys
import time
import uuid
from pathlib import Path

from arag.graph import agent_graph, prepare_turn

RESULTS = Path("results/loadtest.json")

POOL = [
    ("fact", "What was Apple's total net sales in fiscal 2025?"),
    ("fact", "What was Microsoft's total revenue in fiscal year 2026?"),
    ("fact", "What were Tesla's total revenues in fiscal 2025?"),
    ("fact", "How much revenue did the iPhone generate for Apple in fiscal 2025?"),
    ("calc", "By what percentage did Apple's net sales grow from fiscal 2024 to fiscal 2025?"),
    ("calc", "What share of Apple's fiscal 2025 total net sales came from the iPhone?"),
    ("direct", "Hi! What can you help me with?"),
    ("qualitative", "What risk factors does Microsoft describe for its cloud business?"),
]


def pctl(xs: list[float], p: float) -> float:
    return statistics.quantiles(xs, n=100)[int(p) - 1] if len(xs) > 1 else xs[0]


def main(n: int) -> None:
    latencies: list[dict] = []
    node_time: dict[str, float] = {}
    t_start = time.time()
    for i in range(n):
        category, question = POOL[i % len(POOL)]
        turn, config = prepare_turn(question, thread_id=str(uuid.uuid4()))
        t0 = last = time.time()
        for update in agent_graph.stream(turn, config, stream_mode="updates"):
            now = time.time()
            for node in update:
                node_time[node] = node_time.get(node, 0.0) + (now - last)
            last = now
        took = time.time() - t0
        latencies.append({"category": category, "took_s": round(took, 2)})
        print(f"[{i + 1}/{n}] {category:12s} {took:6.1f}s")

    xs = [r["took_s"] for r in latencies]
    wall = time.time() - t_start
    summary = {
        "n": n,
        "wall_clock_s": round(wall, 1),
        "throughput_qpm": round(n / wall * 60, 2),
        "latency_s": {
            "mean": round(statistics.mean(xs), 1),
            "p50": round(pctl(xs, 50), 1),
            "p95": round(pctl(xs, 95), 1),
            "max": round(max(xs), 1),
        },
        "by_category": {
            cat: round(statistics.mean([r["took_s"] for r in latencies if r["category"] == cat]), 1)
            for cat, _ in {(c, None) for c, _ in POOL}
        },
        "node_time_share": {
            node: round(t / sum(node_time.values()) * 100, 1)
            for node, t in sorted(node_time.items(), key=lambda kv: -kv[1])
        },
    }
    print(json.dumps(summary, indent=2))
    RESULTS.parent.mkdir(exist_ok=True)
    RESULTS.write_text(json.dumps({"summary": summary, "runs": latencies}, indent=2))
    print(f"written to {RESULTS}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 60)
