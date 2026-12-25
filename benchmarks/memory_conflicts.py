"""How well does the memory store tell contradictions from agreement? Run: python benchmarks/memory_conflicts.py

Compares similarity alone (the rule until 26 December 2026) with the current check, on
hand-written pairs. Shows types of error, not how often they occur in real use.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from neurograph.memory_conflicts import find_conflict
from neurograph.memory_store import load_embedder


def main() -> dict:
    data = json.loads((ROOT / "benchmarks" / "memory_conflicts.json").read_text(encoding="utf-8"))
    embedder, results = load_embedder(), {}
    print("embedder:", embedder.name)
    for name in ("first", "fresh"):
        count = {"clashes": 0, "agreements": 0, "old_found": 0, "old_false": 0, "new_found": 0, "new_false": 0}
        for a, b, clash in data[name]:
            va, vb = embedder.encode([a, b])
            similarity = float(np.dot(va, vb))
            old, reason = similarity >= 0.85, find_conflict(a, b, similarity, embedder)
            count["clashes" if clash else "agreements"] += 1
            count["old_found" if clash else "old_false"] += old
            count["new_found" if clash else "new_false"] += reason is not None
            if (reason is not None) != clash:
                print(f"  {name}: {'missed' if clash else 'false alarm'} ({similarity:.2f}, {reason}) {a} | {b}")
        results[name] = count
        print(name, count)
    return results


if __name__ == "__main__":
    out = main()
    path = ROOT / "benchmarks" / "results" / "memory_conflicts.json"
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
