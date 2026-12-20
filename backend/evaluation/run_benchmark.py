"""CLI runner for ScrutinAI isolated 100-point benchmark evaluation."""

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.evaluation.benchmark_evaluator import BenchmarkEvaluator


def main():
    evaluator = BenchmarkEvaluator(project_root=ROOT_DIR)
    result = evaluator.run_isolated_benchmark(use_offline_llm_fallback=True)
    print(json.dumps(result, indent=2, default=str))
    sc = result.get("scorecard", {})
    print(f"\nBenchmark Total: {sc.get('total_score', 0)} / {sc.get('max_score', 100)} ({sc.get('percentage', 0)}%)")
    if sc.get("red_flags_triggered"):
        print(f"Red flags: {sc['red_flags_triggered']}")
    sys.exit(0 if sc.get("passed_target_90") else 1)


if __name__ == "__main__":
    main()
