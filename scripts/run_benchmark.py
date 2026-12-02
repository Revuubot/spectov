"""CLI Entrypoint to Run the Reproducible CausalTwin Benchmark Suite."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.evaluation.benchmark import BENCHMARK_MD_PATH, run_full_benchmark


def main() -> None:
    print("Running CausalTwin multi-domain benchmark against 3 baselines...")
    report = run_full_benchmark()
    print("\n" + "=" * 92)
    print(BENCHMARK_MD_PATH.read_text(encoding="utf-8"))
    print("=" * 92)
    print(f"Saved JSON report to data/benchmark_results.json in {report['protocol']['total_benchmark_runtime_sec']}s")


if __name__ == "__main__":
    main()
