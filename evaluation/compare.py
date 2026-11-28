"""Compare two saved evaluation runs, to see whether a change helped.

    python -m evaluation.compare                      # the two newest results files
    python -m evaluation.compare old.json new.json    # two specific files

The table shows each metric before and after, the change, and how many individual
questions got better, worse or stayed the same. Read the last column, not just the
average: if "better / worse" is 1 / 0 the average moved because of one question.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.scoring import (  # noqa: E402
    RETRIEVAL_METRICS,
    changed_settings,
    compare_runs,
    comparison_warnings,
    format_comparison,
)

RESULTS_DIR = ROOT / "evaluation" / "results"


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two evaluation result files.")
    parser.add_argument("old", nargs="?", type=Path, help="earlier results file")
    parser.add_argument("new", nargs="?", type=Path, help="later results file")
    args = parser.parse_args()

    if args.old and args.new:
        old_path, new_path = args.old, args.new
    else:
        # File names start with a timestamp, so sorting by name sorts by time.
        files = sorted(RESULTS_DIR.glob("*.json"))
        if len(files) < 2:
            sys.exit("Need at least two results files in evaluation/results/ to compare.")
        old_path, new_path = files[-2], files[-1]

    old, new = load(old_path), load(new_path)
    print(f"before: {old_path.name}  (git {old['meta'].get('git')})")
    print(f"after:  {new_path.name}  (git {new['meta'].get('git')})\n")

    changes = changed_settings(old, new)
    print("Settings changed between the runs:")
    print("  " + ("\n  ".join(changes) if changes else "none (differences are run-to-run noise)"))

    for warning in comparison_warnings(old, new):
        print(f"\nWARNING: {warning}")

    rows = compare_runs(old, new)
    print("\nModel-free search metrics (repeatable: any change here is real)\n")
    print(format_comparison([r for r in rows if r["metric"] in RETRIEVAL_METRICS]))
    ragas_rows = [r for r in rows if r["metric"] not in RETRIEVAL_METRICS]
    if ragas_rows:
        print("\nRAGAS metrics (judged by a language model: expect some noise)\n")
        print(format_comparison(ragas_rows))
        print(
            "\nWith a small judge model and ~15 questions, treat changes under about 0.05 as "
            "noise.\nTrust a change when most questions moved the same way."
        )


if __name__ == "__main__":
    main()
