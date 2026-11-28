"""Plain helper functions for the evaluation harness.

Nothing in this file needs Ollama, ChromaDB or RAGAS to be running, so it can be
unit-tested quickly (see test_evaluation.py). `run_eval.py` does the slow work and
calls these helpers; `compare.py` uses them to compare two saved runs.
"""

import math
import re
from statistics import mean

from llm import CITATION  # the same [1] / [1, 2] pattern the app itself uses

# Scores closer together than this are treated as "no real change" for one question.
TIE_TOLERANCE = 0.05

# Metrics computed without any language model: fast, free and perfectly repeatable.
RETRIEVAL_METRICS = ["hit_at_1", "hit_at_3", "hit_at_k", "mrr", "page_precision"]


def strip_citations(answer: str) -> str:
    """Remove the [1] style markers the app asks the model to write.

    RAGAS judges the plain sentences. Leaving "[2]" inside them only distracts the
    judge model, and it is not part of what the answer says.
    """
    return re.sub(r"\s*" + CITATION.pattern, "", answer).strip()


def retrieval_scores(retrieved: list[tuple[str, int]], source: str, page: int, k: int) -> dict:
    """Score the search step alone, using the page we know holds the answer.

    `retrieved` is the ranked list of (file name, page) for each chunk the search
    returned, best first. These numbers need no language model, so they only change
    when retrieval itself changes (chunk size, embedding model, k, ...).

    hit_at_1 / hit_at_3 / hit_at_k  1 if the right page is within the top 1 / 3 / k chunks.
    mrr             1 / rank of the first right chunk (1.0 = ranked first, 0 = missing).
    page_precision  share of the returned chunks that come from the right page.
    """
    ranks = [
        position
        for position, (name, found_page) in enumerate(retrieved, start=1)
        if name == source and found_page == page
    ]
    first = ranks[0] if ranks else None
    return {
        "hit_at_1": float(first is not None and first <= 1),
        "hit_at_3": float(first is not None and first <= 3),
        "hit_at_k": float(first is not None and first <= k),
        "mrr": 1 / first if first else 0.0,
        "page_precision": len(ranks) / len(retrieved) if retrieved else 0.0,
    }


def is_missing(value) -> bool:
    """True for None and NaN: a score that could not be computed."""
    return value is None or (isinstance(value, float) and math.isnan(value))


def average(values: list) -> float | None:
    """Mean of the scores that exist. None if every score is missing."""
    present = [v for v in values if not is_missing(v)]
    return mean(present) if present else None


def aggregate(questions: list[dict]) -> tuple[dict, dict]:
    """Average each metric over all questions.

    Returns (averages, failures). `failures` counts the questions where a metric
    could not be scored, e.g. the judge model returned broken JSON. A high failure
    count means the average is based on fewer questions and is less trustworthy.
    """
    names = sorted({name for q in questions for name in q["scores"]})
    averages = {n: average([q["scores"].get(n) for q in questions]) for n in names}
    failures = {
        n: sum(is_missing(q["scores"].get(n)) for q in questions) for n in names
    }
    return averages, failures


def compare_runs(old: dict, new: dict) -> list[dict]:
    """Line up two saved runs metric by metric.

    For each metric: both averages, the difference, and how many individual
    questions got better, worse or stayed the same. The per-question counts matter
    because an average can move on the strength of a single question.

    Only questions present in BOTH runs are compared. That keeps the comparison
    fair when one run used --limit or --ids.
    """
    old_by_id = {q["id"]: q for q in old["questions"]}
    new_by_id = {q["id"]: q for q in new["questions"]}
    shared = [qid for qid in new_by_id if qid in old_by_id]
    before_avg, _ = aggregate([old_by_id[qid] for qid in shared])
    after_avg, _ = aggregate([new_by_id[qid] for qid in shared])

    rows = []
    for name in sorted(set(before_avg) | set(after_avg)):
        before, after = before_avg.get(name), after_avg.get(name)
        better = worse = same = 0
        for qid in shared:
            a = old_by_id[qid]["scores"].get(name)
            b = new_by_id[qid]["scores"].get(name)
            if is_missing(a) or is_missing(b):
                continue
            if b - a > TIE_TOLERANCE:
                better += 1
            elif a - b > TIE_TOLERANCE:
                worse += 1
            else:
                same += 1
        rows.append(
            {
                "metric": name,
                "before": before,
                "after": after,
                "delta": None if is_missing(before) or is_missing(after) else after - before,
                "better": better,
                "worse": worse,
                "same": same,
            }
        )
    return rows


# Settings that must match for two runs to be a fair comparison. If one differs
# because you changed it ON PURPOSE (chunk size, k, answer model) that is the
# experiment. If the judge or the dataset differs, the scores are not comparable.
MUST_MATCH = ["dataset_sha", "judge_model", "ragas_version", "embedding_model"]


def comparison_warnings(old: dict, new: dict) -> list[str]:
    """Reasons the two runs may not be directly comparable."""
    warnings = []
    old_ids = {q["id"] for q in old["questions"]}
    new_ids = {q["id"] for q in new["questions"]}
    if old_ids != new_ids:
        warnings.append(
            f"the runs used different questions ({len(old_ids)} vs {len(new_ids)}); "
            f"only the {len(old_ids & new_ids)} shared ones are compared."
        )
    for key in MUST_MATCH:
        if old["meta"].get(key) != new["meta"].get(key):
            warnings.append(
                f"{key} differs ({old['meta'].get(key)} vs {new['meta'].get(key)}): "
                "scores are not strictly comparable."
            )
    return warnings


def changed_settings(old: dict, new: dict) -> list[str]:
    """The pipeline settings that differ between the runs: what you actually changed."""
    old_config, new_config = old["meta"]["config"], new["meta"]["config"]
    return [
        f"{key}: {old_config.get(key)} -> {new_config.get(key)}"
        for key in sorted(set(old_config) | set(new_config))
        if old_config.get(key) != new_config.get(key)
    ]


def format_number(value, width: int = 7) -> str:
    return "n/a".rjust(width) if is_missing(value) else f"{value:.3f}".rjust(width)


def format_comparison(rows: list[dict]) -> str:
    """A fixed-width text table of compare_runs() output."""
    lines = [
        f"{'metric':<22}{'before':>8}{'after':>8}{'change':>9}   questions (better / worse / same)"
    ]
    for r in rows:
        # round first, and add 0.0 so a tiny negative never prints as "-0.000"
        delta = "n/a".rjust(9) if r["delta"] is None else f"{round(r['delta'], 3) + 0.0:+9.3f}"
        lines.append(
            f"{r['metric']:<22}{format_number(r['before'], 8)}{format_number(r['after'], 8)}"
            f"{delta}   {r['better']} / {r['worse']} / {r['same']}"
        )
    return "\n".join(lines)
