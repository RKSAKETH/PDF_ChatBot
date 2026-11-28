"""Tests for the evaluation harness. They need no Ollama, RAGAS or internet. Run with: pytest

The most important test here checks the DATASET: if a question's expected page or
evidence text is wrong, every score in every future run would be wrong too.
"""

import json
import math
from pathlib import Path

from pypdf import PdfReader

from evaluation.scoring import (
    aggregate,
    changed_settings,
    compare_runs,
    comparison_warnings,
    retrieval_scores,
    strip_citations,
)

EVAL_DIR = Path(__file__).parent / "evaluation"


def normal(text: str) -> str:
    """Lower-case and collapse whitespace, like the chunker does."""
    return " ".join(text.split()).lower()


# ---------------------------------------------------------------- dataset integrity

def test_every_dataset_item_points_at_a_page_containing_its_evidence():
    items = json.loads((EVAL_DIR / "dataset.json").read_text(encoding="utf-8"))["items"]
    assert len({item["id"] for item in items}) == len(items), "duplicate question ids"

    pages_by_pdf = {}
    for item in items:
        if item["pdf"] not in pages_by_pdf:
            reader = PdfReader(EVAL_DIR / "docs" / item["pdf"])
            pages_by_pdf[item["pdf"]] = [normal(p.extract_text() or "") for p in reader.pages]

        pages = pages_by_pdf[item["pdf"]]
        page = item["reference_page"]
        assert 1 <= page <= len(pages), f"{item['id']}: page {page} does not exist"
        assert normal(item["evidence"]) in pages[page - 1], (
            f"{item['id']}: evidence text not found on page {page}"
        )


# ------------------------------------------------------------------------ scoring

def test_strip_citations_removes_markers_and_the_space_before_them():
    assert strip_citations("It is 13.5 kWh [1]. Also true [2, 3].") == "It is 13.5 kWh. Also true."
    assert strip_citations("No markers.") == "No markers."


def test_retrieval_scores_reward_the_right_page_and_rank():
    retrieved = [("a.pdf", 4), ("a.pdf", 2), ("a.pdf", 2), ("b.pdf", 2), ("a.pdf", 9)]

    scores = retrieval_scores(retrieved, "a.pdf", 2, k=5)

    assert scores["hit_at_1"] == 0.0
    assert scores["hit_at_3"] == 1.0
    assert scores["hit_at_k"] == 1.0
    assert scores["mrr"] == 0.5  # first right chunk is at rank 2
    assert scores["page_precision"] == 2 / 5  # b.pdf page 2 is a different file


def test_retrieval_scores_when_the_right_page_is_missing_or_nothing_was_found():
    assert retrieval_scores([("a.pdf", 1)], "a.pdf", 2, k=5) == {
        "hit_at_1": 0.0,
        "hit_at_3": 0.0,
        "hit_at_k": 0.0,
        "mrr": 0.0,
        "page_precision": 0.0,
    }
    assert retrieval_scores([], "a.pdf", 2, k=5)["page_precision"] == 0.0


def test_aggregate_ignores_unscored_questions_but_counts_them():
    questions = [
        {"scores": {"faithfulness": 1.0, "recall": 0.5}},
        {"scores": {"faithfulness": None, "recall": 0.5}},
        {"scores": {"faithfulness": math.nan, "recall": 1.0}},
    ]

    averages, failures = aggregate(questions)

    assert averages == {"faithfulness": 1.0, "recall": (0.5 + 0.5 + 1.0) / 3}
    assert failures == {"faithfulness": 2, "recall": 0}


# ---------------------------------------------------------------------- comparison

def make_run(scores_by_question: dict, **meta) -> dict:
    questions = [{"id": qid, "scores": scores} for qid, scores in scores_by_question.items()]
    averages, _ = aggregate(questions)
    base_meta = {"dataset_sha": "abc", "judge_model": "j", "ragas_version": "1",
                 "embedding_model": "e", "config": {"k": 5}}
    return {"meta": {**base_meta, **meta}, "aggregate": averages, "questions": questions}


def test_compare_runs_counts_better_worse_and_same_questions():
    old = make_run({"q1": {"mrr": 0.5}, "q2": {"mrr": 1.0}, "q3": {"mrr": 0.5}})
    new = make_run({"q1": {"mrr": 1.0}, "q2": {"mrr": 0.5}, "q3": {"mrr": 0.52}})

    (row,) = compare_runs(old, new)

    assert (row["better"], row["worse"], row["same"]) == (1, 1, 1)  # 0.02 is inside the tolerance
    assert math.isclose(row["delta"], new["aggregate"]["mrr"] - old["aggregate"]["mrr"])


def test_compare_runs_only_uses_questions_both_runs_have():
    old = make_run({"q1": {"mrr": 1.0}, "q2": {"mrr": 0.0}})
    new = make_run({"q1": {"mrr": 1.0}})  # e.g. a run made with --limit 1

    (row,) = compare_runs(old, new)

    assert row["before"] == 1.0  # q2 is excluded, so the averages are like for like
    assert any("different questions" in w for w in comparison_warnings(old, new))


def test_comparison_warns_when_the_judge_or_dataset_changed_and_lists_changed_settings():
    old = make_run({"q1": {"mrr": 1.0}}, judge_model="small", config={"k": 5, "chunk_size": 900})
    new = make_run({"q1": {"mrr": 1.0}}, judge_model="big", config={"k": 3, "chunk_size": 900})

    assert any("judge_model" in w for w in comparison_warnings(old, new))
    assert changed_settings(old, new) == ["k: 5 -> 3"]
