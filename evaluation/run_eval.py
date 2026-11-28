"""Score the PDF chat pipeline with RAGAS and save the result.

Run from the project root (the folder that contains app.py):

    python -m evaluation.run_eval                     # every metric, every question
    python -m evaluation.run_eval --metrics core      # 4 main metrics: much faster
    python -m evaluation.run_eval --metrics retrieval # search quality only, no Ollama needed
    python -m evaluation.run_eval --limit 3           # first 3 questions: a quick smoke test
    python -m evaluation.run_eval --label bigger-chunks

What happens, in order:
  1. Read evaluation/dataset.json (questions + known correct answers + the page that
     holds the answer) and index the PDFs from evaluation/docs/ into a THROWAWAY
     ChromaDB, so your real data/ folder is never touched.
  2. For each question, run the real pipeline: search -> prompt -> local Ollama model.
     This uses the same code as the app (vector_store.py, llm.py).
  3. Score the search step with simple maths (no language model): hit_at_1, mrr, ...
  4. Score the answers with RAGAS. RAGAS uses a second language model, the "judge",
     to grade each answer against the retrieved text and the reference answer.
  5. Save everything to evaluation/results/<time>_<label>.json and print a summary.

To see whether a change helped, run this before and after the change, then run
`python -m evaluation.compare`.
"""

import argparse
import asyncio
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

# Make `import llm`, `import vector_store` work however this file is started.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import ollama  # noqa: E402  (must come after the sys.path line above)
from dotenv import load_dotenv  # noqa: E402

import llm  # noqa: E402
from evaluation.scoring import (  # noqa: E402
    aggregate,
    format_number,
    retrieval_scores,
    strip_citations,
)
from pdf_loader import CHUNK_OVERLAP, CHUNK_SIZE, load_pdf  # noqa: E402
from vector_store import VectorStore  # noqa: E402

EVAL_DIR = ROOT / "evaluation"
DOCS_DIR = EVAL_DIR / "docs"
RESULTS_DIR = EVAL_DIR / "results"

# Metric groups for --metrics. "retrieval" means: only the model-free search metrics.
CORE_METRICS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
ALL_METRICS = CORE_METRICS + [
    "context_entity_recall",
    "noise_sensitivity",
    "factual_correctness",
    "answer_correctness",
    "semantic_similarity",
    "context_relevance",
    "response_groundedness",
]
METRIC_GROUPS = {"retrieval": [], "core": CORE_METRICS, "all": ALL_METRICS}

# One-line meaning of each metric, printed at the end so the numbers are readable.
METRIC_HELP = {
    "hit_at_1": "right page is the top search result",
    "hit_at_3": "right page is in the top 3 search results",
    "hit_at_k": "right page is anywhere in the retrieved chunks",
    "mrr": "1/rank of the right page (1.0 = always first)",
    "page_precision": "share of retrieved chunks that come from the right page",
    "faithfulness": "answer only claims things the retrieved text supports (no invention)",
    "answer_relevancy": "answer actually addresses the question",
    "context_precision": "relevant chunks are ranked above irrelevant ones",
    "context_recall": "retrieved text contains what the reference answer needs",
    "context_entity_recall": "names/numbers from the reference appear in the retrieved text",
    "noise_sensitivity": "how often irrelevant chunks cause wrong claims (LOWER is better)",
    "factual_correctness": "claims in the answer match claims in the reference",
    "answer_correctness": "blend of factual match and meaning similarity to the reference",
    "semantic_similarity": "answer means the same as the reference (embedding similarity)",
    "context_relevance": "retrieved text is relevant to the question (reference-free)",
    "response_groundedness": "answer is supported by the retrieved text (reference-free)",
}


# --------------------------------------------------------------------------- dataset

def load_dataset(path: Path) -> tuple[list[dict], str]:
    """Read the question file. Also returns a fingerprint of the questions AND the PDFs.

    The fingerprint is stored in the results. compare.py uses it to warn you when two
    runs were scored on different data, because those scores can't be compared.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data["items"]
    required = {"id", "pdf", "question", "reference", "reference_page"}
    for item in items:
        missing = required - item.keys()
        if missing:
            sys.exit(f"Dataset item {item.get('id', '?')} is missing: {sorted(missing)}")

    fingerprint = hashlib.sha256(path.read_bytes())
    for name in sorted({item["pdf"] for item in items}):
        pdf = DOCS_DIR / name
        if not pdf.exists():
            sys.exit(f"{name} is listed in the dataset but not found in {DOCS_DIR}")
        fingerprint.update(pdf.read_bytes())
    return items, fingerprint.hexdigest()[:12]


def build_store(items: list[dict], store_dir: str) -> VectorStore:
    """Index every PDF the dataset uses into a temporary database.

    This runs the real load_pdf() and VectorStore.add(), so changing the chunk size
    in pdf_loader.py changes the evaluation, which is the point.
    """
    store = VectorStore(Path(store_dir))
    for name in sorted({item["pdf"] for item in items}):
        store.add(load_pdf((DOCS_DIR / name).read_bytes(), name))
    return store


def default_k() -> int:
    """The number of chunks the app retrieves, read from VectorStore.search itself."""
    return inspect.signature(VectorStore.search).parameters["k"].default


# ------------------------------------------------------------------- run the pipeline

def run_pipeline(store: VectorStore, items: list[dict], k: int, with_answers: bool) -> list[dict]:
    """Ask every question the way the app does and record what happened."""
    rows = []
    for number, item in enumerate(items, start=1):
        chunks = store.search(item["question"], k=k)
        raw_answer, seconds = "", 0.0
        if with_answers:
            started = time.time()
            try:
                raw_answer = "".join(llm.stream_answer(item["question"], chunks))
            except llm.OLLAMA_UNREACHABLE:
                sys.exit("Could not reach Ollama. Start it, or use --metrics retrieval.")
            except ollama.ResponseError as error:
                sys.exit(f"Ollama error: {error.error}. Is {llm.model_name()} pulled?")
            seconds = time.time() - started
            print(f"  answered {number}/{len(items)} ({item['id']}) in {seconds:.0f}s", flush=True)

        rows.append(
            {
                "id": item["id"],
                "question": item["question"],
                "reference": item["reference"],
                "reference_page": item["reference_page"],
                "raw_answer": raw_answer,  # exactly what the model wrote, with [1] markers
                "answer": strip_citations(raw_answer),  # what RAGAS is shown
                "retrieved": [
                    {"source": c.source, "page": c.page, "text": c.text} for c in chunks
                ],
                "seconds_to_answer": round(seconds, 1),
                # Model-free search metrics are filled in right now. RAGAS adds the rest later.
                "scores": retrieval_scores(
                    [(c.source, c.page) for c in chunks],
                    item["pdf"],
                    item["reference_page"],
                    k,
                ),
                "errors": {},
            }
        )
    return rows


# -------------------------------------------------------------------------- the judge

def ollama_openai_url() -> str:
    """Ollama also speaks the OpenAI protocol under /v1. RAGAS uses that route."""
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    if "://" not in host:
        host = "http://" + host
    return host.rstrip("/") + "/v1"


def make_judge(model: str, use_cache: bool, markdown_json: bool):
    """The language model RAGAS uses to grade answers (not the one that wrote them)."""
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory

    client = AsyncOpenAI(
        api_key="ollama",  # Ollama ignores the key, but the client library requires one
        base_url=ollama_openai_url(),
        timeout=900,  # a CPU-only local model can take minutes per call
        max_retries=1,
    )
    options = {}
    if use_cache:
        from ragas.cache import DiskCacheBackend

        options["cache"] = DiskCacheBackend(cache_dir=str(EVAL_DIR / ".cache"))
    if markdown_json:
        import instructor

        options["mode"] = instructor.Mode.MD_JSON  # for models that ignore JSON mode
    # temperature 0 = as repeatable as a language model gets, which matters when you
    # compare two runs. max_tokens leaves room for RAGAS's longer JSON replies.
    return llm_factory(model, client=client, temperature=0, max_tokens=2048, **options)


def make_embeddings():
    """Embeddings for the RAGAS metrics that compare meaning (answer_relevancy, ...).

    Re-uses the SAME all-MiniLM-L6-v2 model ChromaDB already runs for search, so the
    evaluation needs no extra download and no second embedding model.
    """
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
    from ragas.embeddings.base import BaseRagasEmbedding

    class ChromaEmbeddings(BaseRagasEmbedding):
        def __init__(self):
            super().__init__()
            self.function = DefaultEmbeddingFunction()

        def embed_text(self, text: str, **kwargs) -> list[float]:
            return [float(x) for x in self.function([text])[0]]

        async def aembed_text(self, text: str, **kwargs) -> list[float]:
            return await asyncio.to_thread(self.embed_text, text)

    return ChromaEmbeddings()


async def check_judge(judge) -> None:
    """Fail fast if the judge can't produce JSON, instead of after an hour of NaNs."""
    from pydantic import BaseModel

    class Ping(BaseModel):
        ok: bool

    try:
        await judge.agenerate('Reply with JSON: {"ok": true}', Ping)
    except Exception as error:  # noqa: BLE001  (any failure means the judge is unusable)
        sys.exit(
            f"The judge model could not answer a trivial JSON request: "
            f"{type(error).__name__}: {error}\n"
            "Check that Ollama is running and that --judge-model has been pulled. "
            "If the model runs but returns broken JSON, try --md-json or a larger model."
        )


def build_metrics(names: list[str], judge, embeddings) -> dict:
    """Create the RAGAS metric objects. Imported here so --metrics retrieval needs no RAGAS."""
    from ragas.metrics.collections import (
        AnswerCorrectness,
        AnswerRelevancy,
        ContextEntityRecall,
        ContextPrecision,
        ContextRecall,
        ContextRelevance,
        FactualCorrectness,
        Faithfulness,
        NoiseSensitivity,
        ResponseGroundedness,
        SemanticSimilarity,
    )

    makers = {
        "faithfulness": lambda: Faithfulness(llm=judge),
        "answer_relevancy": lambda: AnswerRelevancy(llm=judge, embeddings=embeddings),
        "context_precision": lambda: ContextPrecision(llm=judge),
        "context_recall": lambda: ContextRecall(llm=judge),
        "context_entity_recall": lambda: ContextEntityRecall(llm=judge),
        "noise_sensitivity": lambda: NoiseSensitivity(llm=judge),
        "factual_correctness": lambda: FactualCorrectness(llm=judge),
        "answer_correctness": lambda: AnswerCorrectness(llm=judge, embeddings=embeddings),
        "semantic_similarity": lambda: SemanticSimilarity(embeddings=embeddings),
        "context_relevance": lambda: ContextRelevance(llm=judge),
        "response_groundedness": lambda: ResponseGroundedness(llm=judge),
    }
    return {name: makers[name]() for name in names}


async def score_with_ragas(rows: list[dict], metrics: dict, concurrency: int) -> None:
    """Grade every (question, metric) pair and write the result into rows[...]["scores"].

    A pair that fails (judge returned broken JSON, timeout, ...) gets a score of None
    and the reason in rows[...]["errors"]. One bad pair never stops the whole run.
    """
    gate = asyncio.Semaphore(concurrency)  # how many judge calls run at the same time
    total, finished = len(rows) * len(metrics), 0

    async def score_one(row: dict, name: str, metric) -> None:
        nonlocal finished
        # Every RAGAS metric wants a different mix of inputs. Instead of hard-coding
        # that, look at what the metric's ascore() asks for and pass exactly that.
        available = {
            "user_input": row["question"],
            "response": row["answer"],
            "retrieved_contexts": [c["text"] for c in row["retrieved"]],
            "reference": row["reference"],
        }
        wanted = inspect.signature(metric.ascore).parameters
        arguments = {key: available[key] for key in wanted if key in available}
        async with gate:
            try:
                value = float((await metric.ascore(**arguments)).value)
                row["scores"][name] = None if math.isnan(value) else value
            except Exception as error:  # noqa: BLE001
                row["scores"][name] = None
                row["errors"][name] = f"{type(error).__name__}: {error}"[:300]
        finished += 1
        print(f"  scored {finished}/{total}  ({row['id']} {name})", flush=True)

    await asyncio.gather(
        *(score_one(row, name, metric) for row in rows for name, metric in metrics.items())
    )


# ----------------------------------------------------------------------- bookkeeping

def git_version() -> str | None:
    """Short commit hash of the code being evaluated, plus '+uncommitted' if edited."""
    try:
        run = lambda *args: subprocess.run(  # noqa: E731
            ["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=15
        ).stdout.strip()
        commit = run("rev-parse", "--short", "HEAD")
        if not commit:  # not a git repository
            return None
        return f"{commit}+uncommitted" if run("status", "--porcelain") else commit
    except (OSError, subprocess.SubprocessError):
        return None


def pipeline_config(k: int) -> dict:
    """The settings that define "the system", saved so compare.py can show what changed.

    When you add a new tunable (hybrid search, a reranker, ...) add it here too.
    """
    return {
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "k": k,
        "answer_model": llm.model_name(),
        "context_size": llm.CONTEXT_SIZE,
        "system_prompt_sha": hashlib.sha256(llm.SYSTEM_PROMPT.encode()).hexdigest()[:8],
    }


def print_summary(averages: dict, failures: dict, rows: list[dict]) -> None:
    print("\nRESULTS (0 to 1, higher is better unless noted)\n")
    for name, value in averages.items():
        note = f"  ({failures[name]} unscored)" if failures[name] else ""
        print(f"  {name:<22}{format_number(value)}   {METRIC_HELP.get(name, '')}{note}")
    errors = [(r["id"], n, e) for r in rows for n, e in r["errors"].items()]
    if errors:
        print(f"\n{len(errors)} scores failed. First few:")
        for question_id, name, message in errors[:5]:
            print(f"  {question_id} {name}: {message}")
        print("Many failures usually mean the judge model is too small. See README.")


# ------------------------------------------------------------------------------- main

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the PDF chat pipeline with RAGAS.")
    parser.add_argument("--dataset", type=Path, default=EVAL_DIR / "dataset.json")
    parser.add_argument(
        "--metrics",
        default="all",
        help="all, core, retrieval, or a comma-separated list such as faithfulness,context_recall",
    )
    parser.add_argument("--limit", type=int, help="only use the first N questions")
    parser.add_argument("--ids", help="only use these question ids, e.g. q01,q05")
    parser.add_argument("--k", type=int, help="chunks to retrieve (default: same as the app)")
    parser.add_argument("--label", default="run", help="short name added to the results file")
    parser.add_argument(
        "--judge-model",
        default=os.getenv("JUDGE_MODEL"),
        help="Ollama model that grades the answers (default: JUDGE_MODEL, else the app model)",
    )
    parser.add_argument("--concurrency", type=int, default=1, help="parallel judge calls")
    parser.add_argument("--cache", action="store_true", help="reuse judge answers from past runs")
    parser.add_argument("--md-json", action="store_true", help="judge replies in markdown JSON")
    return parser.parse_args()


def resolve_metrics(spec: str) -> list[str]:
    if spec in METRIC_GROUPS:
        return METRIC_GROUPS[spec]
    names = [name.strip() for name in spec.split(",") if name.strip()]
    unknown = [name for name in names if name not in ALL_METRICS]
    if unknown:
        sys.exit(f"Unknown metric(s) {unknown}. Choose from: {', '.join(ALL_METRICS)}")
    return names


def main() -> None:
    load_dotenv(ROOT / ".env")  # so OLLAMA_MODEL / JUDGE_MODEL from .env are honoured
    args = parse_args()

    items, dataset_sha = load_dataset(args.dataset)
    if args.ids:
        wanted = set(args.ids.split(","))
        items = [item for item in items if item["id"] in wanted]
    if args.limit:
        items = items[: args.limit]
    if not items:
        sys.exit("No questions selected.")

    metric_names = resolve_metrics(args.metrics)
    k = args.k or default_k()
    judge_model = args.judge_model or llm.model_name()
    started = time.time()

    print(f"Evaluating {len(items)} questions, k={k}, answer model {llm.model_name()}")
    if metric_names:
        print(
            f"{len(metric_names)} RAGAS metrics = {len(items) * len(metric_names)} judge tasks, "
            f"judge model {judge_model}. A local model on a CPU can take a long time: "
            "use --metrics core or --limit for a quicker check."
        )
        if judge_model == llm.model_name():
            print(
                "Note: the judge is the same model that writes the answers, and a small "
                "model grades itself generously. Use the SAME judge for every run you "
                "compare. See README for a better judge."
            )

    # Phases are kept apart on purpose: first every answer (answer model loaded in
    # Ollama), then every grade (judge model loaded). Mixing them would make Ollama
    # swap models in and out of memory after every question.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as store_dir:
        print("\nIndexing the evaluation PDFs and answering the questions...")
        store = build_store(items, store_dir)
        rows = run_pipeline(store, items, k, with_answers=bool(metric_names))

    if metric_names:
        print("\nScoring with RAGAS...")
        judge = make_judge(judge_model, args.cache, args.md_json)
        asyncio.run(check_judge(judge))
        metrics = build_metrics(metric_names, judge, make_embeddings())
        asyncio.run(score_with_ragas(rows, metrics, args.concurrency))

    averages, failures = aggregate(rows)
    result = {
        "meta": {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "label": args.label,
            "git": git_version(),
            "dataset_sha": dataset_sha,
            "questions": len(items),
            "metrics": metric_names,
            "judge_model": judge_model if metric_names else None,
            "ragas_version": importlib.metadata.version("ragas") if metric_names else None,
            "embedding_model": "all-MiniLM-L6-v2 (ChromaDB default)",
            "seconds": round(time.time() - started),
            "config": pipeline_config(k),
        },
        "aggregate": averages,
        "failures": failures,
        "questions": rows,
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    safe_label = re.sub(r"[^A-Za-z0-9_-]+", "-", args.label)
    out = RESULTS_DIR / f"{datetime.now():%Y%m%d-%H%M%S}_{safe_label}.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")

    print_summary(averages, failures, rows)
    print(f"\nSaved {out.relative_to(ROOT)}")
    print("Compare with the previous run:  python -m evaluation.compare")


if __name__ == "__main__":
    main()
