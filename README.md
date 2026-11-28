# Chat with your PDFs

A small retrieval-augmented generation (RAG) app. Upload PDFs, ask questions, and
get answers that cite the file and page they came from.

## How it works

| Step | File | What happens |
|---|---|---|
| 1. Load and chunk | `pdf_loader.py` | Extract text page by page and split it into overlapping pieces |
| 2. Embed and store | `vector_store.py` | Turn each piece into a vector (locally) and save it in ChromaDB |
| 3. Retrieve | `vector_store.py` | Find the 5 pieces closest in meaning to the question |
| 4. Answer | `llm.py` | Send those pieces to a local Ollama model, which answers and cites them |

`app.py` is the Streamlit interface.

## Setup (PowerShell)

Install [Ollama](https://ollama.com) first, then:

```powershell
cd pdf_chat
ollama pull llama3.2:3b                                 # about 2 GB, once
py -3.13 -m venv .venv                                  # skip if .venv exists
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

If Streamlit asks for an email address on first run, press Enter to skip.

The first indexing downloads the embedding model (about 80 MB). If Ollama is not
running, the app still indexes and searches, and shows the matching passages.

To use another model, pull it, then set `OLLAMA_MODEL` in a `.env` file (see
`.env.example`).

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

`test_pipeline.py` checks each piece of the pipeline. `test_evaluation.py` checks the
evaluation tools, including that every question in the evaluation dataset points at a
page that really contains its answer.

## Evaluation: did a change actually improve the system?

Unit tests say the code works. They do not say the answers got *better*. The
`evaluation/` folder does: it asks 15 questions with known correct answers, scores the
result with [RAGAS](https://docs.ragas.io), and saves the scores so two versions of the
system can be compared.

### Setup (once)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-eval.txt
ollama create ragas-judge -f evaluation/Modelfile       # a judge model with a larger context window
```

### Use it

```powershell
# 1. Before changing anything: record a baseline
.\.venv\Scripts\python.exe -m evaluation.run_eval --judge-model ragas-judge --label baseline

# 2. Make your change (chunk size, k, prompt, embedding model, ...)

# 3. Run again, with the SAME judge, and compare
.\.venv\Scripts\python.exe -m evaluation.run_eval --judge-model ragas-judge --label bigger-chunks
.\.venv\Scripts\python.exe -m evaluation.compare
```

Useful options: `--metrics core` (4 main metrics, much faster), `--metrics retrieval`
(search quality only: takes seconds and does not need Ollama), `--limit 3` (quick smoke
test), `--ids q01,q05`, `--k 3`, `--cache`. Results are saved in `evaluation/results/`.

### What is measured

| Metric | Needs a judge model? | Question it answers |
|---|---|---|
| `hit_at_1`, `hit_at_3`, `hit_at_k` | no | Is the page holding the answer among the top 1 / 3 / k search results? |
| `mrr` | no | How high up is that page? (1.0 = always first) |
| `page_precision` | no | What share of the retrieved chunks come from the right page? |
| `context_recall` | yes | Did search retrieve everything the correct answer needs? |
| `context_precision` | yes | Are the useful chunks ranked above the useless ones? |
| `context_entity_recall` | yes | Do the names and numbers of the correct answer appear in the retrieved text? |
| `context_relevance` | yes | Is the retrieved text relevant to the question? (no reference answer needed) |
| `faithfulness` | yes | Does the answer only claim what the retrieved text supports? (hallucination check) |
| `response_groundedness` | yes | Is the answer supported by the retrieved text? (no reference answer needed) |
| `answer_relevancy` | yes + embeddings | Does the answer address the question asked? |
| `factual_correctness` | yes | Do the claims in the answer match the correct answer? |
| `answer_correctness` | yes + embeddings | Overall: facts and meaning versus the correct answer |
| `semantic_similarity` | embeddings only | Does the answer mean the same as the correct answer? |
| `noise_sensitivity` | yes | How often do irrelevant chunks lead to wrong claims? **Lower is better.** |

The first group tells you whether a *search* change helped (chunk size, `k`, embedding
model). The `faithfulness` / `correctness` group tells you whether a *prompt or model*
change helped. If answers got worse while the search metrics stayed the same, the problem
is in `llm.py`, not in search.

### Reading the scores honestly

- **Search metrics are exact and repeatable.** Any difference is real.
- **RAGAS metrics are a language model's opinion, so they are noisy.** With 15 questions
  and a small judge, treat moves below about 0.05 as noise. `compare` also shows how many
  *questions* got better or worse: trust a change when most of them moved the same way.
- **Keep the judge, dataset and RAGAS version fixed** between runs you compare. `compare`
  warns when they differ.
- **A 3B judge is weak.** It may return malformed JSON, which shows up as "unscored".
  A larger judge (change `FROM` in `evaluation/Modelfile`) gives more trustworthy numbers.
  A model that judges its own answers also tends to be generous.
- **The sample document is fictional and small** (6 pages, about 12 chunks), so
  `hit_at_k` will sit near 1.0 and cannot show improvement. Watch `hit_at_1`, `mrr` and
  `page_precision` instead, and add your own PDFs for a harder test.

### Adding your own questions

Put a PDF in `evaluation/docs/` and add items to `evaluation/dataset.json`:

```json
{"id": "q16", "pdf": "my_report.pdf", "question": "...", "reference": "the correct answer in a sentence",
 "reference_page": 12, "evidence": "a short exact phrase from that page"}
```

`evidence` is only used by `test_evaluation.py`, which fails if that phrase is not on
`reference_page`. That catches typos in the ground truth before they corrupt every score.

## Data and privacy

PDFs are indexed on your machine, in `data/`, and the model runs locally in
Ollama. The evaluation tools index their PDFs into a temporary database, so `data/` is
never touched by them. This assumes a local model and the default Ollama address (not an
Ollama cloud model or a remote `OLLAMA_HOST`).

## Current limits

- A small local model can answer wrongly or cite the wrong passage. Check the
  cited text.
- Answers are slow on a computer without a dedicated graphics card.
- Scanned PDFs have no extractable text and need OCR first.
- Each question is independent: there is no follow-up memory yet.
- Chunks do not span page breaks.
- Two files with the same name replace each other.
- Broad questions such as "summarize the whole document" work poorly, because only
  5 pieces are retrieved.

## Next steps

1. Follow-up questions: rewrite each question using the chat history before searching.
2. Evaluation: done (see above). Next, add questions from your own PDFs.
3. Use the evaluation to compare chunk sizes, hybrid search and reranking.
