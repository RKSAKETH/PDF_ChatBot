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

## Data and privacy

PDFs are indexed on your machine, in `data/`, and the model runs locally in
Ollama. This assumes a local model and the default Ollama address (not an Ollama
cloud model or a remote `OLLAMA_HOST`).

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
2. Evaluation: write 15 to 20 questions with known answer pages and measure how often
   retrieval finds the right page.
3. Use that score to compare chunk sizes, hybrid search and reranking.
