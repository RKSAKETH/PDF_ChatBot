"""Streamlit interface. Run with: streamlit run app.py

This is the only file you start yourself. It draws the web page and calls the other
three files when something happens:

    pdf_loader.py   -> turns an uploaded PDF into chunks of text
    vector_store.py -> saves chunks in a database and searches them by meaning
    llm.py          -> asks the local Ollama model to answer from the found chunks

HOW STREAMLIT WORKS (the key idea for reading this file)
Every time you click a button, upload a file or send a chat message, Streamlit runs
this whole file again from the first line to the last. Variables are forgotten between
runs, so anything that must survive (the chat history, the database connection) is
kept in st.session_state or in a cached object, as you will see below.
"""

from pathlib import Path

import ollama
import streamlit as st
from dotenv import load_dotenv

from llm import OLLAMA_UNREACHABLE, cited_sources, label, model_name, stream_answer
from pdf_loader import load_pdf
from vector_store import VectorStore

# Read OLLAMA_MODEL (and anything else) from the optional .env file next to this file.
load_dotenv(Path(__file__).parent / ".env")

st.set_page_config(page_title="Chat with your PDFs", page_icon="📄")


# cache_resource keeps ONE VectorStore alive across all re-runs. Without it, every
# click would reopen the database from scratch.
@st.cache_resource
def get_store() -> VectorStore:
    return VectorStore()


def escape(text: str) -> str:
    """Stop Streamlit from reading dollar amounts as maths."""
    # Streamlit markdown treats $...$ as a formula, so "$5 and $10" would turn into
    # garbled maths. A backslash in front of each $ makes it a plain dollar sign.
    return text.replace("$", "\\$")


def show_sources(sources: list[tuple[str, list[str]]]) -> None:
    """Draw one collapsible box per source. Each is (title, [passage, ...])."""
    for title, passages in sources:
        with st.expander(title):
            for passage in passages:
                st.text(passage)


def answer_question(question: str, store: VectorStore) -> dict:
    """Retrieve, ask the model, render the result, and return it for the chat history."""
    # STEP 3 of the pipeline: find the 5 chunks closest in meaning to the question.
    with st.spinner("Searching your documents..."):
        chunks = store.search(question)

    # An empty slot on the page that we can overwrite repeatedly. This is how the
    # answer appears to "type itself out" as the model streams its reply.
    placeholder = st.empty()
    # The same chunks as (title, [text]) pairs, ready for show_sources().
    retrieved = [(label(c), [c.text]) for c in chunks]

    def finish(text: str, sources: list) -> dict:
        """Draw the final text and sources, and return the record saved in the history."""
        placeholder.markdown(escape(text))
        show_sources(sources)
        return {"role": "assistant", "text": text, "sources": sources}

    answer = ""
    try:
        placeholder.markdown("Thinking... (a local model can take a while to start)")
        # STEP 4: stream_answer yields the reply a few words at a time.
        for piece in stream_answer(question, chunks):
            answer += piece
            placeholder.markdown(escape(answer))
    except OLLAMA_UNREACHABLE:
        # Ollama is not running. Still useful: show what the search found.
        return finish(
            "Could not reach Ollama. Start the Ollama app and ask again. "
            "These passages matched your question:",
            retrieved,
        )
    except ollama.ResponseError as error:
        # Ollama answered but with an error. 404 means the model is not downloaded.
        if error.status_code == 404:
            problem = f"Model not found. Download it with `ollama pull {model_name()}`."
        else:
            problem = f"Ollama returned an error: {error.error}"
        return finish(f"{problem} These passages matched your question:", retrieved)

    # Keep only the passages the model actually cited with [1], [2], ...
    sources = cited_sources(answer, chunks)
    if sources:
        return finish(answer, [(f"[{s.number}] {s.label}", [s.text]) for s in sources])
    # No usable citations: show everything the model was given, so it can be checked.
    numbered = [(f"Retrieved [{n}] {title}", text) for n, (title, text) in enumerate(retrieved, 1)]
    return finish(answer, numbered)


# ---- Everything below runs on every re-run, top to bottom. -------------------------

store = get_store()
# session_state survives re-runs (it lasts until the browser tab is closed). setdefault
# creates the empty history only the first time.
st.session_state.setdefault("history", [])

# ---- Sidebar: upload, index and remove documents -----------------------------------
with st.sidebar:
    st.header("Documents")
    files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    # The button is greyed out until at least one file is chosen. st.button returns
    # True only on the single re-run caused by clicking it.
    if st.button("Add to index", disabled=not files, type="primary"):
        for file in files:
            with st.spinner(f"Indexing {file.name}..."):
                try:
                    # STEP 1: PDF bytes -> chunks. STEP 2: chunks -> database.
                    chunks = load_pdf(file.getvalue(), file.name)
                    store.add(chunks)
                    st.success(f"{file.name}: {len(chunks)} chunks")
                except ValueError as error:
                    # load_pdf raises ValueError for unreadable or scanned PDFs.
                    st.error(str(error))

    # List what is already in the database, each with a remove button.
    indexed = store.sources()
    if indexed:
        st.subheader("Indexed")
    for name, count in indexed.items():
        column, button = st.columns([4, 1])
        column.write(f"{name} ({count} chunks)")
        # key must be unique per button, or Streamlit cannot tell them apart.
        if button.button("✕", key=f"remove-{name}", help=f"Remove {name}"):
            store.remove(name)
            st.rerun()  # redraw straight away so the removed file disappears from the list

# ---- Main area: the chat ------------------------------------------------------------
st.title("Chat with your PDFs")
st.caption("Each question is answered on its own, so include the full context in it.")

# Re-draw all earlier messages (the page is rebuilt from scratch on every re-run).
for entry in st.session_state.history:
    with st.chat_message(entry["role"]):
        st.markdown(escape(entry["text"]))
        show_sources(entry.get("sources", []))

# The input box is disabled until something has been indexed.
question = st.chat_input("Ask about your documents", disabled=not indexed)
if not indexed:
    st.info("Upload a PDF in the sidebar and click **Add to index** to start.")

# `question` is None except on the re-run triggered by pressing Enter in the box.
if question:
    st.session_state.history.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(escape(question))
    with st.chat_message("assistant"):
        # answer_question draws the reply live and returns the record to remember.
        st.session_state.history.append(answer_question(question, store))
