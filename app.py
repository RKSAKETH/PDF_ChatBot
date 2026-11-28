"""Streamlit interface. Run with: streamlit run app.py"""

from pathlib import Path

import ollama
import streamlit as st
from dotenv import load_dotenv

from llm import cited_sources, label, model_name, stream_answer
from pdf_loader import load_pdf
from vector_store import VectorStore

load_dotenv(Path(__file__).parent / ".env")

st.set_page_config(page_title="Chat with your PDFs", page_icon="📄")


@st.cache_resource
def get_store() -> VectorStore:
    return VectorStore()


def escape(text: str) -> str:
    """Stop Streamlit from reading dollar amounts as maths."""
    return text.replace("$", "\\$")


def show_sources(sources: list[tuple[str, list[str]]]) -> None:
    for title, passages in sources:
        with st.expander(title):
            for passage in passages:
                st.text(passage)


def answer_question(question: str, store: VectorStore) -> dict:
    """Retrieve, ask the model, render the result, and return it for the chat history."""
    with st.spinner("Searching your documents..."):
        chunks = store.search(question)

    placeholder = st.empty()
    retrieved = [(label(c), [c.text]) for c in chunks]

    def finish(text: str, sources: list) -> dict:
        placeholder.markdown(escape(text))
        show_sources(sources)
        return {"role": "assistant", "text": text, "sources": sources}

    answer = ""
    try:
        placeholder.markdown("Thinking... (a local model can take a while to start)")
        for piece in stream_answer(question, chunks):
            answer += piece
            placeholder.markdown(escape(answer))
    except ConnectionError:
        return finish(
            "Could not reach Ollama. Start the Ollama app and ask again. "
            "These passages matched your question:",
            retrieved,
        )
    except ollama.ResponseError as error:
        if error.status_code == 404:
            problem = f"Model not found. Download it with `ollama pull {model_name()}`."
        else:
            problem = f"Ollama returned an error: {error.error}"
        return finish(f"{problem} These passages matched your question:", retrieved)

    sources = cited_sources(answer, chunks)
    if sources:
        return finish(answer, [(f"[{s.number}] {s.label}", [s.text]) for s in sources])
    # No usable citations: show everything the model was given, so it can be checked.
    numbered = [(f"Retrieved [{n}] {title}", text) for n, (title, text) in enumerate(retrieved, 1)]
    return finish(answer, numbered)


store = get_store()
st.session_state.setdefault("history", [])

with st.sidebar:
    st.header("Documents")
    files = st.file_uploader("Upload PDFs", type="pdf", accept_multiple_files=True)
    if st.button("Add to index", disabled=not files, type="primary"):
        for file in files:
            with st.spinner(f"Indexing {file.name}..."):
                try:
                    chunks = load_pdf(file.getvalue(), file.name)
                    store.add(chunks)
                    st.success(f"{file.name}: {len(chunks)} chunks")
                except ValueError as error:
                    st.error(str(error))

    indexed = store.sources()
    if indexed:
        st.subheader("Indexed")
    for name, count in indexed.items():
        column, button = st.columns([4, 1])
        column.write(f"{name} ({count} chunks)")
        if button.button("✕", key=f"remove-{name}", help=f"Remove {name}"):
            store.remove(name)
            st.rerun()

st.title("Chat with your PDFs")
st.caption("Each question is answered on its own, so include the full context in it.")

for entry in st.session_state.history:
    with st.chat_message(entry["role"]):
        st.markdown(escape(entry["text"]))
        show_sources(entry.get("sources", []))

question = st.chat_input("Ask about your documents", disabled=not indexed)
if not indexed:
    st.info("Upload a PDF in the sidebar and click **Add to index** to start.")

if question:
    st.session_state.history.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(escape(question))
    with st.chat_message("assistant"):
        st.session_state.history.append(answer_question(question, store))
