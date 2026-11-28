"""Tests for the pipeline. They do not need Ollama to be running. Run with: pytest

These are UNIT tests: they check that each piece (chunking, search, prompt building,
citation reading) does what it should, using tiny fake inputs. They do not measure
how GOOD the answers are. For that, use the evaluation harness (evaluation/run_eval.py).

Note: test_search_finds_the_relevant_page needs the embedding model, which is
downloaded the first time it runs, so that one test needs an internet connection once.
"""

from types import SimpleNamespace as NS

import ollama
import pytest

from llm import OLLAMA_UNREACHABLE, build_messages, cited_sources, stream_answer
from pdf_loader import Chunk, load_pdf, split_text
from vector_store import VectorStore


def make_pdf(pages: list[str]) -> bytes:
    """Build a tiny PDF with one line of text per page."""
    # Writing a PDF by hand keeps the tests free of any extra library. A PDF is a list
    # of numbered "objects" (catalog, page list, font, then a page + content stream
    # for each page) followed by a table of their byte positions (the xref).
    count = len(pages)
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(count))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {count} >>",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(pages):
        # An empty string gives a blank page (used to test pages without text).
        stream = f"BT /F1 12 Tf 40 700 Td ({text}) Tj ET" if text else ""
        objects.append(
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>"
        )
        objects.append(f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream")

    out = b"%PDF-1.4\n"
    offsets = []  # byte position where each object starts, needed by the xref table
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode("latin-1")
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    out += "".join(f"{offset:010d} 00000 n \n" for offset in offsets).encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n".encode()
    out += f"startxref\n{xref}\n%%EOF\n".encode()
    return out


# ------------------------------------------------------------------ pdf_loader.py

def test_split_respects_size_and_keeps_every_word():
    words = [f"word{i}" for i in range(500)]
    pieces = split_text(" ".join(words), size=100, overlap=20)

    assert all(len(piece) <= 100 for piece in pieces)  # no chunk is too long
    assert {w for piece in pieces for w in piece.split()} == set(words)  # nothing lost
    assert pieces[0].split()[-1] in pieces[1].split()  # neighbours overlap


def test_split_handles_text_without_spaces():
    # No spaces to break at, so the text is cut at exactly `size` characters.
    pieces = split_text("x" * 250, size=100, overlap=20)
    assert [len(p) for p in pieces] == [100, 100, 90]


def test_split_empty_text():
    assert split_text("   \n ") == []


def test_load_pdf_records_page_numbers():
    # The blank second page produces no chunks, but page 3 must still be called page 3.
    chunks = load_pdf(make_pdf(["First page.", "", "Third page."]), "a.pdf")
    assert [(c.page, c.text) for c in chunks] == [(1, "First page."), (3, "Third page.")]


@pytest.mark.parametrize("data", [make_pdf([""]), b"not a pdf"])
def test_load_pdf_rejects_unusable_files(data):
    # Two bad inputs: a PDF with no text at all, and a file that is not a PDF.
    with pytest.raises(ValueError):
        load_pdf(data, "bad.pdf")


# ---------------------------------------------------------------- vector_store.py

def test_search_finds_the_relevant_page(tmp_path):
    # tmp_path is a throwaway folder pytest creates, so the real data/ is not touched.
    store = VectorStore(tmp_path)
    pdf = make_pdf(
        [
            "The warranty covers repairs for two years after purchase.",
            "Mix flour, eggs and milk to make pancake batter.",
            "The telescope observes distant galaxies in infrared light.",
        ]
    )
    store.add(load_pdf(pdf, "mixed.pdf"))
    store.add(load_pdf(pdf, "mixed.pdf"))  # indexing twice must not duplicate

    assert store.sources() == {"mixed.pdf": 3}
    # The questions share no words with the pages: only a search by MEANING can match.
    assert store.search("How long is the guarantee?", k=1)[0].page == 1
    assert store.search("breakfast recipe", k=1)[0].page == 2

    store.remove("mixed.pdf")
    assert store.search("anything") == []


# ------------------------------------------------------------------------ llm.py

def test_build_messages_numbers_passages_and_ends_with_question():
    chunks = [Chunk("a.pdf", 2, 0, "Because."), Chunk("b.pdf", 7, 0, "Also.")]
    system, user = build_messages("Why?", chunks)

    assert system["role"] == "system"
    assert "[1] (a.pdf, page 2)\nBecause." in user["content"]
    assert "[2] (b.pdf, page 7)\nAlso." in user["content"]
    assert user["content"].endswith("Question: Why?")


def test_cited_sources_reads_markers_and_ignores_invalid_ones():
    chunks = [Chunk("a.pdf", page, 0, f"text {page}") for page in (1, 2, 3)]

    # [3] and the "1, 3" group are valid; [0] and [9] match no passage and are dropped.
    sources = cited_sources("Yes [3]. Both [1, 3]. Bogus [0] [9].", chunks)

    assert [(s.number, s.label) for s in sources] == [
        (1, "a.pdf, page 1"),
        (3, "a.pdf, page 3"),
    ]
    assert cited_sources("No markers here.", chunks) == []


@pytest.mark.parametrize("done_reason, cut_off", [("stop", False), ("length", True)])
def test_stream_answer_yields_text_and_flags_truncation(done_reason, cut_off):
    # A fake Ollama: two reply pieces, the last one carrying the reason it stopped.
    responses = [
        NS(message=NS(content="Hello "), done_reason=None),
        NS(message=NS(content="there."), done_reason=done_reason),
    ]
    client = NS(chat=lambda **kwargs: iter(responses))

    answer = "".join(stream_answer("Hi?", [Chunk("a.pdf", 1, 0, "x")], client))

    assert answer.startswith("Hello there.")
    assert ("cut off" in answer) == cut_off


def test_stream_answer_reports_a_stopped_ollama_as_unreachable():
    # Nothing listens on port 9, like an Ollama that is not running. app.py catches
    # OLLAMA_UNREACHABLE to show the "matching passages" fallback instead of crashing.
    client = ollama.Client(host="http://127.0.0.1:9")

    with pytest.raises(OLLAMA_UNREACHABLE):
        list(stream_answer("Hi?", [Chunk("a.pdf", 1, 0, "x")], client))
