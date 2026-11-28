"""Step 1 of the pipeline: turn a PDF into small, searchable chunks.

Why chunks? A language model can only read a limited amount of text, and search works
best on short passages. So instead of one huge document we cut each page into pieces
of about 900 characters. Search later finds the few pieces that match a question.

Called by: app.py (when you click "Add to index") and evaluation/run_eval.py.
Calls:     pypdf (a library that reads PDF files). Nothing else in this project.
Result:    a list of Chunk objects, which vector_store.py then saves.
"""

from dataclasses import dataclass
from io import BytesIO

from pypdf import PdfReader
from pypdf.errors import PyPdfError

# The local embedding model only reads about 256 tokens (roughly 1,000
# characters) of each chunk, so larger chunks would be partly ignored in search.
CHUNK_SIZE = 900  # maximum characters per chunk
# How much of the previous chunk is repeated at the start of the next one. Without
# this, a sentence cut at the boundary would be split across two chunks and could be
# missed by search.
CHUNK_OVERLAP = 150


@dataclass
class Chunk:
    """One searchable piece of text, plus where it came from (needed for citations)."""

    source: str  # file name
    page: int  # 1-based page number
    index: int  # position of the chunk within its page
    text: str


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping pieces, breaking between words where possible."""
    # An overlap as big as the chunk would mean the loop never moves forward.
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")

    # Turn newlines, tabs and repeated spaces into single spaces. PDF text has line
    # breaks in the middle of sentences, which we do not want to keep.
    text = " ".join(text.split())
    pieces = []
    start = 0  # where the current chunk begins
    while start < len(text):
        # Tentative end: `size` characters on (or the end of the text).
        end = min(start + size, len(text))
        if end < len(text):
            # Pull the end back to the last space so we do not cut a word in half.
            # The search starts at start + overlap + 1 so every chunk is longer than
            # the overlap, which guarantees `start` always moves forward (no infinite
            # loop). `end + 1` also allows a space exactly at the end position.
            space = text.rfind(" ", start + overlap + 1, end + 1)
            if space != -1:
                end = space
        pieces.append(text[start:end].strip())
        if end == len(text):
            break  # reached the end; without this we would emit a duplicate tail chunk
        # Step back by the overlap, then move forward to the next whole word.
        next_start = end - overlap
        space = text.find(" ", next_start, end)
        start = space + 1 if space != -1 else next_start
    return pieces


def load_pdf(data: bytes, source: str) -> list[Chunk]:
    """Extract text page by page, so every chunk knows which page it came from."""
    try:
        # BytesIO lets pypdf read the uploaded bytes from memory, no file on disk needed.
        reader = PdfReader(BytesIO(data))
        # Nested loop in one expression: for every page, for every chunk of that page.
        # `or ""` covers pages with no text (for example a page that is only an image).
        # Page numbers start at 1 because that is what a person sees in a PDF viewer.
        chunks = [
            Chunk(source=source, page=page_number, index=index, text=piece)
            for page_number, page in enumerate(reader.pages, start=1)
            for index, piece in enumerate(split_text(page.extract_text() or ""))
        ]
    except PyPdfError as error:
        # pypdf reads lazily, so a damaged file can fail here, not only when opened.
        # We re-raise as ValueError so app.py does not need to know about pypdf.
        raise ValueError(f"Could not read {source}: {error}") from error

    if not chunks:
        # Every page was empty: typical for a scanned document (pictures of pages).
        raise ValueError(
            f"No text found in {source}. It may be a scanned PDF, which needs OCR first."
        )
    return chunks
