"""Step 1 of the pipeline: turn a PDF into small, searchable chunks."""

from dataclasses import dataclass
from io import BytesIO

from pypdf import PdfReader
from pypdf.errors import PyPdfError

# The local embedding model only reads about 256 tokens (roughly 1,000
# characters) of each chunk, so larger chunks would be partly ignored in search.
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150


@dataclass
class Chunk:
    source: str  # file name
    page: int  # 1-based page number
    index: int  # position of the chunk within its page
    text: str


def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping pieces, breaking between words where possible."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than size")

    text = " ".join(text.split())
    pieces = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            space = text.rfind(" ", start + overlap + 1, end + 1)
            if space != -1:
                end = space
        pieces.append(text[start:end].strip())
        if end == len(text):
            break
        # Step back by the overlap, then move forward to the next whole word.
        next_start = end - overlap
        space = text.find(" ", next_start, end)
        start = space + 1 if space != -1 else next_start
    return pieces


def load_pdf(data: bytes, source: str) -> list[Chunk]:
    """Extract text page by page, so every chunk knows which page it came from."""
    try:
        reader = PdfReader(BytesIO(data))
        chunks = [
            Chunk(source=source, page=page_number, index=index, text=piece)
            for page_number, page in enumerate(reader.pages, start=1)
            for index, piece in enumerate(split_text(page.extract_text() or ""))
        ]
    except PyPdfError as error:
        raise ValueError(f"Could not read {source}: {error}") from error

    if not chunks:
        raise ValueError(
            f"No text found in {source}. It may be a scanned PDF, which needs OCR first."
        )
    return chunks
