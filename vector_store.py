"""Steps 2 and 3: embed chunks, store them, and find the ones relevant to a question.

ChromaDB's default embedding model (all-MiniLM-L6-v2) runs on your machine. It is
downloaded once, the first time it is used.

WHAT IS AN EMBEDDING?
An embedding model turns a piece of text into a list of 384 numbers (a "vector") so
that texts with similar MEANING get similar numbers. "How long is the guarantee?" and
"The warranty covers repairs for two years" share almost no words, but their vectors
are close, so a search by meaning finds the second for the first. ChromaDB does this
conversion for us: we hand it plain text and it embeds the text itself.

Called by: app.py and evaluation/run_eval.py.  Uses: pdf_loader.Chunk, chromadb.
Data is saved in data/chroma, so indexed files survive restarting the app.
"""

from collections import Counter
from pathlib import Path

import chromadb
from chromadb.config import Settings

from pdf_loader import Chunk

# data/ sits next to this file and is ignored by git (see .gitignore).
DEFAULT_DB_PATH = Path(__file__).parent / "data" / "chroma"


class VectorStore:
    """A small wrapper around one ChromaDB collection (think: one table of chunks)."""

    def __init__(self, path: Path = DEFAULT_DB_PATH):
        # PersistentClient saves to disk. Telemetry is switched off so nothing is
        # reported anywhere.
        client = chromadb.PersistentClient(
            path=str(path), settings=Settings(anonymized_telemetry=False)
        )
        # Chroma refuses to add more than this many items in one call.
        self.batch_size = client.get_max_batch_size()
        # "cosine" means similarity is judged by the angle between vectors, which suits
        # text embeddings. get_or_create reuses the collection if it already exists.
        self.collection = client.get_or_create_collection(
            "pdf_chunks", metadata={"hnsw:space": "cosine"}
        )

    def add(self, chunks: list[Chunk]) -> None:
        """Index chunks. A file that was indexed before is replaced, not duplicated."""
        # First delete any earlier copy of each file, so re-uploading a PDF never
        # leaves stale or duplicate chunks behind.
        for source in {chunk.source for chunk in chunks}:
            self.remove(source)

        # Add in batches no larger than Chroma allows.
        for start in range(0, len(chunks), self.batch_size):
            batch = chunks[start : start + self.batch_size]
            self.collection.add(
                # Every chunk needs a unique ID. This one is readable: "file.pdf|3|0".
                ids=[f"{c.source}|{c.page}|{c.index}" for c in batch],
                # `documents` is the text Chroma embeds (turns into numbers) and stores.
                documents=[c.text for c in batch],
                # Metadata is stored next to the text, so search can tell us where each
                # result came from.
                metadatas=[
                    {"source": c.source, "page": c.page, "index": c.index} for c in batch
                ],
            )

    def search(self, question: str, k: int = 5) -> list[Chunk]:
        """Return the k chunks closest in meaning to the question, best first."""
        total = self.collection.count()
        if total == 0:
            return []  # nothing indexed yet
        # Chroma embeds the question with the same model, then finds the nearest chunks.
        # We cannot ask for more results than exist, hence min(k, total).
        result = self.collection.query(query_texts=[question], n_results=min(k, total))
        # Results are lists of lists (one inner list per query; we sent one query),
        # hence the [0]. Rebuild Chunk objects from the stored text and metadata.
        return [
            Chunk(source=meta["source"], page=meta["page"], index=meta["index"], text=text)
            for text, meta in zip(result["documents"][0], result["metadatas"][0])
        ]

    def sources(self) -> dict[str, int]:
        """Indexed file names mapped to their chunk counts."""
        metadatas = self.collection.get(include=["metadatas"])["metadatas"]
        return dict(sorted(Counter(m["source"] for m in metadatas).items()))

    def remove(self, source: str) -> None:
        """Delete every chunk that came from one file."""
        self.collection.delete(where={"source": source})
