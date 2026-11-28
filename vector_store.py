"""Steps 2 and 3: embed chunks, store them, and find the ones relevant to a question.

ChromaDB's default embedding model (all-MiniLM-L6-v2) runs on your machine. It is
downloaded once, the first time it is used.
"""

from collections import Counter
from pathlib import Path

import chromadb
from chromadb.config import Settings

from pdf_loader import Chunk

DEFAULT_DB_PATH = Path(__file__).parent / "data" / "chroma"


class VectorStore:
    def __init__(self, path: Path = DEFAULT_DB_PATH):
        client = chromadb.PersistentClient(
            path=str(path), settings=Settings(anonymized_telemetry=False)
        )
        self.batch_size = client.get_max_batch_size()
        self.collection = client.get_or_create_collection(
            "pdf_chunks", metadata={"hnsw:space": "cosine"}
        )

    def add(self, chunks: list[Chunk]) -> None:
        """Index chunks. A file that was indexed before is replaced, not duplicated."""
        for source in {chunk.source for chunk in chunks}:
            self.remove(source)

        for start in range(0, len(chunks), self.batch_size):
            batch = chunks[start : start + self.batch_size]
            self.collection.add(
                ids=[f"{c.source}|{c.page}|{c.index}" for c in batch],
                documents=[c.text for c in batch],
                metadatas=[
                    {"source": c.source, "page": c.page, "index": c.index} for c in batch
                ],
            )

    def search(self, question: str, k: int = 5) -> list[Chunk]:
        """Return the k chunks closest in meaning to the question, best first."""
        total = self.collection.count()
        if total == 0:
            return []
        result = self.collection.query(query_texts=[question], n_results=min(k, total))
        return [
            Chunk(source=meta["source"], page=meta["page"], index=meta["index"], text=text)
            for text, meta in zip(result["documents"][0], result["metadatas"][0])
        ]

    def sources(self) -> dict[str, int]:
        """Indexed file names mapped to their chunk counts."""
        metadatas = self.collection.get(include=["metadatas"])["metadatas"]
        return dict(sorted(Counter(m["source"] for m in metadatas).items()))

    def remove(self, source: str) -> None:
        self.collection.delete(where={"source": source})
