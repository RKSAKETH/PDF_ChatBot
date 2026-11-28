"""Step 4: give a local Ollama model the retrieved chunks and get an answer."""

import os
import re
from collections.abc import Iterator
from dataclasses import dataclass

import ollama

DEFAULT_MODEL = "llama3.2:3b"

# How much text (in tokens) the model can look at. Five chunks need well under this.
CONTEXT_SIZE = 4096

SYSTEM_PROMPT = """\
You answer questions about the user's PDF documents.

Use only the numbered passages provided with the question. Some of them may be \
irrelevant. After each sentence that uses a passage, cite its number in square \
brackets, like [1] or [2]. If the passages do not contain the answer, reply \
"I could not find that in the documents." Keep answers clear and concise."""

# Matches [1] as well as [1, 2].
CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass
class Source:
    number: int  # matches the [n] marker in the answer
    label: str
    text: str


def model_name() -> str:
    return os.getenv("OLLAMA_MODEL") or DEFAULT_MODEL


def label(chunk) -> str:
    return f"{chunk.source}, page {chunk.page}"


def build_messages(question: str, chunks: list) -> list[dict]:
    """Put the numbered passages and the question into one prompt."""
    passages = "\n\n".join(
        f"[{number}] ({label(chunk)})\n{chunk.text}"
        for number, chunk in enumerate(chunks, start=1)
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Passages:\n\n{passages}\n\nQuestion: {question}"},
    ]


def stream_answer(question: str, chunks: list, client=None) -> Iterator[str]:
    """Yield the answer piece by piece as the model writes it."""
    client = client or ollama.Client()
    responses = client.chat(
        model=model_name(),
        messages=build_messages(question, chunks),
        stream=True,
        # A low temperature keeps the model close to the passages.
        options={"temperature": 0.1, "num_ctx": CONTEXT_SIZE},
    )
    for response in responses:
        yield response.message.content or ""
        if response.done_reason == "length":
            yield "\n\n(The answer was cut off because it reached the length limit.)"


def cited_sources(answer: str, chunks: list) -> list[Source]:
    """The passages the answer cites, ignoring numbers that match no passage.

    The model writes these markers itself, so check them against the passage text.
    """
    numbers = {
        int(number)
        for group in CITATION.findall(answer)
        for number in group.split(",")
    }
    return [
        Source(number, label(chunks[number - 1]), chunks[number - 1].text)
        for number in sorted(numbers)
        if 1 <= number <= len(chunks)
    ]
