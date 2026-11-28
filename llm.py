"""Step 4: give a local Ollama model the retrieved chunks and get an answer.

This is the "generation" half of RAG (retrieval-augmented generation): the model is
not asked to answer from memory. It is handed the passages found by search and told to
answer only from them, citing each one as [1], [2], ...

Called by: app.py and evaluation/run_eval.py.  Talks to: the Ollama app on your PC.
"""

import os
import re
from collections.abc import Iterator
from dataclasses import dataclass

import httpx
import ollama

# Used when OLLAMA_MODEL is not set. Must already be downloaded: `ollama pull llama3.2:3b`.
DEFAULT_MODEL = "llama3.2:3b"

# How much text (in tokens) the model can look at. Five chunks need well under this.
# A token is roughly three quarters of an English word.
CONTEXT_SIZE = 4096

# The standing instructions sent with every question. The wording matters a lot for
# answer quality, so changing it is an experiment worth measuring with evaluation/.
SYSTEM_PROMPT = """\
You answer questions about the user's PDF documents.

Use only the numbered passages provided with the question. Some of them may be \
irrelevant. After each sentence that uses a passage, cite its number in square \
brackets, like [1] or [2]. If the passages do not contain the answer, reply \
"I could not find that in the documents." Keep answers clear and concise."""

# What gets raised when the Ollama app is not running. The ollama library raises the
# built-in ConnectionError for normal calls, but for streaming calls (which is what
# stream_answer uses) the raw httpx.ConnectError escapes instead, so both must be caught.
OLLAMA_UNREACHABLE = (ConnectionError, httpx.ConnectError)

# Matches [1] as well as [1, 2]. The model writes these markers itself, and we read
# them back out of its answer to know which passages it used.
CITATION = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


@dataclass
class Source:
    """A passage the answer cited, ready to display."""

    number: int  # matches the [n] marker in the answer
    label: str
    text: str


def model_name() -> str:
    """The model to use: OLLAMA_MODEL from .env if set, otherwise the default."""
    # `or` (not a default argument) so an EMPTY value, as in .env.example, also falls back.
    return os.getenv("OLLAMA_MODEL") or DEFAULT_MODEL


def label(chunk) -> str:
    """Human-readable origin of a chunk, e.g. 'manual.pdf, page 3'."""
    return f"{chunk.source}, page {chunk.page}"


def build_messages(question: str, chunks: list) -> list[dict]:
    """Put the numbered passages and the question into one prompt."""
    # Each passage is numbered from 1 so the model can cite it as [1], [2], ...
    # Example result:  [1] (manual.pdf, page 2)
    #                  The warranty covers repairs for two years...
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
    # `client` can be replaced in tests with a fake, so tests need no real Ollama.
    client = client or ollama.Client()
    responses = client.chat(
        model=model_name(),
        messages=build_messages(question, chunks),
        stream=True,  # get the reply in small pieces instead of waiting for all of it
        # A low temperature keeps the model close to the passages.
        options={"temperature": 0.1, "num_ctx": CONTEXT_SIZE},
    )
    for response in responses:
        yield response.message.content or ""
        # "length" means the model stopped because it hit its output limit, not
        # because it finished. Tell the reader so they do not trust a cut-off answer.
        if response.done_reason == "length":
            yield "\n\n(The answer was cut off because it reached the length limit.)"


def cited_sources(answer: str, chunks: list) -> list[Source]:
    """The passages the answer cites, ignoring numbers that match no passage.

    The model writes these markers itself, so check them against the passage text.
    """
    # Collect every number found in markers like [1] or [1, 2] into a set, which also
    # removes duplicates: "[1, 3]" contributes 1 and 3.
    numbers = {
        int(number)
        for group in CITATION.findall(answer)
        for number in group.split(",")
    }
    # Keep only valid passage numbers (a model can write [9] when only 5 exist), in
    # order. Passage n is chunks[n - 1] because numbering starts at 1.
    return [
        Source(number, label(chunks[number - 1]), chunks[number - 1].text)
        for number in sorted(numbers)
        if 1 <= number <= len(chunks)
    ]
