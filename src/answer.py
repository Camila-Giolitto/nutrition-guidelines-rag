import argparse
import json
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np
from sentence_transformers import SentenceTransformer

from retrieve import MODEL_NAME, load_chunks, load_or_compute_embeddings, search

OLLAMA_URL = "http://localhost:11434/api/chat"
LLM_MODEL = "llama3.2:3b"
DEFAULT_TOP_K = 3
REQUEST_TIMEOUT_SECONDS = 300

NOT_FOUND_MESSAGE = "I could not find this in the Australian Dietary Guidelines."
DISCLAIMER = (
    "Educational project, not medical advice. Based on population-level "
    "guidelines only; it does not give individual recommendations."
)

SYSTEM_PROMPT = f"""You answer questions about the Australian Dietary Guidelines (NHMRC, 2013).

Rules:
- Use only the information in the numbered excerpts provided by the user. Do not use outside knowledge.
- After each statement, cite the page of the excerpt that supports it, in the form [PDF p. N].
- If the excerpts do not contain the answer, reply exactly: "{NOT_FOUND_MESSAGE}"
- Tables may appear as flattened text; read column headers carefully before quoting numbers.
- Keep the answer short (at most 4 sentences) and do not give personal medical advice."""


def format_excerpts(results: list[dict]) -> str:
    return "\n\n".join(
        f"[Excerpt {number} | PDF p. {result['page']}]\n{result['text']}"
        for number, result in enumerate(results, start=1)
    )


def ask_ollama(question: str, excerpts: str) -> str:
    payload = {
        "model": LLM_MODEL,
        "stream": False,
        "options": {"temperature": 0},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Excerpts:\n\n{excerpts}\n\nQuestion: {question}"},
        ],
    }
    request = Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )

    try:
        with urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            body = json.loads(response.read().decode("utf-8"))
    except URLError as error:
        raise RuntimeError(
            f"Could not reach Ollama at {OLLAMA_URL}. Is the Ollama app running?"
        ) from error

    return body["message"]["content"].strip()


def load_resources() -> tuple[SentenceTransformer, list[dict], np.ndarray]:
    # Load once and reuse: the CLI calls this per run, the web app once at startup.
    chunks = load_chunks()
    embedding_model = SentenceTransformer(MODEL_NAME)
    chunk_embeddings = load_or_compute_embeddings(embedding_model, chunks)
    return embedding_model, chunks, chunk_embeddings


def answer_question(
    question: str,
    embedding_model: SentenceTransformer,
    chunks: list[dict],
    chunk_embeddings: np.ndarray,
    top_k: int = DEFAULT_TOP_K,
) -> dict:
    results = search(question, embedding_model, chunks, chunk_embeddings, top_k)

    start = time.perf_counter()
    answer = ask_ollama(question, format_excerpts(results))
    elapsed = time.perf_counter() - start

    return {
        "question": question,
        "answer": answer,
        "results": results,
        "elapsed_seconds": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Answer a question from the guidelines with page citations."
    )
    parser.add_argument("question", help="Question about the dietary guidelines.")
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of excerpts passed to the model (default: {DEFAULT_TOP_K}).",
    )
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1.")

    embedding_model, chunks, chunk_embeddings = load_resources()
    response = answer_question(
        args.question, embedding_model, chunks, chunk_embeddings, args.top_k
    )

    print(f"\nQuestion: {response['question']}\n")
    print(f"Answer:\n{response['answer']}\n")
    print("Retrieved excerpts:")
    for number, result in enumerate(response["results"], start=1):
        print(
            f"  {number}. PDF p. {result['page']} | {result['chunk_id']} "
            f"| score={result['score']:.4f}"
        )
    print(f"\nGenerated with {LLM_MODEL} in {response['elapsed_seconds']:.1f} s")
    print(f"\n{DISCLAIMER}")


if __name__ == "__main__":
    main()
