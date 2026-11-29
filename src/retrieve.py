import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHUNKS_PATH = PROJECT_ROOT / "data" / "chunks.jsonl"
EMBEDDINGS_PATH = PROJECT_ROOT / "data" / "embeddings.npy"
EMBEDDINGS_METADATA_PATH = PROJECT_ROOT / "data" / "embeddings_meta.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_TOP_K = 3


def load_chunks(path: Path = CHUNKS_PATH) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(
            f"Chunks file not found: {path}. Run py src/ingest.py first."
        )

    with path.open(encoding="utf-8") as chunks_file:
        return [json.loads(line) for line in chunks_file if line.strip()]


def embed_texts(model: SentenceTransformer, texts: list[str]) -> np.ndarray:
    # Normalized vectors make the dot product equal to cosine similarity.
    return model.encode(
        texts,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=len(texts) > 1,
    )


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def load_or_compute_embeddings(
    model: SentenceTransformer, chunks: list[dict]
) -> np.ndarray:
    # The cache is valid only for the same model and the same chunks file.
    expected_metadata = {
        "model": MODEL_NAME,
        "chunks_sha256": file_sha256(CHUNKS_PATH),
        "num_chunks": len(chunks),
    }

    if EMBEDDINGS_PATH.is_file() and EMBEDDINGS_METADATA_PATH.is_file():
        cached_metadata = json.loads(
            EMBEDDINGS_METADATA_PATH.read_text(encoding="utf-8")
        )

        if cached_metadata == expected_metadata:
            embeddings = np.load(EMBEDDINGS_PATH)

            if embeddings.shape[0] == len(chunks):
                print(f"Loaded cached embeddings from {EMBEDDINGS_PATH}")
                return embeddings

    print("Computing chunk embeddings (cache missing or outdated)...")
    embeddings = embed_texts(model, [chunk["text"] for chunk in chunks])

    # Save embeddings before metadata so a partial write is never seen as valid.
    np.save(EMBEDDINGS_PATH, embeddings)
    EMBEDDINGS_METADATA_PATH.write_text(
        json.dumps(expected_metadata, indent=2), encoding="utf-8"
    )
    print(f"Saved embeddings cache to {EMBEDDINGS_PATH}")

    return embeddings


def search(
    query: str,
    model: SentenceTransformer,
    chunks: list[dict],
    chunk_embeddings: np.ndarray,
    top_k: int = DEFAULT_TOP_K,
) -> list[dict]:
    query_embedding = embed_texts(model, [query])[0]
    scores = chunk_embeddings @ query_embedding

    top_k = min(top_k, len(chunks))
    best_indices = np.argsort(scores)[::-1][:top_k]

    return [
        {
            "score": float(scores[index]),
            "chunk_id": chunks[index]["chunk_id"],
            "source": chunks[index]["source"],
            "page": chunks[index]["page"],
            "kind": chunks[index].get("kind", "text"),
            "text": chunks[index]["text"],
        }
        for index in best_indices
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Retrieve the most relevant guideline chunks for a query."
    )
    parser.add_argument("query", help="Question or search text.")
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of results to return (default: {DEFAULT_TOP_K}).",
    )
    args = parser.parse_args()

    if args.top_k < 1:
        parser.error("--top-k must be at least 1.")

    chunks = load_chunks()
    model = SentenceTransformer(MODEL_NAME)
    chunk_embeddings = load_or_compute_embeddings(model, chunks)

    results = search(args.query, model, chunks, chunk_embeddings, args.top_k)

    print(f"\nQuery: {args.query}\n")
    for rank, result in enumerate(results, start=1):
        preview = result["text"][:300]
        print(
            f"{rank}. score={result['score']:.4f} | "
            f"{result['source']} | page {result['page']} | {result['chunk_id']}"
        )
        print(f"   {preview}...\n")


if __name__ == "__main__":
    main()
