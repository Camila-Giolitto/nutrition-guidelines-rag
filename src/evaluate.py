import argparse
import json
from pathlib import Path

from sentence_transformers import SentenceTransformer

from retrieve import MODEL_NAME, load_chunks, load_or_compute_embeddings, search

PROJECT_ROOT = Path(__file__).resolve().parents[1]
QUESTIONS_PATH = PROJECT_ROOT / "eval" / "questions.jsonl"

K_VALUES = (1, 3, 5)


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    with path.open(encoding="utf-8") as questions_file:
        return [json.loads(line) for line in questions_file if line.strip()]


def first_relevant_rank(retrieved_pages: list[int], expected_pages: list[int]) -> int | None:
    for rank, page in enumerate(retrieved_pages, start=1):
        if page in expected_pages:
            return rank
    return None


def parse_questions_path(description: str) -> Path:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--questions",
        type=Path,
        default=QUESTIONS_PATH,
        help="Question set in JSONL format (default: eval/questions.jsonl).",
    )
    return parser.parse_args().questions


def main() -> None:
    questions_path = parse_questions_path(
        "Evaluate retrieval against a question set (hit rate@k and MRR)."
    )
    questions = load_questions(questions_path)
    print(f"Question set: {questions_path}")
    chunks = load_chunks()
    model = SentenceTransformer(MODEL_NAME)
    chunk_embeddings = load_or_compute_embeddings(model, chunks)

    max_k = max(K_VALUES)
    answerable_ranks: list[int | None] = []

    print(f"\n{'id':<5} {'type':<15} {'rank':>4}  {'top-1 score':>11}  retrieved pages")
    print("-" * 70)

    for question in questions:
        results = search(question["question"], model, chunks, chunk_embeddings, max_k)
        retrieved_pages = [result["page"] for result in results]
        expected_pages = question["expected_pages"]

        if expected_pages:
            rank = first_relevant_rank(retrieved_pages, expected_pages)
            answerable_ranks.append(rank)
            rank_label = str(rank) if rank else "-"
        else:
            rank_label = "n/a"

        print(
            f"{question['id']:<5} {question['type']:<15} {rank_label:>4}  "
            f"{results[0]['score']:>11.4f}  {retrieved_pages}"
        )

    total = len(answerable_ranks)
    print(f"\nAnswerable questions: {total} (out-of-scope questions excluded)")

    for k in K_VALUES:
        hits = sum(1 for rank in answerable_ranks if rank is not None and rank <= k)
        print(f"Hit rate@{k}: {hits}/{total} = {hits / total:.2f}")

    # Mean reciprocal rank: 1/rank of the first relevant page, 0 if not found in top k.
    mrr = sum(1 / rank for rank in answerable_ranks if rank is not None) / total
    print(f"MRR@{max_k}: {mrr:.2f}")


if __name__ == "__main__":
    main()
