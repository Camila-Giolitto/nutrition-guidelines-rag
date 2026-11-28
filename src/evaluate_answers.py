import json
import re
from pathlib import Path

from sentence_transformers import SentenceTransformer

from answer import DEFAULT_TOP_K, LLM_MODEL, NOT_FOUND_MESSAGE, ask_ollama, format_excerpts
from evaluate import load_questions, parse_questions_path
from retrieve import MODEL_NAME, load_chunks, load_or_compute_embeddings, search

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "data"

# Captures every number in a citation such as "[PDF p. 96, 794, 857]".
CITATION_PATTERN = re.compile(r"PDF p\.\s*(\d+(?:\s*,\s*\d+)*)")


def cited_pages(answer: str) -> list[int]:
    pages = set()
    for group in CITATION_PATTERN.findall(answer):
        pages.update(int(page) for page in re.findall(r"\d+", group))
    return sorted(pages)


def main() -> None:
    questions_path = parse_questions_path(
        "Evaluate generated answers against a question set."
    )
    questions = load_questions(questions_path)
    print(f"Question set: {questions_path}")
    # One results file per question set, e.g. data/answers_eval_questions_test.jsonl.
    output_path = OUTPUT_DIR / f"answers_eval_{questions_path.stem}.jsonl"
    chunks = load_chunks()
    embedding_model = SentenceTransformer(MODEL_NAME)
    chunk_embeddings = load_or_compute_embeddings(embedding_model, chunks)

    records = []

    for question in questions:
        results = search(
            question["question"], embedding_model, chunks, chunk_embeddings, DEFAULT_TOP_K
        )
        answer = ask_ollama(question["question"], format_excerpts(results))

        retrieved = sorted({result["page"] for result in results})
        cited = cited_pages(answer)
        not_found = NOT_FOUND_MESSAGE.lower() in answer.lower()
        answerable = bool(question["expected_pages"])

        if answerable:
            # Pass = answered, cited at least one page, and cited only retrieved pages.
            passed = not not_found and bool(cited) and set(cited) <= set(retrieved)
        else:
            passed = not_found

        record = {
            "id": question["id"],
            "type": question["type"],
            "question": question["question"],
            "expected_answer": question["expected_answer"],
            "expected_pages": question["expected_pages"],
            "retrieved_pages": retrieved,
            "cited_pages": cited,
            "not_found": not_found,
            "passed": passed,
            "answer": answer,
        }
        records.append(record)

        status = "PASS" if passed else "FAIL"
        print(f"\n[{status}] {question['id']} ({question['type']}): {question['question']}")
        print(f"  expected: {question['expected_answer']}")
        print(f"  retrieved pages: {retrieved} | cited pages: {cited}")
        print(f"  answer: {answer}")

    with output_path.open("w", encoding="utf-8") as output_file:
        for record in records:
            output_file.write(json.dumps(record, ensure_ascii=False) + "\n")

    answerable_records = [r for r in records if r["expected_pages"]]
    out_of_scope_records = [r for r in records if not r["expected_pages"]]

    answered = sum(1 for r in answerable_records if not r["not_found"])
    with_citation = sum(1 for r in answerable_records if r["cited_pages"])
    valid_citations = sum(
        1
        for r in answerable_records
        if r["cited_pages"] and set(r["cited_pages"]) <= set(r["retrieved_pages"])
    )
    expected_cited = sum(
        1 for r in answerable_records if set(r["cited_pages"]) & set(r["expected_pages"])
    )
    refused = sum(1 for r in out_of_scope_records if r["not_found"])

    n_ans = len(answerable_records)
    n_oos = len(out_of_scope_records)

    print(f"\n=== Summary ({LLM_MODEL}, top-{DEFAULT_TOP_K}) ===")
    print(f"Answerable questions answered:           {answered}/{n_ans}")
    print(f"  with at least one citation:            {with_citation}/{n_ans}")
    print(f"  citing only retrieved pages:           {valid_citations}/{n_ans}")
    print(f"  citing an expected page:               {expected_cited}/{n_ans}")
    print(f"Out-of-scope questions correctly refused: {refused}/{n_oos}")
    print(f"Overall pass: {sum(r['passed'] for r in records)}/{len(records)}")
    print(f"\nFull results saved to {output_path}")


if __name__ == "__main__":
    main()
