import json
from pathlib import Path

from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PDF_PATH = PROJECT_ROOT / "data" / "australian-dietary-guidelines.pdf"
OUTPUT_PATH = PROJECT_ROOT / "data" / "chunks.jsonl"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def split_into_chunks(text: str) -> list[str]:
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start
        chunk_length = 0

        while end < len(words):
            separator_length = 1 if end > start else 0
            next_length = len(words[end]) + separator_length

            if chunk_length + next_length > CHUNK_SIZE and end > start:
                break

            chunk_length += next_length
            end += 1

        chunks.append(" ".join(words[start:end]))

        if end == len(words):
            break

        next_start = end
        overlap_length = 0

        while next_start > start and overlap_length < CHUNK_OVERLAP:
            next_start -= 1
            overlap_length += len(words[next_start]) + 1

        start = max(start + 1, next_start)

    return chunks


def main() -> None:
    if not PDF_PATH.is_file():
        raise FileNotFoundError(
            f"PDF not found: {PDF_PATH}. Run py src/download_data.py first."
        )

    reader = PdfReader(str(PDF_PATH))
    total_chunks = 0

    with OUTPUT_PATH.open("w", encoding="utf-8") as output_file:
        for page_number, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""

            for chunk_number, chunk in enumerate(
                split_into_chunks(page_text), start=1
            ):
                record = {
                    "chunk_id": f"page-{page_number}-chunk-{chunk_number}",
                    "source": PDF_PATH.name,
                    "page": page_number,
                    "text": chunk,
                }
                output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                total_chunks += 1

    print(
        f"Processed {len(reader.pages)} pages and wrote "
        f"{total_chunks} chunks to {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()