import json
import re
from pathlib import Path

import pdfplumber
from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PDF_PATH = PROJECT_ROOT / "data" / "australian-dietary-guidelines.pdf"
OUTPUT_PATH = PROJECT_ROOT / "data" / "chunks.jsonl"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

TABLE_TITLE_PATTERN = re.compile(r"Table \d+\.\d+:[^\n]*")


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


def clean_cell(cell: str | None) -> str:
    return " ".join((cell or "").split())


def find_header_index(rows: list[list[str]]) -> int:
    # Serve tables have a spanning caption row above the real column headers.
    for index, row in enumerate(rows):
        if any("age (years)" in cell.lower() for cell in row):
            return index
    return 0


def table_to_sentences(title: str, table: list[list[str | None]]) -> list[str]:
    rows = [[clean_cell(cell) for cell in row] for row in table]
    header_index = find_header_index(rows)
    header = rows[header_index]
    group = ""
    sentences = []

    for row in rows[header_index + 1 :]:
        if row[0]:
            group = row[0]
        row = [group, *row[1:]]

        if not any(row[1:]):
            continue

        parts = [
            f"{header[i]}: {cell}" if i < len(header) and header[i] else cell
            for i, cell in enumerate(row)
            if cell
        ]
        prefix = f"{title}. " if title else ""
        sentences.append(prefix + "; ".join(parts) + ".")

    return sentences


def main() -> None:
    if not PDF_PATH.is_file():
        raise FileNotFoundError(
            f"PDF not found: {PDF_PATH}. Run py src/download_data.py first."
        )

    reader = PdfReader(str(PDF_PATH))
    total_chunks = 0
    total_table_rows = 0

    with pdfplumber.open(PDF_PATH) as plumber_pdf, OUTPUT_PATH.open(
        "w", encoding="utf-8"
    ) as output_file:
        for page_number, (page, plumber_page) in enumerate(
            zip(reader.pages, plumber_pdf.pages), start=1
        ):
            page_text = page.extract_text() or ""

            for chunk_number, chunk in enumerate(split_into_chunks(page_text), start=1):
                record = {
                    "chunk_id": f"page-{page_number}-chunk-{chunk_number}",
                    "source": PDF_PATH.name,
                    "page": page_number,
                    "kind": "text",
                    "text": chunk,
                }
                output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                total_chunks += 1

            tables = plumber_page.extract_tables()
            titles = TABLE_TITLE_PATTERN.findall(plumber_page.extract_text() or "")
            # Pair titles with tables only when the counts match; otherwise omit titles.
            if len(titles) != len(tables):
                titles = [""] * len(tables)

            for table_number, (title, table) in enumerate(zip(titles, tables), start=1):
                for row_number, sentence in enumerate(
                    table_to_sentences(title.strip(), table), start=1
                ):
                    for part_number, part in enumerate(split_into_chunks(sentence), start=1):
                        record = {
                            "chunk_id": (
                                f"page-{page_number}-table-{table_number}"
                                f"-row-{row_number}-chunk-{part_number}"
                            ),
                            "source": PDF_PATH.name,
                            "page": page_number,
                            "kind": "table_row",
                            "text": part,
                        }
                        output_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                        total_chunks += 1
                        total_table_rows += 1

    print(
        f"Processed {len(reader.pages)} pages and wrote {total_chunks} chunks "
        f"({total_table_rows} from table rows) to {OUTPUT_PATH}"
    )


if __name__ == "__main__":
    main()