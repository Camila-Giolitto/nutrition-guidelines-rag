# nutrition-guidelines-rag

Retrieval-augmented question-answering assistant for the Australian Dietary Guidelines (NHMRC, 2013), with page-level citations and a dietitian-written evaluation set.

## Status

- [x] Download the guidelines PDF
- [x] Page-aware ingestion into JSONL chunks
- [x] Semantic retrieval with cached embeddings
- [ ] Answer generation with page citations
- [x] Retrieval evaluation set

## Setup

Requires Python 3.14. Commands below are for Windows PowerShell and must be run from the project root.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On macOS or Linux, use `.venv/bin/python` instead of `.\.venv\Scripts\python.exe`.

## Usage

1. Download the PDF from the official source into `data/`:

   ```powershell
   .\.venv\Scripts\python.exe src/download_data.py
   ```

2. Split the PDF into chunks (`data/chunks.jsonl`, one JSON record per chunk with `chunk_id`, `source`, `page` and `text`):

   ```powershell
   .\.venv\Scripts\python.exe src/ingest.py
   ```

3. Retrieve the most relevant chunks for a question:

   ```powershell
   .\.venv\Scripts\python.exe src/retrieve.py "How much fruit should adults eat each day?" --top-k 3
   ```

Retrieval uses the `sentence-transformers/all-MiniLM-L6-v2` model and ranks chunks by cosine similarity. The model is downloaded from Hugging Face on first use. Chunk embeddings are cached in `data/embeddings.npy` and recomputed automatically when the model or `data/chunks.jsonl` changes.

## Evaluation

Retrieval is evaluated on 16 dietitian-written questions in `eval/questions.jsonl` (14 answerable, 2 out of scope). See [eval/README.md](eval/README.md) for the record format and the page labelling criterion.

```powershell
.\.venv\Scripts\python.exe src/evaluate.py
```

Results with `all-MiniLM-L6-v2` on the 14 answerable questions:

| Metric | Value |
|---|---|
| Hit rate@1 | 0.86 (12/14) |
| Hit rate@3 | 0.93 (13/14) |
| Hit rate@5 | 0.93 (13/14) |
| MRR@5 | 0.89 |

Known failures:

- **q03** (serve size of vegetables): the serve size table on page 56 is not in the top 5. Its chunk is mostly a list of foods, so its embedding is far from the question.
- **q04** (serve size of grain foods): the list of tables on page 12 ranks above the answer on page 60.
- **q14** (Spanish) retrieves the correct page, but with low similarity (0.30). The embedding model is trained mainly on English.
- Top-1 similarity does not separate out-of-scope questions (0.52–0.54) from answerable ones (0.30–0.79), so a score threshold alone cannot detect unanswerable questions.

The question set is small: each question is worth about 7 percentage points, so the metrics reveal large problems, not small differences.

## Limitations

Educational project, not medical advice. It covers population-level guidelines only and does not give individual recommendations.

- **Page numbers** are physical PDF page indices starting at 1, not the numbers printed on the pages. For example, printed page 42 is physical page 55.
- **Tables** are extracted as flattened text. Row and column order is preserved, but a chunk that continues a table may lack its title and column headers.
- The command-line output shows only the first 300 characters of each chunk, so relevant content near the end of a chunk is not visible in the preview.

## Data

Australian Dietary Guidelines (2013), National Health and Medical Research Council (NHMRC),
© Commonwealth of Australia, licensed under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/).
Source: https://www.health.gov.au/resources/publications/the-australian-dietary-guidelines
This project is not affiliated with or endorsed by the NHMRC.

The PDF is not included in this repository. `src/download_data.py` downloads it from the official source into `data/`, which is excluded from version control together with all derived files (chunks and embeddings). The Commonwealth Coat of Arms, the NHMRC logo and third-party material cited in the guidelines are not used in this project.