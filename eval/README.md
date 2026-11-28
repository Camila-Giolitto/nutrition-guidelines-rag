# Retrieval evaluation set

`questions.jsonl` contains dietitian-written questions about the Australian Dietary Guidelines. Each record has an `id`, the `question`, its `type` and `topic`, a short `expected_answer`, the `expected_guideline` and the acceptable `expected_pages`.

Run the evaluation from the project root:

```powershell
.\.venv\Scripts\python.exe src/evaluate.py
```

A question counts as a hit at k when any of its `expected_pages` appears among the top k retrieved chunks. Questions with an empty `expected_pages` list are out of scope and are excluded from retrieval metrics.

## Page labelling criterion

`expected_pages` are physical PDF page indices (starting at 1). A page is acceptable when it contains the core of the expected answer, even if some detail is missing. The following pages are excluded:

1. Navigation pages (table of contents, list of tables), which only repeat titles.
2. Evidence or statistics that do not state a recommendation (for example, outcomes of breastfeeding studies or prevalence rates).
3. Historical or superseded advice that the guidelines describe but do not recommend.

Labels were assigned by searching the whole document, not only the pages returned by the retrieval system, so that they do not favour the current model.
