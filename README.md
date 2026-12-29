# Research Evidence Intelligence

A Python and Streamlit prototype for evidence-grounded question answering and structured comparison of research papers. It combines hybrid retrieval (FAISS + BM25), table-aware PDF extraction and Gemini-based generation, with inspectable page-level sources.

## Features

- Upload and index up to three text-based research PDFs.
- Extract text and supported model-result tables using PyMuPDF.
- Retrieve passages with FAISS (meaning) and BM25 (exact words), merged with Reciprocal Rank Fusion for question answering.
- Switch between four retrieval methods (FAISS, BM25, RRF, RRF + table rules) and inspect results without calling Gemini.
- Ask questions with source IDs and inspect the original retrieved excerpts.
- Compare reported model, dataset, metric and experimental-setting combinations using structured JSON output.
- Recover omitted F1 findings from supported PDF table excerpts using deterministic post-processing, without another generation call.
- Check evidence quotations and source IDs; export comparison results as CSV.

## Architecture

```mermaid
flowchart TD
    A[Research PDFs] --> B[PyMuPDF text and table extraction]
    B --> C[Text chunks and structured table excerpts]
    C --> D[Sentence Transformers embeddings]
    D --> E[FAISS index]
    C --> M[BM25 keyword index]
    Q[User question] --> R[Retrieval and evidence selection]
    E --> R
    M -->|question answering| R
    R --> G[Gemini API]
    G --> H[Question answering]
    G --> I[Structured comparison]
    R --> J[Deterministic F1 table completion]
    I --> J
    J --> K[Evidence-text checks and CSV export]
    H --> L[Streamlit answer and retrieved sources]
    K --> L
```

## Technology stack

Python, Streamlit, PyMuPDF, Sentence Transformers (`all-MiniLM-L6-v2`), FAISS, Google Gen AI SDK, Pydantic, NumPy and pandas.

## Local setup (Windows PowerShell)

Clone this repository or download its source, then open a terminal in the project directory.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Create a local secrets file from the provided template:

```powershell
New-Item -ItemType Directory -Force .streamlit
Copy-Item .streamlit\secrets.toml.example .streamlit\secrets.toml
```

Replace the placeholder in `.streamlit/secrets.toml` with your own Gemini API key. Do not commit that file. If it already exists, edit it rather than overwriting it.

Run the application:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Upload public, text-based research PDFs, index the documents, choose question answering or comparison, and enter a question. Embedding model weights may download on first use. Retrieved passages are sent to Gemini; internet access is required for generation. The Gemini model name is configured in `app.py` and may need adjustment depending on API access.

## How question-answering retrieval works

1. FAISS ranks passages by embedding similarity and BM25 ranks them by keyword match; each proposes up to 30.
2. Reciprocal Rank Fusion merges the two ranked lists using ranks only (constant 60), because their scores use different scales.
3. For metric questions, places are reserved for table excerpts; for cross-paper questions, each paper keeps a candidate.
4. The top 12 passages are sent to Gemini.

Comparison mode does not use BM25. It retrieves result tables with FAISS plus one text passage per paper.

## Repository structure

```text
research-rag-assistant/
├── app.py
├── rei_pipeline.py          # PDF extraction, indexing, retrieval
├── rei_retrieval.py         # BM25, rank fusion, evidence selection
├── rei_table_completion.py
├── requirements.txt
├── .gitignore
├── .streamlit/
│   └── secrets.toml.example
├── evaluation/
│   ├── retrieval_eval.py
│   ├── rei_audit_v2.py
│   ├── rei_gold_reference.csv
│   └── rei_qa_benchmark.csv
└── README.md
```

Local secrets, virtual environments, downloaded PDFs and generated evaluation CSVs are excluded from Git.

## Evaluation

The comparison and answer scores below were recorded **before** hybrid retrieval and the current page-text extraction were added, and have not been rerun.

### Retrieval only

`evaluation/retrieval_eval.py` checks whether the pages listed in the benchmark reach the top 4 and top 12 passages, for all four retrieval methods, with no Gemini calls. All methods search the same passages.

```powershell
.\.venv\Scripts\python.exe evaluation\retrieval_eval.py papers
```

`papers` is a folder holding the three corpus PDFs, with `Survey`, `RCNN` and `YOLO` in their filenames. A retrieved page is a proxy: it does not show that the passage contains the answer.

Results on the three-paper corpus (20 questions, 172 passages, 170-word chunks):

| Method | All needed pages in top 4 | All needed pages in top 12 | MRR@12 |
| --- | ---: | ---: | ---: |
| FAISS only | 14/20 | 18/20 | 0.593 |
| BM25 only | 19/20 | 19/20 | 0.942 |
| RRF (FAISS + BM25) | 18/20 | 19/20 | 0.850 |
| RRF + table rules (app default) | 18/20 | 20/20 | 0.752 |

BM25 alone ranked the right page highest on this set, probably because the questions reuse exact names from the papers. Adding BM25 to FAISS clearly helped. The table rules found the one remaining question within 12 passages but lowered MRR. With 20 questions, a one-question difference is not meaningful.

### Structured comparison

A development reference set of 16 manually checked, distinct F1 findings was curated from research tables in a three-paper breast histopathology corpus.

| Pipeline iteration | Reference findings recovered | Coverage |
| --- | ---: | ---: |
| v3 | 12/16 | 75.0% |
| v3.1 (table-aware retrieval) | 10/16 | 62.5% |
| v3.2 (targeted table retrieval) | 14/16 | 87.5% |
| Hybrid table completion | 16/16 | 100.0% |

The final recorded comparison returned 20 rows, with 16 matches to the curated reference, zero detected duplicates among reference-matched findings and zero unsupported Lunit-setting flags. Four rows were outside the curated set. Reference coverage is not overall accuracy, and the audit does not establish scientific claim or citation correctness. These are single development runs, not independent repeated trials or a held-out comparison benchmark.

To reproduce the offline audit, export a comparison CSV from the application and save it as `evaluation/research_comparison.csv`. Use the same source corpus for the included reference set.

```powershell
cd evaluation
..\.venv\Scripts\python.exe rei_audit_v2.py research_comparison.csv
cd ..
```

The auditor writes `rei_audit_report.csv` in the working directory.

### Question answering baseline

A separate 20-question, manually scored benchmark on the same three-paper corpus produced **13/20 fully correct answers (65%)** under a strict complete-answer rubric. It tests numerical extraction, methods, cross-paper interpretation and appropriate abstention. Citation support and response latency have not yet been scored. `evaluation/rei_qa_benchmark.csv` contains the questions, expected answers and fields for recording results.

The reference corpus contains the following papers (obtain authorized copies separately):

- *Efficient Mitosis Detection in Breast Cancer Histology Images by RCNN*.
- *Survey of Mitosis Detection Techniques in Breast Cancer*.
- *Optimizing YOLOv11 for automated classification of breast cancer in medical images*.

## Limitations and future work

- Text and table parsing may fail for scanned PDFs, complex tables and unusual layouts.
- Table excerpts need a single header row, a model or method column and an F1 column; multi-row (nested) headers are not supported.
- The embedding model reads only the first 256 word pieces of a passage, so long passages are partly ignored by FAISS (BM25 reads all of it).
- The retrieval rules have only been checked on a small three-paper corpus; held-out questions are needed to confirm them.
- Table completion is specialized for supported model/dataset F1 table formats, not a universal research-data extractor.
- Evidence matching and citation IDs improve traceability but do not establish that claims are scientifically valid.
- The small development corpus is not representative of all research domains; comparison coverage does not imply question-answering accuracy.
- Retrieval can miss relevant evidence or mix results from different studies. Future work includes a reranker, better context preservation and evaluation on held-out questions.
- Gemini generation introduces network dependency and latency. No production latency benchmark has been conducted.
