# Research Evidence Intelligence

A Python and Streamlit prototype for evidence-grounded question answering and structured comparison of research papers. It combines semantic retrieval, table-aware PDF extraction and Gemini-based generation, with inspectable page-level sources.

## Features

- Upload and index up to three text-based research PDFs.
- Extract text and supported model-result tables using PyMuPDF.
- Generate normalized sentence embeddings and retrieve passages using FAISS inner-product similarity.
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
    Q[User question] --> R[Retrieval and evidence selection]
    E --> R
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

## Repository structure

```text
research-rag-assistant/
├── app.py
├── rei_table_completion.py
├── requirements.txt
├── .gitignore
├── .streamlit/
│   └── secrets.toml.example
├── evaluation/
│   ├── rei_audit_v2.py
│   ├── rei_gold_reference.csv
│   └── rei_qa_benchmark.csv
└── README.md
```

Local secrets, virtual environments, downloaded PDFs and generated evaluation CSVs are excluded from Git.

## Evaluation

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

A separate 20-question, manually scored benchmark on the same three-paper corpus produced **13/20 fully correct answers (65%)** under a strict complete-answer rubric. It tests numerical extraction, methods, cross-paper interpretation and appropriate abstention. Retrieval success, citation support and response latency have not yet been independently scored. `evaluation/rei_qa_benchmark.csv` contains the questions, expected answers and fields for recording results.

The reference corpus contains the following papers (obtain authorized copies separately):

- *Efficient Mitosis Detection in Breast Cancer Histology Images by RCNN*.
- *Survey of Mitosis Detection Techniques in Breast Cancer*.
- *Optimizing YOLOv11 for automated classification of breast cancer in medical images*.

## Limitations and future work

- Text and table parsing may fail for scanned PDFs, complex tables and unusual layouts.
- Table completion is specialized for supported model/dataset F1 table formats, not a universal research-data extractor.
- Evidence matching and citation IDs improve traceability but do not establish that claims are scientifically valid.
- The small development corpus is not representative of all research domains; comparison coverage does not imply question-answering accuracy.
- Semantic retrieval can miss relevant evidence or mix results from different studies. Future work includes lexical retrieval, better context preservation and evaluation on held-out questions.
- Gemini generation introduces network dependency and latency. No production latency benchmark has been conducted.
