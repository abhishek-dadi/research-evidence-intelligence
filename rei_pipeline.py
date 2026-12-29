"""PDF extraction, indexing and retrieval. No Streamlit, so it can be evaluated offline."""
from functools import lru_cache
import re

import faiss
import pymupdf
from sentence_transformers import SentenceTransformer

from rei_retrieval import BM25Index, reciprocal_rank_fusion, select_qa_evidence

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_embedder():
    return SentenceTransformer(EMBEDDING_MODEL)


def make_chunks(text, words_per_chunk=170, overlap_words=35):
    words = text.split()
    step = words_per_chunk - overlap_words
    return [
        " ".join(words[i:i + words_per_chunk])
        for i in range(0, len(words), step)
        if len(words[i:i + words_per_chunk]) >= 15
    ]


def aligned_captions(page, table_bbox):
    """Captions that begin a line and overlap the table horizontally.

    Covers left-aligned captions over wide tables, where the caption's centre
    is far from the table's centre.
    """
    b = pymupdf.Rect(table_bbox)
    found = []
    for text_block in page.get_text("dict")["blocks"]:
        for line in text_block.get("lines", []):
            text = "".join(span["text"] for span in line["spans"])
            match = re.match(r"\s*table\s*(\d+)\b", text, flags=re.I)
            if not match:
                continue
            target = pymupdf.Rect(line["bbox"])
            dy = min(abs(target.y0 - b.y1), abs(target.y1 - b.y0))
            overlaps = target.x0 < b.x1 and target.x1 > b.x0
            if dy < 125 and overlaps:
                found.append((dy, int(match.group(1)), target))
    return found


def summarize_result_table(page, table, pdf_page, table_number):
    """Build one compact source excerpt per model-results table.

    In scientific result tables, the model name often appears only on the
    first row of a group. Subsequent 'Macro Avg' rows contain the score.
    Preserve that association explicitly before retrieval.
    """
    rows = table.extract()
    if len(rows) < 2:
        return None
    headers = [str(x or "").strip().replace("\n", " ") for x in rows[0]]
    compact_headers = [re.sub(r"[^a-z0-9]", "", x.lower()) for x in headers]
    if not any("f1" in h or "fscore" in h for h in compact_headers):
        return None
    if not any("model" in h or "method" in h for h in compact_headers):
        # Exclude cross-validation tables that don't identify individual models;
        # those can still be found via ordinary question answering.
        return None

    model_idx = next(i for i, h in enumerate(compact_headers)
                     if "model" in h or "method" in h)
    class_idx = next((i for i,h in enumerate(compact_headers) if h == "class"), None)
    metric_idx = next(i for i,h in enumerate(compact_headers)
                      if "f1" in h or "fscore" in h)
    # Find the nearest numbered table caption on the SAME page. In two-column
    # papers the caption may appear above or below the actual table.
    matches = []
    for n in range(1, 31):
        for target in page.search_for(f"Table {n}"):
            b = pymupdf.Rect(table.bbox)
            dy = min(abs(target.y0 - b.y1), abs(target.y1 - b.y0))
            dx = abs((target.x0 + target.x1) / 2 - (b.x0 + b.x1) / 2)
            if dy < 125 and dx < page.rect.width / 3:
                matches.append((dy + dx * 0.1, n, target))
    if not matches:
        matches = aligned_captions(page, table.bbox)
    if matches:
        _, table_number, target = min(matches, key=lambda x: x[0])
        caption_clip = pymupdf.Rect(
            max(0, min(table.bbox[0], target.x0) - 4), max(0, target.y0 - 3),
            min(page.rect.width, table.bbox[2] + 4),
            min(page.rect.height, target.y1 + 23),
        )
        caption = " ".join(page.get_text("text", clip=caption_clip, sort=True).split())
    else:
        caption = f"Table {table_number} (caption not located)"
    caption = caption[:250]
    result_lines = []
    active_model = ""
    for row in rows[1:]:
        cells = [str(x or "").strip().replace("\n", " ") for x in row]
        if len(cells) <= max(model_idx, metric_idx):
            continue
        if cells[model_idx]:
            active_model = cells[model_idx]
        value = cells[metric_idx]
        if not active_model or not re.fullmatch(r"(?:0|1)(?:\.\d+)?", value):
            continue
        if class_idx is not None:
            # Comparison of models uses macro-average, not individual classes.
            if "macro" not in cells[class_idx].casefold():
                continue
            details = f"Model={active_model} | Class=Macro Avg | Macro F1-Score={value}"
        else:
            details = f"Model={active_model} | F1-Score={value}"
        result_lines.append(details)

    if not result_lines:
        return None
    return (
        f"[STRUCTURED TABLE, PDF page {pdf_page}, table {table_number}]\n"
        f"CAPTION: {caption}\n"
        f"HEADERS: {' | '.join(headers)}\n"
        + "\n".join(result_lines)
    )


def qa_table_excerpts(table, summary):
    """Preserve model groups, class labels and all metric columns for QA.

    Use the existing detected table caption; do not infer a model or dataset
    from another table. Forward-fill only model labels in grouped tables.
    Long tables are split at model boundaries, never between related cells.
    """
    rows = table.extract()
    if len(rows) < 2:
        return []
    headers = [" ".join(str(x or "").split()) for x in rows[0]]
    keys = [re.sub(r"[^a-z0-9]", "", x.casefold()) for x in headers]
    model_idx = next((i for i, x in enumerate(keys) if "model" in x or "method" in x), None)
    if model_idx is None:
        return []
    groups = []
    active_model = ""
    lines = []
    for row in rows[1:]:
        cells = [" ".join(str(x or "").split()) for x in row]
        if len(cells) != len(headers):
            continue
        if cells[model_idx] and cells[model_idx] != active_model:
            if lines:
                groups.append(lines)
            active_model, lines = cells[model_idx], []
        if not active_model:
            continue
        cells[model_idx] = active_model
        # Keep each reported field on the same line as its model and class.
        lines.append(" | ".join(f"{h}={v}" for h, v in zip(headers, cells) if h and v))
    if lines:
        groups.append(lines)
    if not groups:
        return []
    prefix = summary.split("\nHEADERS:", 1)[0].replace("[STRUCTURED TABLE", "[QA TABLE")
    prefix += "\nHEADERS: " + " | ".join(headers) + "\n"
    # Small tables stay intact so multi-model questions retrieve both rows.
    # For long tables, keep complete model groups in separate excerpts.
    all_lines = [line for group in groups for line in group]
    if len((prefix + "\n".join(all_lines)).split()) <= 360:
        return [prefix + "\n".join(all_lines)]
    return [prefix + "\n".join(group) for group in groups]


def extract_chunks(uploaded_files, words_per_chunk=170):
    """Make normal semantic chunks AND compact result-table excerpts."""
    chunks = []
    for uploaded in uploaded_files:
        content = uploaded.getvalue()
        if len(content) > 15 * 1024 * 1024:
            raise ValueError(f"{uploaded.name}: PDF must be under 15 MB")
        with pymupdf.open(stream=content, filetype="pdf") as doc:
            if len(doc) > 40:
                raise ValueError(f"{uploaded.name}: maximum 40 pages per PDF")
            for page_number, page in enumerate(doc, start=1):
                page_text = page.get_text("text", sort=False)
                for passage in make_chunks(page_text, words_per_chunk):
                    chunks.append({
                        "source": uploaded.name,
                        "page": page_number,
                        "text": passage,
                        "kind": "text",
                    })
                if not re.search(r"\btable\s*\d+\b", page_text, flags=re.I):
                    continue
                try:
                    tables = page.find_tables().tables
                except Exception:
                    tables = []
                for table_number, table in enumerate(tables, start=1):
                    # Compact model and metric evidence is selected for comparisons
                    # irrespective of its FAISS rank. This prevents Table 6/8/9
                    # from being dropped just because other passages rank higher.
                    excerpt = summarize_result_table(page, table, page_number, table_number)
                    if excerpt:
                        chunks.append({
                            "source": uploaded.name,
                            "page": page_number,
                            "text": excerpt,
                            "kind": "result_table",
                        })
                        for qa_excerpt in qa_table_excerpts(table, excerpt):
                            chunks.append({
                                "source": uploaded.name,
                                "page": page_number,
                                "text": qa_excerpt,
                                "kind": "qa_table",
                            })
    return chunks


def build_index(chunks):
    vectors = get_embedder().encode(
        [item["text"] for item in chunks],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


QA_METHODS = ("faiss", "bm25", "rrf", "hybrid")


def rank_for_question(question, index, chunks, bm25, method="hybrid", limit=12):
    """Rank passages for question answering. Returns (sources, dense, sparse).

    faiss  - embedding similarity only
    bm25   - keyword matching only
    rrf    - both rankings merged with Reciprocal Rank Fusion
    hybrid - rrf plus the table and document-coverage rules
    """
    if method not in QA_METHODS:
        raise ValueError(f"Unknown retrieval method: {method}")
    dense, sparse = [], []
    if method != "bm25":
        vector = get_embedder().encode(
            [question], convert_to_numpy=True, normalize_embeddings=True
        ).astype("float32")
        scores, indices = index.search(vector, min(30, len(chunks)))
        dense = [(int(i), float(s)) for i, s in zip(indices[0], scores[0]) if i >= 0]
    if method != "faiss":
        sparse = bm25.search(question, limit=30)

    if method == "faiss":
        ranked = dense[:limit]
    elif method == "bm25":
        ranked = sparse[:limit]
    else:
        ranked = reciprocal_rank_fusion(dense, sparse, limit=60)
        if method == "hybrid":
            ranked = select_qa_evidence(question, chunks, ranked, dense, sparse, bm25, limit=limit)
        ranked = ranked[:limit]

    score_type = {"faiss": "similarity", "bm25": "BM25"}.get(method, "RRF")
    dense_scores, sparse_scores = dict(dense), dict(sparse)
    selected = [
        {**chunks[i], "score": score, "score_type": score_type,
         "dense_score": dense_scores.get(i), "bm25_score": sparse_scores.get(i)}
        for i, score in ranked
    ]
    return selected, dense, sparse


def find_sources(question, index, chunks, compare=False, bm25=None, method="hybrid"):
    """Retrieve evidence. Comparison mode covers result tables from every paper."""
    if not compare:
        if bm25 is None:
            bm25 = BM25Index(chunks)
        selected = rank_for_question(question, index, chunks, bm25, method)[0]
    else:
        vector = get_embedder().encode(
            [question + " model dataset F1 comparison table"],
            convert_to_numpy=True, normalize_embeddings=True,
        ).astype("float32")
        scores, indices = index.search(vector, len(chunks))
        ranked = [
            {**chunks[int(i)], "score": float(s)}
            for i, s in zip(indices[0], scores[0]) if i >= 0
        ]
        # Table coverage is deterministic for this F1 comparison. Semantic
        # similarity is not a reliable way of choosing a few large result tables.
        # Cap to 12 tables in total to avoid oversized prompts with many PDFs.
        result_tables = [x for x in ranked if x.get("kind") == "result_table"]
        selected = result_tables[:12]
        # Add at most one contextual paragraph per paper (no extra API call).
        papers = list(dict.fromkeys(c["source"] for c in chunks))
        for paper in papers:
            paragraph = next((x for x in ranked
                              if x["source"] == paper and x.get("kind") == "text"), None)
            if paragraph is not None:
                selected.append(paragraph)
        # If a file has no readable results table, its paragraph still appears,
        # but lack of extracted results is NOT proof that the paper has none.

    return [{**item, "ref": f"S{i+1}"} for i, item in enumerate(selected)]
