"""Measure retrieval only: does the page holding the answer reach the top k passages?

No Gemini calls. Uses the pdf_page column of rei_qa_benchmark.csv as the reference.

Run from the project folder, with the three benchmark PDFs in a folder:
    python evaluation/retrieval_eval.py papers
    python evaluation/retrieval_eval.py papers --chunk-words 120

This is a page-level proxy: the right page can be retrieved through a passage
that does not contain the answer itself.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from rei_pipeline import QA_METHODS, build_index, extract_chunks, rank_for_question  # noqa: E402
from rei_retrieval import BM25Index  # noqa: E402

PAPERS = ("Survey", "RCNN", "YOLO")


class LocalPDF:
    """Give a file on disk the same interface as a Streamlit upload."""
    def __init__(self, path):
        self.name, self._path = path.name, path

    def getvalue(self):
        return self._path.read_bytes()


def paper_key(filename):
    """Benchmark label for a PDF, judged by its filename."""
    name = filename.casefold()
    for key in PAPERS:  # "Survey" first: a survey title may mention other methods
        if key.casefold() in name:
            return key
    return None


def requirements(row):
    """Turn 'RCNN; YOLO' + '3; 14-15' into [(paper, {pages}), ...]."""
    papers = [p.strip() for p in row["source_paper"].split(";")]
    spans = [s.strip() for s in row["pdf_page"].split(";")]
    if len(papers) == 1:
        papers = papers * len(spans)
    needed = []
    for paper, span in zip(papers, spans):
        numbers = [int(x) for x in re.findall(r"\d+", span)]
        needed.append((paper, set(range(numbers[0], numbers[-1] + 1))))
    return needed


def score(sources, needed):
    """Return (all needed pages found, reciprocal rank of the first hit)."""
    def matches(source, requirement):
        paper, pages = requirement
        return paper_key(source["source"]) == paper and source["page"] in pages

    found_all = all(any(matches(s, r) for s in sources) for r in needed)
    first = next((rank for rank, s in enumerate(sources, start=1)
                  if any(matches(s, r) for r in needed)), None)
    return found_all, (1 / first if first else 0.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pdf_folder", type=Path)
    parser.add_argument("--chunk-words", type=int, default=170)
    args = parser.parse_args()
    if args.chunk_words < 50:
        parser.error("--chunk-words must be at least 50")

    pdfs = sorted(args.pdf_folder.glob("*.pdf"))
    labels = {p.name: paper_key(p.name) for p in pdfs}
    if sorted(v for v in labels.values() if v) != sorted(PAPERS) or len(pdfs) != 3:
        sys.exit("Put exactly the three benchmark PDFs in the folder, with 'Survey', 'RCNN' "
                 f"and 'YOLO' in their filenames. Found: {labels or 'no PDFs'}")

    chunks = extract_chunks([LocalPDF(p) for p in pdfs], words_per_chunk=args.chunk_words)
    index, bm25 = build_index(chunks), BM25Index(chunks)
    with open(HERE / "rei_qa_benchmark.csv", encoding="utf-8-sig", newline="") as handle:
        questions = list(csv.DictReader(handle))

    rows, summary = [], {}
    for method in QA_METHODS:
        for k in (4, 12):
            hits, rr = [], []
            for q in questions:
                sources = rank_for_question(q["question"], index, chunks, bm25, method, limit=k)[0]
                hit, reciprocal = score(sources, requirements(q))
                hits.append(hit)
                rr.append(reciprocal)
                rows.append({"id": q["id"], "method": method, "k": k, "all_pages_found": int(hit),
                             "reciprocal_rank": round(reciprocal, 3),
                             "retrieved": "; ".join(f"{paper_key(s['source'])} p{s['page']}" for s in sources)})
            summary[method, k] = (sum(hits), sum(rr) / len(rr))

    n = len(questions)
    print(f"{len(chunks)} passages | chunk size {args.chunk_words} words | {n} questions\n")
    print(f"{'method':<8}{'all pages @4':>14}{'all pages @12':>15}{'MRR@12':>9}")
    for method in QA_METHODS:
        print(f"{method:<8}{f'{summary[method, 4][0]}/{n}':>14}{f'{summary[method, 12][0]}/{n}':>15}"
              f"{summary[method, 12][1]:>9.3f}")

    output = HERE / f"retrieval_report_{args.chunk_words}.csv"
    with open(output, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nPer-question results: {output}")


if __name__ == "__main__":
    main()
