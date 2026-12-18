"""CPU-friendly BM25 and reciprocal rank fusion. No third-party dependencies."""
from collections import Counter
import math
import re
import unicodedata


def tokenize(text):
    text = unicodedata.normalize('NFKC', text).casefold()
    # Split punctuation and hyphenated words; keep decimal values intact.
    return re.findall(r'\d+(?:\.\d+)?|[^\W\d_]+', text, flags=re.UNICODE)


class BM25Index:
    """BM25 Okapi with positive IDF, k1=1.5 and b=0.75 by default."""
    def __init__(self, chunks, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.counts = [Counter(tokenize(c['text'] + '\n' + c.get('source', ''))) for c in chunks]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.avgdl = sum(self.lengths) / max(1, len(self.counts)) or 1.0
        df = Counter()
        self.postings = {}
        for idx, counts in enumerate(self.counts):
            df.update(counts.keys())
            for term, freq in counts.items():
                self.postings.setdefault(term, []).append((idx, freq))
        n = len(self.counts)
        self.idf = {term: math.log1p((n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}

    def search(self, question, limit=30):
        scores = Counter()
        for term in set(tokenize(question)):
            for idx, freq in self.postings.get(term, ()):
                norm = self.k1 * (1 - self.b + self.b * self.lengths[idx] / self.avgdl)
                scores[idx] += self.idf[term] * freq * (self.k1 + 1) / (freq + norm)
        return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))[:limit]


def reciprocal_rank_fusion(dense, sparse, limit=12, rank_constant=60):
    """Fuse ranked (chunk_id, score) lists; ranks start at 1.

    FAISS similarity and BM25 scores are not on a common scale, so fuse ranks
    rather than adding the raw scores. A missing rank contributes zero.
    """
    fused = Counter()
    for ranking in (dense, sparse):
        seen = set()
        for rank, (idx, _) in enumerate(ranking, start=1):
            if idx not in seen:
                fused[idx] += 1 / (rank_constant + rank)
                seen.add(idx)
    return sorted(fused.items(), key=lambda pair: (-pair[1], pair[0]))[:limit]


def select_qa_evidence(question, chunks, fused, dense, sparse, bm25, limit=12):
    """Reserve table evidence for metric questions and document diversity.

    Ranking only, no model calls. Keep at least one candidate from each
    represented document for explicit cross-document/comparability questions.
    Never reserve a table simply because a numerical value occurs in it.
    """
    scores = dict(fused)
    selected = []
    seen = set()
    def add(idx):
        if idx not in seen and len(selected) < limit:
            selected.append((idx, scores.get(idx, 0.0)))
            seen.add(idx)

    metric_question = bool(re.search(r'\b(?:f[\s-]?1|f[\s-]?scores?|accuracy|precision|recall|auc|metrics?|performance|scores?)\b', question, re.I))
    cross_document = bool(re.search(r'\b(?:compar\w*|better|worse|overall|rank\w*|across|both papers|different papers)\b', question, re.I))
    if metric_question:
        # Restrict to table chunks, ranked by local lexical relevance and
        # existing dense rank. A complete small table retains competing models.
        lexical = [(i, score) for i, score in bm25.search(question, limit=len(chunks)) if chunks[i].get('kind') == 'qa_table']
        semantic = [(i, score) for i, score in dense if chunks[i].get('kind') == 'qa_table']
        tables = reciprocal_rank_fusion(semantic, lexical, limit=6)
        # If comparing models, prefer different documents for the reserved tables.
        papers = set()
        # For a metric lookup, protect the strongest lexical table match
        # from being displaced by tables appearing in both ranked lists.
        # Cross-document questions retain the existing diversity policy.
        if lexical and not cross_document:
            idx, _ = lexical[0]
            add(idx)
            papers.add(chunks[idx]['source'])
        for idx, _ in tables:
            paper = chunks[idx]['source']
            if cross_document and paper in papers:
                continue
            add(idx)
            papers.add(paper)
            if len(selected) >= (3 if cross_document else 2):
                break
    if cross_document:
        # Do not force an unrelated paper into a single-document query.
        # For broad comparisons retain one highly ranked candidate per paper.
        represented = {chunks[i]['source'] for i in seen}
        for idx, _ in fused:
            paper = chunks[idx]['source']
            if paper not in represented:
                add(idx)
                represented.add(paper)
            if len(represented) >= len({c['source'] for c in chunks}):
                break
    for idx, _ in fused:
        add(idx)
        if len(selected) >= limit:
            break
    return selected
