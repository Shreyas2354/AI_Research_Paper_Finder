
"""
Hybrid retrieval helpers for AI Research Paper Finder.

Features:
- BM25 keyword search
- Reciprocal Rank Fusion (RRF)
- Cross-Encoder reranking
"""

import math
import re
from collections import Counter, defaultdict

RRF_K = 60

ENGINE_ORDER = {
    "FAISS": 0,
    "ChromaDB": 1,
    "BM25": 2,
}

CROSS_ENCODER_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

STOPWORDS = frozenset(
    """
    a an the and or of for in on to with by from at as is are was were
    be been this that these those it its into than then which what how
    why does do between about using use used via over under
    """.split()
)


# --------------------------------------------------
# TOKENIZATION
# --------------------------------------------------

def tokenize(text):
    """
    Convert text into lowercase tokens.
    Removes stopwords and performs simple plural stemming.
    """

    tokens = []

    for token in re.findall(r"[a-z0-9]+", str(text).lower()):

        if token in STOPWORDS:
            continue

        # Simple plural handling:
        # networks -> network
        if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
            token = token[:-1]

        tokens.append(token)

    return tokens


# --------------------------------------------------
# BM25 INDEX
# --------------------------------------------------

class BM25Index:
    """
    Okapi BM25 keyword search index.

    Each document is identified by its position in the
    original text list.
    """

    def __init__(self, texts, k1=1.5, b=0.75):

        self.k1 = k1
        self.b = b

        self.postings = defaultdict(list)
        self.doc_len = []

        for doc_id, text in enumerate(texts):

            counts = Counter(tokenize(text))

            self.doc_len.append(sum(counts.values()))

            for term, tf in counts.items():

                self.postings[term].append(
                    (doc_id, tf)
                )

        n_docs = max(1, len(texts))

        self.avg_len = (
            sum(self.doc_len) / n_docs
        ) or 1.0

        self.idf = {}

        for term, posting_list in self.postings.items():

            df = len(posting_list)

            self.idf[term] = math.log(
                1 + (
                    n_docs - df + 0.5
                ) / (
                    df + 0.5
                )
            )

    def search(self, query, top_k=25):
        """
        Return:
            [(document_index, BM25_score), ...]
        """

        scores = defaultdict(float)

        query_terms = set(tokenize(query))

        for term in query_terms:

            idf = self.idf.get(term)

            if idf is None:
                continue

            for doc_id, tf in self.postings[term]:

                doc_length = self.doc_len[doc_id]

                denominator = tf + self.k1 * (
                    1 - self.b
                    + self.b * doc_length / self.avg_len
                )

                score = (
                    idf
                    * tf
                    * (self.k1 + 1)
                    / denominator
                )

                scores[doc_id] += score

        ranked = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True
        )

        return ranked[:top_k]


# --------------------------------------------------
# BM25 SEARCH
# --------------------------------------------------

def bm25_search(query, bm25, papers, top_k=25):
    """
    Return BM25 results in the same format as other
    retrieval methods.

    Includes paper_id for reliable result matching.
    """

    results = []

    for idx, score in bm25.search(query, top_k):

        paper = papers.iloc[idx]

        results.append({
            "paper_id": str(paper["paper_id"]),
            "title": paper["title"],
            "abstract": paper["abstract"],
            "authors": paper["authors"],
            "year": paper["year"],
            "category": paper["category"],
            "url": paper["url"],
            "bm25_score": float(score),
        })

    return results


# --------------------------------------------------
# RECIPROCAL RANK FUSION
# --------------------------------------------------

def rrf_fuse(named_lists, k=RRF_K, limit=25):
    """
    Combine ranked results from multiple search engines.

    Example:
        {
            "FAISS": [...],
            "ChromaDB": [...],
            "BM25": [...]
        }

    RRF score:
        sum(1 / (k + rank))

    Uses paper_id as the primary identity.
    Falls back to title if paper_id is unavailable.
    """

    ordered = sorted(
        named_lists.items(),
        key=lambda item: ENGINE_ORDER.get(item[0], 99)
    )

    merged = {}

    for name, results in ordered:

        for rank, item in enumerate(results, start=1):

            paper_id = item.get("paper_id")

            if paper_id is not None:
                key = str(paper_id)
            else:
                key = str(
                    item.get("title", "")
                ).strip().lower()

            if not key:
                continue

            entry = merged.setdefault(
                key,
                {
                    "paper": {},
                    "ranks": {},
                }
            )

            entry["ranks"][name] = rank

            # Earlier engines provide the preferred
            # values when metadata is duplicated.
            for field, value in item.items():

                if value is not None:
                    entry["paper"].setdefault(
                        field,
                        value
                    )

    best_possible = len(named_lists) / (k + 1)

    fused = []

    for entry in merged.values():

        rrf_score = sum(
            1.0 / (k + rank)
            for rank in entry["ranks"].values()
        )

        paper = dict(entry["paper"])

        paper["rrf"] = rrf_score

        paper["relevance"] = (
            rrf_score / best_possible
            if best_possible
            else 0.0
        )

        paper["ranks"] = dict(entry["ranks"])

        paper["sources"] = sorted(
            entry["ranks"],
            key=lambda name: ENGINE_ORDER.get(name, 99)
        )

        fused.append(paper)

    fused.sort(
        key=lambda paper: paper["rrf"],
        reverse=True
    )

    return fused[:limit]


# --------------------------------------------------
# CROSS-ENCODER
# --------------------------------------------------

def load_cross_encoder(name=CROSS_ENCODER_NAME):
    """
    Load a Cross-Encoder model.

    The model may need to download on the first run.
    Returns None if loading fails.
    """

    try:

        from sentence_transformers import CrossEncoder

        model = CrossEncoder(
            name,
            max_length=512
        )

        return model

    except Exception as error:

        print(
            "Cross-Encoder could not be loaded:",
            error
        )

        return None


def rerank_candidates(
    query,
    candidates,
    cross_encoder,
    top_k=None
):
    """
    Rerank candidate papers using a Cross-Encoder.

    The model evaluates the query and paper text together.
    """

    if not candidates or cross_encoder is None:
        return candidates

    pairs = []

    for candidate in candidates:

        title = candidate.get("title", "")
        abstract = candidate.get("abstract", "")

        paper_text = f"{title}. {abstract}"

        pairs.append(
            (query, paper_text)
        )

    scores = cross_encoder.predict(
        pairs,
        batch_size=16,
        show_progress_bar=False
    )

    reranked = []

    for candidate, score in zip(candidates, scores):

        candidate = dict(candidate)

        score = float(score)

        candidate["rerank_score"] = score

        # Stable sigmoid conversion.
        if score >= 0:

            candidate["relevance"] = (
                1.0 / (1.0 + math.exp(-score))
            )

        else:

            exp_score = math.exp(score)

            candidate["relevance"] = (
                exp_score / (1.0 + exp_score)
            )

        reranked.append(candidate)

    reranked.sort(
        key=lambda candidate: candidate["rerank_score"],
        reverse=True
    )

    if top_k is not None:
        return reranked[:top_k]

    return reranked
