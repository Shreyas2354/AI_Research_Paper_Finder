
"""
Evaluate retrieval methods for AI Research Paper Finder.

Commands:
    python src/evaluation.py template
    python src/evaluation.py score

Metrics:
    Precision@5
    Recall@5
    MRR
    Average search time

The evaluation uses manually labelled relevant papers.
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"

QUERIES_FILE = DATA_DIR / "eval_queries.txt"
LABELS_FILE = DATA_DIR / "eval_labels.csv"
RESULTS_FILE = DATA_DIR / "eval_results.csv"
CHART_FILE = DATA_DIR / "eval_results.png"

POOL_DEPTH = 10
K = 5


# --------------------------------------------------
# DEFAULT EVALUATION QUERIES
# --------------------------------------------------

DEFAULT_QUERIES = [
    "What is the difference between CNN and RNN?",
    "Explain the working of a Transformer",
    "deep learning for medical image diagnosis",
    "defending neural networks against adversarial attacks",
    "semantic search using dense embeddings",
    "reducing hallucination in large language models",
    "robot grasping in cluttered scenes",
    "federated learning with privacy",
    "sentiment analysis of product reviews",
    "protein structure prediction",
    "time series forecasting",
    "self-supervised representation learning",
    "real-time object detection",
    "fake news detection on social media",
    "uncertainty estimation in neural networks",
]


# --------------------------------------------------
# EVALUATION METRICS
# --------------------------------------------------

def precision_at_k(ranked_ids, relevant, k=K):
    """
    Precision@k:
    Relevant retrieved papers / k
    """

    if k <= 0:
        return 0.0

    retrieved = ranked_ids[:k]

    relevant_count = sum(
        1 for paper_id in retrieved
        if paper_id in relevant
    )

    return relevant_count / k


def recall_at_k(ranked_ids, relevant, k=K):
    """
    Recall@k:
    Relevant retrieved papers / all known relevant papers
    """

    if not relevant:
        return 0.0

    retrieved = ranked_ids[:k]

    relevant_count = sum(
        1 for paper_id in retrieved
        if paper_id in relevant
    )

    return relevant_count / len(relevant)


def reciprocal_rank(ranked_ids, relevant):
    """
    Reciprocal Rank:
    1 / rank of first relevant result
    """

    for position, paper_id in enumerate(
        ranked_ids,
        start=1
    ):

        if paper_id in relevant:
            return 1.0 / position

    return 0.0


def evaluate(methods, relevant_by_query, k=K):
    """
    Evaluate all retrieval methods.

    methods:
        {
            "FAISS": function(query) -> ranked paper IDs
        }
    """

    rows = []

    for method_name, search_function in methods.items():

        precision_values = []
        recall_values = []
        reciprocal_values = []
        time_values = []

        for query, relevant in relevant_by_query.items():

            if not relevant:
                continue

            start = time.perf_counter()

            ranked_ids = search_function(query)

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            time_values.append(elapsed)

            precision_values.append(
                precision_at_k(
                    ranked_ids,
                    relevant,
                    k
                )
            )

            recall_values.append(
                recall_at_k(
                    ranked_ids,
                    relevant,
                    k
                )
            )

            reciprocal_values.append(
                reciprocal_rank(
                    ranked_ids,
                    relevant
                )
            )

        rows.append({
            "Method": method_name,

            f"Precision@{k}": (
                round(float(np.mean(precision_values)), 3)
                if precision_values else None
            ),

            f"Recall@{k}": (
                round(float(np.mean(recall_values)), 3)
                if recall_values else None
            ),

            "MRR": (
                round(float(np.mean(reciprocal_values)), 3)
                if reciprocal_values else None
            ),

            "Avg time (ms)": (
                round(float(np.mean(time_values)), 1)
                if time_values else None
            ),

            "Queries": len(precision_values),
        })

    return pd.DataFrame(rows)


# --------------------------------------------------
# BUILD SEARCH METHODS
# --------------------------------------------------

def build_methods():

    sys.path.insert(
        0,
        str(PROJECT_ROOT / "src")
    )

    import chromadb

    from sentence_transformers import SentenceTransformer

    from data_loader import load_data
    from preprocessing import preprocess_data

    from faiss_search import (
        build_faiss_index,
        search_papers
    )

    from chroma_search import search_chroma

    from hybrid_search import (
        BM25Index,
        bm25_search,
        rrf_fuse,
        rerank_candidates,
        load_cross_encoder
    )

    # ----------------------------------------------
    # Load and preprocess dataset
    # ----------------------------------------------

    papers = preprocess_data(
        load_data()
    ).reset_index(drop=True)

    # ----------------------------------------------
    # Load embeddings
    # ----------------------------------------------

    embeddings = np.load(
        PROJECT_ROOT
        / "embeddings"
        / "paper_embeddings.npy"
    ).astype("float32")

    # IMPORTANT:
    # The number of embeddings must match
    # the number of processed papers.

    if len(papers) != len(embeddings):

        raise ValueError(
            f"Mismatch: {len(papers)} papers, "
            f"{len(embeddings)} embeddings. "
            "Regenerate embeddings using the current dataset."
        )

    # ----------------------------------------------
    # Build FAISS index
    # ----------------------------------------------

    index = build_faiss_index(
        embeddings
    )

    # ----------------------------------------------
    # Load embedding model
    # ----------------------------------------------

    model = SentenceTransformer(
        "all-MiniLM-L6-v2"
    )

    # ----------------------------------------------
    # Load ChromaDB collection
    # ----------------------------------------------

    client = chromadb.PersistentClient(
        path=str(
            PROJECT_ROOT / "chroma_db"
        )
    )

    collection = client.get_collection(
        "research_papers"
    )

    # ----------------------------------------------
    # Build BM25 index
    # ----------------------------------------------

    bm25 = BM25Index(
        papers["text"].tolist()
    )

    # ----------------------------------------------
    # Load Cross-Encoder
    # ----------------------------------------------

    cross_encoder = load_cross_encoder()

    # ----------------------------------------------
    # Metadata mappings
    # ----------------------------------------------

    title_to_id = {
        str(title).strip().lower(): str(paper_id)
        for title, paper_id in zip(
            papers["title"],
            papers["paper_id"]
        )
    }

    titles = dict(
        zip(
            papers["paper_id"].astype(str),
            papers["title"]
        )
    )

    abstracts = dict(
        zip(
            papers["paper_id"].astype(str),
            papers["abstract"]
        )
    )

    # ----------------------------------------------
    # Attach paper IDs and missing metadata
    # ----------------------------------------------

    def attach_metadata(results):

        enriched = []

        for result in results:

            result = dict(result)

            title = str(
                result.get("title", "")
            ).strip().lower()

            paper_id = result.get("paper_id")

            # Use paper_id if available.
            # Otherwise, map using the title.

            if paper_id is None:

                paper_id = title_to_id.get(
                    title
                )

            if paper_id is None:
                continue

            paper_id = str(paper_id)

            result["paper_id"] = paper_id

            # Fill missing abstract if necessary.

            if not result.get("abstract"):

                result["abstract"] = abstracts.get(
                    paper_id,
                    ""
                )

            # Fill missing title if necessary.

            if not result.get("title"):

                result["title"] = titles.get(
                    paper_id,
                    ""
                )

            enriched.append(result)

        return enriched

    # ----------------------------------------------
    # Convert results into paper IDs
    # ----------------------------------------------

    def ids(results):

        return [
            str(result["paper_id"])
            for result in results
            if result.get("paper_id") is not None
        ][:POOL_DEPTH]

    # ----------------------------------------------
    # FAISS search
    # ----------------------------------------------

    def faiss_list(query):

        results = search_papers(
            query,
            index,
            model,
            papers,
            top_k=25
        )

        return attach_metadata(
            results
        )

    # ----------------------------------------------
    # ChromaDB search
    # ----------------------------------------------

    def chroma_list(query):

        result = search_chroma(
            query,
            collection,
            model,
            top_k=25
        )

        metadata = result[
            "metadatas"
        ][0]

        results = [
            dict(item)
            for item in metadata
            if item is not None
        ]

        return attach_metadata(
            results
        )

    # ----------------------------------------------
    # BM25 search
    # ----------------------------------------------

    def bm25_list(query):

        results = bm25_search(
            query,
            bm25,
            papers,
            top_k=25
        )

        return attach_metadata(
            results
        )

    # ----------------------------------------------
    # FAISS + ChromaDB RRF
    # ----------------------------------------------

    def fused2(query):

        return rrf_fuse({
            "FAISS": faiss_list(query),
            "ChromaDB": chroma_list(query),
        })

    # ----------------------------------------------
    # FAISS + ChromaDB + BM25 RRF
    # ----------------------------------------------

    def fused3(query):

        return rrf_fuse({
            "FAISS": faiss_list(query),
            "ChromaDB": chroma_list(query),
            "BM25": bm25_list(query),
        })

    # ----------------------------------------------
    # Hybrid + Cross-Encoder
    # ----------------------------------------------

    def reranked(query):

        candidates = fused3(query)

        for candidate in candidates:

            paper_id = str(
                candidate.get("paper_id", "")
            )

            if not candidate.get("abstract"):

                candidate["abstract"] = abstracts.get(
                    paper_id,
                    ""
                )

        return rerank_candidates(
            query,
            candidates,
            cross_encoder
        )

    # ----------------------------------------------
    # Evaluation methods
    # ----------------------------------------------

    methods = {

        "FAISS": lambda query: ids(
            faiss_list(query)
        ),

        "ChromaDB": lambda query: ids(
            chroma_list(query)
        ),

        "BM25 (keywords)": lambda query: ids(
            bm25_list(query)
        ),

        "FAISS + ChromaDB (RRF)": lambda query: ids(
            fused2(query)
        ),

        "Hybrid: FAISS + ChromaDB + BM25": lambda query: ids(
            fused3(query)
        ),
    }

    if cross_encoder is not None:

        methods["Hybrid + Rerank"] = lambda query: ids(
            reranked(query)
        )

    else:

        print(
            "Cross-Encoder unavailable. "
            "Hybrid + Rerank will be skipped."
        )

    return methods, titles, abstracts


# --------------------------------------------------
# READ QUERIES
# --------------------------------------------------

def read_queries():

    if not QUERIES_FILE.exists():

        DATA_DIR.mkdir(
            exist_ok=True
        )

        QUERIES_FILE.write_text(
            "\n".join(DEFAULT_QUERIES) + "\n",
            encoding="utf-8"
        )

        print(
            f"Created {QUERIES_FILE} "
            f"with {len(DEFAULT_QUERIES)} queries."
        )

    queries = [
        query.strip()
        for query in QUERIES_FILE.read_text(
            encoding="utf-8"
        ).splitlines()
        if query.strip()
    ]

    return queries


# --------------------------------------------------
# CREATE EVALUATION TEMPLATE
# --------------------------------------------------

def make_template():

    methods, titles, abstracts = build_methods()

    queries = read_queries()

    if LABELS_FILE.exists():

        old = pd.read_csv(
            LABELS_FILE,
            dtype=str
        ).fillna("")

    else:

        old = pd.DataFrame(
            columns=[
                "query",
                "paper_id",
                "title",
                "abstract",
                "relevant"
            ]
        )

    # Preserve previous labels.

    known = {
        (row.query, row.paper_id): row.relevant
        for row in old.itertuples()
    }

    rows = []

    for query in queries:

        pool = []

        # Collect candidates from all methods.

        for search_function in methods.values():

            for paper_id in search_function(query):

                if (
                    paper_id not in pool
                    and paper_id != "?"
                ):

                    pool.append(paper_id)

        # Create one row per candidate paper.

        for paper_id in pool:

            rows.append({
                "query": query,
                "paper_id": paper_id,
                "title": titles.get(
                    paper_id,
                    ""
                ),
                "abstract": str(
                    abstracts.get(
                        paper_id,
                        ""
                    )
                )[:350],
                "relevant": known.get(
                    (query, paper_id),
                    ""
                ),
            })

    output = pd.DataFrame(
        rows,
        columns=[
            "query",
            "paper_id",
            "title",
            "abstract",
            "relevant"
        ]
    )

    output.to_csv(
        LABELS_FILE,
        index=False,
        encoding="utf-8"
    )

    print(
        f"Wrote {len(rows)} candidate rows "
        f"for {len(queries)} queries."
    )

    print(
        f"File: {LABELS_FILE}"
    )

    print(
        "Open eval_labels.csv and mark relevant "
        "papers with 1 and irrelevant papers with 0."
    )

    print(
        "Then run: python src/evaluation.py score"
    )


# --------------------------------------------------
# SCORE EVALUATION
# --------------------------------------------------

def score():

    if not LABELS_FILE.exists():

        sys.exit(
            "Run python src/evaluation.py template first."
        )

    labels = pd.read_csv(
        LABELS_FILE,
        dtype=str
    ).fillna("")

    # Normalize relevance labels.

    labels["relevant"] = (
        labels["relevant"]
        .str.strip()
        .str.lower()
    )

    relevant_labels = {
        "1",
        "y",
        "yes",
        "true"
    }

    relevant_by_query = {}

    for query, group in labels.groupby(
        "query",
        sort=False
    ):

        relevant_ids = set(
            group.loc[
                group["relevant"].isin(
                    relevant_labels
                ),
                "paper_id"
            ].astype(str)
        )

        relevant_by_query[query] = relevant_ids

    labelled_queries = sum(
        1
        for relevant in relevant_by_query.values()
        if relevant
    )

    if labelled_queries == 0:

        sys.exit(
            "No relevant papers labelled. "
            "Put 1 in the relevant column "
            "for relevant papers."
        )

    # Build retrieval methods.

    methods, _, _ = build_methods()

    # Evaluate methods.

    table = evaluate(
        methods,
        relevant_by_query
    )

    print(
        f"\nEvaluated {labelled_queries} queries "
        "with at least one relevant paper:\n"
    )

    print(
        table.to_string(
            index=False
        )
    )

    # Save results.

    table.to_csv(
        RESULTS_FILE,
        index=False
    )

    print(
        f"\nSaved results to: {RESULTS_FILE}"
    )

    # Create chart.

    try:

        import matplotlib

        matplotlib.use("Agg")

        import matplotlib.pyplot as plt

        metrics = [
            f"Precision@{K}",
            f"Recall@{K}",
            "MRR"
        ]

        ax = table.set_index(
            "Method"
        )[metrics].plot.bar(
            figsize=(10, 5),
            rot=20
        )

        ax.set_ylim(
            0,
            1
        )

        ax.set_title(
            "Retrieval Quality by Method"
        )

        ax.set_ylabel(
            "Score"
        )

        plt.tight_layout()

        plt.savefig(
            CHART_FILE,
            dpi=160
        )

        plt.close()

        print(
            f"Saved chart to: {CHART_FILE}"
        )

    except Exception as error:

        print(
            "Chart skipped:",
            error
        )


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    if (
        len(sys.argv) != 2
        or sys.argv[1] not in {
            "template",
            "score"
        }
    ):

        sys.exit(
            "Usage: python src/evaluation.py template|score"
        )

    if sys.argv[1] == "template":

        make_template()

    else:

        score()
