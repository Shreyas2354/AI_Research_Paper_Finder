
import faiss
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer

from data_loader import load_data
from preprocessing import preprocess_data


def build_faiss_index(embeddings):
    embeddings = np.asarray(embeddings, dtype="float32")
    faiss.normalize_L2(embeddings)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    return index


def search_papers(query, index, model, papers, top_k=5):
    # Convert the user's query into an embedding
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True
    ).astype("float32")

    # Normalize the query vector
    faiss.normalize_L2(query_embedding)

    # Search for the most similar papers
    scores, indices = index.search(query_embedding, top_k)

    results = []

    for score, idx in zip(scores[0], indices[0]):
        paper = papers.iloc[idx]

        results.append({
            "title": paper["title"],
            "abstract": paper["abstract"],
            "authors": paper["authors"],
            "year": paper["year"],
            "category": paper["category"],
            "url": paper["url"],
            "similarity": float(score)
        })

    return results


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent

    # Load saved embeddings
    embeddings_path = project_root / "embeddings" / "paper_embeddings.npy"
    embeddings = np.load(embeddings_path)

    # Load and preprocess papers
    papers = load_data()
    papers = preprocess_data(papers).reset_index(drop=True)

    # Load model
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # Build FAISS index
    index = build_faiss_index(embeddings)

    # Enter a search query
    query = input("\nEnter your research topic: ")

    results = search_papers(query, index, model, papers)

    print("\nTop 5 Relevant Research Papers:\n")

    for i, paper in enumerate(results, start=1):
        print(f"{i}. {paper['title']}")
        print(f"   Year: {paper['year']}")
        print(f"   Category: {paper['category']}")
        print(f"   Similarity: {paper['similarity']:.4f}")
        print(f"   URL: {paper['url']}")
        print()
