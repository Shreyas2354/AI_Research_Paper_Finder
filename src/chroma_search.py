
import chromadb
from pathlib import Path

from data_loader import load_data
from preprocessing import preprocess_data
from sentence_transformers import SentenceTransformer


def create_chroma_collection(papers, model):
    project_root = Path(__file__).resolve().parent.parent
    db_path = project_root / "chroma_db"

    # Create persistent ChromaDB client
    client = chromadb.PersistentClient(path=str(db_path))

    # Create or get collection
    collection = client.get_or_create_collection(
        name="research_papers"
    )

    # Prepare data
    texts = papers["text"].tolist()
    ids = papers["paper_id"].astype(str).tolist()

    # Generate embeddings
    embeddings = model.encode(
        texts,
        show_progress_bar=True
    ).tolist()

    # Add papers to ChromaDB
    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=[
            {
                "title": str(row["title"]),
                "authors": str(row["authors"]),
                "year": int(row["year"]),
                "category": str(row["category"]),
                "url": str(row["url"])
            }
            for _, row in papers.iterrows()
        ]
    )

    print("ChromaDB collection created successfully!")
    print("Number of papers stored:", collection.count())

    return collection


def search_chroma(query, collection, model, top_k=5):
    query_embedding = model.encode([query]).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k
    )

    return results


if __name__ == "__main__":
    papers = load_data()
    papers = preprocess_data(papers).reset_index(drop=True)

    model = SentenceTransformer("all-MiniLM-L6-v2")

    collection = create_chroma_collection(papers, model)

    query = input("\nEnter your research topic: ")

    results = search_chroma(query, collection, model)

    print("\nTop 5 Relevant Research Papers:\n")

    for i, (document, metadata, distance) in enumerate(
        zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ),
        start=1
    ):
        print(f"{i}. {metadata['title']}")
        print(f"   Year: {metadata['year']}")
        print(f"   Category: {metadata['category']}")
        print(f"   Distance: {distance:.4f}")
        print(f"   URL: {metadata['url']}")
        print()
