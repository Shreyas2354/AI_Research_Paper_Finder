
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

from preprocessing import preprocess_data
from data_loader import load_data


def generate_embeddings(df):
    print("Loading Sentence Transformer model...")

    model = SentenceTransformer("all-MiniLM-L6-v2")

    texts = df["text"].tolist()

    print("Generating embeddings...")
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True
    )

    # Save embeddings
    project_root = Path(__file__).resolve().parent.parent
    save_path = project_root / "embeddings" / "paper_embeddings.npy"

    np.save(save_path, embeddings)

    print("\nEmbeddings generated successfully!")
    print("Embedding shape:", embeddings.shape)
    print("Saved to:", save_path)

    return embeddings


if __name__ == "__main__":
    papers = load_data()
    processed_papers = preprocess_data(papers)

    generate_embeddings(processed_papers)
