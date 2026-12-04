
import pandas as pd
from pathlib import Path


def load_data():
    # Get the project folder
    project_root = Path(__file__).resolve().parent.parent

    # Locate the CSV dataset
    data_path = project_root / "data" / "research_papers.csv"

    # Load the dataset
    df = pd.read_csv(data_path)

    print("Dataset loaded successfully!")
    print("Number of research papers:", len(df))
    print("Columns:", df.columns.tolist())

    return df


if __name__ == "__main__":
    papers = load_data()

    print("\nFirst 5 research papers:")
    print(papers.head())
