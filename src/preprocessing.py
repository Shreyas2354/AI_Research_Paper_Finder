
from data_loader import load_data


def preprocess_data(df):
    # Remove papers without a title or abstract
    df = df.dropna(subset=["title", "abstract"]).copy()

    # Remove extra spaces from title and abstract
    df["title"] = df["title"].astype(str).str.strip()
    df["abstract"] = df["abstract"].astype(str).str.strip()

    # Combine title and abstract into one text column
    df["text"] = df["title"] + ". " + df["abstract"]

    # Remove empty text
    df = df[df["text"].str.len() > 0]

    print("Preprocessing completed!")
    print("Papers after preprocessing:", len(df))

    return df


if __name__ == "__main__":
    papers = load_data()
    processed_papers = preprocess_data(papers)

    print("\nSample processed paper:")
    print(processed_papers["text"].iloc[0])
