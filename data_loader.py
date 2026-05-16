import pandas as pd
import re
import os

def load_data(filepath: str = "twcs.csv") -> pd.DataFrame:
    """Load the Twitter customer support CSV file."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found at '{filepath}'.\n"
            "Please download it from:\n"
            "https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter\n"
            "and place 'twcs.csv' in the same folder as this script."
        )
    df = pd.read_csv(filepath, usecols=["text", "inbound"])
    return df


def clean_text(text):
    """
    Clean a single tweet:
    1. Remove @mentions
    2. Remove URLs
    3. Remove special characters / numbers
    4. Lowercase
    5. Strip extra whitespace
    """
    if not isinstance(text, str):
        return ""
    text = re.sub(r"@\w+", "", text)           # remove mentions
    text = re.sub(r"http\S+|www\S+", "", text)  # remove URLs
    text = re.sub(r"[^a-zA-Z\s]", "", text)     # keep only letters
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)            # collapse spaces
    return text


def get_clean_corpus(filepath: str = "twcs.csv",
                     inbound_only: bool = True,
                     max_rows: int = 50_000) -> list[str]:
    """
    Returns a list of cleaned tweet strings ready for N-gram training.

    Parameters
    ----------
    filepath    : path to twcs.csv
    inbound_only: if True, use only customer messages (inbound=True)
    max_rows    : cap on rows to keep training fast
    """
    df = load_data(filepath)

    if inbound_only:
        df = df[df["inbound"] == True]

    df = df.head(max_rows)
    df["clean"] = df["text"].apply(clean_text)
    corpus = df["clean"].dropna().tolist()
    corpus = [s for s in corpus if len(s) > 5]  # drop very short strings
    return corpus


if __name__ == "__main__":
    corpus = get_clean_corpus()
    print(f"Corpus size: {len(corpus)} tweets")
    print("Sample:", corpus[:3])
