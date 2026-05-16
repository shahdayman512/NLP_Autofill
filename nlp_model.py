import os
import pickle
import re
from collections import defaultdict, Counter


def simple_tokenize(text) :
    """Simple regex tokenizer — no external downloads needed."""
    return re.findall(r"[a-z]+", text.lower())



#  Core N-gram Model

class NGramAutofill:
    """
    Stores bigram and trigram frequency tables and returns ranked
    next-word predictions given the last 1 or 2 words typed.
    """

    def __init__(self):
        self.bigram_counts:  dict[str, Counter] = defaultdict(Counter)
        self.trigram_counts: dict[tuple, Counter] = defaultdict(Counter)
        self.vocab: set[str] = set()
        self.trained: bool = False

    #  Training 

    def train(self, corpus: list[str]) -> None:
        """
        corpus : list of cleaned sentence strings
        Builds bigram and trigram frequency tables from tokenised corpus.
        """
        for sentence in corpus:
            tokens = simple_tokenize(sentence)
            if len(tokens) < 2:
                continue
            self.vocab.update(tokens)

            # bigrams: (w1) → w2
            for i in range(len(tokens) - 1):
                w1, w2 = tokens[i], tokens[i + 1]
                self.bigram_counts[w1][w2] += 1

            # trigrams: (w1, w2) → w3
            for i in range(len(tokens) - 2):
                w1, w2, w3 = tokens[i], tokens[i + 1], tokens[i + 2]
                self.trigram_counts[(w1, w2)][w3] += 1

        self.trained = True
        print(f"[Model] Trained on {len(corpus)} sentences | "
              f"vocab={len(self.vocab):,} | "
              f"bigram keys={len(self.bigram_counts):,} | "
              f"trigram keys={len(self.trigram_counts):,}")

    #  Prediction 

    def predict(self,
                text: str,
                top_n: int = 6,
                prefix_filter: str = "") -> list[str]:
        """
        Given the user's current input text, return up to `top_n` word suggestions.

        Strategy
        --------
        1. Try trigram using last two words.
        2. Fall back to bigram using last word.
        3. Fall back to most-common unigrams.

        prefix_filter : if the user is mid-word, keep only suggestions
                        that start with that prefix.
        """
        if not self.trained:
            return []

        tokens = simple_tokenize(text)
        candidates: Counter = Counter()

        # Trigram lookup
        if len(tokens) >= 2:
            key = (tokens[-2], tokens[-1])
            candidates = self.trigram_counts.get(key, Counter())

        # Bigram fallback
        if not candidates and tokens:
            candidates = self.bigram_counts.get(tokens[-1], Counter())

        # Unigram fallback
        if not candidates:
            all_words: Counter = Counter()
            for c in self.bigram_counts.values():
                all_words.update(c)
            candidates = all_words

        # Apply prefix filter
        if prefix_filter:
            candidates = Counter({
                w: cnt for w, cnt in candidates.items()
                if w.startswith(prefix_filter.lower())
            })

        return [word for word, _ in candidates.most_common(top_n)]

    def predict_next_words(self, text: str, num_words: int = 5) -> str:
        """
        Auto-complete the sentence by predicting `num_words` more words
        one at a time (greedy decoding).
        """
        result = text.strip()
        for _ in range(num_words):
            preds = self.predict(result, top_n=1)
            if not preds:
                break
            result += " " + preds[0]
        return result

    #  Persistence 

    def save(self, path: str = "model.pkl") -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)
        print(f"[Model] Saved to {path}")

    @staticmethod
    def load(path: str = "model.pkl") -> "NGramAutofill":
        with open(path, "rb") as f:
            model = pickle.load(f)
        print(f"[Model] Loaded from {path}")
        return model


#  Helper: build & cache model

MODEL_PATH = "model.pkl"


def get_or_train_model(corpus: list[str] | None = None) -> NGramAutofill:
    """
    Load saved model if available, otherwise train and save.
    Pass `corpus` only when training for the first time.
    """
    if os.path.exists(MODEL_PATH):
        return NGramAutofill.load(MODEL_PATH)

    if corpus is None:
        raise ValueError("No saved model found. Please provide a corpus to train on.")

    model = NGramAutofill()
    model.train(corpus)
    model.save(MODEL_PATH)
    return model

