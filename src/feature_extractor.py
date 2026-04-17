"""
Step 2 - FEATURE EXTRACTION MODULE
Extracts TF-IDF vectors and word-frequency features from preprocessed text.
"""

import math
import re
import string
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np


class FeatureExtractor:
    """
    Extracts NLP features used to rank sentences.

    Features
    --------
    1. TF-IDF vectors  — via scikit-learn TfidfVectorizer
    2. Word frequency  — raw normalized word counts
    3. Sentence length — word count (log-normalised)
    4. Title overlap   — proportion of title keywords in sentence
    5. Position score  — earlier sentences score slightly higher
    """

    def __init__(self):
        self.tfidf_vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),   # unigrams + bigrams
            min_df=1,
            max_features=5000,
        )
        self.tfidf_matrix  = None
        self.sentences_    = []

    # ── Public API ────────────────────────────────────────────────────────────

    def fit_transform(self, sentences: list[str]) -> np.ndarray:
        """
        Fit TF-IDF on the sentences and return the matrix.

        Parameters
        ----------
        sentences : list of raw sentence strings

        Returns
        -------
        np.ndarray  shape (n_sentences, n_features)
        """
        self.sentences_ = sentences
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(sentences).toarray()
        return self.tfidf_matrix

    def sentence_tfidf_scores(self) -> np.ndarray:
        """Mean TF-IDF score per sentence (sum across term axis)."""
        if self.tfidf_matrix is None:
            raise RuntimeError("Call fit_transform() first.")
        return self.tfidf_matrix.sum(axis=1)

    def word_frequency_scores(self, token_sets: list[list[str]]) -> np.ndarray:
        """
        Score each sentence by the sum of its tokens' relative frequencies.
        """
        # Build global frequency table
        all_tokens: list[str] = [t for ts in token_sets for t in ts]
        freq = Counter(all_tokens)
        max_freq = max(freq.values()) if freq else 1

        scores = []
        for tokens in token_sets:
            if not tokens:
                scores.append(0.0)
                continue
            score = sum(freq[t] / max_freq for t in tokens) / len(tokens)
            scores.append(score)

        return np.array(scores)

    def position_scores(self, n: int) -> np.ndarray:
        """
        Give higher weight to sentences at the beginning and end of the document.
        Score: 1 for position 0, decaying, small bump at the end.
        """
        scores = []
        for i in range(n):
            if i == 0:
                scores.append(1.0)
            elif i == n - 1:
                scores.append(0.7)
            else:
                scores.append(1.0 / (i + 1))
        arr = np.array(scores, dtype=float)
        return arr / arr.max()

    def title_overlap_scores(
        self, sentences: list[str], title: str
    ) -> np.ndarray:
        """
        Score based on how many title keywords appear in each sentence.
        """
        title_tokens = set(re.sub(r'[^\w\s]', '', title.lower()).split())
        scores = []
        for sent in sentences:
            sent_tokens = set(re.sub(r'[^\w\s]', '', sent.lower()).split())
            overlap = len(title_tokens & sent_tokens)
            scores.append(overlap / max(len(title_tokens), 1))
        return np.array(scores)

    def extract_all(
        self,
        sentences: list[str],
        token_sets: list[list[str]],
        title: str = "",
    ) -> dict:
        """
        Run all feature extractors and return a dict of score arrays.

        Returns
        -------
        dict with keys: tfidf, word_freq, position, title_overlap
        """
        tfidf_matrix = self.fit_transform(sentences)
        return {
            "tfidf":        self.sentence_tfidf_scores(),
            "word_freq":    self.word_frequency_scores(token_sets),
            "position":     self.position_scores(len(sentences)),
            "title_overlap": self.title_overlap_scores(sentences, title),
        }


# ── Quick demo ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from preprocessor import TextPreprocessor

    text = (
        "Artificial intelligence is transforming many industries. "
        "Machine learning allows computers to learn from data. "
        "Deep neural networks achieve state-of-the-art performance on many tasks. "
        "NLP enables machines to understand and generate human language. "
        "Text summarization is an important NLP application."
    )
    pp = TextPreprocessor()
    result = pp.preprocess(text)

    fe = FeatureExtractor()
    features = fe.extract_all(result["sentences"], result["token_sets"], title="AI and NLP")

    print("=== Feature Extractor Demo ===")
    for i, sent in enumerate(result["sentences"]):
        print(f"\n[{i}] {sent[:60]}...")
        for feat, arr in features.items():
            print(f"     {feat:15s}: {arr[i]:.4f}")
