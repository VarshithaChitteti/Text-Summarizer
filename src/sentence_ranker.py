"""
Step 3 - SENTENCE RANKING MODULE
Combines features into a final importance score for each sentence.
Two ranking strategies:
    1. WeightedRanker  — linear combination of feature scores
    2. TextRankRanker  — graph-based ranking (like PageRank)
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class WeightedRanker:
    """
    Ranks sentences using a weighted sum of extracted features.

    Weights (defaults tuned experimentally):
        tfidf        : 0.40
        word_freq    : 0.30
        position     : 0.15
        title_overlap: 0.15
    """

    DEFAULT_WEIGHTS = {
        "tfidf":         0.40,
        "word_freq":     0.30,
        "position":      0.15,
        "title_overlap": 0.15,
    }

    def __init__(self, weights: dict | None = None):
        self.weights = weights or self.DEFAULT_WEIGHTS
        # Normalise so they sum to 1
        total = sum(self.weights.values())
        self.weights = {k: v / total for k, v in self.weights.items()}

    def rank(self, features: dict) -> np.ndarray:
        """
        Compute composite score for each sentence.

        Parameters
        ----------
        features : dict  (output of FeatureExtractor.extract_all)

        Returns
        -------
        np.ndarray of shape (n_sentences,)  — higher = more important
        """
        n = len(next(iter(features.values())))
        scores = np.zeros(n)

        for feat_name, arr in features.items():
            w = self.weights.get(feat_name, 0.0)
            # Min-max normalise each feature array
            mn, mx = arr.min(), arr.max()
            normed = (arr - mn) / (mx - mn + 1e-9)
            scores += w * normed

        return scores


class TextRankRanker:
    """
    Graph-based sentence ranking inspired by Google PageRank.

    Algorithm
    ---------
    1. Represent each sentence as its TF-IDF vector.
    2. Build a similarity graph: edge weight = cosine similarity.
    3. Run the power-iteration PageRank algorithm.
    4. Return the stationary distribution as sentence scores.
    """

    def __init__(self, damping: float = 0.85, max_iter: int = 100, tol: float = 1e-6):
        self.damping  = damping
        self.max_iter = max_iter
        self.tol      = tol

    def rank(self, tfidf_matrix: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        tfidf_matrix : np.ndarray  shape (n_sentences, n_features)

        Returns
        -------
        np.ndarray of shape (n_sentences,)
        """
        n = tfidf_matrix.shape[0]
        if n == 1:
            return np.array([1.0])

        # Similarity graph
        sim = cosine_similarity(tfidf_matrix)
        np.fill_diagonal(sim, 0.0)

        # Row-normalise
        row_sums = sim.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1          # avoid div-by-zero
        sim = sim / row_sums

        # Power iteration
        scores = np.ones(n) / n
        for _ in range(self.max_iter):
            new_scores = (1 - self.damping) / n + self.damping * sim.T @ scores
            if np.linalg.norm(new_scores - scores) < self.tol:
                break
            scores = new_scores

        return scores


# ── Quick demo ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(__file__))
    from preprocessor import TextPreprocessor
    from feature_extractor import FeatureExtractor

    text = (
        "The global economy is experiencing significant shifts due to technological innovation. "
        "Artificial intelligence is automating many jobs previously done by humans. "
        "However, new industries and roles are also being created. "
        "Economists debate whether the net effect on employment will be positive or negative. "
        "Governments are developing policies to manage this transition."
    )

    pp = TextPreprocessor()
    result = pp.preprocess(text)

    fe = FeatureExtractor()
    features = fe.extract_all(result["sentences"], result["token_sets"], title="Economy and AI")

    # Strategy 1 - Weighted
    wr = WeightedRanker()
    w_scores = wr.rank(features)

    # Strategy 2 - TextRank
    tr = TextRankRanker()
    tr_scores = tr.rank(fe.tfidf_matrix)

    print("=== Sentence Ranker Demo ===")
    for i, sent in enumerate(result["sentences"]):
        print(f"\n[{i}] {sent}")
        print(f"     WeightedRank : {w_scores[i]:.4f}")
        print(f"     TextRank     : {tr_scores[i]:.4f}")
