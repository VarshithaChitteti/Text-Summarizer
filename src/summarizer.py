"""
Step 4 - SUMMARIZER MODULE
Orchestrates all components to produce a final extractive summary.
"""

import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from preprocessor     import TextPreprocessor
from feature_extractor import FeatureExtractor
from sentence_ranker  import WeightedRanker, TextRankRanker


class ExtractiveSummarizer:
    """
    End-to-end extractive text summarizer.

    Parameters
    ----------
    method          : "weighted" | "textrank"
    ratio           : float  — fraction of sentences to keep (default 0.3)
    min_sentences   : int    — minimum sentences in summary
    max_sentences   : int    — cap on summary length
    title           : str    — optional document title for title-overlap feature
    """

    METHODS = ("weighted", "textrank")

    def __init__(
        self,
        method: str        = "weighted",
        ratio: float       = 0.3,
        min_sentences: int = 1,
        max_sentences: int = 10,
        title: str         = "",
    ):
        if method not in self.METHODS:
            raise ValueError(f"method must be one of {self.METHODS}")

        self.method         = method
        self.ratio          = ratio
        self.min_sentences  = min_sentences
        self.max_sentences  = max_sentences
        self.title          = title

        self._preprocessor = TextPreprocessor()
        self._extractor    = FeatureExtractor()

    # ── Public API ────────────────────────────────────────────────────────────

    def summarize(self, text: str) -> dict:
        """
        Generate an extractive summary.

        Returns
        -------
        dict with keys:
            summary          : str   — final summary text
            selected_indices : list  — sentence indices chosen
            sentence_scores  : list  — score for every sentence
            sentences        : list  — all sentences in document
            compression_ratio: float — len(summary_words)/len(original_words)
        """
        # 1. Preprocess
        processed = self._preprocessor.preprocess(text)
        sentences  = processed["sentences"]
        token_sets = processed["token_sets"]

        if len(sentences) == 0:
            return self._empty_result()

        # 2. Extract features
        features = self._extractor.extract_all(sentences, token_sets, self.title)

        # 3. Rank sentences
        scores = self._rank(features)

        # 4. Select top-K sentences
        k = self._compute_k(len(sentences))
        top_indices = self._top_k_indices(scores, k)

        # 5. Reconstruct summary preserving original order
        selected = sorted(top_indices)
        summary  = " ".join(sentences[i] for i in selected)

        # 6. Compute compression ratio
        orig_words = len(text.split())
        summ_words = len(summary.split())
        ratio = round(summ_words / max(orig_words, 1), 3)

        return {
            "summary":           summary,
            "selected_indices":  selected,
            "sentence_scores":   scores.tolist(),
            "sentences":         sentences,
            "compression_ratio": ratio,
            "method":            self.method,
            "k":                 k,
        }

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _rank(self, features: dict) -> np.ndarray:
        if self.method == "textrank":
            ranker = TextRankRanker()
            return ranker.rank(self._extractor.tfidf_matrix)
        else:
            ranker = WeightedRanker()
            return ranker.rank(features)

    def _compute_k(self, n: int) -> int:
        k = max(self.min_sentences, round(n * self.ratio))
        return min(k, self.max_sentences, n)

    @staticmethod
    def _top_k_indices(scores: np.ndarray, k: int) -> list[int]:
        return np.argsort(scores)[::-1][:k].tolist()

    @staticmethod
    def _empty_result() -> dict:
        return {
            "summary": "",
            "selected_indices": [],
            "sentence_scores": [],
            "sentences": [],
            "compression_ratio": 0.0,
            "method": "",
            "k": 0,
        }


# ── Quick demo ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    text = """
    Artificial intelligence (AI) is intelligence demonstrated by machines, as opposed to 
    natural intelligence displayed by animals including humans. AI research has been defined 
    as the field of study of intelligent agents, which refers to any system that perceives 
    its environment and takes actions that maximize its chance of achieving its goals.
    
    The term "artificial intelligence" had previously been used to describe machines that 
    mimic and display human cognitive skills associated with the human mind, such as learning 
    and problem-solving. Machine learning is a subset of AI that provides systems the ability 
    to automatically learn and improve from experience without being explicitly programmed. 
    
    Deep learning is part of a broader family of machine learning methods based on artificial 
    neural networks with representation learning. Natural language processing (NLP) is a 
    subfield of linguistics, computer science, and artificial intelligence concerned with the 
    interactions between computers and human language. Text summarization is an NLP task that 
    produces a concise and fluent summary while preserving key information content and overall 
    meaning. Extractive summarization selects sentences directly from the source document.
    """

    print("=== Extractive Summarizer Demo ===\n")
    for method in ("weighted", "textrank"):
        s = ExtractiveSummarizer(method=method, ratio=0.4, title="Artificial Intelligence")
        result = s.summarize(text)
        print(f"Method: {method.upper()}")
        print(f"Summary ({result['k']}/{len(result['sentences'])} sentences, "
              f"compression={result['compression_ratio']}):")
        print(result["summary"])
        print()
