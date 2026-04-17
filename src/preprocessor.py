"""
Step 1 - PREPROCESSING MODULE
Cleans and tokenizes raw text for NLP processing.
"""

import re
import string


# ── Built-in English stop-words (no download needed) ─────────────────────────
STOPWORDS = {
    "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you",
    "your", "yours", "yourself", "yourselves", "he", "him", "his", "himself",
    "she", "her", "hers", "herself", "it", "its", "itself", "they", "them",
    "their", "theirs", "themselves", "what", "which", "who", "whom", "this",
    "that", "these", "those", "am", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "having", "do", "does", "did", "doing",
    "a", "an", "the", "and", "but", "if", "or", "because", "as", "until",
    "while", "of", "at", "by", "for", "with", "about", "against", "between",
    "into", "through", "during", "before", "after", "above", "below", "to",
    "from", "up", "down", "in", "out", "on", "off", "over", "under", "again",
    "further", "then", "once", "here", "there", "when", "where", "why", "how",
    "all", "both", "each", "few", "more", "most", "other", "some", "such",
    "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very",
    "s", "t", "can", "will", "just", "don", "should", "now", "d", "ll", "m",
    "o", "re", "ve", "y", "ain", "aren", "couldn", "didn", "doesn", "hadn",
    "hasn", "haven", "isn", "ma", "mightn", "mustn", "needn", "shan",
    "shouldn", "wasn", "weren", "won", "wouldn",
}


class TextPreprocessor:
    """
    Handles all text cleaning and tokenization steps.

    Pipeline:
        raw text → sentence split → word tokenize → clean tokens
    """

    def __init__(self, remove_stopwords: bool = True, lowercase: bool = True):
        self.remove_stopwords = remove_stopwords
        self.lowercase = lowercase

    # ── Public API ────────────────────────────────────────────────────────────

    def get_sentences(self, text: str) -> list[str]:
        """Split text into individual sentences."""
        text = self._normalize_whitespace(text)
        # Handles Mr., Dr., etc. by requiring space + uppercase after period
        sentences = re.split(r'(?<!\w\.\w.)(?<![A-Z][a-z]\.)(?<=\.|\!|\?)\s', text)
        return [s.strip() for s in sentences if s.strip()]

    def tokenize(self, text: str) -> list[str]:
        """Tokenize text into cleaned words."""
        if self.lowercase:
            text = text.lower()
        # Remove punctuation
        text = text.translate(str.maketrans("", "", string.punctuation))
        tokens = text.split()
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in STOPWORDS]
        return tokens

    def clean_text(self, text: str) -> str:
        """Remove special characters and normalize whitespace."""
        text = re.sub(r'\s+', ' ', text)               # collapse whitespace
        text = re.sub(r'[^\w\s\.\!\?]', '', text)      # keep only word chars + sentence enders
        return text.strip()

    def preprocess(self, text: str) -> dict:
        """
        Full preprocessing pipeline.

        Returns
        -------
        dict with keys:
            original_text   : str
            cleaned_text    : str
            sentences       : list[str]
            token_sets      : list[list[str]]  — one token list per sentence
        """
        cleaned = self.clean_text(text)
        sentences = self.get_sentences(cleaned)
        token_sets = [self.tokenize(s) for s in sentences]

        return {
            "original_text": text,
            "cleaned_text":  cleaned,
            "sentences":     sentences,
            "token_sets":    token_sets,
        }

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _normalize_whitespace(text: str) -> str:
        return re.sub(r'\s+', ' ', text).strip()


# ── Quick demo ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    sample = (
        "Natural language processing (NLP) is a subfield of linguistics and AI. "
        "It enables machines to understand human language. "
        "Applications include machine translation, sentiment analysis, and summarization. "
        "Deep learning has greatly advanced NLP in recent years."
    )
    pp = TextPreprocessor()
    result = pp.preprocess(sample)
    print("=== Preprocessor Demo ===")
    print(f"Sentences found : {len(result['sentences'])}")
    for i, (sent, tokens) in enumerate(zip(result["sentences"], result["token_sets"])):
        print(f"\n[{i}] {sent}")
        print(f"     tokens: {tokens}")
