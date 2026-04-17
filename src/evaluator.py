"""
Step 5 - EVALUATOR MODULE
Computes ROUGE scores to measure summary quality against reference summaries.

ROUGE Metrics:
    ROUGE-1  : Unigram overlap
    ROUGE-2  : Bigram overlap
    ROUGE-L  : Longest Common Subsequence
"""

from rouge_score import rouge_scorer


class SummaryEvaluator:
    """
    Evaluates generated summaries using ROUGE metrics.

    Parameters
    ----------
    metrics : list of ROUGE metric names (default: ROUGE-1, ROUGE-2, ROUGE-L)
    """

    def __init__(self, metrics: list[str] | None = None):
        self.metrics = metrics or ["rouge1", "rouge2", "rougeL"]
        self._scorer = rouge_scorer.RougeScorer(self.metrics, use_stemmer=True)

    def evaluate(self, generated: str, reference: str) -> dict:
        """
        Compare generated summary against a reference summary.

        Parameters
        ----------
        generated  : str — machine-generated summary
        reference  : str — human-written gold reference

        Returns
        -------
        dict  {metric_name: {precision, recall, f1}}
        """
        raw = self._scorer.score(reference, generated)
        results = {}
        for metric, score in raw.items():
            results[metric] = {
                "precision": round(score.precision, 4),
                "recall":    round(score.recall,    4),
                "f1":        round(score.fmeasure,  4),
            }
        return results

    def evaluate_batch(
        self,
        generated_list: list[str],
        reference_list: list[str],
    ) -> dict:
        """
        Average ROUGE scores over multiple (generated, reference) pairs.
        """
        assert len(generated_list) == len(reference_list), "Lists must be same length"

        totals: dict[str, dict[str, float]] = {
            m: {"precision": 0.0, "recall": 0.0, "f1": 0.0} for m in self.metrics
        }
        n = len(generated_list)
        for gen, ref in zip(generated_list, reference_list):
            single = self.evaluate(gen, ref)
            for metric, vals in single.items():
                for k, v in vals.items():
                    totals[metric][k] += v

        return {
            metric: {k: round(v / n, 4) for k, v in vals.items()}
            for metric, vals in totals.items()
        }

    @staticmethod
    def format_scores(scores: dict) -> str:
        """Pretty-print ROUGE scores."""
        lines = ["ROUGE Evaluation Results", "=" * 40]
        for metric, vals in scores.items():
            lines.append(
                f"{metric.upper():10s}  P={vals['precision']:.4f}  "
                f"R={vals['recall']:.4f}  F1={vals['f1']:.4f}"
            )
        return "\n".join(lines)


# ── Quick demo ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    generated = (
        "Machine learning is a subset of AI. "
        "Deep learning uses neural networks. "
        "NLP enables computers to understand human language."
    )
    reference = (
        "Artificial intelligence includes machine learning and deep learning. "
        "Neural networks power many AI applications. "
        "Natural language processing lets machines work with text."
    )

    ev = SummaryEvaluator()
    scores = ev.evaluate(generated, reference)
    print(SummaryEvaluator.format_scores(scores))
