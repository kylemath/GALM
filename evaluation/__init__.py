"""
GALM Evaluation Framework

This module provides comprehensive evaluation tools for GALM models:

- metrics.py: Diversity, perplexity, and task-specific metrics
- semantic_novelty.py: Embedding-based novelty measurement
- evaluate_model.py: Main evaluation script
- baseline_comparison.py: Quick baseline vs trained comparison
- sentiment_poc.py: Sentiment generation proof-of-concept
- compare_methods.py: Compare different training methods
"""

from evaluation.metrics import (
    calculate_diversity_metrics,
    calculate_all_metrics,
    distinct_n,
    self_bleu,
    type_token_ratio,
    vocabulary_entropy,
    ngram_novelty,
    SentimentEvaluator,
    TopicAdherenceEvaluator,
)

from evaluation.semantic_novelty import (
    SemanticNoveltyEvaluator,
    compare_semantic_novelty,
)

__all__ = [
    # Diversity metrics
    "calculate_diversity_metrics",
    "calculate_all_metrics",
    "distinct_n",
    "self_bleu",
    "type_token_ratio",
    "vocabulary_entropy",
    "ngram_novelty",
    
    # Task evaluators
    "SentimentEvaluator",
    "TopicAdherenceEvaluator",
    
    # Semantic novelty
    "SemanticNoveltyEvaluator",
    "compare_semantic_novelty",
]

