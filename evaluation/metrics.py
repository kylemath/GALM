#!/usr/bin/env python3
"""
GALM Evaluation Metrics

This module implements standard metrics for evaluating language model generation quality,
including diversity metrics, perplexity, and task-specific metrics.
"""

import torch
import numpy as np
from collections import Counter
from typing import List, Dict, Optional, Tuple
import math
import logging

logger = logging.getLogger(__name__)

# =============================================================================
# DIVERSITY METRICS
# =============================================================================

def distinct_n(texts: List[str], n: int = 2) -> float:
    """
    Calculate Distinct-n: ratio of unique n-grams to total n-grams.
    Higher values indicate more diverse vocabulary usage.
    
    Args:
        texts: List of generated texts
        n: n-gram size (1 for unigrams, 2 for bigrams, etc.)
    
    Returns:
        Distinct-n score between 0 and 1
    """
    all_ngrams = []
    for text in texts:
        tokens = text.lower().split()
        ngrams = [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]
        all_ngrams.extend(ngrams)
    
    if len(all_ngrams) == 0:
        return 0.0
    
    unique_ngrams = len(set(all_ngrams))
    total_ngrams = len(all_ngrams)
    
    return unique_ngrams / total_ngrams


def self_bleu(texts: List[str], n: int = 4) -> float:
    """
    Calculate Self-BLEU: measures how similar generated texts are to each other.
    Lower values indicate more diverse outputs.
    
    Args:
        texts: List of generated texts
        n: Maximum n-gram size for BLEU
    
    Returns:
        Self-BLEU score (lower = more diverse)
    """
    from collections import Counter
    
    def get_ngrams(text: str, n: int) -> Counter:
        tokens = text.lower().split()
        return Counter([tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)])
    
    def bleu_score(hypothesis: str, references: List[str], max_n: int = 4) -> float:
        """Calculate BLEU-like score for one hypothesis against references."""
        precisions = []
        
        for n in range(1, max_n + 1):
            hyp_ngrams = get_ngrams(hypothesis, n)
            
            # Collect all reference n-grams with max counts
            ref_max_counts = Counter()
            for ref in references:
                ref_ngrams = get_ngrams(ref, n)
                for ngram, count in ref_ngrams.items():
                    ref_max_counts[ngram] = max(ref_max_counts[ngram], count)
            
            # Clipped counts
            clipped_count = sum(min(count, ref_max_counts[ngram]) 
                               for ngram, count in hyp_ngrams.items())
            total_count = sum(hyp_ngrams.values())
            
            if total_count > 0:
                precisions.append(clipped_count / total_count)
            else:
                precisions.append(0)
        
        # Geometric mean of precisions
        if all(p > 0 for p in precisions):
            return math.exp(sum(math.log(p) for p in precisions) / len(precisions))
        return 0.0
    
    if len(texts) < 2:
        return 0.0
    
    # Calculate BLEU for each text against all others
    scores = []
    for i, text in enumerate(texts):
        references = texts[:i] + texts[i+1:]
        score = bleu_score(text, references, n)
        scores.append(score)
    
    return np.mean(scores)


def type_token_ratio(texts: List[str]) -> float:
    """
    Calculate Type-Token Ratio: unique words / total words.
    Higher values indicate richer vocabulary.
    
    Args:
        texts: List of generated texts
    
    Returns:
        TTR score between 0 and 1
    """
    all_tokens = []
    for text in texts:
        all_tokens.extend(text.lower().split())
    
    if len(all_tokens) == 0:
        return 0.0
    
    return len(set(all_tokens)) / len(all_tokens)


def vocabulary_entropy(texts: List[str]) -> float:
    """
    Calculate vocabulary entropy: measure of unpredictability in word choice.
    Higher values indicate more varied word selection.
    
    Args:
        texts: List of generated texts
    
    Returns:
        Entropy value (higher = more diverse)
    """
    all_tokens = []
    for text in texts:
        all_tokens.extend(text.lower().split())
    
    if len(all_tokens) == 0:
        return 0.0
    
    word_counts = Counter(all_tokens)
    total = sum(word_counts.values())
    
    entropy = 0.0
    for count in word_counts.values():
        p = count / total
        if p > 0:
            entropy -= p * math.log2(p)
    
    return entropy


def calculate_diversity_metrics(texts: List[str]) -> Dict[str, float]:
    """
    Calculate all diversity metrics for a set of texts.
    
    Args:
        texts: List of generated texts
    
    Returns:
        Dictionary of metric names to values
    """
    return {
        "distinct_1": distinct_n(texts, n=1),
        "distinct_2": distinct_n(texts, n=2),
        "distinct_3": distinct_n(texts, n=3),
        "self_bleu": self_bleu(texts),
        "type_token_ratio": type_token_ratio(texts),
        "vocabulary_entropy": vocabulary_entropy(texts),
    }


# =============================================================================
# PERPLEXITY METRICS
# =============================================================================

def calculate_perplexity(
    texts: List[str],
    model,
    tokenizer,
    device: torch.device,
    max_length: int = 512
) -> float:
    """
    Calculate perplexity of texts using a language model.
    Lower perplexity = more fluent/expected text.
    
    Args:
        texts: List of texts to evaluate
        model: Language model (HuggingFace)
        tokenizer: Tokenizer for the model
        device: Device to run on
        max_length: Maximum sequence length
    
    Returns:
        Average perplexity across texts
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    
    with torch.no_grad():
        for text in texts:
            encodings = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=max_length
            ).to(device)
            
            input_ids = encodings["input_ids"]
            
            # Get loss
            outputs = model(input_ids, labels=input_ids)
            loss = outputs.loss
            
            # Accumulate
            num_tokens = input_ids.size(1)
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens
    
    avg_loss = total_loss / total_tokens if total_tokens > 0 else float('inf')
    perplexity = math.exp(avg_loss)
    
    return perplexity


# =============================================================================
# TASK-SPECIFIC METRICS (Sentiment Domain)
# =============================================================================

class SentimentEvaluator:
    """
    Evaluator for sentiment generation tasks.
    Uses a pre-trained sentiment classifier to measure task success.
    """
    
    def __init__(self, device: torch.device = None):
        """Initialize sentiment classifier."""
        from transformers import pipeline
        
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Use a lightweight sentiment model
        self.classifier = pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english",
            device=0 if self.device.type == "cuda" else -1
        )
        logger.info("Initialized sentiment classifier")
    
    def score_texts(self, texts: List[str], target_sentiment: str = "POSITIVE") -> Dict[str, float]:
        """
        Score texts for sentiment alignment.
        
        Args:
            texts: List of generated texts
            target_sentiment: Target sentiment ("POSITIVE" or "NEGATIVE")
        
        Returns:
            Dictionary with accuracy and confidence scores
        """
        results = self.classifier(texts)
        
        correct = 0
        confidences = []
        
        for result in results:
            label = result["label"]
            score = result["score"]
            
            if label == target_sentiment:
                correct += 1
                confidences.append(score)
            else:
                confidences.append(1 - score)  # Wrong sentiment, low confidence
        
        return {
            "accuracy": correct / len(texts) if texts else 0.0,
            "mean_confidence": np.mean(confidences) if confidences else 0.0,
            "std_confidence": np.std(confidences) if confidences else 0.0,
        }


class TopicAdherenceEvaluator:
    """
    Evaluator for topic adherence tasks.
    Measures whether generated text stays on the requested topic.
    """
    
    def __init__(self, device: torch.device = None):
        """Initialize topic classifier."""
        from transformers import pipeline
        
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Use zero-shot classification for flexible topic detection
        self.classifier = pipeline(
            "zero-shot-classification",
            model="facebook/bart-large-mnli",
            device=0 if self.device.type == "cuda" else -1
        )
        logger.info("Initialized topic classifier")
    
    def score_texts(self, texts: List[str], target_topic: str) -> Dict[str, float]:
        """
        Score texts for topic adherence.
        
        Args:
            texts: List of generated texts
            target_topic: Target topic to check for
        
        Returns:
            Dictionary with topic scores
        """
        # Define candidate topics including the target
        candidate_topics = [
            target_topic,
            "other",
            "irrelevant",
            "off-topic"
        ]
        
        scores = []
        correct = 0
        
        for text in texts:
            result = self.classifier(text, candidate_topics)
            
            # Get score for target topic
            target_idx = result["labels"].index(target_topic)
            target_score = result["scores"][target_idx]
            scores.append(target_score)
            
            # Check if target is the top prediction
            if result["labels"][0] == target_topic:
                correct += 1
        
        return {
            "accuracy": correct / len(texts) if texts else 0.0,
            "mean_topic_score": np.mean(scores) if scores else 0.0,
            "std_topic_score": np.std(scores) if scores else 0.0,
        }


# =============================================================================
# N-GRAM NOVELTY METRICS
# =============================================================================

def ngram_novelty(
    generated_texts: List[str],
    reference_texts: List[str],
    n: int = 3
) -> Dict[str, float]:
    """
    Calculate what percentage of n-grams in generated text are novel
    (not found in reference/training texts).
    
    Args:
        generated_texts: List of generated texts
        reference_texts: List of reference/training texts
        n: n-gram size
    
    Returns:
        Dictionary with novelty metrics
    """
    def get_ngrams(text: str, n: int) -> set:
        tokens = text.lower().split()
        return set(tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1))
    
    # Collect all reference n-grams
    reference_ngrams = set()
    for text in reference_texts:
        reference_ngrams.update(get_ngrams(text, n))
    
    # Count novel n-grams in generated texts
    total_ngrams = 0
    novel_ngrams = 0
    unique_novel = set()
    
    for text in generated_texts:
        gen_ngrams = get_ngrams(text, n)
        for ngram in gen_ngrams:
            total_ngrams += 1
            if ngram not in reference_ngrams:
                novel_ngrams += 1
                unique_novel.add(ngram)
    
    return {
        f"novel_{n}gram_ratio": novel_ngrams / total_ngrams if total_ngrams > 0 else 0.0,
        f"unique_novel_{n}grams": len(unique_novel),
        f"total_{n}grams": total_ngrams,
    }


# =============================================================================
# AGGREGATE METRICS
# =============================================================================

def calculate_all_metrics(
    generated_texts: List[str],
    reference_texts: Optional[List[str]] = None,
    model=None,
    tokenizer=None,
    device: torch.device = None
) -> Dict[str, float]:
    """
    Calculate all available metrics for generated texts.
    
    Args:
        generated_texts: List of generated texts
        reference_texts: Optional list of reference texts for novelty metrics
        model: Optional language model for perplexity
        tokenizer: Optional tokenizer for perplexity
        device: Device for computation
    
    Returns:
        Dictionary of all metrics
    """
    metrics = {}
    
    # Diversity metrics
    logger.info("Calculating diversity metrics...")
    metrics.update(calculate_diversity_metrics(generated_texts))
    
    # Novelty metrics (if reference texts provided)
    if reference_texts:
        logger.info("Calculating novelty metrics...")
        for n in [2, 3, 4]:
            metrics.update(ngram_novelty(generated_texts, reference_texts, n))
    
    # Perplexity (if model provided)
    if model is not None and tokenizer is not None:
        logger.info("Calculating perplexity...")
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        metrics["perplexity"] = calculate_perplexity(
            generated_texts, model, tokenizer, device
        )
    
    return metrics


if __name__ == "__main__":
    # Test the metrics
    test_texts = [
        "The quick brown fox jumps over the lazy dog.",
        "A beautiful sunset painted the sky with vibrant colors.",
        "Technology continues to reshape our daily lives in unexpected ways.",
        "The ancient tree stood as a silent witness to centuries of history.",
        "Music has the power to evoke emotions and memories."
    ]
    
    print("Testing diversity metrics:")
    metrics = calculate_diversity_metrics(test_texts)
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")
    
    print("\nTesting n-gram novelty:")
    reference = ["The quick brown fox is fast.", "Dogs are lazy animals."]
    novelty = ngram_novelty(test_texts, reference, n=2)
    for name, value in novelty.items():
        print(f"  {name}: {value}")

