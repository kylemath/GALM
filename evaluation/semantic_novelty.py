#!/usr/bin/env python3
"""
GALM Semantic Novelty Metrics

This module implements embedding-based novelty metrics that measure how semantically
novel generated text is compared to training/reference data. This captures the
"new connections between concepts" that simple n-gram metrics miss.
"""

import torch
import numpy as np
from typing import List, Dict, Tuple, Optional, Set
from collections import defaultdict
import logging
from sklearn.metrics.pairwise import cosine_similarity, euclidean_distances
from sklearn.cluster import KMeans

logger = logging.getLogger(__name__)


class SemanticNoveltyEvaluator:
    """
    Evaluates semantic novelty of generated text using sentence embeddings.
    
    Key metrics:
    1. Semantic Distance: How far is generated text from nearest training example
    2. Concept Novelty: New combinations of concepts not seen in training
    3. Semantic Diversity: How spread out are generations in embedding space
    4. Exploration Score: Coverage of semantic space relative to training data
    """
    
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: torch.device = None
    ):
        """
        Initialize the semantic novelty evaluator.
        
        Args:
            model_name: Name of sentence transformer model to use
            device: Device for computation
        """
        from sentence_transformers import SentenceTransformer
        
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        logger.info(f"Loading sentence transformer: {model_name}")
        self.encoder = SentenceTransformer(model_name)
        
        # Move to device
        if self.device.type == "cuda":
            self.encoder = self.encoder.to(self.device)
        
        # Cache for reference embeddings
        self.reference_embeddings = None
        self.reference_texts = None
        
        logger.info("Semantic novelty evaluator initialized")
    
    def set_reference_corpus(self, texts: List[str]):
        """
        Set the reference corpus (e.g., training data) for novelty comparison.
        
        Args:
            texts: List of reference texts
        """
        logger.info(f"Encoding reference corpus of {len(texts)} texts...")
        self.reference_texts = texts
        self.reference_embeddings = self.encoder.encode(
            texts,
            convert_to_numpy=True,
            show_progress_bar=True
        )
        logger.info(f"Reference embeddings shape: {self.reference_embeddings.shape}")
    
    def encode(self, texts: List[str]) -> np.ndarray:
        """Encode texts to embeddings."""
        return self.encoder.encode(texts, convert_to_numpy=True)
    
    def semantic_distance_to_reference(
        self,
        generated_texts: List[str],
        k: int = 1
    ) -> Dict[str, float]:
        """
        Calculate semantic distance from generated texts to nearest reference texts.
        Higher distance = more novel (further from training distribution).
        
        Args:
            generated_texts: List of generated texts
            k: Number of nearest neighbors to consider
        
        Returns:
            Dictionary with distance metrics
        """
        if self.reference_embeddings is None:
            raise ValueError("Reference corpus not set. Call set_reference_corpus first.")
        
        # Encode generated texts
        gen_embeddings = self.encode(generated_texts)
        
        # Calculate pairwise cosine distances (1 - similarity)
        similarities = cosine_similarity(gen_embeddings, self.reference_embeddings)
        
        # Get distance to k nearest neighbors
        # Higher similarity = lower distance, so we want 1 - max_similarity
        top_k_similarities = np.partition(similarities, -k, axis=1)[:, -k:]
        mean_top_k_similarity = np.mean(top_k_similarities, axis=1)
        
        # Convert to distance (novelty score)
        distances = 1 - mean_top_k_similarity
        
        return {
            "mean_semantic_distance": float(np.mean(distances)),
            "std_semantic_distance": float(np.std(distances)),
            "min_semantic_distance": float(np.min(distances)),
            "max_semantic_distance": float(np.max(distances)),
            "median_semantic_distance": float(np.median(distances)),
        }
    
    def semantic_diversity(self, texts: List[str]) -> Dict[str, float]:
        """
        Calculate semantic diversity of a set of texts.
        Measures how spread out the texts are in embedding space.
        
        Args:
            texts: List of texts to evaluate
        
        Returns:
            Dictionary with diversity metrics
        """
        if len(texts) < 2:
            return {
                "semantic_diversity": 0.0,
                "centroid_distance": 0.0,
                "pairwise_distance": 0.0,
            }
        
        embeddings = self.encode(texts)
        
        # Pairwise distances
        pairwise_similarities = cosine_similarity(embeddings)
        # Exclude diagonal (self-similarity)
        mask = ~np.eye(len(texts), dtype=bool)
        pairwise_distances = 1 - pairwise_similarities[mask]
        
        # Distance from centroid
        centroid = np.mean(embeddings, axis=0, keepdims=True)
        centroid_distances = 1 - cosine_similarity(embeddings, centroid).flatten()
        
        return {
            "semantic_diversity": float(np.mean(pairwise_distances)),
            "centroid_distance": float(np.mean(centroid_distances)),
            "pairwise_distance_std": float(np.std(pairwise_distances)),
        }
    
    def exploration_coverage(
        self,
        generated_texts: List[str],
        n_clusters: int = 10
    ) -> Dict[str, float]:
        """
        Measure how well generated texts cover the semantic space.
        Uses clustering to identify regions and measures coverage.
        
        Args:
            generated_texts: List of generated texts
            n_clusters: Number of clusters to use
        
        Returns:
            Dictionary with coverage metrics
        """
        if self.reference_embeddings is None:
            raise ValueError("Reference corpus not set. Call set_reference_corpus first.")
        
        gen_embeddings = self.encode(generated_texts)
        
        # Fit clusters on reference data
        n_clusters = min(n_clusters, len(self.reference_embeddings))
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        ref_clusters = kmeans.fit_predict(self.reference_embeddings)
        
        # Assign generated texts to clusters
        gen_clusters = kmeans.predict(gen_embeddings)
        
        # Count unique clusters covered
        ref_unique_clusters = set(ref_clusters)
        gen_unique_clusters = set(gen_clusters)
        
        coverage = len(gen_unique_clusters) / len(ref_unique_clusters)
        
        # Distance from cluster centers (how well generations represent clusters)
        distances_to_centers = kmeans.transform(gen_embeddings)
        min_distances = np.min(distances_to_centers, axis=1)
        
        return {
            "cluster_coverage": float(coverage),
            "unique_clusters_covered": len(gen_unique_clusters),
            "total_clusters": n_clusters,
            "mean_cluster_distance": float(np.mean(min_distances)),
        }
    
    def concept_pair_novelty(
        self,
        generated_texts: List[str],
        concept_extractor: str = "noun_phrases"
    ) -> Dict[str, float]:
        """
        Measure novelty of concept combinations in generated text.
        Identifies concepts and checks for new pairings not seen in reference.
        
        Args:
            generated_texts: List of generated texts
            concept_extractor: Method for extracting concepts ("noun_phrases" or "entities")
        
        Returns:
            Dictionary with concept novelty metrics
        """
        if self.reference_texts is None:
            raise ValueError("Reference corpus not set. Call set_reference_corpus first.")
        
        import spacy
        try:
            nlp = spacy.load("en_core_web_sm")
        except OSError:
            logger.warning("spaCy model not found. Install with: python -m spacy download en_core_web_sm")
            return {"concept_pair_novelty": 0.0, "error": "spacy model not found"}
        
        def extract_concepts(text: str) -> Set[str]:
            doc = nlp(text)
            if concept_extractor == "noun_phrases":
                return set(chunk.root.lemma_.lower() for chunk in doc.noun_chunks)
            else:  # entities
                return set(ent.text.lower() for ent in doc.ents)
        
        def get_concept_pairs(concepts: Set[str]) -> Set[Tuple[str, str]]:
            pairs = set()
            concepts_list = sorted(list(concepts))
            for i, c1 in enumerate(concepts_list):
                for c2 in concepts_list[i+1:]:
                    pairs.add((c1, c2))
            return pairs
        
        # Extract concept pairs from reference
        reference_pairs = set()
        for text in self.reference_texts:
            concepts = extract_concepts(text)
            reference_pairs.update(get_concept_pairs(concepts))
        
        # Extract concept pairs from generated
        generated_pairs = set()
        for text in generated_texts:
            concepts = extract_concepts(text)
            generated_pairs.update(get_concept_pairs(concepts))
        
        # Calculate novelty
        if len(generated_pairs) == 0:
            return {
                "concept_pair_novelty": 0.0,
                "novel_pairs": 0,
                "total_pairs": 0,
            }
        
        novel_pairs = generated_pairs - reference_pairs
        
        return {
            "concept_pair_novelty": len(novel_pairs) / len(generated_pairs),
            "novel_pairs": len(novel_pairs),
            "total_pairs": len(generated_pairs),
            "reference_pairs": len(reference_pairs),
        }
    
    def calculate_all_novelty_metrics(
        self,
        generated_texts: List[str],
        include_concept_pairs: bool = False
    ) -> Dict[str, float]:
        """
        Calculate all semantic novelty metrics.
        
        Args:
            generated_texts: List of generated texts
            include_concept_pairs: Whether to include concept pair analysis (slower)
        
        Returns:
            Dictionary of all novelty metrics
        """
        metrics = {}
        
        # Semantic distance to reference
        logger.info("Calculating semantic distance to reference...")
        metrics.update(self.semantic_distance_to_reference(generated_texts))
        
        # Semantic diversity
        logger.info("Calculating semantic diversity...")
        metrics.update(self.semantic_diversity(generated_texts))
        
        # Exploration coverage
        logger.info("Calculating exploration coverage...")
        metrics.update(self.exploration_coverage(generated_texts))
        
        # Concept pair novelty (optional, slower)
        if include_concept_pairs:
            logger.info("Calculating concept pair novelty...")
            metrics.update(self.concept_pair_novelty(generated_texts))
        
        return metrics


def compare_semantic_novelty(
    baseline_texts: List[str],
    trained_texts: List[str],
    reference_texts: List[str],
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
) -> Dict[str, Dict[str, float]]:
    """
    Compare semantic novelty between baseline and trained model outputs.
    
    Args:
        baseline_texts: Texts from baseline (untrained) model
        trained_texts: Texts from GALM-trained model
        reference_texts: Reference corpus (training data)
        model_name: Sentence transformer model
    
    Returns:
        Dictionary comparing novelty metrics for both models
    """
    evaluator = SemanticNoveltyEvaluator(model_name=model_name)
    evaluator.set_reference_corpus(reference_texts)
    
    logger.info("Evaluating baseline model...")
    baseline_metrics = evaluator.calculate_all_novelty_metrics(baseline_texts)
    
    logger.info("Evaluating trained model...")
    trained_metrics = evaluator.calculate_all_novelty_metrics(trained_texts)
    
    # Calculate improvement
    improvements = {}
    for key in baseline_metrics:
        if isinstance(baseline_metrics[key], (int, float)):
            baseline_val = baseline_metrics[key]
            trained_val = trained_metrics[key]
            if baseline_val != 0:
                improvements[key] = (trained_val - baseline_val) / abs(baseline_val) * 100
            else:
                improvements[key] = 0.0
    
    return {
        "baseline": baseline_metrics,
        "trained": trained_metrics,
        "improvement_percent": improvements,
    }


if __name__ == "__main__":
    # Test the semantic novelty evaluator
    print("Testing Semantic Novelty Evaluator")
    print("=" * 50)
    
    # Reference corpus
    reference_texts = [
        "The cat sat on the mat.",
        "Dogs are loyal companions.",
        "Birds fly south for winter.",
        "Fish swim in the ocean.",
        "Horses gallop across the field.",
    ]
    
    # Generated texts (some novel, some similar)
    generated_texts = [
        "The dog ran through the park.",  # Similar to reference
        "Quantum mechanics governs atomic behavior.",  # Very novel
        "A cat chased a bird outside.",  # Somewhat similar
        "Artificial intelligence transforms industries.",  # Very novel
        "The horse jumped over the fence.",  # Similar to reference
    ]
    
    # Initialize evaluator
    evaluator = SemanticNoveltyEvaluator()
    evaluator.set_reference_corpus(reference_texts)
    
    # Calculate metrics
    print("\nSemantic Novelty Metrics:")
    print("-" * 30)
    
    metrics = evaluator.calculate_all_novelty_metrics(generated_texts)
    for name, value in metrics.items():
        if isinstance(value, float):
            print(f"  {name}: {value:.4f}")
        else:
            print(f"  {name}: {value}")
    
    print("\nSemantic Diversity (generated only):")
    diversity = evaluator.semantic_diversity(generated_texts)
    for name, value in diversity.items():
        print(f"  {name}: {value:.4f}")

