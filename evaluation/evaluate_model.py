#!/usr/bin/env python3
"""
GALM Model Evaluation

Main script for evaluating GALM models. Supports:
1. Baseline comparison (untrained vs trained)
2. Diversity metrics
3. Semantic novelty metrics
4. Task-specific metrics (sentiment, topic)
5. Perplexity measurement
"""

import os
import sys
import argparse
import json
import torch
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional, Any
from tqdm import tqdm
import matplotlib.pyplot as plt
import pandas as pd

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from transformers import AutoModelForCausalLM, AutoTokenizer

# Import our evaluation modules
from evaluation.metrics import (
    calculate_diversity_metrics,
    calculate_all_metrics,
    ngram_novelty,
    SentimentEvaluator,
    TopicAdherenceEvaluator,
)
from evaluation.semantic_novelty import SemanticNoveltyEvaluator

import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("evaluation.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class GALMEvaluator:
    """
    Comprehensive evaluator for GALM models.
    """
    
    def __init__(
        self,
        device: torch.device = None,
        enable_semantic: bool = True,
        enable_sentiment: bool = False,
        enable_topic: bool = False,
    ):
        """
        Initialize the evaluator.
        
        Args:
            device: Device for computation
            enable_semantic: Enable semantic novelty metrics
            enable_sentiment: Enable sentiment evaluation
            enable_topic: Enable topic adherence evaluation
        """
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() 
            else "mps" if torch.backends.mps.is_available() 
            else "cpu"
        )
        logger.info(f"Using device: {self.device}")
        
        # Initialize sub-evaluators
        self.semantic_evaluator = None
        self.sentiment_evaluator = None
        self.topic_evaluator = None
        
        if enable_semantic:
            logger.info("Initializing semantic novelty evaluator...")
            self.semantic_evaluator = SemanticNoveltyEvaluator(device=self.device)
        
        if enable_sentiment:
            logger.info("Initializing sentiment evaluator...")
            self.sentiment_evaluator = SentimentEvaluator(device=self.device)
        
        if enable_topic:
            logger.info("Initializing topic evaluator...")
            self.topic_evaluator = TopicAdherenceEvaluator(device=self.device)
        
        # Reference corpus for novelty
        self.reference_texts = None
    
    def set_reference_corpus(self, texts: List[str]):
        """Set reference corpus for novelty metrics."""
        self.reference_texts = texts
        if self.semantic_evaluator:
            self.semantic_evaluator.set_reference_corpus(texts)
        logger.info(f"Reference corpus set with {len(texts)} texts")
    
    def generate_from_model(
        self,
        model_path: str,
        prompts: List[str],
        num_samples: int = 3,
        max_new_tokens: int = 50,
        temperature: float = 0.8,
    ) -> List[str]:
        """
        Generate texts from a model.
        
        Args:
            model_path: Path to model or HuggingFace model name
            prompts: List of prompts
            num_samples: Samples per prompt
            max_new_tokens: Max tokens to generate
            temperature: Sampling temperature
        
        Returns:
            List of generated texts
        """
        logger.info(f"Loading model from {model_path}")
        
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(model_path)
        model.to(self.device)
        model.eval()
        
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        generated_texts = []
        
        with torch.no_grad():
            for prompt in tqdm(prompts, desc="Generating"):
                for _ in range(num_samples):
                    inputs = tokenizer(
                        prompt,
                        return_tensors="pt",
                        truncation=True,
                        max_length=128
                    ).to(self.device)
                    
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        do_sample=True,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                    
                    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
                    generated_texts.append(text)
        
        # Clean up
        del model
        torch.cuda.empty_cache() if self.device.type == "cuda" else None
        
        return generated_texts
    
    def evaluate_texts(
        self,
        texts: List[str],
        task_target: Optional[str] = None,
        include_concept_pairs: bool = False,
    ) -> Dict[str, Any]:
        """
        Evaluate a set of generated texts.
        
        Args:
            texts: List of texts to evaluate
            task_target: Target for task-specific evaluation (e.g., "POSITIVE" for sentiment)
            include_concept_pairs: Include concept pair novelty (slower)
        
        Returns:
            Dictionary of evaluation metrics
        """
        results = {"n_samples": len(texts)}
        
        # Diversity metrics
        logger.info("Calculating diversity metrics...")
        results["diversity"] = calculate_diversity_metrics(texts)
        
        # N-gram novelty (if reference set)
        if self.reference_texts:
            logger.info("Calculating n-gram novelty...")
            results["ngram_novelty"] = {}
            for n in [2, 3, 4]:
                novelty = ngram_novelty(texts, self.reference_texts, n)
                results["ngram_novelty"].update(novelty)
        
        # Semantic novelty
        if self.semantic_evaluator and self.reference_texts:
            logger.info("Calculating semantic novelty...")
            results["semantic_novelty"] = self.semantic_evaluator.calculate_all_novelty_metrics(
                texts, include_concept_pairs=include_concept_pairs
            )
        
        # Sentiment evaluation
        if self.sentiment_evaluator and task_target:
            logger.info("Calculating sentiment metrics...")
            results["sentiment"] = self.sentiment_evaluator.score_texts(
                texts, target_sentiment=task_target
            )
        
        # Topic evaluation
        if self.topic_evaluator and task_target:
            logger.info("Calculating topic metrics...")
            results["topic"] = self.topic_evaluator.score_texts(
                texts, target_topic=task_target
            )
        
        return results
    
    def compare_models(
        self,
        model_paths: Dict[str, str],
        prompts: List[str],
        num_samples: int = 5,
        max_new_tokens: int = 50,
        temperature: float = 0.8,
        task_target: Optional[str] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """
        Compare multiple models on the same prompts.
        
        Args:
            model_paths: Dictionary mapping model names to paths
            prompts: List of prompts
            num_samples: Samples per prompt
            max_new_tokens: Max tokens to generate
            temperature: Sampling temperature
            task_target: Target for task-specific evaluation
        
        Returns:
            Dictionary mapping model names to evaluation results
        """
        all_results = {}
        all_generations = {}
        
        for model_name, model_path in model_paths.items():
            logger.info(f"\n{'='*50}")
            logger.info(f"Evaluating: {model_name}")
            logger.info(f"{'='*50}")
            
            # Generate texts
            texts = self.generate_from_model(
                model_path=model_path,
                prompts=prompts,
                num_samples=num_samples,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
            )
            all_generations[model_name] = texts
            
            # Evaluate
            results = self.evaluate_texts(texts, task_target=task_target)
            all_results[model_name] = results
        
        # Add comparison statistics
        all_results["_comparison"] = self._compute_comparison(all_results)
        all_results["_generations"] = all_generations
        
        return all_results
    
    def _compute_comparison(self, results: Dict[str, Dict]) -> Dict[str, Any]:
        """Compute comparison statistics between models."""
        comparison = {}
        
        model_names = [k for k in results.keys() if not k.startswith("_")]
        if len(model_names) < 2:
            return comparison
        
        # Extract key metrics for comparison
        metrics_to_compare = [
            ("diversity", "distinct_2"),
            ("diversity", "self_bleu"),
            ("diversity", "vocabulary_entropy"),
        ]
        
        if "semantic_novelty" in results.get(model_names[0], {}):
            metrics_to_compare.extend([
                ("semantic_novelty", "mean_semantic_distance"),
                ("semantic_novelty", "semantic_diversity"),
            ])
        
        for category, metric in metrics_to_compare:
            values = {}
            for model in model_names:
                if category in results.get(model, {}) and metric in results[model][category]:
                    values[model] = results[model][category][metric]
            
            if values:
                comparison[f"{category}.{metric}"] = values
        
        return comparison


def create_evaluation_report(
    results: Dict[str, Any],
    output_dir: str,
    title: str = "GALM Evaluation Report"
):
    """
    Create a comprehensive evaluation report.
    
    Args:
        results: Evaluation results from compare_models
        output_dir: Directory to save report
        title: Report title
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Save raw results as JSON
    json_path = os.path.join(output_dir, "results.json")
    
    # Convert numpy types for JSON serialization
    def convert_numpy(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, dict):
            return {k: convert_numpy(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy(i) for i in obj]
        return obj
    
    with open(json_path, "w") as f:
        json.dump(convert_numpy(results), f, indent=2)
    logger.info(f"Saved results to {json_path}")
    
    # Create comparison plots
    model_names = [k for k in results.keys() if not k.startswith("_")]
    
    if len(model_names) >= 1:
        # Diversity comparison
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle(title, fontsize=14)
        
        # Plot diversity metrics
        diversity_metrics = ["distinct_1", "distinct_2", "type_token_ratio", "vocabulary_entropy"]
        for ax, metric in zip(axes.flatten(), diversity_metrics):
            values = []
            for model in model_names:
                if "diversity" in results.get(model, {}):
                    values.append(results[model]["diversity"].get(metric, 0))
                else:
                    values.append(0)
            
            ax.bar(model_names, values)
            ax.set_title(metric.replace("_", " ").title())
            ax.set_ylabel("Score")
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "diversity_comparison.png"), dpi=150)
        plt.close()
        
        # Semantic novelty comparison (if available)
        if "semantic_novelty" in results.get(model_names[0], {}):
            fig, axes = plt.subplots(1, 3, figsize=(14, 5))
            fig.suptitle("Semantic Novelty Comparison", fontsize=14)
            
            sem_metrics = ["mean_semantic_distance", "semantic_diversity", "cluster_coverage"]
            for ax, metric in zip(axes, sem_metrics):
                values = []
                for model in model_names:
                    if "semantic_novelty" in results.get(model, {}):
                        values.append(results[model]["semantic_novelty"].get(metric, 0))
                    else:
                        values.append(0)
                
                ax.bar(model_names, values)
                ax.set_title(metric.replace("_", " ").title())
                ax.set_ylabel("Score")
                plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
            
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "semantic_novelty_comparison.png"), dpi=150)
            plt.close()
    
    # Create markdown report
    report_path = os.path.join(output_dir, "report.md")
    with open(report_path, "w") as f:
        f.write(f"# {title}\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        for model_name in model_names:
            f.write(f"## {model_name}\n\n")
            
            model_results = results.get(model_name, {})
            
            # Diversity
            if "diversity" in model_results:
                f.write("### Diversity Metrics\n\n")
                f.write("| Metric | Value |\n")
                f.write("|--------|-------|\n")
                for k, v in model_results["diversity"].items():
                    f.write(f"| {k} | {v:.4f} |\n")
                f.write("\n")
            
            # Semantic novelty
            if "semantic_novelty" in model_results:
                f.write("### Semantic Novelty Metrics\n\n")
                f.write("| Metric | Value |\n")
                f.write("|--------|-------|\n")
                for k, v in model_results["semantic_novelty"].items():
                    if isinstance(v, float):
                        f.write(f"| {k} | {v:.4f} |\n")
                    else:
                        f.write(f"| {k} | {v} |\n")
                f.write("\n")
        
        # Sample generations
        if "_generations" in results:
            f.write("## Sample Generations\n\n")
            for model_name, texts in results["_generations"].items():
                f.write(f"### {model_name}\n\n")
                for i, text in enumerate(texts[:5]):  # First 5 samples
                    f.write(f"**Sample {i+1}:**\n```\n{text}\n```\n\n")
    
    logger.info(f"Saved report to {report_path}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate GALM models")
    
    # Model paths
    parser.add_argument("--baseline", type=str, default="facebook/opt-125m",
                       help="Baseline model path")
    parser.add_argument("--trained", type=str,
                       help="Trained model path (checkpoint)")
    parser.add_argument("--finetuned", type=str,
                       help="Standard fine-tuned model path (for comparison)")
    
    # Generation settings
    parser.add_argument("--num_samples", type=int, default=5,
                       help="Number of samples per prompt")
    parser.add_argument("--max_tokens", type=int, default=50,
                       help="Max new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8,
                       help="Sampling temperature")
    
    # Evaluation settings
    parser.add_argument("--enable_semantic", action="store_true", default=True,
                       help="Enable semantic novelty evaluation")
    parser.add_argument("--enable_sentiment", action="store_true",
                       help="Enable sentiment evaluation")
    parser.add_argument("--task_target", type=str,
                       help="Target for task-specific evaluation (e.g., POSITIVE)")
    
    # Reference corpus
    parser.add_argument("--reference_file", type=str,
                       help="File with reference texts (one per line)")
    
    # Output
    parser.add_argument("--output_dir", type=str, default="results/evaluation",
                       help="Output directory")
    
    args = parser.parse_args()
    
    # Set up prompts
    prompts = [
        "Write a creative sentence: ",
        "Express a thought about nature: ",
        "Describe an emotion: ",
        "Create a metaphor: ",
        "Write a wise saying: ",
    ]
    
    # Initialize evaluator
    evaluator = GALMEvaluator(
        enable_semantic=args.enable_semantic,
        enable_sentiment=args.enable_sentiment,
    )
    
    # Load reference corpus if provided
    if args.reference_file and os.path.exists(args.reference_file):
        with open(args.reference_file, "r") as f:
            reference_texts = [line.strip() for line in f if line.strip()]
        evaluator.set_reference_corpus(reference_texts)
    else:
        # Use prompts as minimal reference
        evaluator.set_reference_corpus(prompts * 10)
    
    # Collect models to compare
    models = {"baseline": args.baseline}
    if args.trained:
        models["trained"] = args.trained
    if args.finetuned:
        models["finetuned"] = args.finetuned
    
    # Run evaluation
    results = evaluator.compare_models(
        model_paths=models,
        prompts=prompts,
        num_samples=args.num_samples,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        task_target=args.task_target,
    )
    
    # Create report
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, f"eval_{timestamp}")
    create_evaluation_report(results, output_dir)
    
    logger.info(f"\nEvaluation complete! Results saved to {output_dir}")


if __name__ == "__main__":
    main()

