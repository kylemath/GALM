#!/usr/bin/env python3
"""
GALM Sentiment Generation Proof-of-Concept

This module sets up a clearly measurable task:
- Goal: Generate text that is classified as "positive sentiment"
- Metric: Accuracy of pre-trained sentiment classifier
- Why: Demonstrates GALM works on an operationally-defined task before tackling "creativity"

The adversarial setup:
- Creator: Tries to generate positive text
- Judge: Learns to distinguish real positive reviews from generated positive text
- Reward: Based on both fooling the Judge AND achieving positive sentiment
"""

import os
import sys
import argparse
import json
import torch
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple
from tqdm import tqdm
import matplotlib.pyplot as plt

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from datasets import load_dataset

import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class SentimentPOC:
    """
    Proof-of-concept for sentiment generation task.
    """
    
    def __init__(self, device: str = "auto"):
        """Initialize the POC evaluator."""
        
        if device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
        
        logger.info(f"Using device: {self.device}")
        
        # Initialize sentiment classifier
        logger.info("Loading sentiment classifier...")
        self.sentiment_classifier = pipeline(
            "sentiment-analysis",
            model="distilbert-base-uncased-finetuned-sst-2-english",
            device=0 if self.device.type == "cuda" else -1
        )
        
        # Training data
        self.positive_texts = []
        self.negative_texts = []
    
    def load_sentiment_data(self, max_samples: int = 500):
        """
        Load sentiment dataset for training and evaluation.
        Uses IMDB or SST-2 dataset.
        """
        logger.info("Loading sentiment dataset...")
        
        try:
            # Try IMDB first
            dataset = load_dataset("imdb", split="train")
            
            positive = []
            negative = []
            
            for item in dataset:
                text = item["text"][:500]  # Truncate long reviews
                if item["label"] == 1:  # Positive
                    positive.append(text)
                else:  # Negative
                    negative.append(text)
                
                if len(positive) >= max_samples and len(negative) >= max_samples:
                    break
            
            self.positive_texts = positive[:max_samples]
            self.negative_texts = negative[:max_samples]
            
        except Exception as e:
            logger.warning(f"Could not load IMDB dataset: {e}")
            logger.info("Using synthetic sentiment data...")
            
            # Fallback to synthetic data
            self.positive_texts = [
                "This is absolutely wonderful and amazing!",
                "I love this so much, it's fantastic!",
                "What a beautiful day, feeling so happy!",
                "Excellent work, truly impressive and inspiring!",
                "This made my day, so grateful and joyful!",
                "Amazing experience, couldn't be happier!",
                "Brilliant idea, absolutely love it!",
                "Such a pleasure, feeling blessed!",
                "Outstanding performance, truly remarkable!",
                "Wonderful surprise, so delighted!",
            ] * 50
            
            self.negative_texts = [
                "This is terrible and disappointing.",
                "I hate this, it's awful.",
                "What a horrible experience.",
                "Absolutely disgusting and unacceptable.",
                "This ruined my day completely.",
                "Worst thing ever, so frustrated.",
                "Terrible quality, very upset.",
                "Completely useless and waste of time.",
                "So disappointed, expected much better.",
                "Horrible service, never again.",
            ] * 50
        
        logger.info(f"Loaded {len(self.positive_texts)} positive and {len(self.negative_texts)} negative texts")
    
    def evaluate_sentiment(self, texts: List[str], target: str = "POSITIVE") -> Dict[str, float]:
        """
        Evaluate texts for target sentiment.
        
        Args:
            texts: List of texts to evaluate
            target: Target sentiment ("POSITIVE" or "NEGATIVE")
        
        Returns:
            Dictionary with accuracy and confidence metrics
        """
        results = self.sentiment_classifier(texts)
        
        correct = 0
        confidences = []
        
        for result in results:
            is_correct = result["label"] == target
            if is_correct:
                correct += 1
                confidences.append(result["score"])
            else:
                confidences.append(1 - result["score"])
        
        return {
            "accuracy": correct / len(texts) if texts else 0.0,
            "mean_confidence": np.mean(confidences) if confidences else 0.0,
            "std_confidence": np.std(confidences) if confidences else 0.0,
            "correct_count": correct,
            "total_count": len(texts),
        }
    
    def generate_and_evaluate(
        self,
        model_path: str,
        prompts: List[str],
        num_samples: int = 3,
        max_new_tokens: int = 50,
        temperature: float = 0.8,
        target_sentiment: str = "POSITIVE"
    ) -> Dict[str, any]:
        """
        Generate texts and evaluate their sentiment.
        
        Args:
            model_path: Path to model
            prompts: Generation prompts
            num_samples: Samples per prompt
            max_new_tokens: Max tokens to generate
            temperature: Sampling temperature
            target_sentiment: Target sentiment to measure
        
        Returns:
            Dictionary with generations and metrics
        """
        logger.info(f"Loading model: {model_path}")
        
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
                        max_length=64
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
        
        # Cleanup
        del model
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        
        # Evaluate sentiment
        sentiment_metrics = self.evaluate_sentiment(generated_texts, target_sentiment)
        
        return {
            "model": model_path,
            "n_generations": len(generated_texts),
            "target_sentiment": target_sentiment,
            "sentiment_metrics": sentiment_metrics,
            "sample_texts": generated_texts[:10],  # First 10 for inspection
        }
    
    def run_comparison(
        self,
        baseline_model: str = "facebook/opt-125m",
        trained_model: str = None,
        output_dir: str = "results/sentiment_poc"
    ):
        """
        Run full comparison between baseline and trained model.
        
        Args:
            baseline_model: Baseline model path
            trained_model: GALM-trained model path
            output_dir: Output directory
        """
        os.makedirs(output_dir, exist_ok=True)
        
        # Load sentiment data
        self.load_sentiment_data()
        
        # Prompts designed to elicit positive sentiment
        positive_prompts = [
            "I really enjoyed this because ",
            "This made me happy because ",
            "What I love about this is ",
            "The best part was ",
            "I'm so grateful for ",
            "This was amazing because ",
            "I highly recommend this because ",
            "What a wonderful ",
        ]
        
        results = {}
        
        # Evaluate baseline
        logger.info("\n" + "="*50)
        logger.info("Evaluating BASELINE model on positive prompts")
        logger.info("="*50)
        
        results["baseline"] = self.generate_and_evaluate(
            model_path=baseline_model,
            prompts=positive_prompts,
            num_samples=5,
            target_sentiment="POSITIVE"
        )
        
        # Evaluate trained model if provided
        if trained_model:
            logger.info("\n" + "="*50)
            logger.info("Evaluating TRAINED model on positive prompts")
            logger.info("="*50)
            
            results["trained"] = self.generate_and_evaluate(
                model_path=trained_model,
                prompts=positive_prompts,
                num_samples=5,
                target_sentiment="POSITIVE"
            )
        
        # Evaluate on real positive texts (upper bound)
        logger.info("\nEvaluating real positive texts (upper bound)...")
        real_metrics = self.evaluate_sentiment(
            self.positive_texts[:100],
            target_sentiment="POSITIVE"
        )
        results["real_positive_upper_bound"] = {
            "sentiment_metrics": real_metrics,
        }
        
        # Save results
        self._save_results(results, output_dir)
        
        # Print summary
        self._print_summary(results)
        
        return results
    
    def _save_results(self, results: Dict, output_dir: str):
        """Save results to files."""
        
        # Save JSON
        json_path = os.path.join(output_dir, "sentiment_poc_results.json")
        with open(json_path, "w") as f:
            json.dump(results, f, indent=2, default=str)
        logger.info(f"Saved results to {json_path}")
        
        # Create comparison plot
        model_names = []
        accuracies = []
        confidences = []
        
        for name in ["baseline", "trained", "real_positive_upper_bound"]:
            if name in results:
                model_names.append(name)
                metrics = results[name]["sentiment_metrics"]
                accuracies.append(metrics["accuracy"])
                confidences.append(metrics["mean_confidence"])
        
        if len(model_names) > 0:
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))
            
            # Accuracy plot
            colors = ['steelblue', 'coral', 'green'][:len(model_names)]
            axes[0].bar(model_names, accuracies, color=colors)
            axes[0].set_title("Sentiment Accuracy (Higher = Better)")
            axes[0].set_ylabel("Accuracy")
            axes[0].set_ylim(0, 1)
            for i, v in enumerate(accuracies):
                axes[0].text(i, v + 0.02, f'{v:.2%}', ha='center')
            
            # Confidence plot
            axes[1].bar(model_names, confidences, color=colors)
            axes[1].set_title("Mean Confidence (Higher = Better)")
            axes[1].set_ylabel("Confidence")
            axes[1].set_ylim(0, 1)
            for i, v in enumerate(confidences):
                axes[1].text(i, v + 0.02, f'{v:.3f}', ha='center')
            
            plt.suptitle("Sentiment Generation Proof-of-Concept Results", fontsize=14)
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "sentiment_poc_comparison.png"), dpi=150)
            plt.close()
            
            logger.info(f"Saved plot to {output_dir}/sentiment_poc_comparison.png")
    
    def _print_summary(self, results: Dict):
        """Print summary of results."""
        print("\n" + "="*60)
        print("SENTIMENT PROOF-OF-CONCEPT RESULTS")
        print("="*60)
        print("\nTask: Generate text classified as POSITIVE sentiment")
        print("Metric: Accuracy of pre-trained sentiment classifier")
        print("-"*60)
        
        for name in ["baseline", "trained", "real_positive_upper_bound"]:
            if name not in results:
                continue
            
            metrics = results[name]["sentiment_metrics"]
            
            print(f"\n{name.upper().replace('_', ' ')}")
            print(f"  Accuracy: {metrics['accuracy']:.2%}")
            print(f"  Confidence: {metrics['mean_confidence']:.3f} ± {metrics['std_confidence']:.3f}")
            print(f"  Correct: {metrics['correct_count']}/{metrics['total_count']}")
            
            if "sample_texts" in results[name]:
                print(f"\n  Sample generations:")
                for i, text in enumerate(results[name]["sample_texts"][:3]):
                    print(f"    {i+1}. {text[:100]}...")
        
        print("\n" + "="*60)
        
        # Calculate improvement if both exist
        if "baseline" in results and "trained" in results:
            baseline_acc = results["baseline"]["sentiment_metrics"]["accuracy"]
            trained_acc = results["trained"]["sentiment_metrics"]["accuracy"]
            improvement = trained_acc - baseline_acc
            
            print(f"\nIMPROVEMENT: {improvement:+.2%}")
            if improvement > 0:
                print("✓ GALM training improved sentiment accuracy!")
            elif improvement < 0:
                print("✗ GALM training decreased sentiment accuracy")
            else:
                print("— No change in sentiment accuracy")
        
        print("="*60 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Sentiment Generation Proof-of-Concept")
    
    parser.add_argument("--baseline", type=str, default="facebook/opt-125m",
                       help="Baseline model")
    parser.add_argument("--trained", type=str,
                       help="GALM-trained model checkpoint")
    parser.add_argument("--output_dir", type=str, default="results/sentiment_poc",
                       help="Output directory")
    
    args = parser.parse_args()
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, f"poc_{timestamp}")
    
    poc = SentimentPOC()
    poc.run_comparison(
        baseline_model=args.baseline,
        trained_model=args.trained,
        output_dir=output_dir
    )


if __name__ == "__main__":
    main()

