#!/usr/bin/env python3
"""
GALM Baseline Comparison

Quick script to compare:
1. Baseline (untrained OPT-125M)
2. GALM-trained model
3. (Optional) Standard fine-tuned model

This provides evidence that GALM training actually changes model behavior.
"""

import os
import sys
import argparse
import json
import torch
from pathlib import Path
from datetime import datetime
from typing import List, Dict
import matplotlib.pyplot as plt
import numpy as np

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from transformers import AutoModelForCausalLM, AutoTokenizer

# Import our metrics
from evaluation.metrics import calculate_diversity_metrics, ngram_novelty
from evaluation.semantic_novelty import SemanticNoveltyEvaluator

import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def generate_texts(
    model_name_or_path: str,
    prompts: List[str],
    num_samples: int = 5,
    max_new_tokens: int = 50,
    temperature: float = 0.8,
    device: str = "auto"
) -> List[str]:
    """Generate texts from a model."""
    
    # Determine device
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    
    logger.info(f"Loading model: {model_name_or_path} on {device}")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    model = AutoModelForCausalLM.from_pretrained(model_name_or_path)
    model.to(device)
    model.eval()
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    generated = []
    
    with torch.no_grad():
        for prompt in prompts:
            for _ in range(num_samples):
                inputs = tokenizer(
                    prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=64
                ).to(device)
                
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=True,
                    pad_token_id=tokenizer.pad_token_id,
                    top_p=0.9,
                )
                
                text = tokenizer.decode(outputs[0], skip_special_tokens=True)
                generated.append(text)
    
    # Cleanup
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    
    return generated


def quick_compare(
    baseline_model: str = "facebook/opt-125m",
    trained_model: str = None,
    output_dir: str = "results/baseline_comparison"
):
    """
    Quick comparison between baseline and trained model.
    
    Args:
        baseline_model: Path to baseline model
        trained_model: Path to GALM-trained model (optional)
        output_dir: Output directory
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Test prompts
    prompts = [
        "Write a creative sentence: ",
        "Express a thought about life: ",
        "Describe a beautiful scene: ",
        "Create a metaphor about time: ",
        "Write a wise saying: ",
        "Compose a poetic line: ",
        "Express an emotion: ",
        "Describe a dream: ",
    ]
    
    results = {}
    all_texts = {}
    
    # Generate from baseline
    logger.info("\n" + "="*50)
    logger.info("Generating from BASELINE model")
    logger.info("="*50)
    
    baseline_texts = generate_texts(
        baseline_model,
        prompts,
        num_samples=3,
        max_new_tokens=40,
        temperature=0.8
    )
    all_texts["baseline"] = baseline_texts
    
    logger.info(f"Generated {len(baseline_texts)} texts from baseline")
    
    # Evaluate baseline
    baseline_metrics = calculate_diversity_metrics(baseline_texts)
    results["baseline"] = {
        "model": baseline_model,
        "n_texts": len(baseline_texts),
        "diversity": baseline_metrics,
    }
    
    # Generate from trained model if provided
    if trained_model:
        logger.info("\n" + "="*50)
        logger.info("Generating from TRAINED model")
        logger.info("="*50)
        
        trained_texts = generate_texts(
            trained_model,
            prompts,
            num_samples=3,
            max_new_tokens=40,
            temperature=0.8
        )
        all_texts["trained"] = trained_texts
        
        logger.info(f"Generated {len(trained_texts)} texts from trained model")
        
        # Evaluate trained
        trained_metrics = calculate_diversity_metrics(trained_texts)
        results["trained"] = {
            "model": trained_model,
            "n_texts": len(trained_texts),
            "diversity": trained_metrics,
        }
        
        # Calculate novelty of trained vs baseline
        novelty_2gram = ngram_novelty(trained_texts, baseline_texts, n=2)
        novelty_3gram = ngram_novelty(trained_texts, baseline_texts, n=3)
        
        results["trained"]["novelty_vs_baseline"] = {
            **novelty_2gram,
            **novelty_3gram,
        }
    
    # Semantic comparison if we have both
    if trained_model:
        try:
            logger.info("\nCalculating semantic novelty...")
            sem_eval = SemanticNoveltyEvaluator()
            sem_eval.set_reference_corpus(baseline_texts)
            
            trained_semantic = sem_eval.calculate_all_novelty_metrics(trained_texts)
            results["trained"]["semantic_novelty"] = trained_semantic
            
            baseline_semantic = sem_eval.semantic_diversity(baseline_texts)
            results["baseline"]["semantic_diversity"] = baseline_semantic
            
        except Exception as e:
            logger.warning(f"Could not calculate semantic metrics: {e}")
    
    # Save results
    results_path = os.path.join(output_dir, "comparison_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved results to {results_path}")
    
    # Save sample texts
    samples_path = os.path.join(output_dir, "sample_texts.json")
    with open(samples_path, "w") as f:
        json.dump(all_texts, f, indent=2)
    
    # Create comparison plot
    create_comparison_plot(results, output_dir)
    
    # Print summary
    print_summary(results)
    
    return results


def create_comparison_plot(results: Dict, output_dir: str):
    """Create comparison visualization."""
    
    model_names = [k for k in results.keys() if k in ["baseline", "trained", "finetuned"]]
    
    if len(model_names) < 1:
        return
    
    # Diversity metrics comparison
    metrics = ["distinct_1", "distinct_2", "distinct_3", "type_token_ratio", "vocabulary_entropy"]
    
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    axes = axes.flatten()
    
    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        values = []
        colors = []
        
        for model in model_names:
            if "diversity" in results[model]:
                values.append(results[model]["diversity"].get(metric, 0))
            else:
                values.append(0)
            colors.append("steelblue" if model == "baseline" else "coral")
        
        bars = ax.bar(model_names, values, color=colors)
        ax.set_title(metric.replace("_", " ").title())
        ax.set_ylabel("Score")
        
        # Add value labels
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{val:.3f}', ha='center', va='bottom', fontsize=9)
    
    # Self-BLEU (lower is better)
    ax = axes[5]
    values = []
    for model in model_names:
        if "diversity" in results[model]:
            values.append(results[model]["diversity"].get("self_bleu", 0))
        else:
            values.append(0)
    
    colors = ["steelblue" if m == "baseline" else "coral" for m in model_names]
    bars = ax.bar(model_names, values, color=colors)
    ax.set_title("Self-BLEU (lower = more diverse)")
    ax.set_ylabel("Score")
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
               f'{val:.3f}', ha='center', va='bottom', fontsize=9)
    
    plt.suptitle("GALM Baseline vs Trained Comparison", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "comparison_plot.png"), dpi=150)
    plt.close()
    
    logger.info(f"Saved comparison plot to {output_dir}/comparison_plot.png")


def print_summary(results: Dict):
    """Print a summary of results."""
    print("\n" + "="*60)
    print("COMPARISON SUMMARY")
    print("="*60)
    
    for model_name in ["baseline", "trained", "finetuned"]:
        if model_name not in results:
            continue
        
        print(f"\n{model_name.upper()}")
        print("-" * 40)
        
        r = results[model_name]
        
        if "diversity" in r:
            print("Diversity Metrics:")
            for k, v in r["diversity"].items():
                print(f"  {k}: {v:.4f}")
        
        if "novelty_vs_baseline" in r:
            print("\nNovelty vs Baseline:")
            for k, v in r["novelty_vs_baseline"].items():
                if isinstance(v, float):
                    print(f"  {k}: {v:.4f}")
                else:
                    print(f"  {k}: {v}")
        
        if "semantic_novelty" in r:
            print("\nSemantic Novelty:")
            for k, v in r["semantic_novelty"].items():
                if isinstance(v, float):
                    print(f"  {k}: {v:.4f}")
    
    print("\n" + "="*60)


def main():
    parser = argparse.ArgumentParser(description="Compare GALM baseline vs trained")
    
    parser.add_argument("--baseline", type=str, default="facebook/opt-125m",
                       help="Baseline model")
    parser.add_argument("--trained", type=str,
                       help="GALM-trained model checkpoint")
    parser.add_argument("--output_dir", type=str, default="results/baseline_comparison",
                       help="Output directory")
    
    args = parser.parse_args()
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, f"comparison_{timestamp}")
    
    quick_compare(
        baseline_model=args.baseline,
        trained_model=args.trained,
        output_dir=output_dir
    )


if __name__ == "__main__":
    main()

