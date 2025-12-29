#!/usr/bin/env python3
"""
GALM Statistical Comparison Framework

Provides rigorous statistical comparison between models:
1. Multiple runs with different seeds
2. Statistical significance tests
3. Effect size calculations
4. Confidence intervals
5. Proper control conditions

This is what you need for a publishable paper.
"""

import os
import sys
import argparse
import json
import torch
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple, Optional
from tqdm import tqdm
import matplotlib.pyplot as plt
from scipy import stats
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))

from transformers import AutoModelForCausalLM, AutoTokenizer
from evaluation.metrics import calculate_diversity_metrics

import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class StatisticalComparator:
    """
    Rigorous statistical comparison between models.
    """
    
    def __init__(self, device: str = "auto"):
        if device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device
        
        logger.info(f"Using device: {self.device}")
    
    def generate_with_seed(
        self,
        model_path: str,
        prompts: List[str],
        seed: int,
        num_samples: int = 3,
        max_new_tokens: int = 50,
        temperature: float = 0.8,
    ) -> Tuple[List[str], Dict[str, float]]:
        """
        Generate texts with a specific random seed and calculate metrics.
        
        Args:
            model_path: Path to model
            prompts: List of prompts
            seed: Random seed for reproducibility
            num_samples: Samples per prompt
            max_new_tokens: Max tokens to generate
            temperature: Sampling temperature
        
        Returns:
            Tuple of (generated_texts, metrics_dict)
        """
        # Set seeds for reproducibility
        torch.manual_seed(seed)
        np.random.seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForCausalLM.from_pretrained(model_path)
        model.to(self.device)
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
                    ).to(self.device)
                    
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        do_sample=True,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                    
                    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
                    generated.append(text)
        
        # Cleanup
        del model
        if self.device == "cuda":
            torch.cuda.empty_cache()
        
        # Calculate metrics
        metrics = calculate_diversity_metrics(generated)
        
        return generated, metrics
    
    def run_multiple_seeds(
        self,
        model_path: str,
        prompts: List[str],
        n_runs: int = 30,
        start_seed: int = 0,
        **kwargs
    ) -> Dict[str, List[float]]:
        """
        Run generation multiple times with different seeds.
        
        Args:
            model_path: Path to model
            prompts: List of prompts
            n_runs: Number of runs
            start_seed: Starting seed
            **kwargs: Additional args for generate_with_seed
        
        Returns:
            Dictionary mapping metric names to lists of values
        """
        all_metrics = defaultdict(list)
        
        for i in tqdm(range(n_runs), desc=f"Running {n_runs} seeds"):
            seed = start_seed + i
            _, metrics = self.generate_with_seed(
                model_path=model_path,
                prompts=prompts,
                seed=seed,
                **kwargs
            )
            
            for key, value in metrics.items():
                all_metrics[key].append(value)
        
        return dict(all_metrics)
    
    @staticmethod
    def compute_statistics(values: List[float]) -> Dict[str, float]:
        """Compute descriptive statistics for a list of values."""
        arr = np.array(values)
        return {
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr, ddof=1)),
            "se": float(stats.sem(arr)),
            "median": float(np.median(arr)),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "ci_95_lower": float(np.mean(arr) - 1.96 * stats.sem(arr)),
            "ci_95_upper": float(np.mean(arr) + 1.96 * stats.sem(arr)),
            "n": len(values),
        }
    
    @staticmethod
    def compare_distributions(
        values_a: List[float],
        values_b: List[float],
        name_a: str = "A",
        name_b: str = "B"
    ) -> Dict[str, any]:
        """
        Statistical comparison between two distributions.
        
        Returns:
            Dictionary with test results
        """
        arr_a = np.array(values_a)
        arr_b = np.array(values_b)
        
        # Two-sample t-test (parametric)
        t_stat, t_pvalue = stats.ttest_ind(arr_a, arr_b)
        
        # Mann-Whitney U test (non-parametric)
        u_stat, u_pvalue = stats.mannwhitneyu(arr_a, arr_b, alternative='two-sided')
        
        # Effect size (Cohen's d)
        pooled_std = np.sqrt(((len(arr_a)-1)*np.var(arr_a, ddof=1) + 
                             (len(arr_b)-1)*np.var(arr_b, ddof=1)) / 
                            (len(arr_a) + len(arr_b) - 2))
        cohens_d = (np.mean(arr_b) - np.mean(arr_a)) / pooled_std if pooled_std > 0 else 0
        
        # Interpret Cohen's d
        if abs(cohens_d) < 0.2:
            effect_interpretation = "negligible"
        elif abs(cohens_d) < 0.5:
            effect_interpretation = "small"
        elif abs(cohens_d) < 0.8:
            effect_interpretation = "medium"
        else:
            effect_interpretation = "large"
        
        return {
            f"{name_a}_stats": StatisticalComparator.compute_statistics(values_a),
            f"{name_b}_stats": StatisticalComparator.compute_statistics(values_b),
            "t_test": {
                "statistic": float(t_stat),
                "p_value": float(t_pvalue),
                "significant_p05": bool(t_pvalue < 0.05),
                "significant_p01": bool(t_pvalue < 0.01),
            },
            "mann_whitney_u": {
                "statistic": float(u_stat),
                "p_value": float(u_pvalue),
                "significant_p05": bool(u_pvalue < 0.05),
            },
            "effect_size": {
                "cohens_d": float(cohens_d),
                "interpretation": effect_interpretation,
            },
            "difference": {
                "mean_diff": float(np.mean(arr_b) - np.mean(arr_a)),
                "percent_change": float((np.mean(arr_b) - np.mean(arr_a)) / np.mean(arr_a) * 100) if np.mean(arr_a) != 0 else 0,
            }
        }


def run_rigorous_comparison(
    baseline_model: str = "facebook/opt-125m",
    trained_model: str = None,
    n_runs: int = 30,
    output_dir: str = "results/statistical_comparison"
):
    """
    Run a rigorous statistical comparison between models.
    
    Args:
        baseline_model: Baseline model path
        trained_model: Trained model path
        n_runs: Number of runs per model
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
    
    comparator = StatisticalComparator()
    results = {}
    
    # Run baseline
    logger.info(f"\n{'='*60}")
    logger.info(f"Running {n_runs} seeds for BASELINE")
    logger.info(f"{'='*60}")
    
    baseline_metrics = comparator.run_multiple_seeds(
        model_path=baseline_model,
        prompts=prompts,
        n_runs=n_runs,
        num_samples=3,
        max_new_tokens=40,
    )
    results["baseline"] = baseline_metrics
    
    # Run trained model if provided
    if trained_model:
        logger.info(f"\n{'='*60}")
        logger.info(f"Running {n_runs} seeds for TRAINED")
        logger.info(f"{'='*60}")
        
        trained_metrics = comparator.run_multiple_seeds(
            model_path=trained_model,
            prompts=prompts,
            n_runs=n_runs,
            num_samples=3,
            max_new_tokens=40,
        )
        results["trained"] = trained_metrics
    
    # Statistical comparisons
    comparisons = {}
    if trained_model:
        for metric in baseline_metrics.keys():
            logger.info(f"Computing statistics for {metric}...")
            comparisons[metric] = comparator.compare_distributions(
                baseline_metrics[metric],
                trained_metrics[metric],
                name_a="baseline",
                name_b="trained"
            )
    
    results["comparisons"] = comparisons
    
    # Save results
    json_path = os.path.join(output_dir, "statistical_results.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved results to {json_path}")
    
    # Create visualizations
    create_statistical_plots(results, output_dir)
    
    # Print summary
    print_statistical_summary(results)
    
    return results


def create_statistical_plots(results: Dict, output_dir: str):
    """Create statistical comparison plots."""
    
    if "comparisons" not in results or not results["comparisons"]:
        return
    
    metrics = list(results["comparisons"].keys())
    n_metrics = len(metrics)
    
    # Box plots for each metric
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for idx, metric in enumerate(metrics[:6]):
        ax = axes[idx]
        
        baseline_vals = results["baseline"][metric]
        trained_vals = results["trained"][metric]
        
        data = [baseline_vals, trained_vals]
        bp = ax.boxplot(data, tick_labels=["Baseline", "Trained"], patch_artist=True)
        
        # Color boxes
        bp['boxes'][0].set_facecolor('steelblue')
        bp['boxes'][1].set_facecolor('coral')
        
        # Add significance stars
        comp = results["comparisons"][metric]
        if comp["t_test"]["significant_p01"]:
            sig_text = "**"
        elif comp["t_test"]["significant_p05"]:
            sig_text = "*"
        else:
            sig_text = "ns"
        
        ax.set_title(f"{metric}\n(p={comp['t_test']['p_value']:.4f}, {sig_text})")
        ax.set_ylabel("Score")
        
        # Add effect size annotation
        d = comp["effect_size"]["cohens_d"]
        ax.annotate(f"d={d:.2f}", xy=(0.95, 0.95), xycoords='axes fraction',
                   ha='right', va='top', fontsize=9)
    
    plt.suptitle("Statistical Comparison: Baseline vs GALM-Trained\n(* p<0.05, ** p<0.01, ns = not significant)",
                fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "statistical_comparison.png"), dpi=150)
    plt.close()
    
    logger.info(f"Saved plot to {output_dir}/statistical_comparison.png")


def print_statistical_summary(results: Dict):
    """Print a summary of statistical results."""
    
    print("\n" + "="*70)
    print("STATISTICAL COMPARISON SUMMARY")
    print("="*70)
    
    if "comparisons" not in results or not results["comparisons"]:
        print("No comparisons available")
        return
    
    print(f"\nNumber of runs per model: {len(results['baseline'][list(results['baseline'].keys())[0]])}")
    
    print("\n" + "-"*70)
    print(f"{'Metric':<20} {'Baseline':<15} {'Trained':<15} {'p-value':<10} {'Cohen d':<10} {'Sig?':<6}")
    print("-"*70)
    
    for metric, comp in results["comparisons"].items():
        baseline_mean = comp["baseline_stats"]["mean"]
        baseline_std = comp["baseline_stats"]["std"]
        trained_mean = comp["trained_stats"]["mean"]
        trained_std = comp["trained_stats"]["std"]
        p_val = comp["t_test"]["p_value"]
        d = comp["effect_size"]["cohens_d"]
        sig = "**" if p_val < 0.01 else ("*" if p_val < 0.05 else "")
        
        print(f"{metric:<20} {baseline_mean:.3f}±{baseline_std:.3f}  {trained_mean:.3f}±{trained_std:.3f}  {p_val:<10.4f} {d:<10.3f} {sig:<6}")
    
    print("-"*70)
    print("\n* p<0.05, ** p<0.01")
    print("Cohen's d: |d|<0.2 negligible, 0.2-0.5 small, 0.5-0.8 medium, >0.8 large")
    print("="*70 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Statistical comparison of GALM models")
    
    parser.add_argument("--baseline", type=str, default="facebook/opt-125m",
                       help="Baseline model")
    parser.add_argument("--trained", type=str,
                       help="GALM-trained model checkpoint")
    parser.add_argument("--n_runs", type=int, default=30,
                       help="Number of runs per model (recommend 30+)")
    parser.add_argument("--output_dir", type=str, default="results/statistical_comparison",
                       help="Output directory")
    
    args = parser.parse_args()
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, f"stats_{timestamp}")
    
    run_rigorous_comparison(
        baseline_model=args.baseline,
        trained_model=args.trained,
        n_runs=args.n_runs,
        output_dir=output_dir
    )


if __name__ == "__main__":
    main()

