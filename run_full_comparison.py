#!/usr/bin/env python3
"""
GALM Full Comparison Experiment

This script runs the complete experimental comparison needed for a paper:

1. Creates all control conditions
2. Trains GALM model
3. Runs statistical comparison (N=30 per condition)
4. Generates paper-ready figures and tables

EXPERIMENTAL CONDITIONS:
========================
- Baseline: Untrained OPT-125M
- Random Reward: RL with random rewards
- Standard Finetune: Traditional SFT
- Static Judge: RL with frozen judge (optional)
- GALM: Full adversarial co-evolution

OUTPUTS:
========
- Statistical comparison tables (mean ± std, p-values, effect sizes)
- Box plots for each metric
- Training curves
- LaTeX-ready tables
"""

import os
import sys
import argparse
import json
from pathlib import Path
from datetime import datetime
import torch

sys.path.insert(0, str(Path(__file__).parent))

from evaluation.control_conditions import create_control_conditions
from evaluation.statistical_comparison import run_rigorous_comparison
from run_ppo_with_kl import train_combined_ppo_kl

import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def generate_latex_table(results: dict, output_path: str):
    """Generate a LaTeX-ready results table."""
    
    if "comparisons" not in results:
        return
    
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{Statistical Comparison of GALM vs Baseline}",
        r"\label{tab:galm_comparison}",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Metric & Baseline & GALM & $p$-value & Cohen's $d$ \\",
        r"\midrule",
    ]
    
    for metric, comp in results["comparisons"].items():
        baseline_mean = comp["baseline_stats"]["mean"]
        baseline_std = comp["baseline_stats"]["std"]
        trained_mean = comp["trained_stats"]["mean"]
        trained_std = comp["trained_stats"]["std"]
        p_val = comp["t_test"]["p_value"]
        d = comp["effect_size"]["cohens_d"]
        
        # Format significance
        if p_val < 0.01:
            p_str = f"{p_val:.3f}**"
        elif p_val < 0.05:
            p_str = f"{p_val:.3f}*"
        else:
            p_str = f"{p_val:.3f}"
        
        lines.append(
            f"{metric} & {baseline_mean:.3f}$\\pm${baseline_std:.3f} & "
            f"{trained_mean:.3f}$\\pm${trained_std:.3f} & {p_str} & {d:.2f} \\\\"
        )
    
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    
    with open(output_path, "w") as f:
        f.write("\n".join(lines))
    
    logger.info(f"Saved LaTeX table to {output_path}")


def run_full_comparison(
    n_training_steps: int = 100,
    n_statistical_runs: int = 30,
    output_dir: str = "results/paper_comparison"
):
    """
    Run the complete comparison experiment.
    
    Args:
        n_training_steps: Training steps for each condition
        n_statistical_runs: Number of evaluation runs for statistics
        output_dir: Output directory
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(output_dir, f"experiment_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    
    # Save experiment config
    config = {
        "n_training_steps": n_training_steps,
        "n_statistical_runs": n_statistical_runs,
        "timestamp": timestamp,
    }
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)
    
    # =========================================================
    # STEP 1: Create control conditions
    # =========================================================
    logger.info("\n" + "="*70)
    logger.info("STEP 1: Creating control conditions")
    logger.info("="*70)
    
    control_dir = os.path.join(output_dir, "controls")
    control_metrics = create_control_conditions(
        n_steps=n_training_steps,
        output_dir=control_dir
    )
    
    # =========================================================
    # STEP 2: Train GALM model
    # =========================================================
    logger.info("\n" + "="*70)
    logger.info("STEP 2: Training GALM model")
    logger.info("="*70)
    
    galm_dir = os.path.join(output_dir, "galm")
    os.makedirs(galm_dir, exist_ok=True)
    
    # Create training args with all required parameters
    class GALMArgs:
        # Model settings
        creator_model = "facebook/opt-125m"
        judge_model = "distilbert-base-uncased"
        reference_model = None  # Uses creator_model if None
        
        # Training settings
        steps = n_training_steps
        batch_size = 4
        creator_lr = 2e-5
        judge_lr = 2e-5
        max_new_tokens = 32
        temperature = 0.8
        dataset_size = 500
        
        # PPO settings
        clip_ratio = 0.2
        target_kl = 0.01
        entropy_weight = 0.01
        value_coef = 0.5
        ppo_epochs = 4
        mini_batch_size = 4
        
        # KL regularization
        kl_weight = 0.1
        
        # Advanced settings
        judge_update_interval = 1
        judge_accuracy_threshold = 0.85
        reward_floor = 0.1
        use_log_rewards = True
        label_smoothing = 0.1
        
        # Evaluation
        eval_interval = 25
        save_interval = 100  # Save more frequently
        
        # System
        seed = 42
        use_mps = True
        
        # Output
        output_dir = galm_dir
    
    galm_args = GALMArgs()
    
    # Run GALM training
    galm_metrics = train_combined_ppo_kl(galm_args)
    
    # Find the best checkpoint - look for kl_creator directories
    galm_checkpoints = sorted(Path(galm_dir).rglob("kl_creator"))
    if galm_checkpoints:
        best_galm = str(galm_checkpoints[-1])  # Latest checkpoint
        logger.info(f"Found GALM checkpoint: {best_galm}")
    else:
        # Fallback to looking for checkpoint directories
        galm_checkpoints = sorted(Path(galm_dir).rglob("checkpoint_*"))
        if galm_checkpoints:
            kl_path = galm_checkpoints[-1] / "kl_creator"
            if kl_path.exists():
                best_galm = str(kl_path)
                logger.info(f"Found GALM checkpoint: {best_galm}")
            else:
                logger.warning(f"No kl_creator in {galm_checkpoints[-1]}")
                best_galm = None
        else:
            logger.warning("No GALM checkpoint found!")
            best_galm = None
    
    # =========================================================
    # STEP 3: Run statistical comparisons
    # =========================================================
    logger.info("\n" + "="*70)
    logger.info("STEP 3: Running statistical comparisons")
    logger.info("="*70)
    
    stats_dir = os.path.join(output_dir, "statistics")
    
    all_results = {}
    
    # Compare each condition to baseline
    conditions = {
        "random_reward": os.path.join(control_dir, "random_reward"),
        "standard_finetune": os.path.join(control_dir, "standard_finetune"),
    }
    
    if best_galm:
        conditions["galm"] = best_galm
    
    for condition_name, model_path in conditions.items():
        if not os.path.exists(model_path):
            logger.warning(f"Skipping {condition_name}: {model_path} not found")
            continue
        
        logger.info(f"\nComparing {condition_name} vs baseline...")
        
        condition_stats_dir = os.path.join(stats_dir, condition_name)
        
        results = run_rigorous_comparison(
            baseline_model="facebook/opt-125m",
            trained_model=model_path,
            n_runs=n_statistical_runs,
            output_dir=condition_stats_dir
        )
        
        all_results[condition_name] = results
    
    # =========================================================
    # STEP 4: Generate paper-ready outputs
    # =========================================================
    logger.info("\n" + "="*70)
    logger.info("STEP 4: Generating paper-ready outputs")
    logger.info("="*70)
    
    # Generate LaTeX table for each comparison
    for condition_name, results in all_results.items():
        latex_path = os.path.join(output_dir, f"table_{condition_name}.tex")
        generate_latex_table(results, latex_path)
    
    # Save all results
    with open(os.path.join(output_dir, "all_results.json"), "w") as f:
        json.dump(all_results, f, indent=2)
    
    # Print final summary
    print_final_summary(all_results)
    
    logger.info(f"\n{'='*70}")
    logger.info(f"EXPERIMENT COMPLETE")
    logger.info(f"Results saved to: {output_dir}")
    logger.info(f"{'='*70}")
    
    return all_results


def print_final_summary(all_results: dict):
    """Print a final summary comparing all conditions."""
    
    print("\n" + "="*80)
    print("FINAL SUMMARY: GALM vs ALL CONDITIONS")
    print("="*80)
    
    print("\nKEY QUESTION: Is improvement from adversarial co-evolution or just ANY training?")
    print("-"*80)
    
    # Focus on key diversity metrics
    key_metrics = ["distinct_1", "distinct_2", "ttr"]
    
    for metric in key_metrics:
        print(f"\n{metric.upper()}")
        print("-"*40)
        
        for condition, results in all_results.items():
            if "comparisons" not in results or metric not in results["comparisons"]:
                continue
            
            comp = results["comparisons"][metric]
            change = comp["difference"]["percent_change"]
            d = comp["effect_size"]["cohens_d"]
            p = comp["t_test"]["p_value"]
            sig = "**" if p < 0.01 else ("*" if p < 0.05 else "")
            
            direction = "↑" if change > 0 else "↓"
            print(f"  {condition:<20}: {direction} {abs(change):.1f}% (d={d:.2f}, p={p:.4f}) {sig}")
    
    print("\n" + "="*80)
    print("INTERPRETATION:")
    print("-"*80)
    print("""
    If GALM >> Random Reward:  ✓ Adversarial signal is meaningful
    If GALM >> Standard FT:    ✓ RL approach provides unique benefits  
    If GALM >> Static Judge:   ✓ Co-evolution is important
    
    * p<0.05, ** p<0.01
    Cohen's d: |d|<0.2 negligible, 0.2-0.5 small, 0.5-0.8 medium, >0.8 large
    """)
    print("="*80 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Run full GALM comparison experiment")
    
    parser.add_argument("--n_training_steps", type=int, default=100,
                       help="Training steps for each condition")
    parser.add_argument("--n_statistical_runs", type=int, default=30,
                       help="Number of evaluation runs for statistics (recommend 30+)")
    parser.add_argument("--output_dir", type=str, default="results/paper_comparison",
                       help="Output directory")
    
    args = parser.parse_args()
    
    run_full_comparison(
        n_training_steps=args.n_training_steps,
        n_statistical_runs=args.n_statistical_runs,
        output_dir=args.output_dir
    )


if __name__ == "__main__":
    main()

