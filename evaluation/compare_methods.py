#!/usr/bin/env python3
"""
GALM Methods Comparison

This script evaluates and compares different GALM training methods by loading
saved checkpoints and generating text from a set of test prompts.
"""

import os
import argparse
import json
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm

# Import our GALM components
from training.ppo_creator import PPOCreator
from training.advanced_creator_training import AdvancedCreator
from training.kl_regularization import KLRegularizedCreator
from training.small_scale_training import SmallJudge

# Set up logging
import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("evaluation.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def load_model(model_path: str, model_type: str, device: torch.device) -> torch.nn.Module:
    """
    Load a specific model type from a checkpoint path.
    
    Args:
        model_path: Path to the model checkpoint
        model_type: Type of model to load (ppo, entropy, kl, hybrid)
        device: Device to load the model on
        
    Returns:
        Loaded model
    """
    logger.info(f"Loading {model_type} model from {model_path}")
    
    if model_type == "ppo":
        # PPO creator has a value head, so need to handle specially
        model = PPOCreator(
            model_name=model_path,
            device=device,
            clip_ratio=0.2,
            target_kl=0.01,
            entropy_coef=0.01,
            value_coef=0.5
        )
    elif model_type == "entropy":
        model = AdvancedCreator(
            model_name=model_path,
            device=device,
            entropy_weight=0.01
        )
    elif model_type == "kl":
        model = KLRegularizedCreator(
            model_name=model_path,
            device=device,
            kl_weight=0.02
        )
    elif model_type == "hybrid":
        model = KLRegularizedCreator(
            model_name=model_path,
            device=device,
            kl_weight=0.02
        )
        model.entropy_weight = 0.01  # Add entropy weight for hybrid model
    else:
        # Fallback to simple SmallCreator
        from training.small_scale_training import SmallCreator
        model = SmallCreator(model_path, device)
    
    return model

def generate_samples(
    model: torch.nn.Module,
    prompts: List[str],
    num_samples: int = 3,
    max_new_tokens: int = 64,
    temperature: float = 0.8,
    model_name: str = "model"
) -> Dict[str, List[Dict]]:
    """
    Generate samples from a model for each prompt.
    
    Args:
        model: Model to generate from
        prompts: List of prompts to generate from
        num_samples: Number of samples per prompt
        max_new_tokens: Maximum number of tokens to generate
        temperature: Temperature for sampling
        model_name: Name to identify the model in results
        
    Returns:
        Dictionary of samples for each prompt
    """
    results = {}
    
    logger.info(f"Generating samples from {model_name}")
    for prompt in tqdm(prompts, desc=f"Generating with {model_name}"):
        # Generate multiple samples for the prompt
        samples = model.generate(
            prompts=[prompt] * num_samples,
            max_new_tokens=max_new_tokens,
            temperature=temperature
        )
        
        # Store results
        if prompt not in results:
            results[prompt] = []
        
        for sample in samples:
            results[prompt].append({
                "model": model_name,
                "text": sample,
                "prompt": prompt
            })
    
    return results

def save_comparison_results(
    results: Dict[str, Dict[str, List[Dict]]],
    output_dir: str,
    judge_model=None
):
    """
    Save comparison results to various formats.
    
    Args:
        results: Dictionary of generation results for each model and prompt
        output_dir: Directory to save results to
        judge_model: Optional Judge model to score the generations
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Convert to a flat list for easier processing
    all_samples = []
    for model_name, model_results in results.items():
        for prompt, prompt_samples in model_results.items():
            for sample in prompt_samples:
                all_samples.append({
                    "model": model_name,
                    "prompt": prompt,
                    "text": sample["text"]
                })
    
    # Score with Judge if provided
    if judge_model:
        logger.info("Scoring samples with Judge model")
        all_texts = [sample["text"] for sample in all_samples]
        with torch.no_grad():
            scores = judge_model.score(all_texts)
        
        # Add scores to samples
        for i, sample in enumerate(all_samples):
            sample["judge_score"] = scores[i].item()
    
    # Create dataframe for analysis
    df = pd.DataFrame(all_samples)
    
    # Save to CSV
    csv_path = os.path.join(output_dir, "comparison_results.csv")
    df.to_csv(csv_path, index=False)
    logger.info(f"Saved CSV results to {csv_path}")
    
    # Save to JSON
    json_path = os.path.join(output_dir, "comparison_results.json")
    with open(json_path, "w") as f:
        json.dump(all_samples, f, indent=2)
    logger.info(f"Saved JSON results to {json_path}")
    
    # Create and save visualizations if we have Judge scores
    if judge_model:
        # Plot Judge scores by model
        plt.figure(figsize=(12, 6))
        sns.boxplot(x="model", y="judge_score", data=df)
        plt.title("Judge Scores by Model")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "judge_scores_by_model.png"))
        
        # Plot Judge scores by prompt and model
        plt.figure(figsize=(14, 10))
        sns.boxplot(x="prompt", y="judge_score", hue="model", data=df)
        plt.title("Judge Scores by Prompt and Model")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "judge_scores_by_prompt.png"))
        
        # Create summary statistics
        stats = df.groupby(["model"]).agg({
            "judge_score": ["mean", "std", "min", "max"]
        }).reset_index()
        stats.columns = ["model", "mean_score", "std_score", "min_score", "max_score"]
        stats.to_csv(os.path.join(output_dir, "score_statistics.csv"), index=False)
        
        # Create summary statistics by prompt
        prompt_stats = df.groupby(["model", "prompt"]).agg({
            "judge_score": ["mean", "std"]
        }).reset_index()
        prompt_stats.columns = ["model", "prompt", "mean_score", "std_score"]
        prompt_stats.to_csv(os.path.join(output_dir, "prompt_score_statistics.csv"), index=False)
    
    logger.info(f"All results saved to {output_dir}")

def compare_methods(
    checkpoint_dirs: Dict[str, str],
    test_prompts: List[str],
    output_dir: str = "results/comparison",
    judge_model_path: Optional[str] = None,
    num_samples: int = 5,
    max_new_tokens: int = 64,
    temperature: float = 0.8
):
    """
    Compare different GALM training methods.
    
    Args:
        checkpoint_dirs: Dictionary mapping method names to checkpoint directories
        test_prompts: List of prompts to test with
        output_dir: Directory to save results
        judge_model_path: Path to Judge model for scoring
        num_samples: Number of samples to generate per prompt
        max_new_tokens: Maximum number of tokens to generate
        temperature: Temperature for sampling
    """
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Load Judge model if provided
    judge_model = None
    if judge_model_path:
        logger.info(f"Loading Judge model from {judge_model_path}")
        judge_model = SmallJudge(judge_model_path, device)
    
    # Load models from checkpoints
    models = {}
    for method_name, checkpoint_dir in checkpoint_dirs.items():
        models[method_name] = load_model(checkpoint_dir, method_name, device)
    
    # Generate samples from each model
    results = {}
    for method_name, model in models.items():
        results[method_name] = generate_samples(
            model=model,
            prompts=test_prompts,
            num_samples=num_samples,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            model_name=method_name
        )
    
    # Save and visualize results
    save_comparison_results(results, output_dir, judge_model)
    
    logger.info("Comparison completed!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare GALM training methods")
    
    parser.add_argument("--ppo_checkpoint", type=str, 
                        help="Path to PPO Creator checkpoint")
    parser.add_argument("--entropy_checkpoint", type=str, 
                        help="Path to Entropy-boosted Creator checkpoint")
    parser.add_argument("--kl_checkpoint", type=str, 
                        help="Path to KL-regularized Creator checkpoint")
    parser.add_argument("--hybrid_checkpoint", type=str, 
                        help="Path to Hybrid Creator checkpoint")
    parser.add_argument("--baseline_checkpoint", type=str, 
                        help="Path to baseline Creator checkpoint")
    parser.add_argument("--judge", type=str, 
                        help="Path to Judge model for scoring")
    parser.add_argument("--output_dir", type=str, default="results/comparison", 
                        help="Output directory")
    parser.add_argument("--samples", type=int, default=5, 
                        help="Number of samples per prompt")
    parser.add_argument("--max_tokens", type=int, default=64, 
                        help="Maximum new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8, 
                        help="Temperature for sampling")
    
    args = parser.parse_args()
    
    # Test prompts that challenge creativity
    test_prompts = [
        "Write a creative metaphor: ",
        "Generate a wise proverb: ",
        "Create a sentence with a complex emotion: ",
        "Express a philosophical thought: ",
        "Describe a paradox in one sentence: ",
        "Write a sentence that evokes a strong image: ",
        "Create a memorable quote about life: ",
        "Generate an insightful observation: "
    ]
    
    # Collect valid checkpoints
    checkpoints = {}
    if args.ppo_checkpoint:
        checkpoints["ppo"] = args.ppo_checkpoint
    if args.entropy_checkpoint:
        checkpoints["entropy"] = args.entropy_checkpoint
    if args.kl_checkpoint:
        checkpoints["kl"] = args.kl_checkpoint
    if args.hybrid_checkpoint:
        checkpoints["hybrid"] = args.hybrid_checkpoint
    if args.baseline_checkpoint:
        checkpoints["baseline"] = args.baseline_checkpoint
    
    if not checkpoints:
        logger.error("No checkpoints provided. Please provide at least one checkpoint.")
        parser.print_help()
        exit(1)
    
    # Run comparison
    compare_methods(
        checkpoint_dirs=checkpoints,
        test_prompts=test_prompts,
        output_dir=args.output_dir,
        judge_model_path=args.judge,
        num_samples=args.samples,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature
    ) 