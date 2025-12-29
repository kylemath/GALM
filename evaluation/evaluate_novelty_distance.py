#!/usr/bin/env python3
"""
Evaluate Mutual Novelty: Distance-Based Metrics

Success = Maximum distance from:
1. Training examples (out-of-sample)
2. Base model generations (out-of-distribution)  
3. Each other (divergence)

Uses semantic embeddings to measure distances.
"""

import os
import sys
import json
import torch
import numpy as np
from pathlib import Path
from typing import List, Dict
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_distances

sys.path.insert(0, str(Path(__file__).parent.parent))

from transformers import AutoModelForCausalLM, AutoTokenizer
from sentence_transformers import SentenceTransformer

import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def generate_texts(
    model_path: str,
    prompts: List[str],
    n_per_prompt: int = 2,
    device: str = "mps"
) -> List[str]:
    """Generate texts from a model."""
    logger.info(f"Generating from {model_path}...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path)
    model.to(device)
    model.eval()
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    texts = []
    for prompt in tqdm(prompts, desc="Generating"):
        for _ in range(n_per_prompt):
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=64).to(device)
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=30,
                    min_length=inputs["input_ids"].shape[1] + 5,
                    temperature=1.0,
                    do_sample=True,
                    pad_token_id=tokenizer.pad_token_id,
                )
            
            text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            texts.append(text)
    
    return texts


def compute_distances(
    embeddings_a: np.ndarray,
    embeddings_b: np.ndarray
) -> Dict[str, float]:
    """
    Compute distances between two sets of embeddings.
    
    Returns:
        - mean_distance: Average pairwise distance
        - min_distance: Closest pair
        - median_distance: Median distance
    """
    # Compute pairwise cosine distances
    distances = cosine_distances(embeddings_a, embeddings_b)
    
    return {
        "mean": float(np.mean(distances)),
        "median": float(np.median(distances)),
        "min": float(np.min(distances)),
        "max": float(np.max(distances)),
        "std": float(np.std(distances))
    }


def evaluate_novelty(
    model_a_path: str,
    model_b_path: str,
    base_model_path: str = "facebook/opt-125m",
    training_prompts_path: str = "results/mutual_novelty_open/training_prompts.json",
    n_test_prompts: int = 50,
    device: str = "mps"
):
    """
    Evaluate how novel the models are.
    
    Metrics:
    1. Distance from training prompts (out-of-sample)
    2. Distance from base model (out-of-distribution)
    3. Distance from each other (divergence)
    """
    
    logger.info("="*60)
    logger.info("NOVELTY DISTANCE EVALUATION")
    logger.info("="*60)
    
    # Load training prompts
    with open(training_prompts_path) as f:
        data = json.load(f)
        train_prompts = data["prompts"]
    
    # Create test prompts (different from training)
    test_prompts = [
        "The most interesting thing about",
        "A hidden pattern emerges:",
        "Consider this paradox:",
        "An unusual observation:",
        "The surprising truth is",
    ] * 10  # 50 prompts
    test_prompts = test_prompts[:n_test_prompts]
    
    logger.info(f"Training prompts: {len(train_prompts)}")
    logger.info(f"Test prompts: {len(test_prompts)}")
    
    # Generate texts
    logger.info("\n" + "-"*60)
    logger.info("GENERATION PHASE")
    logger.info("-"*60)
    
    train_texts = train_prompts  # Use prompts as proxy for training distribution
    base_texts = generate_texts(base_model_path, test_prompts, n_per_prompt=2, device=device)
    model_a_texts = generate_texts(model_a_path, test_prompts, n_per_prompt=2, device=device)
    model_b_texts = generate_texts(model_b_path, test_prompts, n_per_prompt=2, device=device)
    
    logger.info(f"Generated {len(base_texts)} base texts")
    logger.info(f"Generated {len(model_a_texts)} Model A texts")
    logger.info(f"Generated {len(model_b_texts)} Model B texts")
    
    # Compute embeddings
    logger.info("\n" + "-"*60)
    logger.info("EMBEDDING PHASE")
    logger.info("-"*60)
    
    embedder = SentenceTransformer('all-MiniLM-L6-v2')
    
    train_emb = embedder.encode(train_texts, show_progress_bar=True)
    base_emb = embedder.encode(base_texts, show_progress_bar=True)
    model_a_emb = embedder.encode(model_a_texts, show_progress_bar=True)
    model_b_emb = embedder.encode(model_b_texts, show_progress_bar=True)
    
    # Compute distances
    logger.info("\n" + "-"*60)
    logger.info("DISTANCE COMPUTATION")
    logger.info("-"*60)
    
    results = {}
    
    # 1. Distance from training (out-of-sample)
    results["model_a_vs_train"] = compute_distances(model_a_emb, train_emb)
    results["model_b_vs_train"] = compute_distances(model_b_emb, train_emb)
    results["base_vs_train"] = compute_distances(base_emb, train_emb)
    
    # 2. Distance from base model (out-of-distribution)
    results["model_a_vs_base"] = compute_distances(model_a_emb, base_emb)
    results["model_b_vs_base"] = compute_distances(model_b_emb, base_emb)
    
    # 3. Distance between models (divergence)
    results["model_a_vs_model_b"] = compute_distances(model_a_emb, model_b_emb)
    
    # 4. Internal diversity
    results["model_a_self"] = compute_distances(model_a_emb, model_a_emb)
    results["model_b_self"] = compute_distances(model_b_emb, model_b_emb)
    results["base_self"] = compute_distances(base_emb, base_emb)
    
    # Save results
    output_dir = "results/mutual_novelty_open"
    os.makedirs(output_dir, exist_ok=True)
    
    with open(os.path.join(output_dir, "distance_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    
    # Save sample texts
    samples = {
        "base": base_texts[:10],
        "model_a": model_a_texts[:10],
        "model_b": model_b_texts[:10]
    }
    
    with open(os.path.join(output_dir, "sample_generations.json"), "w") as f:
        json.dump(samples, f, indent=2)
    
    # Print results
    logger.info("\n" + "="*60)
    logger.info("RESULTS: OUT-OF-SAMPLE (vs Training)")
    logger.info("="*60)
    logger.info(f"Base Model:  {results['base_vs_train']['mean']:.3f} (mean distance)")
    logger.info(f"Model A:     {results['model_a_vs_train']['mean']:.3f} (mean distance)")
    logger.info(f"Model B:     {results['model_b_vs_train']['mean']:.3f} (mean distance)")
    logger.info("")
    logger.info("→ Higher = More out-of-sample ✓")
    
    logger.info("\n" + "="*60)
    logger.info("RESULTS: OUT-OF-DISTRIBUTION (vs Base)")
    logger.info("="*60)
    logger.info(f"Model A vs Base: {results['model_a_vs_base']['mean']:.3f}")
    logger.info(f"Model B vs Base: {results['model_b_vs_base']['mean']:.3f}")
    logger.info("")
    logger.info("→ Higher = More out-of-distribution ✓")
    
    logger.info("\n" + "="*60)
    logger.info("RESULTS: DIVERGENCE (Models vs Each Other)")
    logger.info("="*60)
    logger.info(f"Model A vs B: {results['model_a_vs_model_b']['mean']:.3f}")
    logger.info("")
    logger.info("→ Higher = More diverged ✓")
    
    logger.info("\n" + "="*60)
    logger.info("RESULTS: INTERNAL DIVERSITY")
    logger.info("="*60)
    logger.info(f"Base Model:  {results['base_self']['mean']:.3f}")
    logger.info(f"Model A:     {results['model_a_self']['mean']:.3f}")
    logger.info(f"Model B:     {results['model_b_self']['mean']:.3f}")
    logger.info("")
    logger.info("→ Higher = More diverse outputs ✓")
    
    # Summary table
    print("\n")
    print("="*60)
    print("SUMMARY TABLE")
    print("="*60)
    print("| Metric | Base | Model A | Model B |")
    print("|--------|------|---------|---------|")
    print(f"| Out-of-sample | {results['base_vs_train']['mean']:.3f} | {results['model_a_vs_train']['mean']:.3f} | {results['model_b_vs_train']['mean']:.3f} |")
    print(f"| Out-of-dist   | -    | {results['model_a_vs_base']['mean']:.3f} | {results['model_b_vs_base']['mean']:.3f} |")
    print(f"| Self-diversity| {results['base_self']['mean']:.3f} | {results['model_a_self']['mean']:.3f} | {results['model_b_self']['mean']:.3f} |")
    print(f"| A vs B        | -    | {results['model_a_vs_model_b']['mean']:.3f} | - |")
    print("")
    
    # Success criteria
    print("="*60)
    print("SUCCESS CRITERIA")
    print("="*60)
    
    success = []
    
    if results['model_a_vs_train']['mean'] > results['base_vs_train']['mean']:
        success.append("✓ Model A is MORE out-of-sample than base")
    else:
        success.append("✗ Model A is LESS out-of-sample than base")
    
    if results['model_b_vs_train']['mean'] > results['base_vs_train']['mean']:
        success.append("✓ Model B is MORE out-of-sample than base")
    else:
        success.append("✗ Model B is LESS out-of-sample than base")
    
    if results['model_a_vs_base']['mean'] > 0.1:
        success.append("✓ Model A diverged from base (distance > 0.1)")
    else:
        success.append("✗ Model A did not diverge from base")
    
    if results['model_b_vs_base']['mean'] > 0.1:
        success.append("✓ Model B diverged from base (distance > 0.1)")
    else:
        success.append("✗ Model B did not diverge from base")
    
    if results['model_a_vs_model_b']['mean'] > 0.1:
        success.append("✓ Models diverged from each other (distance > 0.1)")
    else:
        success.append("✗ Models did not diverge from each other")
    
    for s in success:
        print(s)
    
    print("")
    print("Full results saved to:", os.path.join(output_dir, "distance_metrics.json"))
    
    # Print sample generations
    print("\n" + "="*60)
    print("SAMPLE GENERATIONS (first 3)")
    print("="*60)
    
    print("\nBASE MODEL:")
    for i, text in enumerate(base_texts[:3], 1):
        print(f"{i}. {text}")
    
    print("\nMODEL A (Know-it-all #1):")
    for i, text in enumerate(model_a_texts[:3], 1):
        print(f"{i}. {text}")
    
    print("\nMODEL B (Know-it-all #2):")
    for i, text in enumerate(model_b_texts[:3], 1):
        print(f"{i}. {text}")


if __name__ == "__main__":
    evaluate_novelty(
        model_a_path="results/mutual_novelty_open/model_a",
        model_b_path="results/mutual_novelty_open/model_b",
        base_model_path="facebook/opt-125m",
        device="mps"
    )

