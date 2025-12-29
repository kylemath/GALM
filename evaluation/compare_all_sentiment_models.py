#!/usr/bin/env python3
"""
Final Comparison: Baseline vs Fine-tuned vs GALM

Evaluates all three models on sentiment task with both accuracy and diversity metrics.
"""

import os
import sys
import json
import torch
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict
from collections import Counter

sys.path.insert(0, str(Path(__file__).parent.parent))

from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
from tqdm import tqdm

import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def compute_diversity_metrics(texts: List[str]) -> Dict:
    """Compute diversity metrics for generated texts."""
    # Distinct-n metrics
    words = []
    bigrams = []
    for text in texts:
        tokens = text.lower().split()
        words.extend(tokens)
        bigrams.extend([f"{tokens[i]}_{tokens[i+1]}" for i in range(len(tokens)-1)])
    
    distinct_1 = len(set(words)) / max(len(words), 1) * 100
    distinct_2 = len(set(bigrams)) / max(len(bigrams), 1) * 100
    
    # Unique text ratio
    unique_ratio = len(set(texts)) / max(len(texts), 1) * 100
    
    return {
        "distinct_1": distinct_1,
        "distinct_2": distinct_2,
        "unique_texts": unique_ratio
    }


def evaluate_model(
    model_path: str,
    prompts: List[str],
    device: str = "mps",
    n_generations: int = 100
) -> Dict:
    """Evaluate a model on sentiment generation."""
    logger.info(f"Evaluating {model_path}...")
    
    # Load model
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path)
    model.to(device)
    model.eval()
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Generate texts
    generated_texts = []
    for i in tqdm(range(n_generations), desc="Generating"):
        prompt = prompts[i % len(prompts)]
        
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=64).to(device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=20,
                temperature=0.8,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
            )
        
        text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Extract just the generated part (after prompt)
        if prompt in text:
            text = text[len(prompt):].strip()
        generated_texts.append(text)
    
    # Compute diversity
    diversity = compute_diversity_metrics(generated_texts)
    
    # Evaluate sentiment accuracy using classifier
    logger.info("Evaluating sentiment accuracy...")
    classifier = pipeline("sentiment-analysis", 
                         model="distilbert-base-uncased-finetuned-sst-2-english",
                         device=0 if device == "cuda" else -1)
    
    correct = 0
    for prompt, text in zip(prompts * (n_generations // len(prompts) + 1), generated_texts):
        # Determine expected sentiment from prompt
        if "positive" in prompt.lower():
            expected = "POSITIVE"
        else:
            expected = "NEGATIVE"
        
        # Classify generated text
        try:
            result = classifier(text[:512])[0]  # Truncate to classifier max length
            predicted = result["label"]
            
            if predicted == expected:
                correct += 1
        except:
            pass
    
    accuracy = (correct / n_generations) * 100
    
    # Sample outputs
    samples = generated_texts[:10]
    
    return {
        "accuracy": accuracy,
        "diversity": diversity,
        "samples": samples
    }


def main():
    output_dir = "results/sentiment_experiment/final_comparison"
    os.makedirs(output_dir, exist_ok=True)
    
    # Load prompts
    data_path = "results/sentiment_experiment/run_20251228_111010/data.json"
    with open(data_path) as f:
        data = json.load(f)
    
    # Create prompts from val data
    val_prompts = []
    for text, label in data["val"]:
        sentiment = "positive" if label == 1 else "negative"
        prompt = f"Write a {sentiment} review: "
        val_prompts.append(prompt)
    
    logger.info(f"Loaded {len(val_prompts)} validation prompts")
    
    # Evaluate all three models
    results = {}
    
    # 1. Baseline (untrained)
    logger.info("\n" + "="*60)
    logger.info("EVALUATING BASELINE")
    logger.info("="*60)
    results["baseline"] = evaluate_model(
        "facebook/opt-125m",
        val_prompts,
        n_generations=100
    )
    
    # 2. Fine-tuned
    logger.info("\n" + "="*60)
    logger.info("EVALUATING FINE-TUNED")
    logger.info("="*60)
    results["finetuned"] = evaluate_model(
        "results/sentiment_experiment/run_20251228_111010/sentiment_finetuned",
        val_prompts,
        n_generations=100
    )
    
    # 3. GALM
    logger.info("\n" + "="*60)
    logger.info("EVALUATING GALM")
    logger.info("="*60)
    results["galm"] = evaluate_model(
        "results/sentiment_experiment/galm_sentiment",
        val_prompts,
        n_generations=100
    )
    
    # Save results
    with open(os.path.join(output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    
    # Print comparison table
    logger.info("\n" + "="*60)
    logger.info("FINAL RESULTS")
    logger.info("="*60)
    
    print("\n")
    print("| Model | Accuracy | Distinct-1 | Distinct-2 | Unique Texts |")
    print("|-------|----------|------------|------------|--------------|")
    
    for name in ["baseline", "finetuned", "galm"]:
        r = results[name]
        print(f"| {name.capitalize():13} | {r['accuracy']:6.1f}% | {r['diversity']['distinct_1']:8.1f}% | {r['diversity']['distinct_2']:8.1f}% | {r['diversity']['unique_texts']:10.1f}% |")
    
    print("\n")
    
    # Print sample outputs
    for name in ["baseline", "finetuned", "galm"]:
        print(f"\n{name.upper()} SAMPLES:")
        print("-" * 60)
        for i, sample in enumerate(results[name]["samples"][:5], 1):
            print(f"{i}. {sample}")
    
    logger.info(f"\nFull results saved to: {output_dir}/results.json")


if __name__ == "__main__":
    main()

