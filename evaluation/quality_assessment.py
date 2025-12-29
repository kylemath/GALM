#!/usr/bin/env python3
"""
Quality Assessment for GALM

Measures what standard training methods are GOOD at:
- Perplexity (fluency)
- Output quality
- Coherence

Hypothesis: Standard training reduces diversity but improves quality/fluency.
Question: Can GALM maintain diversity WITHOUT sacrificing quality?
"""

import os
import sys
import argparse
import torch
import numpy as np
from pathlib import Path
from typing import List, Dict
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from transformers import AutoModelForCausalLM, AutoTokenizer
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def calculate_perplexity(texts: List[str], model_path: str, device: str = "mps") -> float:
    """
    Calculate perplexity (lower = more fluent/natural).
    
    Standard training usually improves this (makes text more fluent).
    """
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path)
    model.to(device)
    model.eval()
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    total_loss = 0
    total_tokens = 0
    
    with torch.no_grad():
        for text in texts:
            inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(device)
            
            # Get loss
            outputs = model(**inputs, labels=inputs["input_ids"])
            loss = outputs.loss
            
            # Count tokens
            num_tokens = inputs["input_ids"].size(1)
            
            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens
    
    # Cleanup
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    
    avg_loss = total_loss / total_tokens
    perplexity = np.exp(avg_loss)
    
    return perplexity


def assess_output_quality(text: str) -> Dict[str, float]:
    """
    Heuristic quality metrics:
    - Average sentence length (too short = fragmented)
    - Repetition rate
    - Punctuation usage
    """
    # Split by periods (rough sentence splitting)
    sentences = [s.strip() for s in text.split('.') if s.strip()]
    
    if not sentences:
        return {
            "avg_sentence_length": 0,
            "repetition_rate": 1.0,
            "num_sentences": 0
        }
    
    # Average sentence length
    words = text.split()
    avg_sent_len = len(words) / len(sentences) if sentences else 0
    
    # Repetition rate (what % of bigrams are repeated?)
    bigrams = [f"{words[i]} {words[i+1]}" for i in range(len(words)-1)]
    unique_bigrams = len(set(bigrams))
    repetition_rate = 1 - (unique_bigrams / len(bigrams)) if bigrams else 0
    
    return {
        "avg_sentence_length": avg_sent_len,
        "repetition_rate": repetition_rate,
        "num_sentences": len(sentences)
    }


def generate_quality_samples(
    model_path: str,
    prompts: List[str],
    num_samples: int = 10,
    max_new_tokens: int = 50,
    device: str = "mps"
) -> List[str]:
    """Generate samples for quality assessment."""
    
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path)
    model.to(device)
    model.eval()
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    generated = []
    
    with torch.no_grad():
        for prompt in prompts[:num_samples]:
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=64).to(device)
            
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.8,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
            )
            
            text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            generated.append(text)
    
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    
    return generated


def compare_quality(
    baseline_model: str = "facebook/opt-125m",
    models_dict: Dict[str, str] = None,
    output_file: str = "quality_comparison.txt"
):
    """
    Compare quality metrics across models.
    
    Key hypothesis: Standard training reduces diversity but improves quality.
    """
    
    if models_dict is None:
        return
    
    # Test prompts
    prompts = [
        "Write a creative sentence: ",
        "Express a thought: ",
        "Describe something: ",
        "Create a metaphor: ",
        "Write a saying: ",
        "Compose a line: ",
        "Tell a story: ",
        "Share wisdom: ",
        "Imagine a scene: ",
        "Craft a question: ",
    ]
    
    # Reference texts for perplexity (common English text)
    reference_texts = [
        "The quick brown fox jumps over the lazy dog.",
        "Time flies like an arrow; fruit flies like a banana.",
        "To be or not to be, that is the question.",
        "All that glitters is not gold.",
        "Actions speak louder than words.",
        "A journey of a thousand miles begins with a single step.",
        "Knowledge is power.",
        "The pen is mightier than the sword.",
        "Where there's a will, there's a way.",
        "Practice makes perfect.",
    ]
    
    results = {}
    
    # Evaluate each model
    for name, model_path in models_dict.items():
        logger.info(f"\n{'='*60}")
        logger.info(f"Evaluating: {name}")
        logger.info(f"{'='*60}")
        
        # Generate samples
        logger.info("Generating samples...")
        samples = generate_quality_samples(model_path, prompts)
        
        # Calculate perplexity on reference texts
        logger.info("Calculating perplexity...")
        perplexity = calculate_perplexity(reference_texts, model_path)
        
        # Quality metrics on generated samples
        logger.info("Assessing output quality...")
        quality_scores = [assess_output_quality(s) for s in samples]
        
        avg_quality = {
            "avg_sentence_length": np.mean([q["avg_sentence_length"] for q in quality_scores]),
            "repetition_rate": np.mean([q["repetition_rate"] for q in quality_scores]),
            "num_sentences": np.mean([q["num_sentences"] for q in quality_scores]),
        }
        
        results[name] = {
            "perplexity": perplexity,
            "quality": avg_quality,
            "samples": samples[:3]  # Save a few examples
        }
    
    # Print comparison
    print("\n" + "="*80)
    print("QUALITY COMPARISON: What are standard methods GOOD at?")
    print("="*80)
    
    print("\n" + "-"*80)
    print(f"{'Model':<20} {'Perplexity':<15} {'Avg Sent Len':<15} {'Repetition':<15}")
    print("-"*80)
    
    for name, res in results.items():
        perp = res["perplexity"]
        sent_len = res["quality"]["avg_sentence_length"]
        rep = res["quality"]["repetition_rate"]
        
        print(f"{name:<20} {perp:<15.2f} {sent_len:<15.2f} {rep:<15.2%}")
    
    print("-"*80)
    print("\nPerplexity: LOWER is better (more fluent)")
    print("Repetition: LOWER is better (less repetitive)")
    print("="*80)
    
    # Print sample outputs
    with open(output_file, "w") as f:
        f.write("="*80 + "\n")
        f.write("SAMPLE OUTPUTS COMPARISON\n")
        f.write("="*80 + "\n\n")
        
        for name, res in results.items():
            f.write(f"\n{'='*80}\n")
            f.write(f"{name}\n")
            f.write(f"{'='*80}\n")
            f.write(f"Perplexity: {res['perplexity']:.2f}\n\n")
            
            for i, sample in enumerate(res["samples"], 1):
                f.write(f"Sample {i}:\n")
                f.write(f"{sample}\n\n")
    
    logger.info(f"\nDetailed outputs saved to {output_file}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Compare quality across GALM models")
    
    parser.add_argument("--baseline", type=str, default="facebook/opt-125m")
    parser.add_argument("--random_reward", type=str, default=None)
    parser.add_argument("--finetune", type=str, default=None)
    parser.add_argument("--galm", type=str, default=None)
    parser.add_argument("--output", type=str, default="quality_comparison.txt")
    
    args = parser.parse_args()
    
    models = {"Baseline": args.baseline}
    
    if args.random_reward:
        models["Random Reward"] = args.random_reward
    if args.finetune:
        models["Standard Finetune"] = args.finetune
    if args.galm:
        models["GALM"] = args.galm
    
    compare_quality(models_dict=models, output_file=args.output)


if __name__ == "__main__":
    main()

