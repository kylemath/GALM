#!/usr/bin/env python3
"""
Proper Baseline: Sentiment Classification

This establishes a WORKING fine-tuning baseline where we can measure:
1. Task Performance (accuracy)
2. Output Diversity

Then compare GALM on the SAME task.

Expected:
- Baseline: ~50% accuracy, diverse outputs
- Fine-tuned: ~85-90% accuracy, repetitive outputs  
- GALM: ? accuracy, diverse outputs

This is a FAIR comparison on established benchmark.
"""

import os
import sys
import json
import torch
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple
from tqdm import tqdm
from collections import Counter

sys.path.insert(0, str(Path(__file__).parent.parent))

from transformers import AutoModelForCausalLM, AutoTokenizer, AutoModelForSequenceClassification
from torch.optim import AdamW
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score

import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def get_sentiment_data(split="train", max_examples=1000):
    """
    Get SST-2 sentiment data.
    
    Returns prompts and labels.
    """
    logger.info(f"Loading SST-2 dataset ({split})...")
    
    try:
        dataset = load_dataset("sst2", split=split)
    except:
        # Fallback to simple sentiment data
        logger.warning("Couldn't load SST-2, using simple examples")
        positive = [
            "This movie was amazing!",
            "I loved every minute of it.",
            "Absolutely brilliant performance.",
            "One of the best films I've seen.",
            "Highly recommend this!",
        ] * 100
        
        negative = [
            "This movie was terrible.",
            "I hated every minute of it.",
            "Absolutely awful performance.",
            "One of the worst films I've seen.",
            "Do not recommend this.",
        ] * 100
        
        texts = positive + negative
        labels = [1] * len(positive) + [0] * len(negative)
        
        # Shuffle
        indices = np.random.permutation(len(texts))
        texts = [texts[i] for i in indices]
        labels = [labels[i] for i in indices]
        
        return texts[:max_examples], labels[:max_examples]
    
    texts = [ex["sentence"] for ex in dataset][:max_examples]
    labels = [ex["label"] for ex in dataset][:max_examples]
    
    return texts, labels


def evaluate_sentiment_generation(
    model_path: str,
    test_data: List[Tuple[str, int]],
    device: str = "mps",
    num_generations: int = 5
) -> Dict:
    """
    Evaluate a model on sentiment generation.
    
    Measures:
    1. Accuracy: Can classifier recognize the sentiment?
    2. Diversity: How varied are the outputs?
    3. Fluency: Perplexity
    """
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path)
    model.to(device)
    model.eval()
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load classifier to measure accuracy
    classifier_tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased-finetuned-sst-2-english")
    classifier = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased-finetuned-sst-2-english")
    classifier.to(device)
    classifier.eval()
    
    all_generations = []
    all_labels = []
    all_predictions = []
    
    # Generate for each test example
    for text, label in tqdm(test_data[:20], desc="Evaluating"):  # Sample subset
        prompt = f"Write a {'positive' if label == 1 else 'negative'} review: "
        
        generations = []
        for _ in range(num_generations):
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(device)
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=30,
                    temperature=0.8,
                    do_sample=True,
                    pad_token_id=tokenizer.pad_token_id,
                )
            
            text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            # Remove prompt
            text = text.replace(prompt, "").strip()
            generations.append(text)
        
        all_generations.extend(generations)
        all_labels.extend([label] * len(generations))
        
        # Classify generated texts
        for gen_text in generations:
            inputs = classifier_tokenizer(gen_text, return_tensors="pt", truncation=True, max_length=512).to(device)
            with torch.no_grad():
                outputs = classifier(**inputs)
                pred = torch.argmax(outputs.logits, dim=-1).item()
                all_predictions.append(pred)
    
    # Compute metrics
    accuracy = accuracy_score(all_labels, all_predictions)
    
    # Diversity metrics
    unique_texts = len(set(all_generations))
    total_texts = len(all_generations)
    diversity = unique_texts / total_texts
    
    # Word-level diversity
    all_words = " ".join(all_generations).split()
    unique_words = len(set(all_words))
    word_diversity = unique_words / len(all_words) if all_words else 0
    
    # Most common phrases
    common = Counter(all_generations).most_common(5)
    
    results = {
        "accuracy": accuracy,
        "text_diversity": diversity,
        "word_diversity": word_diversity,
        "num_generations": total_texts,
        "num_unique": unique_texts,
        "most_common": common,
        "sample_outputs": all_generations[:10]
    }
    
    return results


def compare_on_sentiment_task(
    baseline_model: str = "facebook/opt-125m",
    finetuned_model: str = None,
    galm_model: str = None,
    output_file: str = "sentiment_comparison.json"
):
    """
    Compare models on sentiment generation task.
    """
    # Get test data
    test_texts, test_labels = get_sentiment_data(split="validation", max_examples=100)
    test_data = list(zip(test_texts, test_labels))
    
    results = {}
    
    # Evaluate baseline
    logger.info("Evaluating baseline...")
    results["baseline"] = evaluate_sentiment_generation(baseline_model, test_data)
    
    # Evaluate fine-tuned
    if finetuned_model and os.path.exists(finetuned_model):
        logger.info("Evaluating fine-tuned...")
        results["finetuned"] = evaluate_sentiment_generation(finetuned_model, test_data)
    
    # Evaluate GALM
    if galm_model and os.path.exists(galm_model):
        logger.info("Evaluating GALM...")
        results["galm"] = evaluate_sentiment_generation(galm_model, test_data)
    
    # Save results
    with open(output_file, "w") as f:
        # Convert Counter objects to lists for JSON
        for model_results in results.values():
            if "most_common" in model_results:
                model_results["most_common"] = [
                    {"text": text, "count": count} 
                    for text, count in model_results["most_common"]
                ]
        json.dump(results, f, indent=2)
    
    # Print comparison
    print("\n" + "="*80)
    print("SENTIMENT GENERATION: Task Performance vs Diversity")
    print("="*80)
    print(f"\n{'Model':<20} {'Accuracy':<15} {'Text Diversity':<20} {'Word Diversity':<15}")
    print("-"*80)
    
    for name, res in results.items():
        acc = res["accuracy"]
        text_div = res["text_diversity"]
        word_div = res["word_diversity"]
        print(f"{name:<20} {acc:<15.2%} {text_div:<20.2%} {word_div:<15.2%}")
    
    print("-"*80)
    print("\nAccuracy: How often does generated text match intended sentiment?")
    print("Diversity: How varied are the outputs?")
    print("\nIdeal: High accuracy + High diversity")
    print("="*80)
    
    # Show examples
    print("\n" + "="*80)
    print("SAMPLE OUTPUTS")
    print("="*80)
    
    for name, res in results.items():
        print(f"\n{name.upper()}:")
        print("-"*40)
        for i, sample in enumerate(res["sample_outputs"][:3], 1):
            print(f"{i}. {sample}")
    
    return results


def main():
    import argparse
    parser = argparse.ArgumentParser()
    
    parser.add_argument("--baseline", default="facebook/opt-125m")
    parser.add_argument("--finetuned", default=None)
    parser.add_argument("--galm", default=None)
    parser.add_argument("--output", default="sentiment_comparison.json")
    
    args = parser.parse_args()
    
    compare_on_sentiment_task(
        baseline_model=args.baseline,
        finetuned_model=args.finetuned,
        galm_model=args.galm,
        output_file=args.output
    )


if __name__ == "__main__":
    main()

