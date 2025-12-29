#!/usr/bin/env python3
"""
Reproduce Classic Result: Fine-tuning on Sentiment Classification

Goal: Reproduce established finding that fine-tuning improves task performance
but reduces diversity.

Then we'll train GALM on the SAME data and show it maintains both.

Expected (from literature):
- Baseline OPT-125m: ~50-60% sentiment accuracy, high diversity
- Fine-tuned OPT-125m: ~85-90% sentiment accuracy, low diversity
- GALM (our contribution): ? accuracy, high diversity
"""

import os
import sys
import json
import torch
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import List, Tuple
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from transformers import (
    AutoModelForCausalLM, 
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_scheduler
)
from torch.optim import AdamW

import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def get_simple_sentiment_data(train_size=500, val_size=100):
    """
    Create simple, clear sentiment data.
    
    This is easier to train on and shows clear results.
    """
    positive_templates = [
        "This movie was {}",
        "I {} this film",
        "The movie was {}",
        "What a {} film",
        "Such a {} experience",
        "{} work by the cast",
        "I found it {}",
        "Absolutely {} performance",
    ]
    
    negative_templates = [
        "This movie was {}",
        "I {} this film",
        "The movie was {}",
        "What a {} film", 
        "Such a {} experience",
        "{} work by the cast",
        "I found it {}",
        "Absolutely {} performance",
    ]
    
    positive_words = [
        "amazing", "excellent", "wonderful", "brilliant", "fantastic",
        "great", "outstanding", "superb", "magnificent", "impressive",
        "loved", "enjoyed", "adored",
        "breathtaking", "stunning",
        "masterful", "phenomenal"
    ]
    
    negative_words = [
        "terrible", "awful", "horrible", "dreadful", "appalling",
        "bad", "poor", "weak", "disappointing", "mediocre",
        "hated", "disliked", "despised",
        "boring", "tedious",
        "amateurish", "unwatchable"
    ]
    
    # Generate positive examples
    positive_texts = []
    for i in range((train_size + val_size) // 2):
        template = positive_templates[i % len(positive_templates)]
        word = positive_words[i % len(positive_words)]
        text = template.format(word)
        positive_texts.append((text, 1))
    
    # Generate negative examples
    negative_texts = []
    for i in range((train_size + val_size) // 2):
        template = negative_templates[i % len(negative_templates)]
        word = negative_words[i % len(negative_words)]
        text = template.format(word)
        negative_texts.append((text, 0))
    
    # Combine and shuffle
    all_data = positive_texts + negative_texts
    np.random.shuffle(all_data)
    
    train_data = all_data[:train_size]
    val_data = all_data[train_size:train_size + val_size]
    
    logger.info(f"Created {len(train_data)} train, {len(val_data)} val examples")
    return train_data, val_data


def finetune_on_sentiment(
    model_name: str = "facebook/opt-125m",
    train_data: List[Tuple[str, int]] = None,
    val_data: List[Tuple[str, int]] = None,
    output_dir: str = "results/sentiment_baseline",
    n_epochs: int = 5,
    batch_size: int = 8,
    lr: float = 5e-5,
    device: str = "mps"
):
    """
    Fine-tune a language model on sentiment generation.
    
    Training format:
    Input: "Write a positive review: "
    Output: "This movie was amazing!"
    """
    logger.info(f"Fine-tuning {model_name} on sentiment task...")
    
    # Load model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.to(device)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Prepare training data
    train_texts = []
    for text, label in train_data:
        sentiment = "positive" if label == 1 else "negative"
        # Format: prompt + response
        full_text = f"Write a {sentiment} review: {text}"
        train_texts.append(full_text)
    
    val_texts = []
    for text, label in val_data:
        sentiment = "positive" if label == 1 else "negative"
        full_text = f"Write a {sentiment} review: {text}"
        val_texts.append(full_text)
    
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    
    n_steps = (len(train_texts) // batch_size) * n_epochs
    scheduler = get_scheduler(
        "linear",
        optimizer=optimizer,
        num_warmup_steps=n_steps // 10,
        num_training_steps=n_steps
    )
    
    metrics = {"train_loss": [], "val_loss": []}
    best_val_loss = float('inf')
    
    # Training loop
    for epoch in range(n_epochs):
        model.train()
        indices = np.random.permutation(len(train_texts))
        epoch_losses = []
        
        for i in tqdm(range(0, len(train_texts), batch_size), desc=f"Epoch {epoch+1}/{n_epochs}"):
            batch_indices = indices[i:i+batch_size]
            batch_texts = [train_texts[j] for j in batch_indices]
            
            inputs = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=64
            ).to(device)
            
            outputs = model(**inputs, labels=inputs["input_ids"])
            loss = outputs.loss
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            
            epoch_losses.append(loss.item())
        
        avg_train_loss = np.mean(epoch_losses)
        metrics["train_loss"].append(avg_train_loss)
        
        # Validation
        model.eval()
        val_losses = []
        
        with torch.no_grad():
            for i in range(0, len(val_texts), batch_size):
                batch_texts = val_texts[i:i+batch_size]
                
                inputs = tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=64
                ).to(device)
                
                outputs = model(**inputs, labels=inputs["input_ids"])
                val_losses.append(outputs.loss.item())
        
        avg_val_loss = np.mean(val_losses)
        metrics["val_loss"].append(avg_val_loss)
        
        logger.info(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.4f}, Val Loss = {avg_val_loss:.4f}")
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            logger.info(f"New best validation loss: {best_val_loss:.4f}")
    
    # Save model
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    
    # Save metrics
    with open(os.path.join(output_dir, "training_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    
    logger.info(f"Saved fine-tuned model to {output_dir}")
    
    return output_dir


def evaluate_sentiment_model(
    model_path: str,
    test_data: List[Tuple[str, int]],
    num_samples_per_prompt: int = 10,
    device: str = "mps"
):
    """
    Evaluate a model on sentiment task.
    
    Metrics:
    1. Accuracy: Does a classifier recognize the intended sentiment?
    2. Diversity: How varied are the outputs?
    """
    logger.info(f"Evaluating {model_path}...")
    
    # Load generation model
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path)
    model.to(device)
    model.eval()
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load sentiment classifier for accuracy measurement
    classifier_tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased-finetuned-sst-2-english")
    classifier = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased-finetuned-sst-2-english")
    classifier.to(device)
    classifier.eval()
    
    all_generations = []
    correct_predictions = 0
    total_predictions = 0
    
    # Test on subset
    for text, label in tqdm(test_data[:20], desc="Generating"):
        sentiment = "positive" if label == 1 else "negative"
        prompt = f"Write a {sentiment} review: "
        
        for _ in range(num_samples_per_prompt):
            inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(device)
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=20,
                    temperature=0.8,
                    do_sample=True,
                    pad_token_id=tokenizer.pad_token_id,
                )
            
            generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            # Remove prompt
            generated_text = generated_text.replace(prompt, "").strip()
            
            if generated_text:
                all_generations.append(generated_text)
                
                # Check if classifier recognizes sentiment
                cls_inputs = classifier_tokenizer(
                    generated_text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=512
                ).to(device)
                
                with torch.no_grad():
                    cls_outputs = classifier(**cls_inputs)
                    predicted_label = torch.argmax(cls_outputs.logits, dim=-1).item()
                
                if predicted_label == label:
                    correct_predictions += 1
                total_predictions += 1
    
    accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0
    
    # Diversity metrics
    unique_texts = len(set(all_generations))
    text_diversity = unique_texts / len(all_generations) if all_generations else 0
    
    all_words = " ".join(all_generations).split()
    unique_words = len(set(all_words))
    word_diversity = unique_words / len(all_words) if all_words else 0
    
    results = {
        "accuracy": accuracy,
        "text_diversity": text_diversity,
        "word_diversity": word_diversity,
        "num_generations": len(all_generations),
        "num_unique_texts": unique_texts,
        "sample_outputs": all_generations[:10]
    }
    
    return results


def run_complete_experiment(output_dir: str = "results/sentiment_experiment"):
    """
    Complete experiment:
    1. Generate sentiment data
    2. Fine-tune baseline
    3. Evaluate baseline
    4. Save results
    """
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(output_dir, f"run_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)
    
    # 1. Get data
    logger.info("="*60)
    logger.info("STEP 1: Creating sentiment dataset")
    logger.info("="*60)
    train_data, val_data = get_simple_sentiment_data(train_size=500, val_size=100)
    
    # Save data for reproducibility
    with open(os.path.join(run_dir, "data.json"), "w") as f:
        json.dump({
            "train": [[t, l] for t, l in train_data],
            "val": [[t, l] for t, l in val_data]
        }, f, indent=2)
    
    # 2. Train baseline
    logger.info("\n" + "="*60)
    logger.info("STEP 2: Fine-tuning baseline on sentiment")
    logger.info("="*60)
    
    baseline_dir = os.path.join(run_dir, "sentiment_finetuned")
    finetune_on_sentiment(
        model_name="facebook/opt-125m",
        train_data=train_data,
        val_data=val_data,
        output_dir=baseline_dir,
        n_epochs=5,
        batch_size=8,
        lr=5e-5
    )
    
    # 3. Evaluate both models
    logger.info("\n" + "="*60)
    logger.info("STEP 3: Evaluating models")
    logger.info("="*60)
    
    logger.info("\nEvaluating untrained baseline...")
    baseline_results = evaluate_sentiment_model(
        "facebook/opt-125m",
        val_data
    )
    
    logger.info("\nEvaluating fine-tuned model...")
    finetuned_results = evaluate_sentiment_model(
        baseline_dir,
        val_data
    )
    
    # 4. Save and display results
    results = {
        "baseline": baseline_results,
        "finetuned": finetuned_results
    }
    
    with open(os.path.join(run_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    
    # Print comparison
    print("\n" + "="*80)
    print("SENTIMENT TASK: Reproducing Classic Finding")
    print("="*80)
    print("\nExpected: Fine-tuning improves accuracy but reduces diversity")
    print("-"*80)
    print(f"{'Model':<20} {'Accuracy':<15} {'Text Diversity':<20} {'Word Diversity':<15}")
    print("-"*80)
    print(f"{'Baseline':<20} {baseline_results['accuracy']:<15.1%} {baseline_results['text_diversity']:<20.1%} {baseline_results['word_diversity']:<15.1%}")
    print(f"{'Fine-tuned':<20} {finetuned_results['accuracy']:<15.1%} {finetuned_results['text_diversity']:<20.1%} {finetuned_results['word_diversity']:<15.1%}")
    print("-"*80)
    
    # Calculate changes
    acc_change = (finetuned_results['accuracy'] - baseline_results['accuracy']) * 100
    div_change = (finetuned_results['text_diversity'] - baseline_results['text_diversity']) * 100
    
    print(f"\nChanges:")
    print(f"  Accuracy:   {acc_change:+.1f}%")
    print(f"  Diversity:  {div_change:+.1f}%")
    print("="*80)
    
    print("\n" + "="*80)
    print("SAMPLE OUTPUTS")
    print("="*80)
    
    print("\nBASELINE (Untrained):")
    for i, sample in enumerate(baseline_results["sample_outputs"][:3], 1):
        print(f"  {i}. {sample}")
    
    print("\nFINE-TUNED:")
    for i, sample in enumerate(finetuned_results["sample_outputs"][:3], 1):
        print(f"  {i}. {sample}")
    
    print("\n" + "="*80)
    print(f"Results saved to: {run_dir}")
    print("="*80)
    
    return run_dir


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="results/sentiment_experiment")
    args = parser.parse_args()
    
    run_complete_experiment(output_dir=args.output_dir)


if __name__ == "__main__":
    main()

