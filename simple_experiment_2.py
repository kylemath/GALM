#!/usr/bin/env python3
"""
GALM Simple Experiment 2

A very simplified experiment to demonstrate the concept without requiring backpropagation.
"""

import os
import torch
import torch.nn.functional as F
import random
import json
import logging
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Sample sentences for testing
SAMPLE_SENTENCES = [
    "The quick brown fox jumps over the lazy dog.",
    "To be or not to be, that is the question.",
    "All that glitters is not gold.",
    "The early bird catches the worm.",
    "A picture is worth a thousand words.",
    "You can't teach an old dog new tricks.",
    "Actions speak louder than words.",
    "Curiosity killed the cat.",
    "Hope for the best, prepare for the worst.",
    "Better late than never.",
]

def setup_experiment(model_name="facebook/opt-125m", output_dir="results/simple_experiment_2"):
    """Set up the experiment with Creator and Judge models."""
    logger.info(f"Setting up experiment with model: {model_name}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load Creator model (for text generation)
    logger.info("Loading Creator model")
    creator = AutoModelForCausalLM.from_pretrained(model_name)
    creator.eval()  # Keep in eval mode for inference only
    
    # Load Judge model (for classification)
    logger.info("Loading Judge model")
    judge = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    judge.eval()  # Keep in eval mode initially
    
    return creator, judge, tokenizer, output_dir

def generate_text(creator, tokenizer, prompt, max_new_tokens=50, temperature=1.0):
    """Generate text using the Creator model."""
    inputs = tokenizer(prompt, return_tensors="pt")
    
    with torch.no_grad():
        outputs = creator.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            pad_token_id=tokenizer.pad_token_id
        )
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return generated_text

def score_texts(judge, tokenizer, texts):
    """Score texts using the Judge model."""
    inputs = tokenizer(texts, return_tensors="pt", padding=True, truncation=True)
    
    with torch.no_grad():
        outputs = judge(**inputs)
        logits = outputs.logits
        probs = F.softmax(logits, dim=-1)
    
    # Get the probability for the "real" class (index 1)
    scores = probs[:, 1].tolist()
    return scores

def run_simple_experiment(
    model_name="facebook/opt-125m",
    n_steps=5,
    output_dir="results/simple_experiment_2"
):
    """Run a simplified conceptual experiment."""
    logger.info(f"Running experiment with {model_name} for {n_steps} steps")
    
    # Set up experiment
    creator, judge, tokenizer, output_dir = setup_experiment(model_name, output_dir)
    
    # Experiment loop
    results = {
        "steps": [],
        "scores": [],
        "best_prompt": "",
        "best_score": 0.0,
        "best_text": ""
    }
    
    # Define a set of prompts with varying styles
    prompt_templates = [
        "Write a simple sentence: ",
        "Write a creative sentence: ",
        "Write a poetic sentence: ",
        "Write a factual sentence: ",
        "Write a descriptive sentence: "
    ]
    
    for step in tqdm(range(n_steps), desc="Exploring"):
        # Try different prompts
        all_texts = []
        prompt_used = []
        
        # Generate text with different prompts
        for template in prompt_templates:
            generated = generate_text(creator, tokenizer, template, max_new_tokens=30)
            all_texts.append(generated)
            prompt_used.append(template)
        
        # Add some real sentences for comparison
        all_texts.extend(random.sample(SAMPLE_SENTENCES, 3))
        
        # Score all texts (both generated and real)
        scores = score_texts(judge, tokenizer, all_texts)
        
        # Identify the best scoring generated text
        generated_scores = scores[:len(prompt_templates)]
        best_idx = generated_scores.index(max(generated_scores))
        best_prompt = prompt_used[best_idx]
        best_text = all_texts[best_idx]
        best_score = generated_scores[best_idx]
        
        # Compare with real text scores
        real_scores = scores[len(prompt_templates):]
        avg_real_score = sum(real_scores) / len(real_scores)
        
        # Log results
        logger.info(f"Step {step+1}/{n_steps}:")
        logger.info(f"  Best prompt: {best_prompt}")
        logger.info(f"  Best text: {best_text}")
        logger.info(f"  Best score: {best_score:.4f} (Avg real: {avg_real_score:.4f})")
        
        # Save results
        results["steps"].append(step)
        results["scores"].append({
            "generated": generated_scores,
            "real": real_scores,
            "best_score": best_score,
            "avg_real": avg_real_score
        })
        
        # Track the best overall
        if best_score > results["best_score"]:
            results["best_prompt"] = best_prompt
            results["best_score"] = best_score
            results["best_text"] = best_text
    
    # Generate final examples with the best prompt
    final_examples = []
    for _ in range(5):
        text = generate_text(creator, tokenizer, results["best_prompt"], max_new_tokens=30)
        final_examples.append(text)
    
    # Save results
    results["final_examples"] = final_examples
    with open(os.path.join(output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"Experiment completed. Results saved to {output_dir}/results.json")
    logger.info("Final examples using best prompt:")
    for i, example in enumerate(final_examples):
        logger.info(f"  {i+1}. {example}")
    
    return results

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run a simplified GALM concept experiment")
    parser.add_argument("--model", type=str, default="facebook/opt-125m", help="Model to use")
    parser.add_argument("--steps", type=int, default=5, help="Number of steps")
    parser.add_argument("--output_dir", type=str, default="results/simple_experiment_2", help="Output directory")
    
    args = parser.parse_args()
    
    run_simple_experiment(args.model, args.steps, args.output_dir) 