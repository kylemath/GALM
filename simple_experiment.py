#!/usr/bin/env python3
"""
GALM Simple Experiment

A simplified experiment to demonstrate the core adversarial training approach.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
import numpy as np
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

# More complex sentences
COMPLEX_SENTENCES = [
    "Artificial intelligence has made tremendous progress in recent years, with large language models demonstrating impressive capabilities.",
    "The concept of generative adversarial networks involves two neural networks competing with each other in a game-like setting.",
    "Climate change poses significant challenges to global ecosystems, with rising temperatures affecting biodiversity worldwide.",
    "The human brain contains approximately 86 billion neurons, forming a complex network that enables consciousness.",
    "Quantum computing leverages the principles of quantum mechanics to process information in ways that classical computers cannot.",
]

def setup_experiment(model_name="facebook/opt-125m", output_dir="results/simple_experiment"):
    """Set up the experiment with Creator and Judge models."""
    logger.info(f"Setting up experiment with model: {model_name}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load models
    logger.info("Loading Creator model")
    creator = AutoModelForCausalLM.from_pretrained(model_name)
    creator.train()
    
    logger.info("Loading Judge model")
    # For the judge, we'll use the same model but with a classification head
    judge_config = creator.config
    judge_config.num_labels = 2  # Binary: real vs. generated
    judge = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    judge.train()
    
    return creator, judge, tokenizer, output_dir

def generate_text(creator, tokenizer, prompt, max_length=128, temperature=1.0):
    """Generate text using the Creator model."""
    inputs = tokenizer(prompt, return_tensors="pt", padding=True, truncation=True)
    
    with torch.no_grad():
        outputs = creator.generate(
            **inputs,
            max_new_tokens=50,
            do_sample=True,
            temperature=temperature,
            pad_token_id=tokenizer.pad_token_id
        )
    
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return generated_text

def train_judge(judge, tokenizer, real_texts, generated_texts, lr=1e-5):
    """Train the Judge model to distinguish real from generated text."""
    # Prepare inputs
    all_texts = real_texts + generated_texts
    labels = [1] * len(real_texts) + [0] * len(generated_texts)
    
    # Shuffle
    combined = list(zip(all_texts, labels))
    random.shuffle(combined)
    all_texts, labels = zip(*combined)
    
    # Tokenize
    inputs = tokenizer(all_texts, return_tensors="pt", padding=True, truncation=True)
    labels = torch.tensor(labels)
    
    # Train
    judge.zero_grad()
    outputs = judge(**inputs, labels=labels)
    loss = outputs.loss
    loss.backward()
    
    # Simple update (without optimizer for simplicity)
    with torch.no_grad():
        for param in judge.parameters():
            if param.grad is not None:
                param -= lr * param.grad
    
    return loss.item()

def evaluate_judge(judge, tokenizer, real_texts, generated_texts):
    """Evaluate the Judge model."""
    all_texts = real_texts + generated_texts
    labels = [1] * len(real_texts) + [0] * len(generated_texts)
    
    # Tokenize
    inputs = tokenizer(all_texts, return_tensors="pt", padding=True, truncation=True)
    
    # Evaluate
    with torch.no_grad():
        outputs = judge(**inputs)
        logits = outputs.logits
        probs = F.softmax(logits, dim=-1)
        predictions = torch.argmax(probs, dim=-1)
    
    # Calculate accuracy
    accuracy = (predictions == torch.tensor(labels)).float().mean().item()
    
    # Calculate scores for generated text
    gen_scores = probs[:len(generated_texts), 1].tolist()  # Probability of being real
    
    return accuracy, gen_scores

def train_reinforce(creator, judge, tokenizer, prompts, lr=1e-6):
    """Train the Creator model using REINFORCE."""
    creator.train()
    
    # Generate text token by token to track probabilities
    generated_texts = []
    log_probs = []
    
    for prompt in prompts:
        # Tokenize prompt
        input_ids = tokenizer.encode(prompt, return_tensors="pt")
        
        # Keep track of the log probabilities
        sequence_log_probs = []
        
        # Generate text token by token
        for _ in range(30):  # Generate 30 tokens
            with torch.no_grad():
                outputs = creator(input_ids=input_ids)
                logits = outputs.logits[:, -1, :] / 0.8  # Temperature
            
            # Sample from the distribution
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Get log probability of the sampled token
            log_prob = F.log_softmax(logits, dim=-1).gather(1, next_token)
            sequence_log_probs.append(log_prob.item())
            
            # Update input_ids
            input_ids = torch.cat([input_ids, next_token], dim=1)
            
            # Stop if we generated an EOS token
            if next_token.item() == tokenizer.eos_token_id:
                break
        
        # Decode the generated text
        generated_text = tokenizer.decode(input_ids[0], skip_special_tokens=True)
        generated_texts.append(generated_text)
        log_probs.append(torch.tensor(sequence_log_probs))
    
    # Evaluate generated texts with Judge
    inputs = tokenizer(generated_texts, return_tensors="pt", padding=True, truncation=True)
    with torch.no_grad():
        outputs = judge(**inputs)
        logits = outputs.logits
        probs = F.softmax(logits, dim=-1)
    
    # Get rewards (probability of being real according to Judge)
    rewards = probs[:, 1]  # Probability of being real
    
    # Calculate loss and update Creator
    creator.zero_grad()
    policy_loss = 0
    
    for i in range(len(log_probs)):
        # Use the reward as the advantage
        advantage = rewards[i]
        
        # Calculate policy loss for each token
        for log_prob in log_probs[i]:
            policy_loss -= log_prob * advantage
    
    # Backpropagate
    policy_loss.backward()
    
    # Simple update (without optimizer for simplicity)
    with torch.no_grad():
        for param in creator.parameters():
            if param.grad is not None:
                param -= lr * param.grad
    
    return generated_texts, rewards.tolist()

def run_experiment(
    model_name="facebook/opt-125m",
    n_steps=5,
    output_dir="results/simple_experiment"
):
    """Run the simplified experiment."""
    logger.info(f"Running experiment with {model_name} for {n_steps} steps")
    
    # Set up experiment
    creator, judge, tokenizer, output_dir = setup_experiment(model_name, output_dir)
    
    # Prepare data
    train_sentences = SAMPLE_SENTENCES + COMPLEX_SENTENCES
    eval_sentences = SAMPLE_SENTENCES[:2] + COMPLEX_SENTENCES[:2]
    
    # Experiment loop
    results = {
        "steps": [],
        "judge_loss": [],
        "judge_accuracy": [],
        "generated_texts": [],
        "rewards": []
    }
    
    for step in tqdm(range(n_steps), desc="Training"):
        # Generate texts
        prompts = ["Generate a creative sentence:"] * 2
        generated_texts = [generate_text(creator, tokenizer, prompt) for prompt in prompts]
        
        # Train judge
        real_batch = random.sample(train_sentences, 2)
        judge_loss = train_judge(judge, tokenizer, real_batch, generated_texts)
        
        # Evaluate judge
        accuracy, _ = evaluate_judge(judge, tokenizer, eval_sentences, generated_texts)
        
        # Train creator with REINFORCE
        new_prompts = ["Write a sentence:"] * 2
        gen_texts, rewards = train_reinforce(creator, judge, tokenizer, new_prompts)
        
        # Log results
        logger.info(f"Step {step+1}/{n_steps}:")
        logger.info(f"  Judge Loss: {judge_loss:.4f}, Accuracy: {accuracy:.4f}")
        logger.info(f"  Generated: {gen_texts[0]}")
        logger.info(f"  Reward: {rewards[0]:.4f}")
        
        # Save results
        results["steps"].append(step)
        results["judge_loss"].append(judge_loss)
        results["judge_accuracy"].append(accuracy)
        results["generated_texts"].append(gen_texts)
        results["rewards"].append(rewards)
    
    # Save results
    with open(os.path.join(output_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"Experiment completed. Results saved to {output_dir}/results.json")
    return results

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run a simplified GALM experiment")
    parser.add_argument("--model", type=str, default="facebook/opt-125m", help="Model to use")
    parser.add_argument("--steps", type=int, default=5, help="Number of training steps")
    parser.add_argument("--output_dir", type=str, default="results/simple_experiment", help="Output directory")
    
    args = parser.parse_args()
    
    run_experiment(args.model, args.steps, args.output_dir) 