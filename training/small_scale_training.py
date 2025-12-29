#!/usr/bin/env python3
"""
GALM Small-Scale Adversarial Training

This script implements a small-scale, end-to-end adversarial training loop
for the GALM project, focusing on validating the training process before
scaling up to larger models and datasets.
"""

import os
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import json
import logging
import time
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import tqdm
from typing import Dict, List, Tuple, Union, Optional, Any

from transformers import (
    AutoModelForCausalLM, 
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_scheduler
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("small_scale_training.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class SmallCreator(nn.Module):
    """A wrapper for the Creator LLM with proper gradient flow tracking."""
    
    def __init__(
        self,
        model_name: str,
        device: Optional[torch.device] = None,
        max_length: int = 128
    ):
        """Initialize the Creator model."""
        super().__init__()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Initializing Creator model ({model_name}) on {self.device}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            logger.info("Setting pad_token to eos_token for Creator")
        
        # Load LLM model
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.to(self.device)
        self.max_length = max_length
        logger.info(f"Creator model loaded: {self.model.__class__.__name__}")
        
    def generate(
        self,
        prompts: Union[str, List[str]],
        max_new_tokens: int = 32,
        temperature: float = 1.0,
        do_sample: bool = True
    ) -> List[str]:
        """Generate text without tracking gradients."""
        # Ensure we have a list of prompts
        if isinstance(prompts, str):
            prompts = [prompts]
        
        # Tokenize prompts
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length - max_new_tokens
        ).to(self.device)
        
        # Generate text
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.pad_token_id
            )
        
        # Decode outputs
        texts = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        return texts

    def generate_with_gradients(
        self,
        prompts: Union[str, List[str]],
        max_new_tokens: int = 32,
        temperature: float = 1.0
    ) -> Tuple[List[str], torch.Tensor]:
        """Generate text and return the token probabilities with gradient tracking."""
        # Ensure we have a list of prompts
        if isinstance(prompts, str):
            prompts = [prompts]
        
        # Tokenize prompts
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length - max_new_tokens
        ).to(self.device)
        
        # Get input IDs from prompt
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        batch_size = input_ids.shape[0]
        
        # Storage for token probabilities and full sequence
        token_log_probs = []
        current_ids = input_ids
        current_mask = attention_mask
        
        # Generate tokens one by one
        for _ in range(max_new_tokens):
            # Forward pass to get next token probabilities
            outputs = self.model(
                input_ids=current_ids,
                attention_mask=current_mask
            )
            
            # Get logits for the last token
            logits = outputs.logits[:, -1, :] / temperature
            
            # Apply softmax to get probabilities
            probs = F.softmax(logits, dim=-1)
            
            # Sample from the distribution
            next_token_id = torch.multinomial(probs, num_samples=1)
            
            # Calculate log probability of sampled token (keep the gradient graph)
            log_probs = F.log_softmax(logits, dim=-1)
            token_log_prob = torch.gather(log_probs, 1, next_token_id)
            token_log_probs.append(token_log_prob)
            
            # Update sequence with new token
            current_ids = torch.cat([current_ids, next_token_id], dim=1)
            
            # Update attention mask
            token_mask = torch.ones_like(next_token_id)
            current_mask = torch.cat([current_mask, token_mask], dim=1)
            
            # Stop if EOS token is generated in all sequences
            if (next_token_id == self.tokenizer.eos_token_id).all():
                break
        
        # Convert token log probs to tensor [batch_size, seq_len]
        token_log_probs = torch.cat(token_log_probs, dim=1)
        
        # Decode the complete sequences
        generated_texts = self.tokenizer.batch_decode(current_ids, skip_special_tokens=True)
        
        return generated_texts, token_log_probs

class SmallJudge(nn.Module):
    """A wrapper for the Judge model."""
    
    def __init__(
        self,
        model_name: str,
        device: Optional[torch.device] = None,
        max_length: int = 128
    ):
        """Initialize the Judge model."""
        super().__init__()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Initializing Judge model ({model_name}) on {self.device}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            logger.info("Setting pad_token to eos_token for Judge")
        
        # Load model with classification head
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name, 
            num_labels=2,  # Binary classification (real vs. generated)
        )
        self.model.to(self.device)
        self.max_length = max_length
        logger.info(f"Judge model loaded: {self.model.__class__.__name__}")
    
    def score(
        self,
        texts: Union[str, List[str]]
    ) -> torch.Tensor:
        """Score texts with probability of being real."""
        # Ensure we have a list of texts
        if isinstance(texts, str):
            texts = [texts]
        
        # Tokenize texts
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length
        ).to(self.device)
        
        # Get scores
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probs = F.softmax(logits, dim=1)
            # Return probability of being real (class 1)
            scores = probs[:, 1]
        
        return scores
    
    def train_step(
        self,
        real_texts: List[str],
        generated_texts: List[str],
        optimizer: torch.optim.Optimizer,
        label_smoothing: float = 0.0
    ) -> float:
        """Train the Judge model on real vs. generated texts.
        
        Args:
            real_texts: List of real text examples
            generated_texts: List of generated text examples
            optimizer: Optimizer for model parameters
            label_smoothing: Label smoothing factor (0.0 = no smoothing, 0.1 = 10% smoothing)
                           Helps prevent overconfident predictions.
        """
        # Prepare data
        texts = real_texts + generated_texts
        # Real texts labeled as 1, generated as 0
        labels = torch.cat([
            torch.ones(len(real_texts), dtype=torch.long),
            torch.zeros(len(generated_texts), dtype=torch.long)
        ]).to(self.device)
        
        # Shuffle data
        indices = torch.randperm(len(texts))
        texts = [texts[i] for i in indices]
        labels = labels[indices]
        
        # Tokenize texts
        inputs = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length
        ).to(self.device)
        
        # Forward pass
        self.model.train()
        optimizer.zero_grad()
        
        # Get model outputs
        outputs = self.model(**inputs)
        logits = outputs.logits
        
        # Apply label smoothing via cross-entropy loss
        if label_smoothing > 0:
            # Create soft labels: smooth toward uniform distribution
            num_classes = logits.size(-1)
            smooth_labels = torch.zeros_like(logits).scatter_(
                1, labels.unsqueeze(1), 1.0
            )
            smooth_labels = smooth_labels * (1 - label_smoothing) + label_smoothing / num_classes
            loss = F.cross_entropy(logits, smooth_labels.argmax(dim=1))
        else:
            loss = F.cross_entropy(logits, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        return loss.item()

def create_sample_dataset(size: int = 100) -> List[str]:
    """Create a sample dataset of text."""
    # English proverbs and common sentences
    samples = [
        "The early bird catches the worm.",
        "Actions speak louder than words.",
        "Don't count your chickens before they hatch.",
        "A picture is worth a thousand words.",
        "All good things must come to an end.",
        "The pen is mightier than the sword.",
        "When in Rome, do as the Romans do.",
        "Don't put all your eggs in one basket.",
        "Time waits for no one.",
        "Two wrongs don't make a right.",
        "The grass is always greener on the other side.",
        "Fortune favors the bold.",
        "Practice makes perfect.",
        "You can't teach an old dog new tricks.",
        "Curiosity killed the cat.",
        "All's well that ends well.",
        "Better late than never.",
        "Rome wasn't built in a day.",
        "Knowledge is power.",
        "The apple doesn't fall far from the tree."
    ]
    
    # Create a dataset by repeating samples
    if size <= len(samples):
        return samples[:size]
    else:
        repeats = size // len(samples) + 1
        return (samples * repeats)[:size]

def plot_training_metrics(metrics: Dict, save_path: str):
    """Plot training metrics."""
    fig, axs = plt.subplots(2, 2, figsize=(12, 10))
    
    # Plot creator rewards
    if "creator_rewards" in metrics and len(metrics["creator_rewards"]) > 0:
        axs[0, 0].plot(metrics["creator_rewards"])
        axs[0, 0].set_title("Creator Rewards")
        axs[0, 0].set_xlabel("Steps")
        axs[0, 0].set_ylabel("Reward")
    
    # Plot judge loss
    if "judge_losses" in metrics and len(metrics["judge_losses"]) > 0:
        axs[0, 1].plot(metrics["judge_losses"])
        axs[0, 1].set_title("Judge Loss")
        axs[0, 1].set_xlabel("Steps")
        axs[0, 1].set_ylabel("Loss")
    
    # Plot judge accuracy
    if "judge_accuracy" in metrics and len(metrics["judge_accuracy"]) > 0:
        axs[1, 0].plot(metrics["judge_accuracy"])
        axs[1, 0].set_title("Judge Accuracy")
        axs[1, 0].set_xlabel("Steps")
        axs[1, 0].set_ylabel("Accuracy")
    
    # Plot KL divergence if available
    if "kl_divergence" in metrics and len(metrics["kl_divergence"]) > 0:
        axs[1, 1].plot(metrics["kl_divergence"])
        axs[1, 1].set_title("KL Divergence")
        axs[1, 1].set_xlabel("Steps")
        axs[1, 1].set_ylabel("KL")
    
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close(fig)

def calculate_accuracy(predictions: torch.Tensor, labels: torch.Tensor) -> float:
    """Calculate accuracy from predictions and labels."""
    return (predictions.argmax(dim=1) == labels).float().mean().item()

def train_small_scale(
    creator_model: str = "facebook/opt-125m",
    judge_model: str = "facebook/opt-125m",
    num_steps: int = 100,
    batch_size: int = 4,
    creator_lr: float = 2e-5,
    judge_lr: float = 2e-5,
    max_length: int = 128,
    output_dir: str = "results/small_scale",
    eval_interval: int = 10,
    save_interval: int = 50,
    prompt_template: str = "Write a sentence: "
):
    """Run a small-scale adversarial training loop."""
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Initialize models
    creator = SmallCreator(creator_model, device, max_length)
    judge = SmallJudge(judge_model, device, max_length)
    
    # Initialize optimizers
    creator_optimizer = optim.AdamW(creator.model.parameters(), lr=creator_lr)
    judge_optimizer = optim.AdamW(judge.model.parameters(), lr=judge_lr)
    
    # Create sample dataset
    real_dataset = create_sample_dataset(size=100)
    logger.info(f"Created sample dataset with {len(real_dataset)} texts")
    
    # Initialize metrics
    metrics = {
        "steps": [],
        "creator_rewards": [],
        "judge_losses": [],
        "judge_accuracy": [],
        "kl_divergence": [],
        "samples": []
    }
    
    # Training loop
    logger.info(f"Starting training for {num_steps} steps")
    for step in tqdm(range(num_steps), desc="Training"):
        # === Update Judge ===
        # Sample real texts
        real_batch = random.sample(real_dataset, batch_size)
        
        # Generate texts with the current Creator
        prompts = [prompt_template] * batch_size
        with torch.no_grad():  # Don't track gradients for this generation
            generated_batch = creator.generate(
                prompts=prompts,
                max_new_tokens=32,
                temperature=0.8
            )
        
        # Train Judge to discriminate real from generated
        judge_loss = judge.train_step(
            real_texts=real_batch,
            generated_texts=generated_batch,
            optimizer=judge_optimizer
        )
        metrics["judge_losses"].append(judge_loss)
        
        # === Update Creator with REINFORCE ===
        creator.model.train()
        creator_optimizer.zero_grad()
        
        # Generate text with tracked gradients
        generated_texts, token_log_probs = creator.generate_with_gradients(
            prompts=prompts,
            max_new_tokens=32,
            temperature=0.8
        )
        
        # Get rewards from Judge
        with torch.no_grad():
            rewards = judge.score(generated_texts)
        
        # Calculate REINFORCE loss: -log_prob * reward
        # We want to maximize reward, so we minimize -log_prob * reward
        creator_loss = -torch.mean(token_log_probs * rewards.unsqueeze(1))
        
        # Backprop and update Creator
        creator_loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(creator.model.parameters(), max_norm=1.0)
        
        # Update parameters
        creator_optimizer.step()
        
        # Record metrics
        metrics["steps"].append(step)
        metrics["creator_rewards"].append(rewards.mean().item())
        
        # Evaluate
        if step % eval_interval == 0:
            # Evaluate Judge
            eval_real = random.sample(real_dataset, 20)
            eval_generated = creator.generate(
                prompts=[prompt_template] * 20,
                max_new_tokens=32
            )
            
            real_scores = judge.score(eval_real)
            generated_scores = judge.score(eval_generated)
            
            # Calculate Judge accuracy
            correct_real = (real_scores >= 0.5).sum().item()
            correct_generated = (generated_scores < 0.5).sum().item()
            accuracy = (correct_real + correct_generated) / (len(real_scores) + len(generated_scores))
            metrics["judge_accuracy"].append(accuracy)
            
            # Save samples
            metrics["samples"].append({
                "step": step,
                "generated": eval_generated[:3],  # Save 3 samples
                "rewards": generated_scores[:3].tolist()
            })
            
            # Log results
            logger.info(f"Step {step}: Judge Loss={judge_loss:.4f}, Accuracy={accuracy:.4f}")
            logger.info(f"Creator Reward: {rewards.mean().item():.4f}")
            logger.info(f"Sample: {eval_generated[0]}")
            
            # Plot metrics
            plot_path = os.path.join(output_dir, "metrics.png")
            plot_training_metrics(metrics, plot_path)
        
        # Save checkpoint
        if step % save_interval == 0 and step > 0:
            checkpoint_path = os.path.join(output_dir, f"checkpoint_{step}")
            os.makedirs(checkpoint_path, exist_ok=True)
            
            # Save metrics
            metrics_path = os.path.join(checkpoint_path, "metrics.json")
            with open(metrics_path, "w") as f:
                json.dump(metrics, f, indent=2)
            
            logger.info(f"Saved checkpoint at step {step}")
    
    # Final evaluation
    final_prompts = [
        "Write a creative sentence: ",
        "Write a factual statement: ",
        "Tell me something interesting: ",
        "Express a thought: "
    ]
    
    final_samples = []
    for prompt in final_prompts:
        generations = creator.generate(
            prompts=[prompt] * 3,
            max_new_tokens=32,
            temperature=0.8
        )
        
        scores = judge.score(generations)
        
        final_samples.append({
            "prompt": prompt,
            "generations": generations,
            "scores": scores.tolist()
        })
    
    # Save final results
    final_path = os.path.join(output_dir, "final_results.json")
    with open(final_path, "w") as f:
        json.dump({
            "metrics": metrics,
            "final_samples": final_samples
        }, f, indent=2)
    
    # Plot final metrics
    final_plot_path = os.path.join(output_dir, "final_metrics.png")
    plot_training_metrics(metrics, final_plot_path)
    
    logger.info(f"Training completed. Results saved to {output_dir}")
    return metrics, final_samples

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run small-scale GALM training")
    
    parser.add_argument("--creator", type=str, default="facebook/opt-125m", help="Creator model")
    parser.add_argument("--judge", type=str, default="facebook/opt-125m", help="Judge model")
    parser.add_argument("--steps", type=int, default=100, help="Number of training steps")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--creator_lr", type=float, default=2e-5, help="Creator learning rate")
    parser.add_argument("--judge_lr", type=float, default=2e-5, help="Judge learning rate")
    parser.add_argument("--max_length", type=int, default=128, help="Maximum sequence length")
    parser.add_argument("--output_dir", type=str, default="results/small_scale", help="Output directory")
    parser.add_argument("--eval_interval", type=int, default=10, help="Evaluation interval")
    parser.add_argument("--save_interval", type=int, default=50, help="Checkpoint save interval")
    parser.add_argument("--prompt", type=str, default="Write a sentence: ", help="Prompt template")
    
    args = parser.parse_args()
    
    train_small_scale(
        creator_model=args.creator,
        judge_model=args.judge,
        num_steps=args.steps,
        batch_size=args.batch_size,
        creator_lr=args.creator_lr,
        judge_lr=args.judge_lr,
        max_length=args.max_length,
        output_dir=args.output_dir,
        eval_interval=args.eval_interval,
        save_interval=args.save_interval,
        prompt_template=args.prompt
    ) 