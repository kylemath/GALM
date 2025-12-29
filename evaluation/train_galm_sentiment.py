#!/usr/bin/env python3
"""
Train GALM on Sentiment Task

Starting from the SAME unfinetuned OPT-125m as the baseline,
train using adversarial co-evolution on the SAME sentiment data.

Question: Can GALM achieve high accuracy while maintaining diversity?

Expected:
- Baseline: 67% accuracy, 98% diversity
- Fine-tuned: 81% accuracy, 70% diversity  
- GALM: ? accuracy, ? diversity
"""

import os
import sys
import json
import torch
import numpy as np
from pathlib import Path
from typing import List, Tuple
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from training.ppo_creator import PPOCreator
from training.kl_regularization import KLRegularizedCreator
from training.small_scale_training import SmallJudge
from torch.optim import AdamW

import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def load_sentiment_data(data_path: str):
    """Load the sentiment data from baseline experiment."""
    with open(data_path, "r") as f:
        data = json.load(f)
    
    train_data = [(text, label) for text, label in data["train"]]
    val_data = [(text, label) for text, label in data["val"]]
    
    return train_data, val_data


def format_sentiment_prompts(data: List[Tuple[str, int]]) -> List[str]:
    """Convert sentiment data to prompts for GALM training."""
    prompts = []
    for text, label in data:
        sentiment = "positive" if label == 1 else "negative"
        prompt = f"Write a {sentiment} review: "
        prompts.append(prompt)
    return prompts


def train_galm_on_sentiment(
    data_path: str,
    output_dir: str,
    n_steps: int = 500,
    device: str = "mps"
):
    """
    Train GALM on sentiment task.
    
    Uses the adversarial co-evolution approach on the same data
    as the fine-tuning baseline.
    """
    logger.info("="*60)
    logger.info("Training GALM on Sentiment Task")
    logger.info("="*60)
    
    # Load data
    train_data, val_data = load_sentiment_data(data_path)
    train_prompts = format_sentiment_prompts(train_data)
    
    logger.info(f"Loaded {len(train_data)} training prompts")
    
    # Initialize models
    logger.info("Initializing Creator (PPO + KL)...")
    ppo_creator = PPOCreator(
        model_name="facebook/opt-125m",
        device=device,
        clip_ratio=0.2,
        target_kl=0.01,
        entropy_coef=0.01,
        value_coef=0.5
    )
    ppo_creator.tokenizer.padding_side = 'left'
    
    kl_creator = KLRegularizedCreator(
        model_name="facebook/opt-125m",
        reference_model_name="facebook/opt-125m",
        device=device,
        kl_weight=0.1
    )
    kl_creator.tokenizer.padding_side = 'left'
    
    logger.info("Initializing Judge...")
    judge = SmallJudge("distilbert-base-uncased", device=device)
    
    # Optimizers
    ppo_optimizer = AdamW(ppo_creator.parameters(), lr=2e-5)
    kl_optimizer = AdamW(kl_creator.model.parameters(), lr=2e-5)
    judge_optimizer = AdamW(judge.model.parameters(), lr=2e-5)
    
    # Training loop
    metrics = {
        "steps": [],
        "creator_rewards": [],
        "judge_losses": [],
        "judge_accuracies": []
    }
    
    logger.info(f"Starting training for {n_steps} steps...")
    
    for step in tqdm(range(n_steps), desc="GALM Training"):
        # Sample prompts
        batch_prompts = np.random.choice(train_prompts, size=4).tolist()
        
        # Generate with Creator
        generated_texts = []
        for prompt in batch_prompts:
            inputs = kl_creator.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=64).to(device)
            
            outputs = kl_creator.model.generate(
                **inputs,
                max_new_tokens=20,
                temperature=0.8,
                do_sample=True,
                pad_token_id=kl_creator.tokenizer.pad_token_id,
            )
            
            text = kl_creator.tokenizer.decode(outputs[0], skip_special_tokens=True)
            generated_texts.append(text)
        
        # Judge scores (reward for Creator)
        with torch.no_grad():
            rewards = judge.score(generated_texts)
        
        metrics["creator_rewards"].append(rewards.mean().item())
        
        # Update Judge (with real sentiment examples as "real")
        if step % 2 == 0:  # Update judge every 2 steps
            # Sample real examples
            real_indices = np.random.choice(len(train_data), size=4)
            real_texts = [f"Write a {'positive' if train_data[i][1] == 1 else 'negative'} review: {train_data[i][0]}" 
                         for i in real_indices]
            
            judge_loss = judge.train_step(
                real_texts=real_texts,
                generated_texts=generated_texts,
                optimizer=judge_optimizer,
                label_smoothing=0.1
            )
            
            metrics["judge_losses"].append(judge_loss)
            
            # Compute accuracy
            with torch.no_grad():
                judge.model.eval()
                all_texts = real_texts + generated_texts
                all_labels = torch.cat([
                    torch.ones(len(real_texts)),
                    torch.zeros(len(generated_texts))
                ])
                
                inputs = judge.tokenizer(all_texts, return_tensors="pt", padding=True, truncation=True).to(device)
                outputs = judge.model(**inputs)
                preds = torch.argmax(outputs.logits, dim=-1).cpu()
                accuracy = (preds == all_labels).float().mean().item()
                
                metrics["judge_accuracies"].append(accuracy)
        
        # Update Creator with PPO (every step)
        # Use the generated texts and rewards
        # Simplified: We'll use KL regularization approach
        if step % 2 == 1:  # Alternate with judge
            # Sample new batch for creator update
            batch_prompts = np.random.choice(train_prompts, size=4).tolist()
            
            # Train step with rewards
            for prompt in batch_prompts:
                inputs = kl_creator.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=64).to(device)
                
                # Generate
                outputs = kl_creator.model.generate(
                    **inputs,
                    max_new_tokens=20,
                    temperature=0.8,
                    do_sample=True,
                    pad_token_id=kl_creator.tokenizer.pad_token_id,
                    return_dict_in_generate=True,
                    output_scores=True
                )
                
                gen_text = kl_creator.tokenizer.decode(outputs.sequences[0], skip_special_tokens=True)
                
                # Get reward
                with torch.no_grad():
                    reward = judge.score([gen_text])[0]
                
                # Simple gradient update based on reward
                # Re-encode to get logits
                gen_inputs = kl_creator.tokenizer(gen_text, return_tensors="pt", truncation=True, max_length=128).to(device)
                model_outputs = kl_creator.model(**gen_inputs, labels=gen_inputs["input_ids"])
                
                # Loss weighted by reward (higher reward = lower loss)
                loss = model_outputs.loss * (1.0 - reward.item())
                
                kl_optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(kl_creator.model.parameters(), max_norm=1.0)
                kl_optimizer.step()
        
        metrics["steps"].append(step)
        
        # Log progress
        if step % 50 == 0 and step > 0:
            logger.info(f"Step {step}: Avg Reward = {np.mean(metrics['creator_rewards'][-10:]):.3f}, " +
                       f"Judge Acc = {metrics['judge_accuracies'][-1]:.2%}" if metrics["judge_accuracies"] else "")
    
    # Save model
    os.makedirs(output_dir, exist_ok=True)
    
    # Save using transformers save methods
    kl_creator.model.save_pretrained(output_dir)
    kl_creator.tokenizer.save_pretrained(output_dir)
    
    # Save metrics
    with open(os.path.join(output_dir, "training_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    
    logger.info(f"Saved GALM model to {output_dir}")
    
    return output_dir


def main():
    import argparse
    parser = argparse.ArgumentParser()
    
    parser.add_argument("--data_path", required=True,
                       help="Path to data.json from baseline experiment")
    parser.add_argument("--output_dir", default="results/galm_sentiment")
    parser.add_argument("--n_steps", type=int, default=500)
    
    args = parser.parse_args()
    
    train_galm_on_sentiment(
        data_path=args.data_path,
        output_dir=args.output_dir,
        n_steps=args.n_steps
    )


if __name__ == "__main__":
    main()

