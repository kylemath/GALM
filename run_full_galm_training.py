#!/usr/bin/env python3
"""
GALM Full Advanced Training

This script combines PPO, entropy bonuses, and KL regularization to run a
complete GALM training experiment with advanced RL techniques.
"""

import os
import argparse
import random
import json
import torch
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import logging
from pathlib import Path
from typing import Dict, List, Tuple, Union, Optional, Any

# Import our GALM components
from training.ppo_creator import PPOCreator, train_ppo_step
from training.advanced_creator_training import AdvancedCreator, train_creator_step_with_entropy
from training.kl_regularization import KLRegularizedCreator, train_with_kl_regularization
from training.small_scale_training import SmallJudge, create_sample_dataset, plot_training_metrics

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("galm_training.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Set random seed for reproducibility
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def run_advanced_training(
    creator_model: str = "facebook/opt-125m",
    judge_model: str = "facebook/opt-125m",
    reference_model: Optional[str] = None,
    training_method: str = "ppo",  # Options: "ppo", "entropy", "kl", "hybrid"
    num_steps: int = 500,
    batch_size: int = 8,
    creator_lr: float = 2e-5,
    judge_lr: float = 1e-5,
    max_length: int = 128,
    output_dir: str = "results/advanced_training",
    eval_interval: int = 20,
    save_interval: int = 100,
    prompt_template: str = "Write a creative sentence: ",
    ppo_epochs: int = 4,
    entropy_weight: float = 0.01,
    kl_weight: float = 0.02,
    seed: int = 42,
    test_prompts: Optional[List[str]] = None,
    use_custom_dataset: bool = False,
    dataset_path: Optional[str] = None,
):
    """
    Run a full GALM training experiment with advanced RL techniques.
    
    Args:
        creator_model: Creator model name or path
        judge_model: Judge model name or path
        reference_model: Reference model for KL regularization (if None, uses creator_model)
        training_method: Which training approach to use (ppo, entropy, kl, or hybrid)
        num_steps: Number of training steps
        batch_size: Batch size for training
        creator_lr: Learning rate for Creator
        judge_lr: Learning rate for Judge
        max_length: Maximum sequence length
        output_dir: Output directory for results
        eval_interval: Interval for evaluation
        save_interval: Interval for saving checkpoints
        prompt_template: Template for generation prompts
        ppo_epochs: Number of PPO update epochs per step
        entropy_weight: Weight for entropy bonus
        kl_weight: Weight for KL regularization
        seed: Random seed
        test_prompts: List of test prompts for evaluation
        use_custom_dataset: Whether to use a custom dataset
        dataset_path: Path to custom dataset
    """
    # Set random seed
    set_seed(seed)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Initialize models based on training method
    logger.info(f"Initializing models for training method: {training_method}")
    
    if training_method == "ppo":
        creator = PPOCreator(
            model_name=creator_model,
            device=device,
            max_length=max_length,
            clip_ratio=0.2,
            target_kl=0.01,
            entropy_coef=entropy_weight,
            value_coef=0.5
        )
    elif training_method == "entropy":
        creator = AdvancedCreator(
            model_name=creator_model,
            device=device,
            max_length=max_length,
            entropy_weight=entropy_weight
        )
    elif training_method == "kl":
        creator = KLRegularizedCreator(
            model_name=creator_model,
            reference_model_name=reference_model,
            device=device,
            max_length=max_length,
            kl_weight=kl_weight
        )
    elif training_method == "hybrid":
        # For hybrid approach, we'll use the KLRegularizedCreator as base
        # but apply entropy bonuses during training
        creator = KLRegularizedCreator(
            model_name=creator_model,
            reference_model_name=reference_model,
            device=device,
            max_length=max_length,
            kl_weight=kl_weight
        )
        # Add entropy weight attribute for hybrid training
        creator.entropy_weight = entropy_weight
    else:
        raise ValueError(f"Unknown training method: {training_method}")
    
    # Initialize Judge model
    judge = SmallJudge(judge_model, device, max_length)
    
    # Initialize optimizers
    creator_optimizer = optim.AdamW(creator.parameters(), lr=creator_lr)
    judge_optimizer = optim.AdamW(judge.parameters(), lr=judge_lr)
    
    # Create or load dataset
    if use_custom_dataset and dataset_path:
        logger.info(f"Loading custom dataset from {dataset_path}")
        with open(dataset_path, 'r') as f:
            real_dataset = json.load(f)
    else:
        logger.info("Creating sample dataset")
        real_dataset = create_sample_dataset(size=200)
    
    logger.info(f"Dataset size: {len(real_dataset)}")
    
    # Set default test prompts if not provided
    if test_prompts is None:
        test_prompts = [
            "Write a wise proverb: ",
            "Create a meaningful metaphor: ",
            "Express a thoughtful idea: ",
            "Write a creative sentence: ",
            "Share an inspirational thought: "
        ]
    
    # Initialize metrics
    metrics = {
        "steps": [],
        "creator_rewards": [],
        "judge_losses": [],
        "judge_accuracy": [],
        "creator_loss": [],
        "entropy": [],
        "kl_divergence": [],
        "samples": []
    }
    
    # Training loop
    logger.info(f"Starting training for {num_steps} steps with method: {training_method}")
    for step in tqdm(range(num_steps), desc="Training"):
        # === Update Judge ===
        # Sample real texts
        real_batch = random.sample(real_dataset, batch_size)
        
        # Generate texts with the current Creator (without gradients for Judge training)
        prompts = [prompt_template] * batch_size
        with torch.no_grad():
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
        
        # === Update Creator ===
        creator_metrics = {}
        
        if training_method == "ppo":
            # Use PPO to update the Creator
            creator_metrics = train_ppo_step(
                creator=creator,
                judge_model=judge,
                prompts=prompts,
                optimizer=creator_optimizer,
                ppo_epochs=ppo_epochs,
                batch_size=batch_size // 2  # Smaller batches for PPO updates
            )
        elif training_method == "entropy":
            # Use entropy-boosted REINFORCE to update the Creator
            creator_metrics = train_creator_step_with_entropy(
                creator=creator,
                judge=judge,
                prompts=prompts,
                optimizer=creator_optimizer,
                entropy_weight=entropy_weight
            )
        elif training_method == "kl":
            # Use KL-regularized REINFORCE to update the Creator
            creator_metrics = train_with_kl_regularization(
                creator=creator,
                judge_model=judge,
                prompts=prompts,
                optimizer=creator_optimizer,
                kl_weight=kl_weight
            )
        elif training_method == "hybrid":
            # Hybrid approach: alternate between KL and entropy
            if step % 2 == 0:
                # Even steps: use KL regularization
                creator_metrics = train_with_kl_regularization(
                    creator=creator,
                    judge_model=judge,
                    prompts=prompts,
                    optimizer=creator_optimizer,
                    kl_weight=kl_weight
                )
            else:
                # Odd steps: use entropy bonuses
                # For hybrid approach, we need a custom function that combines both
                # This is a simplified version
                prompts = [prompt_template] * batch_size
                creator.model.train()
                creator_optimizer.zero_grad()
                
                # Generate text and get rewards
                generated_texts, token_log_probs, kl_divergences = creator.generate_with_kl(
                    prompts=prompts, 
                    max_new_tokens=32, 
                    temperature=0.8
                )
                
                with torch.no_grad():
                    rewards = judge.score(generated_texts)
                
                # Calculate entropy manually (simplified)
                logits = creator.model(
                    input_ids=creator.tokenizer(
                        prompts, 
                        return_tensors="pt", 
                        padding=True, 
                        truncation=True
                    ).input_ids.to(device)
                ).logits
                probs = torch.softmax(logits[:, -1, :], dim=-1)
                entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=-1).mean()
                
                # Combine REINFORCE loss, KL penalty, and entropy bonus
                reinforce_loss = -torch.mean(token_log_probs * rewards.unsqueeze(1))
                kl_penalty = torch.mean(kl_divergences)
                loss = reinforce_loss + kl_weight * kl_penalty - entropy_weight * entropy
                
                # Backprop and update
                loss.backward()
                torch.nn.utils.clip_grad_norm_(creator.parameters(), max_norm=1.0)
                creator_optimizer.step()
                
                creator_metrics = {
                    "creator_rewards": rewards.mean().item(),
                    "creator_loss": loss.item(),
                    "kl_penalty": kl_penalty.item(),
                    "entropy": entropy.item()
                }
        
        # Record metrics
        metrics["steps"].append(step)
        metrics["creator_rewards"].append(creator_metrics.get("creator_rewards", 0.0))
        metrics["creator_loss"].append(creator_metrics.get("creator_loss", 0.0))
        
        # Record entropy if available
        if "entropy" in creator_metrics:
            metrics["entropy"].append(creator_metrics["entropy"])
        
        # Record KL divergence if available
        if "kl_penalty" in creator_metrics:
            metrics["kl_divergence"].append(creator_metrics["kl_penalty"])
        
        # Evaluate periodically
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
            sample_texts = []
            for prompt in test_prompts[:3]:  # Use first 3 test prompts
                generations = creator.generate(
                    prompts=[prompt] * 2,
                    max_new_tokens=32,
                    temperature=0.8
                )
                for gen in generations:
                    sample_texts.append({"prompt": prompt, "text": gen})
            
            metrics["samples"].append({
                "step": step,
                "samples": sample_texts
            })
            
            # Log results
            logger.info(f"Step {step}: Judge Loss={judge_loss:.4f}, Accuracy={accuracy:.4f}")
            logger.info(f"Creator Reward: {creator_metrics.get('creator_rewards', 0.0):.4f}")
            if "entropy" in creator_metrics:
                logger.info(f"Entropy: {creator_metrics['entropy']:.4f}")
            if "kl_penalty" in creator_metrics:
                logger.info(f"KL Penalty: {creator_metrics['kl_penalty']:.4f}")
            logger.info(f"Sample: {eval_generated[0]}")
            
            # Plot metrics
            plot_path = os.path.join(output_dir, "metrics.png")
            plot_training_metrics(metrics, plot_path)
            
            # Save current metrics
            metrics_path = os.path.join(output_dir, "metrics.json")
            with open(metrics_path, "w") as f:
                json.dump(metrics, f, indent=2)
        
        # Save checkpoint
        if step % save_interval == 0 and step > 0:
            checkpoint_dir = os.path.join(output_dir, f"checkpoint_{step}")
            os.makedirs(checkpoint_dir, exist_ok=True)
            
            # Save Creator model
            creator_dir = os.path.join(checkpoint_dir, "creator")
            os.makedirs(creator_dir, exist_ok=True)
            creator.save_pretrained(creator_dir)
            
            # Save Judge model
            judge_dir = os.path.join(checkpoint_dir, "judge")
            os.makedirs(judge_dir, exist_ok=True)
            judge.save_pretrained(judge_dir)
            
            logger.info(f"Saved checkpoint at step {step}")
    
    # Final evaluation
    logger.info("Performing final evaluation...")
    final_results = {"test_prompts": {}}
    
    for prompt in test_prompts:
        generations = creator.generate(
            prompts=[prompt] * 5,
            max_new_tokens=64,
            temperature=[0.7, 0.8, 0.9, 1.0, 1.1]  # Try different temperatures
        )
        
        scores = judge.score(generations)
        
        final_results["test_prompts"][prompt] = [
            {"text": text, "score": score.item()}
            for text, score in zip(generations, scores)
        ]
    
    # Save final results
    final_path = os.path.join(output_dir, "final_results.json")
    with open(final_path, "w") as f:
        json.dump(final_results, f, indent=2)
    
    # Plot final metrics
    final_plot_path = os.path.join(output_dir, "final_metrics.png")
    plot_training_metrics(metrics, final_plot_path)
    
    logger.info(f"Training completed. Results saved to {output_dir}")
    return metrics, final_results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run advanced GALM training")
    
    parser.add_argument("--creator", type=str, default="facebook/opt-125m", help="Creator model")
    parser.add_argument("--judge", type=str, default="facebook/opt-125m", help="Judge model")
    parser.add_argument("--reference", type=str, default=None, help="Reference model for KL (default: same as Creator)")
    parser.add_argument("--method", type=str, default="ppo", choices=["ppo", "entropy", "kl", "hybrid"],
                        help="Training method to use")
    parser.add_argument("--steps", type=int, default=500, help="Number of training steps")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--creator_lr", type=float, default=2e-5, help="Creator learning rate")
    parser.add_argument("--judge_lr", type=float, default=1e-5, help="Judge learning rate")
    parser.add_argument("--max_length", type=int, default=128, help="Maximum sequence length")
    parser.add_argument("--output_dir", type=str, default="results/advanced_training", help="Output directory")
    parser.add_argument("--eval_interval", type=int, default=20, help="Evaluation interval")
    parser.add_argument("--save_interval", type=int, default=100, help="Checkpoint save interval")
    parser.add_argument("--prompt", type=str, default="Write a creative sentence: ", help="Prompt template")
    parser.add_argument("--ppo_epochs", type=int, default=4, help="Number of PPO update epochs")
    parser.add_argument("--entropy_weight", type=float, default=0.01, help="Entropy bonus weight")
    parser.add_argument("--kl_weight", type=float, default=0.02, help="KL regularization weight")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--use_custom_dataset", action="store_true", help="Use custom dataset")
    parser.add_argument("--dataset_path", type=str, default=None, help="Path to custom dataset")
    
    args = parser.parse_args()
    
    # Create more specific output directory based on training method
    output_dir = f"{args.output_dir}_{args.method}"
    
    run_advanced_training(
        creator_model=args.creator,
        judge_model=args.judge,
        reference_model=args.reference,
        training_method=args.method,
        num_steps=args.steps,
        batch_size=args.batch_size,
        creator_lr=args.creator_lr,
        judge_lr=args.judge_lr,
        max_length=args.max_length,
        output_dir=output_dir,
        eval_interval=args.eval_interval,
        save_interval=args.save_interval,
        prompt_template=args.prompt,
        ppo_epochs=args.ppo_epochs,
        entropy_weight=args.entropy_weight,
        kl_weight=args.kl_weight,
        seed=args.seed,
        use_custom_dataset=args.use_custom_dataset,
        dataset_path=args.dataset_path,
    ) 