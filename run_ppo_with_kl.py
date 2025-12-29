#!/usr/bin/env python3
"""
GALM PPO Training with KL Regularization

This script implements the training of a Creator model using Proximal Policy Optimization (PPO)
combined with KL-divergence regularization to prevent mode collapse. It represents a significant
advancement in the GALM training pipeline, implementing the techniques outlined in Phase 3 Week 7
of the project plan.

Optimized for Apple Silicon (M4 Max) GPU using MPS backend.
"""

import os
import sys
import torch
import torch.optim as optim
import argparse
import logging
import json
import random
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from datetime import datetime

# Add project root to path if needed
sys.path.append('.')

# Import our custom modules
from training.ppo_creator import PPOCreator, train_ppo_step
from training.kl_regularization import KLRegularizedCreator, train_with_kl_regularization
from training.small_scale_training import SmallJudge, create_sample_dataset

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("ppo_kl_training.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def set_seed(seed):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        # MPS doesn't have an equivalent seed function, but we set the general torch seed
        torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True

def plot_metrics(metrics, output_path):
    """Plot training metrics and save the figure."""
    plt.figure(figsize=(15, 10))
    
    # Plot rewards
    plt.subplot(2, 2, 1)
    plt.plot(metrics['steps'], metrics['creator_rewards'], label='Creator Rewards')
    plt.title('Creator Rewards')
    plt.xlabel('Steps')
    plt.ylabel('Reward')
    plt.legend()
    plt.grid(True)
    
    # Plot losses
    plt.subplot(2, 2, 2)
    plt.plot(metrics['steps'], metrics['policy_losses'], label='Policy Loss')
    plt.plot(metrics['steps'], metrics['value_losses'], label='Value Loss')
    plt.plot(metrics['steps'], metrics['kl_penalties'], label='KL Penalty')
    plt.title('Training Losses')
    plt.xlabel('Steps')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    # Plot KL divergence
    plt.subplot(2, 2, 3)
    plt.plot(metrics['steps'], metrics['kl_divergences'], label='KL Divergence')
    plt.title('KL Divergence')
    plt.xlabel('Steps')
    plt.ylabel('KL Div')
    plt.legend()
    plt.grid(True)
    
    # Plot judge metrics (using their own step tracking)
    plt.subplot(2, 2, 4)
    if metrics.get('judge_steps') and metrics['judge_losses']:
        plt.plot(metrics['judge_steps'], metrics['judge_losses'], label='Judge Loss')
    if metrics.get('eval_steps') and metrics['judge_accuracies']:
        plt.plot(metrics['eval_steps'], metrics['judge_accuracies'], label='Judge Accuracy')
    plt.title('Judge Metrics')
    plt.xlabel('Steps')
    plt.ylabel('Value')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def get_device():
    """Get the best available device (CUDA, MPS, or CPU)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")

def shape_rewards(rewards: torch.Tensor, reward_floor: float = 0.01, use_log: bool = True) -> torch.Tensor:
    """
    Shape rewards to maintain gradient signal even when judge becomes very accurate.
    
    Without shaping, rewards near 0 produce near-zero gradients, causing training collapse.
    
    Args:
        rewards: Raw reward tensor from judge (probabilities in [0, 1])
        reward_floor: Minimum reward value to prevent gradient death
        use_log: Whether to use log transformation for better gradient flow
    
    Returns:
        Shaped rewards with better gradient properties
    """
    # Apply floor to prevent complete gradient death
    shaped = torch.clamp(rewards, min=reward_floor)
    
    if use_log:
        # Log transform: log(r) has derivative 1/r, giving stronger gradients for small r
        # Shift to make rewards centered around 0: log(r) - log(0.5)
        shaped = torch.log(shaped + 1e-8) - torch.log(torch.tensor(0.5))
    
    return shaped

def train_combined_ppo_kl(args):
    """Main training function combining PPO and KL regularization."""
    # Set seed for reproducibility
    set_seed(args.seed)
    
    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, f"ppo_kl_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)
    
    # Save args
    with open(os.path.join(output_dir, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    
    # Set device - optimized for M4 Max
    device = get_device()
    logger.info(f"Using device: {device}")
    
    # Initialize Creator model with PPO capabilities and KL regularization
    logger.info(f"Initializing PPO Creator model with KL regularization")
    ppo_creator = PPOCreator(
        model_name=args.creator_model,
        device=device,
        clip_ratio=args.clip_ratio,
        target_kl=args.target_kl,
        entropy_coef=args.entropy_weight,
        value_coef=args.value_coef
    )
    
    # Set left-padding for tokenizer to avoid decoder-only architecture warning
    ppo_creator.tokenizer.padding_side = 'left'
    
    # Initialize reference model for KL regularization
    kl_creator = KLRegularizedCreator(
        model_name=args.creator_model,
        reference_model_name=args.reference_model or args.creator_model,
        device=device,
        kl_weight=args.kl_weight
    )
    
    # Set left-padding for tokenizer to avoid decoder-only architecture warning
    kl_creator.tokenizer.padding_side = 'left'
    
    # Initialize Judge model
    judge = SmallJudge(args.judge_model, device=device)
    
    # Initialize optimizers with parameters optimized for M4 Max
    ppo_optimizer = optim.AdamW(
        ppo_creator.parameters(), 
        lr=args.creator_lr,
        weight_decay=0.01,  # Small weight decay to prevent overfitting
        eps=1e-8  # Stability constant
    )
    
    kl_optimizer = optim.AdamW(
        kl_creator.model.parameters(), 
        lr=args.creator_lr,
        weight_decay=0.01,
        eps=1e-8
    )
    
    judge_optimizer = optim.AdamW(
        judge.model.parameters(), 
        lr=args.judge_lr,
        weight_decay=0.01,
        eps=1e-8
    )
    
    # Create sample dataset for Judge training
    real_dataset = create_sample_dataset(size=args.dataset_size)
    logger.info(f"Created sample dataset with {len(real_dataset)} examples")
    
    # Define prompt templates for training - expanded for diversity
    prompts = [
        "Write a creative sentence about: ",
        "Create a descriptive sentence for: ",
        "Compose a sentence that describes: ",
        "Write an engaging sentence on the topic of: ",
        "Craft an interesting thought about: ",
        "Formulate a compelling idea regarding: ",
        "Develop a unique perspective on: ",
        "Express a clear statement about: "
    ]
    
    # Topics for generating prompts - expanded for diversity
    topics = [
        "nature", "technology", "art", "music", "travel", 
        "food", "science", "history", "future", "dreams",
        "space", "ocean", "mountains", "cities", "animals",
        "climate", "education", "memory", "time", "growth",
        "change", "beauty", "knowledge", "humanity", "challenges",
        "innovation", "creativity", "connection", "patterns", "design"
    ]
    
    # Initialize metrics tracking
    metrics = {
        'steps': [],
        'creator_rewards': [],
        'policy_losses': [],
        'value_losses': [],
        'kl_penalties': [],
        'kl_divergences': [],
        'judge_steps': [],  # Separate step tracking for judge training
        'judge_losses': [],
        'eval_steps': [],   # Separate step tracking for evaluation
        'judge_accuracies': [],
        'entropy_values': [],
        'samples': []
    }
    
    # Track current judge accuracy to implement adaptive training
    current_judge_accuracy = 0.5  # Start at random guess level
    
    # Add memory tracking for M4 Max optimization
    memory_usage = []
    
    # Training loop with memory optimization for M4 Max
    logger.info(f"Starting training for {args.steps} steps")
    for step in tqdm(range(args.steps), desc="Training"):
        # Track memory usage (only on CUDA devices, skip for MPS)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # Clear GPU cache
            memory_usage.append(torch.cuda.memory_allocated() / 1024**2)  # MB
        
        # Generate prompts for this step
        step_prompts = [
            f"{random.choice(prompts)}{random.choice(topics)}"
            for _ in range(args.batch_size)
        ]
        
        # Update Judge (every judge_update_interval steps, but only if not too accurate)
        # This prevents the judge from becoming so powerful that the creator gets no gradient signal
        judge_should_train = (
            step % args.judge_update_interval == 0 and 
            current_judge_accuracy < args.judge_accuracy_threshold
        )
        
        if judge_should_train:
            # Sample real examples
            real_batch = random.sample(real_dataset, args.batch_size)
            
            # Generate fake examples with KL Creator (no gradient tracking)
            with torch.no_grad():
                generated_batch = kl_creator.generate(
                    prompts=step_prompts,
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature
                )
            
            # Train Judge with label smoothing to prevent overconfidence
            judge_loss = judge.train_step(
                real_texts=real_batch,
                generated_texts=generated_batch,
                optimizer=judge_optimizer,
                label_smoothing=args.label_smoothing
            )
            
            # Track judge metrics
            metrics['judge_steps'].append(step)
            metrics['judge_losses'].append(judge_loss)
        elif step % args.judge_update_interval == 0:
            logger.info(f"Step {step}: Skipping judge training (accuracy {current_judge_accuracy:.2%} >= threshold {args.judge_accuracy_threshold:.2%})")
        
        # Use curriculum strategy with adaptive difficulty scaling based on Creator performance
        # Start with more PPO updates early on, gradually increase KL regularization
        ppo_probability = max(0.5, 0.8 - 0.6 * (step / args.steps))
        use_ppo = random.random() < ppo_probability
        
        if use_ppo:  # PPO update
            # Train Creator with PPO (with reward shaping to prevent gradient death)
            ppo_metrics = train_ppo_step(
                creator=ppo_creator,
                judge_model=judge,
                prompts=step_prompts,
                optimizer=ppo_optimizer,
                ppo_epochs=args.ppo_epochs,
                batch_size=args.mini_batch_size,
                reward_floor=args.reward_floor,
                use_log_rewards=args.use_log_rewards
            )
            
            # Track PPO metrics
            metrics['steps'].append(step)
            metrics['creator_rewards'].append(ppo_metrics['creator_rewards'])
            metrics['policy_losses'].append(ppo_metrics['policy_loss'])
            metrics['value_losses'].append(ppo_metrics['value_loss'])
            metrics['entropy_values'].append(ppo_metrics['entropy'])
            metrics['kl_divergences'].append(ppo_metrics['kl_div'])
            metrics['kl_penalties'].append(0.0)  # No KL penalty in PPO step
            
        else:  # KL regularization update
            # Adaptive KL weight based on training progress
            adaptive_kl_weight = args.kl_weight * (1.0 + step / (args.steps * 0.5))
            
            # Train Creator with KL regularization (with reward shaping)
            kl_metrics = train_with_kl_regularization(
                creator=kl_creator,
                judge_model=judge,
                prompts=step_prompts,
                optimizer=kl_optimizer,
                kl_weight=adaptive_kl_weight,
                reward_floor=args.reward_floor,
                use_log_rewards=args.use_log_rewards
            )
            
            # Track KL metrics
            metrics['steps'].append(step)
            metrics['creator_rewards'].append(kl_metrics['creator_rewards'])
            metrics['policy_losses'].append(kl_metrics['reinforce_loss'])
            metrics['value_losses'].append(0.0)  # No value loss in KL training
            metrics['entropy_values'].append(0.0)  # No entropy in KL training
            metrics['kl_divergences'].append(kl_metrics['kl_penalty'])
            metrics['kl_penalties'].append(kl_metrics['kl_penalty'])
        
        # Clear GPU caches after each step to optimize memory on M4 Max
        if device.type == 'mps' or device.type == 'cuda':
            torch.cuda.empty_cache() if device.type == 'cuda' else None
            # MPS doesn't have a dedicated cache clearing function
        
        # Evaluate periodically
        if step % args.eval_interval == 0:
            # Evaluate Judge
            eval_real = random.sample(real_dataset, 20)
            eval_generated = kl_creator.generate(
                prompts=[f"{prompts[0]}{random.choice(topics)}" for _ in range(20)],
                max_new_tokens=args.max_new_tokens
            )
            
            real_scores = judge.score(eval_real)
            generated_scores = judge.score(eval_generated)
            
            # Calculate Judge accuracy
            correct_real = (real_scores >= 0.5).sum().item()
            correct_generated = (generated_scores < 0.5).sum().item()
            accuracy = (correct_real + correct_generated) / (len(real_scores) + len(generated_scores))
            current_judge_accuracy = accuracy  # Update for adaptive judge training
            metrics['eval_steps'].append(step)
            metrics['judge_accuracies'].append(accuracy)
            
            # Save samples
            metrics['samples'].append({
                'step': step,
                'prompt': step_prompts[0],
                'generated': eval_generated[0],
                'reward': generated_scores[0].item()
            })
            
            # Log results with memory usage if available
            memory_info = ""
            if torch.cuda.is_available():
                memory_info = f", Memory Usage: {memory_usage[-1]:.2f} MB"
                
            logger.info(f"Step {step}: Judge Accuracy={accuracy:.4f}, Creator Reward={metrics['creator_rewards'][-1]:.4f}{memory_info}")
            logger.info(f"KL Divergence: {metrics['kl_divergences'][-1]:.4f}")
            logger.info(f"Sample: {eval_generated[0]}")
            
            # Plot metrics
            plot_path = os.path.join(output_dir, 'metrics.png')
            plot_metrics(metrics, plot_path)
        
        # Save checkpoint
        if step % args.save_interval == 0 and step > 0:
            checkpoint_dir = os.path.join(output_dir, f'checkpoint_{step}')
            os.makedirs(checkpoint_dir, exist_ok=True)
            
            # Save PPO Creator
            ppo_creator.model.save_pretrained(os.path.join(checkpoint_dir, 'ppo_creator'))
            ppo_creator.tokenizer.save_pretrained(os.path.join(checkpoint_dir, 'ppo_creator'))
            
            # Save KL Creator
            kl_creator.model.save_pretrained(os.path.join(checkpoint_dir, 'kl_creator'))
            kl_creator.tokenizer.save_pretrained(os.path.join(checkpoint_dir, 'kl_creator'))
            
            # Save metrics
            with open(os.path.join(checkpoint_dir, 'metrics.json'), 'w') as f:
                json.dump(metrics, f, indent=2)
            
            logger.info(f"Saved checkpoint at step {step}")
    
    # Final evaluation with different prompts
    final_prompts = [
        "Write a wise saying about life: ",
        "Create a metaphor about time: ",
        "Compose a line of poetry about love: ",
        "Write a thought-provoking question: "
    ]

    final_samples = []
    for prompt in final_prompts:
        generations = kl_creator.generate(
            prompts=[prompt] * 3,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature
        )
        
        scores = judge.score(generations)
        
        final_samples.append({
            'prompt': prompt,
            'generations': generations,
            'scores': scores.tolist()
        })

    # Save final results
    final_path = os.path.join(output_dir, 'final_results.json')
    with open(final_path, 'w') as f:
        json.dump({
            'metrics': metrics,
            'memory_usage': memory_usage if torch.cuda.is_available() else [],
            'final_samples': final_samples
        }, f, indent=2)

    logger.info(f"Training completed. Results saved to {output_dir}")
    return output_dir

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GALM PPO Training with KL Regularization")
    
    # Model parameters
    parser.add_argument("--creator_model", type=str, default="facebook/opt-125m", 
                        help="Creator model name or path")
    parser.add_argument("--reference_model", type=str, default=None, 
                        help="Reference model for KL regularization (default: same as Creator)")
    parser.add_argument("--judge_model", type=str, default="facebook/opt-125m", 
                        help="Judge model name or path")
    
    # Training parameters
    parser.add_argument("--steps", type=int, default=500,
                        help="Number of training steps")
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Batch size for generation")
    parser.add_argument("--mini_batch_size", type=int, default=4,
                        help="Mini-batch size for PPO updates")
    parser.add_argument("--creator_lr", type=float, default=2e-5,
                        help="Learning rate for Creator models")
    parser.add_argument("--judge_lr", type=float, default=5e-5,
                        help="Learning rate for Judge model")
    parser.add_argument("--max_new_tokens", type=int, default=32,
                        help="Maximum number of new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.8,
                        help="Sampling temperature")
    parser.add_argument("--dataset_size", type=int, default=200,
                        help="Size of the synthetic dataset for Judge training")
    
    # PPO parameters
    parser.add_argument("--clip_ratio", type=float, default=0.2,
                        help="PPO clipping parameter")
    parser.add_argument("--target_kl", type=float, default=0.01,
                        help="Target KL divergence for early stopping")
    parser.add_argument("--entropy_weight", type=float, default=0.01,
                        help="Entropy bonus coefficient")
    parser.add_argument("--value_coef", type=float, default=0.5,
                        help="Value loss coefficient")
    parser.add_argument("--ppo_epochs", type=int, default=4,
                        help="Number of PPO epochs per update")
    
    # KL regularization parameters
    parser.add_argument("--kl_weight", type=float, default=0.05,
                        help="KL penalty weight")
    
    # M4 Max specific parameters
    parser.add_argument("--use_mps", action="store_true", 
                        help="Force use of MPS (Metal Performance Shaders) for Apple Silicon")
    parser.add_argument("--precision", type=str, choices=["fp32", "fp16"], default="fp16",
                        help="Precision for computation (fp16 recommended for memory efficiency)")
    
    # Logging and evaluation parameters
    parser.add_argument("--eval_interval", type=int, default=10,
                        help="Interval for evaluation")
    parser.add_argument("--save_interval", type=int, default=100,
                        help="Interval for saving checkpoints")
    parser.add_argument("--judge_update_interval", type=int, default=10,
                        help="Interval for updating Judge (increased to slow judge learning)")
    parser.add_argument("--output_dir", type=str, default="results/ppo_kl_training",
                        help="Output directory")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    
    # Adversarial balance parameters (new based on empirical results)
    parser.add_argument("--judge_accuracy_threshold", type=float, default=0.85,
                        help="Pause judge training when accuracy exceeds this threshold")
    parser.add_argument("--reward_floor", type=float, default=0.01,
                        help="Minimum reward to prevent gradient death")
    parser.add_argument("--use_log_rewards", action="store_true", default=True,
                        help="Use log(reward) for better gradient flow")
    parser.add_argument("--label_smoothing", type=float, default=0.1,
                        help="Label smoothing for Judge to prevent overconfidence")
    
    args = parser.parse_args()
    
    # Override device settings if explicitly requested
    if args.use_mps and torch.backends.mps.is_available():
        os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Run training
    train_combined_ppo_kl(args) 