#!/usr/bin/env python3
"""
GALM Training

This script implements the adversarial training loop for the GALM project.
"""

import os
import argparse
import json
import time
import logging
import random
from typing import Dict, List, Tuple, Optional, Union, Any
import torch
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from pathlib import Path

from .models.creator import CreatorModel
from .models.judge import JudgeModel
from .data.dataset import TextDataset

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("training.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class GALMTrainer:
    """
    Main trainer class for the GALM project.
    
    This class implements the adversarial training loop between the
    Creator and Judge models.
    """
    
    def __init__(
        self,
        creator_model_path: str,
        judge_model_path: str,
        output_dir: str = "results",
        device: Optional[str] = None,
        creator_lr: float = 1e-6,
        judge_lr: float = 2e-5,
        max_length: int = 512,
        batch_size: int = 16,
        judge_update_interval: int = 5,
        creator_update_interval: int = 1,
        eval_interval: int = 100,
        save_interval: int = 500,
        log_interval: int = 10,
        use_wandb: bool = False,
    ):
        """
        Initialize the GALM trainer.
        
        Args:
            creator_model_path: Path to the Creator model
            judge_model_path: Path to the Judge model
            output_dir: Directory to save results
            device: Device to run on ('cpu', 'cuda', or None for auto)
            creator_lr: Learning rate for the Creator model
            judge_lr: Learning rate for the Judge model
            max_length: Maximum sequence length for generation
            batch_size: Batch size for training
            judge_update_interval: How often to update the Judge (in steps)
            creator_update_interval: How often to update the Creator (in steps)
            eval_interval: How often to evaluate (in steps)
            save_interval: How often to save models (in steps)
            log_interval: How often to log metrics (in steps)
            use_wandb: Whether to use Weights & Biases for logging
        """
        # Initialize device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        logger.info(f"Initializing GALM trainer on device: {self.device}")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        self.output_dir = output_dir
        
        # Load models
        logger.info("Loading Creator model")
        self.creator = CreatorModel(
            model_path=creator_model_path,
            device=self.device,
            max_length=max_length
        )
        
        logger.info("Loading Judge model")
        self.judge = JudgeModel(
            model_path=judge_model_path,
            device=self.device,
            max_length=max_length
        )
        
        # Set training parameters
        self.creator_lr = creator_lr
        self.judge_lr = judge_lr
        self.batch_size = batch_size
        self.max_length = max_length
        self.judge_update_interval = judge_update_interval
        self.creator_update_interval = creator_update_interval
        self.eval_interval = eval_interval
        self.save_interval = save_interval
        self.log_interval = log_interval
        
        # Initialize training state
        self.step = 0
        self.metrics = {
            "creator_rewards": [],
            "judge_losses": [],
            "judge_accuracy": [],
            "discrimination_gap": []
        }
        
        # Initialize Weights & Biases if requested
        self.use_wandb = use_wandb
        if use_wandb:
            try:
                import wandb
                wandb.init(project="galm", name=f"galm-{time.strftime('%Y%m%d-%H%M%S')}")
                wandb.config.update({
                    "creator_model": creator_model_path,
                    "judge_model": judge_model_path,
                    "creator_lr": creator_lr,
                    "judge_lr": judge_lr,
                    "batch_size": batch_size,
                    "max_length": max_length
                })
                logger.info("Weights & Biases initialized")
            except ImportError:
                logger.warning("wandb not installed. Disabling W&B logging.")
                self.use_wandb = False
        
        logger.info("GALM trainer initialized")
    
    def save_checkpoint(self, name: str = "checkpoint") -> str:
        """
        Save a training checkpoint.
        
        Args:
            name: Name for the checkpoint
            
        Returns:
            Path to the saved checkpoint directory
        """
        checkpoint_dir = os.path.join(self.output_dir, f"{name}_{self.step}")
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Save models
        creator_path = os.path.join(checkpoint_dir, "creator")
        judge_path = os.path.join(checkpoint_dir, "judge")
        
        self.creator.save(creator_path)
        self.judge.save(judge_path)
        
        # Save metrics
        metrics_path = os.path.join(checkpoint_dir, "metrics.json")
        with open(metrics_path, "w") as f:
            json.dump(self.metrics, f, indent=2)
        
        # Save training state
        state_path = os.path.join(checkpoint_dir, "training_state.json")
        with open(state_path, "w") as f:
            json.dump({
                "step": self.step,
                "creator_lr": self.creator_lr,
                "judge_lr": self.judge_lr,
                "timestamp": time.time()
            }, f, indent=2)
        
        logger.info(f"Checkpoint saved to {checkpoint_dir}")
        return checkpoint_dir
    
    def load_checkpoint(self, checkpoint_dir: str) -> None:
        """
        Load a training checkpoint.
        
        Args:
            checkpoint_dir: Path to the checkpoint directory
        """
        logger.info(f"Loading checkpoint from {checkpoint_dir}")
        
        # Load models
        creator_path = os.path.join(checkpoint_dir, "creator")
        judge_path = os.path.join(checkpoint_dir, "judge")
        
        self.creator = CreatorModel(
            model_path=creator_path,
            device=self.device,
            max_length=self.max_length
        )
        
        self.judge = JudgeModel(
            model_path=judge_path,
            device=self.device,
            max_length=self.max_length
        )
        
        # Load metrics
        metrics_path = os.path.join(checkpoint_dir, "metrics.json")
        with open(metrics_path, "r") as f:
            self.metrics = json.load(f)
        
        # Load training state
        state_path = os.path.join(checkpoint_dir, "training_state.json")
        with open(state_path, "r") as f:
            state = json.load(f)
            self.step = state["step"]
            self.creator_lr = state["creator_lr"]
            self.judge_lr = state["judge_lr"]
        
        logger.info(f"Checkpoint loaded, resuming from step {self.step}")
    
    def plot_metrics(self, save_path: Optional[str] = None) -> None:
        """
        Plot training metrics.
        
        Args:
            save_path: Optional path to save the plot
        """
        fig, axs = plt.subplots(2, 2, figsize=(12, 10))
        
        # Plot creator rewards
        if self.metrics["creator_rewards"]:
            axs[0, 0].plot(self.metrics["creator_rewards"])
            axs[0, 0].set_title("Creator Rewards")
            axs[0, 0].set_xlabel("Steps")
            axs[0, 0].set_ylabel("Reward")
        
        # Plot judge losses
        if self.metrics["judge_losses"]:
            axs[0, 1].plot(self.metrics["judge_losses"])
            axs[0, 1].set_title("Judge Loss")
            axs[0, 1].set_xlabel("Steps")
            axs[0, 1].set_ylabel("Loss")
        
        # Plot judge accuracy
        if self.metrics["judge_accuracy"]:
            axs[1, 0].plot(self.metrics["judge_accuracy"])
            axs[1, 0].set_title("Judge Accuracy")
            axs[1, 0].set_xlabel("Steps")
            axs[1, 0].set_ylabel("Accuracy")
            axs[1, 0].set_ylim(0, 1)
        
        # Plot discrimination gap
        if self.metrics["discrimination_gap"]:
            axs[1, 1].plot(self.metrics["discrimination_gap"])
            axs[1, 1].set_title("Discrimination Gap")
            axs[1, 1].set_xlabel("Steps")
            axs[1, 1].set_ylabel("Gap")
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path)
            logger.info(f"Metrics plot saved to {save_path}")
        
        plt.close(fig)
    
    def reward_function(self, texts: List[str]) -> List[float]:
        """
        Calculate rewards for generated texts using the Judge model.
        
        Args:
            texts: List of generated texts
            
        Returns:
            List of reward values
        """
        # Use the Judge model to score the texts
        scores = self.judge.score(texts)
        return scores
    
    def train_step(
        self,
        real_batch: List[str],
        prompts: Optional[List[str]] = None
    ) -> Dict[str, float]:
        """
        Perform a single training step.
        
        Args:
            real_batch: Batch of real texts
            prompts: Optional list of prompts for the Creator
            
        Returns:
            Dictionary with metrics for this step
        """
        step_metrics = {}
        
        # If prompts not provided, use empty strings
        if prompts is None:
            prompts = [""] * min(self.batch_size, len(real_batch))
        
        # Update Creator
        if self.step % self.creator_update_interval == 0:
            # Generate text with REINFORCE
            generated_texts, rewards, mean_reward = self.creator.train_reinforce(
                reward_fn=self.reward_function,
                prompt=prompts,
                num_samples=self.batch_size,
                max_new_tokens=self.max_length // 2,
                temperature=1.0,
                learning_rate=self.creator_lr
            )
            
            step_metrics["creator_reward"] = mean_reward
            self.metrics["creator_rewards"].append(mean_reward)
            
            # Log generated texts occasionally
            if self.step % self.log_interval == 0:
                sample_idx = random.randint(0, len(generated_texts) - 1)
                logger.info(f"Sample generation (reward: {rewards[sample_idx]:.4f}):")
                logger.info(f"Prompt: {prompts[sample_idx % len(prompts)]}")
                logger.info(f"Generated: {generated_texts[sample_idx][:200]}...")
        else:
            # Just generate text without updating
            generated_texts = self.creator.generate(
                prompt=prompts,
                max_new_tokens=self.max_length // 2,
                temperature=1.0,
                num_return_sequences=self.batch_size
            )
        
        # Update Judge
        if self.step % self.judge_update_interval == 0:
            # Ensure real_batch and generated_texts have the same length
            min_len = min(len(real_batch), len(generated_texts))
            real_batch = real_batch[:min_len]
            generated_texts = generated_texts[:min_len]
            
            # Train the judge on real vs. generated text
            judge_loss = self.judge.train_step(
                real_texts=real_batch,
                generated_texts=generated_texts,
                learning_rate=self.judge_lr,
                batch_size=min(8, min_len)
            )
            
            step_metrics["judge_loss"] = judge_loss
            self.metrics["judge_losses"].append(judge_loss)
        
        # Increment step
        self.step += 1
        
        # Log metrics to W&B if enabled
        if self.use_wandb and self.step % self.log_interval == 0:
            import wandb
            wandb.log(step_metrics, step=self.step)
        
        return step_metrics
    
    def evaluate(self, eval_dataset: TextDataset) -> Dict[str, float]:
        """
        Evaluate the models on a dataset.
        
        Args:
            eval_dataset: Dataset for evaluation
            
        Returns:
            Dictionary with evaluation metrics
        """
        logger.info(f"Evaluating at step {self.step}")
        
        # Get a sample of real texts
        real_texts = eval_dataset.get_samples(100)
        
        # Get prompts and generate text
        prompts = [""] * 100  # Use empty prompts for evaluation
        
        generated_texts = self.creator.generate(
            prompt=prompts,
            max_new_tokens=self.max_length // 2,
            temperature=1.0,
            num_return_sequences=1
        )
        
        # Evaluate Judge on these texts
        metrics = self.judge.evaluate(
            real_texts=real_texts,
            generated_texts=generated_texts,
            batch_size=8
        )
        
        # Save metrics
        self.metrics["judge_accuracy"].append(metrics["accuracy"])
        self.metrics["discrimination_gap"].append(metrics["discrimination_gap"])
        
        # Save sample generations
        samples_dir = os.path.join(self.output_dir, "samples")
        os.makedirs(samples_dir, exist_ok=True)
        
        sample_path = os.path.join(samples_dir, f"samples_step_{self.step}.txt")
        with open(sample_path, "w") as f:
            f.write(f"Samples at step {self.step}\n")
            f.write("=" * 50 + "\n\n")
            
            for i, (prompt, gen_text) in enumerate(zip(prompts[:5], generated_texts[:5])):
                f.write(f"Sample {i+1}:\n")
                if prompt:
                    f.write(f"Prompt: {prompt}\n")
                f.write(f"Generated: {gen_text}\n\n")
                f.write("-" * 50 + "\n\n")
        
        # Plot metrics
        plot_path = os.path.join(self.output_dir, "metrics.png")
        self.plot_metrics(save_path=plot_path)
        
        # Log to W&B if enabled
        if self.use_wandb:
            import wandb
            wandb.log(metrics, step=self.step)
        
        logger.info(f"Evaluation complete - Accuracy: {metrics['accuracy']:.4f}, Gap: {metrics['discrimination_gap']:.4f}")
        return metrics
    
    def train(
        self, 
        train_dataset: TextDataset,
        eval_dataset: Optional[TextDataset] = None,
        num_steps: int = 10000,
        prompt_prefixes: Optional[List[str]] = None
    ) -> None:
        """
        Run the full training loop.
        
        Args:
            train_dataset: Dataset for training
            eval_dataset: Dataset for evaluation (defaults to train_dataset if None)
            num_steps: Number of training steps
            prompt_prefixes: Optional list of prompt prefixes to use
        """
        logger.info(f"Starting training for {num_steps} steps")
        
        # Set up evaluation dataset
        if eval_dataset is None:
            eval_dataset = train_dataset
        
        # Set up progress bar
        progress_bar = tqdm(range(num_steps), desc="Training")
        
        # Training loop
        while self.step < num_steps:
            # Get a batch of real text
            real_batch = train_dataset.get_batch(self.batch_size)
            
            # Generate prompts (empty or from prefixes)
            if prompt_prefixes:
                prompts = [random.choice(prompt_prefixes) for _ in range(self.batch_size)]
            else:
                prompts = [""] * self.batch_size
            
            # Run a training step
            metrics = self.train_step(real_batch, prompts)
            
            # Update progress bar
            progress_bar.update(1)
            if metrics and self.step % self.log_interval == 0:
                progress_desc = f"Step {self.step}"
                if "creator_reward" in metrics:
                    progress_desc += f" | Reward: {metrics['creator_reward']:.4f}"
                if "judge_loss" in metrics:
                    progress_desc += f" | Judge Loss: {metrics['judge_loss']:.4f}"
                progress_bar.set_description(progress_desc)
            
            # Run evaluation
            if self.step % self.eval_interval == 0:
                self.evaluate(eval_dataset)
            
            # Save checkpoint
            if self.step % self.save_interval == 0:
                self.save_checkpoint()
        
        # Final evaluation and save
        self.evaluate(eval_dataset)
        self.save_checkpoint(name="final")
        
        logger.info("Training complete!")
    
    def generate_samples(
        self,
        prompts: List[str],
        output_file: Optional[str] = None,
        num_samples: int = 1,
        max_new_tokens: int = 256,
        temperature: float = 0.8
    ) -> List[str]:
        """
        Generate samples from the Creator model.
        
        Args:
            prompts: List of prompts
            output_file: Optional file to save samples to
            num_samples: Number of samples per prompt
            max_new_tokens: Maximum new tokens to generate
            temperature: Temperature for generation
            
        Returns:
            List of generated texts
        """
        logger.info(f"Generating {len(prompts) * num_samples} samples")
        
        all_samples = []
        
        for prompt in tqdm(prompts, desc="Generating"):
            samples = self.creator.generate(
                prompt=prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                num_return_sequences=num_samples
            )
            
            all_samples.extend(samples)
        
        # Save to file if requested
        if output_file:
            with open(output_file, "w") as f:
                f.write(f"Generated samples (temperature={temperature})\n")
                f.write("=" * 50 + "\n\n")
                
                for i, (prompt, sample) in enumerate(zip(prompts * num_samples, all_samples)):
                    f.write(f"Sample {i+1}:\n")
                    f.write(f"Prompt: {prompt}\n")
                    f.write(f"Generated: {sample}\n\n")
                    f.write("-" * 50 + "\n\n")
            
            logger.info(f"Samples saved to {output_file}")
        
        return all_samples


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description="Train GALM models")
    
    # Model paths
    parser.add_argument("--creator", type=str, required=True, help="Path to Creator model")
    parser.add_argument("--judge", type=str, required=True, help="Path to Judge model")
    
    # Data paths
    parser.add_argument("--data_dir", type=str, required=True, help="Path to processed data directory")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name in data directory")
    
    # Output path
    parser.add_argument("--output_dir", type=str, default="results", help="Output directory")
    
    # Training parameters
    parser.add_argument("--steps", type=int, default=10000, help="Number of training steps")
    parser.add_argument("--creator_lr", type=float, default=1e-6, help="Learning rate for Creator")
    parser.add_argument("--judge_lr", type=float, default=2e-5, help="Learning rate for Judge")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for training")
    parser.add_argument("--max_length", type=int, default=512, help="Maximum sequence length")
    
    # Logging and checkpointing
    parser.add_argument("--eval_interval", type=int, default=100, help="Evaluation interval")
    parser.add_argument("--save_interval", type=int, default=500, help="Checkpoint save interval")
    parser.add_argument("--use_wandb", action="store_true", help="Use Weights & Biases for logging")
    
    # Resume training
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint directory")
    
    args = parser.parse_args()
    
    # Set up output directory
    output_dir = os.path.join(args.output_dir, f"run_{time.strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(output_dir, exist_ok=True)
    
    # Load dataset
    from .data.dataset import TextDataset
    dataset_path = os.path.join(args.data_dir, args.dataset.replace("/", "_"))
    
    train_dataset = TextDataset(
        data_dir=dataset_path,
        split="train"
    )
    
    val_dataset = TextDataset(
        data_dir=dataset_path,
        split="val"
    )
    
    logger.info(f"Loaded datasets: {len(train_dataset)} train, {len(val_dataset)} validation")
    
    # Initialize trainer
    trainer = GALMTrainer(
        creator_model_path=args.creator,
        judge_model_path=args.judge,
        output_dir=output_dir,
        creator_lr=args.creator_lr,
        judge_lr=args.judge_lr,
        batch_size=args.batch_size,
        max_length=args.max_length,
        eval_interval=args.eval_interval,
        save_interval=args.save_interval,
        use_wandb=args.use_wandb
    )
    
    # Resume from checkpoint if specified
    if args.resume:
        trainer.load_checkpoint(args.resume)
    
    # Run training
    trainer.train(
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        num_steps=args.steps
    )
    
    return 0


if __name__ == "__main__":
    exit(main()) 