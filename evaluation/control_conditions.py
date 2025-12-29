#!/usr/bin/env python3
"""
GALM Control Conditions

This module implements the control conditions needed for rigorous evaluation:

1. RANDOM REWARD: Train with random rewards (answers: is any training signal enough?)
2. STATIC JUDGE: Train with frozen judge (answers: is co-evolution necessary?)
3. STANDARD FINETUNE: Traditional supervised fine-tuning (answers: is RL needed?)

These controls answer: "Is the improvement from adversarial co-evolution, 
or just from ANY training?"

EXPERIMENTAL DESIGN:
====================
Condition           | Creator Trained? | Judge Trained? | Reward Source
--------------------|------------------|----------------|---------------
Baseline            | No               | No             | N/A
Random Reward       | Yes (RL)         | No             | Random numbers
Static Judge        | Yes (RL)         | No             | Frozen pretrained
Co-evolving (GALM)  | Yes (RL)         | Yes            | Learned judge
Standard Finetune   | Yes (SFT)        | No             | Cross-entropy loss

If GALM >> Random Reward: Adversarial signal matters
If GALM >> Static Judge: Co-evolution matters  
If GALM >> Finetune: RL approach matters
"""

import os
import sys
import argparse
import json
import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from transformers import AutoModelForCausalLM, AutoTokenizer, get_scheduler
from torch.optim import AdamW

import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class RandomRewardTrainer:
    """
    Control condition: Train with random rewards.
    
    This answers: "Does ANY reward signal improve the model, 
    or does the reward need to be meaningful?"
    """
    
    def __init__(
        self,
        model_name: str = "facebook/opt-125m",
        device: str = "auto"
    ):
        if device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
        
        logger.info(f"Loading model {model_name} on {self.device}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.to(self.device)
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def train_step(
        self,
        prompts: List[str],
        optimizer: torch.optim.Optimizer,
        max_new_tokens: int = 32,
        temperature: float = 0.8,
    ) -> Dict[str, float]:
        """
        Train one step with random rewards.
        """
        self.model.train()
        
        # Generate text
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=64
        ).to(self.device)
        
        # Get logits for generation
        outputs = self.model(**inputs)
        logits = outputs.logits[:, -1, :] / temperature
        probs = F.softmax(logits, dim=-1)
        log_probs = F.log_softmax(logits, dim=-1)
        
        # Sample actions
        actions = torch.multinomial(probs, num_samples=1)
        action_log_probs = torch.gather(log_probs, 1, actions)
        
        # RANDOM REWARDS - this is the key difference!
        random_rewards = torch.rand(len(prompts), device=self.device)
        
        # REINFORCE loss
        loss = -torch.mean(action_log_probs.squeeze() * random_rewards)
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
        optimizer.step()
        
        return {
            "loss": loss.item(),
            "mean_reward": random_rewards.mean().item(),
        }
    
    def train(
        self,
        prompts: List[str],
        n_steps: int = 100,
        lr: float = 2e-5,
        batch_size: int = 4,
    ) -> Dict[str, List[float]]:
        """Run training loop with random rewards."""
        
        optimizer = AdamW(self.model.parameters(), lr=lr)
        metrics = {"loss": [], "reward": []}
        
        for step in tqdm(range(n_steps), desc="Random Reward Training"):
            # Sample batch
            batch_prompts = np.random.choice(prompts, size=batch_size).tolist()
            
            step_metrics = self.train_step(batch_prompts, optimizer)
            metrics["loss"].append(step_metrics["loss"])
            metrics["reward"].append(step_metrics["mean_reward"])
        
        return metrics
    
    def save(self, output_dir: str):
        """Save the trained model."""
        os.makedirs(output_dir, exist_ok=True)
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        logger.info(f"Saved random-reward model to {output_dir}")


class StandardFinetuner:
    """
    Control condition: Standard supervised fine-tuning.
    
    This answers: "Does the RL approach matter, 
    or would simple fine-tuning achieve the same result?"
    """
    
    def __init__(
        self,
        model_name: str = "facebook/opt-125m",
        device: str = "auto"
    ):
        if device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self.device = torch.device("mps")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
        
        logger.info(f"Loading model {model_name} on {self.device}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.to(self.device)
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def train(
        self,
        texts: List[str],
        n_epochs: int = 3,
        lr: float = 2e-5,
        batch_size: int = 4,
    ) -> Dict[str, List[float]]:
        """
        Standard supervised fine-tuning on target texts.
        """
        optimizer = AdamW(self.model.parameters(), lr=lr)
        
        n_steps = (len(texts) // batch_size) * n_epochs
        scheduler = get_scheduler(
            "linear",
            optimizer=optimizer,
            num_warmup_steps=n_steps // 10,
            num_training_steps=n_steps
        )
        
        metrics = {"loss": []}
        
        self.model.train()
        
        for epoch in range(n_epochs):
            # Shuffle data
            indices = np.random.permutation(len(texts))
            
            for i in tqdm(range(0, len(texts), batch_size), desc=f"Epoch {epoch+1}"):
                batch_indices = indices[i:i+batch_size]
                batch_texts = [texts[j] for j in batch_indices]
                
                # Tokenize
                inputs = self.tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=128
                ).to(self.device)
                
                # Forward pass with labels (standard LM loss)
                outputs = self.model(**inputs, labels=inputs["input_ids"])
                loss = outputs.loss
                
                # Backward
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                
                metrics["loss"].append(loss.item())
        
        return metrics
    
    def save(self, output_dir: str):
        """Save the fine-tuned model."""
        os.makedirs(output_dir, exist_ok=True)
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        logger.info(f"Saved fine-tuned model to {output_dir}")


def create_control_conditions(
    base_model: str = "facebook/opt-125m",
    training_texts: Optional[List[str]] = None,
    n_steps: int = 100,
    output_dir: str = "results/control_conditions"
):
    """
    Create all control condition models.
    
    Args:
        base_model: Base model to start from
        training_texts: Texts for fine-tuning (if None, uses default prompts)
        n_steps: Training steps for RL conditions
        output_dir: Output directory
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Default training data
    if training_texts is None:
        training_texts = [
            "The sun rises beautifully over the mountains.",
            "Creativity flows like a river through the mind.",
            "Time passes quietly in moments of reflection.",
            "Life teaches us lessons through every experience.",
            "Dreams inspire us to reach for the stars.",
            "Nature shows us the beauty of simplicity.",
            "Wisdom comes from understanding our mistakes.",
            "Love connects hearts across any distance.",
            "Hope shines brightest in the darkest hours.",
            "Knowledge grows when shared with others.",
        ] * 50  # Repeat for more data
    
    prompts = [
        "Write a creative sentence: ",
        "Express a thought: ",
        "Describe something beautiful: ",
        "Create a metaphor: ",
        "Write a wise saying: ",
    ]
    
    results = {}
    
    # 1. RANDOM REWARD CONTROL
    logger.info("\n" + "="*60)
    logger.info("Training RANDOM REWARD control")
    logger.info("="*60)
    
    random_trainer = RandomRewardTrainer(base_model)
    random_metrics = random_trainer.train(prompts, n_steps=n_steps)
    random_trainer.save(os.path.join(output_dir, "random_reward"))
    results["random_reward"] = random_metrics
    
    # Cleanup
    del random_trainer
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    # 2. STANDARD FINE-TUNING CONTROL
    logger.info("\n" + "="*60)
    logger.info("Training STANDARD FINE-TUNE control")
    logger.info("="*60)
    
    finetune_trainer = StandardFinetuner(base_model)
    finetune_metrics = finetune_trainer.train(training_texts, n_epochs=3)
    finetune_trainer.save(os.path.join(output_dir, "standard_finetune"))
    results["standard_finetune"] = finetune_metrics
    
    # Save results
    with open(os.path.join(output_dir, "control_training_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"\nControl conditions saved to {output_dir}")
    logger.info("Models created:")
    logger.info(f"  - {output_dir}/random_reward")
    logger.info(f"  - {output_dir}/standard_finetune")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Create GALM control conditions")
    
    parser.add_argument("--base_model", type=str, default="facebook/opt-125m",
                       help="Base model to start from")
    parser.add_argument("--n_steps", type=int, default=100,
                       help="Training steps for RL conditions")
    parser.add_argument("--output_dir", type=str, default="results/control_conditions",
                       help="Output directory")
    
    args = parser.parse_args()
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, f"controls_{timestamp}")
    
    create_control_conditions(
        base_model=args.base_model,
        n_steps=args.n_steps,
        output_dir=output_dir
    )


if __name__ == "__main__":
    main()

