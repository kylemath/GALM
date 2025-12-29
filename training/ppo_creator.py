#!/usr/bin/env python3
"""
GALM PPO Implementation for Creator

This script implements a simplified version of the Proximal Policy Optimization (PPO)
algorithm for training the Creator model. PPO is more stable than basic REINFORCE,
offering better sample efficiency and performance.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import logging
from typing import Dict, List, Tuple, Union, Optional

from transformers import AutoModelForCausalLM, AutoTokenizer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("ppo_creator.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class PPOCreator(nn.Module):
    """
    Creator model trained with Proximal Policy Optimization (PPO).
    
    PPO is an on-policy algorithm that limits the policy update to prevent
    large, destabilizing changes. It uses a clipped objective function
    to ensure the new policy doesn't deviate too far from the old one.
    """
    
    def __init__(
        self,
        model_name: str,
        device: Optional[torch.device] = None,
        max_length: int = 128,
        clip_ratio: float = 0.2,
        target_kl: float = 0.01,
        entropy_coef: float = 0.01,
        value_coef: float = 0.5
    ):
        """
        Initialize the PPO Creator model.
        
        Args:
            model_name: Pretrained model name or path
            device: Device to use for tensor operations
            max_length: Maximum sequence length
            clip_ratio: PPO clipping parameter (epsilon)
            target_kl: Target KL divergence for early stopping
            entropy_coef: Entropy bonus coefficient
            value_coef: Value loss coefficient
        """
        super().__init__()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.clip_ratio = clip_ratio
        self.target_kl = target_kl
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.max_length = max_length
        
        logger.info(f"Initializing PPO Creator model ({model_name}) on {self.device}")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            logger.info("Setting pad_token to eos_token for Creator")
        
        # Load LLM model
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.to(self.device)
        
        # Add value head for estimating state values (critic)
        # This shares most parameters with the policy network
        self.value_head = nn.Linear(
            self.model.config.hidden_size, 
            1,
            device=self.device
        )
        
        logger.info(f"PPO Creator initialized with clip_ratio={clip_ratio}, "
                   f"target_kl={target_kl}, entropy_coef={entropy_coef}")
    
    def get_action_and_value(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        past_probs: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Get next token action, probabilities, and state value.
        
        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            past_probs: Previous action probabilities (for KL div calculation)
            
        Returns:
            Dictionary with action, log_prob, value, entropy, and optionally kl_div
        """
        # Forward pass
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True
        )
        
        # Get logits for next token
        logits = outputs.logits[:, -1, :]
        
        # Get action probabilities
        probs = F.softmax(logits, dim=-1)
        log_probs = F.log_softmax(logits, dim=-1)
        
        # Sample action
        action = torch.multinomial(probs, num_samples=1)
        
        # Get log probability of selected action
        action_log_prob = torch.gather(log_probs, 1, action)
        
        # Calculate entropy
        entropy = -torch.sum(probs * log_probs, dim=-1, keepdim=True)
        
        # Calculate value (critic output)
        hidden_states = outputs.hidden_states[-1]
        value = self.value_head(hidden_states[:, -1, :])
        
        result = {
            "action": action,
            "log_prob": action_log_prob,
            "value": value,
            "entropy": entropy,
            "probs": probs
        }
        
        # Calculate KL divergence if past_probs provided
        if past_probs is not None:
            eps = 1e-8  # Avoid division by zero
            kl_div = probs * (torch.log(probs + eps) - torch.log(past_probs + eps))
            kl_div = torch.sum(kl_div, dim=-1, keepdim=True)
            result["kl_div"] = kl_div
        
        return result
    
    def generate_experience(
        self,
        prompts: Union[str, List[str]],
        max_new_tokens: int = 32,
        temperature: float = 1.0
    ) -> Dict[str, torch.Tensor]:
        """
        Generate text and collect experience for PPO training.
        
        This method:
        1. Runs forward passes to generate text
        2. Collects action probabilities, values, etc. for each step
        3. Stores experience for later PPO updates
        
        Args:
            prompts: Input prompts to generate from
            max_new_tokens: Maximum number of new tokens to generate
            temperature: Sampling temperature
            
        Returns:
            Dictionary of experience data for PPO training
        """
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
        
        # Initialize storage
        batch_size = len(prompts)
        actions = []
        log_probs = []
        values = []
        entropies = []
        rewards = torch.zeros(batch_size, max_new_tokens, device=self.device)
        
        # Generate tokens step by step and collect experience
        current_ids = inputs["input_ids"]
        current_mask = inputs["attention_mask"]
        
        for t in range(max_new_tokens):
            # Get action and value for current state
            with torch.no_grad():  # No gradients needed when collecting experience
                outputs = self.get_action_and_value(current_ids, current_mask)
            
            # Store experience
            actions.append(outputs["action"])
            log_probs.append(outputs["log_prob"])
            values.append(outputs["value"])
            entropies.append(outputs["entropy"])
            
            # Update sequence with new token
            current_ids = torch.cat([current_ids, outputs["action"]], dim=1)
            
            # Update attention mask
            token_mask = torch.ones_like(outputs["action"])
            current_mask = torch.cat([current_mask, token_mask], dim=1)
            
            # Check for early stopping (all sequences generated EOS)
            if (outputs["action"] == self.tokenizer.eos_token_id).all():
                # Pad remaining steps with zeros
                for _ in range(t + 1, max_new_tokens):
                    actions.append(torch.zeros_like(outputs["action"]))
                    log_probs.append(torch.zeros_like(outputs["log_prob"]))
                    values.append(torch.zeros_like(outputs["value"]))
                    entropies.append(torch.zeros_like(outputs["entropy"]))
                break
        
        # Decode generated text
        generated_texts = self.tokenizer.batch_decode(current_ids, skip_special_tokens=True)
        
        # Compile experience
        experience = {
            "states": current_ids,
            "attention_masks": current_mask,
            "actions": torch.cat(actions, dim=1),
            "log_probs": torch.cat(log_probs, dim=1),
            "values": torch.cat(values, dim=1),
            "entropies": torch.cat(entropies, dim=1),
            "rewards": rewards,  # To be filled by judge evaluation
            "texts": generated_texts
        }
        
        return experience
    
    def update_policy(
        self,
        experience: Dict[str, torch.Tensor],
        optimizer: torch.optim.Optimizer,
        num_epochs: int = 4,
        batch_size: int = 64
    ) -> Dict[str, float]:
        """
        Update policy using PPO.
        
        Args:
            experience: Dictionary of collected experience
            optimizer: Optimizer for model parameters
            num_epochs: Number of optimization epochs
            batch_size: Mini-batch size for updates
            
        Returns:
            Dictionary of training metrics
        """
        # Compute returns and advantages
        returns, advantages = self.compute_returns_and_advantages(
            values=experience["values"],
            rewards=experience["rewards"]
        )
        
        # Initialize metrics
        metrics = {
            "policy_loss": 0.0,
            "value_loss": 0.0,
            "entropy": 0.0,
            "kl_div": 0.0,
            "clip_fraction": 0.0
        }
        
        # Recreate inputs for each timestep
        states = experience["states"]
        attention_masks = experience["attention_masks"]
        old_log_probs = experience["log_probs"]
        
        # PPO training loop
        for epoch in range(num_epochs):
            # Shuffle data for mini-batches
            indices = torch.randperm(returns.size(0))
            
            # Mini-batch updates
            for start_idx in range(0, len(indices), batch_size):
                # Get mini-batch indices
                end_idx = min(start_idx + batch_size, len(indices))
                mb_indices = indices[start_idx:end_idx]
                
                # Get old action probabilities (for KL div calculation)
                with torch.no_grad():
                    outputs = self.model(
                        input_ids=states[mb_indices],
                        attention_mask=attention_masks[mb_indices]
                    )
                    old_probs = F.softmax(outputs.logits[:, -1, :], dim=-1)
                
                # Get new action probabilities and values
                outputs = self.get_action_and_value(
                    input_ids=states[mb_indices],
                    attention_mask=attention_masks[mb_indices],
                    past_probs=old_probs
                )
                
                # Get mini-batch advantages and returns
                mb_advantages = advantages[mb_indices]
                mb_returns = returns[mb_indices]
                
                # For sequence-level rewards, use mean across timesteps for value target
                # outputs["value"] is [batch, 1], mb_returns is [batch, seq_len]
                mb_returns_mean = mb_returns.mean(dim=1, keepdim=True)
                
                # Also use mean advantage for policy (sequence-level reward)
                mb_advantages_mean = mb_advantages.mean(dim=1, keepdim=True)
                
                # Normalize advantages
                mb_advantages_mean = (mb_advantages_mean - mb_advantages_mean.mean()) / (mb_advantages_mean.std() + 1e-8)
                
                # Calculate PPO ratio
                ratio = torch.exp(outputs["log_prob"] - old_log_probs[mb_indices].mean(dim=1, keepdim=True))
                
                # Clipped objective
                clip_adv = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * mb_advantages_mean
                policy_loss = -torch.min(ratio * mb_advantages_mean, clip_adv).mean()
                
                # Value loss - both are now [batch, 1]
                value_loss = F.mse_loss(outputs["value"], mb_returns_mean)
                
                # Entropy bonus
                entropy_loss = -outputs["entropy"].mean()
                
                # Total loss
                loss = policy_loss + self.value_coef * value_loss + self.entropy_coef * entropy_loss
                
                # Backprop and update
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=0.5)
                optimizer.step()
                
                # Update metrics
                metrics["policy_loss"] += policy_loss.item()
                metrics["value_loss"] += value_loss.item()
                metrics["entropy"] += -entropy_loss.item()
                metrics["kl_div"] += outputs["kl_div"].mean().item()
                metrics["clip_fraction"] += ((ratio > 1 + self.clip_ratio) | (ratio < 1 - self.clip_ratio)).float().mean().item()
                
                # Early stopping based on KL divergence
                if outputs["kl_div"].mean() > 1.5 * self.target_kl:
                    logger.info(f"Early stopping at epoch {epoch} due to high KL divergence")
                    break
        
        # Average metrics across update steps
        total_updates = num_epochs * (len(indices) // batch_size + 1)
        for key in metrics:
            metrics[key] /= total_updates
        
        return metrics
    
    def compute_returns_and_advantages(
        self,
        values: torch.Tensor,
        rewards: torch.Tensor,
        gamma: float = 0.99,
        lambda_: float = 0.95
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute returns and advantages using Generalized Advantage Estimation (GAE).
        
        Args:
            values: Value estimates [batch_size, seq_len]
            rewards: Rewards [batch_size, seq_len]
            gamma: Discount factor
            lambda_: GAE parameter
            
        Returns:
            Tuple of (returns, advantages)
        """
        # Ensure values and rewards have the same shape
        batch_size, seq_len = rewards.shape
        if values.shape != rewards.shape:
            # Resize if needed
            values = values[:, :seq_len]
        
        # Initialize arrays
        returns = torch.zeros_like(rewards)
        advantages = torch.zeros_like(rewards)
        
        # Set final value estimate for incomplete episodes
        last_value = values[:, -1]
        last_gae_lam = 0
        
        # Loop backwards through sequence
        for t in reversed(range(seq_len)):
            # For terminal steps, next_value and next_non_terminal are 0
            next_value = last_value if t == seq_len - 1 else values[:, t + 1]
            
            # Calculate TD error
            delta = rewards[:, t] + gamma * next_value - values[:, t]
            
            # Calculate GAE
            last_gae_lam = delta + gamma * lambda_ * last_gae_lam
            advantages[:, t] = last_gae_lam
        
        # Calculate returns
        returns = advantages + values
        
        return returns, advantages

def train_ppo_step(
    creator: PPOCreator,
    judge_model,
    prompts: List[str],
    optimizer: torch.optim.Optimizer,
    ppo_epochs: int = 4,
    batch_size: int = 64,
    reward_floor: float = 0.01,
    use_log_rewards: bool = True
) -> Dict[str, float]:
    """
    Train the PPO Creator model for one step.
    
    Args:
        creator: PPO Creator model
        judge_model: Judge model with score() method
        prompts: List of prompts to generate from
        optimizer: Optimizer for Creator model
        ppo_epochs: Number of epochs for PPO updates
        batch_size: Mini-batch size
        reward_floor: Minimum reward to prevent gradient death
        use_log_rewards: Use log transformation for better gradient flow
        
    Returns:
        Dictionary of training metrics
    """
    creator.model.train()
    
    # Generate experience
    experience = creator.generate_experience(
        prompts=prompts,
        max_new_tokens=32,
        temperature=0.8
    )
    
    # Get rewards from Judge
    with torch.no_grad():
        raw_rewards = judge_model.score(experience["texts"])
    
    # Apply reward shaping to prevent gradient death when judge is very accurate
    rewards = torch.clamp(raw_rewards, min=reward_floor)
    if use_log_rewards:
        # Log transform: provides stronger gradients for small rewards
        # Shift so that reward=0.5 maps to 0
        rewards = torch.log(rewards + 1e-8) - torch.log(torch.tensor(0.5, device=rewards.device))
    
    # Update experience with shaped rewards
    # rewards is [batch_size], we need [batch_size, seq_len] with same reward per sequence
    if rewards.dim() == 1:
        rewards = rewards.unsqueeze(1)
    experience["rewards"] = rewards.expand(-1, experience["values"].size(1)).clone()
    
    # Update policy with PPO
    metrics = creator.update_policy(
        experience=experience,
        optimizer=optimizer,
        num_epochs=ppo_epochs,
        batch_size=batch_size
    )
    
    # Add creator rewards to metrics (raw reward for interpretability)
    metrics["creator_rewards"] = raw_rewards.mean().item()
    
    return metrics

# Test standalone execution
if __name__ == "__main__":
    import argparse
    import torch.optim as optim
    from training.small_scale_training import SmallJudge
    
    parser = argparse.ArgumentParser(description="Test PPO Creator training")
    parser.add_argument("--creator", type=str, default="facebook/opt-125m", help="Creator model")
    parser.add_argument("--judge", type=str, default="facebook/opt-125m", help="Judge model")
    parser.add_argument("--clip_ratio", type=float, default=0.2, help="PPO clip ratio")
    parser.add_argument("--target_kl", type=float, default=0.01, help="Target KL divergence")
    parser.add_argument("--entropy_coef", type=float, default=0.01, help="Entropy coefficient")
    
    args = parser.parse_args()
    
    # Initialize models
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    creator = PPOCreator(
        model_name=args.creator,
        device=device,
        clip_ratio=args.clip_ratio,
        target_kl=args.target_kl,
        entropy_coef=args.entropy_coef
    )
    judge = SmallJudge(args.judge, device)
    
    # Initialize optimizer
    optimizer = optim.AdamW(creator.parameters(), lr=2e-5)
    
    # Test one training step
    prompts = ["Write a sentence: "] * 4
    metrics = train_ppo_step(
        creator=creator,
        judge_model=judge,
        prompts=prompts,
        optimizer=optimizer,
        ppo_epochs=4,
        batch_size=2  # Small batch for testing
    )
    
    print(f"PPO training step completed with metrics: {metrics}") 