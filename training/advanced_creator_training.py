#!/usr/bin/env python3
"""
GALM Advanced Creator Training

This script implements advanced reinforcement learning techniques for the Creator model,
including entropy bonuses to encourage exploration and prevent mode collapse.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from typing import Dict, List, Tuple, Union, Optional, Any

from training.small_scale_training import SmallCreator

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("advanced_creator_training.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class AdvancedCreator(SmallCreator):
    """
    Enhanced Creator model with advanced RL techniques including entropy bonuses.
    
    This extends the SmallCreator to include techniques that encourage exploration
    and prevent the model from converging to a small set of "safe" outputs.
    """
    
    def __init__(
        self,
        model_name: str,
        device: Optional[torch.device] = None,
        max_length: int = 128,
        entropy_weight: float = 0.01
    ):
        """
        Initialize the advanced Creator model.
        
        Args:
            model_name: Name or path of the pretrained model
            device: Device to use (cpu or cuda)
            max_length: Maximum sequence length
            entropy_weight: Weight of the entropy bonus (higher = more exploration)
        """
        super().__init__(model_name, device, max_length)
        self.entropy_weight = entropy_weight
        logger.info(f"Initialized AdvancedCreator with entropy_weight={entropy_weight}")
    
    def calculate_entropy(self, probs: torch.Tensor) -> torch.Tensor:
        """
        Calculate the entropy of a probability distribution.
        
        Higher entropy means more uncertainty/exploration in the distribution.
        
        Args:
            probs: Probability distribution tensor of shape [batch_size, vocab_size]
            
        Returns:
            Entropy tensor of shape [batch_size]
        """
        # Calculate entropy: -sum(p * log(p))
        # Add a small epsilon to avoid log(0)
        eps = 1e-8
        entropy = -torch.sum(probs * torch.log(probs + eps), dim=-1)
        return entropy
    
    def generate_with_entropy(
        self,
        prompts: Union[str, List[str]],
        max_new_tokens: int = 32,
        temperature: float = 1.0
    ) -> Tuple[List[str], torch.Tensor, torch.Tensor]:
        """
        Generate text with gradient tracking and calculate entropy for each step.
        
        This is an enhanced version of generate_with_gradients that also tracks
        the entropy of the token distributions.
        
        Args:
            prompts: Input prompts
            max_new_tokens: Maximum number of new tokens to generate
            temperature: Sampling temperature
            
        Returns:
            Tuple of (generated_texts, token_log_probs, entropy_values)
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
        
        # Get input IDs from prompt
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        batch_size = input_ids.shape[0]
        
        # Storage for token probabilities, entropy, and full sequence
        token_log_probs = []
        entropy_values = []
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
            
            # Calculate entropy
            entropy = self.calculate_entropy(probs)
            entropy_values.append(entropy.unsqueeze(1))
            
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
        
        # Convert token log probs and entropy to tensors [batch_size, seq_len]
        token_log_probs = torch.cat(token_log_probs, dim=1)
        entropy_values = torch.cat(entropy_values, dim=1)
        
        # Decode the complete sequences
        generated_texts = self.tokenizer.batch_decode(current_ids, skip_special_tokens=True)
        
        return generated_texts, token_log_probs, entropy_values
    
    def calculate_loss_with_entropy_bonus(
        self,
        token_log_probs: torch.Tensor,
        rewards: torch.Tensor,
        entropy_values: torch.Tensor
    ) -> torch.Tensor:
        """
        Calculate the loss with entropy bonus.
        
        This combines the REINFORCE loss with an entropy bonus to encourage exploration.
        
        Args:
            token_log_probs: Log probabilities of selected tokens [batch_size, seq_len]
            rewards: Rewards from Judge [batch_size]
            entropy_values: Entropy of token distributions [batch_size, seq_len]
            
        Returns:
            Loss tensor (scalar)
        """
        # Standard REINFORCE loss: -log_prob * reward
        # We want to maximize reward, so we minimize -log_prob * reward
        reinforce_loss = -torch.mean(token_log_probs * rewards.unsqueeze(1))
        
        # Entropy bonus (negative because we want to maximize entropy)
        # Higher entropy = more exploration
        entropy_bonus = -torch.mean(entropy_values)
        
        # Combined loss: minimize REINFORCE loss, maximize entropy
        combined_loss = reinforce_loss - self.entropy_weight * entropy_bonus
        
        logger.debug(f"REINFORCE loss: {reinforce_loss.item():.4f}, "
                    f"Entropy bonus: {entropy_bonus.item():.4f}, "
                    f"Combined loss: {combined_loss.item():.4f}")
        
        return combined_loss

def train_creator_step_with_entropy(
    creator: AdvancedCreator,
    judge: Any,  # Can be SmallJudge
    prompts: List[str],
    optimizer: torch.optim.Optimizer,
    entropy_weight: float = 0.01
) -> Dict[str, float]:
    """
    Train the Creator model for one step using entropy-boosted REINFORCE.
    
    Args:
        creator: AdvancedCreator model
        judge: Judge model
        prompts: List of prompts to generate from
        optimizer: Optimizer for the Creator
        entropy_weight: Weight of the entropy bonus
        
    Returns:
        Dictionary with metrics (rewards, entropy, loss)
    """
    creator.model.train()
    optimizer.zero_grad()
    
    # Generate text with tracked gradients and entropy
    generated_texts, token_log_probs, entropy_values = creator.generate_with_entropy(
        prompts=prompts,
        max_new_tokens=32,
        temperature=0.8
    )
    
    # Get rewards from Judge
    with torch.no_grad():
        rewards = judge.score(generated_texts)
    
    # Calculate loss with entropy bonus
    loss = creator.calculate_loss_with_entropy_bonus(
        token_log_probs=token_log_probs,
        rewards=rewards,
        entropy_values=entropy_values
    )
    
    # Backprop and update Creator
    loss.backward()
    
    # Gradient clipping
    torch.nn.utils.clip_grad_norm_(creator.model.parameters(), max_norm=1.0)
    
    # Update parameters
    optimizer.step()
    
    # Return metrics
    return {
        "creator_rewards": rewards.mean().item(),
        "creator_loss": loss.item(),
        "entropy": entropy_values.mean().item()
    }

if __name__ == "__main__":
    # This script is intended to be imported and used as part of the training pipeline
    # But we provide a simple test case here
    
    import argparse
    import torch.optim as optim
    from training.small_scale_training import SmallJudge
    
    parser = argparse.ArgumentParser(description="Test advanced Creator training")
    parser.add_argument("--creator", type=str, default="facebook/opt-125m", help="Creator model")
    parser.add_argument("--judge", type=str, default="facebook/opt-125m", help="Judge model")
    parser.add_argument("--entropy_weight", type=float, default=0.01, help="Entropy bonus weight")
    
    args = parser.parse_args()
    
    # Initialize models
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    creator = AdvancedCreator(args.creator, device, entropy_weight=args.entropy_weight)
    judge = SmallJudge(args.judge, device)
    
    # Initialize optimizer
    optimizer = optim.AdamW(creator.model.parameters(), lr=2e-5)
    
    # Test one training step
    prompts = ["Write a sentence: "] * 4
    metrics = train_creator_step_with_entropy(
        creator=creator,
        judge=judge,
        prompts=prompts,
        optimizer=optimizer,
        entropy_weight=args.entropy_weight
    )
    
    print(f"Training step completed with metrics: {metrics}") 