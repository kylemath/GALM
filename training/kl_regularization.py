#!/usr/bin/env python3
"""
GALM KL Regularization

This module implements KL divergence regularization techniques to prevent
mode collapse in the Creator model. By penalizing large divergences from
a reference distribution or model, we can ensure the Creator maintains
diversity in its outputs while still learning to fool the Judge.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import logging
from typing import Dict, List, Tuple, Union, Optional

from transformers import AutoModelForCausalLM, AutoTokenizer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("kl_regularization.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class KLRegularizedCreator(nn.Module):
    """
    Creator model with KL divergence regularization against a reference model.
    
    This helps prevent mode collapse by ensuring the Creator doesn't stray
    too far from the reference model's distribution.
    """
    
    def __init__(
        self,
        model_name: str,
        reference_model_name: Optional[str] = None,
        device: Optional[torch.device] = None,
        max_length: int = 128,
        kl_weight: float = 0.01
    ):
        """
        Initialize the KL-regularized Creator model.
        
        Args:
            model_name: Name or path of the Creator model
            reference_model_name: Name or path of the reference model.
                                  If None, will use model_name (copy of Creator)
            device: Device to run the models on
            max_length: Maximum sequence length
            kl_weight: Weight of the KL divergence penalty
        """
        super().__init__()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.kl_weight = kl_weight
        self.max_length = max_length
        
        # Load Creator tokenizer and model
        logger.info(f"Initializing Creator model ({model_name}) on {self.device}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            logger.info("Setting pad_token to eos_token for Creator")
        
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.to(self.device)
        
        # Load or initialize reference model
        ref_model_name = reference_model_name or model_name
        logger.info(f"Initializing reference model ({ref_model_name}) on {self.device}")
        self.reference_model = AutoModelForCausalLM.from_pretrained(ref_model_name)
        self.reference_model.to(self.device)
        
        # Freeze the reference model
        for param in self.reference_model.parameters():
            param.requires_grad = False
        
        logger.info(f"Initialized KLRegularizedCreator with kl_weight={kl_weight}")
    
    def calculate_kl_divergence(
        self,
        creator_logits: torch.Tensor,
        reference_logits: torch.Tensor,
        temperature: float = 1.0
    ) -> torch.Tensor:
        """
        Calculate KL divergence between Creator and reference model distributions.
        
        Args:
            creator_logits: Logits from Creator model [batch_size, seq_len, vocab_size]
            reference_logits: Logits from reference model [batch_size, seq_len, vocab_size]
            temperature: Temperature for softening the distributions
            
        Returns:
            KL divergence tensor of shape [batch_size, seq_len]
        """
        # Apply temperature scaling
        creator_logits = creator_logits / temperature
        reference_logits = reference_logits / temperature
        
        # Convert to probabilities
        creator_probs = F.softmax(creator_logits, dim=-1)
        reference_probs = F.softmax(reference_logits, dim=-1)
        
        # Calculate KL divergence: sum(p_ref * log(p_ref / p_creator))
        # Using a small epsilon to avoid division by zero or log of zero
        eps = 1e-8
        kl_div = reference_probs * (torch.log(reference_probs + eps) - torch.log(creator_probs + eps))
        
        # Sum over vocabulary dimension
        kl_div = torch.sum(kl_div, dim=-1)
        
        return kl_div
    
    def generate_with_kl(
        self,
        prompts: Union[str, List[str]],
        max_new_tokens: int = 32,
        temperature: float = 1.0
    ) -> Tuple[List[str], torch.Tensor, torch.Tensor]:
        """
        Generate text and compute KL divergence from reference model.
        
        Args:
            prompts: Input prompts
            max_new_tokens: Maximum number of new tokens to generate
            temperature: Sampling temperature
            
        Returns:
            Tuple of (generated_texts, token_log_probs, kl_divergences)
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
        
        # Storage for token probabilities, KL divergences, and full sequence
        token_log_probs = []
        kl_divergences = []
        current_ids = input_ids
        current_mask = attention_mask
        
        # Generate tokens one by one
        for _ in range(max_new_tokens):
            # Forward pass through Creator model
            creator_outputs = self.model(
                input_ids=current_ids,
                attention_mask=current_mask
            )
            
            # Forward pass through reference model (no gradient tracking needed)
            with torch.no_grad():
                reference_outputs = self.reference_model(
                    input_ids=current_ids,
                    attention_mask=current_mask
                )
            
            # Get logits for the last token
            creator_logits = creator_outputs.logits[:, -1, :]
            reference_logits = reference_outputs.logits[:, -1, :]
            
            # Calculate KL divergence between Creator and reference model
            kl_div = self.calculate_kl_divergence(
                creator_logits.unsqueeze(1),  # Add seq_len dimension
                reference_logits.unsqueeze(1),  # Add seq_len dimension
                temperature=temperature
            )
            kl_divergences.append(kl_div)
            
            # Sample from Creator distribution
            probs = F.softmax(creator_logits / temperature, dim=-1)
            next_token_id = torch.multinomial(probs, num_samples=1)
            
            # Calculate log probability of sampled token (keep the gradient graph)
            log_probs = F.log_softmax(creator_logits / temperature, dim=-1)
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
        
        # Convert token log probs and KL divergences to tensors [batch_size, seq_len]
        token_log_probs = torch.cat(token_log_probs, dim=1)
        kl_divergences = torch.cat(kl_divergences, dim=1)
        
        # Decode the complete sequences
        generated_texts = self.tokenizer.batch_decode(current_ids, skip_special_tokens=True)
        
        return generated_texts, token_log_probs, kl_divergences
    
    def generate(
        self,
        prompts: Union[str, List[str]],
        max_new_tokens: int = 32,
        temperature: float = 1.0,
        do_sample: bool = True
    ) -> List[str]:
        """Standard text generation without KL tracking."""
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
    
    def calculate_loss_with_kl(
        self,
        token_log_probs: torch.Tensor,
        rewards: torch.Tensor,
        kl_divergences: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """
        Calculate the total loss with KL regularization.
        
        Args:
            token_log_probs: Log probabilities of selected tokens [batch_size, seq_len]
            rewards: Rewards from Judge [batch_size]
            kl_divergences: KL divergence values [batch_size, seq_len]
            
        Returns:
            Dictionary with different loss components and the total loss
        """
        # Standard REINFORCE loss: -log_prob * reward
        reinforce_loss = -torch.mean(token_log_probs * rewards.unsqueeze(1))
        
        # KL divergence penalty
        kl_penalty = torch.mean(kl_divergences)
        
        # Total loss: REINFORCE loss + KL penalty
        total_loss = reinforce_loss + self.kl_weight * kl_penalty
        
        return {
            "reinforce_loss": reinforce_loss,
            "kl_penalty": kl_penalty,
            "total_loss": total_loss
        }

def train_with_kl_regularization(
    creator: KLRegularizedCreator,
    judge_model,
    prompts: List[str],
    optimizer: torch.optim.Optimizer,
    kl_weight: Optional[float] = None,
    reward_floor: float = 0.01,
    use_log_rewards: bool = True
) -> Dict[str, float]:
    """
    Train the Creator model with KL regularization for one step.
    
    Args:
        creator: KLRegularizedCreator model
        judge_model: Judge model with a score() method
        prompts: List of prompts to generate from
        optimizer: Optimizer for the Creator
        kl_weight: Weight of KL penalty (overrides creator's weight if provided)
        reward_floor: Minimum reward to prevent gradient death
        use_log_rewards: Use log transformation for better gradient flow
        
    Returns:
        Dictionary with training metrics
    """
    # Set KL weight if provided
    if kl_weight is not None:
        original_kl_weight = creator.kl_weight
        creator.kl_weight = kl_weight
    
    creator.model.train()
    optimizer.zero_grad()
    
    # Generate text with KL tracking
    generated_texts, token_log_probs, kl_divergences = creator.generate_with_kl(
        prompts=prompts,
        max_new_tokens=32,
        temperature=0.8
    )
    
    # Get rewards from Judge
    with torch.no_grad():
        raw_rewards = judge_model.score(generated_texts)
    
    # Apply reward shaping to prevent gradient death when judge is very accurate
    rewards = torch.clamp(raw_rewards, min=reward_floor)
    if use_log_rewards:
        # Log transform: provides stronger gradients for small rewards
        # Shift so that reward=0.5 maps to 0
        rewards = torch.log(rewards + 1e-8) - torch.log(torch.tensor(0.5, device=rewards.device))
    
    # Calculate loss with KL regularization
    losses = creator.calculate_loss_with_kl(
        token_log_probs=token_log_probs,
        rewards=rewards,
        kl_divergences=kl_divergences
    )
    
    # Backprop and update Creator
    losses["total_loss"].backward()
    
    # Gradient clipping
    torch.nn.utils.clip_grad_norm_(creator.model.parameters(), max_norm=1.0)
    
    # Update parameters
    optimizer.step()
    
    # Reset KL weight if it was temporarily changed
    if kl_weight is not None:
        creator.kl_weight = original_kl_weight
    
    # Return metrics (use raw_rewards for interpretability)
    return {
        "creator_rewards": raw_rewards.mean().item(),
        "reinforce_loss": losses["reinforce_loss"].item(),
        "kl_penalty": losses["kl_penalty"].item(),
        "total_loss": losses["total_loss"].item(),
    }

if __name__ == "__main__":
    # This script is intended to be imported and used as part of the training pipeline
    # But we provide a simple test case here
    
    import argparse
    import torch.optim as optim
    from training.small_scale_training import SmallJudge
    
    parser = argparse.ArgumentParser(description="Test KL regularization")
    parser.add_argument("--creator", type=str, default="facebook/opt-125m", help="Creator model")
    parser.add_argument("--reference", type=str, default=None, help="Reference model (default: same as Creator)")
    parser.add_argument("--judge", type=str, default="facebook/opt-125m", help="Judge model")
    parser.add_argument("--kl_weight", type=float, default=0.01, help="KL divergence weight")
    
    args = parser.parse_args()
    
    # Initialize models
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    creator = KLRegularizedCreator(
        model_name=args.creator,
        reference_model_name=args.reference,
        device=device,
        kl_weight=args.kl_weight
    )
    judge = SmallJudge(args.judge, device)
    
    # Initialize optimizer
    optimizer = optim.AdamW(creator.model.parameters(), lr=2e-5)
    
    # Test one training step
    prompts = ["Write a sentence: "] * 4
    metrics = train_with_kl_regularization(
        creator=creator,
        judge_model=judge,
        prompts=prompts,
        optimizer=optimizer
    )
    
    print(f"Training step completed with metrics: {metrics}") 