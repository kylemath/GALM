#!/usr/bin/env python3
"""
GALM Creator Model

This module implements the Creator model for the GALM project.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Union
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessorList, LogitsProcessor, PhiForCausalLM
import numpy as np
from tqdm import tqdm
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CreatorModel(nn.Module):
    """
    Creator model wrapper for the GALM project.
    
    This class wraps a transformer language model and provides methods
    for text generation and reinforcement learning training.
    """
    
    def __init__(
        self,
        model_path: str,
        tokenizer_path: Optional[str] = None,
        device: Optional[str] = None,
        max_length: int = 512,
    ):
        """
        Initialize the Creator model.
        
        Args:
            model_path: Path to the model directory
            tokenizer_path: Path to the tokenizer directory (if different from model_path)
            device: Device to load the model on ('cpu', 'cuda', or None for auto)
            max_length: Maximum sequence length for generation
        """
        super().__init__()
        
        # Set device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        logger.info(f"Loading Creator model from {model_path}")
        logger.info(f"Using device: {self.device}")
        
        # Load tokenizer
        tokenizer_path = tokenizer_path or model_path
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        
        # Set pad token to eos token if not exists
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            logger.info("Setting pad_token to eos_token")
        
        # Load model using PhiForCausalLM if it's a phi model
        if os.path.exists(os.path.join(model_path, "config", "config.json")):
            config_path = os.path.join(model_path, "config")
            try:
                import json
                with open(os.path.join(config_path, "config.json"), 'r') as f:
                    config = json.load(f)
                model_type = config.get("model_type", "")
                
                if model_type == "phi":
                    logger.info("Detected phi model, loading PhiForCausalLM")
                    from transformers import PhiConfig, PhiForCausalLM
                    phi_config = PhiConfig.from_pretrained(config_path)
                    self.model = PhiForCausalLM(phi_config)
                else:
                    self.model = AutoModelForCausalLM.from_pretrained(
                        model_path,
                        torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
                        device_map="auto" if self.device.type == "cuda" else None,
                    )
            except Exception as e:
                logger.warning(f"Error detecting model type, falling back to AutoModel: {str(e)}")
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
                    device_map="auto" if self.device.type == "cuda" else None,
                )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_path,
                torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
                device_map="auto" if self.device.type == "cuda" else None,
            )
        
        # Move model to device if not using device_map="auto"
        if self.device.type != "cuda" or self.model.config.device_map is None:
            self.model = self.model.to(self.device)
        
        # Set generation parameters
        self.max_length = max_length
        
        logger.info(f"Creator model loaded: {self.model.config.model_type}")
    
    def generate(
        self,
        prompt: Union[str, List[str]],
        max_new_tokens: int = 128,
        temperature: float = 1.0,
        top_p: float = 0.95,
        top_k: int = 50,
        do_sample: bool = True,
        num_return_sequences: int = 1,
        **kwargs
    ) -> List[str]:
        """
        Generate text based on prompt(s).
        
        Args:
            prompt: Input prompt or list of prompts
            max_new_tokens: Maximum number of new tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            do_sample: Whether to use sampling (True) or greedy decoding (False)
            num_return_sequences: Number of sequences to return per prompt
            **kwargs: Additional kwargs for model.generate()
            
        Returns:
            List of generated text strings
        """
        # Handle single prompt
        if isinstance(prompt, str):
            prompt = [prompt]
        
        # Tokenize prompt
        inputs = self.tokenizer(
            prompt, 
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
                top_p=top_p,
                top_k=top_k,
                do_sample=do_sample,
                num_return_sequences=num_return_sequences,
                pad_token_id=self.tokenizer.pad_token_id,
                **kwargs
            )
        
        # Decode output tokens to text
        batch_size = len(prompt)
        flat_generated_texts = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
        
        # Handle multiple return sequences
        if num_return_sequences > 1:
            generated_texts = [
                flat_generated_texts[i:i+num_return_sequences]
                for i in range(0, len(flat_generated_texts), num_return_sequences)
            ]
            return generated_texts
        else:
            return flat_generated_texts
    
    def get_logits(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Get logits from the model for the given input.
        
        Args:
            input_ids: Input token ids of shape (batch_size, seq_len)
            attention_mask: Attention mask of same shape as input_ids
            
        Returns:
            Logits of shape (batch_size, seq_len, vocab_size)
        """
        with torch.no_grad():
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            
        return outputs.logits
    
    def save(self, output_dir: str) -> None:
        """
        Save model and tokenizer to directory.
        
        Args:
            output_dir: Directory to save the model to
        """
        os.makedirs(output_dir, exist_ok=True)
        
        model_path = os.path.join(output_dir, "model")
        tokenizer_path = os.path.join(output_dir, "tokenizer")
        
        logger.info(f"Saving Creator model to {model_path}")
        self.model.save_pretrained(model_path)
        
        logger.info(f"Saving tokenizer to {tokenizer_path}")
        self.tokenizer.save_pretrained(tokenizer_path)
    
    def to(self, device: Union[str, torch.device]) -> "CreatorModel":
        """
        Move model to the specified device.
        
        Args:
            device: Target device
            
        Returns:
            Self for method chaining
        """
        if isinstance(device, str):
            device = torch.device(device)
        
        self.device = device
        
        # Move model to device
        if self.model.config.device_map is None:
            self.model = self.model.to(device)
        
        return self
    
    def train_reinforce(
        self,
        reward_fn,
        prompt: Union[str, List[str]],
        num_samples: int = 4,
        max_new_tokens: int = 128,
        temperature: float = 1.0,
        baseline: Optional[float] = None,
        learning_rate: float = 1e-6,
        **generation_kwargs
    ) -> Tuple[List[str], List[float], float]:
        """
        Perform a REINFORCE update step.
        
        Args:
            reward_fn: Function that takes a batch of texts and returns rewards
            prompt: Input prompt or list of prompts
            num_samples: Number of samples to generate per prompt
            max_new_tokens: Maximum number of new tokens to generate
            temperature: Sampling temperature
            baseline: Optional baseline reward for variance reduction
            learning_rate: Learning rate for the update
            **generation_kwargs: Additional kwargs for model.generate()
            
        Returns:
            Tuple of (generated_texts, rewards, mean_reward)
        """
        # Handle single prompt
        if isinstance(prompt, str):
            prompt = [prompt] * num_samples  # Repeat the prompt
        else:
            # If list of prompts, repeat each prompt
            prompt = [p for p in prompt for _ in range(num_samples // len(prompt))]
        
        # Ensure model is in training mode
        self.model.train()
        
        # Tokenize prompt
        inputs = self.tokenizer(
            prompt, 
            return_tensors="pt", 
            padding=True, 
            truncation=True,
            max_length=self.max_length - max_new_tokens
        ).to(self.device)
        
        input_ids = inputs["input_ids"]
        attention_mask = inputs["attention_mask"]
        batch_size = input_ids.shape[0]
        
        # Store log probabilities and generated token IDs
        log_probs = []
        generated_ids = []
        
        # Initial input is the prompt
        curr_input_ids = input_ids
        curr_attention_mask = attention_mask
        
        # Enable gradient accumulation
        self.model.zero_grad()
        
        # Generate tokens one by one
        for _ in range(max_new_tokens):
            # Forward pass through the model
            outputs = self.model(
                input_ids=curr_input_ids,
                attention_mask=curr_attention_mask,
            )
            
            # Get logits for the last token
            logits = outputs.logits[:, -1, :]
            
            # Apply temperature
            logits = logits / temperature
            
            # Sample from the distribution
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Calculate log probability of the sampled token
            log_prob = F.log_softmax(logits, dim=-1).gather(1, next_token)
            log_probs.append(log_prob)
            
            # Append new token to the sequence
            generated_ids.append(next_token)
            
            # Update input for next step
            curr_input_ids = torch.cat([curr_input_ids, next_token], dim=1)
            
            # Update attention mask
            next_attention = torch.ones_like(next_token)
            curr_attention_mask = torch.cat([curr_attention_mask, next_attention], dim=1)
            
            # Check for EOS
            if (next_token == self.tokenizer.eos_token_id).all():
                break
        
        # Convert to single tensors
        log_probs = torch.cat(log_probs, dim=1)  # [batch_size, max_new_tokens]
        generated_ids = torch.cat(generated_ids, dim=1)  # [batch_size, max_new_tokens]
        
        # Combine prompt and generated IDs
        full_ids = torch.cat([input_ids, generated_ids], dim=1)
        
        # Decode to get the generated texts
        generated_texts = self.tokenizer.batch_decode(full_ids, skip_special_tokens=True)
        
        # Calculate rewards
        rewards = reward_fn(generated_texts)
        rewards = torch.tensor(rewards, dtype=torch.float, device=self.device).view(-1, 1)
        
        # Subtract baseline if provided
        if baseline is not None:
            advantages = rewards - baseline
        else:
            advantages = rewards
        
        # Calculate policy loss
        policy_loss = -(advantages * log_probs).mean()
        
        # Backpropagate
        policy_loss.backward()
        
        # Clip gradients
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        
        # Update parameters
        with torch.no_grad():
            for param in self.model.parameters():
                if param.grad is not None:
                    param -= learning_rate * param.grad
        
        # Reset gradients
        self.model.zero_grad()
        
        # Switch back to eval mode
        self.model.eval()
        
        return generated_texts, rewards.squeeze().tolist(), rewards.mean().item() 