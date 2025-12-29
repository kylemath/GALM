#!/usr/bin/env python3
"""
Mutual Novelty Training - Two Know-It-Alls

Instead of adversarial training (fool a discriminator), this implements
a cooperative-competitive game where two models take turns:
1. Generate something novel
2. Evaluate if they "knew that already"

The reward is SURPRISE (novelty to the other model), not deception.

This should avoid mode collapse while encouraging diversity.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict, Tuple
import logging

from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MutualNoveltyTrainer:
    """
    Two models play a knowledge game:
    - Model A generates text
    - Model B evaluates: "Is this surprising/novel to me?"
    - High surprise = high reward for A
    - B learns from A's generation
    - Then swap roles
    
    Both models diverge and explore different areas of the generation space.
    """
    
    def __init__(
        self,
        base_model_name: str = "facebook/opt-125m",
        device: str = "mps",
        learning_rate: float = 1e-5,
        temperature: float = 1.0,
        repetition_penalty: float = 1.2,
        no_repeat_ngram_size: int = 3
    ):
        """Initialize two models from the same base."""
        self.device = device
        self.temperature = temperature
        self.repetition_penalty = repetition_penalty
        self.no_repeat_ngram_size = no_repeat_ngram_size
        
        logger.info(f"Initializing Model A from {base_model_name}")
        self.model_a = AutoModelForCausalLM.from_pretrained(base_model_name)
        self.model_a.to(device)
        
        logger.info(f"Initializing Model B from {base_model_name}")
        self.model_b = AutoModelForCausalLM.from_pretrained(base_model_name)
        self.model_b.to(device)
        
        logger.info("Loading tokenizer")
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Separate optimizers
        self.optimizer_a = torch.optim.AdamW(self.model_a.parameters(), lr=learning_rate)
        self.optimizer_b = torch.optim.AdamW(self.model_b.parameters(), lr=learning_rate)
        
        logger.info("Mutual Novelty Trainer initialized")
    
    def calculate_surprise(
        self,
        text: str,
        evaluator_model: nn.Module,
        higher_is_more_novel: bool = True
    ) -> float:
        """
        Calculate how surprising/novel a text is to the evaluator model.
        
        Surprise = negative log-likelihood (perplexity-based)
        Higher surprise = more novel/unexpected
        
        Args:
            text: Generated text to evaluate
            evaluator_model: Model that judges novelty
            higher_is_more_novel: If True, higher scores mean more novel
            
        Returns:
            Surprise score (0-1 range, higher = more novel)
        """
        evaluator_model.eval()
        
        # Tokenize
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = evaluator_model(**inputs, labels=inputs["input_ids"])
            loss = outputs.loss.item()  # Cross-entropy loss = negative log-likelihood
        
        # Convert loss to surprise score
        # Higher loss = more surprising (less probable under this model)
        surprise = loss / 10.0  # Normalize roughly to 0-1 range
        surprise = min(1.0, max(0.0, surprise))  # Clip
        
        return surprise
    
    def generate_text(
        self,
        model: nn.Module,
        prompt: str,
        max_new_tokens: int = 20,
        min_length: int = 5
    ) -> str:
        """
        Generate text from a model.
        
        Args:
            model: Generator model
            prompt: Text prompt
            max_new_tokens: Maximum tokens to generate
            min_length: Minimum length to avoid empty generations
            
        Returns:
            Generated text (prompt + generation)
        """
        model.eval()
        
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=64)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                min_length=inputs["input_ids"].shape[1] + min_length,  # Ensure minimum output
                temperature=self.temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.pad_token_id,
                repetition_penalty=self.repetition_penalty,
                no_repeat_ngram_size=self.no_repeat_ngram_size,
            )
        
        text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return text
    
    def train_step(
        self,
        prompts: List[str],
        batch_size: int = 4,
        prompt_split_ratio: float = 0.5
    ) -> Dict[str, float]:
        """
        One training step of the mutual novelty game.
        
        Round 1: A generates, B evaluates, A gets reward
        Round 2: B generates, A evaluates, B gets reward
        
        Args:
            prompts: List of prompts to generate from
            batch_size: Number of examples per round
            prompt_split_ratio: Ratio to split prompts (A gets first half, B gets second half)
            
        Returns:
            Dict with metrics
        """
        import random
        
        metrics = {
            "a_surprise": 0.0,
            "b_surprise": 0.0,
            "a_reward": 0.0,
            "b_reward": 0.0
        }
        
        # Split prompts to encourage divergence!
        split_idx = int(len(prompts) * prompt_split_ratio)
        prompts_a = prompts[:split_idx]
        prompts_b = prompts[split_idx:]
        
        # Sample prompts for Model A
        batch_prompts = random.sample(prompts_a, min(batch_size, len(prompts_a)))
        
        # ===== ROUND 1: A generates, B evaluates, A SELF-evaluates =====
        a_generations = []
        a_surprises = []
        
        for prompt in batch_prompts:
            # A generates
            text_a = self.generate_text(self.model_a, prompt)
            a_generations.append(text_a)
            
            # B evaluates surprise (novelty to other)
            surprise_to_b = self.calculate_surprise(text_a, self.model_b)
            
            # A SELF-evaluates surprise (novelty to self - penalizes repetition!)
            surprise_to_self = self.calculate_surprise(text_a, self.model_a)
            
            # Combined: Novel to other AND novel to self
            # High self-surprise = unexpected by own model = creative/non-repetitive
            combined_surprise = (surprise_to_b + surprise_to_self) / 2
            a_surprises.append(combined_surprise)
        
        avg_a_surprise = sum(a_surprises) / len(a_surprises)
        metrics["a_surprise"] = avg_a_surprise
        
        # Update A based on surprise (REINFORCE-style)
        # High surprise = high reward = reinforce this generation
        self.model_a.train()
        for text, surprise in zip(a_generations, a_surprises):
            inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            outputs = self.model_a(**inputs, labels=inputs["input_ids"])
            loss = outputs.loss
            
            # Weight loss by negative surprise (high surprise = low loss = good)
            weighted_loss = loss * (1.0 - surprise)
            
            self.optimizer_a.zero_grad()
            weighted_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model_a.parameters(), max_norm=1.0)
            self.optimizer_a.step()
            
            metrics["a_reward"] += surprise
        
        metrics["a_reward"] /= len(a_generations)
        
        # B does NOT learn from A's generations
        # (only evaluates them for A's reward)
        # This prevents convergence!
        
        # ===== ROUND 2: B generates, A evaluates, B SELF-evaluates =====
        b_generations = []
        b_surprises = []
        
        # Use Model B's prompts (different from A's!)
        batch_prompts_2 = random.sample(prompts_b, min(batch_size, len(prompts_b)))
        
        for prompt in batch_prompts_2:
            # B generates
            text_b = self.generate_text(self.model_b, prompt)
            b_generations.append(text_b)
            
            # A evaluates surprise (novelty to other)
            surprise_to_a = self.calculate_surprise(text_b, self.model_a)
            
            # B SELF-evaluates surprise (novelty to self - penalizes repetition!)
            surprise_to_self = self.calculate_surprise(text_b, self.model_b)
            
            # Combined: Novel to other AND novel to self
            combined_surprise = (surprise_to_a + surprise_to_self) / 2
            b_surprises.append(combined_surprise)
        
        avg_b_surprise = sum(b_surprises) / len(b_surprises)
        metrics["b_surprise"] = avg_b_surprise
        
        # Update B based on surprise
        self.model_b.train()
        for text, surprise in zip(b_generations, b_surprises):
            inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=128)
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            outputs = self.model_b(**inputs, labels=inputs["input_ids"])
            loss = outputs.loss
            
            weighted_loss = loss * (1.0 - surprise)
            
            self.optimizer_b.zero_grad()
            weighted_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model_b.parameters(), max_norm=1.0)
            self.optimizer_b.step()
            
            metrics["b_reward"] += surprise
        
        metrics["b_reward"] /= len(b_generations)
        
        # A does NOT learn from B's generations
        # (only evaluates them for B's reward)
        # This prevents convergence!
        
        return metrics
    
    def save_models(self, output_dir_a: str, output_dir_b: str):
        """Save both models."""
        import os
        
        os.makedirs(output_dir_a, exist_ok=True)
        os.makedirs(output_dir_b, exist_ok=True)
        
        self.model_a.save_pretrained(output_dir_a)
        self.tokenizer.save_pretrained(output_dir_a)
        
        self.model_b.save_pretrained(output_dir_b)
        self.tokenizer.save_pretrained(output_dir_b)
        
        logger.info(f"Saved Model A to {output_dir_a}")
        logger.info(f"Saved Model B to {output_dir_b}")

