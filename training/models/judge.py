#!/usr/bin/env python3
"""
GALM Judge Model

This module implements the Judge model for the GALM project.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional, Union
from transformers import AutoModelForSequenceClassification, AutoTokenizer, PhiForSequenceClassification
from tqdm import tqdm
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class JudgeModel(nn.Module):
    """
    Judge model wrapper for the GALM project.
    
    This class wraps a transformer model fine-tuned for distinguishing
    between real and AI-generated text.
    """
    
    def __init__(
        self,
        model_path: str,
        tokenizer_path: Optional[str] = None,
        device: Optional[str] = None,
        max_length: int = 512,
    ):
        """
        Initialize the Judge model.
        
        Args:
            model_path: Path to the model directory
            tokenizer_path: Path to the tokenizer directory (if different from model_path)
            device: Device to load the model on ('cpu', 'cuda', or None for auto)
            max_length: Maximum sequence length for inputs
        """
        super().__init__()
        
        # Set device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        logger.info(f"Loading Judge model from {model_path}")
        logger.info(f"Using device: {self.device}")
        
        # Load tokenizer
        tokenizer_path = tokenizer_path or model_path
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        
        # Set pad token to eos token if not exists
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            logger.info("Setting pad_token to eos_token")
        
        # Check for phi model
        if os.path.exists(os.path.join(model_path, "config", "config.json")):
            config_path = os.path.join(model_path, "config")
            try:
                import json
                with open(os.path.join(config_path, "config.json"), 'r') as f:
                    config = json.load(f)
                model_type = config.get("model_type", "")
                
                if model_type == "phi":
                    logger.info("Detected phi model, loading PhiForSequenceClassification")
                    from transformers import PhiConfig
                    phi_config = PhiConfig.from_pretrained(config_path)
                    phi_config.num_labels = 2  # Binary classification
                    self.model = PhiForSequenceClassification(phi_config)
                else:
                    self.model = AutoModelForSequenceClassification.from_pretrained(
                        model_path,
                        num_labels=2,  # Binary classification: real (1) vs. generated (0)
                        torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
                        device_map="auto" if self.device.type == "cuda" else None,
                    )
            except Exception as e:
                logger.warning(f"Error detecting model type, falling back to AutoModel: {str(e)}")
                self.model = AutoModelForSequenceClassification.from_pretrained(
                    model_path,
                    num_labels=2,  # Binary classification: real (1) vs. generated (0)
                    torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
                    device_map="auto" if self.device.type == "cuda" else None,
                )
        else:
            # Load model (for binary classification)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                model_path,
                num_labels=2,  # Binary classification: real (1) vs. generated (0)
                torch_dtype=torch.float16 if self.device.type == "cuda" else torch.float32,
                device_map="auto" if self.device.type == "cuda" else None,
            )
        
        # Move model to device if not using device_map="auto"
        if self.device.type != "cuda" or self.model.config.device_map is None:
            self.model = self.model.to(self.device)
            
        # Set parameters
        self.max_length = max_length
        
        logger.info(f"Judge model loaded: {self.model.config.model_type}")
    
    def score(
        self,
        texts: Union[str, List[str]],
        normalize: bool = True,
        batch_size: int = 8,
    ) -> List[float]:
        """
        Score text(s) on how likely they are to be real (human-written).
        
        Args:
            texts: Text or list of texts to score
            normalize: Whether to normalize scores to [0, 1] range
            batch_size: Batch size for processing
            
        Returns:
            List of scores (higher = more likely to be real)
        """
        # Handle single text
        if isinstance(texts, str):
            texts = [texts]
        
        # Set model to evaluation mode
        self.model.eval()
        
        all_scores = []
        
        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            
            # Tokenize
            inputs = self.tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length
            ).to(self.device)
            
            # Get predictions
            with torch.no_grad():
                outputs = self.model(**inputs)
                logits = outputs.logits
                
                if normalize:
                    # Apply softmax to get probabilities
                    probs = F.softmax(logits, dim=-1)
                    # Use probability of "real" class (index 1)
                    scores = probs[:, 1].cpu().numpy().tolist()
                else:
                    # Use raw logit difference (higher = more real)
                    scores = (logits[:, 1] - logits[:, 0]).cpu().numpy().tolist()
            
            all_scores.extend(scores)
        
        return all_scores
    
    def train_step(
        self,
        real_texts: List[str],
        generated_texts: List[str],
        learning_rate: float = 2e-5,
        batch_size: int = 8,
    ) -> float:
        """
        Perform a training step on the Judge model.
        
        Args:
            real_texts: List of real (human-written) texts
            generated_texts: List of AI-generated texts
            learning_rate: Learning rate for the update
            batch_size: Batch size for training
            
        Returns:
            Average loss for this batch
        """
        # Set model to training mode
        self.model.train()
        
        # Combine texts and create labels
        all_texts = real_texts + generated_texts
        all_labels = [1] * len(real_texts) + [0] * len(generated_texts)
        
        # Shuffle the data
        indices = np.random.permutation(len(all_texts))
        all_texts = [all_texts[i] for i in indices]
        all_labels = [all_labels[i] for i in indices]
        
        total_loss = 0.0
        num_batches = 0
        
        # Process in batches
        for i in range(0, len(all_texts), batch_size):
            batch_texts = all_texts[i:i+batch_size]
            batch_labels = all_labels[i:i+batch_size]
            
            # Tokenize
            inputs = self.tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length
            ).to(self.device)
            
            # Create label tensor
            labels = torch.tensor(batch_labels, dtype=torch.long).to(self.device)
            
            # Zero gradients
            self.model.zero_grad()
            
            # Forward pass
            outputs = self.model(**inputs, labels=labels)
            loss = outputs.loss
            
            # Backward pass
            loss.backward()
            
            # Clip gradients
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            
            # Update parameters
            with torch.no_grad():
                for param in self.model.parameters():
                    if param.grad is not None:
                        param -= learning_rate * param.grad
            
            total_loss += loss.item()
            num_batches += 1
        
        # Calculate average loss
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        
        logger.info(f"Judge training step - Avg Loss: {avg_loss:.4f}")
        return avg_loss
    
    def evaluate(
        self,
        real_texts: List[str],
        generated_texts: List[str],
        batch_size: int = 8,
    ) -> Dict[str, float]:
        """
        Evaluate the Judge model on real and generated texts.
        
        Args:
            real_texts: List of real (human-written) texts
            generated_texts: List of AI-generated texts
            batch_size: Batch size for evaluation
            
        Returns:
            Dictionary with evaluation metrics
        """
        # Set model to evaluation mode
        self.model.eval()
        
        # Score all texts
        real_scores = self.score(real_texts, batch_size=batch_size)
        generated_scores = self.score(generated_texts, batch_size=batch_size)
        
        # Calculate metrics
        real_avg = np.mean(real_scores)
        generated_avg = np.mean(generated_scores)
        
        # Calculate accuracy
        correct_real = sum(1 for s in real_scores if s >= 0.5)
        correct_generated = sum(1 for s in generated_scores if s < 0.5)
        total = len(real_scores) + len(generated_scores)
        accuracy = (correct_real + correct_generated) / total if total > 0 else 0.0
        
        # Calculate discrimination gap
        gap = real_avg - generated_avg
        
        # Create metrics dictionary
        metrics = {
            "real_score_avg": float(real_avg),
            "generated_score_avg": float(generated_avg), 
            "discrimination_gap": float(gap),
            "accuracy": accuracy,
            "real_accuracy": correct_real / len(real_scores) if len(real_scores) > 0 else 0.0,
            "generated_accuracy": correct_generated / len(generated_scores) if len(generated_scores) > 0 else 0.0
        }
        
        logger.info(f"Evaluation - Accuracy: {accuracy:.4f}, Gap: {gap:.4f}")
        return metrics
    
    def save(self, output_dir: str) -> None:
        """
        Save model and tokenizer to directory.
        
        Args:
            output_dir: Directory to save the model to
        """
        os.makedirs(output_dir, exist_ok=True)
        
        model_path = os.path.join(output_dir, "model")
        tokenizer_path = os.path.join(output_dir, "tokenizer")
        
        logger.info(f"Saving Judge model to {model_path}")
        self.model.save_pretrained(model_path)
        
        logger.info(f"Saving tokenizer to {tokenizer_path}")
        self.tokenizer.save_pretrained(tokenizer_path)
    
    def to(self, device: Union[str, torch.device]) -> "JudgeModel":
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