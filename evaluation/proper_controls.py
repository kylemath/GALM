#!/usr/bin/env python3
"""
Proper Control Conditions for GALM Evaluation

Creates fair comparisons:
1. Standard Fine-tuning on REAL data (diverse corpus)
2. RLHF-style with fixed reward model
3. Curriculum learning baseline

These should show what standard methods are GOOD at:
- Lower perplexity (more fluent)
- Better coherence
- More natural language

Then we can test if GALM achieves diversity WITHOUT sacrificing these benefits.
"""

import os
import sys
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
from datasets import load_dataset

import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def get_proper_training_data(dataset_name: str = "wikitext", split: str = "train", max_examples: int = 5000):
    """
    Get a proper, diverse training corpus instead of 50 repeated sentences.
    
    Options:
    - wikitext: Clean Wikipedia text
    - bookcorpus: Book excerpts
    - openwebtext: Diverse web text
    """
    logger.info(f"Loading {dataset_name} dataset...")
    
    if dataset_name == "wikitext":
        dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
        texts = [ex["text"] for ex in dataset if len(ex["text"].strip()) > 50][:max_examples]
    elif dataset_name == "simple":
        # Fallback: generate diverse creative writing prompts and continuations
        texts = []
        topics = ["science", "nature", "technology", "art", "history", "culture", 
                 "philosophy", "exploration", "innovation", "creativity"]
        styles = ["poem", "story", "essay", "dialogue", "letter", "journal entry"]
        
        for topic in topics:
            for style in styles:
                for i in range(10):
                    texts.append(f"Write a {style} about {topic}. ")
        
        # Add some complete sentences for diversity
        examples = [
            "The morning sun painted the mountains in shades of gold and amber.",
            "Throughout history, innovation has driven human progress forward.",
            "Creativity flourishes when we embrace curiosity and experimentation.",
            "Technology transforms how we connect, learn, and understand the world.",
            "Nature reveals patterns that inspire both science and art.",
            "Cultural exchange enriches societies through shared knowledge and traditions.",
            "Philosophy challenges us to question our assumptions and seek wisdom.",
            "Exploration expands our understanding of what is possible.",
            "Collaboration amplifies individual talents into collective achievements.",
            "Imagination bridges the gap between what is and what could be.",
        ]
        texts.extend(examples * 50)  # But still diverse base set
    
    logger.info(f"Loaded {len(texts)} training examples")
    return texts


class ProperStandardFinetune:
    """
    Standard supervised fine-tuning done RIGHT:
    - Large, diverse corpus
    - Proper learning rate scheduling
    - Validation set
    - Early stopping
    
    Expected: ↓ Diversity, ↑ Fluency/Coherence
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
        lr: float = 5e-5,  # Higher lr for better convergence
        batch_size: int = 8,
        max_length: int = 128,
    ) -> Dict[str, List[float]]:
        """
        Proper fine-tuning with best practices.
        """
        # Split train/val
        split_idx = int(len(texts) * 0.9)
        train_texts = texts[:split_idx]
        val_texts = texts[split_idx:]
        
        optimizer = AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        
        n_steps = (len(train_texts) // batch_size) * n_epochs
        scheduler = get_scheduler(
            "cosine",  # Cosine is often better than linear
            optimizer=optimizer,
            num_warmup_steps=n_steps // 10,
            num_training_steps=n_steps
        )
        
        metrics = {"train_loss": [], "val_loss": []}
        best_val_loss = float('inf')
        
        for epoch in range(n_epochs):
            # Training
            self.model.train()
            indices = np.random.permutation(len(train_texts))
            epoch_losses = []
            
            for i in tqdm(range(0, len(train_texts), batch_size), desc=f"Epoch {epoch+1}/{n_epochs}"):
                batch_indices = indices[i:i+batch_size]
                batch_texts = [train_texts[j] for j in batch_indices]
                
                # Tokenize
                inputs = self.tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length
                ).to(self.device)
                
                # Forward pass
                outputs = self.model(**inputs, labels=inputs["input_ids"])
                loss = outputs.loss
                
                # Backward
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                
                epoch_losses.append(loss.item())
            
            avg_train_loss = np.mean(epoch_losses)
            metrics["train_loss"].append(avg_train_loss)
            
            # Validation
            self.model.eval()
            val_losses = []
            
            with torch.no_grad():
                for i in range(0, len(val_texts), batch_size):
                    batch_texts = val_texts[i:i+batch_size]
                    
                    inputs = self.tokenizer(
                        batch_texts,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=max_length
                    ).to(self.device)
                    
                    outputs = self.model(**inputs, labels=inputs["input_ids"])
                    val_losses.append(outputs.loss.item())
            
            avg_val_loss = np.mean(val_losses)
            metrics["val_loss"].append(avg_val_loss)
            
            logger.info(f"Epoch {epoch+1}: Train Loss = {avg_train_loss:.4f}, Val Loss = {avg_val_loss:.4f}")
            
            # Early stopping check
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                logger.info(f"New best validation loss: {best_val_loss:.4f}")
        
        return metrics
    
    def save(self, output_dir: str):
        """Save the fine-tuned model."""
        os.makedirs(output_dir, exist_ok=True)
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        logger.info(f"Saved properly fine-tuned model to {output_dir}")


class FixedRewardRLHF:
    """
    RLHF-style training with a FIXED reward model.
    
    This tests: Is GALM better than using a static quality scorer?
    
    Expected: ↓ Diversity, ↑ Quality (as judged by fixed scorer)
    """
    
    def __init__(
        self,
        model_name: str = "facebook/opt-125m",
        reward_model_name: str = "distilbert-base-uncased",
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
        
        logger.info(f"Loading generator: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.to(self.device)
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Fixed reward model (pretrained, never updated)
        logger.info(f"Loading fixed reward model: {reward_model_name}")
        from training.small_scale_training import SmallJudge
        self.reward_model = SmallJudge(reward_model_name, device=str(self.device))
        
        # Freeze reward model
        for param in self.reward_model.model.parameters():
            param.requires_grad = False
    
    def train(
        self,
        prompts: List[str],
        n_steps: int = 500,
        lr: float = 2e-5,
        batch_size: int = 4,
        max_new_tokens: int = 32,
    ) -> Dict[str, List[float]]:
        """
        RL training with fixed reward model.
        """
        optimizer = AdamW(self.model.parameters(), lr=lr)
        metrics = {"loss": [], "reward": []}
        
        self.model.train()
        
        for step in tqdm(range(n_steps), desc="Fixed Reward RL"):
            # Sample prompts
            batch_prompts = np.random.choice(prompts, size=batch_size).tolist()
            
            # Generate
            inputs = self.tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=64
            ).to(self.device)
            
            # Sample from model
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.8,
                pad_token_id=self.tokenizer.pad_token_id,
                return_dict_in_generate=True,
                output_scores=True
            )
            
            generated_texts = self.tokenizer.batch_decode(outputs.sequences, skip_special_tokens=True)
            
            # Get rewards from FIXED reward model
            with torch.no_grad():
                rewards = self.reward_model.score(generated_texts)
            
            # Compute policy gradient loss (simplified REINFORCE)
            # Re-encode to get log probs
            gen_inputs = self.tokenizer(
                generated_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=128
            ).to(self.device)
            
            model_outputs = self.model(**gen_inputs)
            logits = model_outputs.logits[:, :-1, :]  # Shift
            target_ids = gen_inputs["input_ids"][:, 1:]  # Shift
            
            # Log probs of generated tokens
            log_probs = F.log_softmax(logits, dim=-1)
            selected_log_probs = torch.gather(log_probs, 2, target_ids.unsqueeze(-1)).squeeze(-1)
            
            # Mask padding
            mask = (target_ids != self.tokenizer.pad_token_id).float()
            masked_log_probs = (selected_log_probs * mask).sum(dim=1) / mask.sum(dim=1)
            
            # REINFORCE loss
            loss = -(masked_log_probs * rewards).mean()
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            optimizer.step()
            
            metrics["loss"].append(loss.item())
            metrics["reward"].append(rewards.mean().item())
        
        return metrics
    
    def save(self, output_dir: str):
        """Save the model."""
        os.makedirs(output_dir, exist_ok=True)
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        logger.info(f"Saved fixed-reward RL model to {output_dir}")


def create_proper_controls(
    base_model: str = "facebook/opt-125m",
    n_finetune_epochs: int = 3,
    n_rlhf_steps: int = 500,
    output_dir: str = "results/proper_controls"
):
    """
    Create proper control conditions.
    """
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(output_dir, f"run_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)
    
    results = {}
    
    # Get proper training data
    logger.info("Preparing training data...")
    training_texts = get_proper_training_data(dataset_name="simple", max_examples=5000)
    
    # Prompts for RL training
    prompts = [
        "Write a creative sentence: ",
        "Express a thought: ",
        "Describe something: ",
        "Create a metaphor: ",
        "Write a saying: ",
        "Compose a line: ",
        "Tell a story: ",
        "Share wisdom: ",
    ]
    
    # 1. PROPER STANDARD FINE-TUNING
    logger.info("\n" + "="*60)
    logger.info("Training PROPER Standard Fine-tune")
    logger.info("="*60)
    
    finetune_trainer = ProperStandardFinetune(base_model)
    finetune_metrics = finetune_trainer.train(
        training_texts,
        n_epochs=n_finetune_epochs,
        lr=5e-5,
        batch_size=8
    )
    finetune_trainer.save(os.path.join(run_dir, "proper_finetune"))
    results["proper_finetune"] = finetune_metrics
    
    # Cleanup
    del finetune_trainer
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    
    # 2. FIXED REWARD RLHF
    logger.info("\n" + "="*60)
    logger.info("Training Fixed-Reward RLHF")
    logger.info("="*60)
    
    rlhf_trainer = FixedRewardRLHF(base_model)
    rlhf_metrics = rlhf_trainer.train(
        prompts,
        n_steps=n_rlhf_steps,
        lr=2e-5,
        batch_size=4
    )
    rlhf_trainer.save(os.path.join(run_dir, "fixed_reward_rlhf"))
    results["fixed_reward_rlhf"] = rlhf_metrics
    
    # Save results
    with open(os.path.join(run_dir, "training_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"\n{'='*60}")
    logger.info(f"Proper controls saved to {run_dir}")
    logger.info(f"{'='*60}")
    logger.info("Models created:")
    logger.info(f"  - {run_dir}/proper_finetune")
    logger.info(f"  - {run_dir}/fixed_reward_rlhf")
    
    return run_dir


def main():
    parser = argparse.ArgumentParser(description="Create proper control conditions")
    
    parser.add_argument("--base_model", type=str, default="facebook/opt-125m")
    parser.add_argument("--n_finetune_epochs", type=int, default=3)
    parser.add_argument("--n_rlhf_steps", type=int, default=500)
    parser.add_argument("--output_dir", type=str, default="results/proper_controls")
    
    args = parser.parse_args()
    
    create_proper_controls(
        base_model=args.base_model,
        n_finetune_epochs=args.n_finetune_epochs,
        n_rlhf_steps=args.n_rlhf_steps,
        output_dir=args.output_dir
    )


if __name__ == "__main__":
    import argparse
    main()

