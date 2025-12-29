#!/usr/bin/env python3
"""
GALM Test Dataset

This script creates a small test dataset for quick experiments.
"""

import os
import json
import torch
import logging
import random
import numpy as np
from pathlib import Path
from typing import List, Dict

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Sample sentences for testing
SAMPLE_SENTENCES = [
    "The quick brown fox jumps over the lazy dog.",
    "To be or not to be, that is the question.",
    "All that glitters is not gold.",
    "The early bird catches the worm.",
    "A picture is worth a thousand words.",
    "You can't teach an old dog new tricks.",
    "Actions speak louder than words.",
    "Curiosity killed the cat.",
    "Hope for the best, prepare for the worst.",
    "Better late than never.",
    "Two wrongs don't make a right.",
    "The pen is mightier than the sword.",
    "When in Rome, do as the Romans do.",
    "The squeaky wheel gets the grease.",
    "Don't count your chickens before they hatch.",
    "Honesty is the best policy.",
    "Practice makes perfect.",
    "All good things must come to an end.",
    "Where there's a will, there's a way.",
    "Knowledge is power.",
    "The grass is always greener on the other side.",
    "You can't judge a book by its cover.",
    "Rome wasn't built in a day.",
    "Time heals all wounds.",
    "Don't put all your eggs in one basket.",
    "A journey of a thousand miles begins with a single step.",
    "Beauty is in the eye of the beholder.",
    "Necessity is the mother of invention.",
    "A stitch in time saves nine.",
    "Fortune favors the bold.",
]

# More complex sentences
COMPLEX_SENTENCES = [
    "Artificial intelligence has made tremendous progress in recent years, with large language models demonstrating impressive capabilities in understanding and generating human language.",
    "The concept of generative adversarial networks involves two neural networks competing with each other, where one generates content and the other evaluates its authenticity.",
    "Climate change poses significant challenges to global ecosystems, with rising temperatures, extreme weather events, and shifting precipitation patterns affecting biodiversity worldwide.",
    "The human brain contains approximately 86 billion neurons, forming a complex network that enables consciousness, memory, learning, and other cognitive functions.",
    "Quantum computing leverages the principles of quantum mechanics to process information in ways that classical computers cannot, potentially revolutionizing fields like cryptography and drug discovery.",
    "The development of renewable energy sources such as solar, wind, and hydroelectric power is crucial for reducing greenhouse gas emissions and combating climate change.",
    "Advancements in genetic engineering have raised both exciting possibilities for treating diseases and ethical concerns about the potential consequences of modifying the human genome.",
    "The Internet of Things refers to the growing network of connected devices that collect and share data, from smart home appliances to industrial sensors and autonomous vehicles.",
    "The global supply chain disruptions during the pandemic revealed vulnerabilities in just-in-time manufacturing and highlighted the need for more resilient distribution networks.",
    "Virtual reality and augmented reality technologies are transforming entertainment, education, healthcare, and other sectors by creating immersive and interactive experiences.",
]

def create_test_dataset(output_dir: str, tokenizer_path: str, max_length: int = 128):
    """
    Create a small test dataset for experiments.
    
    Args:
        output_dir: Directory to save the dataset
        tokenizer_path: Path to the tokenizer
        max_length: Maximum sequence length
    """
    from transformers import AutoTokenizer
    
    logger.info(f"Creating test dataset in {output_dir}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load tokenizer
    logger.info(f"Loading tokenizer from {tokenizer_path}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
    
    # Set pad token to eos token if not exists
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        logger.info("Setting pad_token to eos_token")
    
    # Combine sentences
    all_sentences = SAMPLE_SENTENCES + COMPLEX_SENTENCES
    
    # Create splits
    random.seed(42)
    random.shuffle(all_sentences)
    
    train_size = int(len(all_sentences) * 0.7)
    val_size = int(len(all_sentences) * 0.15)
    
    train_sentences = all_sentences[:train_size]
    val_sentences = all_sentences[train_size:train_size+val_size]
    test_sentences = all_sentences[train_size+val_size:]
    
    logger.info(f"Split sizes: Train={len(train_sentences)}, Val={len(val_sentences)}, Test={len(test_sentences)}")
    
    # Process each split
    for split, sentences in zip(["train", "val", "test"], [train_sentences, val_sentences, test_sentences]):
        # Tokenize sentences
        tokenized = tokenizer(
            sentences,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )
        
        # Save tensors
        tensors_path = os.path.join(output_dir, f"{split}_tensors.pt")
        torch_data = {
            "input_ids": tokenized["input_ids"],
            "attention_mask": tokenized["attention_mask"]
        }
        torch.save(torch_data, tensors_path)
        
        # Save raw texts
        texts_path = os.path.join(output_dir, f"{split}_texts.json")
        with open(texts_path, 'w', encoding='utf-8') as f:
            json.dump(sentences, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Created {split} dataset with {len(sentences)} examples")
    
    logger.info("Test dataset creation complete")

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Create a test dataset for GALM")
    parser.add_argument("--output_dir", type=str, default="data/processed/test_dataset", help="Output directory")
    parser.add_argument("--tokenizer", type=str, default="models/creator/tokenizer", help="Path to tokenizer")
    parser.add_argument("--max_length", type=int, default=128, help="Maximum sequence length")
    
    args = parser.parse_args()
    
    create_test_dataset(args.output_dir, args.tokenizer, args.max_length) 