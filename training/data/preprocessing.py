#!/usr/bin/env python3
"""
GALM Data Preprocessing

This script downloads, cleans, and preprocesses text datasets for the GALM project.
"""

import os
import argparse
import json
import re
import random
import logging
from typing import Dict, List, Tuple, Optional, Union
from pathlib import Path
import pandas as pd
import numpy as np
from tqdm import tqdm
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def download_dataset(
    dataset_name: str, 
    subset: Optional[str] = None,
    split: str = "train",
    cache_dir: Optional[str] = None
) -> Dataset:
    """
    Download a dataset from Hugging Face Datasets.
    
    Args:
        dataset_name: Name of the dataset on Hugging Face
        subset: Subset of the dataset (if applicable)
        split: Data split to download (train, validation, test)
        cache_dir: Directory to cache the dataset
        
    Returns:
        Dataset object
    """
    logger.info(f"Downloading dataset: {dataset_name}" + 
                (f" (subset: {subset})" if subset else ""))
    
    try:
        if subset:
            dataset = load_dataset(dataset_name, subset, split=split, cache_dir=cache_dir)
        else:
            dataset = load_dataset(dataset_name, split=split, cache_dir=cache_dir)
        
        logger.info(f"Dataset downloaded: {len(dataset)} examples")
        return dataset
    except Exception as e:
        logger.error(f"Error downloading dataset: {str(e)}")
        raise


def clean_text(text: str) -> str:
    """
    Clean and normalize text.
    
    Args:
        text: Input text
        
    Returns:
        Cleaned text
    """
    # Replace multiple spaces with single space
    text = re.sub(r'\s+', ' ', text)
    
    # Remove leading/trailing whitespace
    text = text.strip()
    
    # Normalize quotes
    text = text.replace(''', "'").replace(''', "'")
    text = text.replace('"', '"').replace('"', '"')
    
    # Remove HTML tags if any
    text = re.sub(r'<[^>]+>', '', text)
    
    return text


def segment_text(
    text: str, 
    max_length: int = 512, 
    overlap: int = 50
) -> List[str]:
    """
    Split long text into segments with overlap.
    
    Args:
        text: Input text
        max_length: Maximum length of each segment (in words)
        overlap: Number of words to overlap between segments
        
    Returns:
        List of text segments
    """
    if not text or len(text) == 0:
        return []
    
    # Split text into words
    words = text.split()
    
    # If text is shorter than max_length, return as is
    if len(words) <= max_length:
        return [text]
    
    segments = []
    start = 0
    
    while start < len(words):
        # Calculate end position for the current segment
        end = min(start + max_length, len(words))
        
        # Create segment
        segment = ' '.join(words[start:end])
        segments.append(segment)
        
        # Move to next segment with overlap
        start += max_length - overlap
    
    return segments


def process_dataset(
    dataset: Dataset,
    text_field: str,
    tokenizer: AutoTokenizer,
    max_length: int = 512,
    segment_long_texts: bool = True,
    clean_texts: bool = True
) -> Dict:
    """
    Process and tokenize a dataset.
    
    Args:
        dataset: Input dataset
        text_field: Field containing the text data
        tokenizer: Tokenizer to use
        max_length: Maximum sequence length
        segment_long_texts: Whether to segment long texts
        clean_texts: Whether to clean texts
        
    Returns:
        Dictionary with processed data
    """
    logger.info("Processing dataset...")
    
    processed_texts = []
    raw_texts = []
    
    # Process each example
    for example in tqdm(dataset, desc="Processing"):
        text = example[text_field]
        
        if not text or len(text.strip()) == 0:
            continue
        
        # Clean text if requested
        if clean_texts:
            text = clean_text(text)
        
        # Segment long texts if requested
        if segment_long_texts:
            segments = segment_text(
                text,
                max_length=max_length // 4,  # Approximate words to tokens
                overlap=max_length // 20
            )
        else:
            segments = [text]
        
        # Add segments to the list
        for segment in segments:
            if len(segment.strip()) > 0:
                raw_texts.append(segment)
    
    # Tokenize all texts
    logger.info(f"Tokenizing {len(raw_texts)} text segments...")
    
    tokenized = tokenizer(
        raw_texts,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt"
    )
    
    return {
        "input_ids": tokenized["input_ids"],
        "attention_mask": tokenized["attention_mask"],
        "raw_texts": raw_texts
    }


def split_dataset(
    data: Dict,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42
) -> Tuple[Dict, Dict, Dict]:
    """
    Split processed data into train, validation, and test sets.
    
    Args:
        data: Processed data dictionary
        train_ratio: Proportion for training
        val_ratio: Proportion for validation
        test_ratio: Proportion for testing
        seed: Random seed
        
    Returns:
        Tuple of (train_data, val_data, test_data)
    """
    # Check that ratios sum to 1
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-5, "Ratios must sum to 1"
    
    # Get total number of examples
    n_examples = len(data["raw_texts"])
    
    # Create indices and shuffle
    indices = list(range(n_examples))
    random.Random(seed).shuffle(indices)
    
    # Calculate split points
    train_end = int(n_examples * train_ratio)
    val_end = train_end + int(n_examples * val_ratio)
    
    # Split indices
    train_indices = indices[:train_end]
    val_indices = indices[train_end:val_end]
    test_indices = indices[val_end:]
    
    logger.info(f"Dataset split: {len(train_indices)} train, {len(val_indices)} val, {len(test_indices)} test")
    
    # Create data subsets
    def subset_data(data_dict, indices):
        return {
            "input_ids": data_dict["input_ids"][indices],
            "attention_mask": data_dict["attention_mask"][indices],
            "raw_texts": [data_dict["raw_texts"][i] for i in indices]
        }
    
    train_data = subset_data(data, train_indices)
    val_data = subset_data(data, val_indices)
    test_data = subset_data(data, test_indices)
    
    return train_data, val_data, test_data


def save_processed_data(
    data: Dict,
    output_dir: str,
    split: str
) -> None:
    """
    Save processed data to disk.
    
    Args:
        data: Processed data dictionary
        output_dir: Output directory
        split: Data split name (train, val, test)
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Define output paths
    tensors_path = os.path.join(output_dir, f"{split}_tensors.pt")
    texts_path = os.path.join(output_dir, f"{split}_texts.json")
    
    # Save tensors
    torch_data = {
        "input_ids": data["input_ids"],
        "attention_mask": data["attention_mask"]
    }
    
    import torch
    torch.save(torch_data, tensors_path)
    
    # Save raw texts
    with open(texts_path, 'w', encoding='utf-8') as f:
        json.dump(data["raw_texts"], f, ensure_ascii=False, indent=2)
    
    logger.info(f"Saved {split} data to {output_dir}")


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description="Preprocess data for GALM project")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset name on Hugging Face")
    parser.add_argument("--subset", type=str, default=None, help="Dataset subset")
    parser.add_argument("--text_field", type=str, default="text", help="Field containing text data")
    parser.add_argument("--tokenizer", type=str, required=True, help="Tokenizer to use")
    parser.add_argument("--output_dir", type=str, default="data/processed", help="Output directory")
    parser.add_argument("--max_length", type=int, default=512, help="Maximum sequence length")
    parser.add_argument("--no_segment", action="store_false", dest="segment", help="Don't segment long texts")
    parser.add_argument("--no_clean", action="store_false", dest="clean", help="Don't clean texts")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    args = parser.parse_args()
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    dataset_output_dir = os.path.join(args.output_dir, args.dataset.replace("/", "_"))
    os.makedirs(dataset_output_dir, exist_ok=True)
    
    # Load tokenizer
    logger.info(f"Loading tokenizer: {args.tokenizer}")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    
    # Download and process dataset
    try:
        dataset = download_dataset(args.dataset, args.subset)
        processed_data = process_dataset(
            dataset,
            args.text_field,
            tokenizer,
            max_length=args.max_length,
            segment_long_texts=args.segment,
            clean_texts=args.clean
        )
        
        # Split dataset
        train_data, val_data, test_data = split_dataset(processed_data, seed=args.seed)
        
        # Save processed data
        save_processed_data(train_data, dataset_output_dir, "train")
        save_processed_data(val_data, dataset_output_dir, "val")
        save_processed_data(test_data, dataset_output_dir, "test")
        
        logger.info("Data preprocessing complete!")
        
    except Exception as e:
        logger.error(f"Error processing dataset: {str(e)}")
        raise
    
    return 0


if __name__ == "__main__":
    exit(main()) 