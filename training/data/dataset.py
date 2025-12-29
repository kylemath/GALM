#!/usr/bin/env python3
"""
GALM Dataset Classes

This module provides PyTorch dataset classes for the GALM project.
"""

import os
import json
import logging
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Tuple, Optional, Union, Any

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class TextDataset(Dataset):
    """Dataset for text data used in GALM training."""
    
    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        max_length: Optional[int] = None,
    ):
        """
        Initialize the dataset.
        
        Args:
            data_dir: Directory containing processed data
            split: Data split to load (train, val, test)
            max_length: Maximum sequence length (will truncate if provided)
        """
        self.data_dir = data_dir
        self.split = split
        self.max_length = max_length
        
        # Load tensors
        tensors_path = os.path.join(data_dir, f"{split}_tensors.pt")
        self.tensors = torch.load(tensors_path)
        
        # Load raw texts
        texts_path = os.path.join(data_dir, f"{split}_texts.json")
        with open(texts_path, 'r', encoding='utf-8') as f:
            self.texts = json.load(f)
        
        logger.info(f"Loaded {split} dataset from {data_dir}: {len(self.texts)} examples")
        
        # Truncate if max_length is provided
        if max_length is not None and "input_ids" in self.tensors:
            # Truncate to max_length
            self.tensors["input_ids"] = self.tensors["input_ids"][:, :max_length]
            self.tensors["attention_mask"] = self.tensors["attention_mask"][:, :max_length]
            logger.info(f"Truncated sequences to max_length: {max_length}")
    
    def __len__(self) -> int:
        """Return the number of examples in the dataset."""
        return len(self.texts)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Get a dataset example.
        
        Args:
            idx: Example index
            
        Returns:
            Dictionary with tensors and text
        """
        return {
            "input_ids": self.tensors["input_ids"][idx],
            "attention_mask": self.tensors["attention_mask"][idx],
            "text": self.texts[idx]
        }


class JudgeDataset(Dataset):
    """Dataset for training the Judge model."""
    
    def __init__(
        self,
        real_data: TextDataset,
        fake_data: Optional[List[str]] = None,
        fake_tensors: Optional[Dict[str, torch.Tensor]] = None,
        tokenizer = None
    ):
        """
        Initialize the dataset with real and fake examples.
        
        Args:
            real_data: Dataset with real examples
            fake_data: List of fake text examples (optional)
            fake_tensors: Pre-tokenized fake examples (optional)
            tokenizer: Tokenizer to use if fake_data is provided
        """
        self.real_data = real_data
        
        # Set up fake data
        if fake_tensors is not None:
            self.fake_tensors = fake_tensors
            self.fake_texts = fake_data if fake_data else []
        elif fake_data and tokenizer:
            # Tokenize fake data
            logger.info(f"Tokenizing {len(fake_data)} fake examples")
            tokenized = tokenizer(
                fake_data,
                padding="max_length",
                truncation=True,
                max_length=real_data.tensors["input_ids"].shape[1],
                return_tensors="pt"
            )
            self.fake_tensors = {
                "input_ids": tokenized["input_ids"],
                "attention_mask": tokenized["attention_mask"]
            }
            self.fake_texts = fake_data
        else:
            # No fake data provided, use random fake examples
            logger.warning("No fake data provided, using random examples")
            self.fake_tensors = {
                "input_ids": torch.randint(
                    0, 1000, 
                    (len(real_data), real_data.tensors["input_ids"].shape[1])
                ),
                "attention_mask": torch.ones(
                    (len(real_data), real_data.tensors["input_ids"].shape[1])
                )
            }
            self.fake_texts = ["[random]"] * len(real_data)
        
        logger.info(f"Created Judge dataset with {len(real_data)} real and {len(self.fake_texts)} fake examples")
    
    def __len__(self) -> int:
        """Return the number of examples in the dataset."""
        return len(self.real_data) + len(self.fake_texts)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """
        Get a dataset example.
        
        Args:
            idx: Example index
            
        Returns:
            Dictionary with tensors, text, and label
        """
        n_real = len(self.real_data)
        
        if idx < n_real:
            # Real example
            real_item = self.real_data[idx]
            return {
                "input_ids": real_item["input_ids"],
                "attention_mask": real_item["attention_mask"],
                "text": real_item["text"],
                "label": 1  # Real label
            }
        else:
            # Fake example
            fake_idx = idx - n_real
            return {
                "input_ids": self.fake_tensors["input_ids"][fake_idx],
                "attention_mask": self.fake_tensors["attention_mask"][fake_idx],
                "text": self.fake_texts[fake_idx],
                "label": 0  # Fake label
            }


def create_dataloaders(
    data_dir: str,
    batch_size: int,
    num_workers: int = 4,
    max_length: Optional[int] = None,
    fake_data: Optional[List[str]] = None,
    tokenizer = None
) -> Dict[str, DataLoader]:
    """
    Create DataLoaders for GALM training.
    
    Args:
        data_dir: Directory containing processed data
        batch_size: Batch size for training
        num_workers: Number of workers for data loading
        max_length: Maximum sequence length
        fake_data: List of fake examples for Judge training
        tokenizer: Tokenizer to use if fake_data is provided
        
    Returns:
        Dictionary with DataLoaders for each split
    """
    # Load datasets
    train_dataset = TextDataset(data_dir, "train", max_length)
    val_dataset = TextDataset(data_dir, "val", max_length)
    test_dataset = TextDataset(data_dir, "test", max_length)
    
    # Create Judge datasets if fake_data is provided
    if fake_data or tokenizer:
        # Divide fake data across splits
        n_fake = len(fake_data) if fake_data else 0
        n_train = int(n_fake * 0.8)
        n_val = int(n_fake * 0.1)
        
        train_fake = fake_data[:n_train] if fake_data else None
        val_fake = fake_data[n_train:n_train+n_val] if fake_data else None
        test_fake = fake_data[n_train+n_val:] if fake_data else None
        
        # Create Judge datasets
        judge_train = JudgeDataset(train_dataset, train_fake, tokenizer=tokenizer)
        judge_val = JudgeDataset(val_dataset, val_fake, tokenizer=tokenizer)
        judge_test = JudgeDataset(test_dataset, test_fake, tokenizer=tokenizer)
    else:
        judge_train = None
        judge_val = None
        judge_test = None
    
    # Create DataLoaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    # Create Judge DataLoaders if available
    if judge_train:
        judge_train_loader = DataLoader(
            judge_train,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True
        )
        
        judge_val_loader = DataLoader(
            judge_val,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
        
        judge_test_loader = DataLoader(
            judge_test,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
    else:
        judge_train_loader = None
        judge_val_loader = None
        judge_test_loader = None
    
    # Return all loaders
    return {
        "creator": {
            "train": train_loader,
            "val": val_loader,
            "test": test_loader
        },
        "judge": {
            "train": judge_train_loader,
            "val": judge_val_loader,
            "test": judge_test_loader
        }
    } 