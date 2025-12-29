#!/usr/bin/env python3
"""
GALM Model Setup Script

This script downloads and configures the Creator and Judge models
for the GALM project.
"""

import os
import argparse
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from typing import Tuple, Optional


def setup_model(
    model_id: str,
    model_type: str,
    output_dir: str = "models",
    quantize: bool = True,
    force_download: bool = False,
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """
    Download and set up a model for the GALM project.
    
    Args:
        model_id: Hugging Face model ID (e.g., "microsoft/phi-3-mini-4k")
        model_type: 'creator' or 'judge'
        output_dir: Directory to save models
        quantize: Whether to apply 4-bit quantization
        force_download: Force re-download even if files exist
    
    Returns:
        tuple: (model, tokenizer)
    """
    target_dir = os.path.join(output_dir, model_type)
    os.makedirs(target_dir, exist_ok=True)
    
    # Check if model already exists
    config_path = os.path.join(target_dir, "config")
    tokenizer_path = os.path.join(target_dir, "tokenizer")
    
    if os.path.exists(config_path) and os.path.exists(tokenizer_path) and not force_download:
        print(f"{model_type.capitalize()} model already exists. Use --force to override.")
        try:
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
            
            # Determine if we need quantization
            if quantize and torch.cuda.is_available():
                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
            else:
                quantization_config = None
            
            model = AutoModelForCausalLM.from_pretrained(
                config_path,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                quantization_config=quantization_config,
                device_map="auto"
            )
            print(f"Loaded existing {model_type} model from {target_dir}")
            return model, tokenizer
        except Exception as e:
            print(f"Error loading existing model: {str(e)}")
            print("Will re-download the model")
    
    print(f"Setting up {model_type} model: {model_id}")
    
    # Set up quantization if requested
    if quantize and torch.cuda.is_available():
        print(f"Using 4-bit quantization for {model_type} model")
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    else:
        quantization_config = None
        if quantize and not torch.cuda.is_available():
            print("CUDA not available, skipping quantization")
    
    # Download tokenizer
    print(f"Downloading tokenizer for {model_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.save_pretrained(tokenizer_path)
    print(f"Tokenizer saved to {tokenizer_path}")
    
    # Download model with quantization
    print(f"Downloading model {model_id}")
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        quantization_config=quantization_config,
        device_map="auto",
    )
    
    # Save model configuration
    model.config.save_pretrained(config_path)
    print(f"Model configuration saved to {config_path}")
    
    # Save full model weights if not quantized and requested
    if not quantize:
        model_path = os.path.join(target_dir, "full_model")
        print(f"Saving full model weights to {model_path}")
        model.save_pretrained(model_path)
    
    print(f"{model_type.capitalize()} model setup complete.")
    return model, tokenizer


def main():
    """Main function to set up models from command line."""
    parser = argparse.ArgumentParser(description="Set up models for GALM project")
    parser.add_argument(
        "--creator", 
        default="microsoft/phi-3-mini-4k-instruct", 
        help="Creator model ID (default: microsoft/phi-3-mini-4k-instruct)"
    )
    parser.add_argument(
        "--judge", 
        default="microsoft/phi-3-mini-4k-instruct", 
        help="Judge model ID (default: microsoft/phi-3-mini-4k-instruct)"
    )
    parser.add_argument(
        "--output_dir", 
        default="models", 
        help="Directory to save models (default: models)"
    )
    parser.add_argument(
        "--no_quantize", 
        action="store_true", 
        help="Disable 4-bit quantization"
    )
    parser.add_argument(
        "--force", 
        action="store_true", 
        help="Force re-download even if models exist"
    )
    parser.add_argument(
        "--creator_only", 
        action="store_true", 
        help="Download only the Creator model"
    )
    parser.add_argument(
        "--judge_only", 
        action="store_true", 
        help="Download only the Judge model"
    )
    
    args = parser.parse_args()
    
    # Check for invalid combination
    if args.creator_only and args.judge_only:
        print("Error: Cannot specify both --creator_only and --judge_only")
        return 1
    
    # Set up Creator model
    if not args.judge_only:
        print("\n== Setting up Creator model ==")
        creator_model, creator_tokenizer = setup_model(
            model_id=args.creator,
            model_type="creator",
            output_dir=args.output_dir,
            quantize=not args.no_quantize,
            force_download=args.force
        )
    
    # Set up Judge model
    if not args.creator_only:
        print("\n== Setting up Judge model ==")
        judge_model, judge_tokenizer = setup_model(
            model_id=args.judge,
            model_type="judge",
            output_dir=args.output_dir,
            quantize=not args.no_quantize,
            force_download=args.force
        )
    
    print("\nModel setup complete!")
    return 0


if __name__ == "__main__":
    exit(main()) 