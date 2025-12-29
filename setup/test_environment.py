#!/usr/bin/env python3
"""
GALM Environment Test Script

This script verifies that the Python environment is correctly set up
for the GALM project by testing imports and GPU availability.
"""

import sys
import os
import importlib
from typing import List, Dict, Tuple, Optional

def check_python_version() -> bool:
    """Check if Python version is 3.9+."""
    major, minor, *_ = sys.version_info
    required = (3, 9)
    has_required = (major, minor) >= required
    print(f"Python version: {major}.{minor} (Required: {required[0]}.{required[1]}+) - {'✓' if has_required else '✗'}")
    return has_required

def check_required_packages() -> Tuple[bool, List[str]]:
    """Check if required packages are installed."""
    packages = [
        "torch", "transformers", "datasets", "accelerate", "bitsandbytes",
        "wandb", "gradio", "tqdm", "numpy", "pandas", "matplotlib",
        "tensorboard", "peft", "scipy", "sklearn", "nltk"
    ]
    
    missing = []
    for package in packages:
        try:
            importlib.import_module(package)
            print(f"Import {package}: ✓")
        except ImportError:
            print(f"Import {package}: ✗")
            missing.append(package)
    
    return len(missing) == 0, missing

def check_gpu() -> bool:
    """Check if GPU with CUDA is available."""
    try:
        import torch
        has_cuda = torch.cuda.is_available()
        if has_cuda:
            device_count = torch.cuda.device_count()
            device_name = torch.cuda.get_device_name(0) if device_count > 0 else "N/A"
            device_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3) if device_count > 0 else 0
            
            print(f"CUDA available: ✓")
            print(f"  - CUDA version: {torch.version.cuda}")
            print(f"  - GPU devices: {device_count}")
            print(f"  - GPU 0: {device_name}")
            print(f"  - GPU memory: {device_memory:.2f} GB")
        else:
            print("CUDA available: ✗")
            print("  - No GPU detected, model training will be very slow")
        
        return has_cuda
    except ImportError:
        print("CUDA check failed: PyTorch not installed")
        return False

def test_model_loading() -> bool:
    """Test loading a small model to verify the environment."""
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        
        print("\nTesting model loading (Phi-2)...")
        tokenizer = AutoTokenizer.from_pretrained("microsoft/phi-2")
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        model = AutoModelForCausalLM.from_pretrained(
            "microsoft/phi-2", 
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None
        )
        
        # Test generation
        prompt = "Write a short poem about artificial intelligence:"
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        
        print("Generating test output...")
        with torch.no_grad():
            outputs = model.generate(
                **inputs, 
                max_new_tokens=50,
                temperature=0.7,
                do_sample=True
            )
        
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        print("\nTest generation result:")
        print(f"> {generated_text}")
        print("\nModel loading test succeeded")
        return True
    except Exception as e:
        print(f"\nModel loading test failed: {str(e)}")
        return False

def main():
    """Run all environment tests."""
    print("=" * 60)
    print("GALM Environment Test")
    print("=" * 60)
    
    # Check Python version
    python_ok = check_python_version()
    
    # Check package imports
    print("\nChecking required packages:")
    packages_ok, missing_packages = check_required_packages()
    
    # Check GPU
    print("\nChecking GPU:")
    gpu_ok = check_gpu()
    
    # Test model loading if other checks passed
    model_ok = False
    if python_ok and packages_ok:
        model_ok = test_model_loading()
    
    # Print summary
    print("\n" + "=" * 60)
    print("Environment Test Summary")
    print("=" * 60)
    print(f"Python version check: {'✓' if python_ok else '✗'}")
    print(f"Required packages: {'✓' if packages_ok else '✗'}")
    if not packages_ok:
        print(f"  Missing packages: {', '.join(missing_packages)}")
        print(f"  Install with: pip install {' '.join(missing_packages)}")
    print(f"GPU availability: {'✓' if gpu_ok else '✗'}")
    print(f"Model loading test: {'✓' if model_ok else '✗'}")
    
    overall = python_ok and packages_ok and model_ok
    print("\nOverall status:", "READY ✓" if overall else "NOT READY ✗")
    print("\nNOTE: GPU is recommended but not required")
    
    return 0 if overall else 1

if __name__ == "__main__":
    sys.exit(main()) 