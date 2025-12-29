#!/usr/bin/env python3
"""
GALM Runner

This script provides a convenient way to run the complete GALM pipeline,
from setup to training and evaluation.
"""

import os
import sys
import argparse
import subprocess
import time
import logging
from pathlib import Path

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("galm_run.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def run_command(cmd, desc=None):
    """Run a command and log its output."""
    if desc:
        logger.info(f"Running: {desc}")
    logger.info(f"Command: {' '.join(cmd)}")
    
    try:
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True
        )
        
        # Stream output to log
        while True:
            output = process.stdout.readline()
            if output == '' and process.poll() is not None:
                break
            if output:
                logger.info(output.strip())
        
        # Get return code
        return_code = process.poll()
        
        if return_code != 0:
            logger.error(f"Command failed with return code {return_code}")
            return False
        
        return True
    except Exception as e:
        logger.error(f"Error running command: {str(e)}")
        return False


def setup_environment():
    """Set up the environment and install dependencies."""
    logger.info("Setting up environment")
    
    # Install dependencies
    if not run_command(
        ["pip", "install", "-r", "requirements.txt"],
        "Installing dependencies"
    ):
        return False
    
    # Test environment
    if not run_command(
        ["python", "setup/test_environment.py"],
        "Testing environment"
    ):
        return False
    
    return True


def setup_models(args):
    """Download and set up models."""
    logger.info("Setting up models")
    
    cmd = ["python", "setup/setup_models.py"]
    
    if args.creator_model:
        cmd.extend(["--creator", args.creator_model])
    
    if args.judge_model:
        cmd.extend(["--judge", args.judge_model])
    
    if args.no_quantize:
        cmd.append("--no_quantize")
    
    if args.force:
        cmd.append("--force")
    
    return run_command(cmd, "Downloading and setting up models")


def prepare_data(args):
    """Prepare and preprocess dataset."""
    logger.info(f"Preparing dataset: {args.dataset}")
    
    cmd = [
        "python", "-m", "training.data.preprocessing",
        "--dataset", args.dataset
    ]
    
    if args.subset:
        cmd.extend(["--subset", args.subset])
    
    if args.text_field:
        cmd.extend(["--text_field", args.text_field])
    
    cmd.extend([
        "--tokenizer", os.path.join("models", "creator", "tokenizer"),
        "--output_dir", "data/processed",
        "--max_length", str(args.max_length)
    ])
    
    return run_command(cmd, f"Processing dataset {args.dataset}")


def run_training(args):
    """Run the training process."""
    logger.info("Starting training")
    
    dataset_name = args.dataset.replace("/", "_")
    if args.subset:
        dataset_name += f"_{args.subset}"
    
    cmd = [
        "python", "-m", "training.train",
        "--creator", os.path.join("models", "creator"),
        "--judge", os.path.join("models", "judge"),
        "--data_dir", "data/processed",
        "--dataset", dataset_name,
        "--steps", str(args.steps),
        "--creator_lr", str(args.creator_lr),
        "--judge_lr", str(args.judge_lr),
        "--batch_size", str(args.batch_size),
        "--max_length", str(args.max_length),
        "--eval_interval", str(args.eval_interval),
        "--save_interval", str(args.save_interval)
    ]
    
    if args.resume:
        cmd.extend(["--resume", args.resume])
    
    if args.use_wandb:
        cmd.append("--use_wandb")
    
    return run_command(cmd, "Training GALM models")


def main():
    """Main execution function."""
    parser = argparse.ArgumentParser(description="Run the complete GALM pipeline")
    
    # General options
    parser.add_argument("--skip_setup", action="store_true", help="Skip environment setup")
    parser.add_argument("--skip_models", action="store_true", help="Skip model setup")
    parser.add_argument("--skip_data", action="store_true", help="Skip data preparation")
    parser.add_argument("--skip_training", action="store_true", help="Skip training")
    
    # Model setup options
    parser.add_argument("--creator_model", type=str, default="microsoft/phi-3-mini-4k-instruct", help="Creator model ID")
    parser.add_argument("--judge_model", type=str, default="microsoft/phi-3-mini-4k-instruct", help="Judge model ID")
    parser.add_argument("--no_quantize", action="store_true", help="Disable model quantization")
    parser.add_argument("--force", action="store_true", help="Force re-download models")
    
    # Data options
    parser.add_argument("--dataset", type=str, default="allenai/c4", help="Dataset name")
    parser.add_argument("--subset", type=str, default="en", help="Dataset subset")
    parser.add_argument("--text_field", type=str, default="text", help="Text field in dataset")
    
    # Training options
    parser.add_argument("--steps", type=int, default=10000, help="Training steps")
    parser.add_argument("--creator_lr", type=float, default=1e-6, help="Creator learning rate")
    parser.add_argument("--judge_lr", type=float, default=2e-5, help="Judge learning rate")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--max_length", type=int, default=512, help="Maximum sequence length")
    parser.add_argument("--eval_interval", type=int, default=100, help="Evaluation interval")
    parser.add_argument("--save_interval", type=int, default=500, help="Checkpoint save interval")
    parser.add_argument("--use_wandb", action="store_true", help="Use Weights & Biases")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    
    args = parser.parse_args()
    
    # Create directories
    os.makedirs("models", exist_ok=True)
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    
    # Run pipeline components
    success = True
    
    start_time = time.time()
    
    if not args.skip_setup:
        if not setup_environment():
            logger.error("Environment setup failed")
            return 1
    
    if not args.skip_models:
        if not setup_models(args):
            logger.error("Model setup failed")
            return 1
    
    if not args.skip_data:
        if not prepare_data(args):
            logger.error("Data preparation failed")
            return 1
    
    if not args.skip_training:
        if not run_training(args):
            logger.error("Training failed")
            return 1
    
    # Log completion time
    duration = time.time() - start_time
    hours, remainder = divmod(duration, 3600)
    minutes, seconds = divmod(remainder, 60)
    
    logger.info("=" * 50)
    logger.info(f"GALM pipeline completed in {int(hours)}h {int(minutes)}m {int(seconds)}s")
    logger.info("=" * 50)
    
    return 0


if __name__ == "__main__":
    sys.exit(main()) 