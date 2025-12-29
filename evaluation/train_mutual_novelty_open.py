#!/usr/bin/env python3
"""
Mutual Novelty Training - Open-Ended Generation

Two models play a knowledge game with minimal constraints:
- Take turns making interesting statements
- Get rewarded for surprising each other
- No task constraint (sentiment, topic, etc.)

Success metric: How FAR from training data and base model?
"""

import os
import sys
import json
from pathlib import Path
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from training.mutual_novelty import MutualNoveltyTrainer

import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_open_prompts(n_examples: int = 200) -> list:
    """
    Create diverse, open-ended prompts that encourage exploration.
    
    These are intentionally vague to allow maximum freedom.
    """
    
    # Knowledge prompts
    knowledge = [
        "An interesting fact is that",
        "Something most people don't know:",
        "A surprising connection exists between",
        "The reason why",
        "It turns out that",
        "Scientists discovered that",
        "Few people realize that",
        "A little-known truth is",
    ]
    
    # Creative prompts
    creative = [
        "Once upon a time,",
        "In a world where",
        "The strangest thing happened when",
        "Imagine if",
        "What if",
        "Long ago,",
        "In the future,",
        "Nobody expected that",
    ]
    
    # Conceptual prompts
    conceptual = [
        "The difference between X and Y is",
        "If you combine two things,",
        "The opposite of common sense is",
        "An unexpected pattern emerges when",
        "The relationship between",
        "Consider the possibility that",
        "One way to think about it:",
        "From a different perspective,",
    ]
    
    # Descriptive prompts
    descriptive = [
        "The most unusual thing about",
        "If you look closely, you'll notice",
        "The hidden meaning behind",
        "At first glance it seems, but actually",
        "Beyond the surface,",
        "The deeper truth is",
        "What really matters is",
        "The key insight here is",
    ]
    
    # Question prompts
    questions = [
        "Why do",
        "How does",
        "What happens when",
        "Where can you find",
        "When did",
        "Who first discovered",
        "Which is more important:",
        "Could it be that",
    ]
    
    all_prompts = knowledge + creative + conceptual + descriptive + questions
    
    # Repeat to reach desired size
    prompts = []
    while len(prompts) < n_examples:
        prompts.extend(all_prompts)
    
    return prompts[:n_examples]


def main():
    # Create open-ended prompts
    logger.info("Creating open-ended prompts...")
    train_prompts = create_open_prompts(n_examples=200)
    
    # Save for later evaluation
    output_dir = "results/mutual_novelty_open"
    os.makedirs(output_dir, exist_ok=True)
    
    with open(os.path.join(output_dir, "training_prompts.json"), "w") as f:
        json.dump({"prompts": train_prompts}, f, indent=2)
    
    logger.info(f"Created {len(train_prompts)} open-ended prompts")
    logger.info("Examples:")
    for i, p in enumerate(train_prompts[:5], 1):
        logger.info(f"  {i}. {p}")
    
    # Initialize trainer
    logger.info("\n" + "="*60)
    logger.info("MUTUAL NOVELTY TRAINING - OPEN-ENDED")
    logger.info("="*60)
    logger.info("Hypothesis: Models will diverge and explore")
    logger.info("Success = Maximum distance from base model")
    logger.info("="*60 + "\n")
    
    trainer = MutualNoveltyTrainer(
        base_model_name="facebook/opt-125m",
        device="mps",
        learning_rate=2e-5,
        temperature=1.0  # Higher temp for more exploration
    )
    
    # Training loop
    n_steps = 300
    
    metrics_log = {
        "steps": [],
        "a_surprise": [],
        "b_surprise": [],
        "a_reward": [],
        "b_reward": []
    }
    
    logger.info(f"Starting training for {n_steps} steps...")
    logger.info("Monitoring surprise scores (higher = more novelty)")
    
    for step in tqdm(range(n_steps), desc="Mutual Novelty"):
        metrics = trainer.train_step(train_prompts, batch_size=4)
        
        metrics_log["steps"].append(step)
        metrics_log["a_surprise"].append(metrics["a_surprise"])
        metrics_log["b_surprise"].append(metrics["b_surprise"])
        metrics_log["a_reward"].append(metrics["a_reward"])
        metrics_log["b_reward"].append(metrics["b_reward"])
        
        if step % 50 == 0 and step > 0:
            logger.info(
                f"Step {step}: "
                f"A surprise={metrics['a_surprise']:.3f}, "
                f"B surprise={metrics['b_surprise']:.3f}, "
                f"Avg surprise={(metrics['a_surprise'] + metrics['b_surprise'])/2:.3f}"
            )
    
    # Save models
    trainer.save_models(
        output_dir_a=os.path.join(output_dir, "model_a"),
        output_dir_b=os.path.join(output_dir, "model_b")
    )
    
    # Save metrics
    with open(os.path.join(output_dir, "training_metrics.json"), "w") as f:
        json.dump(metrics_log, f, indent=2)
    
    logger.info("\n" + "="*60)
    logger.info("TRAINING COMPLETE!")
    logger.info("="*60)
    logger.info(f"Model A: {output_dir}/model_a")
    logger.info(f"Model B: {output_dir}/model_b")
    logger.info("")
    logger.info("Next: Evaluate distance from:")
    logger.info("  1. Training examples (out-of-sample)")
    logger.info("  2. Base model (out-of-distribution)")
    logger.info("  3. Each other (divergence)")
    logger.info("")
    logger.info("Expected: All distances should be HIGH!")


if __name__ == "__main__":
    main()

