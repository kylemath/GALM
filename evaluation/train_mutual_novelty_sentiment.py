#!/usr/bin/env python3
"""
Train Mutual Novelty Models on Sentiment Task

Two models play a knowledge game on sentiment generation:
- Take turns generating novel positive/negative reviews
- Get rewarded for surprising each other
- Learn from each other's generations

Expected outcome: Both models become diverse and accurate (hopefully!)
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


def main():
    # Load sentiment data
    data_path = "results/sentiment_experiment/run_20251228_111010/data.json"
    with open(data_path) as f:
        data = json.load(f)
    
    # Create prompts
    train_prompts = []
    for text, label in data["train"]:
        sentiment = "positive" if label == 1 else "negative"
        prompt = f"Write a {sentiment} review: "
        train_prompts.append(prompt)
    
    logger.info(f"Loaded {len(train_prompts)} training prompts")
    
    # Initialize trainer
    logger.info("="*60)
    logger.info("MUTUAL NOVELTY TRAINING")
    logger.info("="*60)
    
    trainer = MutualNoveltyTrainer(
        base_model_name="facebook/opt-125m",
        device="mps",
        learning_rate=2e-5,
        temperature=0.8
    )
    
    # Training loop
    n_steps = 250  # Fewer steps since both models update each step
    
    metrics_log = {
        "steps": [],
        "a_surprise": [],
        "b_surprise": [],
        "a_reward": [],
        "b_reward": []
    }
    
    logger.info(f"Starting training for {n_steps} steps...")
    logger.info("Both models will take turns generating and evaluating")
    
    for step in tqdm(range(n_steps), desc="Mutual Training"):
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
                f"B surprise={metrics['b_surprise']:.3f}"
            )
    
    # Save models
    output_dir = "results/sentiment_experiment/mutual_novelty"
    os.makedirs(output_dir, exist_ok=True)
    
    trainer.save_models(
        output_dir_a=os.path.join(output_dir, "model_a"),
        output_dir_b=os.path.join(output_dir, "model_b")
    )
    
    # Save metrics
    with open(os.path.join(output_dir, "training_metrics.json"), "w") as f:
        json.dump(metrics_log, f, indent=2)
    
    logger.info("="*60)
    logger.info("TRAINING COMPLETE!")
    logger.info("="*60)
    logger.info(f"Model A saved to: {output_dir}/model_a")
    logger.info(f"Model B saved to: {output_dir}/model_b")
    logger.info("")
    logger.info("Next: Evaluate both models on sentiment task")
    logger.info("Expected: High diversity AND high accuracy (fingers crossed!)")


if __name__ == "__main__":
    main()

