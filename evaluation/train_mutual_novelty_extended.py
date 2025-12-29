#!/usr/bin/env python3
"""
Extended Mutual Novelty Training - Self-Organizing Creativity

Let models co-evolve for extended periods (hours/days).
Track how their language changes over time.
No human judgment - let them define "novel".

Hypothesis: Complex behaviors emerge from self-organization.
"""

import os
import sys
import json
from pathlib import Path
from tqdm import tqdm
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from training.mutual_novelty import MutualNoveltyTrainer

import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def create_open_prompts(n_examples: int = 200) -> list:
    """Create diverse, open-ended prompts."""
    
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
    
    prompts = []
    while len(prompts) < n_examples:
        prompts.extend(all_prompts)
    
    return prompts[:n_examples]


def generate_samples(trainer, prompts, n_samples=5):
    """Generate sample texts from both models."""
    import random
    
    sample_prompts = random.sample(prompts, min(n_samples, len(prompts)))
    
    samples = {
        "model_a": [],
        "model_b": []
    }
    
    for prompt in sample_prompts:
        # Model A
        text_a = trainer.generate_text(trainer.model_a, prompt, max_new_tokens=30)
        samples["model_a"].append({"prompt": prompt, "text": text_a})
        
        # Model B
        text_b = trainer.generate_text(trainer.model_b, prompt, max_new_tokens=30)
        samples["model_b"].append({"prompt": prompt, "text": text_b})
    
    return samples


def main():
    output_dir = "results/mutual_novelty_extended"
    os.makedirs(output_dir, exist_ok=True)
    
    # Create prompts
    logger.info("Creating open-ended prompts...")
    train_prompts = create_open_prompts(n_examples=200)
    
    with open(os.path.join(output_dir, "training_prompts.json"), "w") as f:
        json.dump({"prompts": train_prompts}, f, indent=2)
    
    logger.info(f"Created {len(train_prompts)} prompts")
    
    # Initialize trainer
    logger.info("\n" + "="*60)
    logger.info("EXTENDED MUTUAL NOVELTY TRAINING")
    logger.info("="*60)
    logger.info("Duration: ~8 hours (10,000 steps)")
    logger.info("Goal: Observe self-organizing creativity")
    logger.info("No human judgment - let models define novelty")
    logger.info("="*60 + "\n")
    
    trainer = MutualNoveltyTrainer(
        base_model_name="facebook/opt-125m",
        device="mps",
        learning_rate=2e-5,
        temperature=1.0,
        repetition_penalty=1.2,  # Penalize repetition
        no_repeat_ngram_size=3   # Don't repeat 3-grams
    )
    
    # Training parameters
    n_steps = 10000
    sample_interval = 10  # Generate samples every 10 steps (1000 checkpoints!)
    
    # Logs
    metrics_log = {
        "steps": [],
        "a_surprise": [],
        "b_surprise": [],
        "a_reward": [],
        "b_reward": []
    }
    
    samples_over_time = []
    
    logger.info(f"Starting training for {n_steps} steps...")
    logger.info(f"Sampling every {sample_interval} steps")
    logger.info(f"Estimated time: ~{n_steps * 2.3 / 3600:.1f} hours\n")
    
    for step in tqdm(range(n_steps), desc="Co-Evolution"):
        # Training step
        metrics = trainer.train_step(train_prompts, batch_size=4)
        
        # Log metrics
        metrics_log["steps"].append(step)
        metrics_log["a_surprise"].append(metrics["a_surprise"])
        metrics_log["b_surprise"].append(metrics["b_surprise"])
        metrics_log["a_reward"].append(metrics["a_reward"])
        metrics_log["b_reward"].append(metrics["b_reward"])
        
        # Generate samples periodically
        if step % sample_interval == 0 and step > 0:
            logger.info(
                f"\nStep {step}: "
                f"A surprise={metrics['a_surprise']:.3f}, "
                f"B surprise={metrics['b_surprise']:.3f}"
            )
            
            # Generate and save samples
            samples = generate_samples(trainer, train_prompts, n_samples=5)
            samples_over_time.append({
                "step": step,
                "samples": samples
            })
            
            # Show one example
            example_a = samples["model_a"][0]["text"]
            example_b = samples["model_b"][0]["text"]
            logger.info(f"Model A sample: {example_a[:80]}...")
            logger.info(f"Model B sample: {example_b[:80]}...")
            
            # Save checkpoint
            checkpoint_file = os.path.join(output_dir, "samples_checkpoint.json")
            with open(checkpoint_file, "w") as f:
                json.dump(samples_over_time, f, indent=2)
        
        # Save metrics periodically
        if step % 500 == 0 and step > 0:
            metrics_file = os.path.join(output_dir, "training_metrics.json")
            with open(metrics_file, "w") as f:
                json.dump(metrics_log, f, indent=2)
    
    # Final save
    logger.info("\n" + "="*60)
    logger.info("TRAINING COMPLETE!")
    logger.info("="*60)
    
    # Save models
    trainer.save_models(
        output_dir_a=os.path.join(output_dir, "model_a"),
        output_dir_b=os.path.join(output_dir, "model_b")
    )
    
    # Save all data
    with open(os.path.join(output_dir, "training_metrics.json"), "w") as f:
        json.dump(metrics_log, f, indent=2)
    
    with open(os.path.join(output_dir, "samples_over_time.json"), "w") as f:
        json.dump(samples_over_time, f, indent=2)
    
    logger.info(f"\nModels saved to: {output_dir}")
    logger.info(f"Samples over time: {len(samples_over_time)} checkpoints")
    logger.info("\nNext: Analyze how language evolved over {n_steps} steps")
    
    # Print evolution summary
    logger.info("\n" + "="*60)
    logger.info("EVOLUTION SUMMARY")
    logger.info("="*60)
    
    if len(samples_over_time) >= 3:
        early = samples_over_time[0]
        mid = samples_over_time[len(samples_over_time)//2]
        late = samples_over_time[-1]
        
        logger.info(f"\nEARLY (Step {early['step']}):")
        logger.info(f"  A: {early['samples']['model_a'][0]['text'][:100]}")
        logger.info(f"  B: {early['samples']['model_b'][0]['text'][:100]}")
        
        logger.info(f"\nMIDDLE (Step {mid['step']}):")
        logger.info(f"  A: {mid['samples']['model_a'][0]['text'][:100]}")
        logger.info(f"  B: {mid['samples']['model_b'][0]['text'][:100]}")
        
        logger.info(f"\nLATE (Step {late['step']}):")
        logger.info(f"  A: {late['samples']['model_a'][0]['text'][:100]}")
        logger.info(f"  B: {late['samples']['model_b'][0]['text'][:100]}")


if __name__ == "__main__":
    main()

