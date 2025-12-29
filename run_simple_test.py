#!/usr/bin/env python3
"""
Simplified GALM KL Regularization Test

This script tests the KL regularization training without the more complex PPO implementation.
"""

import os
import sys
import torch
import logging
import random
import json
import matplotlib.pyplot as plt
from tqdm import tqdm
from datetime import datetime

# Add project root to path
sys.path.append('.')

# Import our custom modules
from training.kl_regularization import KLRegularizedCreator, train_with_kl_regularization
from training.small_scale_training import SmallJudge, create_sample_dataset

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def plot_metrics(reward_history, kl_history, output_path):
    """Plot training metrics and save the figure."""
    plt.figure(figsize=(12, 6))
    
    # Plot rewards
    plt.subplot(1, 2, 1)
    plt.plot(reward_history, label='Creator Rewards')
    plt.title('Creator Rewards Over Training')
    plt.xlabel('Steps')
    plt.ylabel('Reward')
    plt.grid(True)
    
    # Plot KL divergence
    plt.subplot(1, 2, 2)
    plt.plot(kl_history, label='KL Penalty', color='orange')
    plt.title('KL Penalty Over Training')
    plt.xlabel('Steps')
    plt.ylabel('KL Penalty')
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

def run_kl_test(steps=30, batch_size=4):
    """Run a simple KL regularization test."""
    # Set timestamp for output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"results/kl_test_{timestamp}"
    os.makedirs(output_dir, exist_ok=True)
    
    # Set device - prefer MPS on Apple Silicon
    device = torch.device('mps') if torch.backends.mps.is_available() else torch.device('cpu')
    logger.info(f"Using device: {device}")
    
    # Initialize models with small size for testing
    creator_model = "facebook/opt-125m"
    judge_model = "facebook/opt-125m"
    
    # Initialize the Creator model with KL regularization
    creator = KLRegularizedCreator(
        model_name=creator_model, 
        device=device,
        kl_weight=0.05
    )
    
    # Fix tokenizer padding side
    creator.tokenizer.padding_side = 'left'
    
    # Initialize the Judge model
    judge = SmallJudge(judge_model, device=device)
    
    # Initialize optimizer
    optimizer = torch.optim.AdamW(creator.model.parameters(), lr=1e-5)
    
    # Create sample dataset for Judge training
    real_dataset = create_sample_dataset(size=100)
    logger.info(f"Created sample dataset with {len(real_dataset)} examples")
    
    # Define prompt templates
    prompts = [
        "Write a creative sentence about: ",
        "Create a descriptive sentence for: ",
        "Compose a sentence that describes: ",
        "Write a poetic line about: ",
        "Craft an interesting thought about: "
    ]
    
    # Topics for generating prompts
    topics = [
        "nature", "technology", "art", "music", "travel",
        "science", "history", "future", "dreams", "space",
        "knowledge", "happiness", "beauty", "discovery", "imagination"
    ]
    
    # Training loop
    reward_history = []
    kl_history = []
    samples = []
    
    logger.info(f"Starting training for {steps} steps")
    for step in tqdm(range(steps)):
        # Generate prompts for this step
        step_prompts = [
            f"{random.choice(prompts)}{random.choice(topics)}"
            for _ in range(batch_size)
        ]
        
        # Train Creator with KL regularization
        metrics = train_with_kl_regularization(
            creator=creator,
            judge_model=judge,
            prompts=step_prompts,
            optimizer=optimizer
        )
        
        # Track metrics
        reward_history.append(metrics['creator_rewards'])
        kl_history.append(metrics['kl_penalty'])
        
        # Save samples periodically
        if step % 5 == 0 or step == steps - 1:
            # Generate a sample with current model
            sample_prompt = f"{prompts[0]}{topics[0]}"
            output = creator.generate(
                prompts=[sample_prompt],
                max_new_tokens=32,
                temperature=0.9
            )[0]
            
            samples.append({
                'step': step,
                'prompt': sample_prompt,
                'text': output,
                'reward': metrics['creator_rewards'],
                'kl': metrics['kl_penalty']
            })
            
            # Log results
            logger.info(f"Step {step}: Reward={metrics['creator_rewards']:.4f}, KL={metrics['kl_penalty']:.4f}")
            logger.info(f"Sample: {output}")
    
    # Save metrics
    metrics_path = os.path.join(output_dir, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump({
            'rewards': reward_history,
            'kl_penalties': kl_history,
            'samples': samples
        }, f, indent=2)
    
    # Plot metrics
    plot_path = os.path.join(output_dir, 'training_metrics.png')
    plot_metrics(reward_history, kl_history, plot_path)
    
    # Generate examples using the trained model
    logger.info("Generating examples with the trained model:")
    test_prompts = [
        "Write a creative sentence about science: ",
        "Compose a line of poetry about nature: ",
        "Create a metaphor about knowledge: ",
        "Craft a wise saying about patience: ",
        "Write a thoughtful question about existence: "
    ]
    
    final_examples = []
    examples_file = os.path.join(output_dir, 'examples.txt')
    with open(examples_file, 'w') as f:
        f.write("KL Regularized Creator - Generated Examples\n")
        f.write("=========================================\n\n")
        
        for prompt in test_prompts:
            outputs = creator.generate(
                prompts=[prompt],
                max_new_tokens=32,
                temperature=0.9
            )
            generated_text = outputs[0]
            
            # Log the example
            logger.info(f"Prompt: {prompt}")
            logger.info(f"Generated: {generated_text}")
            
            # Save to file
            f.write(f"Prompt: {prompt}\n")
            f.write(f"Generated: {generated_text}\n\n")
            
            # Add to examples list
            final_examples.append({
                'prompt': prompt,
                'text': generated_text
            })
    
    # Save examples to JSON
    examples_json = os.path.join(output_dir, 'examples.json')
    with open(examples_json, 'w') as f:
        json.dump(final_examples, f, indent=2)
    
    logger.info(f"Training completed. Results saved to {output_dir}")
    return output_dir

if __name__ == "__main__":
    run_kl_test(steps=30, batch_size=4) 