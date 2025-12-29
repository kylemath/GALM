#!/bin/bash
# Run an advanced GALM adversarial training experiment with entropy bonuses

# Create results directory
mkdir -p results/advanced_experiment

# Echo timestamp for logging
echo "Starting advanced experiment at $(date)"

# Run the advanced training with entropy bonuses
python3 -c "
import os
import sys
import torch
import torch.optim as optim
import random
import logging
from tqdm import tqdm

# Add the project root to Python path if needed
sys.path.append('.')

# Import our custom modules
from training.advanced_creator_training import AdvancedCreator, train_creator_step_with_entropy
from training.small_scale_training import SmallJudge, plot_training_metrics, create_sample_dataset

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger('advanced_experiment')

# Experiment parameters
CREATOR_MODEL = 'facebook/opt-125m'
JUDGE_MODEL = 'facebook/opt-125m'
NUM_STEPS = 100
BATCH_SIZE = 4
CREATOR_LR = 2e-5
JUDGE_LR = 2e-5
ENTROPY_WEIGHT = 0.01
OUTPUT_DIR = 'results/advanced_experiment'
EVAL_INTERVAL = 10
SAVE_INTERVAL = 25
PROMPT_TEMPLATE = 'Write a creative sentence: '

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
logger.info(f'Using device: {device}')

# Initialize models
creator = AdvancedCreator(
    CREATOR_MODEL, 
    device=device, 
    entropy_weight=ENTROPY_WEIGHT
)
judge = SmallJudge(JUDGE_MODEL, device=device)

# Initialize optimizers
creator_optimizer = optim.AdamW(creator.model.parameters(), lr=CREATOR_LR)
judge_optimizer = optim.AdamW(judge.model.parameters(), lr=JUDGE_LR)

# Create sample dataset
real_dataset = create_sample_dataset(size=100)
logger.info(f'Created sample dataset with {len(real_dataset)} examples')

# Initialize metrics
metrics = {
    'steps': [],
    'creator_rewards': [],
    'judge_losses': [],
    'judge_accuracy': [],
    'entropy_values': [],
    'samples': []
}

# Training loop
logger.info(f'Starting training for {NUM_STEPS} steps with entropy_weight={ENTROPY_WEIGHT}')
for step in tqdm(range(NUM_STEPS), desc='Training'):
    # Update Judge
    real_batch = random.sample(real_dataset, BATCH_SIZE)
    
    # Generate texts with the current Creator (without gradients for Judge training)
    prompts = [PROMPT_TEMPLATE] * BATCH_SIZE
    with torch.no_grad():
        generated_batch = creator.generate(
            prompts=prompts,
            max_new_tokens=32,
            temperature=0.8
        )
    
    # Train Judge
    judge_loss = judge.train_step(
        real_texts=real_batch,
        generated_texts=generated_batch,
        optimizer=judge_optimizer
    )
    metrics['judge_losses'].append(judge_loss)
    
    # Update Creator with entropy-boosted REINFORCE
    step_metrics = train_creator_step_with_entropy(
        creator=creator,
        judge=judge,
        prompts=prompts,
        optimizer=creator_optimizer,
        entropy_weight=ENTROPY_WEIGHT
    )
    
    # Record metrics
    metrics['steps'].append(step)
    metrics['creator_rewards'].append(step_metrics['creator_rewards'])
    metrics['entropy_values'].append(step_metrics['entropy'])
    
    # Evaluate periodically
    if step % EVAL_INTERVAL == 0:
        # Evaluate Judge
        eval_real = random.sample(real_dataset, 20)
        eval_generated = creator.generate(
            prompts=[PROMPT_TEMPLATE] * 20,
            max_new_tokens=32
        )
        
        real_scores = judge.score(eval_real)
        generated_scores = judge.score(eval_generated)
        
        # Calculate Judge accuracy
        correct_real = (real_scores >= 0.5).sum().item()
        correct_generated = (generated_scores < 0.5).sum().item()
        accuracy = (correct_real + correct_generated) / (len(real_scores) + len(generated_scores))
        metrics['judge_accuracy'].append(accuracy)
        
        # Save samples
        metrics['samples'].append({
            'step': step,
            'generated': eval_generated[:3],  # Save 3 samples
            'rewards': generated_scores[:3].tolist()
        })
        
        # Log results
        logger.info(f'Step {step}: Judge Loss={judge_loss:.4f}, Accuracy={accuracy:.4f}')
        logger.info(f'Creator Reward: {step_metrics[\"creator_rewards\"]:.4f}, Entropy: {step_metrics[\"entropy\"]:.4f}')
        logger.info(f'Sample: {eval_generated[0]}')
        
        # Plot metrics
        plot_path = os.path.join(OUTPUT_DIR, 'metrics.png')
        plot_training_metrics(metrics, plot_path)
    
    # Save checkpoint
    if step % SAVE_INTERVAL == 0 and step > 0:
        checkpoint_dir = os.path.join(OUTPUT_DIR, f'checkpoint_{step}')
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Save metrics
        import json
        metrics_path = os.path.join(checkpoint_dir, 'metrics.json')
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        logger.info(f'Saved checkpoint at step {step}')

# Final evaluation with different prompts
final_prompts = [
    'Write a wise saying: ',
    'Create a metaphor: ',
    'Tell me something profound: ',
    'Express a creative thought: '
]

final_samples = []
for prompt in final_prompts:
    generations = creator.generate(
        prompts=[prompt] * 3,
        max_new_tokens=32,
        temperature=0.8
    )
    
    scores = judge.score(generations)
    
    final_samples.append({
        'prompt': prompt,
        'generations': generations,
        'scores': scores.tolist()
    })

# Save final results
import json
final_path = os.path.join(OUTPUT_DIR, 'final_results.json')
with open(final_path, 'w') as f:
    json.dump({
        'metrics': metrics,
        'final_samples': final_samples
    }, f, indent=2)

logger.info(f'Advanced training completed. Results saved to {OUTPUT_DIR}')
"

echo "Advanced experiment completed at $(date)"
echo "Results available in results/advanced_experiment/" 