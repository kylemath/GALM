# GALM Training Implementation

This directory contains the implementation of various training methods for the Generative Adversarial Language Model (GALM) project. We have implemented several advanced reinforcement learning techniques for training the Creator model to generate high-quality creative text.

## Overview

Our training implementation follows the GAN architecture with modifications for text generation:

1. **Creator Model**: Generates text samples trying to fool the Judge
2. **Judge Model**: Discriminates between real text examples and Creator-generated text
3. **Training Loop**: Alternates between training the Judge and the Creator in an adversarial setting

## Training Methods

We've implemented several approaches for training the Creator model:

### 1. Basic REINFORCE (small_scale_training.py)

The basic reinforcement learning implementation using REINFORCE:

- Simple policy gradient method where the reward is the Judge's score
- Straightforward implementation for initial validation of the GAN approach
- Good starting point, but can be unstable and sample-inefficient

```bash
python training/small_scale_training.py --creator "facebook/opt-125m" --judge "facebook/opt-125m" --steps 100
```

### 2. REINFORCE with Entropy Bonuses (advanced_creator_training.py)

Adds entropy bonuses to the basic REINFORCE algorithm:

- Encourages exploration by rewarding the Creator for having high-entropy distributions
- Helps prevent mode collapse where the model might converge to a small set of "safe" outputs
- Provides more diverse and potentially more creative outputs

```bash
./run_advanced_experiment.sh
```

### 3. KL Regularization (kl_regularization.py)

Adds KL divergence penalties to prevent the Creator from diverging too far from a reference model:

- Uses a frozen copy of the initial model as a reference
- Penalizes large deviations from the reference distribution
- Helps maintain fluency and prevent degeneration
- Provides a balance between creativity and coherence

```bash
python -m training.run_full_galm_training --method kl --creator "facebook/opt-125m" --judge "facebook/opt-125m" --steps 200
```

### 4. Proximal Policy Optimization (PPO) (ppo_creator.py)

Implements PPO, a more advanced policy gradient method:

- Clips the policy update to prevent overly large changes
- Uses a value function to estimate expected returns
- More sample-efficient and stable than basic REINFORCE
- Improves learning stability and convergence

```bash
python -m training.run_full_galm_training --method ppo --creator "facebook/opt-125m" --judge "facebook/opt-125m" --steps 200
```

### 5. Hybrid Approach (run_full_galm_training.py)

Combines multiple techniques for optimal performance:

- Alternates between or combines KL regularization and entropy bonuses
- Gets the benefits of both exploration (entropy) and stability (KL)
- Provides the most balanced approach for creative text generation

```bash
python -m training.run_full_galm_training --method hybrid --creator "facebook/opt-125m" --judge "facebook/opt-125m" --steps 200
```

## Running Full Training

The `run_full_galm_training.py` script provides a unified interface for all training methods:

```bash
python -m training.run_full_galm_training \
    --method [ppo|entropy|kl|hybrid] \
    --creator "facebook/opt-125m" \
    --judge "facebook/opt-125m" \
    --steps 500 \
    --batch_size 8 \
    --creator_lr 2e-5 \
    --judge_lr 1e-5 \
    --output_dir "results/my_experiment" \
    --entropy_weight 0.01 \
    --kl_weight 0.02
```

### Key Parameters:

- `--method`: Training method to use (ppo, entropy, kl, hybrid)
- `--creator`: Creator model name or path
- `--judge`: Judge model name or path
- `--reference`: Reference model for KL regularization
- `--steps`: Number of training steps
- `--batch_size`: Batch size for training
- `--entropy_weight`: Weight for entropy bonus
- `--kl_weight`: Weight for KL regularization
- `--ppo_epochs`: Number of PPO update epochs per step

## Evaluation and Comparison

To compare the performance of different training methods, use the `evaluation/compare_methods.py` script:

```bash
python -m evaluation.compare_methods \
    --ppo_checkpoint "results/advanced_training_ppo/checkpoint_200/creator" \
    --entropy_checkpoint "results/advanced_training_entropy/checkpoint_200/creator" \
    --kl_checkpoint "results/advanced_training_kl/checkpoint_200/creator" \
    --hybrid_checkpoint "results/advanced_training_hybrid/checkpoint_200/creator" \
    --judge "results/advanced_training_ppo/checkpoint_200/judge" \
    --output_dir "results/method_comparison"
```

This will:
1. Load models from each training method
2. Generate samples using the same set of test prompts
3. Score generations using the provided Judge model
4. Create visualizations comparing the performance of each method
5. Save comprehensive results for analysis

## Interpreting Results

Training produces several outputs to help assess model performance:

1. **Metrics JSON**: Contains training metrics (rewards, losses, etc.)
2. **Metrics Visualization**: Plots showing the evolution of key metrics
3. **Sample Outputs**: Examples of generated text at different training stages
4. **Judge Accuracy**: Measures how well the Judge can distinguish real from generated
5. **Creator Rewards**: Indicates how well the Creator is fooling the Judge

### Key Metrics to Monitor:

- **Creator Rewards**: Should increase over time, indicating improved generation quality
- **Judge Accuracy**: Should stay above random chance but not reach 100%
- **Entropy**: Higher values indicate more diverse outputs
- **KL Divergence**: Lower values indicate the model stays closer to the reference

## Next Steps

After training, the best models can be:

1. Deployed in the frontend for interactive text generation
2. Evaluated with human assessments to validate quality
3. Fine-tuned further on specific creative domains
4. Analyzed for emergent capabilities and behaviors

## Implementation Details

Each training method is implemented as a separate module:

- `small_scale_training.py`: Base implementation with SmallCreator and SmallJudge classes
- `advanced_creator_training.py`: Extends SmallCreator with entropy bonuses
- `kl_regularization.py`: Implements KL-regularized Creator
- `ppo_creator.py`: Implements PPO-based Creator with value head
- `run_full_galm_training.py`: Combined training script for all methods

Refer to individual file docstrings for detailed implementation explanations.

## Common Issues and Solutions

1. **Training Instability**: 
   - Reduce learning rates
   - Increase batch size
   - Add gradient clipping
   - Implement early stopping based on KL divergence

2. **Mode Collapse**:
   - Increase entropy bonus weight
   - Add diversity rewards
   - Implement curriculum learning

3. **Slow Training**:
   - Use smaller models
   - Reduce sequence length
   - Apply quantization
   - Implement checkpointing

4. **GPU Memory Issues**:
   - Reduce batch size
   - Apply gradient accumulation
   - Use 16-bit precision
   - Optimize model loading 

## Newly Implemented PPO with KL Regularization System

### Advanced PPO Training with KL Regularization

For more stable training with better diversity, use our advanced training script:

```bash
python run_ppo_with_kl.py \
    --creator_model "facebook/opt-125m" \
    --judge_model "facebook/opt-125m" \
    --steps 1000 \
    --batch_size 16 \
    --entropy_weight 0.02 \
    --kl_weight 0.05 \
    --use_mps  # For Apple Silicon M4 Max
```

Or use our interactive script for a guided experience:

```bash
./run_galm_advanced.sh
```

## Hardware Optimization

The training system is optimized for:

- **CUDA**: Optimized for NVIDIA GPUs when available
- **MPS**: Metal Performance Shaders for Apple Silicon (M1/M2/M4 chips)
- **Memory Optimization**: Dynamic batch sizing and gradient accumulation
- **Mixed Precision**: FP16 training for memory efficiency

## Monitoring and Evaluation

The training progress can be monitored through:

- **Training Metrics**: Loss, reward, KL divergence, etc.
- **Generated Samples**: Text examples from the Creator model
- **Visualizations**: Learning curves and training dynamics

## References

- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
- [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165)
- [A General Language Assistant as a Laboratory for Alignment](https://arxiv.org/abs/2112.00861) 