#!/bin/bash
# Run PPO with KL Regularization training for GALM
# Optimized for Apple Silicon M4 Max

# Create output directory
mkdir -p results/ppo_kl_training

# Echo timestamp for logging
echo "Starting PPO with KL Regularization training at $(date)"
echo "Running on Mac Studio with M4 Max chip"

# Check for MPS availability
echo "Checking MPS (Metal Performance Shaders) availability..."
python3 -c "import torch; print('MPS available:', torch.backends.mps.is_available())"

# Run the PPO with KL training script
# Using smaller model (opt-125m) for testing
python3 run_ppo_with_kl.py \
  --creator_model "facebook/opt-125m" \
  --judge_model "facebook/opt-125m" \
  --steps 1000 \
  --batch_size 16 \
  --mini_batch_size 8 \
  --creator_lr 1e-5 \
  --judge_lr 3e-5 \
  --max_new_tokens 32 \
  --temperature 0.9 \
  --dataset_size 300 \
  --clip_ratio 0.2 \
  --target_kl 0.01 \
  --entropy_weight 0.02 \
  --value_coef 0.5 \
  --ppo_epochs 3 \
  --kl_weight 0.05 \
  --eval_interval 50 \
  --save_interval 200 \
  --judge_update_interval 5 \
  --use_mps \
  --precision fp16 \
  --seed 42 \
  --output_dir "results/ppo_kl_training"

echo "PPO with KL Regularization training completed at $(date)"
echo "Results available in results/ppo_kl_training/"

# Optional: Run with a larger model if memory allows
# Uncomment to run with a larger model
# echo "Running with a larger model (opt-350m)..."
# python3 run_ppo_with_kl.py \
#   --creator_model "facebook/opt-350m" \
#   --judge_model "facebook/opt-350m" \
#   --steps 500 \
#   --batch_size 8 \
#   --mini_batch_size 4 \
#   --use_mps \
#   --output_dir "results/ppo_kl_training_large" 