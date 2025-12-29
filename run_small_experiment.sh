#!/bin/bash
# Run a small-scale GALM adversarial training experiment

# Create results directory
mkdir -p results/small_scale

# Run the small-scale training with minimal steps for testing
echo "Running small-scale adversarial training experiment..."
python3 training/small_scale_training.py \
    --creator "facebook/opt-125m" \
    --judge "facebook/opt-125m" \
    --steps 50 \
    --batch_size 4 \
    --creator_lr 2e-5 \
    --judge_lr 2e-5 \
    --max_length 128 \
    --output_dir "results/small_scale" \
    --eval_interval 5 \
    --save_interval 25 \
    --prompt "Write a sentence: "

echo "Experiment completed. Check results in results/small_scale/" 