#!/bin/bash
# GALM Advanced Training System
# Optimized for Apple Silicon M4 Max with 128GB RAM

# Print header
echo "==========================================="
echo "GALM Advanced Training System"
echo "Optimized for Apple Silicon M4 Max with 128GB RAM"
echo "==========================================="
echo

# Create necessary directories
mkdir -p results/advanced_galm
mkdir -p models/creator
mkdir -p models/judge
mkdir -p data/processed

# Function to check if a Python package is installed
check_package() {
  python3 -c "import $1" 2>/dev/null
  if [ $? -eq 0 ]; then
    echo "✅ $1 is installed"
  else
    echo "❌ $1 is not installed. Install it with: pip install $1"
    exit 1
  fi
}

# Check for required packages
echo "Checking required packages..."
check_package torch
check_package transformers
check_package tqdm
check_package numpy
check_package matplotlib
echo

# Check MPS availability for M4 Max
echo "Checking Apple Silicon M4 Max GPU support..."
python3 -c "import torch; print('MPS available:', torch.backends.mps.is_available()); print('MPS built:', torch.backends.mps.is_built())"
echo

# Set environment variables for optimal performance
export PYTORCH_ENABLE_MPS_FALLBACK=1
export TOKENIZERS_PARALLELISM=true

# Prompt user to select model size
echo "Select model size for training:"
echo "1) Small (OPT-125M)"
echo "2) Medium (OPT-350M)"
echo "3) Large (OPT-1.3B)"
read -p "Enter your choice (1-3, default: 1): " model_choice
echo

# Set model parameters based on selection
case "$model_choice" in
  2)
    CREATOR_MODEL="facebook/opt-350m"
    JUDGE_MODEL="facebook/opt-350m"
    BATCH_SIZE=8
    MAX_NEW_TOKENS=48
    echo "Selected Medium models (OPT-350M)"
    ;;
  3)
    CREATOR_MODEL="facebook/opt-1.3b"
    JUDGE_MODEL="facebook/opt-1.3b"
    BATCH_SIZE=4
    MAX_NEW_TOKENS=64
    echo "Selected Large models (OPT-1.3B)"
    ;;
  *)
    CREATOR_MODEL="facebook/opt-125m"
    JUDGE_MODEL="facebook/opt-125m"
    BATCH_SIZE=16
    MAX_NEW_TOKENS=32
    echo "Selected Small models (OPT-125M)"
    ;;
esac

# Prompt user to select training duration
echo
echo "Select training duration:"
echo "1) Quick test (100 steps)"
echo "2) Short run (500 steps)"
echo "3) Full training (2000 steps)"
read -p "Enter your choice (1-3, default: 1): " duration_choice
echo

# Set training steps based on selection
case "$duration_choice" in
  2)
    STEPS=500
    EVAL_INTERVAL=50
    SAVE_INTERVAL=100
    echo "Selected Short run (500 steps)"
    ;;
  3)
    STEPS=2000
    EVAL_INTERVAL=100
    SAVE_INTERVAL=500
    echo "Selected Full training (2000 steps)"
    ;;
  *)
    STEPS=100
    EVAL_INTERVAL=10
    SAVE_INTERVAL=50
    echo "Selected Quick test (100 steps)"
    ;;
esac

# Set timestamp for output directory
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
OUTPUT_DIR="results/advanced_galm/run_${TIMESTAMP}"
mkdir -p "$OUTPUT_DIR"

# Log configuration to file
echo "GALM Advanced Training Configuration" > "${OUTPUT_DIR}/config.log"
echo "Timestamp: $(date)" >> "${OUTPUT_DIR}/config.log"
echo "Creator Model: ${CREATOR_MODEL}" >> "${OUTPUT_DIR}/config.log"
echo "Judge Model: ${JUDGE_MODEL}" >> "${OUTPUT_DIR}/config.log"
echo "Training Steps: ${STEPS}" >> "${OUTPUT_DIR}/config.log"
echo "Batch Size: ${BATCH_SIZE}" >> "${OUTPUT_DIR}/config.log"
echo "Max New Tokens: ${MAX_NEW_TOKENS}" >> "${OUTPUT_DIR}/config.log"
echo "Device: MPS (Apple M4 Max)" >> "${OUTPUT_DIR}/config.log"

# Print training configuration
echo "==========================================="
echo "Training Configuration:"
echo "Creator Model: ${CREATOR_MODEL}"
echo "Judge Model: ${JUDGE_MODEL}"
echo "Training Steps: ${STEPS}"
echo "Batch Size: ${BATCH_SIZE}"
echo "Max New Tokens: ${MAX_NEW_TOKENS}"
echo "Output Directory: ${OUTPUT_DIR}"
echo "==========================================="
echo

# Confirm start
read -p "Ready to start training? (y/n): " confirm
if [[ "$confirm" != "y" && "$confirm" != "Y" ]]; then
  echo "Training cancelled."
  exit 0
fi

# Start training
echo
echo "Starting GALM advanced training at $(date)"
echo

# Run the PPO with KL training script
python3 run_ppo_with_kl.py \
  --creator_model "${CREATOR_MODEL}" \
  --judge_model "${JUDGE_MODEL}" \
  --steps ${STEPS} \
  --batch_size ${BATCH_SIZE} \
  --mini_batch_size $((BATCH_SIZE / 2)) \
  --creator_lr 1e-5 \
  --judge_lr 3e-5 \
  --max_new_tokens ${MAX_NEW_TOKENS} \
  --temperature 0.9 \
  --dataset_size 300 \
  --clip_ratio 0.2 \
  --target_kl 0.01 \
  --entropy_weight 0.02 \
  --value_coef 0.5 \
  --ppo_epochs 3 \
  --kl_weight 0.05 \
  --eval_interval ${EVAL_INTERVAL} \
  --save_interval ${SAVE_INTERVAL} \
  --judge_update_interval 5 \
  --use_mps \
  --precision fp16 \
  --seed 42 \
  --output_dir "${OUTPUT_DIR}"

# Check if training completed successfully
if [ $? -eq 0 ]; then
  echo
  echo "==========================================="
  echo "GALM training completed successfully at $(date)"
  echo "Results available in: ${OUTPUT_DIR}"
  echo "==========================================="
  
  # Generate examples using the trained model
  echo
  echo "Generating examples with trained model..."
  
  # Find the last checkpoint directory
  LAST_CHECKPOINT=$(find "${OUTPUT_DIR}" -type d -name "checkpoint_*" | sort -V | tail -n 1)
  
  if [ -n "$LAST_CHECKPOINT" ]; then
    CREATOR_PATH="${LAST_CHECKPOINT}/kl_creator"
    
    # Run example generation
    python3 -c "
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

# Load trained model
model_path = '${CREATOR_PATH}'
print(f'Loading model from {model_path}')
model = AutoModelForCausalLM.from_pretrained(model_path)
tokenizer = AutoTokenizer.from_pretrained(model_path)

# Set device - prefer MPS on Apple Silicon
device = torch.device('mps') if torch.backends.mps.is_available() else torch.device('cpu')
model = model.to(device)

# Generate examples
prompts = [
    'Write a creative sentence about nature: ',
    'Compose a line of poetry about time: ',
    'Create a metaphor about knowledge: ',
    'Write a wise saying about patience: '
]

print('\nGenerated examples:')
print('==================')
for prompt in prompts:
    input_ids = tokenizer(prompt, return_tensors='pt').input_ids.to(device)
    outputs = model.generate(
        input_ids=input_ids,
        max_new_tokens=${MAX_NEW_TOKENS},
        temperature=0.9,
        do_sample=True,
        top_p=0.92,
        num_return_sequences=1
    )
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f'\nPrompt: {prompt}')
    print(f'Generated: {generated_text}')

print('\nExamples saved to ${OUTPUT_DIR}/examples.txt')

# Save examples to file
with open('${OUTPUT_DIR}/examples.txt', 'w') as f:
    f.write('GALM Generated Examples\n')
    f.write('=====================\n\n')
    for prompt in prompts:
        input_ids = tokenizer(prompt, return_tensors='pt').input_ids.to(device)
        outputs = model.generate(
            input_ids=input_ids,
            max_new_tokens=${MAX_NEW_TOKENS},
            temperature=0.9,
            do_sample=True,
            top_p=0.92,
            num_return_sequences=1
        )
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        f.write(f'Prompt: {prompt}\n')
        f.write(f'Generated: {generated_text}\n\n')
"
  else
    echo "No checkpoint found. Skipping example generation."
  fi
else
  echo
  echo "==========================================="
  echo "GALM training encountered an error."
  echo "Check logs for details."
  echo "==========================================="
fi 