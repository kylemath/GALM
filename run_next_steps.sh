#!/bin/bash
# GALM Project - Next Steps Runner
# This script provides commands for running the next steps of the GALM project
# following the implementation of advanced RL techniques for training the Creator model.

echo "================================================================"
echo "GALM Project - Next Steps Runner"
echo "This script helps you run the next phases of the GALM project"
echo "================================================================"
echo ""

# Create results directory if it doesn't exist
mkdir -p results

# Function to display a menu option
show_option() {
    echo "[$1] $2"
    echo "    $3"
    echo ""
}

# Display the menu
echo "Choose an option to run:"
echo ""
show_option 1 "Small-Scale Experiment (Basic REINFORCE)" "Run the basic small-scale experiment to validate the core concept"
show_option 2 "Advanced Training with Entropy Bonuses" "Run training with entropy bonuses to encourage exploration"
show_option 3 "Advanced Training with KL Regularization" "Run training with KL penalties to prevent mode collapse"
show_option 4 "Advanced Training with PPO" "Run training with Proximal Policy Optimization"
show_option 5 "Advanced Training with Hybrid Approach" "Run training with a combination of techniques"
show_option 6 "Compare Training Methods" "Compare the performance of different training methods"
show_option 7 "Run All Experiments (Long Running)" "Queue all training methods to run sequentially"
show_option 8 "Prepare for Full-Scale Training" "Set up for full-scale training on larger models and datasets"
show_option q "Quit" "Exit this script"

# Read user choice
read -p "Enter your choice: " choice
echo ""

# Execute based on choice
case $choice in
    1)
        echo "Running Small-Scale Experiment with Basic REINFORCE..."
        echo "This will train a small Creator and Judge model using the REINFORCE algorithm."
        echo "Results will be saved to results/small_scale/"
        echo ""
        python small_scale_experiment.py \
            --creator "facebook/opt-125m" \
            --judge "facebook/opt-125m" \
            --steps 100 \
            --batch_size 4 \
            --output_dir "results/small_scale"
        ;;
    2)
        echo "Running Advanced Training with Entropy Bonuses..."
        echo "This adds entropy bonuses to encourage exploration and prevent mode collapse."
        echo "Results will be saved to results/advanced_training_entropy/"
        echo ""
        python -m training.run_full_galm_training \
            --method entropy \
            --creator "facebook/opt-125m" \
            --judge "facebook/opt-125m" \
            --steps 200 \
            --batch_size 8 \
            --creator_lr 2e-5 \
            --judge_lr 1e-5 \
            --entropy_weight 0.01 \
            --output_dir "results/advanced_training"
        ;;
    3)
        echo "Running Advanced Training with KL Regularization..."
        echo "This adds KL divergence penalties to prevent the Creator from straying too far from a reference model."
        echo "Results will be saved to results/advanced_training_kl/"
        echo ""
        python -m training.run_full_galm_training \
            --method kl \
            --creator "facebook/opt-125m" \
            --judge "facebook/opt-125m" \
            --steps 200 \
            --batch_size 8 \
            --creator_lr 2e-5 \
            --judge_lr 1e-5 \
            --kl_weight 0.02 \
            --output_dir "results/advanced_training"
        ;;
    4)
        echo "Running Advanced Training with PPO..."
        echo "This implements Proximal Policy Optimization for more stable and efficient training."
        echo "Results will be saved to results/advanced_training_ppo/"
        echo ""
        python -m training.run_full_galm_training \
            --method ppo \
            --creator "facebook/opt-125m" \
            --judge "facebook/opt-125m" \
            --steps 200 \
            --batch_size 8 \
            --creator_lr 2e-5 \
            --judge_lr 1e-5 \
            --ppo_epochs 4 \
            --output_dir "results/advanced_training"
        ;;
    5)
        echo "Running Advanced Training with Hybrid Approach..."
        echo "This combines multiple techniques (KL regularization and entropy bonuses) for optimal performance."
        echo "Results will be saved to results/advanced_training_hybrid/"
        echo ""
        python -m training.run_full_galm_training \
            --method hybrid \
            --creator "facebook/opt-125m" \
            --judge "facebook/opt-125m" \
            --steps 200 \
            --batch_size 8 \
            --creator_lr 2e-5 \
            --judge_lr 1e-5 \
            --entropy_weight 0.01 \
            --kl_weight 0.02 \
            --output_dir "results/advanced_training"
        ;;
    6)
        echo "Comparing Training Methods..."
        echo "This compares the performance of different training methods by generating text from each model."
        echo "Note: You need to have run at least two different training methods first."
        echo "Results will be saved to results/method_comparison/"
        echo ""
        
        # Check if the checkpoint directories exist
        ppo_checkpoint="results/advanced_training_ppo/checkpoint_100/creator"
        entropy_checkpoint="results/advanced_training_entropy/checkpoint_100/creator" 
        kl_checkpoint="results/advanced_training_kl/checkpoint_100/creator"
        hybrid_checkpoint="results/advanced_training_hybrid/checkpoint_100/creator"
        judge_checkpoint="results/advanced_training_ppo/checkpoint_100/judge"
        
        # Build the command with available checkpoints
        command="python -m evaluation.compare_methods"
        args=""
        
        if [ -d "$ppo_checkpoint" ]; then
            args="$args --ppo_checkpoint $ppo_checkpoint"
        fi
        
        if [ -d "$entropy_checkpoint" ]; then
            args="$args --entropy_checkpoint $entropy_checkpoint"
        fi
        
        if [ -d "$kl_checkpoint" ]; then
            args="$args --kl_checkpoint $kl_checkpoint"
        fi
        
        if [ -d "$hybrid_checkpoint" ]; then
            args="$args --hybrid_checkpoint $hybrid_checkpoint"
        fi
        
        if [ -d "$judge_checkpoint" ]; then
            args="$args --judge $judge_checkpoint"
        fi
        
        if [ -z "$args" ]; then
            echo "Error: No trained models found. Please run at least one training method first."
        else
            full_command="$command $args --output_dir results/method_comparison"
            echo "Running: $full_command"
            $full_command
        fi
        ;;
    7)
        echo "Running All Experiments Sequentially..."
        echo "This will run all training methods one after another. This will take a long time!"
        echo ""
        
        # Run small-scale experiment
        echo "Starting Small-Scale Experiment..."
        python small_scale_experiment.py \
            --creator "facebook/opt-125m" \
            --judge "facebook/opt-125m" \
            --steps 100 \
            --batch_size 4 \
            --output_dir "results/small_scale"
        
        # Run entropy training
        echo "Starting Advanced Training with Entropy Bonuses..."
        python -m training.run_full_galm_training \
            --method entropy \
            --creator "facebook/opt-125m" \
            --judge "facebook/opt-125m" \
            --steps 200 \
            --batch_size 8 \
            --creator_lr 2e-5 \
            --judge_lr 1e-5 \
            --entropy_weight 0.01 \
            --output_dir "results/advanced_training"
        
        # Run KL training
        echo "Starting Advanced Training with KL Regularization..."
        python -m training.run_full_galm_training \
            --method kl \
            --creator "facebook/opt-125m" \
            --judge "facebook/opt-125m" \
            --steps 200 \
            --batch_size 8 \
            --creator_lr 2e-5 \
            --judge_lr 1e-5 \
            --kl_weight 0.02 \
            --output_dir "results/advanced_training"
        
        # Run PPO training
        echo "Starting Advanced Training with PPO..."
        python -m training.run_full_galm_training \
            --method ppo \
            --creator "facebook/opt-125m" \
            --judge "facebook/opt-125m" \
            --steps 200 \
            --batch_size 8 \
            --creator_lr 2e-5 \
            --judge_lr 1e-5 \
            --ppo_epochs 4 \
            --output_dir "results/advanced_training"
        
        # Run hybrid training
        echo "Starting Advanced Training with Hybrid Approach..."
        python -m training.run_full_galm_training \
            --method hybrid \
            --creator "facebook/opt-125m" \
            --judge "facebook/opt-125m" \
            --steps 200 \
            --batch_size 8 \
            --creator_lr 2e-5 \
            --judge_lr 1e-5 \
            --entropy_weight 0.01 \
            --kl_weight 0.02 \
            --output_dir "results/advanced_training"
        
        # Compare all methods
        echo "Comparing All Training Methods..."
        python -m evaluation.compare_methods \
            --ppo_checkpoint "results/advanced_training_ppo/checkpoint_100/creator" \
            --entropy_checkpoint "results/advanced_training_entropy/checkpoint_100/creator" \
            --kl_checkpoint "results/advanced_training_kl/checkpoint_100/creator" \
            --hybrid_checkpoint "results/advanced_training_hybrid/checkpoint_100/creator" \
            --judge "results/advanced_training_ppo/checkpoint_100/judge" \
            --output_dir "results/method_comparison"
        ;;
    8)
        echo "Preparing for Full-Scale Training..."
        echo "This will set up for full-scale training on larger models and datasets."
        echo ""
        
        # Create directories for full-scale training
        mkdir -p data/full_scale
        mkdir -p models/full_scale
        mkdir -p results/full_scale
        
        # Display instructions for next steps
        echo "Preparation complete. For full-scale training, follow these steps:"
        echo ""
        echo "1. Download a larger dataset:"
        echo "   python -m setup.download_dataset --dataset \"allenai/c4\" --subset \"en\" --output_dir \"data/full_scale\""
        echo ""
        echo "2. Preprocess the dataset:"
        echo "   python -m training.data.preprocessing --dataset_path \"data/full_scale\" --output_dir \"data/full_scale/processed\""
        echo ""
        echo "3. Download larger models:"
        echo "   python -m setup.setup_models --creator \"facebook/opt-1.3b\" --judge \"facebook/opt-1.3b\" --output_dir \"models/full_scale\""
        echo ""
        echo "4. Run full-scale training with the best method (e.g., hybrid):"
        echo "   python -m training.run_full_galm_training \\"
        echo "       --method hybrid \\"
        echo "       --creator \"models/full_scale/creator\" \\"
        echo "       --judge \"models/full_scale/judge\" \\"
        echo "       --steps 1000 \\"
        echo "       --batch_size 16 \\"
        echo "       --creator_lr 1e-5 \\"
        echo "       --judge_lr 5e-5 \\"
        echo "       --entropy_weight 0.01 \\"
        echo "       --kl_weight 0.02 \\"
        echo "       --output_dir \"results/full_scale\" \\"
        echo "       --use_custom_dataset \\"
        echo "       --dataset_path \"data/full_scale/processed\""
        ;;
    q|Q)
        echo "Exiting..."
        exit 0
        ;;
    *)
        echo "Invalid option. Please try again."
        ;;
esac

echo ""
echo "Done. Run this script again to try other options." 