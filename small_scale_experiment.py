#!/usr/bin/env python3
import os
import json
import argparse
import random
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

class ProverbDataset(Dataset):
    """Simple dataset of common English proverbs and sentences"""
    
    def __init__(self, tokenizer, max_length=32):
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Common proverbs and sentences for the experiment
        self.proverbs = [
            "A bird in the hand is worth two in the bush.",
            "Actions speak louder than words.",
            "All that glitters is not gold.",
            "Don't count your chickens before they hatch.",
            "The early bird catches the worm.",
            "The pen is mightier than the sword.",
            "Time and tide wait for no man.",
            "You can't teach an old dog new tricks.",
            "A journey of a thousand miles begins with a single step.",
            "Where there's a will, there's a way.",
            "Better late than never.",
            "Don't put all your eggs in one basket.",
            "Rome wasn't built in a day.",
            "The apple doesn't fall far from the tree.",
            "You can't judge a book by its cover.",
            "Honesty is the best policy.",
            "Practice makes perfect.",
            "Two wrongs don't make a right.",
            "When in Rome, do as the Romans do.",
            "The grass is always greener on the other side."
        ]
    
    def __len__(self):
        return len(self.proverbs)
    
    def __getitem__(self, idx):
        return self.proverbs[idx]
    
    def get_batch_tokenized(self, indices):
        texts = [self.proverbs[i] for i in indices]
        encoding = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=self.max_length)
        return encoding

def set_seed(seed):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

class SmallScaleExperiment:
    def __init__(self, creator_model, judge_model, output_dir="results/small_scale", device=None):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Set up Creator model and tokenizer
        self.creator_tokenizer = AutoTokenizer.from_pretrained(creator_model)
        self.creator_model = AutoModelForCausalLM.from_pretrained(
            creator_model, 
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
        ).to(self.device)
        
        # Set up Judge model and tokenizer
        self.judge_tokenizer = AutoTokenizer.from_pretrained(judge_model)
        self.judge_model = AutoModelForCausalLM.from_pretrained(
            judge_model,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
        ).to(self.device)
        
        # Create output directory
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Initialize metrics tracking
        self.metrics = {
            "creator_rewards": [],
            "judge_loss": [],
            "judge_accuracy": [],
            "samples": {}
        }
    
    def train(self, dataset, steps=100, batch_size=4, lr_creator=5e-5, lr_judge=1e-5, save_interval=10):
        """Run the adversarial training loop"""
        
        # Prepare optimizers
        creator_optimizer = torch.optim.Adam(self.creator_model.parameters(), lr=lr_creator)
        judge_optimizer = torch.optim.Adam(self.judge_model.parameters(), lr=lr_judge)
        
        # Arrays to store samples for visualization
        sample_indices = [steps//4, steps//2, 3*steps//4, steps-1]  # Save samples at these steps
        
        # Training loop
        for step in tqdm(range(steps)):
            # 1. Train the Judge
            judge_loss, judge_acc = self._train_judge_step(dataset, batch_size, judge_optimizer)
            
            # 2. Train the Creator
            creator_reward = self._train_creator_step(dataset, batch_size, creator_optimizer)
            
            # Track metrics
            self.metrics["creator_rewards"].append(creator_reward)
            self.metrics["judge_loss"].append(judge_loss)
            self.metrics["judge_accuracy"].append(judge_acc)
            
            # Log progress
            if (step + 1) % 5 == 0:
                print(f"Step {step+1}/{steps} - Creator Reward: {creator_reward:.4f}, "
                      f"Judge Loss: {judge_loss:.4f}, Judge Accuracy: {judge_acc:.4f}")
            
            # Save samples at specified intervals
            if step in sample_indices:
                generated_texts = self._generate_samples(n=3)
                self.metrics["samples"][f"step_{step+1}"] = generated_texts
            
            # Save checkpoint
            if (step + 1) % save_interval == 0:
                self._save_checkpoint(step + 1)
        
        # Save final results and visualizations
        self._save_final_results()
        self._plot_metrics()
    
    def _train_judge_step(self, dataset, batch_size, optimizer):
        """Train the Judge model for one step"""
        self.judge_model.train()
        self.creator_model.eval()
        
        # Get a batch of real examples
        indices = random.sample(range(len(dataset)), batch_size)
        real_texts = [dataset[i] for i in indices]
        
        # Generate fake examples using the Creator
        fake_texts = []
        for _ in range(batch_size):
            # Generate text
            input_ids = self.creator_tokenizer("Generate a proverb:", return_tensors="pt").input_ids.to(self.device)
            output = self.creator_model.generate(
                input_ids, 
                max_length=32, 
                temperature=0.9, 
                do_sample=True,
                pad_token_id=self.creator_tokenizer.eos_token_id
            )
            text = self.creator_tokenizer.decode(output[0], skip_special_tokens=True)
            fake_texts.append(text)
        
        # Combine real and fake texts with labels
        all_texts = real_texts + fake_texts
        labels = torch.cat([
            torch.ones(batch_size, dtype=torch.long),  # 1 for real
            torch.zeros(batch_size, dtype=torch.long)  # 0 for fake
        ]).to(self.device)
        
        # Shuffle texts and labels
        combined = list(zip(all_texts, labels))
        random.shuffle(combined)
        shuffled_texts, shuffled_labels = zip(*combined)
        
        # Tokenize texts
        inputs = self.judge_tokenizer(
            ["Judge if this is a genuine proverb: " + text for text in shuffled_texts],
            return_tensors="pt",
            padding=True,
            truncation=True
        ).to(self.device)
        
        # Forward pass through Judge
        optimizer.zero_grad()
        outputs = self.judge_model(**inputs, labels=inputs.input_ids)
        loss = outputs.loss
        
        # Compute accuracy (simplified for this experiment)
        predictions = torch.argmax(outputs.logits[:, -1, :], dim=-1) == self.judge_tokenizer.encode("1")[0]
        accuracy = (predictions == shuffled_labels).float().mean().item()
        
        # Backward pass and optimize
        loss.backward()
        optimizer.step()
        
        return loss.item(), accuracy
    
    def _train_creator_step(self, dataset, batch_size, optimizer):
        """Train the Creator model for one step"""
        self.creator_model.train()
        self.judge_model.eval()
        
        # Generate texts from Creator
        optimizer.zero_grad()
        total_reward = 0
        
        for _ in range(batch_size):
            # Generate text with Creator
            input_ids = self.creator_tokenizer("Generate a proverb:", return_tensors="pt").input_ids.to(self.device)
            
            # Generate with gradient tracking
            outputs = self.creator_model(input_ids)
            logits = outputs.logits
            
            # Sample from logits (simplified)
            probs = torch.softmax(logits[:, -1, :], dim=-1)
            sampled_tokens = torch.multinomial(probs, num_samples=20)
            
            # Get text representation
            sampled_text = self.creator_tokenizer.decode(sampled_tokens[0], skip_special_tokens=True)
            
            # Get reward from Judge
            judge_input = self.judge_tokenizer(
                f"Judge if this is a genuine proverb: {sampled_text}",
                return_tensors="pt"
            ).to(self.device)
            
            with torch.no_grad():
                judge_output = self.judge_model(**judge_input)
                judge_logits = judge_output.logits
                
                # Compute reward (higher if Judge predicts "real")
                reward = torch.softmax(judge_logits[:, -1, :], dim=-1)[:, self.judge_tokenizer.encode("1")[0]]
                total_reward += reward.item()
                
                # Use reward as a loss for the Creator
                policy_loss = -torch.log(probs.gather(1, sampled_tokens[0].unsqueeze(1))).mean() * reward
                policy_loss.backward()
        
        # Update Creator weights
        optimizer.step()
        
        return total_reward / batch_size
    
    def _generate_samples(self, n=3):
        """Generate sample texts from current Creator state"""
        self.creator_model.eval()
        samples = []
        
        for _ in range(n):
            input_ids = self.creator_tokenizer("Generate a proverb:", return_tensors="pt").input_ids.to(self.device)
            output = self.creator_model.generate(
                input_ids, 
                max_length=32, 
                temperature=0.9, 
                do_sample=True,
                pad_token_id=self.creator_tokenizer.eos_token_id
            )
            text = self.creator_tokenizer.decode(output[0], skip_special_tokens=True)
            samples.append(text)
        
        return samples
    
    def _save_checkpoint(self, step):
        """Save model checkpoint"""
        checkpoint_dir = os.path.join(self.output_dir, f"checkpoint_{step}")
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Save models
        self.creator_model.save_pretrained(os.path.join(checkpoint_dir, "creator"))
        self.judge_model.save_pretrained(os.path.join(checkpoint_dir, "judge"))
        
        # Save tokenizers
        self.creator_tokenizer.save_pretrained(os.path.join(checkpoint_dir, "creator"))
        self.judge_tokenizer.save_pretrained(os.path.join(checkpoint_dir, "judge"))
        
        # Save current metrics
        with open(os.path.join(checkpoint_dir, "metrics.json"), "w") as f:
            json.dump(self.metrics, f, indent=2)
    
    def _save_final_results(self):
        """Save final results to output directory"""
        with open(os.path.join(self.output_dir, "final_results.json"), "w") as f:
            json.dump(self.metrics, f, indent=2)
    
    def _plot_metrics(self):
        """Plot training metrics"""
        plt.figure(figsize=(15, 10))
        
        # Plot Creator rewards
        plt.subplot(3, 1, 1)
        plt.plot(self.metrics["creator_rewards"])
        plt.title("Creator Rewards")
        plt.xlabel("Step")
        plt.ylabel("Reward")
        
        # Plot Judge loss
        plt.subplot(3, 1, 2)
        plt.plot(self.metrics["judge_loss"])
        plt.title("Judge Loss")
        plt.xlabel("Step")
        plt.ylabel("Loss")
        
        # Plot Judge accuracy
        plt.subplot(3, 1, 3)
        plt.plot(self.metrics["judge_accuracy"])
        plt.title("Judge Accuracy")
        plt.xlabel("Step")
        plt.ylabel("Accuracy")
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "metrics.png"))
        plt.close()

def main():
    parser = argparse.ArgumentParser(description="Small-scale adversarial training experiment")
    parser.add_argument("--creator", type=str, default="facebook/opt-125m", help="Creator model name or path")
    parser.add_argument("--judge", type=str, default="facebook/opt-125m", help="Judge model name or path")
    parser.add_argument("--steps", type=int, default=100, help="Number of training steps")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size for training")
    parser.add_argument("--output_dir", type=str, default="results/small_scale", help="Output directory")
    parser.add_argument("--lr_creator", type=float, default=5e-5, help="Learning rate for Creator")
    parser.add_argument("--lr_judge", type=float, default=1e-5, help="Learning rate for Judge")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()
    
    # Set random seed
    set_seed(args.seed)
    
    # Initialize experiment
    print(f"Initializing experiment with Creator: {args.creator}, Judge: {args.judge}")
    experiment = SmallScaleExperiment(
        creator_model=args.creator,
        judge_model=args.judge,
        output_dir=args.output_dir
    )
    
    # Create dataset
    dataset = ProverbDataset(experiment.creator_tokenizer)
    print(f"Created dataset with {len(dataset)} examples")
    
    # Run training
    print(f"Starting training for {args.steps} steps with batch size {args.batch_size}")
    experiment.train(
        dataset=dataset,
        steps=args.steps,
        batch_size=args.batch_size,
        lr_creator=args.lr_creator,
        lr_judge=args.lr_judge
    )
    
    print(f"Experiment completed. Results saved to {args.output_dir}")

if __name__ == "__main__":
    main() 