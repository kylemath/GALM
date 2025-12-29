#!/usr/bin/env python3
"""
Visualize Co-Evolutionary Dynamics

Create plots showing how language evolves over 10,000 steps:
- Word usage over time
- Attractor patterns
- Surprise dynamics
- Sample diversity
"""

import json
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from pathlib import Path
import re

import logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_data(data_dir="results/mutual_novelty_extended"):
    """Load training data."""
    with open(f"{data_dir}/training_metrics.json") as f:
        metrics = json.load(f)
    
    with open(f"{data_dir}/samples_over_time.json") as f:
        samples = json.load(f)
    
    return metrics, samples


def extract_words(text):
    """Extract words from text."""
    # Remove prompt if present
    words = re.findall(r'\b\w+\b', text.lower())
    return words


def analyze_word_usage(samples):
    """Analyze how word usage changes over time."""
    
    word_usage_a = []
    word_usage_b = []
    
    for checkpoint in samples:
        step = checkpoint["step"]
        
        # Model A words
        words_a = []
        for sample in checkpoint["samples"]["model_a"]:
            words_a.extend(extract_words(sample["text"]))
        
        # Model B words
        words_b = []
        for sample in checkpoint["samples"]["model_b"]:
            words_b.extend(extract_words(sample["text"]))
        
        word_usage_a.append({
            "step": step,
            "vocab_size": len(set(words_a)),
            "total_words": len(words_a),
            "top_words": Counter(words_a).most_common(10)
        })
        
        word_usage_b.append({
            "step": step,
            "vocab_size": len(set(words_b)),
            "total_words": len(words_b),
            "top_words": Counter(words_b).most_common(10)
        })
    
    return word_usage_a, word_usage_b


def plot_surprise_dynamics(metrics, output_dir="results/mutual_novelty_extended"):
    """Plot how surprise evolves."""
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    steps = metrics["steps"]
    
    # Surprise over time
    axes[0].plot(steps, metrics["a_surprise"], label="Model A", alpha=0.7, linewidth=0.5)
    axes[0].plot(steps, metrics["b_surprise"], label="Model B", alpha=0.7, linewidth=0.5)
    
    # Add rolling average
    window = 100
    if len(steps) > window:
        a_smooth = np.convolve(metrics["a_surprise"], np.ones(window)/window, mode='valid')
        b_smooth = np.convolve(metrics["b_surprise"], np.ones(window)/window, mode='valid')
        steps_smooth = steps[window-1:]
        axes[0].plot(steps_smooth, a_smooth, label="Model A (smooth)", linewidth=2)
        axes[0].plot(steps_smooth, b_smooth, label="Model B (smooth)", linewidth=2)
    
    axes[0].set_xlabel("Training Step")
    axes[0].set_ylabel("Surprise Score")
    axes[0].set_title("Surprise Dynamics: How Novel Is Each Model to the Other?")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Combined surprise (system exploration)
    combined = [(a + b) / 2 for a, b in zip(metrics["a_surprise"], metrics["b_surprise"])]
    axes[1].plot(steps, combined, alpha=0.5, linewidth=0.5, color='purple')
    
    if len(steps) > window:
        combined_smooth = np.convolve(combined, np.ones(window)/window, mode='valid')
        axes[1].plot(steps_smooth, combined_smooth, linewidth=2, color='purple', label='Average Surprise (smooth)')
    
    axes[1].set_xlabel("Training Step")
    axes[1].set_ylabel("Average Surprise")
    axes[1].set_title("System Novelty: Are Models Finding New Attractors?")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/surprise_dynamics.png", dpi=300)
    logger.info(f"Saved: {output_dir}/surprise_dynamics.png")
    plt.close()


def plot_vocabulary_evolution(word_usage_a, word_usage_b, output_dir="results/mutual_novelty_extended"):
    """Plot vocabulary diversity over time."""
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    steps_a = [w["step"] for w in word_usage_a]
    vocab_a = [w["vocab_size"] for w in word_usage_a]
    
    steps_b = [w["step"] for w in word_usage_b]
    vocab_b = [w["vocab_size"] for w in word_usage_b]
    
    # Vocabulary size
    axes[0].plot(steps_a, vocab_a, marker='o', label="Model A", linewidth=2)
    axes[0].plot(steps_b, vocab_b, marker='s', label="Model B", linewidth=2)
    axes[0].set_xlabel("Training Step")
    axes[0].set_ylabel("Unique Words per Sample Set")
    axes[0].set_title("Vocabulary Diversity: Are Models Escaping Repetition?")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Type-token ratio (diversity)
    ttr_a = [w["vocab_size"] / max(w["total_words"], 1) for w in word_usage_a]
    ttr_b = [w["vocab_size"] / max(w["total_words"], 1) for w in word_usage_b]
    
    axes[1].plot(steps_a, ttr_a, marker='o', label="Model A", linewidth=2)
    axes[1].plot(steps_b, ttr_b, marker='s', label="Model B", linewidth=2)
    axes[1].set_xlabel("Training Step")
    axes[1].set_ylabel("Type-Token Ratio")
    axes[1].set_title("Lexical Diversity: Higher = Less Repetitive")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/vocabulary_evolution.png", dpi=300)
    logger.info(f"Saved: {output_dir}/vocabulary_evolution.png")
    plt.close()


def plot_attractor_analysis(samples, output_dir="results/mutual_novelty_extended"):
    """Analyze attractor patterns over time."""
    
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    
    # Track most common words at each checkpoint
    dominant_words_a = []
    dominant_words_b = []
    
    for checkpoint in samples:
        step = checkpoint["step"]
        
        # Model A
        words_a = []
        for sample in checkpoint["samples"]["model_a"]:
            words_a.extend(extract_words(sample["text"]))
        
        if words_a:
            most_common_a = Counter(words_a).most_common(1)[0]
            dominant_words_a.append({
                "step": step,
                "word": most_common_a[0],
                "frequency": most_common_a[1] / len(words_a)
            })
        
        # Model B
        words_b = []
        for sample in checkpoint["samples"]["model_b"]:
            words_b.extend(extract_words(sample["text"]))
        
        if words_b:
            most_common_b = Counter(words_b).most_common(1)[0]
            dominant_words_b.append({
                "step": step,
                "word": most_common_b[0],
                "frequency": most_common_b[1] / len(words_b)
            })
    
    # Plot dominant word frequency (attractor strength)
    steps_a = [d["step"] for d in dominant_words_a]
    freq_a = [d["frequency"] for d in dominant_words_a]
    
    steps_b = [d["step"] for d in dominant_words_b]
    freq_b = [d["frequency"] for d in dominant_words_b]
    
    axes[0].plot(steps_a, freq_a, marker='o', label="Model A", linewidth=2)
    axes[0].plot(steps_b, freq_b, marker='s', label="Model B", linewidth=2)
    axes[0].set_xlabel("Training Step")
    axes[0].set_ylabel("Most Common Word Frequency")
    axes[0].set_title("Attractor Strength: Higher = Stuck in Loop")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Show word changes
    axes[1].text(0.05, 0.95, "Dominant Word Evolution", transform=axes[1].transAxes,
                fontsize=14, fontweight='bold', va='top')
    
    y_pos = 0.85
    for i, (d_a, d_b) in enumerate(zip(dominant_words_a[:10], dominant_words_b[:10])):
        text = f"Step {d_a['step']:5d}: A='{d_a['word']}' ({d_a['frequency']:.2f}), B='{d_b['word']}' ({d_b['frequency']:.2f})"
        axes[1].text(0.05, y_pos, text, transform=axes[1].transAxes,
                    fontsize=10, family='monospace')
        y_pos -= 0.08
    
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/attractor_analysis.png", dpi=300)
    logger.info(f"Saved: {output_dir}/attractor_analysis.png")
    plt.close()


def create_evolution_report(metrics, samples, output_dir="results/mutual_novelty_extended"):
    """Create text report of evolution."""
    
    report = []
    report.append("="*60)
    report.append("CO-EVOLUTIONARY DYNAMICS REPORT")
    report.append("="*60)
    report.append(f"\nTotal steps: {len(metrics['steps'])}")
    report.append(f"Checkpoints: {len(samples)}")
    report.append("")
    
    # Surprise trajectory
    surprises = [(a + b)/2 for a, b in zip(metrics["a_surprise"], metrics["b_surprise"])]
    report.append("SURPRISE TRAJECTORY:")
    report.append(f"  Start: {np.mean(surprises[:100]):.4f}")
    report.append(f"  Middle: {np.mean(surprises[len(surprises)//2:len(surprises)//2+100]):.4f}")
    report.append(f"  End: {np.mean(surprises[-100:]):.4f}")
    report.append("")
    
    # Language evolution
    if len(samples) >= 3:
        report.append("LANGUAGE EVOLUTION:")
        report.append("")
        
        for i, label in [(0, "EARLY"), (len(samples)//2, "MIDDLE"), (-1, "LATE")]:
            checkpoint = samples[i]
            report.append(f"{label} (Step {checkpoint['step']}):")
            report.append(f"  Model A: {checkpoint['samples']['model_a'][0]['text'][:120]}")
            report.append(f"  Model B: {checkpoint['samples']['model_b'][0]['text'][:120]}")
            report.append("")
    
    report_text = "\n".join(report)
    
    with open(f"{output_dir}/evolution_report.txt", "w") as f:
        f.write(report_text)
    
    logger.info(f"Saved: {output_dir}/evolution_report.txt")
    print("\n" + report_text)


def main():
    logger.info("Loading data...")
    metrics, samples = load_data()
    
    logger.info("Analyzing word usage...")
    word_usage_a, word_usage_b = analyze_word_usage(samples)
    
    logger.info("Creating visualizations...")
    plot_surprise_dynamics(metrics)
    plot_vocabulary_evolution(word_usage_a, word_usage_b)
    plot_attractor_analysis(samples)
    
    logger.info("Generating report...")
    create_evolution_report(metrics, samples)
    
    logger.info("\nDone! Check results/mutual_novelty_extended/ for plots and report")


if __name__ == "__main__":
    main()

