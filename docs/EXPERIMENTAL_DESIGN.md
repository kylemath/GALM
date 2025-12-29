# GALM Experimental Design for Publication

## Research Question

**Primary**: Can adversarial co-evolution between a Creator LLM and Judge LLM improve the diversity and creativity of text generation compared to baseline models?

**Secondary**: Is the improvement specifically due to the adversarial co-evolution, or would any training signal produce similar results?

---

## Experimental Conditions

### Condition Matrix

| Condition | Creator Trained? | Judge Trained? | Reward Source | Purpose |
|-----------|------------------|----------------|---------------|---------|
| **Baseline** | ❌ | ❌ | N/A | Untrained reference |
| **Random Reward** | ✅ (RL) | ❌ | Random numbers | Control: Is any signal enough? |
| **Standard Finetune** | ✅ (SFT) | ❌ | Cross-entropy | Control: Is RL needed? |
| **Static Judge** | ✅ (RL) | ❌ | Frozen pretrained | Control: Is co-evolution needed? |
| **GALM** | ✅ (RL) | ✅ | Learned judge | Full adversarial system |

### What Each Comparison Tells Us

```
If GALM >> Random Reward:
  → The adversarial signal carries meaningful information
  → Not just ANY training improves diversity

If GALM >> Standard Finetune:
  → RL with adversarial rewards provides unique benefits
  → Beyond what supervised learning can achieve

If GALM >> Static Judge:
  → The co-evolution is important
  → A fixed reward function is insufficient

If GALM ≈ All Controls:
  → Adversarial training may not provide unique benefits
  → Reconsider the approach
```

---

## Statistical Rigor Requirements

### Minimum Sample Size

For statistical significance at α=0.05 with 80% power:
- **N ≥ 30** independent runs per condition (rule of thumb)
- Each run uses a different random seed
- Report **mean ± standard deviation**

### Statistical Tests

1. **Primary**: Independent samples t-test (parametric)
2. **Secondary**: Mann-Whitney U test (non-parametric)
3. **Effect Size**: Cohen's d
4. **Multiple Comparisons**: Bonferroni correction or False Discovery Rate

### Effect Size Interpretation (Cohen's d)

| |d| | Interpretation |
|-----|----------------|
| < 0.2 | Negligible |
| 0.2 - 0.5 | Small |
| 0.5 - 0.8 | Medium |
| > 0.8 | Large |

---

## Evaluation Metrics

### 1. Lexical Diversity

| Metric | Description | Higher = Better? |
|--------|-------------|------------------|
| **Distinct-1** | Unique unigrams / total | ✅ |
| **Distinct-2** | Unique bigrams / total | ✅ |
| **TTR** | Type-token ratio | ✅ |
| **Entropy** | Vocabulary entropy | ✅ |

### 2. Semantic Diversity

| Metric | Description | Higher = Better? |
|--------|-------------|------------------|
| **Self-BLEU** | Average BLEU between samples | ❌ (lower = more diverse) |
| **Semantic Distance** | Mean pairwise embedding distance | ✅ |
| **Cluster Coverage** | Semantic space coverage | ✅ |

### 3. Quality

| Metric | Description |
|--------|-------------|
| **Perplexity** | Fluency (lower is more fluent) |
| **Human Evaluation** | Gold standard (creativity, quality) |

---

## Paper Structure

### 1. Abstract (150 words)
- Problem: Creative text generation lacks diversity
- Approach: Adversarial co-evolution of Creator and Judge LLMs
- Results: Quantitative improvements on diversity metrics
- Significance: Novel training paradigm for creative generation

### 2. Introduction
- Motivation: Why diversity matters
- Gap: Current methods produce repetitive output
- Contribution: GALM approach

### 3. Related Work
- GANs for text
- RLHF
- Diversity in text generation
- Controllable generation

### 4. Method
- Architecture (Creator, Judge)
- Training algorithm (PPO, KL regularization)
- Key innovations (reward shaping, balance mechanisms)

### 5. Experiments
- **Conditions**: Table of all experimental conditions
- **Metrics**: What we measure and why
- **Implementation**: Hardware, hyperparameters, training time

### 6. Results
- **Main results table**: All conditions vs baseline
- **Statistical significance**: p-values, effect sizes
- **Ablation studies**: Impact of each component
- **Training dynamics**: Curves showing adversarial balance

### 7. Analysis
- Why does GALM work?
- What are the failure modes?
- Human evaluation results

### 8. Conclusion
- Summary of contributions
- Limitations
- Future work

---

## Checklist for Publication-Ready Experiments

### Training
- [ ] Run each condition for **same number of steps**
- [ ] Use **same hyperparameters** where applicable
- [ ] Save checkpoints at **regular intervals**
- [ ] Log **all metrics** during training

### Evaluation
- [ ] Run **N≥30 seeds** per condition
- [ ] Report **mean ± std** for all metrics
- [ ] Compute **p-values** for all comparisons
- [ ] Report **effect sizes** (Cohen's d)
- [ ] Apply **multiple comparison corrections**

### Ablations
- [ ] Reward shaping on/off
- [ ] KL regularization on/off
- [ ] Judge throttling on/off
- [ ] Label smoothing on/off

### Reproducibility
- [ ] Random seeds documented
- [ ] Hyperparameters in appendix
- [ ] Code available (GitHub link)
- [ ] Hardware specs documented
- [ ] Training time reported

### Figures
- [ ] Training curves for all conditions
- [ ] Box plots with statistical annotations
- [ ] Sample outputs (cherry-picked AND random)
- [ ] Architecture diagram

---

## Running the Full Experiment

```bash
# Quick test (5 min)
python run_full_comparison.py --n_training_steps 50 --n_statistical_runs 5

# Full experiment (~1-2 hours on M4 Max)
python run_full_comparison.py --n_training_steps 100 --n_statistical_runs 30

# Paper-ready (several hours)
python run_full_comparison.py --n_training_steps 500 --n_statistical_runs 100
```

---

## Expected Results (Hypothesis)

Based on related work and initial experiments:

| Comparison | Expected Effect | Confidence |
|------------|-----------------|------------|
| GALM > Baseline | Medium-Large (d > 0.5) | High |
| GALM > Random Reward | Medium (d ~ 0.5) | Medium |
| GALM > Standard FT | Small-Medium (d ~ 0.3) | Medium |
| GALM > Static Judge | Small (d ~ 0.2) | Low |

If these don't hold, that's still publishable—negative results are valuable!

---

## Alternative Narratives (If GALM Doesn't Win)

1. **"Simple methods work"**: If Standard FT ≈ GALM, publish that finding
2. **"Co-evolution is hard"**: Analyze failure modes, propose fixes
3. **"Domain-specific benefits"**: Show GALM wins in specific domains (sentiment)
4. **"Efficiency trade-off"**: GALM may be less efficient but more controllable

---

## Timeline

| Phase | Duration | Activities |
|-------|----------|------------|
| 1. Setup | 1 day | Verify code, run smoke tests |
| 2. Training | 1-2 days | Train all conditions |
| 3. Evaluation | 1 day | Run statistical comparisons |
| 4. Analysis | 2-3 days | Analyze results, create figures |
| 5. Writing | 1 week | Draft paper |
| 6. Revision | 1 week | Iterate on feedback |

**Total: ~2-3 weeks** for a solid workshop/short paper.

