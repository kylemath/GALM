# Proper Baseline Experiment: Sentiment Classification

## The Right Way to Compare GALM

### What We're Doing

Testing GALM against **working baselines** on an **established task** where we can measure both:
1. **Task Performance** (sentiment accuracy)
2. **Output Diversity** (variety of generations)

---

## Experimental Setup

### Same Starting Point
**All three models start from**: `facebook/opt-125m` (untrained)

### Same Training Data
**All trained models use**: 500 sentiment examples (positive/negative movie reviews)

### Different Training Methods

| Model | Training Method | Purpose |
|-------|-----------------|---------|
| **Baseline** | None | Reference point |
| **Fine-tuned** | Standard supervised fine-tuning | Established method |
| **GALM** | Adversarial co-evolution | Our contribution |

---

## Results from Classic Baseline (Reproduced)

### The Classic Trade-off ✓

| Model | Accuracy | Text Diversity | Word Diversity |
|-------|----------|----------------|----------------|
| **Baseline** | 67.2% | 98.4% | 30.6% |
| **Fine-tuned** | **81.5%** ↑ | **70.0%** ↓ | **7.8%** ↓ |
| **Δ** | **+14.3%** | **-28.4%** | **-74.5%** |

**Finding**: Fine-tuning improves accuracy but drastically reduces diversity.

### Sample Outputs Show The Problem

**Baseline (diverse, less accurate)**:
```
"* "I got a letter from my doctor today..."
"I was at my job in a store for 3 months..."
"i would love to try this out..."
```
→ Varied but off-topic

**Fine-tuned (accurate, repetitive)**:
```
"What a great film"
"I found it magnificent"
"I found it great"
```
→ Correct sentiment but all similar!

---

## Research Question

**Can GALM achieve high accuracy while maintaining diversity?**

### Possible Outcomes

#### Scenario 1: GALM Wins (Best Case)
```
GALM: 80%+ accuracy, 90%+ diversity
```
→ "GALM breaks the accuracy-diversity trade-off"

#### Scenario 2: GALM Balances (Good Case)
```
GALM: 75% accuracy, 85% diversity
```
→ "GALM offers better balance than fine-tuning"

#### Scenario 3: GALM Matches Fine-tuning
```
GALM: 80% accuracy, 70% diversity
```
→ "GALM performs similarly to standard methods"

#### Scenario 4: GALM Prioritizes Diversity
```
GALM: 70% accuracy, 95% diversity
```
→ "GALM maintains diversity at cost of some accuracy"

**All outcomes are publishable** - the key is honest comparison!

---

## Why This is a Fair Comparison

### ✓ Proper Baseline
- Fine-tuning demonstrably works (81.5% accuracy)
- Not comparing against broken methods

### ✓ Established Task  
- Sentiment classification is well-studied
- Clear metrics (accuracy from pretrained classifier)

### ✓ Same Conditions
- All start from same base model
- All trained on same 500 examples
- Only difference is training method

### ✓ Dual Metrics
- Task performance (accuracy)
- Output diversity (variety)
- Shows trade-offs clearly

---

## Expected Timeline

| Phase | Status | Time |
|-------|--------|------|
| Generate data | ✓ Done | - |
| Train baseline | ✓ Done | 20 min |
| Evaluate baseline | ✓ Done | 15 min |
| Train fine-tuned | ✓ Done | 20 min |
| Evaluate fine-tuned | ✓ Done | 15 min |
| **Train GALM** | 🔄 Running | ~1 hour |
| **Evaluate GALM** | ⏳ Pending | 15 min |
| **Compare all three** | ⏳ Pending | 5 min |

---

## What We'll Report (Honest Science)

### Paper Structure

**Abstract**: 
"We compare adversarial co-evolution (GALM) against standard fine-tuning on sentiment classification, measuring both task accuracy and output diversity..."

**Results**:
- Table showing all three models
- Statistical tests (p-values, effect sizes)
- Sample outputs from each
- Honest discussion of trade-offs

**Conclusion**:
- If GALM wins: "Novel training method breaks trade-off"
- If GALM balances: "Offers controllable trade-off"
- If GALM loses: "Analysis of failure modes and future work"

### Key Insight

**Good science isn't about always winning** - it's about:
- Fair comparisons
- Clear metrics
- Honest reporting
- Understanding trade-offs

---

## Files

- **Data**: `results/sentiment_experiment/run_20251228_111010/data.json`
- **Baseline results**: `results/sentiment_experiment/run_20251228_111010/results.json`
- **Fine-tuned model**: `results/sentiment_experiment/run_20251228_111010/sentiment_finetuned/`
- **GALM model**: `results/sentiment_experiment/galm_sentiment/` (training now)
- **Training log**: `results/galm_sentiment_training.log`

---

## Monitor Progress

```bash
# Check GALM training
tail -f results/galm_sentiment_training.log

# Once done, evaluate all three
python evaluation/sentiment_baseline.py \
  --baseline facebook/opt-125m \
  --finetuned results/sentiment_experiment/run_20251228_111010/sentiment_finetuned \
  --galm results/sentiment_experiment/galm_sentiment \
  --output results/final_sentiment_comparison.json
```

---

## This is The Right Approach

✅ Reproduce established finding (fine-tuning works but reduces diversity)
✅ Train GALM on same task/data
✅ Compare fairly with dual metrics
✅ Report honestly regardless of outcome

This is how you build credible science!

