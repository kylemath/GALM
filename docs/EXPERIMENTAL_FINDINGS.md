# GALM Experimental Findings & Revised Design

## Initial Results: The Strawman Problem

### What We Found (N=30, p<0.0001)

| Method | Distinct-2 Change | Quality Issue |
|--------|-------------------|---------------|
| **Random Reward** | -96% | Complete collapse (just "the the the...") |
| **Standard FT (broken)** | -28% | Catastrophic overfit (nonsense tokens) |
| **GALM** | +4% | Verbose but coherent |

### The Critical Insight

**You were absolutely right**: These aren't fair comparisons because the controls are broken!

1. **Random Reward** - Intentionally nonsensical (good negative control)
2. **Standard FT** - Accidentally broken due to tiny dataset (bad control)
3. **GALM** - Working as intended

---

## The Real Question

> "If standard training reduces diversity, what does it improve?"

### Hypothesis: The Diversity-Quality Trade-off

Standard training methods (fine-tuning, RLHF) are used **because** they improve:

| Metric | Standard Methods | GALM (Unknown) |
|--------|------------------|----------------|
| **Diversity** | ↓ Lower | ✓ Higher |
| **Fluency/Perplexity** | ↑ Better | ? |
| **Coherence** | ↑ Better | ? |
| **Task Performance** | ↑ Better | ? |
| **Human Preference** | ↑ Better | ? |

**The research question**: Can GALM maintain diversity WITHOUT sacrificing these benefits?

---

## Proper Experimental Design

### Control Conditions (Fair Comparisons)

| Condition | Training | Purpose | Expected Result |
|-----------|----------|---------|-----------------|
| **Baseline** | None | Reference point | Diverse but mediocre quality |
| **Random Reward** | RL with random | Negative control | Catastrophic collapse |
| **Proper Fine-tune** | SFT on large corpus | Standard method 1 | ↓ Diversity, ↑ Fluency |
| **Fixed Reward RLHF** | RL with frozen judge | Standard method 2 | ↓ Diversity, ↑ Quality |
| **GALM (Adversarial)** | RL with co-evolving judge | Our method | ↑ Diversity, ? Quality |

### Evaluation Metrics (Both Sides of the Trade-off)

**Diversity Metrics** (GALM should win):
- Distinct-1, 2, 3
- Self-BLEU (lower = more diverse)
- Type-Token Ratio
- Vocabulary Entropy
- Semantic Diversity

**Quality Metrics** (GALM should maintain):
- Perplexity (lower = more fluent)
- Average sentence length (not fragmented)
- Repetition rate (lower = better)
- Coherence scores
- Human ratings (fluency, coherence, interestingness)

---

## Expected Outcomes & Narratives

### Scenario 1: GALM Wins (Best Case)

```
GALM: ↑ Diversity, = Quality
```

**Narrative**: "Adversarial co-evolution enables diverse generation without sacrificing fluency or coherence"

**Paper Angle**: Novel training paradigm that breaks the diversity-quality trade-off

### Scenario 2: GALM Trade-off (Likely)

```
GALM: ↑↑ Diversity, ↓ Quality (but not catastrophically)
```

**Narrative**: "GALM achieves significantly higher diversity with a modest quality penalty"

**Paper Angle**: Useful for applications where diversity is paramount (brainstorming, creative writing, exploration)

### Scenario 3: Quality Cost Too High

```
GALM: ↑ Diversity, ↓↓ Quality
```

**Narrative**: "Adversarial training improves diversity but produces incoherent outputs"

**Paper Angle**: Identify failure modes, propose fixes (curriculum learning, mixed objectives)

### Scenario 4: No Advantage

```
GALM: = Diversity, = Quality (vs proper baselines)
```

**Narrative**: "Analysis of why adversarial co-evolution doesn't provide expected benefits"

**Paper Angle**: Negative result paper (still publishable!), insights into GAN training difficulties

---

## Statistical Requirements

### Sample Size

- **N ≥ 30** runs per condition (for t-tests at α=0.05, power=0.80)
- Different random seeds for each run
- Report: mean ± std, p-values, Cohen's d

### Comparisons

- GALM vs each control (5 comparisons)
- Bonferroni correction: α = 0.05/5 = 0.01
- Report effect sizes (Cohen's d interpretations):
  - |d| < 0.2: negligible
  - 0.2-0.5: small
  - 0.5-0.8: medium
  - > 0.8: large

---

## Human Evaluation (Gold Standard)

### Setup

- Show judges 3 outputs (baseline, best control, GALM) for same prompt
- Randomize order
- Rate on:
  1. Fluency (1-5)
  2. Coherence (1-5)
  3. Interestingness/Creativity (1-5)
  4. Overall preference

### Required

- N ≥ 30 annotators
- Inter-rater reliability (Krippendorff's α)
- Statistical tests on ratings

---

## Implementation Roadmap

### Phase 1: Proper Controls ✓ (In Progress)

- [x] Identify broken controls
- [x] Create proper fine-tuning (diverse corpus)
- [ ] Create fixed-reward RLHF
- [ ] Verify controls work as expected

### Phase 2: Fair Comparison

- [ ] Run all models (N=30 seeds)
- [ ] Measure both diversity AND quality
- [ ] Statistical analysis
- [ ] Generate comparison plots

### Phase 3: Analysis

- [ ] Identify which scenario we're in
- [ ] Ablation studies (remove GALM components)
- [ ] Failure mode analysis
- [ ] Qualitative examples

### Phase 4: Human Evaluation

- [ ] Design annotation interface
- [ ] Recruit annotators
- [ ] Collect ratings
- [ ] Statistical analysis

---

## Revised Claims (Data-Driven)

### Current (Overstated)

> "GALM improves diversity while standard methods cause collapse"

**Problem**: Comparing against broken baselines

### Revised (Honest)

> "We compare GALM against proper baselines including standard fine-tuning and fixed-reward RLHF, measuring both diversity and quality metrics"

**Then report**: Whichever scenario we end up in!

---

## Key Insight

Your skepticism was **exactly right**. The goal isn't to show GALM is better by comparing against garbage—it's to understand the **trade-offs** and identify **when adversarial training is useful**.

Even if GALM doesn't "win" on all metrics, understanding the diversity-quality trade-off is a valuable contribution.

---

## Next Steps

1. **Finish training proper controls** ← happening now
2. **Run quality comparison** (perplexity, coherence, etc.)
3. **Run full statistical comparison** (N=30)
4. **Human evaluation** (if results are interesting)
5. **Write honest paper** about what we find

The best papers aren't the ones that always show "our method wins"—they're the ones that honestly characterize trade-offs and provide insights.

