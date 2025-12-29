# GALM Project: Experiment Summary

## The Journey

### Initial Goal
Build a Generative Adversarial Language Model (GALM) to achieve both high task performance AND high diversity.

### What We Tried

#### Experiment 1: Sentiment Classification (Baseline)
**Setup**: Fine-tune OPT-125m on sentiment task
**Results**:
- ✅ Reproduced classic trade-off
- Baseline: 65% accuracy, 94% diversity
- Fine-tuned: **100% accuracy**, 82% diversity

**Finding**: Fine-tuning works but **reduces diversity by 12%**

---

#### Experiment 2: Adversarial GALM (Failed)
**Setup**: Creator generates, Judge discriminates (GAN-style)
**Results**:
- ❌ **Mode collapse!**
- GALM: 49% accuracy, **1% diversity** 
- Generated empty text only

**Finding**: Pure adversarial training leads to degenerate strategies

**Why it failed**:
- Creator learned: "Empty text confuses the Judge"
- Judge couldn't evaluate nothing
- Training collapsed

---

#### Experiment 3: Mutual Novelty (Current)
**Setup**: Two models play "tell me something I don't know" game

**Key insight from user**: "Instead of actor vs critic, two know-it-alls take turns claiming facts the other doesn't know"

**Mechanism**:
```python
Model A: Generates novel text
Model B: Evaluates surprise (perplexity-based)
         → A gets reward for high surprise
         → B learns A's generation

Model B: Generates novel text
Model A: Evaluates surprise
         → B gets reward for high surprise
         → A learns B's generation

Both models:
  - Push each other to explore
  - Learn from each other
  - Diverge naturally
```

**Evaluation**: Distance-based (user's idea!)
- Out-of-sample: Distance from training examples
- Out-of-distribution: Distance from base model
- Divergence: Distance between Model A and B
- Internal diversity: Within-model variety

**Status**: ⏳ Training now (12 minutes)

---

## Key Insights

### 1. Fine-Tuning Trade-off is Real
```
Accuracy ↑ → Diversity ↓
```
Reproduced in our experiments:
- Baseline: Diverse but inaccurate
- Fine-tuned: Accurate but repetitive

### 2. Pure Adversarial Training Fails
```
"Fool the discriminator" → Degenerate strategies
```
Our failure:
- Mode collapse to empty text
- No meaningful learning

### 3. Cooperative-Competitive is Better
```
"Teach me something new" → Exploration
```
Hypothesis (testing now):
- Reward = Novelty (not deception)
- Both models benefit from learning
- Natural divergence emerges

---

## Technical Contributions

### 1. Honest Replication
- Reproduced sentiment fine-tuning trade-off
- 100% sentiment accuracy achieved
- Documented diversity loss (-12%)

### 2. Failure Mode Analysis
- Showed GAN-style adversarial training fails for text
- Identified mode collapse mechanism
- Proposed why it happens

### 3. Novel Training Paradigm
- **Mutual Novelty**: Surprise-based reward
- **Co-evolution**: Both models improve together
- **Distance metrics**: Out-of-sample/distribution evaluation

---

## Experimental Design

### Scale
- **Training set**: 200 examples (proof-of-concept)
- **Training steps**: 300 (both models update)
- **Base model**: OPT-125m (125M parameters)
- **Device**: Apple M4 Max (MPS)
- **Time**: ~12-15 minutes per experiment

### Why Small Scale?
- Fast iteration (minutes not hours)
- Controlled comparison (same data for all methods)
- Clear signal (if it works at 200, likely works at 20K)
- Reproducible (others can replicate quickly)

**Note**: Can scale to standard datasets (67K examples) if results are promising

---

## Success Criteria

### Mutual Novelty Success = ALL of:

1. **Out-of-sample**: Model A/B distance from training > Base distance from training
2. **Out-of-distribution**: Model A/B distance from base > 0.1
3. **Divergence**: Model A vs B distance > 0.1
4. **No collapse**: Both models generate non-empty text
5. **Diversity**: Internal diversity > Base model

### Acceptable Outcomes

**Best case**: All criteria met
→ "Mutual novelty breaks accuracy-diversity trade-off"

**Good case**: 3/5 criteria met
→ "Mutual novelty improves on adversarial training"

**Interesting case**: Models diverge but collapse
→ "Co-evolution leads to specialization but loses quality"

**Null case**: Similar to base model
→ "Mutual novelty provides no benefit"

**All outcomes are publishable!**

---

## Potential Paper

### Title Options

1. "Beyond Adversarial Training: Mutual Novelty for Diverse Text Generation"
2. "Teaching Models to Surprise Each Other: Co-Evolutionary Text Generation"
3. "When GANs Fail: A Mutual Learning Approach to Creative Language Models"

### Contributions

1. **Empirical**: Reproduce fine-tuning trade-off on sentiment (100% accuracy, 82% diversity)
2. **Analysis**: Document mode collapse failure of adversarial text generation
3. **Method**: Propose mutual novelty training framework (surprise-based rewards)
4. **Evaluation**: Introduce distance-based metrics for out-of-sample/distribution text
5. **Results**: [Pending - training now!]

### Structure

**Introduction**: The accuracy-diversity dilemma in text generation

**Related Work**: 
- GANs for text (failures and challenges)
- RL for text generation
- Intrinsic motivation / curiosity in RL

**Methods**:
- Sentiment fine-tuning baseline (replication)
- Adversarial GALM (failed attempt)
- Mutual novelty training (proposed method)

**Experiments**:
- Baseline: Reproduce trade-off
- GALM: Show mode collapse
- Mutual Novelty: Distance-based evaluation

**Results**: [Waiting for training to complete...]

**Discussion**: Why adversarial fails, why cooperative-competitive works

**Conclusion**: Path forward for diverse text generation

---

## Timeline

- ✅ **Day 1**: Setup, baseline fine-tuning (100% sentiment accuracy)
- ✅ **Day 2**: Adversarial GALM (mode collapse discovered)
- ✅ **Day 3**: Redesign to mutual novelty
- ⏳ **Day 3**: Training mutual novelty (12 min remaining)
- ⏳ **Day 3**: Evaluate results
- 📝 **Day 4**: Write up findings

---

## Key Learnings

1. **Start simple**: Baseline replication catches you up to literature
2. **Expect failures**: Mode collapse taught us about degenerate strategies
3. **Listen to intuition**: "Two know-it-alls" reframe came from user insight
4. **Measure what matters**: Distance metrics capture novelty better than task accuracy
5. **Small is beautiful**: 200 examples × 15 minutes = fast learning about what works

---

## Open Questions

1. Will mutual novelty avoid mode collapse?
2. Will models actually diverge?
3. Is surprise a good proxy for quality?
4. Does this scale to larger models/datasets?
5. Can we apply this to other creative tasks?

**Answers coming in ~10 minutes!** ⏰

---

## Credits

**User insight**: "Two know-it-alls claiming facts the other doesn't know"
**Implementation**: Mutual novelty training framework
**Evaluation**: Distance-based out-of-sample/distribution metrics

This is collaborative research in action! 🤝

