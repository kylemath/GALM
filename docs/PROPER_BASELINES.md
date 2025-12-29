# Proper Baseline Comparisons for GALM

## The Problem

We keep comparing against broken methods. We need a **real use case** where:
- Fine-tuning demonstrably improves a metric
- The improvement is published/established
- We can reproduce it

Then ask: Does GALM maintain that improvement while adding diversity?

---

## Established Fine-tuning Benchmarks

### 1. Sentiment Analysis (Measurable)

**Dataset**: Stanford Sentiment Treebank (SST-2)
**Task**: Binary sentiment classification
**Known Result**: Fine-tuning GPT-2 on SST-2 achieves ~90-95% accuracy

**Test**:
- Baseline: ~50% (random)
- Fine-tuned: ~90% accuracy, but repetitive outputs
- GALM: ? accuracy, diverse outputs

**Trade-off**: Accuracy vs Diversity

---

### 2. Story Completion (Creative)

**Dataset**: ROCStories
**Task**: Given 4 sentences, generate the 5th
**Known Result**: Fine-tuning improves coherence but reduces variety

**Test**:
- Baseline: Diverse but often incoherent
- Fine-tuned: Coherent but repetitive endings
- GALM: Coherent AND diverse endings?

**Trade-off**: Coherence vs Diversity

---

### 3. Dialogue Generation

**Dataset**: PersonaChat
**Task**: Generate responses consistent with persona
**Known Result**: Fine-tuning improves persona consistency but generic responses

**Test**:
- Baseline: Inconsistent persona, diverse
- Fine-tuned: Consistent persona, generic responses
- GALM: Consistent persona, diverse responses?

**Trade-off**: Consistency vs Diversity

---

### 4. Instruction Following (Practical)

**Dataset**: Alpaca or similar instruction dataset
**Task**: Follow instructions accurately
**Known Result**: Fine-tuning dramatically improves instruction following

**Test**:
- Baseline: Ignores instructions
- Fine-tuned: Follows instructions, similar outputs
- GALM: Follows instructions, diverse outputs?

**Trade-off**: Instruction adherence vs Output diversity

---

## Recommended Approach: Two-Phase Testing

### Phase 1: Establish the Baseline Trade-off

Pick ONE task above and show:
```
Fine-tuning: ↑ Task Performance, ↓ Diversity
```

Example with Sentiment:
- Baseline: 50% accuracy, high diversity
- Fine-tuned: 90% accuracy, low diversity (always says "great movie!")

### Phase 2: Test GALM

```
GALM: ? Task Performance, ↑ Diversity
```

**Possible outcomes**:

1. **Best case**: GALM = 90% accuracy, high diversity
   - Paper: "Maintains task performance while improving diversity"

2. **Trade-off case**: GALM = 75% accuracy, high diversity
   - Paper: "Offers controllable trade-off between performance and diversity"

3. **No advantage**: GALM = 50% accuracy, high diversity
   - Paper: "Diversity comes at cost of task performance"

---

## Concrete Implementation Plan

### Sentiment Classification (Easiest to Measure)

```python
# 1. Fine-tune on SST-2
model = finetune_on_sentiment(base_model, sst2_dataset)
# Result: 90% accuracy, but always says "great" for positive

# 2. Train GALM on SST-2
galm_model = train_galm_on_sentiment(base_model, sst2_dataset)
# Result: ? accuracy, diverse positive responses

# 3. Compare
baseline_outputs = ["great movie", "excellent film", "good movie"] (all similar)
galm_outputs = ["great", "exciting", "wonderful", "brilliant"] (diverse)

# Metrics:
- Accuracy: Both should be high
- Diversity: GALM should be higher
- Fluency: Both should be good
```

---

## Why This Works

1. **Measurable**: Accuracy is objective
2. **Reproducible**: SST-2 is standard benchmark
3. **Meaningful**: Shows GALM's value proposition
4. **Honest**: If GALM hurts accuracy, we report that

---

## Implementation Options (Ranked by Effort)

### Option 1: Sentiment Classification (Recommended)
- **Effort**: Low (established dataset, clear metrics)
- **Paper value**: High (practical use case)
- **Training time**: Hours

### Option 2: Story Completion
- **Effort**: Medium (need coherence metrics)
- **Paper value**: Medium (more creative task)
- **Training time**: Hours

### Option 3: Dialogue Generation
- **Effort**: High (persona consistency is hard to measure)
- **Paper value**: High (very practical)
- **Training time**: Days

---

## The Key Insight

We shouldn't try to show "GALM is better at creative writing" (too vague).

Instead: **"GALM maintains task performance while improving output diversity"**

Pick a task where:
- Fine-tuning's benefit is clear and measurable
- Diversity matters (multiple correct answers exist)
- We can show GALM does both

---

## Next Steps

1. Pick ONE task (recommend sentiment)
2. Reproduce known fine-tuning result
3. Train GALM on same data
4. Compare: Task performance + Diversity
5. Report honest findings

This way we're not comparing against broken baselines - we're comparing against **working methods on their own turf**, then showing GALM's unique value.

