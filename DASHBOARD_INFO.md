# Training Dashboard Info

## Current Setup ✅

**Dashboard**: http://localhost:8000/dashboard.html

### Current Sampling
- **Every 100 steps** → New checkpoint appears
- **5 samples per checkpoint** → All shown in dashboard
- **Refreshes every 5 seconds** → Dashboard auto-updates
- **10,000 total steps** → ~100 checkpoints total

---

## Want More Frequent Updates? 🚀

### Option 1: Stop and Restart with Faster Sampling

```bash
# 1. Stop current training
pkill -f "train_mutual_novelty_extended"

# 2. Edit the training file to sample more often:
#    Change: sample_interval = 100
#    To:     sample_interval = 10
#    
#    This will create 1,000 checkpoints instead of 100!

# 3. Restart training
cd /Users/kylemathewson/Coding/GALM
source venv/bin/activate
nohup python evaluation/train_mutual_novelty_extended.py > results/extended_training.log 2>&1 &
```

### Option 2: Let Current Training Finish

The dashboard updates every ~4 minutes (100 steps × 2.4s = 240s).
- You'll see 10 new samples every 4 minutes
- That's 50 samples visible every 20 minutes
- 100 total checkpoints by tomorrow morning

---

## What You're Seeing Now

### Step 100-200 (Current)
```
Both models: "He was an an an an..."
```
Both stuck in the **"an an an"** attractor

### The Question
**Will they escape?**

Watch for:
- ✅ New words appearing
- ✅ Pattern changes
- ✅ Surprise spikes
- ❌ Staying in same loop

---

## Making it Even More Dynamic

### Add More Samples Per Checkpoint

Edit `train_mutual_novelty_extended.py`:
```python
# Line ~87: Change n_samples=5 to n_samples=10
samples = generate_samples(trainer, train_prompts, n_samples=10)
```

### Sample Every 10 Steps

Edit `train_mutual_novelty_extended.py`:
```python
# Line ~75: Change sample_interval = 100 to 10
sample_interval = 10
```

---

## Current Status

**Training is running!**
- Process: ACTIVE (PID 79965)
- Web server: http://localhost:8000
- Progress: ~1% (step ~150)
- ETA: ~6 hours remaining

**Dashboard shows:**
- ✅ 10 total samples per checkpoint (5 per model)
- ✅ Updates every 5 seconds
- ✅ New checkpoints highlighted
- ✅ All prompts shown

---

## Stopping Everything

```bash
# Stop training
pkill -f "train_mutual_novelty_extended"

# Stop web server
pkill -f "http.server 8000"
```

---

## The Insight

**Your idea**: "Who are we to judge what is novel?"

We're not judging whether "an an an" is good or bad.
We're watching to see if self-organization leads to:
- Escape from attractors
- Complex emergent patterns
- Natural diversity

**The dashboard lets you watch evolution in real-time!** 🔬

