#!/bin/bash
# Quick progress check for extended training

echo "=================================="
echo "EXTENDED TRAINING PROGRESS"
echo "=================================="
echo ""

# Check if process is running
if ps -p 79965 > /dev/null 2>&1; then
    echo "✓ Training is RUNNING (PID 79965)"
else
    echo "✗ Training process not found"
fi

echo ""

# Show recent log
echo "Recent activity:"
echo "----------------------------------"
tail -15 /Users/kylemathewson/Coding/GALM/results/extended_training.log | grep -E "Step|Model"

echo ""

# Check checkpoint file
if [ -f "results/mutual_novelty_extended/samples_checkpoint.json" ]; then
    CHECKPOINTS=$(grep -c "\"step\":" results/mutual_novelty_extended/samples_checkpoint.json)
    echo "Checkpoints saved: $CHECKPOINTS"
    
    # Show latest sample
    echo ""
    echo "Latest samples:"
    echo "----------------------------------"
    python3 -c "
import json
try:
    with open('results/mutual_novelty_extended/samples_checkpoint.json') as f:
        data = json.load(f)
    if data:
        latest = data[-1]
        print(f\"Step {latest['step']}:\")
        print(f\"  A: {latest['samples']['model_a'][0]['text'][:80]}\")
        print(f\"  B: {latest['samples']['model_b'][0]['text'][:80]}\")
except: pass
"
else
    echo "No checkpoints yet..."
fi

echo ""
echo "=================================="
echo "Full log: tail -f results/extended_training.log"
echo "=================================="

