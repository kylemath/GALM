# GALM Project Setup

This document provides detailed instructions for setting up the Generative Adversarial Language Model (GALM) project environment, selecting appropriate models, and configuring the initial project structure.

## 1. Environment Setup

### 1.1. Python Environment

We recommend using a virtual environment to manage dependencies. This project requires Python 3.9+ and PyTorch 2.0+.

```bash
# Create a virtual environment
python -m venv galm-env

# Activate the environment
# On Windows:
galm-env\Scripts\activate
# On macOS/Linux:
source galm-env/bin/activate

# Install base dependencies
pip install -r requirements.txt
```

### 1.2. Dependencies

The core dependencies are listed in `requirements.txt`:

```
torch>=2.0.0
transformers>=4.30.0
datasets>=2.12.0
accelerate>=0.20.0
bitsandbytes>=0.39.0
wandb>=0.15.0
gradio>=3.33.0
tqdm>=4.65.0
numpy>=1.24.0
pandas>=2.0.0
matplotlib>=3.7.0
tensorboard>=2.12.0
```

For GPU acceleration, install the appropriate version of PyTorch for your system: [PyTorch Installation Guide](https://pytorch.org/get-started/locally/).

### 1.3. Experiment Tracking

We use Weights & Biases (wandb) for experiment tracking. Set up your account and configure it:

```bash
# Log in to wandb
wandb login

# Initialize the project
wandb init
```

## 2. Model Selection

### 2.1. Selection Criteria

When selecting models for the Creator and Judge roles, consider these factors:

| Factor | Importance | Notes |
|--------|------------|-------|
| Inference Speed | High | Faster inference means more training iterations |
| Memory Footprint | High | Models must fit in local GPU memory with room for gradients |
| Creative Potential | High (Creator) | Base models may have more creative potential than instruct models |
| Analytical Capability | High (Judge) | Judge needs strong reasoning for effective discrimination |
| License | Required | Models must permit fine-tuning and redistribution |

### 2.2. Recommended Models

For local development on consumer hardware (16GB VRAM), we recommend:

#### Creator Model Options:
- **Phi-3-mini-4k (3.8B)**: Smaller but highly capable, offers fast inference
- **Mistral-7B-v0.1**: Excellent performance/size ratio, works well with 4-bit quantization
- **Llama-3-8B**: State-of-the-art performance, may require 4-bit quantization

#### Judge Model Options:
- **Phi-3-mini-4k (3.8B)**: Good analytical capabilities and memory efficiency
- **Mistral-7B-Instruct-v0.2**: Instruction-tuned models may have better evaluation capabilities
- **Llama-3-8B-Instruct**: Strong analytical capabilities with prior instruction tuning

For systems with less VRAM, consider:
- **TinyLlama-1.1B**: Can run on most GPUs, though with reduced capabilities
- **Phi-2 (2.7B)**: Good balance of performance and size

### 2.3. Quantization Strategy

We recommend using 4-bit quantization for models >3B parameters:

```python
from transformers import AutoModelForCausalLM, BitsAndBytesConfig
import torch

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForCausalLM.from_pretrained(
    "model_id",
    quantization_config=quantization_config,
    device_map="auto",
)
```

## 3. Initial Configuration

### 3.1. Project Structure

The project follows this directory structure:

```
GALM/
├── data/               # Dataset storage
│   ├── raw/            # Original datasets
│   └── processed/      # Processed and tokenized datasets
├── models/             # Model weights and checkpoints
│   ├── creator/        # Creator model checkpoints
│   └── judge/          # Judge model checkpoints
├── setup/              # Setup instructions and scripts
├── training/           # Training code and configuration
├── evaluation/         # Evaluation code and metrics
├── frontend/           # Web interface
├── manuscript/         # LaTeX files for paper
└── results/            # Training results and outputs
```

### 3.2. Model Download and Configuration

The following script demonstrates downloading and configuring models:

```python
# models/setup_models.py
from transformers import AutoTokenizer, AutoModelForCausalLM
import os
import torch
from transformers import BitsAndBytesConfig

def setup_model(model_id, model_type, quantize=True):
    """Set up and save a model for the GALM project.
    
    Args:
        model_id: Hugging Face model ID
        model_type: 'creator' or 'judge'
        quantize: Whether to apply 4-bit quantization
    """
    os.makedirs(f"models/{model_type}", exist_ok=True)
    
    # Set up quantization if requested
    if quantize and torch.cuda.is_available():
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
    else:
        quantization_config = None
    
    # Download tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.save_pretrained(f"models/{model_type}/tokenizer")
    
    # Download model with quantization
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        quantization_config=quantization_config,
        device_map="auto",
    )
    
    # Save model configuration
    model.config.save_pretrained(f"models/{model_type}/config")
    
    # If not quantized, save full model weights
    if not quantize:
        model.save_pretrained(f"models/{model_type}/initial")
    
    print(f"{model_type.capitalize()} model setup complete.")
    return model, tokenizer

# Example usage
if __name__ == "__main__":
    # Set up Creator model
    setup_model("microsoft/phi-3-mini-4k-instruct", "creator", quantize=True)
    
    # Set up Judge model
    setup_model("microsoft/phi-3-mini-4k-instruct", "judge", quantize=True)
```

### 3.3. Hardware Requirements

Minimum and recommended hardware specifications:

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| GPU | 8GB VRAM | 16GB+ VRAM (RTX 3090/4090) |
| CPU | 4 cores | 8+ cores |
| RAM | 16GB | 32GB+ |
| Storage | 50GB SSD | 100GB+ NVMe SSD |

### 3.4. Testing Your Setup

Run the following script to verify your setup:

```python
# setup/test_environment.py
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def test_environment():
    # Check PyTorch and CUDA
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
    
    # Test loading a small model
    print("\nTesting model loading...")
    try:
        tokenizer = AutoTokenizer.from_pretrained("microsoft/phi-2")
        model = AutoModelForCausalLM.from_pretrained(
            "microsoft/phi-2", 
            torch_dtype=torch.float16,
            device_map="auto"
        )
        
        # Test generation
        inputs = tokenizer("Once upon a time", return_tensors="pt").to(model.device)
        outputs = model.generate(**inputs, max_new_tokens=20)
        print("\nTest generation:")
        print(tokenizer.decode(outputs[0], skip_special_tokens=True))
        print("\nSetup test successful!")
    except Exception as e:
        print(f"Error during model test: {e}")

if __name__ == "__main__":
    test_environment()
```

## 4. Next Steps

After completing the setup:

1. Run `python setup/test_environment.py` to verify your environment
2. Download and configure your selected models using `models/setup_models.py`
3. Proceed to the training phase, detailed in `training/readme.md`
4. Review the dataset preparation instructions in `data/readme.md`

## 5. Troubleshooting

Common issues and solutions:

1. **CUDA Out of Memory**: 
   - Try increasing quantization (e.g., move from 16-bit to 4-bit)
   - Use a smaller model
   - Reduce batch size in training

2. **Slow Inference**:
   - Check that your model is on GPU (`device_map="auto"`)
   - Enable Flash Attention if supported by your model
   - Use smaller sequence lengths when possible

3. **Package Conflicts**:
   - Create a fresh virtual environment
   - Install packages in the order: PyTorch → Transformers → other dependencies 