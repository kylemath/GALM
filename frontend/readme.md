# GALM Frontend

This document outlines the web interface for the Generative Adversarial Language Model (GALM) project, which allows users to visualize training progress, interact with models, and explore results.

## 1. Overview

The GALM frontend provides:
- Training visualization and monitoring
- Interactive text generation with trained Creator models
- Comparative analysis of different training checkpoints
- Visualization of Judge model evaluations

## 2. Technologies

We use the following technologies:
- **Gradio**: For rapid interface development
- **Plotly**: For interactive visualizations
- **Hugging Face Hub**: For model loading and inference
- **Flask**: For backend API (if needed)

## 3. Interface Components

### 3.1. Training Monitor

Visualize the training process with:
- Loss curves for Creator and Judge
- Sample quality metrics over time
- Generated examples at various checkpoints
- Distribution of Judge scores

```python
# Example training monitoring page
import gradio as gr
import plotly.express as px
import pandas as pd

def create_training_monitor(log_dir):
    # Load training logs
    metrics_df = pd.read_csv(f"{log_dir}/metrics.csv")
    
    # Create visualizations
    loss_fig = px.line(
        metrics_df, x='step', 
        y=['creator_loss', 'judge_loss'], 
        title='Training Losses'
    )
    
    accuracy_fig = px.line(
        metrics_df, x='step', 
        y='judge_accuracy', 
        title='Judge Accuracy'
    )
    
    reward_fig = px.line(
        metrics_df, x='step', 
        y='mean_reward', 
        title='Creator Reward'
    )
    
    # Sample examples
    examples_df = pd.read_csv(f"{log_dir}/examples.csv").head(10)
    
    with gr.Blocks() as demo:
        gr.Markdown("# GALM Training Monitor")
        
        with gr.Tab("Metrics"):
            with gr.Row():
                gr.Plot(loss_fig)
                gr.Plot(accuracy_fig)
            gr.Plot(reward_fig)
        
        with gr.Tab("Examples"):
            for _, row in examples_df.iterrows():
                with gr.Box():
                    gr.Markdown(f"**Step {row['step']}** (Judge Score: {row['judge_score']:.2f})")
                    gr.Markdown(row['text'])
    
    return demo
```

### 3.2. Text Generation Interface

Interact with trained Creator models:

```python
# Example generation interface
def create_generation_interface(model_dir):
    # Load model checkpoints
    checkpoints = [f for f in os.listdir(model_dir) if f.endswith('.pt')]
    
    def generate(prompt, checkpoint, temperature, max_tokens):
        # Load the selected checkpoint
        model = load_model(f"{model_dir}/{checkpoint}")
        
        # Generate text
        generated = model.generate(
            prompt, 
            temperature=temperature, 
            max_tokens=max_tokens
        )
        
        return generated
    
    with gr.Blocks() as demo:
        gr.Markdown("# GALM Text Generation")
        
        with gr.Row():
            with gr.Column():
                prompt = gr.Textbox(
                    label="Prompt", 
                    placeholder="Enter your prompt here...",
                    lines=5
                )
                checkpoint = gr.Dropdown(
                    choices=checkpoints,
                    label="Model Checkpoint"
                )
                temperature = gr.Slider(
                    minimum=0.1, 
                    maximum=2.0, 
                    value=0.7, 
                    label="Temperature"
                )
                max_tokens = gr.Slider(
                    minimum=10, 
                    maximum=1000, 
                    value=200, 
                    step=10, 
                    label="Max Tokens"
                )
                btn = gr.Button("Generate")
            
            with gr.Column():
                output = gr.Textbox(label="Generated Text", lines=20)
        
        btn.click(
            generate, 
            inputs=[prompt, checkpoint, temperature, max_tokens], 
            outputs=output
        )
    
    return demo
```

### 3.3. Judge Evaluation Interface

Interact with the Judge model:

```python
# Example Judge evaluation interface
def create_judge_interface(judge_model_path):
    # Load Judge model
    judge = load_judge_model(judge_model_path)
    
    def evaluate_text(text):
        # Get Judge score
        score = judge.score(text)
        return f"Judge Score: {score:.4f}"
    
    with gr.Blocks() as demo:
        gr.Markdown("# GALM Judge Evaluation")
        
        text_input = gr.Textbox(
            label="Enter text to evaluate", 
            placeholder="Enter text here...",
            lines=10
        )
        
        score_btn = gr.Button("Score with Judge")
        score_output = gr.Textbox(label="Evaluation Result")
        
        score_btn.click(evaluate_text, inputs=text_input, outputs=score_output)
    
    return demo
```

### 3.4. Comparison Interface

Compare different models side by side:

```python
# Example comparison interface
def create_comparison_interface(model_dirs):
    models = {
        os.path.basename(d): load_model(f"{d}/best.pt") 
        for d in model_dirs
    }
    
    def compare_models(prompt, model1, model2, temperature):
        # Generate from both models
        output1 = models[model1].generate(prompt, temperature=temperature)
        output2 = models[model2].generate(prompt, temperature=temperature)
        
        return output1, output2
    
    with gr.Blocks() as demo:
        gr.Markdown("# GALM Model Comparison")
        
        prompt = gr.Textbox(
            label="Prompt", 
            placeholder="Enter your prompt here...",
            lines=5
        )
        
        with gr.Row():
            model1 = gr.Dropdown(
                choices=list(models.keys()),
                label="Model 1"
            )
            model2 = gr.Dropdown(
                choices=list(models.keys()),
                label="Model 2"
            )
        
        temperature = gr.Slider(
            minimum=0.1, 
            maximum=2.0, 
            value=0.7, 
            label="Temperature"
        )
        
        compare_btn = gr.Button("Compare")
        
        with gr.Row():
            output1 = gr.Textbox(label="Model 1 Output", lines=15)
            output2 = gr.Textbox(label="Model 2 Output", lines=15)
        
        compare_btn.click(
            compare_models, 
            inputs=[prompt, model1, model2, temperature], 
            outputs=[output1, output2]
        )
    
    return demo
```

## 4. Dashboard Integration

Combine the components into a unified dashboard:

```python
import gradio as gr

def create_dashboard(
    log_dir,
    creator_model_dir,
    judge_model_path,
    comparison_model_dirs
):
    with gr.Blocks() as app:
        gr.Markdown("# GALM Interactive Dashboard")
        
        with gr.Tabs():
            with gr.Tab("Training Monitor"):
                create_training_monitor(log_dir)
            
            with gr.Tab("Text Generation"):
                create_generation_interface(creator_model_dir)
            
            with gr.Tab("Judge Evaluation"):
                create_judge_interface(judge_model_path)
            
            with gr.Tab("Model Comparison"):
                create_comparison_interface(comparison_model_dirs)
    
    return app

# Launch the app
if __name__ == "__main__":
    app = create_dashboard(
        log_dir="results/logs",
        creator_model_dir="models/creator",
        judge_model_path="models/judge/best.pt",
        comparison_model_dirs=[
            "models/baseline",
            "models/creator"
        ]
    )
    app.launch(server_name="0.0.0.0")
```

## 5. Deployment

### 5.1. Local Deployment

For local development and testing:

```bash
# Start the frontend application
python frontend/app.py
```

### 5.2. Production Deployment

For sharing or production use:

- **Hugging Face Spaces**: Deploy as a Gradio app on Spaces
- **Docker**: Package as a Docker container
- **Cloud Services**: Deploy on cloud platforms (AWS, GCP, Azure)

## 6. Frontend Development Plan

### 6.1. Implementation Sequence

1. **Core Components**:
   - Basic training visualization
   - Simple text generation interface

2. **Enhanced Features**:
   - Judge evaluation interface
   - Model comparison tools

3. **Advanced Features**:
   - Interactive training visualizations
   - Advanced prompt templates
   - Result sharing and export

### 6.2. UI Design Principles

- **Clean and Intuitive**: Focus on usability
- **Responsive**: Works on different devices
- **Informative**: Provide context and explanations
- **Visually Appealing**: Use consistent color schemes and typography

## 7. Next Steps

After implementing the frontend:

1. Conduct user testing
2. Add additional visualizations as needed
3. Enhance model interaction capabilities
4. Document usage instructions for end-users 