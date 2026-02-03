# LLM Output Token Prediction Service

Predict LLM output token counts based on the ICLR 2026 paper "Predicting LLM Output Length via Entropy-Guided Representations".

## Trained Models

| Model | Target LLM | MAE | Latency |
|-------|------------|-----|---------|
| **GPT-4o Predictor** | GPT-4o | 268 tokens | ~5ms |

## Quick Start (GPT-4o Predictor)

```bash
# Clone repository
git clone https://github.com/gurpreeet-singh/llm-output-token-prediction.git
cd llm-output-token-prediction

# Install dependencies (minimal for inference)
pip install -r requirements-inference.txt

# Download model weights (see below)
# Place at: checkpoints/gpt4o_encoder/best_model.pt

# Run prediction
python scripts/predict.py "Write a Python function to sort a list"
```

### Output Example

```
=======================================================
  GPT-4o Output Token Prediction
=======================================================
Prompt: Write a Python function to sort a list
-------------------------------------------------------
Predicted Tokens: 755
Confidence:       21.0%
Token Range:      548-891
=======================================================
```

## Model Weights Download

**Model weights (~766 MB) are NOT included in git due to size.**

### Option 1: HuggingFace Hub (Recommended)

```bash
pip install huggingface_hub

python -c "
from huggingface_hub import hf_hub_download
import os

os.makedirs('checkpoints/gpt4o_encoder', exist_ok=True)

# Download model
hf_hub_download(
    repo_id='gurpreets64/gpt4o-output-token-predictor',
    filename='best_model.pt',
    local_dir='checkpoints/gpt4o_encoder'
)

# Download config
hf_hub_download(
    repo_id='gurpreets64/gpt4o-output-token-predictor',
    filename='config.yaml',
    local_dir='checkpoints/gpt4o_encoder'
)
print('Model downloaded!')
"
```

### Option 2: Direct Download

- **Model**: [best_model.pt](https://huggingface.co/gurpreets64/gpt4o-output-token-predictor/resolve/main/best_model.pt)
- **Config**: [config.yaml](https://huggingface.co/gurpreets64/gpt4o-output-token-predictor/resolve/main/config.yaml)

Place at:
```
checkpoints/gpt4o_encoder/best_model.pt
checkpoints/gpt4o_encoder/config.yaml
```

## Usage

### Command Line Interface

```bash
# Single prediction
python scripts/predict.py "Your prompt here"

# Interactive mode
python scripts/predict.py -i

# JSON output (for integration)
python scripts/predict.py --json "Your prompt"

# From stdin (for piping)
echo "Your prompt" | python scripts/predict.py --stdin
```

### Python API

```python
from scripts.predict import TokenPredictor

# Load model (do this once)
predictor = TokenPredictor("checkpoints/gpt4o_encoder/best_model.pt")

# Predict
result = predictor.predict("Explain machine learning")

print(f"Predicted tokens: {result['predicted_tokens']}")  # 956
print(f"Confidence: {result['confidence_pct']}")          # 29.3%
print(f"Token range: {result['likely_range']}")           # 548-891
```

## Files Required for Inference

```
llm_output_token_prediction/
├── checkpoints/
│   └── gpt4o_encoder/
│       ├── best_model.pt           # Model weights (766 MB) - DOWNLOAD
│       └── config.yaml             # Model config
├── src/
│   └── models/
│       └── encoders/
│           └── api_encoder.py      # Model architecture
├── scripts/
│   └── predict.py                  # Inference script
└── requirements-inference.txt      # Minimal dependencies
```

## Model Performance

### Accuracy Metrics

| Metric | Value | Description |
|--------|-------|-------------|
| **MAE** | 268 tokens | Average prediction error |
| **RMSE** | 349 tokens | Root mean square error |
| **Bin Accuracy** | 26.5% | Correct bin prediction (20 bins) |

### Speed Metrics

| Metric | Value |
|--------|-------|
| **Single Inference** | ~5 ms |
| **Throughput (batch=32)** | 3,443 samples/sec |
| **Model Size** | 766 MB |
| **Parameters** | 66.9M |

## Training Data

| Property | Value |
|----------|-------|
| **Source** | ShareGPT-X (HuggingFace) |
| **Total Samples** | 30,000 |
| **Train/Val Split** | 27,000 / 3,000 |
| **Token Range** | 1 - 4,094 |
| **Mean Tokens** | 467.5 |

## Retrain the Model (Optional)

```bash
# Install full dependencies
pip install -r requirements.txt

# Prepare GPT-4o data from ShareGPT-X
python scripts/prepare_gpt4o_data.py \
    --output data/gpt4o_train.jsonl \
    --max-samples 30000

# Train model
python scripts/train_api_encoder.py \
    --data data/gpt4o_train.jsonl \
    --val-data data/gpt4o_train_val.jsonl \
    --output-dir checkpoints/gpt4o_encoder \
    --epochs 5 \
    --batch-size 32
```

## Requirements

### Inference Only
```
torch>=2.1.0
transformers>=4.35.0
numpy>=1.24.0
```

### Full (Training + Inference)
```
torch>=2.1.0
transformers>=4.35.0
datasets>=2.14.0
tiktoken>=0.5.0
numpy>=1.24.0
tqdm>=4.66.0
loguru>=0.7.0
```

## Architecture

```
Input Prompt
     │
     ▼
┌──────────────────────┐
│   DistilBERT Encoder │  (66M parameters)
└──────────────────────┘
     │
     ▼ [CLS] token (768-dim)
┌──────────────────────┐
│   Prediction Head    │
│   768 → 512 → 256    │
│        → 20 bins     │
└──────────────────────┘
     │
     ▼
  Token Prediction
```

## Documentation

See `docs/GPT4O_MODEL_DOCUMENTATION.md` for detailed documentation including:
- Data collection methodology
- Model architecture details
- Training configuration
- Evaluation metrics
- Confidence interpretation

## License

MIT License
