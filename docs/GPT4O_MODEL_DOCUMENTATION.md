# GPT-4o Output Token Prediction Model

## Documentation

**Project:** LLM Output Token Length Prediction
**Model Target:** GPT-4o
**Date:** February 2026
**Hardware:** NVIDIA L4 GPU (24GB)

---

## 1. Overview

This model predicts the output token count for GPT-4o responses given an input prompt. It uses a DistilBERT encoder with a classification head to predict output length bins, which are then converted to token count estimates.

### Use Cases
- Cost estimation for GPT-4o API calls
- Resource planning and budgeting
- Request scheduling and load balancing
- User feedback on expected response length

---

## 2. Data

### 2.1 Data Source

| Property | Value |
|----------|-------|
| **Dataset** | ShareGPT-X (HuggingFace) |
| **Source** | `DSULT-Core/ShareGPT-X` |
| **Config** | `Simple-ShareGPT` |
| **Split** | `full` |

### 2.2 Data Description

The ShareGPT-X dataset contains real conversations from GPT-4o. We extracted prompt-response pairs and computed token counts using **tiktoken** (cl100k_base encoding).

**Data Fields:**
```json
{
  "prompt": "User's input prompt text",
  "output_length": 256,
  "model": "gpt-4o",
  "temperature": 1.0
}
```

### 2.3 Dataset Statistics

| Metric | Value |
|--------|-------|
| **Total Samples** | 30,000 |
| **Training Samples** | 27,000 |
| **Validation Samples** | 3,000 |
| **Train/Val Split** | 90% / 10% |

**Output Token Length Distribution:**

| Statistic | Value |
|-----------|-------|
| Minimum | 1 token |
| Maximum | 4,094 tokens |
| Mean | 467.5 tokens |
| Median | 420.0 tokens |
| Std Dev | 378.3 tokens |

**Model Distribution in Dataset:**

| Model | Count | Percentage |
|-------|-------|------------|
| gpt-4o | 29,333 | 97.8% |
| gpt-4o-mini | 632 | 2.1% |
| gpt-4o-canmore | 25 | 0.1% |
| Other variants | 10 | <0.1% |

---

## 3. Model Architecture

### 3.1 Architecture Overview

```
Input Prompt
     │
     ▼
┌─────────────────────┐
│  DistilBERT Encoder │  (66M params)
│  (distilbert-base)  │
└─────────────────────┘
     │
     ▼ [CLS] token (768-dim)
┌─────────────────────┐
│   Prediction Head   │
│  Linear(768 → 512)  │
│       ReLU          │
│  Linear(512 → 256)  │
│       ReLU          │
│  Linear(256 → 20)   │
└─────────────────────┘
     │
     ▼
  20 Bin Logits → Softmax → Token Estimate
```

### 3.2 Model Specifications

| Component | Specification |
|-----------|---------------|
| **Encoder** | DistilBERT-base-uncased |
| **Encoder Params** | 66M |
| **Hidden Size** | 768 |
| **Max Sequence Length** | 512 tokens |
| **Prediction Head** | 3-layer MLP (768→512→256→20) |
| **Output** | 20-class classification (log-scale bins) |
| **Total Parameters** | 66.9M |
| **Model Size** | 766 MB |

### 3.3 Binning Strategy

Output lengths are discretized into **20 logarithmic bins** from 1 to 16,384 tokens:

```
Bin 0:  [1, 2)
Bin 1:  [2, 4)
Bin 2:  [4, 6)
...
Bin 10: [207, 337)
Bin 11: [337, 548)
Bin 12: [548, 891)
Bin 13: [891, 1448)
...
Bin 19: [10066, 16384)
```

The final token prediction is computed as the **expected value** (weighted average of bin centers by their probabilities).

---

## 4. Training

### 4.1 Training Configuration

| Parameter | Value |
|-----------|-------|
| **Optimizer** | AdamW |
| **Learning Rate** | 2e-5 |
| **Weight Decay** | 0.01 |
| **Batch Size** | 32 |
| **Epochs** | 5 |
| **Best Epoch** | 3 |
| **Mixed Precision** | FP16 (AMP) |
| **Loss Function** | Cross-Entropy + MSE (λ=0.95) |

### 4.2 Loss Function

Combined loss for soft-label classification:

```
L = λ × CrossEntropy(logits, soft_labels) + (1-λ) × MSE(predicted, actual)
```

Where:
- λ = 0.95
- Soft labels spread probability to adjacent bins

### 4.3 Training Results

| Epoch | Train Loss | Train MAE | Val MAE | Val RMSE | Bin Acc |
|-------|------------|-----------|---------|----------|---------|
| 1 | 2.48 | 316.5 | 279.8 | 366.2 | 25.1% |
| 2 | 2.24 | 262.3 | 272.4 | 354.1 | 26.0% |
| **3** | **2.17** | **242.8** | **268.0** | **349.4** | **26.5%** |
| 4 | 2.10 | 227.2 | 268.0 | 351.9 | 26.0% |

**Best Model:** Epoch 3 with Validation MAE of **268.0 tokens**

---

## 5. Evaluation Results

### 5.1 Regression Metrics

| Metric | Value |
|--------|-------|
| **MAE** | 268.0 tokens |
| **RMSE** | 349.4 tokens |

### 5.2 Classification Metrics

| Metric | Value |
|--------|-------|
| **Bin Accuracy** | 26.5% |
| **Top-2 Bin Accuracy** | ~45% |

### 5.3 Within-Range Accuracy

| Range | Accuracy |
|-------|----------|
| Within 10% | 8.4% |
| Within 25% | 19.6% |
| Within 50% | 35.0% |

### 5.4 Confidence Interpretation

The model outputs a probability distribution over 20 bins. Confidence scores indicate:

| Confidence | Interpretation |
|------------|----------------|
| 5% | Random guess (baseline) |
| 15-25% | Moderate certainty |
| 25-40% | Good prediction |
| >40% | High confidence |

---

## 6. Inference Performance

### 6.1 Hardware

- **GPU:** NVIDIA L4 (24GB)
- **Framework:** PyTorch 2.x
- **Precision:** FP32 inference

### 6.2 Latency (Single Inference)

| Metric | Value |
|--------|-------|
| **Mean Latency** | 5.01 ms |
| **Min Latency** | 4.75 ms |
| **Max Latency** | 5.53 ms |

### 6.3 Throughput (Batch Inference)

| Batch Size | Total Time | Per Sample | Throughput |
|------------|------------|------------|------------|
| 1 | 4.70 ms | 4.70 ms | 213 samples/sec |
| 8 | 9.72 ms | 1.21 ms | 823 samples/sec |
| 16 | 9.30 ms | 0.58 ms | 1,721 samples/sec |
| 32 | 9.29 ms | 0.29 ms | **3,443 samples/sec** |

---

## 7. Usage

### 7.1 Command Line Interface

```bash
# Single prediction
python scripts/predict.py "Write a Python function to sort a list"

# Interactive mode
python scripts/predict.py -i

# JSON output
python scripts/predict.py --json "Your prompt here"

# From stdin
echo "Your prompt" | python scripts/predict.py --stdin
```

### 7.2 Python API

```python
from scripts.predict import TokenPredictor

# Load model
predictor = TokenPredictor("checkpoints/gpt4o_encoder/best_model.pt")

# Predict
result = predictor.predict("Explain machine learning")

print(f"Predicted tokens: {result['predicted_tokens']}")
print(f"Confidence: {result['confidence_pct']}")
print(f"Token range: {result['likely_range']}")
```

### 7.3 Example Output

```
=======================================================
  GPT-4o Output Token Prediction
=======================================================
Prompt: Explain the difference between machine learning and deep learning
-------------------------------------------------------
Predicted Tokens: 956
Confidence:       29.3%
Token Range:      548-891
=======================================================
```

---

## 8. Files and Structure

```
llm_output_token_prediction/
├── checkpoints/
│   └── gpt4o_encoder/
│       ├── best_model.pt          # Trained model (766 MB)
│       └── config.yaml            # Training config
├── data/
│   ├── gpt4o_train.jsonl          # Training data (27K samples)
│   └── gpt4o_train_val.jsonl      # Validation data (3K samples)
├── scripts/
│   ├── predict.py                 # Inference script
│   ├── prepare_gpt4o_data.py      # Data preparation
│   └── train_api_encoder.py       # Training script
└── src/
    └── models/
        └── encoders/
            └── api_encoder.py     # Model architecture
```

---

## 9. Limitations

1. **Token Range:** Trained on outputs 1-4,094 tokens; extrapolation beyond may be less accurate
2. **Model Specificity:** Optimized for GPT-4o; may not generalize to other models
3. **Prompt Length:** Input prompts truncated to 512 tokens
4. **Uncertainty:** Output length is inherently variable; predictions are estimates
5. **Context:** Does not account for system prompts or conversation history

---

## 10. Summary

| Aspect | Value |
|--------|-------|
| **Model** | DistilBERT + MLP Head |
| **Parameters** | 66.9M |
| **Training Data** | 30K GPT-4o conversations |
| **Best MAE** | 268.0 tokens |
| **Inference Latency** | ~5 ms (single) |
| **Max Throughput** | 3,443 samples/sec |
| **Model Size** | 766 MB |

---

## 11. Citation

Based on the paper: "Predicting LLM Output Length via Entropy-Guided Representations" (ICLR 2026)

Data source: ShareGPT-X dataset from HuggingFace (`DSULT-Core/ShareGPT-X`)
