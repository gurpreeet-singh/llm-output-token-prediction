# LLM Output Token Prediction Service

## The Goal

**Predict how many tokens an LLM will generate BEFORE it generates them.**

This is NOT about controlling or limiting LLM output. This is about **forecasting the natural, non-deterministic behavior** of LLMs.

```
┌─────────────────────────────────────────────────────────────────┐
│                        THE PROBLEM                              │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│   User wants to call GPT-4 API with a prompt.                  │
│                                                                 │
│   Questions BEFORE calling:                                     │
│   - How many tokens will it generate?                          │
│   - How much will it cost?                                     │
│   - How long will it take?                                     │
│                                                                 │
│   WITHOUT this service: Unknown until API call completes       │
│   WITH this service: Predict upfront, then decide              │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## Why This Matters

| Use Case | Benefit |
|----------|---------|
| **Cost Estimation** | Know API costs before spending money |
| **Resource Planning** | Allocate GPU memory appropriately |
| **Timeout Management** | Set appropriate timeouts for requests |
| **User Experience** | Show estimated wait times |
| **Budget Control** | Reject prompts that would be too expensive |
| **Load Balancing** | Route requests based on expected length |

---

## System Overview

```mermaid
flowchart TB
    subgraph Input
        P[User Prompt]
    end

    subgraph Predictor["Prediction Service"]
        direction TB
        E1[Encoder] --> E2[Entropy/Features]
        E2 --> PH[Prediction Head]
        PH --> BIN[20 Bins]
        BIN --> LEN[Predicted Length]
    end

    subgraph Output
        PRED[Predicted Tokens: ~350]
        CONF[Confidence: 85%]
        COST[Est. Cost: $0.02]
    end

    P --> Predictor
    Predictor --> Output

    style Predictor fill:#e1f5fe
    style Output fill:#c8e6c9
```

---

## Two Approaches

We have **two methods** to predict output length, each suited for different scenarios:

### Comparison

| Aspect | EGTP (Entropy-Guided) | DistilBERT Encoder |
|--------|----------------------|-------------------|
| **Use Case** | Open-source LLMs (Llama, Qwen) | API-based LLMs (GPT-4, Claude) |
| **Input** | LLM's internal hidden states | Raw prompt text |
| **Model Size** | Uses full LLM (~7-8B params) | Lightweight (~66M params) |
| **Accuracy** | Higher (uses LLM's own signals) | Good (learned patterns) |
| **Speed** | Slower (needs LLM forward pass) | Faster (small model) |
| **Memory** | 14-16 GB | ~0.5 GB |

---

## Approach 1: EGTP (Entropy-Guided Token Pooling)

**Best for:** Open-source models where you have access to internal states.

### How It Works

```mermaid
flowchart LR
    subgraph Step1["Step 1: Prefill"]
        PROMPT[Prompt] --> LLM[Frozen LLM<br/>Llama-3-8B]
        LLM --> HS[Hidden States<br/>per token]
        LLM --> LOGITS[Logits<br/>per token]
    end

    subgraph Step2["Step 2: Entropy"]
        LOGITS --> ENT[Compute Entropy<br/>H = -Σ p log p]
    end

    subgraph Step3["Step 3: Pool"]
        HS --> POOL[Entropy-Weighted<br/>Pooling]
        ENT --> POOL
        POOL --> VEC[Single Vector<br/>4096 dims]
    end

    subgraph Step4["Step 4: Predict"]
        VEC --> MLP[Prediction Head<br/>MLP]
        MLP --> BINS[20 Bin<br/>Probabilities]
        BINS --> LENGTH[Predicted<br/>Length]
    end

    style Step1 fill:#fff3e0
    style Step2 fill:#e3f2fd
    style Step3 fill:#f3e5f5
    style Step4 fill:#e8f5e9
```

### The Entropy Insight

**Key Idea:** Tokens where the LLM is "uncertain" (high entropy) are more informative about response complexity.

```
Prompt: "What is 2+2?"

Token entropies:
  "What"  → Low entropy (common word)
  "is"    → Low entropy (predictable)
  "2+2"   → Low entropy (simple math)
  "?"     → Low entropy (expected)

Result: Low overall complexity → Short response predicted
```

```
Prompt: "Explain the philosophical implications of quantum mechanics"

Token entropies:
  "Explain"        → Medium entropy
  "philosophical"  → HIGH entropy (complex concept)
  "implications"   → HIGH entropy (abstract)
  "quantum"        → HIGH entropy (technical)
  "mechanics"      → Medium entropy

Result: High complexity signals → Long response predicted
```

### Entropy Formula

```
For each token position i:

    H_i = -Σ P(v|x<i) × log P(v|x<i)

    where P(v|x<i) is the probability of vocabulary token v
    given all previous tokens
```

### Entropy-Weighted Pooling

```
1. Compute attention weights from entropy:

   w_i = softmax(H_i) = exp(H_i) / Σ exp(H_j)

2. Pool hidden states:

   h_pooled = Σ w_i × h_i

   High-entropy tokens contribute more to final representation
```

### Architecture Diagram

```mermaid
flowchart TB
    subgraph LLM["Frozen LLM (Llama-3-8B)"]
        direction TB
        TOK[Tokenizer] --> EMB[Embeddings]
        EMB --> T1[Transformer Layer 1]
        T1 --> T2[Transformer Layer 2]
        T2 --> TN[... Layer 32]
        TN --> HIDDEN[Hidden States<br/>Shape: seq_len × 4096]
        TN --> HEAD[LM Head]
        HEAD --> LOGITS2[Logits<br/>Shape: seq_len × vocab_size]
    end

    subgraph Entropy["Entropy Computation"]
        LOGITS2 --> SOFTMAX[Softmax]
        SOFTMAX --> ENTROPYC[H = -Σ p log p]
        ENTROPYC --> WEIGHTS[Attention Weights<br/>w = softmax H]
    end

    subgraph Pooling["Entropy-Guided Pooling"]
        HIDDEN --> MULT[Weighted Sum]
        WEIGHTS --> MULT
        MULT --> POOLED[Pooled Vector<br/>Shape: 4096]
    end

    subgraph PredHead["Prediction Head (Trainable)"]
        POOLED --> L1[Linear 4096→512]
        L1 --> ACT1[LayerNorm + GELU]
        ACT1 --> L2[Linear 512→256]
        L2 --> ACT2[LayerNorm + GELU]
        ACT2 --> L3[Linear 256→20]
        L3 --> BINOUT[20 Bin Logits]
    end

    subgraph Output["Output"]
        BINOUT --> SM[Softmax]
        SM --> DIST[Probability Distribution]
        DIST --> EXPECT[Expected Length<br/>E[L] = Σ p_i × center_i]
    end

    style LLM fill:#fff3e0
    style Entropy fill:#e3f2fd
    style Pooling fill:#f3e5f5
    style PredHead fill:#e8f5e9
    style Output fill:#fce4ec
```

---

## Approach 2: DistilBERT Encoder

**Best for:** API-based models (GPT-4, Claude) where you can't access internal states.

### How It Works

```mermaid
flowchart LR
    subgraph Input
        PROMPT2[Prompt Text]
    end

    subgraph Encoder["DistilBERT Encoder"]
        PROMPT2 --> DBERT[DistilBERT<br/>66M params]
        DBERT --> CLS[CLS Token<br/>768 dims]
    end

    subgraph Predict["Prediction Head"]
        CLS --> MLP2[MLP<br/>768→512→256→20]
        MLP2 --> BINS2[20 Bins]
        BINS2 --> LEN2[Predicted Length]
    end

    style Encoder fill:#e3f2fd
    style Predict fill:#e8f5e9
```

### Why DistilBERT?

- **Lightweight:** Only 66M parameters vs 8B for Llama
- **Fast:** ~10ms inference
- **No LLM needed:** Works with just the prompt text
- **Pre-trained:** Already understands language structure

### Limitation

Without access to the target LLM's internal states, predictions are based purely on prompt patterns. Less accurate than EGTP but much more practical for API models.

---

## The Prediction Head (Shared by Both Approaches)

Both approaches feed their representation into the same prediction head:

```mermaid
flowchart TB
    subgraph Input
        REP[Representation Vector<br/>4096 EGTP / 768 DistilBERT]
    end

    subgraph MLP["2-Layer MLP"]
        REP --> PROJ[Projection Layer]
        PROJ --> L1B[Linear → 512]
        L1B --> N1[LayerNorm]
        N1 --> A1[GELU Activation]
        A1 --> D1[Dropout 0.1]
        D1 --> L2B[Linear → 256]
        L2B --> N2[LayerNorm]
        N2 --> A2[GELU Activation]
        A2 --> D2[Dropout 0.1]
        D2 --> L3B[Linear → 20]
    end

    subgraph Output
        L3B --> LOGITS3[20 Bin Logits]
        LOGITS3 --> SOFT[Softmax]
        SOFT --> PROBS[Bin Probabilities]
        PROBS --> EXPECTED[Expected Length]
        PROBS --> CONF2[Confidence Score]
    end

    style MLP fill:#e8f5e9
```

### Why 20 Bins?

Output lengths are discretized into 20 logarithmic bins:

```
Bin 0:  1-4 tokens      (very short)
Bin 1:  5-10 tokens
Bin 2:  11-20 tokens
Bin 3:  21-40 tokens
...
Bin 18: 4096-6000 tokens
Bin 19: 6001-8192 tokens (very long)
```

**Logarithmic scale:** More granularity for common short responses, less for rare long ones.

---

## Training Data: Why It's Essential

### The Core Question

> "How does the system learn to predict output lengths?"

**Answer:** By observing real LLM behavior.

### What Training Data Contains

```json
{"prompt": "What is 2+2?", "output_length": 15, "model": "llama-3-8b"}
{"prompt": "Explain quantum physics", "output_length": 487, "model": "llama-3-8b"}
{"prompt": "Write a poem about rain", "output_length": 156, "model": "llama-3-8b"}
{"prompt": "List 5 colors", "output_length": 23, "model": "llama-3-8b"}
```

Each record = **One observation of LLM behavior**

### Data Collection Flow

```mermaid
flowchart TB
    subgraph Collection["Data Collection Phase"]
        direction TB
        PROMPTS[prompts.txt<br/>10,000 diverse prompts]
        PROMPTS --> SCRIPT[collect_data.py]
        SCRIPT --> REALLLM[Real LLM<br/>Llama/Qwen/GPT-4]
        REALLLM --> RESPONSE[Generated Response]
        RESPONSE --> COUNT[Count Tokens]
        COUNT --> SAVE[Save to train.jsonl]
    end

    subgraph Data["Training Data"]
        SAVE --> JSONL[train.jsonl<br/>prompt + output_length pairs]
    end

    style Collection fill:#fff3e0
    style Data fill:#c8e6c9
```

### Why Observe Real LLM Behavior?

LLM output length is **non-deterministic** and depends on:

```
┌─────────────────────────────────────────────────────────────┐
│ Factors Affecting Output Length                             │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│ 1. Prompt Complexity                                        │
│    "What is 2+2?" → Short                                  │
│    "Explain the history of Rome" → Long                    │
│                                                             │
│ 2. Question Type                                           │
│    Factual → Short                                         │
│    Explanatory → Medium                                    │
│    Creative → Variable                                     │
│                                                             │
│ 3. Instruction Style                                       │
│    "Briefly explain..." → Short                            │
│    "Explain in detail..." → Long                           │
│                                                             │
│ 4. Temperature Setting                                     │
│    Low (0.0-0.3) → More consistent                        │
│    High (0.7-1.0) → More variable                         │
│                                                             │
│ 5. The Specific LLM                                        │
│    GPT-4 tends to be more verbose                         │
│    Claude tends to be more structured                      │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

**The predictor learns these patterns from examples.**

---

## Training Process

```mermaid
flowchart TB
    subgraph Data
        TRAIN[Training Data<br/>80%]
        VAL[Validation Data<br/>10%]
        TEST[Test Data<br/>10%]
    end

    subgraph Training["Training Loop"]
        TRAIN --> BATCH[Batch of Prompts]
        BATCH --> FORWARD[Forward Pass]

        subgraph Forward["Forward Pass"]
            FWD1[1. Tokenize prompt]
            FWD2[2. Run through LLM]
            FWD3[3. Compute entropy]
            FWD4[4. Pool with weights]
            FWD5[5. Prediction head]
            FWD6[6. Get predicted length]
            FWD1 --> FWD2 --> FWD3 --> FWD4 --> FWD5 --> FWD6
        end

        FORWARD --> LOSS[Compute Loss<br/>Predicted vs Actual]
        LOSS --> BACKWARD[Backpropagation]
        BACKWARD --> UPDATE[Update Prediction Head<br/>LLM stays frozen]
    end

    subgraph Validation
        VAL --> METRICS[Compute Metrics<br/>MAE, RMSE]
        METRICS --> SAVE2[Save Best Model]
    end

    UPDATE --> |Next Epoch| BATCH
    UPDATE --> |Each Epoch| Validation

    style Training fill:#e3f2fd
    style Validation fill:#e8f5e9
```

### Loss Function

```
L = 0.95 × CrossEntropy(predicted_bins, soft_labels)
  + 0.05 × MSE(predicted_length, actual_length)
```

**Soft Labels:** Instead of hard "correct bin", nearby bins get partial credit.

```
If actual length is in Bin 5:

Hard label: [0, 0, 0, 0, 0, 1, 0, 0, ...]
Soft label: [0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.2, 0.02, ...]
                                      ↑
                               Highest at Bin 5,
                               but neighbors also have weight
```

---

## End-to-End Flow

```mermaid
flowchart TB
    subgraph Phase1["Phase 1: Data Collection"]
        P1[Diverse Prompts] --> LLM1[Run Through Real LLM]
        LLM1 --> D1[Record: prompt + length]
        D1 --> DATASET[Training Dataset]
    end

    subgraph Phase2["Phase 2: Training"]
        DATASET --> TRAINER[Training Loop]
        TRAINER --> |Frozen| LLM2[LLM Encoder]
        TRAINER --> |Trainable| HEAD[Prediction Head]
        HEAD --> CKPT[Saved Checkpoint]
    end

    subgraph Phase3["Phase 3: Inference"]
        NEWPROMPT[New Prompt] --> LOADED[Load Trained Model]
        LOADED --> PREDICT[Predict Length]
        PREDICT --> RESULT[Result:<br/>Tokens: 350<br/>Confidence: 87%<br/>Cost: $0.02]
    end

    Phase1 --> Phase2 --> Phase3

    style Phase1 fill:#fff3e0
    style Phase2 fill:#e3f2fd
    style Phase3 fill:#e8f5e9
```

---

## What Gets Trained vs What Stays Frozen

```mermaid
flowchart LR
    subgraph Frozen["FROZEN (Not Trained)"]
        LLM3[Llama-3-8B<br/>8 Billion Parameters]
        DBERT2[DistilBERT<br/>66 Million Parameters]
    end

    subgraph Trained["TRAINED"]
        HEAD2[Prediction Head<br/>~2 Million Parameters]
    end

    Frozen --> |Provides Features| Trained

    style Frozen fill:#ffcdd2
    style Trained fill:#c8e6c9
```

**Why freeze the LLM?**
- Already pre-trained on massive data
- Contains language understanding
- Too expensive to fine-tune
- Only need to train the small prediction head

---

## API Service Architecture

```mermaid
flowchart TB
    subgraph Clients
        C1[Web App]
        C2[Mobile App]
        C3[CLI Tool]
    end

    subgraph API["FastAPI Service"]
        ROUTE["/predict/single<br/>/predict/batch<br/>/predict/cost"]
        ROUTE --> VALID[Validate Request]
        VALID --> PRED[LengthPredictor]

        subgraph Predictor
            PRED --> |Open Source| EGTP2[EGTP Model]
            PRED --> |API Model| DBERT3[DistilBERT Model]
        end

        EGTP2 --> RESP[Build Response]
        DBERT3 --> RESP
    end

    subgraph Response
        RESP --> JSON[JSON Response<br/>tokens, confidence, cost]
    end

    C1 --> API
    C2 --> API
    C3 --> API
    API --> Response

    style API fill:#e3f2fd
```

### Example API Usage

```bash
# Request
curl -X POST http://localhost:8000/predict/single \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "Explain how neural networks learn",
    "model": "llama-3-8b",
    "temperature": 0.7
  }'

# Response
{
  "predicted_tokens": 385,
  "confidence": 0.82,
  "bin_distribution": [0.01, 0.02, ..., 0.15, 0.08, ...],
  "confidence_interval": {
    "low": 280,
    "high": 520
  },
  "estimated_cost": {
    "input_tokens": 12,
    "output_tokens": 385,
    "total_cost_usd": 0.024
  }
}
```

---

## Summary

| Component | Purpose |
|-----------|---------|
| **Goal** | Predict LLM output length BEFORE generation |
| **EGTP** | Uses LLM's entropy signals for open-source models |
| **DistilBERT** | Lightweight encoder for API-based models |
| **Prediction Head** | Small MLP that outputs 20 bin probabilities |
| **Training Data** | Observations of real LLM behavior (prompt → length) |
| **Training** | Teaches predictor to map prompts → expected lengths |
| **Inference** | Fast prediction without running full generation |

---

## Key Takeaway

```
┌─────────────────────────────────────────────────────────────────┐
│                                                                 │
│   Training Data = Observations of LLM behavior                 │
│                                                                 │
│   We're NOT training an LLM to produce specific lengths.       │
│                                                                 │
│   We're TRAINING A PREDICTOR to forecast what length           │
│   an LLM will naturally produce.                               │
│                                                                 │
│   The predictor learns patterns from thousands of examples     │
│   of real LLM outputs.                                         │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```
