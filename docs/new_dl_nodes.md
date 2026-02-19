# Deep Learning Node System Specification

## 1. Core Philosophy: The Tensor Graph
**"Everything is a Tensor."**
To be truly universal (Tabular, Text, Image, Audio), we must move away from "Dataframes" inside the model. The graph operates purely on Tensors. The "Input Nodes" act as the translation layer from raw data formats into Tensors.

## 2. Universal Layer Structure
The four-layer architecture remains, but with expanded capabilities for different modalities.

1.  **Layer 1: Data Adapters (The Translators)** - Converts raw data (CSV, JPG, String) -> Tensors.
2.  **Layer 2: Architecture (The Compute)** - Operates on Tensors `[B, ...]`.
3.  **Layer 3: Semantics** - Configures learning.
4.  **Layer 4: Execution** - Orchestrates the run.

---

## 3. Node Taxonomy (Universal Edition)

### A. Data Interface Nodes (The "Translators")
These nodes bridge the gap between human-readable data and machine-learnable tensors.

**1. Input: Tabular**
*   **Input:** Dataframe columns.
*   **Operation:** Normalization, One-Hot Encoding (internal).
*   **Output:** Tensor `[B, Features]` or `[B, 1, Features]`.

**2. Input: Image**
*   **Input:** File paths or Raw pixel data.
*   **Config:** `Resize (H, W)`, `Channels (RGB/Gray)`, `Normalization`.
*   **Output:** Tensor `[B, C, H, W]`.

**3. Input: Text / Sequence**
*   **Input:** Text column.
*   **Config:** `Tokenizer` (Word/Char/BPE), `Max Length`, `Padding`.
*   **Output:** Tensor `[B, Seq_Len]` (Integer IDs for embeddings).

**4. Input: Time Series**
*   **Input:** Windowed numerical data.
*   **Output:** Tensor `[B, Time_Steps, Features]`.

### B. Architecture Nodes (The "Body")
Divided by dimensionality to clarify compatibility.

#### 1D Ops (Tabular / Post-Process)
*   **Linear (Dense):** The bread and butter. Maps `In` -> `Out`.
*   **Dropout 1D:** Regularization.
*   **BatchNorm 1D:** Normalization.

#### 2D Ops (Vision / Spatial)
*   **Conv2D:** Extracts spatial features. `Kernel`, `Stride`, `Padding`.
*   **MaxPool2D / AvgPool2D:** Downsampling.
*   **BatchNorm 2D:** Spatial normalization.
*   **Global Avg Pooling:** The "Magic Bridge" from 2D -> 1D (Spatial -> Vector).

#### Sequence Ops (Text / Time)
*   **Embedding Table:** Converts Integer IDs (`Input: Text`) -> Dense Vectors `[B, S, Embed_Dim]`.
*   **RNN / LSTM / GRU:** Processes time. Output: `[B, S, Hidden]` or `[B, Hidden]`.
*   **Attention Block:** Self-attention mechanism (Transformer foundation).
*   **Position Encoding:** Adds time awareness to embeddings.

#### Dimensionality Shifters (The Glue)
*   **Flatten:** `[B, C, H, W]` -> `[B, C*H*W]` (Destructive).
*   **Reshape:** Explicit manual control.
*   **Permute:** Swap dimensions (e.g., `[B, S, C]` <-> `[B, C, S]`).
*   **Concatenate:** Fuses multi-modal paths (e.g., Image Vector + Meta-data Vector).

### C. Head Nodes (Task Definitions)
These accept a feature vector `[B, Features]` and produce the final result.

*   **Classification Head:** Output `[B, N_Classes]`.
*   **Regression Head:** Output `[B, N_Values]`.
*   **segmentation Head (Future):** Output `[B, Classes, H, W]` (Spatial mask).

---

## 4. Example Workflows (The "Proof")

### Scenario 1: Tabular Analysis (House Price)
1.  **Input: Tabular** (Columns: SqFt, Rooms) -> `[B, 2]`
2.  **Linear** (64) -> `ReLU` -> **Linear** (64) -> `ReLU`
3.  **Regression Head** (1 Output)
4.  **Loss:** MSE

### Scenario 2: Image Classification (MNIST/CIFAR)
1.  **Input: Image** (28x28, 1ch) -> `[B, 1, 28, 28]`
2.  **Conv2D** (32 filters) -> `ReLU` -> **MaxPool2D**
3.  **Conv2D** (64 filters) -> `ReLU` -> **MaxPool2D**
4.  **Global Avg Pool** -> `[B, 64]` (Converted to 1D vector)
5.  **Classification Head** (10 Classes)
6.  **Loss:** CrossEntropy

### Scenario 3: Text Sentiment Analysis (NLP)
1.  **Input: Text** ("Fast processing") -> `[B, 50]` (Token IDs)
2.  **Embedding Node** (Vocab: 10k, Dim: 128) -> `[B, 50, 128]`
3.  **LSTM** (Hidden: 64, Return Sequences: False) -> `[B, 64]` (Last state)
4.  **Classification Head** (Positive/Negative)
5.  **Loss:** BCE / CrossEntropy

### Scenario 4: Multi-Modal (House Price + Photo)
1.  *Path A:* **Input: Image** (House Photo) -> **CNN** -> **Global Pool** -> `[B, 64]`
2.  *Path B:* **Input: Tabular** (SqFt, Year) -> **Linear** -> `[B, 16]`
3.  **Concatenate** (Inputs: A, B) -> `[B, 80]`
4.  **Linear** -> `ReLU`
5.  **Regression Head**
6.  **Loss:** MSE

---

## 5. Implementation Roadmap (Phased Delivery)

**Phase 1: The Core (Universal Tabular)**
*   Implement `Input: Tabular` (Tensor converter).
*   Implement `Linear`, `Activation`, `Dropout`.
*   Implement `Target`, `Loss`, `Optimizer`.
*   *Result:* Fully distinct graph system solving the "Tabular" problem correctly.

**Phase 2: Vision Pack**
*   Implement `Input: Image` (File loader/Resizer).
*   Implement `Conv2D`, `Pool2D`, `Flatten`, `GlobalAvgPool`.
*   *Result:* Users can build LeNet, AlexNet, ResNet blocks.

**Phase 3: Sequence Pack**
*   Implement `Input: Text` (Tokenizer wrapper).
*   Implement `Embedding`, `RNN/LSTM`.
*   *Result:* Sentiment analysis, time-series forecasting.

**Phase 4: Advanced/Graph**
*   Implement `Concatenate` (Multi-modal).
*   Implement `Skip Connections` (Residual Add).
*   *Result:* Complex expert systems.

## 6. Implementation Rules
1.  **Shape Inference:** Nodes should *try* to auto-detect input shapes, but offer manual overrides.
2.  **Dimension Checks:** A `Conv2D` receiving a 2D tensor `[B, F]` must fail gracefully ("Expected 4D input, got 2D").
3.  **Dtype Strictness:** Embeddings require `Int64` inputs. Convs require `Float32`. Enforce this at the connection logic.