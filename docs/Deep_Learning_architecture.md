# Deep Learning Architecture – Design Contract

This document defines the **Deep Learning (DL) architecture** for the app.
It exists to:
- prevent monolithic implementations
- enforce performance-aware design
- define clear node responsibilities
- guide incremental DL expansion without rewrites

This document is **authoritative** for all DL-related work.

---

## 1. Scope & Intent

### 1.1 Current Scope (Strict)
- Only **Neural Networks (NNs)** are implemented initially
- Focus is on:
  - fully connected networks
  - basic architectural experimentation
- No attempt is made to support *all* DL paradigms at once

CNNs, RNNs, Transformers, etc. are **future extensions**, not v1 goals.

---

### 1.2 What This DL System Is
- A **visual neural network specification system**
- A **structured way to define, compile, and train networks**
- A **playground**, not a low-level DL framework

---

### 1.3 What This DL System Is NOT
- Not a neuron-level simulator
- Not a custom autograd engine
- Not a replacement for PyTorch / TensorFlow
- Not a real-time training system

All heavy math is delegated to **existing DL backends**.

---

## 2. Optimization & Code Health Contract (CRITICAL)

### 2.1 No Monolithic DL Files
- No single DL file should exceed reasonable size
- Responsibilities MUST be split by role
- DL code must be modular by design, not refactored later

> Any DL file that begins to accumulate unrelated logic must be split immediately.

---

### 2.2 Execution vs Specification Separation
- Node graphs are **specifications**
- They do NOT execute training step-by-step
- Training is compiled and executed in backend engines

This prevents:
- slow Python loops
- duplicated logic
- unmaintainable execution graphs

---

### 2.3 Performance Principles
- Compilation happens **once per run**
- Training dominates runtime (acceptable)
- UI responsiveness is mandatory
- Visualization is optional and bounded

Optimization is **intentional**, not premature.

---

## 3. DL Tab Architecture

### 3.1 DL Lives in a Dedicated Tab
- Same process as ML
- Shared datasets
- Shared memory and cache
- Separate visual and logical scope

DL nodes must not interfere with classical ML pipelines.

---

## 4. Neural Network is Split Into Roles

The neural network is NOT a single god-node.
It is composed of **role-specific nodes**.

This ensures:
- clarity
- modularity
- safe experimentation
- long-term extensibility

---

## 5. Core DL Nodes (v1)

### 5.1 Network Architecture Node (Expandable Core)

**Role:** Structural definition only.

This node defines:
- layer order
- neuron counts
- connectivity (sequential / residual / parallel)
- input and output dimensions

#### UI Behavior
- Collapsed view: compact summary
- Double-click: expands internal architecture
- Internal view is scaled down for space efficiency
- Preview is disabled for very large networks with warnings

#### Controls
- Add / remove layer
- Reorder layers
- Set neuron count per layer
- Choose layer type (Dense only in v1)

#### Explicitly Does NOT Handle
- activations
- weights
- training
- gradients

This node is a **blueprint**, not an executor.

---

### 5.2 Activation Configuration Node

**Role:** Assigns activation behavior.

This node:
- assigns activation functions to layers
- supports:
  - global activation
  - per-layer overrides
- keeps architecture visually clean

#### Controls
- Activation type (ReLU, Sigmoid, Tanh, Linear, etc.)
- Mapping:
  - all layers
  - selected layers
- Output-layer activation override

No math is executed here — only configuration.

---

### 5.3 Initialization & Regularization Node

**Role:** Stability and generalization.

This node defines:
- weight initialization
- regularization strategies

#### Controls
- Initialization:
  - Xavier
  - He
  - Normal
- Regularization:
  - Dropout (rate)
  - Batch Normalization (toggle)
  - L1 / L2 (strength)

This node modifies how the network is **prepared**, not trained.

---

### 5.4 Training Strategy Node

**Role:** Learning configuration and execution trigger.

This node defines:
- how learning happens
- but does NOT define gradients

#### Controls
- Optimizer (SGD, Adam, RMSProp)
- Learning rate
- Learning rate schedule (optional)
- Loss function
- Epochs
- Batch size
- Device (CPU / GPU)

When executed:
- the network specification is compiled
- backend autograd handles backprop
- training runs outside UI thread

---

### 5.5 Evaluation & Inference Node

**Role:** Meaning and interpretation of results.

Defines:
- evaluation metrics
- validation strategy
- inference behavior

#### Controls
- Metrics (accuracy, loss, etc.)
- Validation split or dataset
- Prediction mode
- Thresholds (classification)

Keeps training and evaluation **decoupled**.

---

### 5.6 Visualization / Introspection Node (Optional)

**Role:** Insight only.

Handles:
- loss curves
- activation distributions
- weight histograms
- gradient norms (read-only)

#### Rules
- Visualization is optional
- Disabled automatically for large networks
- Must never affect training correctness

---

## 6. Mini Nodes (Advanced / Optional Mode)

Mini nodes exist for **structural flexibility**, not math control.

### Allowed Mini Nodes
- Dense Layer Node
- Activation Node
- Dropout Node
- Concatenate Node
- Residual Add Node

### Forbidden
- Per-neuron nodes
- Manual gradient wiring
- Custom backprop logic
- Arbitrary cycles

Mini-node graphs are:
- validated
- compiled
- executed by backend engines

---

## 7. Compilation Model (Non-Negotiable)

When user clicks **Train**:

1. Read architecture specification
2. Apply activation configuration
3. Apply initialization & regularization
4. Compile into backend model (PyTorch / TF)
5. Run training
6. Stream logs and metrics back

The node graph is **never executed directly**.

---

## 8. Visualization Limits & Warnings

- Small networks → full preview
- Medium networks → simplified preview
- Large networks → preview disabled

Warnings must state clearly:
> “Visualization disabled due to network size. Training unaffected.”

---

## 9. Future Extensions (Out of Scope for v1)

Planned but not implemented yet:
- CNN blocks
- RNN / LSTM
- Transformer blocks
- Custom loss nodes
- Multi-head architectures

These will reuse the same **role-based design**.

---

## 10. Guiding Principles (Final)

- Structure over magic
- Specification over execution
- Safety over cleverness
- Incremental growth over completeness
- Optimization through architecture, not heroics

> If a DL feature risks correctness, performance, or maintainability — it is postponed.

---
