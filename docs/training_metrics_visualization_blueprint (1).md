# 📊 Real-Time Training Metrics & Visualization System
## Design Blueprint (Metric–Visualization Architecture)

**Status:** Approved  
**Purpose:** Authoritative reference for implementing real-time, node-based training metrics and visualization.

---

## 1. Purpose & Scope

This document defines the **end-to-end design** for implementing real-time, user-configurable training graphs in the application.

The system supports:
- Live neural network training
- Human-in-the-loop parameter tuning (no training pause)
- Node-based, user-controlled visualization
- Strict separation between training, metrics, and UI

This file is the **single source of truth**.  
All agents must follow it.

---

## 2. Core Principles (Non‑Negotiable)

### 2.1 Metrics ≠ Visualization
Metrics represent **training facts**.  
Graphs are **views** of those facts.

They must never be coupled.

### 2.2 Training Is UI‑Agnostic
- Training must run headless
- Visualization is optional
- Training code must never import UI code

### 2.3 Observability, Not Intrusion
Visualization nodes **observe** metrics.
They never alter training behavior.

### 2.4 User Choice
- Graphs are nodes
- Nothing auto-renders
- User decides what to visualize
- Nodes can be added/removed live

---

## 3. High-Level Architecture

Training Pipeline  
→ Metric Nodes (headless)  
→ Metric Bus (pub/sub)  
→ Visualization Nodes (PyQtGraph)

---

## 4. Metric Nodes

### 4.1 Definition
A Metric Node:
- Has no UI
- Computes one scalar value
- Emits (step, value)
- Is pipeline-safe

### 4.2 Required Metrics (Phase 1)

#### Training Loss
- Emission: every step
- Source: forward pass

#### Validation Loss
- Emission: every N steps
- Validation split fixed

#### Gradient Norm
- Emission: every backward pass
- Global L2 norm of gradients

---

## 5. Metric Node Interface

```python
class MetricNode:
    id: str
    enabled: bool

    def on_step(self, step: int, context: dict):
        pass

    def emit(self, step: int, value: float):
        pass
```

Rules:
- No UI imports
- No blocking
- No visualization logic

---

## 6. Metric Bus

### 6.1 Purpose
Decouples metric producers from consumers.

### 6.2 Responsibilities
- Broadcast metric events
- Thread-safe
- Non-blocking for training

### 6.3 Event Format

```python
MetricEvent = {
    "metric_id": str,
    "step": int,
    "value": float,
    "timestamp": float,
}
```

Dropped events are acceptable.

---

## 7. Visualization Nodes

### 7.1 Definition
Visualization nodes:
- Are UI-only
- Subscribe to metrics
- Render graphs using PyQtGraph

### 7.2 Responsibilities
- Maintain ring buffers
- Smooth values (visual only)
- Throttle redraws

### 7.3 Non-Responsibilities
- No metric computation
- No training control

---

## 8. Graph Set (Initial)

1. Training Loss (live)
2. Validation Loss (throttled)
3. Gradient Norm (live)

Layout (2×2 grid, future-proof):

[ Training Loss ] [ Validation Loss ]  
[ Gradient Norm ] [ Reserved ]

---

## 9. Human‑in‑the‑Loop Constraints

### Allowed Mid‑Training
- Learning rate
- Optimizer parameters

### Forbidden Mid‑Training
- Model architecture
- Loss function
- Validation split

---

## 10. Threading Model

- Training runs in worker thread
- Metrics emit asynchronously
- UI updates via Qt main thread
- Redraw rate ≤ 10 Hz

---

## 11. What NOT To Do

- Do not connect graph nodes directly to training
- Do not compute metrics inside visualization nodes
- Do not let training depend on UI
- Do not create a single god visualization node

---

## 12. Future Extensions (Non‑Breaking)

- Learning rate graph
- Accuracy metric
- File logging
- Remote dashboard

---

## 13. Final Rule

If there is ever a conflict between:
- Code
- Agent output
- Assumptions

**This document wins.**
