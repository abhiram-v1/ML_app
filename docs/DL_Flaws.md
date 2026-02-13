# Automated, Fixable Problems Your App Is Currently Failing At

**(Deep-Learning–First Perspective)**

This document is the **source of truth** for known, automatable flaws in the app’s deep-learning pipeline. Do not alter the statements below; use them as-is for prioritization and implementation. Agents and humans should treat this as authoritative.

---

## Table of Contents

1. [No Unified Tensor Semantics Across the NN Pipeline](#1-no-unified-tensor-semantics-across-the-nn-pipeline)
2. [No Mask Propagation (Sequence Models Will Break)](#2-no-mask-propagation-sequence-models-will-break)
3. [Architecture Node Has No Structural Constraints](#3-architecture-node-has-no-structural-constraints)
4. [No Separation Between Architecture and Data Semantics](#4-no-separation-between-architecture-and-data-semantics)
5. [No Gradient Flow Diagnostics](#5-no-gradient-flow-diagnostics)
6. [No Canonical Loss–Head Binding](#6-no-canonical-losshead-binding)
7. [No Sequence-Aware Evaluation](#7-no-sequence-aware-evaluation)
8. [No Training State Awareness (Epoch ≠ Step)](#8-no-training-state-awareness-epoch--step)
9. [No Canonical Extension Contract for CNN / RNN / Attention](#9-no-canonical-extension-contract-for-cnn--rnn--attention)
10. [Summary: What You’re Actually Failing At](#summary-what-youre-actually-failing-at)

---

## 1. No Unified Tensor Semantics Across the NN Pipeline

**Severity:** HIGH

### What’s failing

Your NN pipeline does not enforce tensor meaning, only tensor existence.

Examples:

- `[batch, features]` vs `[batch, seq, features]`
- Dense layers assume flat input
- No explicit sequence dimension
- No masking semantics

### Why this is a real failure

Convolution, recurrence, and attention require semantic dimensions, not just shapes.

Without this:

- CNNs will be hacks
- RNNs will be fragile
- Attention will be impossible to validate

### This IS automatable

Yes.

### Fix (Required)

Add Tensor Semantics Metadata, propagated automatically:

```text
tensor.shape = [B, T, C]
tensor.semantic = {
  batch: B,
  time: T,
  channel: C,
  spatial: None
}
```

Every DL node must:

- Declare expected semantics
- Validate compatibility

---

## 2. No Mask Propagation (Sequence Models Will Break)

**Severity:** CRITICAL

### What’s failing

There is:

- No padding mask
- No attention mask
- No sequence-length awareness

### Why this matters

The moment you add:

- RNN
- Transformer
- Variable-length text

Your model will:

- Learn from padding
- Attend to garbage
- Produce fake performance

### This IS automatable

Yes — 100%.

### Fix (Required)

Add a Mask Tensor to the pipeline:

```text
data → tokenizer → (tokens, mask)
mask → embedding → attention / RNN → loss
```

Mask must:

- Be generated once
- Flow through the graph
- Be consumed by compatible nodes

---

## 3. Architecture Node Has No Structural Constraints

**Severity:** HIGH

### What’s failing

Your Architecture node:

- Accepts arbitrary layer stacks
- Does not enforce topology rules

Examples of invalid but allowed configs:

- Attention after Dense without reshaping
- CNN after flat Dense
- RNN without sequence axis

### Why this matters

DL failures here are silent.
The model trains — but learns nonsense.

### This IS automatable

Yes.

### Fix

Add Architecture Validation Rules:

Each architecture node must declare:

- Required input semantics
- Output semantics
- Compatibility constraints

If violated → hard error, not warning.

---

## 4. No Separation Between Architecture and Data Semantics

**Severity:** MEDIUM–HIGH

### What’s failing

Your NN nodes assume the data “just works”.

But DL requires:

- Image → spatial semantics
- Text → temporal semantics
- Tabular → feature semantics

### Why this matters

CNN / RNN / Attention are data-aware, not generic math.

### This IS automatable

Yes.

### Fix

Introduce Representation Adapter Nodes:

Examples:

- Tabular → Sequence
- Text → TokenSequence
- Image → SpatialTensor

These nodes:

- Do reshaping
- Set tensor semantics
- Prevent misuse

---

## 5. No Gradient Flow Diagnostics

**Severity:** MEDIUM

### What’s failing

When training fails, you cannot tell:

- Vanishing gradients
- Exploding gradients
- Dead layers

### Why this matters

DL debugging without gradient visibility is guesswork.

### This IS automatable

Yes.

### Fix

Add Training Diagnostics Node:

- Gradient norms per layer
- Activation statistics
- Weight update magnitudes

No UI complexity needed — logs are enough.

---

## 6. No Canonical Loss–Head Binding

**Severity:** MEDIUM

### What’s failing

Loss selection is loosely coupled to architecture.

Examples:

- Softmax duplicated
- Loss applied to wrong tensor
- Regression head used with classification loss

### Why this matters

DL errors here silently kill learning.

### This IS automatable

Yes.

### Fix

Introduce Task Head Nodes:

- ClassificationHead
- RegressionHead
- LanguageModelHead

Each head:

- Owns final activation
- Owns compatible losses
- Validates target shape

---

## 7. No Sequence-Aware Evaluation

**Severity:** MEDIUM

### What’s failing

Evaluation assumes:

- Independent samples
- Flat outputs

This breaks:

- Language models
- Sequence tagging
- Autoregressive tasks

### This IS automatable

Yes.

### Fix

Add Evaluation Mode Flags:

- token-level
- sequence-level
- step-wise autoregressive

Metrics must respect masks and sequence length.

---

## 8. No Training State Awareness (Epoch ≠ Step)

**Severity:** LOW–MEDIUM

### What’s failing

Your training logic does not distinguish:

- Step
- Epoch
- Phase (train/val)

This limits:

- Scheduled learning rates
- Curriculum learning
- Warmups (essential for attention)

### This IS automatable

Yes.

### Fix

Add Training State Object:

```text
{ epoch, step, phase, total_steps }
```

Propagate it to:

- Optimizer
- Scheduler
- Callbacks

---

## 9. No Canonical Extension Contract for CNN / RNN / Attention

**Severity:** HIGH (for future DL)

### What’s failing

You plan to add CNN/RNN/Attention as nodes —
but there is no formal contract yet.

Without it:

- Each architecture becomes a special case
- The pipeline fragments

### This IS automatable

Yes.

### Fix

Define one base DL Op contract:

```text
DLNode {
  input_semantics
  output_semantics
  params
  supports_mask: true/false
}
```

All future DL nodes must obey this.

---

## Summary: What You’re Actually Failing At

### You are NOT failing at:

- NN basics
- Modular design
- Extensibility philosophy
- Classical ML
- Engineering discipline

### You ARE failing at:

- Tensor semantics
- Mask propagation
- Architecture validation
- Graph introspection
- Data–model alignment
- DL debugging visibility
- Head/loss binding
- Sequence-aware evaluation
- Training state modeling
- Formal DL extension contracts

**All 10 are automatable.**  
**All 10 are fixable without rewriting your app.**
