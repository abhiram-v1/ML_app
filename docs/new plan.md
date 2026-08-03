PLAN: FEATURE SCHEMA AUTOMATION & ROUTING (ML-ONLY, v1)

GOAL
Eliminate manual feature selection while keeping behavior explicit, deterministic, and overridable.
This plan assumes the existing node-based DAG engine and current payload schema.

Scope:
- Classical ML only (tabular)
- No NLP/DL/time-series
- No AutoML

SECTION 1 — NEW NODES
1) Feature Router

SECTION 2 — NODE: FEATURE ROUTER

ROLE
Route dataframe into groups based on dataset insights metadata. No mutation.

INPUTS
- dataframe payload
- dataset insights / profiler metadata (from existing Dataset Insights)

OUTPUTS (DYNAMIC)
For each non-empty group, emit one port:
numerical, categorical, boolean, datetime, id_like

FEATURE GROUP PAYLOAD
Each port emits:
- data: subset dataframe
- columns: list
- feature_type: string
- schema_version: must match dataset insights metadata

PORT BEHAVIOR
- Deterministic, re-evaluated when schema changes
- Schema change invalidates connections (visible break)
- No silent reconnections

SECTION 3 — DOWNSTREAM AUTO-CONFIG

Purpose: reduce manual column picking without hiding behavior.

Auto-config triggers:
- on connection creation (NOT execution)

Nodes impacted:
- Feature Scaling
- Categorical Encoding
- Drop Columns
- Feature Selection
- Feature Normalization

Rules:
- Node reads incoming payload.columns
- Auto-populates selection list and marks as auto-selected
- User edits override and lock
- Auto-config never overwrites user edits

Node capability declaration (per node):
- supports_auto_config: true/false
- accepted_feature_types: ["numerical" | "categorical" | ...]
- invalid connections raise validation error (no execution)

SECTION 4 — WHAT THIS FIXES
- Manual column selection
- Wasted computation
- Type mis-encoding or scaling
- Schema drift issues
- Pipeline clutter

SECTION 5 — NON-GOALS
- No data transformation in planner/router
- No hidden decisions
- No AutoML or silent overrides

SECTION 6 — ENGINE NOTES (ALIGN WITH CURRENT SYSTEM)
- Use existing dynamic port system
- Propagate metadata via payloads
- Use on-connect logic already present in editor (no executor rewrite)

SECTION 7 — OPTIONAL (NOT V1)
Auto Preprocessing Executor (macro node)
- Consumes feature_schema
- Applies recommended preprocessing
- Logs all actions

SECTION 8 — ACCEPTANCE CRITERIA
- User can build ML pipelines without manual feature selection
- Router exposes only non-empty groups
- Auto-config works and remains overridable
- Schema changes visibly affect graph connections
- No silent behavior

FINAL NOTE
This is a correctness and trust feature, not a convenience shortcut.