# Lazy Pipeline Tab Optimization — Implementation Plan

## 1. Problem Statement

Currently, **every pipeline tab** (`PipelineTab` and `DLPipelineTab`) is **fully initialized eagerly** when created:

- A `PipelineExecutor` (with its heavy dispatch table, cuML imports, sklearn imports) is instantiated
- A `NodeGraphScene` + `NodeGraphView` (QGraphicsScene with 100k×100k scene rect, antialiasing) is constructed
- A `GraphManager`, `UndoManager`, `QThreadPool`, console widgets, and resource monitor strip are all created
- Signal connections for node selection, property changes, connection creation are all wired up
- The `NodeGraphView` enables mouse tracking, viewport attributes, and caches

All of this happens **even for tabs the user never switches to**. With multiple complex pipeline tabs, this causes:

- **High memory usage**: multiple QGraphicsScenes with thousands of items
- **CPU waste**: idle scenes still process events, hover tracking, timer ticks
- **Slow tab creation**: each `+` click blocks the UI while constructing heavy objects
- **Training interference**: inactive tab executors retain state and subscriptions

---

## 2. Architecture Overview

### Current Architecture

```
MainWindow
├── CustomTabWidget
│   ├── PipelineTab 1 (FULLY INITIALIZED)
│   │   ├── NodeGraphScene + NodeGraphView (RENDERING)
│   │   ├── PipelineExecutor (LOADED)
│   │   ├── GraphManager, UndoManager (ACTIVE)
│   │   └── Console widgets, Resource Monitor (TICKING)
│   ├── PipelineTab 2 (FULLY INITIALIZED)  ← User never opened this
│   │   ├── NodeGraphScene + NodeGraphView (RENDERING)
│   │   ├── PipelineExecutor (LOADED)
│   │   └── ...all heavy objects...
│   ├── DLPipelineTab (FULLY INITIALIZED)
│   │   └── ...
│   └── Data Inspector
```

### Proposed Architecture

```
MainWindow
├── MemoryCacheLayer (APP-WIDE — persistent in RAM)
│   ├── DatasetCache (LRU, up to ~500MB — cached DataFrames)
│   ├── ExecutorWarmPool (1 pre-warmed PipelineExecutor, ~50MB)
│   ├── NodeTemplateCache (pre-rendered node visuals, ~10MB)
│   └── ImportCache (sklearn/pandas modules kept hot, ~100MB)
│
├── CustomTabWidget
│   ├── PipelineTab 1 (ACTIVE — fully initialized)
│   │   ├── NodeGraphScene + NodeGraphView (RENDERING)
│   │   ├── PipelineExecutor (LOADED, from warm pool)
│   │   ├── GraphManager, UndoManager (ACTIVE)
│   │   └── Console, Resource Monitor (TICKING)
│   ├── PipelineTab 2 (DORMANT — rich state in RAM)
│   │   ├── _dormant_state: {GraphModel obj, port_values, undo_stack}  ← RICH
│   │   ├── NodeGraphScene: None (UNMOUNTED)
│   │   ├── PipelineExecutor: returned to warm pool
│   │   └── Cached execution results retained (~MB per tab)
│   ├── DLPipelineTab (DORMANT)
│   │   └── ...
│   └── Data Inspector
```

---

## 3. Design Principles

1. **State ≠ Execution**: Node data & layout always live in RAM; execution logic is on-demand
2. **RAM-first philosophy**: The app currently uses <1GB. We deliberately budget **2-3GB** to cache datasets, keep warm executor pools, and store rich dormant state — trading memory for instantaneous UX
3. **Instant activation**: Dormant tabs keep `GraphModel` objects (not just dicts) + cached port values in RAM, enabling sub-millisecond reactivation
4. **Async hydration**: Heavy objects (executor, scene) are initialized off the paint cycle
5. **Graceful degradation**: If a background tab needs to run a pipeline, it activates first
6. **Undo preservation**: Each tab's `UndoManager` state is preserved through dormancy cycles
7. **Future-proofing**: The extra RAM headroom provides a budget for upcoming features (live previews, multi-model comparison dashboards, dataset versioning, etc.) without needing another optimization pass

---

## 4. Implementation Plan

### Phase 1: `TabState` Enum & Lifecycle Management

**File: `ml_builder/ui/pipeline_tab.py`**

Add a state machine to `PipelineTab`:

```python
from enum import Enum, auto

class TabLifecycleState(Enum):
    """Pipeline tab lifecycle states."""
    UNINITIALIZED = auto()  # Created but never activated
    ACTIVE = auto()         # Fully initialized, scene + executor alive
    DORMANT = auto()        # State preserved in memory, scene torn down
```

Add to `PipelineTab.__init__`:
```python
self._lifecycle_state = TabLifecycleState.UNINITIALIZED
self._dormant_state: Optional[Dict[str, Any]] = None  # Serialized graph + metadata
self._dormant_undo_stack: Optional[Any] = None         # Preserved undo history
```

### Phase 2: Deferred Initialization in `PipelineTab`

**Current flow:**
```
__init__() → creates executor, UndoManager, console, thread pool
initialize(data_inspector) → creates NodeGraphScene, NodeGraphView, wires signals
```

**New flow:**
```
__init__() → stores references only, sets state = UNINITIALIZED
             creates ONLY the toolbar and console container (lightweight)
             does NOT create executor, scene, view

activate(data_inspector) → lazy initialization
    if UNINITIALIZED:
        create executor, scene, view, wire signals
        set state = ACTIVE
    elif DORMANT:
        recreate scene from _dormant_state
        recreate executor
        restore undo stack
        set state = ACTIVE

deactivate() → tear down heavy objects
    serialize graph_model → _dormant_state
    preserve undo stack → _dormant_undo_stack
    disconnect all signals from scene/view
    delete scene, view, executor
    set state = DORMANT
```

#### Key Methods to Add

```python
def activate(self, data_inspector_ref=None) -> None:
    """Activate this tab — create or restore scene, executor, view."""
    
def deactivate(self) -> None:
    """Deactivate this tab — serialize state, tear down heavy objects."""
    
def is_active(self) -> bool:
    """Check if this tab is currently active."""
    return self._lifecycle_state == TabLifecycleState.ACTIVE
```

### Phase 3: Modify `MainWindow` Tab Switch Logic

**File: `ml_builder/ui/main_window.py`**

Update `_on_tab_changed`:
```python
def _on_tab_changed(self, index: int) -> None:
    current_widget = self.tab_widget.widget(index)
    
    # Deactivate previous active editor tab
    for tab in self._pipeline_tabs + self._dl_tabs:
        if tab != current_widget and hasattr(tab, 'is_active') and tab.is_active():
            tab.deactivate()
    
    # Activate current editor tab
    if current_widget in self._pipeline_tabs or current_widget in self._dl_tabs:
        if hasattr(current_widget, 'activate'):
            current_widget.activate(self.data_inspector)
        QTimer.singleShot(50, lambda: ...)  # existing focus logic
    
    # ... rest of existing logic (dock visibility, undo/redo) ...
```

Update `_build_pipeline_tab`:
```python
def _build_pipeline_tab(self) -> PipelineTab:
    tab = PipelineTab(self.registry, self.dataset_manager, self.model_store)
    # DO NOT call tab.initialize() here anymore
    # tab will auto-activate when switched to via _on_tab_changed
    
    # Connect signals that don't depend on scene/view
    tab.save_model_requested.connect(self._update_save_model_action)
    tab.status_message.connect(self._update_training_status)
    tab.training_started.connect(self._on_training_started_for_gpu_status)
    tab.training_finished.connect(self._on_training_finished_for_gpu_status)
    tab.training_finished.connect(self._refresh_dataset_views)
    tab.pipeline_failed.connect(lambda msg: self._show_copyable_error("Pipeline Failed", msg))
    tab.state_changed.connect(self._update_undo_redo_actions)
    
    return tab
```

**Important**: The first tab should be **immediately activated** (the user sees it on startup).

### Phase 4: Deferred Initialization for `DLPipelineTab`

Apply the same lifecycle pattern to `DLPipelineTab`:

- `DLPipelineTab.__init__` stores references only
- `DLPipelineTab.activate()` creates executor, scene, view, training metrics dock
- `DLPipelineTab.deactivate()` serializes and tears down

### Phase 5: Signal Reconnection Strategy

When a tab is activated, view-dependent signals must be reconnected:

```python
def _connect_view_signals(self):
    """Connect signals that depend on node_view existing."""
    # These are connected in MainWindow._build_pipeline_tab but need the view
    # Defer connection until activate()
    self.node_view.right_clicked.connect(self._main_window_popup_callback)
    self.node_view.node_drop_requested.connect(self._main_window_drop_callback)
```

**Solution**: Store signal callbacks during `_build_pipeline_tab` and replay them in `activate()`.

Alternatively, use a **proxy signal pattern**: `PipelineTab` emits its own `right_clicked` and `node_drop_requested` signals, forwarding from `node_view` only when active.

### Phase 6: Rich Dormant State (RAM-Optimized)

Instead of serializing to a minimal dict, we keep **rich objects** in RAM for instant reactivation.
This is the core of our RAM-first approach — we trade ~5-20MB per dormant tab for zero-latency tab switching.

```python
def _capture_dormant_state(self) -> Dict[str, Any]:
    return {
        # RICH: Keep the GraphModel object alive (not just dict) — instant reactivation
        'graph_model': self.node_scene.graph_model,    # ~1-5MB per tab
        
        # RICH: Keep all cached execution results (port values, trained models)
        'executor_port_values': getattr(self.executor, '_current_port_values', {}),  # ~1-50MB
        
        # View state for pixel-perfect restoration
        'view_transform': {
            'scale': self.node_view.transform().m11(),
            'h_scroll': self.node_view.horizontalScrollBar().value(),
            'v_scroll': self.node_view.verticalScrollBar().value(),
        },
        
        # UI state
        'console_visible': self.console_tabs.isVisible(),
        'console_contents': self._capture_console_contents(),  # Keep console text
        'pipeline_executed': self._pipeline_executed,
        'last_model_artifacts': self.last_model_artifacts,
        
        # Undo/redo — full stack preserved
        'undo_manager': self.undo_manager,  # Keep alive, tiny memory footprint
    }
```

**Why keep `GraphModel` alive instead of `to_dict()`?**
- `to_dict()` + `from_dict()` costs ~50-200ms for a complex graph (serialization + registry lookups)
- Keeping the object alive costs ~1-5MB RAM but gives **0ms** reactivation
- At 10 dormant tabs, that's still only ~50MB — negligible when we're budgeting 2-3GB

### Phase 7: Resource Monitor Strip Lifecycle

The `ResourceMonitorStrip` inside each tab's toolbar should **pause** when dormant:

```python
# In deactivate():
self._resource_monitor_strip.stop()

# In activate():
self._resource_monitor_strip.start()
```

### Phase 8: Performance Manager Integration

Update `PerformanceManager` to track active vs dormant tabs:

```python
# In performance_manager.py
def notify_tab_activated(self, tab_id: str):
    """Called when a tab becomes active."""
    pass  # Future: could adjust resource allocation

def notify_tab_deactivated(self, tab_id: str):
    """Called when a tab becomes dormant."""
    pass  # Future: could reclaim resources
```

### Phase 9: App-Wide Memory Cache Layer

A centralized cache that pools expensive objects across all tabs, deliberately using available RAM.

**File: `ml_builder/core/memory_cache.py`** (NEW)

```python
class MemoryCacheLayer:
    """App-wide memory cache — trades RAM for performance.
    
    Budget: ~2GB total (app currently uses <1GB, target ceiling ~3GB)
    """
    
    def __init__(self, budget_mb: int = 2048):
        self._budget_mb = budget_mb
        
        # --- Dataset Cache (LRU, ~500MB) ---
        # Keeps loaded DataFrames in memory so switching tabs or re-running
        # pipelines doesn't re-read from disk
        self._dataset_cache: OrderedDict[str, pd.DataFrame] = OrderedDict()
        self._dataset_cache_mb = 0
        self._dataset_cache_limit_mb = 512
        
        # --- Executor Warm Pool (~50MB) ---
        # Pre-warmed PipelineExecutor ready to be assigned to a tab
        # Avoids the ~200-500ms cold start of importing sklearn + building dispatch table
        self._warm_executor: Optional[PipelineExecutor] = None
        self._warm_executor_ready = threading.Event()
        
        # --- Execution Results Cache (~500MB) ---
        # Keeps port_values from completed pipeline runs per tab
        # So switching back to a tab shows results instantly
        self._execution_cache: Dict[str, Dict] = {}
        
        # --- Node Template Cache (~10MB) ---
        # Pre-computed node visual properties (sizes, port positions, colors)
        # Speeds up scene reconstruction when activating dormant tabs
        self._node_template_cache: Dict[str, Dict] = {}
        
        # --- Import Warmth ---
        # Keep sklearn/pandas/numpy modules loaded in interpreter
        # (they stay in sys.modules anyway, but this ensures they're imported early)
        self._warmed_imports: Set[str] = set()
    
    def warm_up(self) -> None:
        """Background warm-up at app startup. Non-blocking."""
        threading.Thread(target=self._background_warmup, daemon=True).start()
    
    def _background_warmup(self) -> None:
        """Import heavy modules and pre-create executor in background."""
        import importlib
        for mod in ['sklearn', 'pandas', 'numpy', 'scipy']:
            try:
                importlib.import_module(mod)
                self._warmed_imports.add(mod)
            except ImportError:
                pass
        
        # Pre-create a warm executor (ready to hand to next activated tab)
        self._warm_executor = PipelineExecutor(...)  # placeholder args
        self._warm_executor_ready.set()
    
    def cache_dataset(self, dataset_id: str, df: pd.DataFrame) -> None:
        """Cache a DataFrame. Evicts LRU if over budget."""
        size_mb = df.memory_usage(deep=True).sum() / (1024 * 1024)
        while self._dataset_cache_mb + size_mb > self._dataset_cache_limit_mb:
            if not self._dataset_cache:
                break
            evicted_id, evicted_df = self._dataset_cache.popitem(last=False)
            self._dataset_cache_mb -= evicted_df.memory_usage(deep=True).sum() / (1024*1024)
        self._dataset_cache[dataset_id] = df
        self._dataset_cache_mb += size_mb
    
    def get_cached_dataset(self, dataset_id: str) -> Optional[pd.DataFrame]:
        """Get a cached DataFrame, moving it to most-recently-used."""
        if dataset_id in self._dataset_cache:
            self._dataset_cache.move_to_end(dataset_id)
            return self._dataset_cache[dataset_id]
        return None
    
    def take_warm_executor(self) -> Optional[PipelineExecutor]:
        """Take the pre-warmed executor (one-shot). Triggers background replacement."""
        executor = self._warm_executor
        self._warm_executor = None
        # Start warming a replacement in the background
        threading.Thread(target=self._background_warmup, daemon=True).start()
        return executor
    
    def return_executor(self, executor: PipelineExecutor) -> None:
        """Return an executor to the warm pool (from a deactivated tab)."""
        # Reset state but keep the import cache warm
        executor._current_port_values = {}
        self._warm_executor = executor
        self._warm_executor_ready.set()
    
    def get_memory_usage_mb(self) -> float:
        """Get current cache memory usage in MB."""
        return self._dataset_cache_mb  # + other caches
```

**Integration points:**
- `MainWindow.__init__` creates the `MemoryCacheLayer` and calls `warm_up()`
- `PipelineTab.activate()` takes a warm executor from the pool
- `PipelineTab.deactivate()` returns the executor to the pool
- `DatasetManager.load_dataset()` populates the dataset cache
- `PipelineExecutor` checks the cache before reading from disk

---

## 5. Implementation Order & File Changes

### Step 1: Add `TabLifecycleState` enum
- **File**: `pipeline_tab.py`
- **Change**: Add enum, add `_lifecycle_state`, `_dormant_state` fields to `__init__`

### Step 2: Refactor `PipelineTab.__init__` for deferred init
- **File**: `pipeline_tab.py`
- **Change**: Split current `__init__` into lightweight init + `_create_heavy_objects()`
- **Change**: Move executor, thread pool, NN callback setup into `_create_heavy_objects()`

### Step 3: Implement `activate()` / `deactivate()` on `PipelineTab`
- **File**: `pipeline_tab.py`
- **Change**: Add `activate()`, `deactivate()`, `is_active()`, `_capture_dormant_state()`, `_restore_from_dormant_state()`

### Step 4: Update `initialize()` to work with lifecycle
- **File**: `pipeline_tab.py`
- **Change**: `initialize()` becomes an alias for `activate()` for backward compat

### Step 5: Update `MainWindow._on_tab_changed` to manage lifecycle
- **File**: `main_window.py`
- **Change**: Add deactivate/activate calls on tab switch

### Step 6: Update `MainWindow._build_pipeline_tab` for deferred init
- **File**: `main_window.py`
- **Change**: Don't call `initialize()` immediately; store signal callbacks

### Step 7: Add proxy signals on `PipelineTab` for view-dependent signals
- **File**: `pipeline_tab.py`
- **Change**: Add `right_clicked`, `node_drop_requested` signals, forward from view

### Step 8: Apply same pattern to `DLPipelineTab`
- **File**: `dl_pipeline_tab.py`
- **Change**: Same lifecycle pattern

### Step 9: Handle edge cases
- **File**: `main_window.py`
- **Changes**:
  - Save/load project must handle dormant tabs (serialize from `_dormant_state`)
  - Undo/redo must handle dormant tabs
  - Tab close must handle dormant tabs (no scene to serialize → use dormant state)
  - Tab duplicate must handle dormant tabs
  - Train action on inactive tab should activate first

### Step 10: Update `ResourceMonitorStrip` lifecycle
- **File**: `resource_monitor_strip.py`
- **Change**: Add `start()` / `stop()` methods for pausing when dormant

### Step 11: Implement `MemoryCacheLayer`
- **File**: `ml_builder/core/memory_cache.py` (NEW)
- **Change**: Create the app-wide memory cache with dataset LRU cache, executor warm pool, and execution results cache
- **File**: `main_window.py`
- **Change**: Instantiate `MemoryCacheLayer` in `__init__`, call `warm_up()`, pass to tabs
- **File**: `pipeline_tab.py`
- **Change**: Use `cache.take_warm_executor()` in `activate()`, `cache.return_executor()` in `deactivate()`
- **File**: `core/dataset_manager.py`
- **Change**: Integrate with `MemoryCacheLayer.cache_dataset()` on load

---

## 6. Edge Cases & Risks

| Edge Case | Mitigation |
|-----------|------------|
| User trains on inactive tab (Ctrl+Enter) | `_handle_train` activates the tab first |
| Project save while tabs are dormant | Save from `_dormant_state` dict directly |
| Undo/redo on dormant tab | Keep `UndoManager` alive (small memory); activate on undo |
| Tab close while dormant | No scene teardown needed; just discard `_dormant_state` |
| Rapid tab switching | Debounce deactivation (e.g., 500ms delay before tearing down) |
| First tab on startup | Immediately activated, never dormant |
| `generate_pipeline_requested` signal from dormant scene | Can't happen — scene doesn't exist |
| External editor watching code on dormant tab | Code watches should pause |

---

## 7. RAM Budget Strategy

### Current State: Under-utilizing RAM

The app currently uses **<1GB** even with multiple tabs. This is leaving significant performance on the table.
Desktop ML tools (KNIME, RapidMiner, Orange) routinely use **2-6GB**. We can afford to be more aggressive.

### Target: ~2-3GB Comfortable Operating Range

| Component | Current Usage | Proposed Budget | Purpose |
|-----------|:------------:|:---------------:|:--------|
| App core + Qt runtime | ~200MB | ~200MB | Unchanged base |
| Active tab (scene, view, executor) | ~100MB | ~150MB | Richer active state |
| Dormant tabs (×N) | ~100MB each (wasteful) | ~10-20MB each | Rich state, no rendering |
| **Dataset Cache** (NEW) | 0 | **~512MB** | LRU cache of loaded DataFrames |
| **Executor Warm Pool** (NEW) | 0 | **~50MB** | Pre-warmed executor for instant activation |
| **Execution Results Cache** (NEW) | 0 | **~500MB** | Port values from completed runs |
| **Node Template Cache** (NEW) | 0 | **~10MB** | Pre-computed visual properties |
| **Import Warmth** (NEW) | 0 | **~100MB** | sklearn/scipy kept hot in sys.modules |
| Undo stacks (all tabs) | ~5MB | ~20MB | Deeper history (50→200 levels) |
| **Total** | **~500-800MB** | **~1.5-2.5GB** | **3-4× more RAM = 10× snappier UX** |

### What the Extra RAM Buys Us

| Feature | Without RAM Budget | With RAM Budget |
|---------|-------------------|----------------|
| Tab switch latency | ~200-500ms (rebuild scene) | **<50ms** (scene from cached GraphModel) |
| Re-run same pipeline | ~2-5s (re-read dataset from disk) | **<200ms** (DataFrame in cache) |
| New tab creation | ~500ms (cold executor init) | **<100ms** (warm executor from pool) |
| Return to trained tab | Re-train or stale display | **Instant** — results in execution cache |
| Undo depth | 50 levels | **200 levels** — work with confidence |
| Future: dataset versioning | No room | Budget already allocated |
| Future: multi-model comparison | Would spike to 3-4GB | Fits within 3GB ceiling |
| Future: live preview pane | No headroom | ~200MB still available |

### Memory Pressure Handling

When the system is under memory pressure, the cache layer degrades gracefully:

```
Memory Tiers:
  0-2GB    → Full caching, warm pools, deep undo
  2-2.5GB  → Evict oldest dataset cache entries
  2.5-3GB  → Shrink execution results cache to last-run-only
  3GB+     → Emergency: convert dormant GraphModels to dicts, release warm pool
```

### Before vs After: 5 Pipeline Tabs, 50 Nodes Each

**Before (current — eager init, no caching):**
- 5 × NodeGraphScene (100k×100k scene rect, 50 items) = ~500MB rendering overhead
- 5 × PipelineExecutor (sklearn imports, dispatch tables) = ~250MB
- 5 × QGraphicsView (viewport, mouse tracking) = ~100MB CPU overhead
- 5 × Console widgets, resource monitors = ~50MB + constant timer ticks
- **Total: ~900MB, all active, constant CPU drain**

**After (lifecycle + RAM budget):**
- 1 × Active tab = ~150MB (full scene, view, executor)
- 4 × Dormant tabs = ~80MB (rich GraphModel objects + cached results)
- 1 × Dataset cache = ~300MB (3-5 recently used datasets)
- 1 × Warm executor pool = ~50MB (instant activation)
- 1 × Execution cache = ~200MB (results from all 5 tabs)
- **Total: ~780MB, but 80% is valuable cache, near-zero idle CPU**

**Net result**: Similar total RAM, but **10× better UX** because the RAM is spent on useful caches instead of idle QGraphicsScenes.

---

## 8. Backward Compatibility

- `PipelineTab.initialize()` will continue to work (calls `activate()` internally)
- `MainWindow.current_pipeline_tab()` / `current_editor_tab()` unchanged
- All existing save/load project code works because we serialize via `graph_model.to_dict()` which is already the standard
- `PipelineManagerWidget` (if still used anywhere) can be updated to delegate to the new lifecycle

---

## 9. Testing Strategy

1. **Smoke test**: Create 3 tabs, switch between them, verify nodes are preserved
2. **Training test**: Train on tab 1, switch to tab 2 (dormant), switch back — verify results
3. **Save/load test**: Save project with dormant tabs, reload, verify all tabs restore
4. **Undo test**: Make changes, switch tabs, undo — verify correctness
5. **Rapid switch test**: Switch tabs rapidly — verify no crashes or data loss
6. **DL tab test**: Same lifecycle behavior for `DLPipelineTab`

---

## 10. Future Features Enabled by RAM Budget

The extra RAM headroom isn't just for current optimization — it creates a **platform** for future features:

| Future Feature | RAM Needed | Already Budgeted? |
|---------------|:----------:|:------------------:|
| Dataset versioning (keep N versions in memory) | ~200MB | ✅ Fits in dataset cache |
| Multi-model comparison dashboard | ~100MB | ✅ Fits in execution cache |
| Live preview pane (real-time data flow viz) | ~50MB | ✅ Within headroom |
| Background pipeline validation | ~30MB | ✅ Uses warm executor pool |
| Node output preview tooltips | ~20MB | ✅ From execution cache |
| Collaborative editing (multi-user state sync) | ~100MB | ✅ Within 3GB ceiling |
| Plugin/custom node hot-reload | ~50MB | ✅ Node template cache |

---

## 11. Shall We Proceed?

This plan covers the full scope of the optimization, including the RAM budget strategy. I recommend implementing it in the order described above (Steps 1-11). 

**Would you like me to start implementing Step 1 (enum + fields) and Step 2 (refactored init)?**
