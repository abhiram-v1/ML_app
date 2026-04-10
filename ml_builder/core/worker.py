from __future__ import annotations

import traceback
from typing import Any, Dict, Optional

from PySide6.QtCore import QObject, QRunnable, Signal, Slot

from .pipeline import ExecutionOutcome, GraphModel, PipelineExecutor


class WorkerSignals(QObject):
    """Signals for the PipelineWorker."""
    finished = Signal(object)  # ExecutionOutcome
    error = Signal(str)
    progress = Signal(str)  # Status message
    progress_value = Signal(int, int)  # current, total
    node_started = Signal(str)  # node_id
    node_finished = Signal(str, bool)  # node_id, success


class PipelineWorker(QRunnable):
    """Async worker for running the pipeline."""

    def __init__(self, executor: PipelineExecutor, graph: GraphModel) -> None:
        super().__init__()
        self.executor = executor
        self.graph = graph
        self.signals = WorkerSignals()
        self._cancel_requested = False

    def request_cancel(self) -> None:
        """Request cancellation of the running pipeline/training."""
        self._cancel_requested = True
        try:
            if hasattr(self.executor, "request_cancel"):
                self.executor.request_cancel()
        except Exception:
            # Best-effort cancel; never crash UI for cancel attempts
            pass

    @Slot()
    def run(self) -> None:
        try:
            # Clear any previous cancel state before starting a new run
            try:
                if hasattr(self.executor, "reset_cancel"):
                    self.executor.reset_cancel()
            except Exception:
                pass

            # We need to inject our signal callbacks into the executor
            # This requires a small modification to PipelineExecutor to accept callbacks
            # For now, we'll wrap the execution and just emit start/finish for the whole pipeline
            #Ideally, we'd modify PipelineExecutor to emit events per node.
            
            # Let's monkey-patch or subclass the executor for this run to add hooks
            # Or better, let's modify PipelineExecutor to support callbacks (next step)
            
            # For this iteration, we'll run it and report the final result
            # To get per-node feedback, we really should modify PipelineExecutor.
            # I will modify PipelineExecutor in the next step to support callbacks.
            
            # Assuming PipelineExecutor has been updated to accept a 'progress_callback':
            outcome = self.executor.run(
                self.graph, 
                status_callback=self.signals.progress.emit,
                progress_callback=self.signals.progress_value.emit,
                node_start_callback=self.signals.node_started.emit,
                node_finish_callback=self.signals.node_finished.emit
            )
            self.signals.finished.emit(outcome)
            
        except Exception:
            tb = traceback.format_exc()
            self.signals.error.emit(tb)
            self.signals.finished.emit(ExecutionOutcome(False, "Internal Error", traceback_str=tb))
