from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from importlib.util import find_spec
from typing import Dict, List, Optional, Tuple


def _package_available(name: str) -> bool:
    """Check whether a package is installed WITHOUT importing it.

    Actually importing heavy optional packages (shap pulls in torch) costs
    multiple seconds and build_default_registry runs during window startup.
    """
    try:
        return find_spec(name) is not None
    except (ImportError, ValueError):
        return False


class PortDirection(Enum):
    INPUT = auto()
    OUTPUT = auto()


class NodeStatus(Enum):
    IDLE = auto()
    RUNNING = auto()
    SUCCESS = auto()
    ERROR = auto()
    PAUSED = auto()  # Node is paused and will be skipped during execution
    SKIPPED = auto()  # Node was skipped due to paused upstream dependency


@dataclass
class PortSpec:
    name: str
    data_type: str
    direction: PortDirection


@dataclass
class NodeDefinition:
    type_name: str
    display_name: str
    category: str
    inputs: List[PortSpec] = field(default_factory=list)
    outputs: List[PortSpec] = field(default_factory=list)
    supports_dynamic_outputs: bool = False  # If True, outputs can be generated dynamically
    supports_dynamic_inputs: bool = False  # If True, inputs can be generated dynamically
    palette_visible: bool = True  # False keeps legacy graphs loadable without offering new instances


@dataclass
class NodeInstance:
    node_id: str
    definition: NodeDefinition
    properties: Dict[str, str] = field(default_factory=dict)
    position: tuple[float, float] = (0.0, 0.0)
    status: NodeStatus = NodeStatus.IDLE
    error_message: Optional[str] = None
    
    @property
    def is_paused(self) -> bool:
        """Check if this node is paused for execution."""
        return self.properties.get("_paused", "false") == "true"
    
    def set_paused(self, paused: bool) -> None:
        """Set the paused state for this node."""
        if paused:
            self.properties["_paused"] = "true"
            self.status = NodeStatus.PAUSED
        else:
            self.properties.pop("_paused", None)
            if self.status == NodeStatus.PAUSED:
                self.status = NodeStatus.IDLE
    
    def get_dynamic_inputs(self) -> List[PortSpec]:
        """Get dynamically generated input ports based on node properties."""
        if not self.definition.supports_dynamic_inputs:
            return self.definition.inputs
        
        if self.definition.type_name == "spawn":
            return [PortSpec("input", "any", PortDirection.INPUT)]
        if self.definition.type_name == "spawn_use":
            return []

        if self.definition.type_name == "breakpoint":
            # Dynamic number of inputs based on num_ports property
            try:
                num_ports = int(self.properties.get("num_ports", "1"))
                num_ports = max(1, min(10, num_ports))  # Limit between 1-10
            except (ValueError, TypeError):
                num_ports = 1
            
            inputs = []
            for i in range(num_ports):
                inputs.append(PortSpec(f"input_{i+1}", "any", PortDirection.INPUT))
            return inputs
        
        if self.definition.type_name == "python_code":
            # Parse code to get dynamic inputs
            return self._get_python_code_inputs()
        
        return self.definition.inputs
    
    def _get_python_code_inputs(self) -> List[PortSpec]:
        """Get input ports for python_code node based on code analysis."""
        # Check if we have parsed metadata stored
        parsed_inputs = self.properties.get("_parsed_inputs", "")
        
        if parsed_inputs:
            # Parse the stored input definitions
            try:
                import json
                inputs_data = json.loads(parsed_inputs)
                inputs = []
                for input_def in inputs_data:
                    inputs.append(PortSpec(
                        input_def["name"],
                        input_def.get("type", "any"),
                        PortDirection.INPUT
                    ))
                return inputs
            except (json.JSONDecodeError, KeyError):
                pass
        
        # Default inputs if no code or parsing failed
        return [
            PortSpec("dataframe", "dataframe", PortDirection.INPUT),
            PortSpec("input", "any", PortDirection.INPUT),
        ]
    
    def _get_python_code_outputs(self) -> List[PortSpec]:
        """Get output ports for python_code node based on code analysis."""
        # Check if we have parsed metadata stored
        parsed_outputs = self.properties.get("_parsed_outputs", "")
        
        if parsed_outputs:
            # Parse the stored output definitions
            try:
                import json
                outputs_data = json.loads(parsed_outputs)
                outputs = []
                for output_def in outputs_data:
                    outputs.append(PortSpec(
                        output_def["name"],
                        output_def.get("type", "any"),
                        PortDirection.OUTPUT
                    ))
                return outputs
            except (json.JSONDecodeError, KeyError):
                pass
        
        # Default outputs if no code or parsing failed
        return [
            PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
            PortSpec("result", "any", PortDirection.OUTPUT),
        ]
    
    def get_dynamic_outputs(self) -> List[PortSpec]:
        """Get dynamically generated output ports based on node properties."""
        if not self.definition.supports_dynamic_outputs:
            return self.definition.outputs
        
        if self.definition.type_name == "spawn":
            return [PortSpec("passthrough", "any", PortDirection.OUTPUT)]
        if self.definition.type_name == "spawn_use":
            return [PortSpec("output", "any", PortDirection.OUTPUT)]

        if self.definition.type_name == "breakpoint":
            # Dynamic number of outputs (must match inputs)
            # Also include a 'dataframe' port for compatibility with downstream nodes
            try:
                num_ports = int(self.properties.get("num_ports", "1"))
                num_ports = max(1, min(10, num_ports))  # Limit between 1-10
            except (ValueError, TypeError):
                num_ports = 1
            
            outputs = []
            for i in range(num_ports):
                outputs.append(PortSpec(f"output_{i+1}", "any", PortDirection.OUTPUT))
            # Add dataframe output for compatibility (hidden, but used by execution)
            outputs.append(PortSpec("dataframe", "dataframe", PortDirection.OUTPUT))
            return outputs
        
        if self.definition.type_name == "python_code":
            # Parse code to get dynamic outputs
            return self._get_python_code_outputs()
        
        if self.definition.type_name == "feature_router":
            # Dynamic ports based on profiler data - only show non-empty groups
            # _feature_groups is set when profiler data is received (on connection or execution)
            feature_groups_json = self.properties.get("_feature_groups", "")
            if not feature_groups_json:
                # No profiler data yet - show placeholder or empty
                return []
            
            try:
                import json
                feature_groups = json.loads(feature_groups_json)
                outputs = []
                # Create port for each non-empty group
                for group_name in ["numerical", "categorical", "boolean", "datetime", "id_like"]:
                    if group_name in feature_groups and feature_groups[group_name]:
                        outputs.append(PortSpec(group_name, "feature_group", PortDirection.OUTPUT))
                return outputs
            except (json.JSONDecodeError, TypeError):
                return []
        
        return self.definition.outputs
    
    def get_effective_inputs(self) -> List[PortSpec]:
        """Get all input ports (static + dynamic)."""
        return self.get_dynamic_inputs()
    
    def get_effective_outputs(self) -> List[PortSpec]:
        """Get all output ports (static + dynamic)."""
        return self.get_dynamic_outputs()
    
    def get_display_name(self) -> str:
        """Get the effective display name, which may be dynamic based on properties."""
        # Make the two dimension-reduction modes explicit without changing the
        # stable internal node type used by saved graphs.
        if self.definition.type_name == "feature_selection":
            extraction_mode = self.properties.get("extraction_mode", "false") == "true"
            return "Extract Components" if extraction_mode else "Select Predictive Columns"
        
        # For linear regression, check degree to determine if it should be called polynomial
        if self.definition.type_name == "linear_regression":
            try:
                degree = int(self.properties.get("degree", "1") or "1")
                if degree > 1:
                    return "Polynomial Regression"
            except (ValueError, TypeError):
                pass
            return "Linear Regression"
        
        # For python_code nodes, use custom name from code analysis if available
        if self.definition.type_name == "python_code":
            custom_name = self.properties.get("_node_name")
            if custom_name:
                return custom_name
        
        return self.definition.display_name


@dataclass
class Connection:
    source_node: str
    source_port: str
    target_node: str
    target_port: str
    joints: List[Tuple[float, float]] = field(default_factory=list)  # Joint positions as (x, y) tuples in scene coordinates


class NodeRegistry:
    def __init__(self) -> None:
        self._definitions: Dict[str, NodeDefinition] = {}

    def register(self, definition: NodeDefinition) -> None:
        self._definitions[definition.type_name] = definition

    def get(self, type_name: str) -> Optional[NodeDefinition]:
        return self._definitions.get(type_name)

    def list_by_category(self) -> Dict[str, List[NodeDefinition]]:
        categories: Dict[str, List[NodeDefinition]] = {}
        for definition in self._definitions.values():
            if not definition.palette_visible:
                continue
            categories.setdefault(definition.category, []).append(definition)
        return categories


def build_default_registry() -> NodeRegistry:
    registry = NodeRegistry()

    registry.register(
        NodeDefinition(
            type_name="dataset",
            display_name="Load Dataset",
            category="Data",
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    # Preloaded (built-in) datasets: tabular only in ML tab (iris, wine, etc.)
    registry.register(
        NodeDefinition(
            type_name="builtin_dataset",
            display_name="Load Sample Dataset",
            category="Data",
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="data_input",
            display_name="Enter Data",
            category="Data",
            inputs=[PortSpec("schema", "any", PortDirection.INPUT)],
            outputs=[
                PortSpec("data", "any", PortDirection.OUTPUT),
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="python_code",
            display_name="Transform with Python",
            category="Custom",
            inputs=[
                PortSpec("dataframe", "dataframe", PortDirection.INPUT),
                PortSpec("input", "any", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
                PortSpec("result", "any", PortDirection.OUTPUT),
            ],
            supports_dynamic_outputs=True,  # Enable dynamic ports based on code
            supports_dynamic_inputs=True,
        )
    )
    registry.register(
        NodeDefinition(
            type_name="missing_values",
            display_name="Handle Missing Values",
            category="Processing",
            inputs=[
                PortSpec("dataframe", "dataframe", PortDirection.INPUT),
                PortSpec("train", "dataframe", PortDirection.INPUT),
                PortSpec("test", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
                PortSpec("train", "dataframe", PortDirection.OUTPUT),
                PortSpec("test", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="data_profiler",
            display_name="Profile Dataset",
            category="Data",
            inputs=[
                PortSpec("dataframe", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("findings", "profiler_findings", PortDirection.OUTPUT),
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="feature_router",
            display_name="Route Columns",
            category="Processing",
            inputs=[
                # Order matches Data Profiler outputs for visual alignment
                PortSpec("insights", "profiler_findings", PortDirection.INPUT),
                PortSpec("dataframe", "dataframe", PortDirection.INPUT),
            ],
            outputs=[],  # Dynamic outputs based on profiler data
            supports_dynamic_outputs=True,
        )
    )
    registry.register(
        NodeDefinition(
            type_name="statistics",
            display_name="Calculate Statistics",
            category="Analysis",
            inputs=[
                PortSpec("dataframe", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
                PortSpec("statistics", "any", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="correlation_analysis",
            display_name="Analyze Correlations",
            category="Analysis",
            inputs=[PortSpec("dataframe", "dataframe", PortDirection.INPUT)],
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
                PortSpec("correlations", "any", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="distribution_analysis",
            display_name="Analyze Distributions",
            category="Analysis",
            inputs=[PortSpec("dataframe", "dataframe", PortDirection.INPUT)],
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
                PortSpec("distributions", "any", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="relationship_test",
            display_name="Test Relationships",
            category="Analysis",
            inputs=[PortSpec("dataframe", "dataframe", PortDirection.INPUT)],
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
                PortSpec("test_result", "any", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="console",
            display_name="Print to Console",
            category="Debugging",
            inputs=[
                PortSpec("input", "any", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("passthrough", "any", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="save_dataset",
            display_name="Save Dataset",
            category="Data",
            inputs=[
                PortSpec("dataframe", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="train_test_split",
            display_name="Split Dataset",
            category="Processing",
            inputs=[PortSpec("dataframe", "dataframe", PortDirection.INPUT)],
            outputs=[
                PortSpec("train", "dataframe", PortDirection.OUTPUT),
                PortSpec("test", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )

    registry.register(
        NodeDefinition(
            type_name="spawn",
            display_name="Spawn",
            category="Logic",
            inputs=[],
            outputs=[],
            supports_dynamic_inputs=True,
            supports_dynamic_outputs=True,
        )
    )
    registry.register(
        NodeDefinition(
            type_name="spawn_use",
            display_name="Use Spawn",
            category="Logic",
            inputs=[],
            outputs=[],
            supports_dynamic_inputs=True,
            supports_dynamic_outputs=True,
        )
    )
    registry.register(
        NodeDefinition(
            type_name="schema_converter",
            display_name="Align Columns",
            category="Processing",
            inputs=[
                PortSpec("reference_data", "dataframe", PortDirection.INPUT),
                PortSpec("target_data", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("output", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="combine_datasets",
            display_name="Append Datasets",
            category="Processing",
            inputs=[
                PortSpec("input", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="data_balancer",
            display_name="Balance Classes",
            category="Processing",
            inputs=[
                PortSpec("dataframe", "dataframe", PortDirection.INPUT),  # whole-dataset mode
                PortSpec("train", "dataframe", PortDirection.INPUT),
                PortSpec("test", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
                PortSpec("train", "dataframe", PortDirection.OUTPUT),
                PortSpec("test", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    # Preprocessing nodes
    registry.register(
        NodeDefinition(
            type_name="outlier_treatment",
            display_name="Handle Outliers",
            category="Processing",
            inputs=[
                PortSpec("dataframe", "dataframe", PortDirection.INPUT),
                PortSpec("train", "dataframe", PortDirection.INPUT),
                PortSpec("test", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
                PortSpec("train", "dataframe", PortDirection.OUTPUT),
                PortSpec("test", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="distribution_transform",
            display_name="Transform Distribution",
            category="Processing",
            inputs=[
                PortSpec("dataframe", "dataframe", PortDirection.INPUT),
                PortSpec("train", "dataframe", PortDirection.INPUT),
                PortSpec("test", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
                PortSpec("train", "dataframe", PortDirection.OUTPUT),
                PortSpec("test", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="categorical_normalize",
            display_name="Normalize Categories",
            category="Processing",
            inputs=[
                PortSpec("dataframe", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="rare_category_consolidation",
            display_name="Combine Rare Categories",
            category="Processing",
            inputs=[
                PortSpec("dataframe", "dataframe", PortDirection.INPUT),
                PortSpec("train", "dataframe", PortDirection.INPUT),
                PortSpec("test", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
                PortSpec("train", "dataframe", PortDirection.OUTPUT),
                PortSpec("test", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="categorical_encoding",
            display_name="Encode Categories",
            category="Processing",
            inputs=[
                PortSpec("dataframe", "dataframe", PortDirection.INPUT),
                PortSpec("train", "dataframe", PortDirection.INPUT),
                PortSpec("test", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
                PortSpec("train", "dataframe", PortDirection.OUTPUT),
                PortSpec("test", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="feature_scaling",
            display_name="Scale Columns",
            category="Processing",
            inputs=[
                PortSpec("dataframe", "dataframe", PortDirection.INPUT),
                PortSpec("train", "dataframe", PortDirection.INPUT),
                PortSpec("test", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
                PortSpec("train", "dataframe", PortDirection.OUTPUT),
                PortSpec("test", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="random_forest",
            display_name="Random Forest",
            category="Models",
            inputs=[
                PortSpec("train", "dataframe", PortDirection.INPUT),
                PortSpec("test", "dataframe", PortDirection.INPUT),
                PortSpec("parameters", "any", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("model", "model", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="svm",
            display_name="Support Vector Machine",
            category="Models",
            inputs=[
                PortSpec("train", "dataframe", PortDirection.INPUT),
                PortSpec("test", "dataframe", PortDirection.INPUT),
                PortSpec("parameters", "any", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("model", "model", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="logistic_regression",
            display_name="Logistic Regression",
            category="Models",
            inputs=[
                PortSpec("train", "dataframe", PortDirection.INPUT),
                PortSpec("test", "dataframe", PortDirection.INPUT),
                PortSpec("parameters", "any", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("model", "model", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="linear_regression",
            display_name="Linear Regression",
            category="Models",
            inputs=[
                PortSpec("train", "dataframe", PortDirection.INPUT),
                PortSpec("test", "dataframe", PortDirection.INPUT),
                PortSpec("parameters", "any", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("model", "model", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="gradient_boosting",
            display_name="Gradient Boosting",
            category="Models",
            inputs=[
                PortSpec("train", "dataframe", PortDirection.INPUT),
                PortSpec("test", "dataframe", PortDirection.INPUT),
                PortSpec("parameters", "any", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("model", "model", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="adaboost",
            display_name="AdaBoost",
            category="Models",
            inputs=[
                PortSpec("train", "dataframe", PortDirection.INPUT),
                PortSpec("test", "dataframe", PortDirection.INPUT),
                PortSpec("parameters", "any", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("model", "model", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="knn",
            display_name="K-Nearest Neighbors",
            category="Models",
            inputs=[
                PortSpec("train", "dataframe", PortDirection.INPUT),
                PortSpec("test", "dataframe", PortDirection.INPUT),
                PortSpec("parameters", "any", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("model", "model", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="naive_bayes",
            display_name="Naive Bayes",
            category="Models",
            inputs=[
                PortSpec("train", "dataframe", PortDirection.INPUT),
                PortSpec("test", "dataframe", PortDirection.INPUT),
                PortSpec("parameters", "any", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("model", "model", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="neural_network",
            display_name="Neural Network",
            category="Models",
            inputs=[
                PortSpec("train", "dataframe", PortDirection.INPUT),
                PortSpec("test", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("model", "model", PortDirection.OUTPUT),
                PortSpec("training_history", "any", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="kmeans",
            display_name="K-Means Clustering",
            category="Models",
            inputs=[
                PortSpec("train", "dataframe", PortDirection.INPUT),
                PortSpec("test", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("model", "model", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="scatter_plot",
            display_name="Plot Scatter",
            category="Visualization",
            inputs=[PortSpec("dataframe", "dataframe", PortDirection.INPUT)],
            outputs=[PortSpec("graph_output", "plot_spec", PortDirection.OUTPUT)],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="feature_distribution",
            display_name="Plot Column Distribution",
            category="Visualization",
            inputs=[PortSpec("dataframe", "dataframe", PortDirection.INPUT)],
            outputs=[PortSpec("graph_output", "plot_spec", PortDirection.OUTPUT)],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="correlation_heatmap",
            display_name="Plot Correlations",
            category="Visualization",
            inputs=[PortSpec("dataframe", "dataframe", PortDirection.INPUT)],
            outputs=[PortSpec("graph_output", "plot_spec", PortDirection.OUTPUT)],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="box_plot",
            display_name="Plot Box Summary",
            category="Visualization",
            inputs=[PortSpec("dataframe", "dataframe", PortDirection.INPUT)],
            outputs=[PortSpec("graph_output", "plot_spec", PortDirection.OUTPUT)],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="line_plot",
            display_name="Plot Trend",
            category="Visualization",
            inputs=[PortSpec("dataframe", "dataframe", PortDirection.INPUT)],
            outputs=[PortSpec("graph_output", "plot_spec", PortDirection.OUTPUT)],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="histogram",
            display_name="Plot Histogram",
            category="Visualization",
            inputs=[PortSpec("dataframe", "dataframe", PortDirection.INPUT)],
            outputs=[PortSpec("graph_output", "plot_spec", PortDirection.OUTPUT)],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="roc_curve",
            display_name="Plot ROC Curve",
            category="Visualization",
            inputs=[
                PortSpec("model", "model", PortDirection.INPUT),
                PortSpec("test_data", "dataframe", PortDirection.INPUT),
            ],
            outputs=[PortSpec("graph_output", "plot_spec", PortDirection.OUTPUT)],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="pr_curve",
            display_name="Plot Precision-Recall Curve",
            category="Visualization",
            inputs=[
                PortSpec("model", "model", PortDirection.INPUT),
                PortSpec("test_data", "dataframe", PortDirection.INPUT),
            ],
            outputs=[PortSpec("graph_output", "plot_spec", PortDirection.OUTPUT)],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="confusion_matrix",
            display_name="Plot Confusion Matrix",
            category="Visualization",
            inputs=[
                PortSpec("model", "model", PortDirection.INPUT),
                PortSpec("test_data", "dataframe", PortDirection.INPUT),
            ],
            outputs=[PortSpec("graph_output", "plot_spec", PortDirection.OUTPUT)],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="residual_plot",
            display_name="Plot Residuals",
            category="Visualization",
            inputs=[
                PortSpec("model", "model", PortDirection.INPUT),
                PortSpec("test_data", "dataframe", PortDirection.INPUT),
            ],
            outputs=[PortSpec("graph_output", "plot_spec", PortDirection.OUTPUT)],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="prediction_vs_actual",
            display_name="Plot Predictions vs Actuals",
            category="Visualization",
            inputs=[
                PortSpec("model", "model", PortDirection.INPUT),
                PortSpec("test_data", "dataframe", PortDirection.INPUT),
            ],
            outputs=[PortSpec("graph_output", "plot_spec", PortDirection.OUTPUT)],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="render_plot",
            display_name="Render Chart",
            category="Visualization",
            inputs=[PortSpec("plot_spec", "plot_spec", PortDirection.INPUT)],
            outputs=[],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="saved_model_ref",
            display_name="Load Saved Model",
            category="Models",
            inputs=[],
            outputs=[
                PortSpec("model", "model", PortDirection.OUTPUT),
            ],
        )
    )

    # Filter Rows node
    registry.register(
        NodeDefinition(
            type_name="filter_rows",
            display_name="Filter Rows",
            category="Processing",
            inputs=[
                PortSpec("dataframe", "dataframe", PortDirection.INPUT),
                # Optional condition supplied by an Expression node.
                PortSpec("expression", "any", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )

    # Branch node (conditional execution)
    registry.register(
        NodeDefinition(
            type_name="branch",
            display_name="Branch on Condition",
            category="Logic",
            inputs=[
                PortSpec("condition", "any", PortDirection.INPUT),  # Boolean or expression string (e.g. from Derived Expression)
                PortSpec("data", "any", PortDirection.INPUT),  # Optional data to pass through
            ],
            outputs=[
                PortSpec("true", "any", PortDirection.OUTPUT),  # Output on true path
                PortSpec("false", "any", PortDirection.OUTPUT),  # Output on false path
            ],
        )
    )

    # For Loop node (iteration) - Basic version for DataFrame rows
    registry.register(
        NodeDefinition(
            type_name="for_loop",
            display_name="Iterate Values",
            category="Logic",
            inputs=[
                PortSpec("iterator", "any", PortDirection.INPUT),  # DataFrame, list, or range
            ],
            outputs=[
                PortSpec("current_item", "any", PortDirection.OUTPUT),
                PortSpec("index", "number", PortDirection.OUTPUT),
            ],
        )
    )

    # Phase 2: Data Transformation Nodes
    
    # Selection nodes
    registry.register(
        NodeDefinition(
            type_name="select_columns",
            display_name="Keep Columns",
            category="Processing",
            inputs=[
                PortSpec("dataframe", "dataframe", PortDirection.INPUT),
                # Optional list or column-metadata predicate supplied by an Expression node.
                PortSpec("expression", "any", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="drop_columns",
            display_name="Remove Columns",
            category="Processing",
            inputs=[
                PortSpec("dataframe", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    
    # Aggregation nodes
    registry.register(
        NodeDefinition(
            type_name="group_by",
            display_name="Group Rows",
            category="Processing",
            inputs=[
                PortSpec("dataframe", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="aggregate",
            display_name="Aggregate Rows",
            category="Processing",
            inputs=[
                PortSpec("dataframe", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    
    # Data operation nodes
    registry.register(
        NodeDefinition(
            type_name="create_column",
            display_name="Create Column",
            category="Processing",
            inputs=[
                PortSpec("dataframe", "dataframe", PortDirection.INPUT),
                # Expression comes from a Derived Expression node
                PortSpec("expression", "any", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="derived_expression",
            display_name="Define Expression",
            category="Processing",
            inputs=[
                # Optional dataframe input so UI can infer available columns
                PortSpec("dataframe", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("expression", "any", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="rename_columns",
            display_name="Rename Columns",
            category="Processing",
            inputs=[
                PortSpec("dataframe", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="sort",
            display_name="Sort Rows",
            category="Processing",
            inputs=[
                PortSpec("dataframe", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="join_merge",
            display_name="Join Datasets",
            category="Processing",
            inputs=[
                PortSpec("dataframe1", "dataframe", PortDirection.INPUT),
                PortSpec("dataframe2", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="pivot",
            display_name="Pivot Dataset",
            category="Processing",
            inputs=[
                PortSpec("dataframe", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )

    # Phase 3: Advanced ML Operations
    
    # Model Tuning — tuning only receives training data.  Test data remains
    # outside this workflow for an unbiased final evaluation.
    registry.register(
        NodeDefinition(
            type_name="model_setup",
            display_name="Model Setup",
            category="Model Tuning",
            outputs=[PortSpec("model_setup", "model_setup", PortDirection.OUTPUT)],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="parameter_ranges",
            display_name="Parameter Ranges",
            category="Model Tuning",
            outputs=[PortSpec("parameter_ranges", "parameter_ranges", PortDirection.OUTPUT)],
            palette_visible=False,
        )
    )
    registry.register(
        NodeDefinition(
            type_name="validation_settings",
            display_name="Validation Settings",
            category="Model Tuning",
            outputs=[PortSpec("validation_settings", "validation_settings", PortDirection.OUTPUT)],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="tune_model",
            display_name="Tune Model",
            category="Model Tuning",
            inputs=[
                PortSpec("train", "dataframe", PortDirection.INPUT),
                PortSpec("model_setup", "model_setup", PortDirection.INPUT),
                PortSpec("search_space", "any", PortDirection.INPUT),
                PortSpec("validation_settings", "validation_settings", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("model", "model", PortDirection.OUTPUT),
                PortSpec("best_parameters", "any", PortDirection.OUTPUT),
                PortSpec("tuning_results", "dataframe", PortDirection.OUTPUT),
                PortSpec("tuning_run", "tuning_run", PortDirection.OUTPUT),
                PortSpec("graph_output", "plot_spec", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="tuning_results",
            display_name="Tuning Results",
            category="Model Tuning",
            inputs=[PortSpec("tuning_run", "tuning_run", PortDirection.INPUT)],
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
                PortSpec("graph_output", "plot_spec", PortDirection.OUTPUT),
            ],
        )
    )
    
    # Cross-Validation
    registry.register(
        NodeDefinition(
            type_name="cross_validation",
            display_name="Cross-Validate Model",
            category="Models",
            inputs=[
                PortSpec("train", "dataframe", PortDirection.INPUT),
                PortSpec("test", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("model", "model", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="stratified_cv",
            display_name="Run Stratified Validation",
            category="Models",
            inputs=[
                PortSpec("train", "dataframe", PortDirection.INPUT),
                PortSpec("test", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("model", "model", PortDirection.OUTPUT),
            ],
        )
    )
    
    # Model Comparison (moved to Outputs - compares already-trained models)
    registry.register(
        NodeDefinition(
            type_name="ensemble",
            display_name="Combine Models",
            category="Models",
            inputs=[
                PortSpec("train", "dataframe", PortDirection.INPUT),
                PortSpec("test", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("model", "model", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="feature_selection",
            display_name="Reduce Dimensions",
            category="Processing",
            inputs=[
                PortSpec("train", "dataframe", PortDirection.INPUT),
                PortSpec("test", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("train", "dataframe", PortDirection.OUTPUT),
                PortSpec("test", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    
    # Phase 5: Production Features
    
    # 5.1 Error Handling
    registry.register(
        NodeDefinition(
            type_name="try_catch",
            display_name="Handle Errors",
            category="Error Handling",
            inputs=[
                PortSpec("input", "any", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("success", "any", PortDirection.OUTPUT),
                PortSpec("error", "any", PortDirection.OUTPUT),
                PortSpec("error_message", "string", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="retry",
            display_name="Retry Operation",
            category="Error Handling",
            inputs=[
                PortSpec("input", "any", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("output", "any", PortDirection.OUTPUT),
                PortSpec("error", "any", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="validate",
            display_name="Validate Data",
            category="Error Handling",
            inputs=[
                PortSpec("data", "any", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("valid_data", "any", PortDirection.OUTPUT),
                PortSpec("error", "any", PortDirection.OUTPUT),
            ],
        )
    )
    
    # 5.2 Debugging & Monitoring
    registry.register(
        NodeDefinition(
            type_name="log",
            display_name="Write Event Log",
            category="Debugging",
            inputs=[
                PortSpec("data", "any", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("data", "any", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="inspect",
            display_name="Inspect Data",
            category="Debugging",
            inputs=[
                PortSpec("data", "any", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("data", "any", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="breakpoint",
            display_name="Pause Execution",
            category="Debugging",
            inputs=[
                PortSpec("input_1", "any", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("output_1", "any", PortDirection.OUTPUT),
            ],
            supports_dynamic_inputs=True,
            supports_dynamic_outputs=True,
        )
    )
    registry.register(
        NodeDefinition(
            type_name="extract",
            display_name="Extract Metadata",
            category="Debugging",
            inputs=[
                PortSpec("input", "any", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("metadata", "any", PortDirection.OUTPUT),
                PortSpec("passthrough", "any", PortDirection.OUTPUT),
                PortSpec("console_output", "string", PortDirection.OUTPUT),
            ],
        )
    )
    
    # Phase 1: Professional ML Nodes
    
    # Phase 1: Professional ML Nodes
    
    # Feature Encoder and specific Feature Selector removed as they were redundant
    # with Categorical Encoding and Feature Selection nodes.
    
    # Cross Validator
    registry.register(
        NodeDefinition(
            type_name="cross_validator",
            display_name="Evaluate Model",
            category="Models",
            inputs=[
                PortSpec("model", "model", PortDirection.INPUT),
                PortSpec("train", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("cv_scores", "any", PortDirection.OUTPUT),
            ],
        )
    )
    
    # XGBoost
    registry.register(
        NodeDefinition(
            type_name="xgboost",
            display_name="XGBoost",
            category="Models",
            inputs=[
                PortSpec("train", "dataframe", PortDirection.INPUT),
                PortSpec("test", "dataframe", PortDirection.INPUT),
                PortSpec("parameters", "any", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("model", "model", PortDirection.OUTPUT),
                PortSpec("predictions", "predictions", PortDirection.OUTPUT),
            ],
        )
    )
    
    # LightGBM — only register if the package is available
    _has_lightgbm = _package_available("lightgbm")

    if _has_lightgbm:
        registry.register(
            NodeDefinition(
                type_name="lightgbm",
                display_name="LightGBM",
                category="Models",
                inputs=[
                    PortSpec("train", "dataframe", PortDirection.INPUT),
                    PortSpec("test", "dataframe", PortDirection.INPUT),
                    PortSpec("parameters", "any", PortDirection.INPUT),
                ],
                outputs=[
                    PortSpec("model", "model", PortDirection.OUTPUT),
                    PortSpec("predictions", "predictions", PortDirection.OUTPUT),
                ],
            )
        )

    # CatBoost — only register if the package is available
    _has_catboost = _package_available("catboost")

    if _has_catboost:
        registry.register(
            NodeDefinition(
                type_name="catboost",
                display_name="CatBoost",
                category="Models",
                inputs=[
                    PortSpec("train", "dataframe", PortDirection.INPUT),
                    PortSpec("test", "dataframe", PortDirection.INPUT),
                    PortSpec("parameters", "any", PortDirection.INPUT),
                ],
                outputs=[
                    PortSpec("model", "model", PortDirection.OUTPUT),
                    PortSpec("predictions", "predictions", PortDirection.OUTPUT),
                ],
            )
        )

    # SHAP Explainer — only register if the package is available
    _has_shap = _package_available("shap")

    if _has_shap:
        registry.register(
            NodeDefinition(
                type_name="shap_explainer",
                display_name="Explain Model with SHAP",
                category="Visualization",
                inputs=[
                    PortSpec("model", "model", PortDirection.INPUT),
                    PortSpec("dataframe", "dataframe", PortDirection.INPUT),
                ],
                outputs=[
                    PortSpec("console_output", "string", PortDirection.OUTPUT),
                ],
            )
        )
    
    # Testing category nodes
    registry.register(
        NodeDefinition(
            type_name="test_dataset",
            display_name="Load Evaluation Dataset",
            category="Testing",
            outputs=[
                PortSpec("test_data", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="manual_input",
            display_name="Enter Inference Rows",
            category="Testing",
            inputs=[
                PortSpec("schema", "any", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("test_data", "dataframe", PortDirection.OUTPUT),
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
            ],
            palette_visible=False,
        )
    )
    registry.register(
        NodeDefinition(
            type_name="predict",
            display_name="Run Inference",
            category="Testing",
            inputs=[
                PortSpec("model", "model", PortDirection.INPUT),
                PortSpec("test_data", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("predictions", "predictions", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="prediction_results",
            display_name="View Inference Results",
            category="Testing",
            inputs=[
                PortSpec("predictions", "predictions", PortDirection.INPUT),
            ],
            outputs=[],
        )
    )

    return registry


def build_sandbox_registry() -> NodeRegistry:
    """Build the registry supported by :class:`SandboxExecutor`.

    The Models Workspace has a deliberately smaller execution engine than the
    main pipeline.  Only expose nodes that engine can actually execute; showing
    main-pipeline nodes here creates graphs that inevitably fail as
    ``Unsupported node``.
    """
    registry = NodeRegistry()
    registry.register(
        NodeDefinition(
            type_name="data_input",
            display_name="Enter Data",
            category="Data",
            outputs=[
                PortSpec("data", "any", PortDirection.OUTPUT),
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="synthetic_input",
            display_name="Enter Inference Rows",
            category="Data",
            outputs=[PortSpec("dataframe", "dataframe", PortDirection.OUTPUT)],
            palette_visible=False,
        )
    )
    registry.register(
        NodeDefinition(
            type_name="saved_model_ref",
            display_name="Load Saved Model",
            category="Models",
            inputs=[
                PortSpec("dataframe", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("predictions", "predictions", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="prediction_output",
            display_name="View Inference Results",
            category="Testing",
            inputs=[
                PortSpec("predictions", "predictions", PortDirection.INPUT),
            ],
            outputs=[PortSpec("predictions", "predictions", PortDirection.OUTPUT)],
        )
    )

    return registry

