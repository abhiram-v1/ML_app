from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional, Tuple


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
            use_mode = self.properties.get("use_mode", "false") == "true"
            if use_mode:
                # Spawn Use mode: no inputs needed, pulls from spawn store
                return []
            else:
                # Spawn mode: accepts any input
                return [PortSpec("input", "any", PortDirection.INPUT)]
        
        if self.definition.type_name == "data_split":
            merge_mode = self.properties.get("merge_mode", "false") == "true"
            if merge_mode:
                # Merge mode: single input (supports multiple connections)
                return [PortSpec("input", "dataframe", PortDirection.INPUT)]
            else:
                # Split mode: one input -> multiple outputs
                return [PortSpec("input", "any", PortDirection.INPUT)]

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
            use_mode = self.properties.get("use_mode", "false") == "true"
            if use_mode:
                # Spawn Use mode: output the spawned data
                return [PortSpec("output", "any", PortDirection.OUTPUT)]
            else:
                # Spawn mode: passthrough so it can be chained
                return [PortSpec("passthrough", "any", PortDirection.OUTPUT)]
        
        if self.definition.type_name == "data_split":
            merge_mode = self.properties.get("merge_mode", "false") == "true"
            if merge_mode:
                # Merge mode: multiple inputs -> one output
                base_type = self.properties.get("output_type", "any")
                return [PortSpec("output", base_type, PortDirection.OUTPUT)]
            else:
                # Split mode: one input -> multiple outputs
                try:
                    num_ports = int(self.properties.get("num_ports", "2"))
                    num_ports = max(1, min(10, num_ports))  # Limit between 1-10
                except (ValueError, TypeError):
                    num_ports = 2
            
                base_type = self.properties.get("output_type", "any")
                outputs = []
                for i in range(num_ports):
                    outputs.append(PortSpec(f"output_{i+1}", base_type, PortDirection.OUTPUT))
                return outputs
        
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
        # For spawn, show "Spawn Use" when in use mode
        if self.definition.type_name == "spawn":
            use_mode = self.properties.get("use_mode", "false") == "true"
            channel = self.properties.get("spawn_channel", "1")
            if use_mode:
                return f"Spawn Use #{channel}"
            return f"Spawn #{channel}"
        
        # For data split, show "Data Merge" when in merge mode
        if self.definition.type_name == "data_split":
            merge_mode = self.properties.get("merge_mode", "false") == "true"
            return "Data Merge" if merge_mode else "Data Split"
        
        # For feature selection, show "Feature Extraction" when in extraction mode
        if self.definition.type_name == "feature_selection":
            extraction_mode = self.properties.get("extraction_mode", "false") == "true"
            return "Feature Extraction" if extraction_mode else "Feature Selection"
        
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
            categories.setdefault(definition.category, []).append(definition)
        return categories


def build_default_registry() -> NodeRegistry:
    registry = NodeRegistry()

    registry.register(
        NodeDefinition(
            type_name="dataset",
            display_name="Dataset",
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
            display_name="Preloaded Dataset",
            category="Data",
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="python_code",
            display_name="Python Code",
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
            type_name="data_cleaner",
            display_name="Data Cleaner",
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
            display_name="Data Profiler",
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
            display_name="Feature Router",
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
            display_name="Statistics",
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
            type_name="console",
            display_name="Console",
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
            display_name="Train/Test Split",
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
            type_name="data_split",
            display_name="Data Split/Merge",
            category="Processing",
            inputs=[],  # Dynamic inputs in merge mode
            outputs=[],  # Dynamic outputs in split mode
            supports_dynamic_outputs=True,
            supports_dynamic_inputs=True,
        )
    )
    registry.register(
        NodeDefinition(
            type_name="spawn",
            display_name="Spawn",
            category="Processing",
            inputs=[],   # Dynamic: input in Spawn mode, none in Spawn Use mode
            outputs=[],  # Dynamic: passthrough in Spawn mode, output in Spawn Use mode
            supports_dynamic_inputs=True,
            supports_dynamic_outputs=True,
        )
    )
    registry.register(
        NodeDefinition(
            type_name="schema_converter",
            display_name="Schema Converter",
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
            display_name="Combine Datasets",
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
            display_name="Data Balancer",
            category="Processing",
            inputs=[
                PortSpec("train", "dataframe", PortDirection.INPUT),
                PortSpec("test", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("train", "dataframe", PortDirection.OUTPUT),
                PortSpec("test", "dataframe", PortDirection.OUTPUT),
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    # Preprocessing nodes
    registry.register(
        NodeDefinition(
            type_name="outlier_treatment",
            display_name="Outlier Treatment",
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
            display_name="Distribution Transformation",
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
            display_name="Categorical Value Normalization",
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
            display_name="Rare Category Consolidation",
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
            display_name="Categorical Feature Encoding",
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
            display_name="Feature Scaling and Normalization",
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
            display_name="Scatter Plot",
            category="Visualization",
            inputs=[PortSpec("dataframe", "dataframe", PortDirection.INPUT)],
            outputs=[PortSpec("graph_output", "plot_spec", PortDirection.OUTPUT)],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="feature_distribution",
            display_name="Feature Distribution",
            category="Visualization",
            inputs=[PortSpec("dataframe", "dataframe", PortDirection.INPUT)],
            outputs=[PortSpec("graph_output", "plot_spec", PortDirection.OUTPUT)],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="correlation_heatmap",
            display_name="Correlation Heatmap",
            category="Visualization",
            inputs=[PortSpec("dataframe", "dataframe", PortDirection.INPUT)],
            outputs=[PortSpec("graph_output", "plot_spec", PortDirection.OUTPUT)],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="box_plot",
            display_name="Box Plot",
            category="Visualization",
            inputs=[PortSpec("dataframe", "dataframe", PortDirection.INPUT)],
            outputs=[PortSpec("graph_output", "plot_spec", PortDirection.OUTPUT)],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="line_plot",
            display_name="Line Plot",
            category="Visualization",
            inputs=[PortSpec("dataframe", "dataframe", PortDirection.INPUT)],
            outputs=[PortSpec("graph_output", "plot_spec", PortDirection.OUTPUT)],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="histogram",
            display_name="Histogram",
            category="Visualization",
            inputs=[PortSpec("dataframe", "dataframe", PortDirection.INPUT)],
            outputs=[PortSpec("graph_output", "plot_spec", PortDirection.OUTPUT)],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="roc_curve",
            display_name="ROC Curve",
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
            display_name="Precision-Recall Curve",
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
            display_name="Confusion Matrix",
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
            display_name="Residual Plot",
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
            display_name="Prediction vs Actual",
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
            display_name="Chart Renderer",
            category="Visualization",
            inputs=[PortSpec("plot_spec", "plot_spec", PortDirection.INPUT)],
            outputs=[],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="saved_model_ref",
            display_name="Saved Model",
            category="Models",
            inputs=[],
            outputs=[
                PortSpec("model", "model", PortDirection.OUTPUT),
            ],
        )
    )

    # Variable operation nodes
    registry.register(
        NodeDefinition(
            type_name="get_variable",
            display_name="Get Variable",
            category="Variables",
            inputs=[],
            outputs=[
                PortSpec("value", "any", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="set_variable",
            display_name="Set Variable",
            category="Variables",
            inputs=[
                PortSpec("value", "any", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("value", "any", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="increment_variable",
            display_name="Increment Variable",
            category="Variables",
            inputs=[],
            outputs=[
                PortSpec("value", "number", PortDirection.OUTPUT),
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
            display_name="Branch",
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
            display_name="For Loop",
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
            display_name="Select Columns",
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
            type_name="drop_columns",
            display_name="Drop Columns",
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
            display_name="Group By",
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
            display_name="Aggregate",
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
            display_name="Derived Expression",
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
            display_name="Sort",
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
            display_name="Join/Merge",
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
            display_name="Pivot",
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
    
    # Hyperparameter Tuning
    registry.register(
        NodeDefinition(
            type_name="grid_search",
            display_name="Grid Search",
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
            type_name="random_search",
            display_name="Random Search",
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
    
    # Cross-Validation
    registry.register(
        NodeDefinition(
            type_name="cross_validation",
            display_name="Cross Validation",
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
            display_name="Stratified CV",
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
            display_name="Ensemble",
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
            display_name="Feature Selection",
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
            display_name="Try/Catch",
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
            display_name="Retry",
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
            display_name="Validate",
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
            display_name="Log",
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
            display_name="Inspect",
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
            display_name="Breakpoint",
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
            display_name="Extract",
            category="Debugging",
            inputs=[
                PortSpec("input", "any", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("metadata", "any", PortDirection.OUTPUT),
                PortSpec("passthrough", "any", PortDirection.OUTPUT),
            ],
        )
    )
    
    # 5.3 System Integration
    registry.register(
        NodeDefinition(
            type_name="file_io",
            display_name="File I/O",
            category="System Integration",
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
            type_name="database",
            display_name="Database",
            category="System Integration",
            inputs=[],
            outputs=[
                PortSpec("data", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="api_call",
            display_name="API Call",
            category="System Integration",
            inputs=[],
            outputs=[
                PortSpec("response", "any", PortDirection.OUTPUT),
            ],
        )
    )
    
    # Phase 1: Professional ML Nodes
    
    # Phase 1: Professional ML Nodes
    
    # Feature Encoder and specific Feature Selector removed as they were redundant
    # with Categorical Encoding and Feature Selection nodes.
    
    # Hyperparameter Tuner (base model and target are properties; outputs tuned parameters for algorithm nodes)
    registry.register(
        NodeDefinition(
            type_name="hyperparameter_tuner",
            display_name="Hyperparameter Tuner",
            category="Models",
            inputs=[
                PortSpec("train", "dataframe", PortDirection.INPUT),
                PortSpec("test", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("model", "model", PortDirection.OUTPUT),
                PortSpec("best_params", "any", PortDirection.OUTPUT),
                PortSpec("parameters", "any", PortDirection.OUTPUT),
            ],
        )
    )
    
    # Cross Validator
    registry.register(
        NodeDefinition(
            type_name="cross_validator",
            display_name="Cross Validator",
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
            ],
        )
    )
    
    # LightGBM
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
            ],
        )
    )
    
    # CatBoost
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
            ],
        )
    )
    
    # SHAP Explainer
    registry.register(
        NodeDefinition(
            type_name="shap_explainer",
            display_name="SHAP Explainer",
            category="Visualization",
            inputs=[
                PortSpec("model", "model", PortDirection.INPUT),
                PortSpec("dataframe", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("graph_output", "graph", PortDirection.OUTPUT),
            ],
        )
    )
    
    # Data Validator
    registry.register(
        NodeDefinition(
            type_name="data_validator",
            display_name="Data Validator",
            category="Processing",
            inputs=[
                PortSpec("dataframe", "dataframe", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("validation_report", "any", PortDirection.OUTPUT),
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    # Testing category nodes
    registry.register(
        NodeDefinition(
            type_name="test_dataset",
            display_name="Test Dataset",
            category="Testing",
            outputs=[
                PortSpec("test_data", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="predict",
            display_name="Predict",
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
            display_name="Prediction Results",
            category="Testing",
            inputs=[
                PortSpec("predictions", "predictions", PortDirection.INPUT),
            ],
            outputs=[],
        )
    )

    return registry


def build_sandbox_registry() -> NodeRegistry:
    registry = NodeRegistry()
    registry.register(
        NodeDefinition(
            type_name="synthetic_input",
            display_name="Synthetic Input",
            category="Data",
            outputs=[PortSpec("dataframe", "dataframe", PortDirection.OUTPUT)],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="dataset",
            display_name="Dataset",
            category="Data",
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="data_cleaner",
            display_name="Data Cleaner",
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
            type_name="saved_model_ref",
            display_name="Saved Model",
            category="Models",
            inputs=[],
            outputs=[
                PortSpec("model", "model", PortDirection.OUTPUT),
            ],
        )
    )
    # Testing category nodes
    registry.register(
        NodeDefinition(
            type_name="test_dataset",
            display_name="Test Dataset",
            category="Testing",
            outputs=[
                PortSpec("test_data", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="predict",
            display_name="Predict",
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
            display_name="Prediction Results",
            category="Testing",
            inputs=[
                PortSpec("predictions", "predictions", PortDirection.INPUT),
            ],
            outputs=[],
        )
    )

    return registry

