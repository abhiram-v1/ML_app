"""Deep Learning node registry (v1).

Scope: Neural Networks only. Role-based nodes per Deep_Learning_architecture.md.
"""

from __future__ import annotations

from .nodes import NodeDefinition, NodeRegistry, PortDirection, PortSpec, build_default_registry


DL_CATEGORY_ARCH = "Architecture"
DL_CATEGORY_ACT = "Activation"
DL_CATEGORY_INIT = "Init & Regularization"
DL_CATEGORY_TRAIN = "Training"
DL_CATEGORY_EVAL = "Evaluation"
DL_CATEGORY_PREP = "Pre-processing"
DL_CATEGORY_VIS = "Visualization"
DL_SPEC_TYPE = "dl_spec"


def build_dl_registry() -> NodeRegistry:
    """Build and return the DL v1 registry."""
    registry = NodeRegistry()

    # Shared data nodes (DatasetManager sources)
    registry.register(
        NodeDefinition(
            type_name="dataset",
            display_name="Dataset",
            category="Data",
            outputs=[PortSpec("dataframe", "dataframe", PortDirection.OUTPUT)],
        )
    )
    registry.register(
        NodeDefinition(
            type_name="train_test_split",
            display_name="Train/Test Split",
            category="Data",
            inputs=[PortSpec("dataframe", "dataframe", PortDirection.INPUT)],
            outputs=[
                PortSpec("train", "dataframe", PortDirection.OUTPUT),
                PortSpec("test", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    # Preloaded datasets for DL tab: tabular + (future) image datasets (e.g. MNIST); ML tab has builtin_dataset only
    registry.register(
        NodeDefinition(
            type_name="builtin_dataset_dl",
            display_name="Preloaded Dataset",
            category="Data",
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )
    # Pre-processing nodes (imported from ML Processing category)
    ml_registry = build_default_registry()
    for definition in ml_registry.list_by_category().get("Processing", []):
        if registry.get(definition.type_name):
            continue
        registry.register(
            NodeDefinition(
                type_name=definition.type_name,
                display_name=definition.display_name,
                category=DL_CATEGORY_PREP,
                inputs=definition.inputs,
                outputs=definition.outputs,
                supports_dynamic_outputs=definition.supports_dynamic_outputs,
                supports_dynamic_inputs=definition.supports_dynamic_inputs,
            )
        )
    registry.register(
        NodeDefinition(
            type_name="console",
            display_name="Console",
            category="Debugging",
            inputs=[PortSpec("input", "any", PortDirection.INPUT)],
            outputs=[PortSpec("passthrough", "any", PortDirection.OUTPUT)],
        )
    )

    # 5.1 Network Architecture Node (Structural definition only)
    registry.register(
        NodeDefinition(
            type_name="dl_architecture",
            display_name="Architecture (MLP)",
            category=DL_CATEGORY_ARCH,
            outputs=[
                PortSpec("architecture", DL_SPEC_TYPE, PortDirection.OUTPUT),
            ],
        )
    )
    # CNN Architecture Node (conv blocks + FC tail; outputs type=cnn spec)
    registry.register(
        NodeDefinition(
            type_name="dl_cnn_architecture",
            display_name="CNN Architecture",
            category=DL_CATEGORY_ARCH,
            outputs=[
                PortSpec("architecture", DL_SPEC_TYPE, PortDirection.OUTPUT),
            ],
        )
    )
    # Image Dataset: folder or CSV -> dataframe payload with path + label + image metadata
    registry.register(
        NodeDefinition(
            type_name="image_dataset",
            display_name="Image Dataset",
            category="Data",
            inputs=[],
            outputs=[
                PortSpec("dataframe", "dataframe", PortDirection.OUTPUT),
            ],
        )
    )

    # 5.2 Activation Configuration Node
    registry.register(
        NodeDefinition(
            type_name="dl_activation_config",
            display_name="Activation Config",
            category=DL_CATEGORY_ACT,
            inputs=[
                PortSpec("train", "dataframe", PortDirection.INPUT),
                PortSpec("architecture", DL_SPEC_TYPE, PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("model_graph", DL_SPEC_TYPE, PortDirection.OUTPUT),
            ],
        )
    )

    # 5.3 Initialization & Regularization Node
    registry.register(
        NodeDefinition(
            type_name="dl_init_regularization",
            display_name="Init & Regularization",
            category=DL_CATEGORY_INIT,
            inputs=[
                PortSpec("model_graph", DL_SPEC_TYPE, PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("initialized_model", DL_SPEC_TYPE, PortDirection.OUTPUT),
            ],
        )
    )

    # 5.4 Training Strategy Node
    # Train data flows through initialized_model (from Activation Config -> Init & Reg)
    # Only test port needed for evaluation
    registry.register(
        NodeDefinition(
            type_name="dl_training_strategy",
            display_name="Training Strategy",
            category=DL_CATEGORY_TRAIN,
            inputs=[
                PortSpec("test", "dataframe", PortDirection.INPUT),
                PortSpec("initialized_model", DL_SPEC_TYPE, PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("training_config", DL_SPEC_TYPE, PortDirection.OUTPUT),
                PortSpec("model", "any", PortDirection.OUTPUT),
            ],
        )
    )

    # 5.5 Evaluation & Inference Node
    registry.register(
        NodeDefinition(
            type_name="dl_evaluation_inference",
            display_name="Evaluation & Inference",
            category=DL_CATEGORY_EVAL,
            inputs=[
                PortSpec("model", "any", PortDirection.INPUT),
            ],
            outputs=[
                PortSpec("evaluation", DL_SPEC_TYPE, PortDirection.OUTPUT),
                PortSpec("console_output", "any", PortDirection.OUTPUT),
            ],
        )
    )

    # -------------------------------------------------------------------------
    # Real-time Visualization Nodes (optional, user must add to enable graphs)
    # -------------------------------------------------------------------------

    # Training Loss Graph - displays real-time training loss during training
    registry.register(
        NodeDefinition(
            type_name="dl_training_loss_graph",
            display_name="Training Loss Graph",
            category=DL_CATEGORY_VIS,
            inputs=[
                PortSpec("training_config", DL_SPEC_TYPE, PortDirection.INPUT),
            ],
            outputs=[],
        )
    )

    # Validation Loss Graph - displays real-time validation loss during training
    registry.register(
        NodeDefinition(
            type_name="dl_validation_loss_graph",
            display_name="Validation Loss Graph",
            category=DL_CATEGORY_VIS,
            inputs=[
                PortSpec("training_config", DL_SPEC_TYPE, PortDirection.INPUT),
            ],
            outputs=[],
        )
    )

    # Gradient Norm Graph - displays real-time gradient norm during training
    registry.register(
        NodeDefinition(
            type_name="dl_gradient_norm_graph",
            display_name="Gradient Norm Graph",
            category=DL_CATEGORY_VIS,
            inputs=[
                PortSpec("training_config", DL_SPEC_TYPE, PortDirection.INPUT),
            ],
            outputs=[],
        )
    )

    return registry
