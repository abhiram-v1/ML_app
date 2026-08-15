from __future__ import annotations

"""Focused regression tests for production-facing built-in node contracts.

Run from the project root with::

    python -m scripts.builtin_node_regression_tests
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from ml_builder.core.dataset_manager import DatasetManager
from ml_builder.core.graph_manager import GraphManager
from ml_builder.core.graph_model import GraphModel
from ml_builder.core.inference import SandboxExecutor
from ml_builder.core.model_store import ModelStore
from ml_builder.core.nodes import Connection, NodeInstance, build_default_registry, build_sandbox_registry
from ml_builder.core.pipeline import PipelineExecutor, _ensure_sklearn_loaded


class BuiltinNodeRegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        _ensure_sklearn_loaded()
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.registry = build_default_registry()
        self.executor = PipelineExecutor(
            datasets=DatasetManager(config_dir=root / "datasets"),
            registry=self.registry,
            graph_manager=GraphManager(),
            model_store=ModelStore(base_dir=root / "models"),
        )

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _node(self, node_type: str, properties: dict[str, str] | None = None) -> NodeInstance:
        definition = self.registry.get(node_type)
        self.assertIsNotNone(definition, f"missing node definition: {node_type}")
        return NodeInstance(node_type, definition, properties or {})

    def test_validate_routes_only_success_or_error(self) -> None:
        rules = {
            "type": "dataframe",
            "min_rows": 2,
            "required_columns": ["id", "score", "group"],
            "not_null_columns": ["score"],
            "unique_columns": ["id"],
            "column_types": {"id": "integer", "score": "numeric"},
            "ranges": {"score": {"min": 0, "max": 100}},
            "allowed_values": {"group": ["a", "b"]},
            "max_null_fraction": 0.25,
        }
        node = self._node("validate", {"validation_rules": json.dumps(rules)})
        valid_payload = {
            "data": pd.DataFrame({"id": [1, 2], "score": [25.0, 80.0], "group": ["a", "b"]})
        }
        success = self.executor._exec_validate(node, {"data": valid_payload})  # noqa: SLF001
        self.assertEqual(set(success.outputs), {"valid_data"})
        self.assertIs(success.outputs["valid_data"], valid_payload)

        invalid_payload = {
            "data": pd.DataFrame({"id": [1, 1], "score": [125.0, np.nan], "group": ["a", "c"]})
        }
        failure = self.executor._exec_validate(node, {"data": invalid_payload})  # noqa: SLF001
        self.assertEqual(set(failure.outputs), {"error"})
        error = failure.outputs["error"]
        self.assertGreaterEqual(len(error["violations"]), 4)
        rules_seen = {item["rule"] for item in error["violations"]}
        self.assertTrue({"not_null_columns", "unique_columns", "ranges", "allowed_values"}.issubset(rules_seen))

    def test_validate_rejects_malformed_and_unknown_rules(self) -> None:
        malformed = self._node("validate", {"validation_rules": "{"})
        result = self.executor._exec_validate(malformed, {"data": [1]})  # noqa: SLF001
        self.assertEqual(result.outputs["error"]["violations"][0]["rule"], "rules_json")

        unknown = self._node("validate", {"validation_rules": '{"requred": true}'})
        result = self.executor._exec_validate(unknown, {"data": [1]})  # noqa: SLF001
        self.assertEqual(result.outputs["error"]["violations"][0]["rule"], "unknown_rules")

        bad_range = self._node(
            "validate",
            {"validation_rules": '{"ranges": {"value": {"min": "zero"}}}'},
        )
        result = self.executor._exec_validate(  # noqa: SLF001
            bad_range,
            {"data": {"data": pd.DataFrame({"value": [1, 2]})}},
        )
        self.assertEqual(result.outputs["error"]["violations"][0]["rule"], "ranges")

    def test_breakpoint_preserves_dataframe_payload_contract(self) -> None:
        payload = {"data": pd.DataFrame({"value": [1, 2]}), "dataset_name": "payload"}
        node = self._node("breakpoint", {"active": "false", "num_ports": "1"})
        result = self.executor._exec_breakpoint(node, {"input_1": payload})  # noqa: SLF001
        self.assertIs(result.outputs["output_1"], payload)
        self.assertIs(result.outputs["dataframe"], payload)

    def test_cross_validator_maps_mse_and_returns_positive_losses(self) -> None:
        x = pd.DataFrame({"x": np.arange(12, dtype=float)})
        y = pd.Series(3.0 * x["x"] + 2.0)
        node = self._node(
            "cross_validator",
            {"cv_method": "kfold", "n_folds": "3", "scoring": "mse"},
        )
        result = self.executor._exec_cross_validator(  # noqa: SLF001
            node,
            {
                "model": {"estimator": LinearRegression()},
                "train": {"X": x, "y": y, "problem_type": "regression"},
            },
        )
        scores = result.outputs["cv_scores"]
        self.assertEqual(scores["scoring"], "mse")
        self.assertTrue(all(score >= 0 for score in scores["scores"]))
        self.assertLess(scores["mean"], 1e-20)

    def test_model_tuning_uses_training_data_only_and_returns_attempt_history(self) -> None:
        x_train = pd.DataFrame({"x": np.arange(16, dtype=float)})
        y_train = pd.Series(2.0 * x_train["x"] + 1.0)
        setup = self.executor._exec_model_setup(  # noqa: SLF001
            self._node("model_setup", {"algorithm": "linear_regression", "random_seed": "42"}), {}
        ).outputs["model_setup"]
        search_space = self.executor._exec_data_input(  # noqa: SLF001
            self._node(
                "data_input",
                {"format": "json", "content": '{"fit_intercept": [true, false]}'},
            ),
            {},
        ).outputs["data"]
        validation = self.executor._exec_validation_settings(  # noqa: SLF001
            self._node(
                "validation_settings",
                {"method": "kfold", "folds": "3", "metric": "mse", "random_seed": "42"},
            ), {},
        ).outputs["validation_settings"]
        result = self.executor._exec_tune_model(  # noqa: SLF001
            self._node("tune_model", {"search_method": "grid", "max_attempts": "4", "workers": "1"}),
            {
                "train": {"X": x_train, "y": y_train, "problem_type": "regression"},
                "model_setup": setup,
                "search_space": search_space,
                "validation_settings": validation,
            },
        )
        model = result.outputs["model"]
        attempts = result.outputs["tuning_results"]["data"]
        self.assertNotIn("X_test", model)
        self.assertEqual(len(attempts), 2)
        self.assertTrue((attempts["status"] == "completed").all())
        self.assertGreaterEqual(model["best_cv_score"], 0)
        self.assertEqual(result.outputs["graph_output"]["plot_type"], "line")
        table = self.executor._exec_tuning_results(  # noqa: SLF001
            self._node("tuning_results"),
            {"tuning_run": result.outputs["tuning_run"]},
        )
        self.assertEqual(len(table.outputs["dataframe"]["data"]), 2)

    def test_enter_data_parses_safe_literals_and_builds_dataframe_payloads(self) -> None:
        json_node = self._node(
            "data_input",
            {
                "format": "json",
                "content": '[{"age": 20, "active": true}, {"age": 35, "active": false}]',
            },
        )
        json_result = self.executor._exec_data_input(json_node, {})  # noqa: SLF001
        self.assertEqual(json_result.outputs["data"][0]["age"], 20)
        frame = json_result.outputs["dataframe"]["data"]
        self.assertEqual(frame.shape, (2, 2))
        self.assertEqual(frame["active"].tolist(), [True, False])

        python_node = self._node(
            "data_input",
            {"format": "python", "content": "{'max_depth': (3, 6), 'bootstrap': {True, False}}"},
        )
        python_result = self.executor._exec_data_input(python_node, {})  # noqa: SLF001
        self.assertEqual(python_result.outputs["data"]["max_depth"], (3, 6))
        self.assertEqual(python_result.outputs["data"]["bootstrap"], {True, False})

        uneven_search_space = self.executor._exec_data_input(  # noqa: SLF001
            self._node(
                "data_input",
                {
                    "format": "json",
                    "content": '{"n_estimators": [100, 200, 500], "max_depth": [3, 6]}',
                },
            ),
            {},
        )
        self.assertIn("data", uneven_search_space.outputs)
        self.assertNotIn("dataframe", uneven_search_space.outputs)

    def test_enter_data_seeds_empty_literal_from_connected_model_schema(self) -> None:
        schema_metadata = {
            "feature_schema": [
                {"name": "age", "kind": "integer", "dtype": "int64"},
                {
                    "name": "segment",
                    "kind": "categorical",
                    "dtype": "object",
                    "options": ["consumer", "business"],
                },
            ],
            "problem_type": "classification",
        }
        node = self._node("data_input", {"format": "python", "content": "{}"})
        result = self.executor._exec_data_input(node, {"schema": schema_metadata})  # noqa: SLF001

        self.assertEqual(
            result.outputs["data"],
            [{"age": None, "segment": None}],
        )
        self.assertEqual(result.outputs["dataframe"]["data"].columns.tolist(), ["age", "segment"])
        self.assertEqual(result.outputs["dataframe"]["problem_type"], "classification")
        self.assertEqual([field["name"] for field in json.loads(node.properties["schema"])], ["age", "segment"])

    def test_enter_data_schema_never_replaces_existing_user_content(self) -> None:
        original = '[{"age": 42}]'
        node = self._node("data_input", {"format": "json", "content": original})
        result = self.executor._exec_data_input(  # noqa: SLF001
            node,
            {"schema": {"feature_schema": [{"name": "age", "kind": "integer"}]}},
        )
        self.assertEqual(node.properties["content"], original)
        self.assertEqual(result.outputs["data"], [{"age": 42}])

    def test_enter_data_migrates_removed_table_mode_to_json(self) -> None:
        node = self._node(
            "data_input",
            {
                "format": "table",
                "schema": json.dumps([{"name": "age", "kind": "integer"}]),
                "rows": json.dumps([{"age": 42}, {"age": 57}]),
            },
        )
        result = self.executor._exec_data_input(node, {})  # noqa: SLF001

        self.assertEqual(node.properties["format"], "json")
        self.assertNotIn("rows", node.properties)
        self.assertEqual(json.loads(node.properties["content"]), [{"age": 42}, {"age": 57}])
        self.assertEqual(result.outputs["dataframe"]["data"]["age"].tolist(), [42, 57])

    def test_tune_model_reports_unknown_sklearn_parameter_with_suggestion(self) -> None:
        with self.assertRaisesRegex(ValueError, "depth.*max_depth"):
            self.executor._resolve_search_space(  # noqa: SLF001
                {"depth": [3, 6]},
                "random_forest",
                "classification",
                42,
            )

    def test_legacy_tuning_port_migrates_to_search_space(self) -> None:
        graph = GraphModel()
        source = self._node("parameter_ranges")
        target = self._node("tune_model")
        graph.add_node(source)
        graph.add_node(target)
        graph.add_connection(Connection(source.node_id, "parameter_ranges", target.node_id, "parameter_ranges"))
        restored = GraphModel.from_dict(graph.to_dict(), self.registry)
        self.assertEqual(restored.connections[0].target_port, "search_space")

    def test_scale_columns_supports_individual_methods_without_leakage(self) -> None:
        train = pd.DataFrame(
            {
                "age": [10.0, 20.0, 30.0],
                "income": [100.0, 200.0, 1000.0],
                "subscribed": [0, 1, 0],
            }
        )
        test = pd.DataFrame(
            {
                "age": [40.0],
                "income": [550.0],
                "subscribed": [1],
            }
        )
        node = self._node(
            "feature_scaling",
            {
                "columns": "age,income",
                "scaling_method": "standard",
                "column_scalers": json.dumps({"age": "standard", "income": "minmax"}),
                "exclude_binary": "true",
            },
        )

        result = self.executor._exec_feature_scaling(  # noqa: SLF001
            {
                "train": {"X": train, "y": pd.Series([0, 1, 0]), "preprocessors": []},
                "test": {"X": test, "y": pd.Series([1]), "preprocessors": []},
            },
            node,
        )

        scaled_train = result.outputs["train"]["X"]
        scaled_test = result.outputs["test"]["X"]
        self.assertAlmostEqual(float(scaled_train["age"].mean()), 0.0)
        self.assertAlmostEqual(float(scaled_train["age"].std(ddof=0)), 1.0)
        self.assertTrue(np.allclose(scaled_train["income"], [0.0, 1.0 / 9.0, 1.0]))
        self.assertAlmostEqual(float(scaled_test.loc[0, "income"]), 0.5)
        self.assertEqual(int(scaled_test.loc[0, "subscribed"]), 1)

        scaling_steps = result.outputs["train"]["preprocessors"]
        self.assertEqual(
            {step["method"]: step["columns"] for step in scaling_steps},
            {"standard": ["age"], "minmax": ["income"]},
        )

        estimator = LinearRegression().fit(scaled_train, pd.Series([1.0, 2.0, 4.0]))
        prediction = self.executor._exec_predict(  # noqa: SLF001
            {
                "model": {
                    "estimator": estimator,
                    "encoded_columns": list(train.columns),
                    "feature_names": list(train.columns),
                    "preprocessors": scaling_steps,
                    "problem_type": "regression",
                },
                "test_data": {"data": test},
            },
            self._node("predict"),
        )
        expected = estimator.predict(scaled_test)[0]
        actual = prediction.outputs["predictions"]["predictions"][0]
        self.assertAlmostEqual(float(actual), float(expected))

    def test_parameter_ranges_rejects_ambiguous_rows(self) -> None:
        result_node = self._node(
            "parameter_ranges",
            {"ranges": json.dumps([{
                "name": "learning_rate", "kind": "number",
                "start": "1", "end": "0.01", "spacing": "linear",
            }])},
        )
        with self.assertRaisesRegex(ValueError, "From value above"):
            self.executor._exec_parameter_ranges(result_node, {})  # noqa: SLF001

    def test_expression_node_accepts_multiline_python_expressions_and_rejects_blocks(self) -> None:
        expression = self._node(
            "derived_expression",
            {
                "columns": "age,sex",
                "expression": '(\n    age >= 25\n    and sex == "male"\n)',
            },
        )
        result = self.executor._exec_derived_expression(expression, {})  # noqa: SLF001
        self.assertIn("age >= 25", result.outputs["expression"])

        block = self._node(
            "derived_expression",
            {"columns": "age", "expression": "if age >= 25:\n    True"},
        )
        with self.assertRaisesRegex(ValueError, "one Python expression"):
            self.executor._exec_derived_expression(block, {})  # noqa: SLF001

    def test_replaced_tuners_are_not_exposed_in_the_palette(self) -> None:
        self.assertIsNone(self.registry.get("random_search"))
        self.assertIsNone(self.registry.get("hyperparameter_tuner"))

    def test_enter_data_replaces_legacy_literal_sources_in_the_palette(self) -> None:
        visible_types = {
            definition.type_name
            for definitions in self.registry.list_by_category().values()
            for definition in definitions
        }
        self.assertIn("data_input", visible_types)
        self.assertNotIn("manual_input", visible_types)
        self.assertNotIn("parameter_ranges", visible_types)
        self.assertIsNotNone(self.registry.get("manual_input"))
        self.assertIsNotNone(self.registry.get("parameter_ranges"))

    def test_spawn_nodes_replace_visible_variable_nodes(self) -> None:
        self.assertIsNotNone(self.registry.get("spawn"))
        self.assertIsNotNone(self.registry.get("spawn_use"))
        self.assertIsNone(self.registry.get("get_variable"))
        self.assertIsNone(self.registry.get("set_variable"))
        self.assertIsNone(self.registry.get("increment_variable"))

        spawn = self._node("spawn")
        spawn_result = self.executor._exec_spawn(spawn, {"input": 0.8})  # noqa: SLF001
        self.assertEqual(spawn_result.outputs["passthrough"], 0.8)
        use_spawn = self._node("spawn_use", {"spawn_channel": "spawn"})
        result = self.executor._exec_spawn_use(use_spawn, {})  # noqa: SLF001
        self.assertEqual(result.outputs["output"], 0.8)

    def test_model_tuning_applies_declared_parameter_names(self) -> None:
        estimator = self.executor._create_base_model(  # noqa: SLF001
            "random_forest", "classification",
            {"random_state": 42, "n_estimators": 75, "min_samples_split": 5},
        )
        self.assertEqual(estimator.get_params()["n_estimators"], 75)
        self.assertEqual(estimator.get_params()["min_samples_split"], 5)

    def test_models_workspace_registry_and_prediction_chain(self) -> None:
        sandbox_registry = build_sandbox_registry()
        exposed = {
            definition.type_name
            for definitions in sandbox_registry.list_by_category().values()
            for definition in definitions
        }
        self.assertEqual(exposed, {"data_input", "saved_model_ref", "prediction_output"})

        root = Path(self.temp_dir.name)
        store = ModelStore(root / "sandbox_models")
        training = pd.DataFrame({"x": [0.0, 1.0, 2.0], "z": [1.0, 1.0, 1.0]})
        estimator = LinearRegression().fit(training, pd.Series([1.0, 3.0, 5.0]))
        meta = store.save_model(
            name="sandbox regression",
            algorithm="LinearRegression",
            problem_type="regression",
            dataset_id=None,
            dataset_name="unit",
            raw_schema=[
                {"name": "x", "kind": "numeric", "dtype": "float64"},
                {"name": "z", "kind": "numeric", "dtype": "float64"},
            ],
            encoded_columns=["x", "z"],
            estimator=estimator,
            preprocessors=[],
        )

        graph = GraphModel()
        entered = NodeInstance(
            "entered",
            sandbox_registry.get("data_input"),
            {
                "format": "json",
                "schema": json.dumps([spec.__dict__ for spec in meta.feature_schema]),
                "content": json.dumps([{"x": 3.0, "z": 1.0}, {"x": 4.0, "z": 1.0}]),
            },
        )
        model = NodeInstance("model", sandbox_registry.get("saved_model_ref"), {"model_id": meta.model_id})
        output = NodeInstance("output", sandbox_registry.get("prediction_output"))
        for node in (entered, model, output):
            graph.add_node(node)
        graph.add_connection(Connection("entered", "dataframe", "model", "dataframe"))
        graph.add_connection(Connection("model", "predictions", "output", "predictions"))

        outcome = SandboxExecutor(store).run(graph)
        self.assertTrue(outcome.success, outcome.message)
        self.assertTrue(
            np.allclose(outcome.prediction_summary["prediction"], [7.0, 9.0])
        )

    def test_synthetic_input_reports_invalid_numeric_rows_without_crashing(self) -> None:
        registry = build_sandbox_registry()
        graph = GraphModel()
        synthetic = NodeInstance(
            "synthetic",
            registry.get("synthetic_input"),
            {
                "schema": json.dumps([{"name": "age", "kind": "numeric", "dtype": "float64"}]),
                "rows": json.dumps([{"age": "not-a-number"}]),
            },
        )
        graph.add_node(synthetic)
        outcome = SandboxExecutor(ModelStore(Path(self.temp_dir.name) / "invalid_models")).run(graph)
        self.assertFalse(outcome.success)
        self.assertIn("invalid row(s): 1", outcome.message)

    def test_manual_inference_input_accepts_metadata_and_multiple_rows(self) -> None:
        definition = self.registry.get("manual_input")
        self.assertIsNotNone(definition)
        self.assertEqual({port.name for port in definition.inputs}, {"schema"})
        self.assertEqual({port.name for port in definition.outputs}, {"test_data", "dataframe"})

        node = self._node(
            "manual_input",
            {
                "rows": json.dumps(
                    [
                        {"age": "32", "income": "65000.5", "segment": "business", "active": "true"},
                        {"age": "47", "income": "91000", "segment": "consumer", "active": "false"},
                    ]
                )
            },
        )
        metadata = {
            "problem_type": "classification",
            "target_column": "churned",
            "feature_schema": [
                {"name": "age", "kind": "integer", "dtype": "int64"},
                {"name": "income", "kind": "numeric", "dtype": "float64"},
                {"name": "segment", "kind": "categorical", "dtype": "category", "options": ["consumer", "business"]},
                {"name": "active", "kind": "boolean", "dtype": "bool"},
                {"name": "churned", "kind": "integer", "dtype": "int64"},
            ],
        }
        result = self.executor._exec_manual_input(node, {"schema": metadata})  # noqa: SLF001
        payload = result.outputs["test_data"]
        self.assertIs(payload, result.outputs["dataframe"])
        self.assertEqual(list(payload["data"].columns), ["age", "income", "segment", "active"])
        self.assertEqual(payload["data"]["age"].tolist(), [32, 47])
        self.assertEqual(payload["data"]["active"].tolist(), [True, False])
        self.assertEqual(payload["problem_type"], "classification")
        self.assertEqual(len(json.loads(node.properties["schema"])), 4)

    def test_manual_inference_input_runs_through_existing_predict_node(self) -> None:
        training = pd.DataFrame({"x": [0.0, 1.0, 2.0], "z": [1.0, 1.0, 1.0]})
        estimator = LinearRegression().fit(training, pd.Series([1.0, 3.0, 5.0]))
        manual = self._node(
            "manual_input",
            {
                "schema": json.dumps(
                    [
                        {"name": "x", "kind": "numeric", "dtype": "float64"},
                        {"name": "z", "kind": "numeric", "dtype": "float64"},
                    ]
                ),
                "rows": json.dumps([{"x": "3", "z": "1"}, {"x": "4", "z": "1"}]),
            },
        )
        manual_result = self.executor._exec_manual_input(manual, {})  # noqa: SLF001
        predict = self._node("predict")
        prediction_result = self.executor._exec_predict(  # noqa: SLF001
            {
                "model": {
                    "estimator": estimator,
                    "feature_names": ["x", "z"],
                    "model_name": "linear",
                    "problem_type": "regression",
                },
                "test_data": manual_result.outputs["test_data"],
            },
            predict,
        )
        self.assertTrue(np.allclose(prediction_result.outputs["predictions"]["predictions"], [7.0, 9.0]))

    def test_enter_data_runs_through_inference_without_a_manual_input_node(self) -> None:
        training = pd.DataFrame({"x": [0.0, 1.0, 2.0], "z": [1.0, 1.0, 1.0]})
        estimator = LinearRegression().fit(training, pd.Series([1.0, 3.0, 5.0]))
        entered = self._node(
            "data_input",
            {
                "format": "json",
                "content": '[{"x": 3, "z": 1}, {"x": 4, "z": 1}]',
                "schema": json.dumps(
                    [
                        {"name": "x", "kind": "numeric", "dtype": "float64"},
                        {"name": "z", "kind": "numeric", "dtype": "float64"},
                    ]
                ),
            },
        )
        entered_result = self.executor._exec_data_input(entered, {})  # noqa: SLF001
        prediction = self.executor._exec_predict(  # noqa: SLF001
            {
                "model": {
                    "estimator": estimator,
                    "feature_names": ["x", "z"],
                    "model_name": "linear",
                    "problem_type": "regression",
                },
                "test_data": entered_result.outputs["dataframe"],
            },
            self._node("predict"),
        )
        self.assertTrue(np.allclose(prediction.outputs["predictions"]["predictions"], [7.0, 9.0]))

    def test_model_metadata_keeps_feature_schema_for_manual_input(self) -> None:
        estimator = LinearRegression().fit(pd.DataFrame({"x": [0.0, 1.0]}), pd.Series([0.0, 1.0]))
        schema = [{"name": "x", "kind": "numeric", "dtype": "float64", "options": []}]
        metadata, _ = self.executor._extract_model_metadata(  # noqa: SLF001
            {"estimator": estimator, "raw_schema": schema, "problem_type": "regression"},
            "standard",
            False,
            "now",
        )
        self.assertEqual(metadata["feature_schema"], schema)
        extract = self.registry.get("extract")
        self.assertEqual(
            {port.name for port in extract.outputs},
            {"metadata", "passthrough", "console_output"},
        )

    def test_manual_inference_complete_graph_surfaces_results(self) -> None:
        training = pd.DataFrame({"x": [0.0, 1.0, 2.0], "z": [1.0, 1.0, 1.0]})
        estimator = LinearRegression().fit(training, pd.Series([1.0, 3.0, 5.0]))
        meta = self.executor.model_store.save_model(
            name="manual graph model",
            algorithm="LinearRegression",
            problem_type="regression",
            dataset_id=None,
            dataset_name="unit",
            raw_schema=[
                {"name": "x", "kind": "numeric", "dtype": "float64"},
                {"name": "z", "kind": "numeric", "dtype": "float64"},
            ],
            encoded_columns=["x", "z"],
            estimator=estimator,
            preprocessors=[],
        )

        graph = GraphModel()
        model = NodeInstance("saved", self.registry.get("saved_model_ref"), {"model_id": meta.model_id})
        extract = NodeInstance("extract", self.registry.get("extract"), {"detail_level": "standard"})
        manual = NodeInstance(
            "manual",
            self.registry.get("manual_input"),
            {"schema": "[]", "rows": json.dumps([{"x": "3", "z": "1"}, {"x": "4", "z": "1"}])},
        )
        predict = NodeInstance("predict", self.registry.get("predict"))
        results = NodeInstance("results", self.registry.get("prediction_results"))
        for node in (model, extract, manual, predict, results):
            graph.add_node(node)
        graph.add_connection(Connection("saved", "model", "extract", "input"))
        graph.add_connection(Connection("extract", "metadata", "manual", "schema"))
        graph.add_connection(Connection("manual", "test_data", "predict", "test_data"))
        graph.add_connection(Connection("saved", "model", "predict", "model"))
        graph.add_connection(Connection("predict", "predictions", "results", "predictions"))

        outcome = self.executor.run(graph)
        self.assertTrue(outcome.success, outcome.message)
        surfaced = list((outcome.all_metrics or {}).values())
        self.assertTrue(
            any(np.allclose(item.get("predictions", []), [7.0, 9.0]) for item in surfaced),
            surfaced,
        )
        self.assertEqual([item["name"] for item in json.loads(manual.properties["schema"])], ["x", "z"])

    def test_declared_model_outputs_match_executor_contracts(self) -> None:
        xgboost = self.registry.get("xgboost")
        self.assertIn("predictions", {port.name for port in xgboost.outputs})
        for optional in ("lightgbm", "catboost"):
            definition = self.registry.get(optional)
            if definition is not None:
                self.assertIn("predictions", {port.name for port in definition.outputs})
        shap = self.registry.get("shap_explainer")
        if shap is not None:
            self.assertEqual({port.name for port in shap.outputs}, {"console_output"})

    def test_node_names_use_consistent_action_and_column_vocabulary(self) -> None:
        expected = {
            "dataset": "Load Dataset",
            "missing_values": "Handle Missing Values",
            "feature_router": "Route Columns",
            "schema_converter": "Align Columns",
            "feature_scaling": "Scale Columns",
            "filter_rows": "Filter Rows",
            "select_columns": "Keep Columns",
            "drop_columns": "Remove Columns",
            "create_column": "Create Column",
            "rename_columns": "Rename Columns",
            "feature_selection": "Reduce Dimensions",
            "extract": "Extract Metadata",
            "saved_model_ref": "Load Saved Model",
            "test_dataset": "Load Evaluation Dataset",
            "data_input": "Enter Data",
            "manual_input": "Enter Inference Rows",
            "predict": "Run Inference",
            "prediction_results": "View Inference Results",
        }
        for node_type, label in expected.items():
            self.assertEqual(self.registry.get(node_type).display_name, label)

        visible_names = [
            definition.display_name
            for definitions in self.registry.list_by_category().values()
            for definition in definitions
        ]
        self.assertFalse(
            [name for name in visible_names if "feature" in name.lower() or "attribute" in name.lower()]
        )

        reduction = self._node("feature_selection", {"extraction_mode": "false"})
        self.assertEqual(reduction.get_display_name(), "Select Predictive Columns")
        reduction.properties["extraction_mode"] = "true"
        self.assertEqual(reduction.get_display_name(), "Extract Components")

        sandbox = build_sandbox_registry()
        self.assertEqual(sandbox.get("synthetic_input").display_name, "Enter Inference Rows")
        self.assertEqual(sandbox.get("saved_model_ref").display_name, "Load Saved Model")
        self.assertEqual(sandbox.get("prediction_output").display_name, "View Inference Results")

        # Display labels are not serialized. Existing graphs keep their stable
        # type_name identifiers and acquire the clearer label when loaded.
        graph = GraphModel()
        graph.add_node(NodeInstance("legacy-column-select", self.registry.get("select_columns")))
        saved = graph.to_dict()
        self.assertEqual(saved["nodes"][0]["type_name"], "select_columns")
        restored = GraphModel.from_dict(saved, self.registry)
        self.assertEqual(restored.nodes["legacy-column-select"].get_display_name(), "Keep Columns")

    def test_manual_input_dialog_uses_master_detail_editor_for_wide_schemas(self) -> None:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication, QLineEdit

        from ml_builder.ui.manual_input_dialog import ManualInputDialog

        app = QApplication.instance() or QApplication([])
        self.__class__._qt_app = app
        schema = [
            {"name": f"column_{index}", "kind": "numeric", "dtype": "float64", "options": []}
            for index in range(1, 31)
        ]
        dialog = ManualInputDialog(
            schema,
            [
                {"column_1": "1", "column_30": "30"},
                {"column_1": "2", "column_30": "60"},
            ],
        )
        self.assertFalse(hasattr(dialog, "rows_table"))
        self.assertEqual(dialog.row_list.count(), 2)
        self.assertEqual(len(dialog._field_editors), 30)  # noqa: SLF001
        self.assertEqual(dialog.field_grid.columnCount(), 2)

        dialog.row_list.setCurrentRow(0)
        editor = dialog._field_editors["column_1"]  # noqa: SLF001
        self.assertIsInstance(editor, QLineEdit)
        editor.setText("11")
        dialog.row_list.setCurrentRow(1)
        self.assertEqual(dialog.get_rows()[0]["column_1"], "11")

        QApplication.clipboard().setText("column_1\tcolumn_30\n3\t90\n4\t120")
        dialog._paste_rows()  # noqa: SLF001
        rows = dialog.get_rows()
        self.assertEqual([row["column_1"] for row in rows[-2:]], ["3", "4"])
        self.assertEqual([row["column_30"] for row in rows[-2:]], ["90", "120"])

    def test_enter_data_node_uses_compact_editor_with_live_validation(self) -> None:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication, QDialogButtonBox

        from ml_builder.ui.data_input_dialog import DataInputDialog
        from ml_builder.ui.node_editor import NodeDropdownButton, NodeItem

        app = QApplication.instance() or QApplication([])
        self.__class__._qt_app = app
        node = self._node(
            "data_input",
            {"format": "json", "content": '[{"x": 1}, {"x": 2}]'},
        )
        item = NodeItem(node)
        self.assertIn("_data_input_controls", item._inline_editors)  # noqa: SLF001
        self.assertEqual(set(item.output_ports), {"data", "dataframe"})
        controls = item._inline_editors["_data_input_controls"].widget()  # noqa: SLF001
        format_selectors = controls.findChildren(NodeDropdownButton)
        self.assertEqual(len(format_selectors), 1)
        self.assertEqual(format_selectors[0].accessibleName(), "Input Format")
        self.assertEqual(format_selectors[0].count(), 2)
        self.assertEqual(
            [data for _label, data in format_selectors[0]._items],  # noqa: SLF001
            ["json", "python"],
        )

        dialog = DataInputDialog("json", "[]")
        save = dialog.buttons.button(QDialogButtonBox.Save)
        self.assertTrue(save.isEnabled())
        self.assertGreater(dialog.editor.line_number_area_width(), 0)
        self.assertIsNotNone(dialog.editor.highlighter)
        self.assertEqual(dialog.position_label.text(), "Ln 1, Col 1")
        dialog.editor.setPlainText("{")
        app.processEvents()
        self.assertFalse(save.isEnabled())
        self.assertIn("line 1", dialog.status_label.text())

    def test_node_palette_prioritizes_readable_names(self) -> None:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication

        from ml_builder.ui.widgets import _NodeItem

        app = QApplication.instance() or QApplication([])
        self.__class__._qt_app = app
        definition = self.registry.get("manual_input")
        item = _NodeItem(definition, "#4ec9b0")

        self.assertEqual(item.height(), 36)
        self.assertEqual(item.accessibleName(), "Enter Inference Rows")
        self.assertFalse(hasattr(item, "_signature"))
        self.assertNotIn("→", item.toolTip())

    def test_canvas_grid_paints_through_the_active_view(self) -> None:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QRectF
        from PySide6.QtGui import QColor, QImage, QPainter
        from PySide6.QtWidgets import QApplication

        from ml_builder.core.config_manager import (
            get_global_config_manager,
            set_global_config_manager,
        )
        from ml_builder.ui.node_editor import NodeGraphScene, NodeGraphView
        from ml_builder.ui.styles import Colors

        class Preferences:
            show_grid = True

            def get_canvas_show_grid(self):
                return self.show_grid

            def get_canvas_snap_to_grid(self):
                return False

            def get_canvas_antialiasing(self):
                return True

            def get_canvas_navigator_enabled(self):
                return False

            def get_canvas_navigator_persistent(self):
                return False

            def get_canvas_navigator_width(self):
                return 220

            def get_canvas_navigator_hide_delay(self):
                return 3

        app = QApplication.instance() or QApplication([])
        self.__class__._qt_app = app
        previous = get_global_config_manager()
        preferences = Preferences()
        set_global_config_manager(preferences)
        try:
            scene = NodeGraphScene(self.registry)
            view = NodeGraphView(scene)

            image = QImage(120, 120, QImage.Format_ARGB32)
            painter = QPainter(image)
            view.drawBackground(painter, QRectF(0, 0, 120, 120))
            painter.end()
            self.assertNotEqual(
                image.pixelColor(20, 10).name(), QColor(Colors.BACKGROUND_PRIMARY).name()
            )
            self.assertEqual(len(scene._grid_tile_cache), 1)  # noqa: SLF001
            first_tile_key = next(  # noqa: SLF001
                iter(scene._grid_tile_cache.values())
            ).cacheKey()

            painter = QPainter(image)
            view.drawBackground(painter, QRectF(0, 0, 120, 120))
            painter.end()
            self.assertEqual(len(scene._grid_tile_cache), 1)  # noqa: SLF001
            self.assertEqual(
                next(iter(scene._grid_tile_cache.values())).cacheKey(),  # noqa: SLF001
                first_tile_key,
            )

            preferences.show_grid = False
            painter = QPainter(image)
            view.drawBackground(painter, QRectF(0, 0, 120, 120))
            painter.end()
            self.assertEqual(
                image.pixelColor(20, 10).name(), QColor(Colors.BACKGROUND_PRIMARY).name()
            )
        finally:
            set_global_config_manager(previous)

    def test_canvas_has_fixed_bounds_and_keeps_nodes_inside(self) -> None:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QPointF, QRectF
        from PySide6.QtWidgets import QApplication

        from ml_builder.ui.node_editor import NodeGraphScene

        app = QApplication.instance() or QApplication([])
        self.__class__._qt_app = app
        scene = NodeGraphScene(self.registry)
        expected = QRectF(-12000, -8000, 24000, 16000)
        self.assertEqual(scene.sceneRect(), expected)

        node = scene.create_node(
            self.registry.get("manual_input"), QPointF(1_000_000, -1_000_000)
        )
        item = scene._node_items[node.node_id]  # noqa: SLF001
        local_bounds = item.boundingRect().united(item.childrenBoundingRect())
        self.assertTrue(expected.contains(item.mapRectToScene(local_bounds)))
        self.assertEqual(scene.sceneRect(), expected)

        item.setPos(QPointF(-1_000_000, 1_000_000))
        self.assertTrue(expected.contains(item.mapRectToScene(local_bounds)))
        self.assertEqual(scene.sceneRect(), expected)

    def test_canvas_navigator_preferences_and_fade_contract(self) -> None:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QAbstractAnimation
        from PySide6.QtWidgets import QApplication, QGraphicsView

        from ml_builder.core.config_manager import (
            get_global_config_manager,
            set_global_config_manager,
        )
        from ml_builder.ui.node_editor import NodeGraphScene, NodeGraphView

        class Preferences:
            persistent = False

            def get_canvas_show_grid(self):
                return True

            def get_canvas_snap_to_grid(self):
                return False

            def get_canvas_antialiasing(self):
                return True

            def get_canvas_navigator_enabled(self):
                return True

            def get_canvas_navigator_persistent(self):
                return self.persistent

            def get_canvas_navigator_width(self):
                return 260

            def get_canvas_navigator_hide_delay(self):
                return 1

        app = QApplication.instance() or QApplication([])
        self.__class__._qt_app = app
        previous = get_global_config_manager()
        preferences = Preferences()
        set_global_config_manager(preferences)
        try:
            view = NodeGraphView(NodeGraphScene(self.registry))
            navigator = view._navigator  # noqa: SLF001
            self.assertEqual((navigator.width(), navigator.height()), (260, 161))

            navigator.reveal()
            self.assertFalse(navigator.isHidden())
            self.assertTrue(navigator._idle_timer.isActive())  # noqa: SLF001
            navigator._idle_timer.stop()  # noqa: SLF001
            navigator._start_fade()  # noqa: SLF001
            self.assertEqual(
                navigator._fade.state(),  # noqa: SLF001
                QAbstractAnimation.State.Running,
            )

            preferences.persistent = True
            navigator.refresh_preferences()
            self.assertFalse(navigator.isHidden())
            self.assertFalse(navigator._idle_timer.isActive())  # noqa: SLF001

            view.resize(1200, 800)
            view.show()
            app.processEvents()
            view._position_overlays()  # noqa: SLF001
            anchored_position = navigator.pos()
            self.assertIs(navigator.parentWidget(), view)
            self.assertEqual(
                anchored_position.x(), view.width() - navigator.width() - 18
            )
            self.assertEqual(
                anchored_position.y(), view.height() - navigator.height() - 18
            )
            self.assertEqual(
                view.viewportUpdateMode(),
                QGraphicsView.ViewportUpdateMode.MinimalViewportUpdate,
            )

            view.centerOn(1500, -900)
            app.processEvents()
            self.assertEqual(navigator.pos(), anchored_position)
        finally:
            set_global_config_manager(previous)

    def test_connection_path_invalidates_old_and_new_regions(self) -> None:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QPointF, QRectF
        from PySide6.QtWidgets import QApplication

        from ml_builder.ui.node_editor import NodeGraphScene

        class TrackingScene(NodeGraphScene):
            def __init__(self, registry):
                self.updated_rects = []
                super().__init__(registry)

            def update(self, *args):
                if args and isinstance(args[0], QRectF):
                    self.updated_rects.append(QRectF(args[0]))
                return super().update(*args)

        app = QApplication.instance() or QApplication([])
        self.__class__._qt_app = app
        scene = TrackingScene(self.registry)
        rows = scene.create_node(self.registry.get("manual_input"), QPointF(0, 0))
        predict = scene.create_node(self.registry.get("predict"), QPointF(520, 0))
        scene.connect_nodes(rows.node_id, "test_data", predict.node_id, "test_data")
        connection = next(iter(scene._connection_items.values()))  # noqa: SLF001

        scene.updated_rects.clear()
        scene._node_items[predict.node_id].setPos(QPointF(720, 140))  # noqa: SLF001
        connection.update_path()

        self.assertGreaterEqual(len(scene.updated_rects), 2)
        self.assertTrue(all(not rect.isEmpty() for rect in scene.updated_rects[-2:]))

    def test_moving_node_invalidates_embedded_widget_subtree(self) -> None:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QPointF, QRectF
        from PySide6.QtWidgets import QApplication, QGraphicsItem

        from ml_builder.ui.node_editor import NodeGraphScene

        class TrackingScene(NodeGraphScene):
            def __init__(self, registry):
                self.invalidated_rects = []
                super().__init__(registry)

            def invalidate(self, *args):
                if args and isinstance(args[0], QRectF):
                    self.invalidated_rects.append(QRectF(args[0]))
                return super().invalidate(*args)

        app = QApplication.instance() or QApplication([])
        self.__class__._qt_app = app
        scene = TrackingScene(self.registry)
        node = scene.create_node(self.registry.get("manual_input"), QPointF(0, 0))
        item = scene._node_items[node.node_id]  # noqa: SLF001
        old_bounds = item._visual_scene_bounds()  # noqa: SLF001

        scene.invalidated_rects.clear()
        item.setPos(QPointF(360, 220))
        new_bounds = old_bounds.translated(360, 220)

        self.assertGreaterEqual(len(scene.invalidated_rects), 2)
        self.assertTrue(any(rect.contains(old_bounds) for rect in scene.invalidated_rects))
        self.assertTrue(any(rect.contains(new_bounds) for rect in scene.invalidated_rects))
        self.assertEqual(item.cacheMode(), QGraphicsItem.CacheMode.NoCache)

    def test_cursor_hover_repaints_control_without_touching_node_margin(self) -> None:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QEvent, QPointF
        from PySide6.QtWidgets import (
            QApplication,
            QGraphicsSceneHoverEvent,
            QGraphicsView,
        )

        from ml_builder.ui.node_editor import NodeGraphScene, NodeGraphView

        app = QApplication.instance() or QApplication([])
        self.__class__._qt_app = app
        scene = NodeGraphScene(self.registry)
        view = NodeGraphView(scene)
        node = scene.create_node(
            self.registry.get("train_test_split"),
            QPointF(0, 0),
            {"test_size": "0.2", "random_state": "42"},
        )
        item = scene._node_items[node.node_id]  # noqa: SLF001
        view.resize(900, 620)
        view.show()
        view.centerOn(0, 0)
        app.processEvents()

        self.assertTrue(item._painted_editors)  # noqa: SLF001
        control = item._painted_editors[0]  # noqa: SLF001
        self.assertFalse(control._ctrl_rect.isEmpty())  # noqa: SLF001

        original_position = QPointF(item.pos())
        border_center = QPointF(0, -item.height / 2 + 1)
        border_event = QGraphicsSceneHoverEvent(QEvent.GraphicsSceneHoverEnter)
        border_event.setPos(border_center)
        border_event.setScenePos(item.mapToScene(border_center))
        item.hoverEnterEvent(border_event)
        self.assertEqual(
            view.viewportUpdateMode(),
            QGraphicsView.ViewportUpdateMode.FullViewportUpdate,
        )
        app.processEvents()
        self.assertEqual(
            view.viewportUpdateMode(),
            QGraphicsView.ViewportUpdateMode.MinimalViewportUpdate,
        )

        control_center = control._ctrl_rect.center()  # noqa: SLF001
        hover_event = QGraphicsSceneHoverEvent(QEvent.GraphicsSceneHoverMove)
        hover_event.setPos(control_center)
        hover_event.setScenePos(item.mapToScene(control_center))
        item.hoverMoveEvent(hover_event)
        self.assertTrue(view._hover_full_frame_pending)  # noqa: SLF001
        self.assertEqual(
            view.viewportUpdateMode(),
            QGraphicsView.ViewportUpdateMode.FullViewportUpdate,
        )
        app.processEvents()

        self.assertTrue(control._hovered)  # noqa: SLF001
        self.assertEqual(item.pos(), original_position)
        self.assertFalse(view._hover_full_frame_pending)  # noqa: SLF001
        self.assertEqual(
            view.viewportUpdateMode(),
            QGraphicsView.ViewportUpdateMode.MinimalViewportUpdate,
        )

        dirty = item._update_painted_editor_hover(None)  # noqa: SLF001
        self.assertEqual(
            view.viewportUpdateMode(),
            QGraphicsView.ViewportUpdateMode.FullViewportUpdate,
        )
        app.processEvents()
        repaint_rect = dirty.adjusted(-2, -2, 2, 2)
        outer_rect = item.boundingRect()

        self.assertFalse(dirty.isEmpty())
        self.assertGreater(repaint_rect.left(), outer_rect.left())
        self.assertGreater(repaint_rect.top(), outer_rect.top())
        self.assertLess(repaint_rect.right(), outer_rect.right())
        self.assertLess(repaint_rect.bottom(), outer_rect.bottom())
        self.assertEqual(
            view.viewportUpdateMode(),
            QGraphicsView.ViewportUpdateMode.MinimalViewportUpdate,
        )
        self.assertFalse(control._hovered)  # noqa: SLF001

        leave_event = QGraphicsSceneHoverEvent(QEvent.GraphicsSceneHoverLeave)
        leave_event.setPos(border_center)
        leave_event.setScenePos(item.mapToScene(border_center))
        item.hoverLeaveEvent(leave_event)
        self.assertEqual(
            view.viewportUpdateMode(),
            QGraphicsView.ViewportUpdateMode.FullViewportUpdate,
        )
        app.processEvents()
        self.assertEqual(
            view.viewportUpdateMode(),
            QGraphicsView.ViewportUpdateMode.MinimalViewportUpdate,
        )

    def test_port_and_connection_hover_use_one_complete_frame(self) -> None:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QEvent, QPointF
        from PySide6.QtWidgets import (
            QApplication,
            QGraphicsSceneHoverEvent,
            QGraphicsView,
        )

        from ml_builder.ui.node_editor import NodeGraphScene, NodeGraphView

        app = QApplication.instance() or QApplication([])
        self.__class__._qt_app = app
        scene = NodeGraphScene(self.registry)
        view = NodeGraphView(scene)
        source = scene.create_node(
            self.registry.get("train_test_split"), QPointF(-220, 0)
        )
        target = scene.create_node(self.registry.get("predict"), QPointF(260, 0))
        scene.connect_nodes(source.node_id, "test", target.node_id, "test_data")
        source_item = scene._node_items[source.node_id]  # noqa: SLF001
        port = source_item.output_ports["test"]
        connection = next(iter(scene._connection_items.values()))  # noqa: SLF001
        view.resize(900, 620)
        view.show()
        view.centerOn(0, 0)
        app.processEvents()

        port_event = QGraphicsSceneHoverEvent(QEvent.GraphicsSceneHoverEnter)
        port.hoverEnterEvent(port_event)
        self.assertEqual(
            view.viewportUpdateMode(),
            QGraphicsView.ViewportUpdateMode.FullViewportUpdate,
        )
        app.processEvents()
        self.assertEqual(
            view.viewportUpdateMode(),
            QGraphicsView.ViewportUpdateMode.MinimalViewportUpdate,
        )

        connection_event = QGraphicsSceneHoverEvent(QEvent.GraphicsSceneHoverEnter)
        connection.hoverEnterEvent(connection_event)
        self.assertEqual(
            view.viewportUpdateMode(),
            QGraphicsView.ViewportUpdateMode.FullViewportUpdate,
        )
        app.processEvents()
        self.assertEqual(
            view.viewportUpdateMode(),
            QGraphicsView.ViewportUpdateMode.MinimalViewportUpdate,
        )

    def test_live_connection_drag_keeps_complete_frames_until_cleanup(self) -> None:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QPointF
        from PySide6.QtWidgets import QApplication, QGraphicsView

        from ml_builder.ui.node_editor import NodeGraphScene, NodeGraphView

        app = QApplication.instance() or QApplication([])
        self.__class__._qt_app = app
        scene = NodeGraphScene(self.registry)
        view = NodeGraphView(scene)
        source = scene.create_node(
            self.registry.get("train_test_split"), QPointF(-240, 0)
        )
        source_item = scene._node_items[source.node_id]  # noqa: SLF001
        port = source_item.output_ports["test"]
        view.resize(900, 620)
        view.show()
        view.centerOn(0, 0)
        app.processEvents()

        scene.handle_port_pressed(port)
        self.assertIsNotNone(scene._drag_connection)  # noqa: SLF001
        self.assertEqual(view._interactive_connection_drag_depth, 1)  # noqa: SLF001
        self.assertEqual(
            view.viewportUpdateMode(),
            QGraphicsView.ViewportUpdateMode.FullViewportUpdate,
        )

        drag_connection = scene._drag_connection  # noqa: SLF001
        for index in range(60):
            drag_connection.set_target_pos(
                QPointF(120 + index * 5, -180 + index * 4)
            )
            app.processEvents()
            self.assertEqual(
                view.viewportUpdateMode(),
                QGraphicsView.ViewportUpdateMode.FullViewportUpdate,
            )

        scene._clear_drag_connection()  # noqa: SLF001
        app.processEvents()
        self.assertIsNone(scene._drag_connection)  # noqa: SLF001
        self.assertEqual(view._interactive_connection_drag_depth, 0)  # noqa: SLF001
        self.assertEqual(
            view.viewportUpdateMode(),
            QGraphicsView.ViewportUpdateMode.MinimalViewportUpdate,
        )

    def test_box_selection_gestures_keep_complete_frames_until_release(self) -> None:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QPoint, QPointF, Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QApplication, QGraphicsView

        from ml_builder.ui.node_editor import NodeGraphScene, NodeGraphView

        app = QApplication.instance() or QApplication([])
        self.__class__._qt_app = app
        scene = NodeGraphScene(self.registry)
        view = NodeGraphView(scene)
        scene.create_node(self.registry.get("manual_input"), QPointF(0, 0))
        view.resize(900, 620)
        view.show()
        view.centerOn(0, 0)
        app.processEvents()

        start = QPoint(70, 70)
        end = QPoint(760, 520)
        QTest.mousePress(view.viewport(), Qt.LeftButton, Qt.NoModifier, start)
        self.assertEqual(view._interactive_pointer_gesture_depth, 1)  # noqa: SLF001
        for step in range(1, 35):
            point = start + (end - start) * step / 34
            QTest.mouseMove(view.viewport(), point, 1)
            app.processEvents()
            self.assertEqual(
                view.viewportUpdateMode(),
                QGraphicsView.ViewportUpdateMode.FullViewportUpdate,
            )
        QTest.mouseRelease(view.viewport(), Qt.LeftButton, Qt.NoModifier, end)
        app.processEvents()
        self.assertEqual(view._interactive_pointer_gesture_depth, 0)  # noqa: SLF001
        self.assertEqual(
            view.viewportUpdateMode(),
            QGraphicsView.ViewportUpdateMode.MinimalViewportUpdate,
        )

        # The production gesture opens a context menu after selecting nodes;
        # suppress only that blocking popup in the headless regression.
        scene.show_box_selection_menu = lambda *_args, **_kwargs: None
        QTest.mousePress(view.viewport(), Qt.RightButton, Qt.NoModifier, start)
        self.assertTrue(view._right_click_drag_active)  # noqa: SLF001
        self.assertEqual(view._interactive_pointer_gesture_depth, 1)  # noqa: SLF001
        for step in range(1, 35):
            point = start + (end - start) * step / 34
            QTest.mouseMove(view.viewport(), point, 1)
            app.processEvents()
            self.assertEqual(
                view.viewportUpdateMode(),
                QGraphicsView.ViewportUpdateMode.FullViewportUpdate,
            )
        QTest.mouseRelease(view.viewport(), Qt.RightButton, Qt.NoModifier, end)
        app.processEvents()
        self.assertFalse(view._right_click_drag_active)  # noqa: SLF001
        self.assertEqual(view._interactive_pointer_gesture_depth, 0)  # noqa: SLF001
        self.assertEqual(
            view.viewportUpdateMode(),
            QGraphicsView.ViewportUpdateMode.MinimalViewportUpdate,
        )

    def test_live_node_drag_uses_complete_frames_then_restores_partial_updates(self) -> None:
        import os

        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QPoint, QPointF, Qt
        from PySide6.QtTest import QTest
        from PySide6.QtWidgets import QApplication, QGraphicsView

        from ml_builder.ui.node_editor import NodeGraphScene, NodeGraphView

        app = QApplication.instance() or QApplication([])
        self.__class__._qt_app = app
        scene = NodeGraphScene(self.registry)
        view = NodeGraphView(scene)
        node = scene.create_node(self.registry.get("manual_input"), QPointF(0, 0))
        item = scene._node_items[node.node_id]  # noqa: SLF001
        view.resize(900, 620)
        view.show()
        view.centerOn(0, 0)
        app.processEvents()

        header = view.mapFromScene(
            item.scenePos() + QPointF(0, -item.height / 2 + 18)
        )
        moved = header + QPoint(140, 90)
        QTest.mousePress(view.viewport(), Qt.LeftButton, Qt.NoModifier, header)
        QTest.mouseMove(view.viewport(), moved, 5)
        app.processEvents()

        self.assertTrue(item._node_drag_repaint_active)  # noqa: SLF001
        self.assertEqual(
            view.viewportUpdateMode(),
            QGraphicsView.ViewportUpdateMode.FullViewportUpdate,
        )

        QTest.mouseRelease(view.viewport(), Qt.LeftButton, Qt.NoModifier, moved)
        app.processEvents()
        self.assertFalse(item._node_drag_repaint_active)  # noqa: SLF001
        self.assertEqual(
            view.viewportUpdateMode(),
            QGraphicsView.ViewportUpdateMode.MinimalViewportUpdate,
        )

if __name__ == "__main__":
    unittest.main(verbosity=2)
