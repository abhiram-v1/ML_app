from ml_app import node, Slider, Toggle, Dropdown, FeatureSelect, SpinBox

@node(
    name="XGBoost Multi-Target",
    category="Machine Learning",
    description="XGBoost supporting single or multiple target columns with auto label-encoding for string classes.",
    color="#e77c27",
    outputs=[
        {"name": "df",     "type": "dataframe"},
        {"name": "model",  "type": "model"},
        {"name": "result", "type": "any"},
    ],
)
def xgboost_multi_target(
    df,
    target_columns:  FeatureSelect(multi=True,  label="Target Column(s)"),
    problem_type:    Dropdown(options=["classification", "regression"], default="classification", label="Problem Type"),
    n_estimators:    Slider(min=10, max=1000, step=10, default=100, decimals=0, label="Estimators"),
    max_depth:       Slider(min=1, max=20,   step=1,  default=6,   decimals=0, label="Max Depth"),
    learning_rate:   Slider(min=0.01, max=1.0, step=0.01, default=0.1, decimals=2, label="Learning Rate"),
    random_state:    SpinBox(min=0, max=9999, default=42, label="Random State"),
    use_gpu:         Toggle(default=False, label="Use GPU (cuda)"),
):
    import pandas as pd
    import numpy as np
    from sklearn.preprocessing import LabelEncoder
    from sklearn.multioutput import MultiOutputClassifier, MultiOutputRegressor
    import xgboost as xgb

    # ── parse target columns ───────────────────────────────────────────────────
    if isinstance(target_columns, str):
        cols = [c.strip() for c in target_columns.split(",") if c.strip()]
    else:
        cols = list(target_columns) if target_columns else []

    if not cols:
        raise ValueError("No target column(s) selected. Use the 'Target Column(s)' selector on the node.")

    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Target column(s) not found in DataFrame: {missing}")

    # ── split X / y ───────────────────────────────────────────────────────────
    X = df.drop(columns=cols).select_dtypes(include="number")
    y_raw = df[cols]

    # ── label-encode string targets (classification only) ────────────────────
    encoders = {}
    y = y_raw.copy()
    if problem_type == "classification":
        for col in cols:
            if y[col].dtype == object or str(y[col].dtype) == "category":
                le = LabelEncoder()
                y[col] = le.fit_transform(y[col].astype(str))
                encoders[col] = le

    # ── build base XGBoost model ──────────────────────────────────────────────
    device = "cuda" if use_gpu else "cpu"
    xgb_params = dict(
        n_estimators=int(n_estimators),
        max_depth=int(max_depth),
        learning_rate=float(learning_rate),
        random_state=int(random_state),
        device=device,
        verbosity=0,
    )

    is_multi = len(cols) > 1

    if problem_type == "classification":
        base_model = xgb.XGBClassifier(**xgb_params, eval_metric="mlogloss", use_label_encoder=False)
        model = MultiOutputClassifier(base_model) if is_multi else base_model
    else:
        base_model = xgb.XGBRegressor(**xgb_params)
        model = MultiOutputRegressor(base_model) if is_multi else base_model

    # ── fit ───────────────────────────────────────────────────────────────────
    y_fit = y if is_multi else y.iloc[:, 0]
    model.fit(X, y_fit)

    # ── predict & decode ──────────────────────────────────────────────────────
    preds_raw = model.predict(X)

    if is_multi:
        pred_df = pd.DataFrame(preds_raw, columns=[f"pred_{c}" for c in cols], index=df.index)
        if problem_type == "classification" and encoders:
            for i, col in enumerate(cols):
                if col in encoders:
                    pred_df[f"pred_{col}"] = encoders[col].inverse_transform(pred_df[f"pred_{col}"].astype(int))
        out_df = df.copy()
        for pred_col in pred_df.columns:
            out_df[pred_col] = pred_df[pred_col]
    else:
        out_df = df.copy()
        col = cols[0]
        preds = preds_raw
        if problem_type == "classification" and col in encoders:
            preds = encoders[col].inverse_transform(preds.astype(int))
        out_df[f"pred_{col}"] = preds

    # ── build result summary ──────────────────────────────────────────────────
    result = {
        "targets":      cols,
        "problem_type": problem_type,
        "n_samples":    len(X),
        "n_features":   X.shape[1],
        "multi_target": is_multi,
        "label_encoders": {k: list(v.classes_) for k, v in encoders.items()},
    }

    return {"df": out_df, "model": model, "result": result}
