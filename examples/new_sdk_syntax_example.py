"""
Example: New Function-Based SDK Syntax

This demonstrates the new professional function-based syntax for defining custom nodes.
No more comment annotations - use real Python functions and classes!
"""

# ============================================================================
# STYLE 1: Class-Based (Recommended)
# ============================================================================

from ml_builder.core.node_sdk import Node, Input, Output, Slider, Checkbox, Dropdown

class KMeansClustering(Node):
    """K-Means Clustering Node - Class-based definition."""
    
    __node_name__ = "K-Means Clustering"
    __category__ = "Machine Learning"
    
    # Inputs
    train = Input(type="dataframe", required=True)
    test = Input(type="dataframe", required=False)
    
    # Parameters (UI Controls)
    n_clusters = Slider(min=2, max=20, step=1, default=3, label="Number of Clusters")
    normalize = Checkbox(default=True, label="Normalize Features")
    algorithm = Dropdown(
        options=["auto", "full", "elkan"],
        default="auto",
        label="Algorithm"
    )
    
    # Outputs
    model = Output(type="model")
    predictions = Output(type="any")
    
    def run(self, train, test=None, n_clusters=3, normalize=True, algorithm="auto"):
        """Execute K-Means clustering."""
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import StandardScaler
        import pandas as pd
        
        # Normalize if requested
        if normalize:
            scaler = StandardScaler()
            train_scaled = scaler.fit_transform(train)
            if test is not None:
                test_scaled = scaler.transform(test)
        else:
            train_scaled = train
            test_scaled = test
        
        # Train model
        model = KMeans(n_clusters=n_clusters, algorithm=algorithm, random_state=42)
        model.fit(train_scaled)
        
        # Make predictions
        train_pred = model.predict(train_scaled)
        test_pred = model.predict(test_scaled) if test_scaled is not None else None
        
        return {
            "model": model,
            "predictions": test_pred if test_pred is not None else train_pred
        }


# ============================================================================
# STYLE 2: Function-Based (Alternative)
# ============================================================================

from ml_builder.core.node_sdk import node

@node(name="Data Normalizer", category="Data Preprocessing")
def normalize_data(
    data: Input(type="dataframe"),
    method: Dropdown(
        options=["standard", "minmax", "robust"],
        default="standard",
        label="Normalization Method"
    ) = "standard"
) -> Output(type="dataframe"):
    """Normalize data using specified method."""
    from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
    import pandas as pd
    
    if method == "standard":
        scaler = StandardScaler()
    elif method == "minmax":
        scaler = MinMaxScaler()
    elif method == "robust":
        scaler = RobustScaler()
    else:
        scaler = StandardScaler()
    
    scaled_data = scaler.fit_transform(data)
    return pd.DataFrame(scaled_data, columns=data.columns, index=data.index)


# ============================================================================
# COMPARISON: Old Comment-Based Syntax (Legacy, Still Supported)
# ============================================================================

# OLD WAY (still works, but not recommended):
# # @node_name: Simple Feature Selector
# # @category: Feature Engineering
# # @input: data dataframe true
# # @output: selected_data dataframe
# # @param: n_features slider|1|50|1|10|Number of Features
# 
# from sklearn.feature_selection import SelectKBest, f_classif
# 
# selector = SelectKBest(f_classif, k=n_features)
# selected_data = selector.fit_transform(data, target)
# result = selected_data

# NEW WAY (recommended):
class FeatureSelector(Node):
    __node_name__ = "Simple Feature Selector"
    __category__ = "Feature Engineering"
    
    data = Input(type="dataframe", required=True)
    target = Input(type="any", required=True)
    n_features = Slider(min=1, max=50, step=1, default=10, label="Number of Features")
    
    selected_data = Output(type="dataframe")
    
    def run(self, data, target, n_features=10):
        from sklearn.feature_selection import SelectKBest, f_classif
        
        selector = SelectKBest(f_classif, k=n_features)
        selected_data = selector.fit_transform(data, target)
        return selected_data

