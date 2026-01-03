"""
K-Means Clustering Custom Node Example

This is a complete example of a custom node implementation using the Node SDK.
It demonstrates:
- Multiple inputs (required and optional)
- Multiple outputs
- Various control types (Slider, Checkbox, Dropdown)
- Input validation
- Error handling
- Data processing logic

To use this node:
1. Import it in your application
2. Register it: register_sdk_node(registry, KMeansClusteringNode)
3. It will appear in the "Machine Learning" category
"""

from ml_builder.core.node_sdk import Node, Input, Output, Slider, Checkbox, Dropdown
from typing import Dict, Any, Optional, List
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import numpy as np


class KMeansClusteringNode(Node):
    """
    K-Means Clustering Node
    
    Performs K-means clustering on numeric columns of a DataFrame.
    
    This node:
    - Takes a DataFrame as input
    - Optionally accepts a list of feature columns to use
    - Allows configuration of clustering parameters
    - Outputs the DataFrame with cluster labels, cluster centers, and statistics
    
    Example Usage:
        1. Connect a DataFrame to the 'dataframe' input
        2. (Optional) Connect a list of column names to 'feature_columns'
        3. Adjust parameters:
           - Number of Clusters: 2-20
           - Max Iterations: 100-1000
           - Algorithm: auto/full/elkan
           - Normalize Features: checkbox
        4. Connect outputs to other nodes
    """
    
    __node_name__ = "K-Means Clustering"
    __category__ = "Machine Learning"
    
    # ========== INPUTS ==========
    # Main dataframe input - required
    dataframe = Input(type="dataframe", required=True)
    
    # Optional: Feature columns to use (if None, uses all numeric columns)
    feature_columns = Input(type="list", required=False)
    
    # ========== OUTPUTS ==========
    # DataFrame with cluster labels added (if add_labels=True)
    clustered_dataframe = Output(type="dataframe")
    
    # Cluster centers as a DataFrame
    cluster_centers = Output(type="dataframe")
    
    # Cluster statistics as a dictionary
    cluster_stats = Output(type="dict")
    
    # ========== CONTROLS (Parameters) ==========
    # Number of clusters to create
    n_clusters = Slider(
        min=2,
        max=20,
        step=1,
        default=3,
        label="Number of Clusters"
    )
    
    # Maximum number of iterations
    max_iter = Slider(
        min=100,
        max=1000,
        step=50,
        default=300,
        label="Max Iterations"
    )
    
    # Random state for reproducibility
    random_state = Slider(
        min=0,
        max=9999,
        step=1,
        default=42,
        label="Random State"
    )
    
    # Number of initialization runs (K-means runs multiple times and picks best)
    n_init = Slider(
        min=1,
        max=20,
        step=1,
        default=10,
        label="N Initializations"
    )
    
    # Tolerance for convergence
    tolerance = Slider(
        min=0.0001,
        max=0.1,
        step=0.0001,
        default=0.0001,
        label="Tolerance"
    )
    
    # Algorithm selection
    algorithm = Dropdown(
        options=["auto", "full", "elkan"],
        default="auto",
        label="Algorithm"
    )
    
    # Whether to normalize features before clustering
    normalize_features = Checkbox(
        default=True,
        label="Normalize Features"
    )
    
    # Whether to add cluster labels to the output DataFrame
    add_labels = Checkbox(
        default=True,
        label="Add Cluster Labels"
    )
    
    def run(
        self,
        dataframe: pd.DataFrame,
        feature_columns: Optional[List[str]] = None,
        n_clusters: int = 3,
        max_iter: int = 300,
        random_state: int = 42,
        n_init: int = 10,
        tolerance: float = 0.0001,
        algorithm: str = "auto",
        normalize_features: bool = True,
        add_labels: bool = True,
    ) -> Dict[str, Any]:
        """
        Execute K-means clustering on the input DataFrame.
        
        Args:
            dataframe: Input DataFrame to cluster
            feature_columns: Optional list of column names to use as features.
                           If None, uses all numeric columns.
            n_clusters: Number of clusters to create (2-20)
            max_iter: Maximum number of iterations (100-1000)
            random_state: Random seed for reproducibility (0-9999)
            n_init: Number of initialization runs (1-20)
            tolerance: Convergence tolerance (0.0001-0.1)
            algorithm: Clustering algorithm ("auto", "full", or "elkan")
            normalize_features: Whether to normalize features before clustering
            add_labels: Whether to add cluster labels to output DataFrame
            
        Returns:
            Dictionary containing:
            - clustered_dataframe: DataFrame with cluster labels (if add_labels=True)
            - cluster_centers: DataFrame of cluster center coordinates
            - cluster_stats: Dictionary with clustering statistics
            
        Raises:
            ValueError: If input validation fails
        """
        
        # ========== INPUT VALIDATION ==========
        if dataframe is None:
            raise ValueError("Input dataframe cannot be None")
        
        if dataframe.empty:
            raise ValueError("Input dataframe is empty")
        
        # Select feature columns
        if feature_columns is None:
            # Use all numeric columns
            numeric_cols = dataframe.select_dtypes(include=[np.number]).columns.tolist()
            if len(numeric_cols) == 0:
                raise ValueError(
                    "No numeric columns found in dataframe. "
                    "Please provide feature_columns or ensure dataframe has numeric columns."
                )
            feature_columns = numeric_cols
        else:
            # Validate specified columns exist
            missing_cols = set(feature_columns) - set(dataframe.columns)
            if missing_cols:
                raise ValueError(
                    f"Columns not found in dataframe: {missing_cols}. "
                    f"Available columns: {list(dataframe.columns)}"
                )
        
        # Validate number of clusters
        if n_clusters < 2:
            raise ValueError("Number of clusters must be at least 2")
        
        if n_clusters > len(dataframe):
            raise ValueError(
                f"Number of clusters ({n_clusters}) cannot exceed "
                f"number of samples ({len(dataframe)})"
            )
        
        # ========== FEATURE EXTRACTION ==========
        # Extract features from selected columns
        X = dataframe[feature_columns].values
        
        # Handle missing values
        if pd.isna(X).any():
            # Fill missing values with column mean
            X_df = pd.DataFrame(X, columns=feature_columns)
            X = X_df.fillna(X_df.mean()).values
        
        # ========== FEATURE NORMALIZATION ==========
        scaler = None
        if normalize_features:
            scaler = StandardScaler()
            X = scaler.fit_transform(X)
        
        # ========== K-MEANS CLUSTERING ==========
        # Perform K-means clustering
        kmeans = KMeans(
            n_clusters=n_clusters,
            max_iter=max_iter,
            random_state=random_state,
            n_init=n_init,
            tol=tolerance,
            algorithm=algorithm,
        )
        
        # Fit and predict cluster labels
        cluster_labels = kmeans.fit_predict(X)
        
        # ========== PREPARE OUTPUTS ==========
        # Create output DataFrame
        result_df = dataframe.copy()
        
        # Add cluster labels if requested
        if add_labels:
            result_df['cluster'] = cluster_labels
        
        # Create cluster centers DataFrame
        centers = kmeans.cluster_centers_.copy()
        
        # Inverse transform centers if features were normalized
        if scaler is not None:
            centers = scaler.inverse_transform(centers)
        
        # Create DataFrame with cluster centers
        centers_df = pd.DataFrame(
            centers,
            columns=feature_columns,
            index=[f"Cluster {i}" for i in range(n_clusters)]
        )
        
        # ========== CALCULATE STATISTICS ==========
        # Calculate cluster sizes
        cluster_sizes = {
            f"Cluster {i}": int(np.sum(cluster_labels == i))
            for i in range(n_clusters)
        }
        
        # Prepare statistics dictionary
        cluster_stats = {
            "n_clusters": n_clusters,
            "n_samples": len(dataframe),
            "n_features": len(feature_columns),
            "inertia": float(kmeans.inertia_),
            "n_iter": int(kmeans.n_iter_),
            "cluster_sizes": cluster_sizes,
            "feature_columns": feature_columns,
            "algorithm": algorithm,
            "normalized": normalize_features,
        }
        
        # ========== RETURN OUTPUTS ==========
        return {
            "clustered_dataframe": result_df,
            "cluster_centers": centers_df,
            "cluster_stats": cluster_stats,
        }


# ========== EXAMPLE USAGE ==========
if __name__ == "__main__":
    """
    Example of how to register and use this node.
    """
    from ml_builder.core.node_sdk import register_sdk_node
    from ml_builder.core.nodes import NodeRegistry
    
    # Create registry
    registry = NodeRegistry()
    
    # Register the node
    register_sdk_node(registry, KMeansClusteringNode)
    
    print("K-Means Clustering node registered successfully!")
    print("It will appear in the 'Machine Learning' category in the node palette.")

