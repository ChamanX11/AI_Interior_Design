
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)


def reduce_furniture_dimensions(features, n_components=30):
    """
    Reduce sparse furniture features using TruncatedSVD.
    """

    if features.shape[0] < 3 or features.shape[1] < 2:
        raise ValueError(
            "Not enough data for dimensionality reduction."
        )

    actual_components = min(
        n_components,
        features.shape[0] - 1,
        features.shape[1] - 1
    )

    svd = TruncatedSVD(
        n_components=actual_components,
        random_state=42
    )

    reduced_features = svd.fit_transform(features)

    explained_variance = svd.explained_variance_ratio_.sum()

    print("Furniture dimensionality reduction completed.")
    print("Reduced shape:", reduced_features.shape)
    print(
        "Explained variance ratio:",
        round(explained_variance, 4)
    )

    return reduced_features, svd


def perform_furniture_kmeans(
    reduced_features,
    n_clusters=5
):
    """Cluster furniture products using K-Means."""

    if n_clusters < 2 or n_clusters >= len(reduced_features):
        raise ValueError("Invalid number of K-Means clusters.")

    model = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(reduced_features)

    print("Furniture K-Means clustering completed.")
    print("Number of clusters:", n_clusters)

    return model, labels


def calculate_furniture_elbow(
    reduced_features,
    cluster_range=range(2, 11)
):
    """Calculate K-Means inertia for the elbow method."""

    results = []

    for k in cluster_range:

        if k >= len(reduced_features):
            continue

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        model.fit(reduced_features)

        results.append({
            "n_clusters": k,
            "inertia": model.inertia_
        })

    elbow_df = pd.DataFrame(results)

    print("Furniture elbow analysis completed.")

    return elbow_df


def perform_furniture_dbscan(
    reduced_features,
    eps=0.25,
    min_samples=8
):
    """
    Apply DBSCAN using cosine distance
    on the reduced feature representation.
    """

    model = DBSCAN(
        eps=eps,
        min_samples=min_samples,
        metric="cosine"
    )

    labels = model.fit_predict(reduced_features)

    n_clusters = len(set(labels)) - (
        1 if -1 in labels else 0
    )

    noise_count = int(np.sum(labels == -1))

    print("Furniture DBSCAN clustering completed.")
    print("Clusters found:", n_clusters)
    print("Noise products:", noise_count)

    return model, labels


def evaluate_furniture_clustering(
    reduced_features,
    labels
):
    """Evaluate clusters while handling DBSCAN noise."""

    labels = np.asarray(labels)

    valid_mask = labels != -1

    valid_features = reduced_features[valid_mask]
    valid_labels = labels[valid_mask]

    n_clusters = len(np.unique(valid_labels))
    noise_count = int(np.sum(~valid_mask))

    metrics = {
        "number_of_clusters": n_clusters,
        "noise_products": noise_count,
        "silhouette_score": None,
        "davies_bouldin_score": None,
        "calinski_harabasz_score": None
    }

    if (
        n_clusters >= 2
        and len(valid_labels) > n_clusters
    ):

        metrics["silhouette_score"] = silhouette_score(
            valid_features,
            valid_labels
        )

        metrics["davies_bouldin_score"] = (
            davies_bouldin_score(
                valid_features,
                valid_labels
            )
        )

        metrics["calinski_harabasz_score"] = (
            calinski_harabasz_score(
                valid_features,
                valid_labels
            )
        )

    else:
        print(
            "Not enough valid clusters for evaluation."
        )

    print("\nFurniture clustering evaluation:")
    print(metrics)

    return metrics


def create_furniture_cluster_summary(
    furniture_df,
    labels
):
    """Create a readable summary of furniture clusters."""

    if len(furniture_df) != len(labels):
        raise ValueError(
            "Furniture rows and cluster labels do not match."
        )

    result = furniture_df.copy()

    result["cluster"] = labels

    summary = (
        result[result["cluster"] != -1]
        .groupby("cluster")
        .agg(
            product_count=("product_row_id", "count"),
            average_price=("price", "mean"),
            median_price=("price", "median"),
            average_width=("width", "mean"),
            average_height=("height", "mean"),
            average_depth=("depth", "mean"),
            main_category=(
                "category",
                lambda x: x.mode().iloc[0]
                if not x.mode().empty else "unknown"
            )
        )
        .reset_index()
    )

    print("Furniture cluster summary created.")

    return result, summary


if __name__ == "__main__":

    from data_loader import load_furniture_data

    from furniture_preprocessing import (
        preprocess_furniture_data
    )

    from furniture_features import (
        build_furniture_feature_matrix
    )

    raw_data = load_furniture_data()

    furniture_data = preprocess_furniture_data(
        raw_data
    )

    features, feature_artifacts = (
        build_furniture_feature_matrix(furniture_data)
    )

    reduced_features, svd = (
        reduce_furniture_dimensions(features)
    )

    kmeans_model, kmeans_labels = (
        perform_furniture_kmeans(
            reduced_features,
            n_clusters=5
        )
    )

    kmeans_metrics = evaluate_furniture_clustering(
        reduced_features,
        kmeans_labels
    )

    clustered_data, cluster_summary = (
        create_furniture_cluster_summary(
            furniture_data,
            kmeans_labels
        )
    )

    print("\nFurniture cluster summary:")
    print(cluster_summary)

    print("\nFurniture clustering completed successfully.")

print("Furniture clustering module initialized successfully.")
