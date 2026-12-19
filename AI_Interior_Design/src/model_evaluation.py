
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD

from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)


def reduce_features_for_evaluation(
    features,
    n_components=20
):
    """
    Reduce sparse or dense feature matrices before
    calculating clustering evaluation metrics.
    """

    n_samples, n_features = features.shape

    if n_samples < 3:
        raise ValueError(
            "At least three samples are required."
        )

    if n_features < 2:
        raise ValueError(
            "At least two features are required."
        )

    actual_components = min(
        n_components,
        n_samples - 1,
        n_features - 1
    )

    reducer = TruncatedSVD(
        n_components=actual_components,
        random_state=42
    )

    reduced_features = reducer.fit_transform(features)

    print(
        "Evaluation feature shape:",
        reduced_features.shape
    )

    print(
        "Explained variance:",
        round(
            float(reducer.explained_variance_ratio_.sum()),
            4
        )
    )

    return reduced_features, reducer


def evaluate_clustering_model(
    reduced_features,
    labels,
    ignore_noise=True
):
    """
    Calculate clustering evaluation metrics.

    DBSCAN noise points labelled -1 are excluded
    when ignore_noise=True.
    """

    reduced_features = np.asarray(reduced_features)
    labels = np.asarray(labels)

    if len(reduced_features) != len(labels):
        raise ValueError(
            "Feature and label counts do not match."
        )

    if ignore_noise:
        valid_mask = labels != -1
    else:
        valid_mask = np.ones(len(labels), dtype=bool)

    X = reduced_features[valid_mask]
    y = labels[valid_mask]

    unique_clusters = np.unique(y)

    cluster_count = len(unique_clusters)
    noise_count = int(np.sum(labels == -1))

    results = {
        "n_clusters": cluster_count,
        "n_noise": noise_count,
        "n_evaluated_samples": len(X),
        "silhouette_score": None,
        "davies_bouldin_score": None,
        "calinski_harabasz_score": None
    }

    if (
        cluster_count < 2
        or cluster_count >= len(X)
        or len(X) < 3
    ):
        print(
            "Insufficient valid clusters for evaluation."
        )

        return results

    results["silhouette_score"] = float(
        silhouette_score(
            X,
            y,
            sample_size=min(2000, len(X)),
            random_state=42
        )
    )

    results["davies_bouldin_score"] = float(
        davies_bouldin_score(X, y)
    )

    results["calinski_harabasz_score"] = float(
        calinski_harabasz_score(X, y)
    )

    print("\nClustering evaluation:")
    print(results)

    return results


def compare_kmeans_models(
    reduced_features,
    cluster_range=range(2, 9)
):
    """
    Compare K-Means models across different
    cluster counts.
    """

    results = []

    n_samples = len(reduced_features)

    for k in cluster_range:

        if k < 2 or k >= n_samples:
            continue

        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(reduced_features)

        metrics = evaluate_clustering_model(
            reduced_features,
            labels,
            ignore_noise=False
        )

        results.append({
            "n_clusters": k,
            "inertia": float(model.inertia_),
            "silhouette_score": metrics[
                "silhouette_score"
            ],
            "davies_bouldin_score": metrics[
                "davies_bouldin_score"
            ],
            "calinski_harabasz_score": metrics[
                "calinski_harabasz_score"
            ]
        })

    comparison = pd.DataFrame(results)

    if not comparison.empty:
        comparison = comparison.sort_values(
            "silhouette_score",
            ascending=False,
            na_position="last"
        ).reset_index(drop=True)

    print("\nK-Means model comparison:")
    print(comparison)

    return comparison


def evaluate_recommendation_results(
    recommendations,
    score_column,
    catalogue_df,
    product_id_column="product_row_id"
):
    """
    Calculate recommendation diagnostics.

    These are ranking diagnostics, NOT Precision@K,
    Recall@K or ground-truth relevance metrics.
    """

    if recommendations.empty:
        return {
            "recommendation_count": 0,
            "catalogue_coverage": 0.0,
            "unique_product_count": 0,
            "mean_score": None,
            "score_std": None,
            "top_score": None,
            "lowest_score": None
        }

    if score_column not in recommendations.columns:
        raise ValueError(
            f"Missing score column: {score_column}"
        )

    if product_id_column not in recommendations.columns:
        raise ValueError(
            f"Missing product identifier: {product_id_column}"
        )

    scores = pd.to_numeric(
        recommendations[score_column],
        errors="coerce"
    ).dropna()

    unique_products = recommendations[
        product_id_column
    ].nunique()

    catalogue_size = max(len(catalogue_df), 1)

    results = {
        "recommendation_count": len(recommendations),
        "catalogue_coverage": round(
            unique_products / catalogue_size * 100,
            2
        ),
        "unique_product_count": int(unique_products),
        "mean_score": (
            round(float(scores.mean()), 4)
            if not scores.empty else None
        ),
        "score_std": (
            round(float(scores.std()), 4)
            if len(scores) > 1 else 0.0
        ),
        "top_score": (
            round(float(scores.max()), 4)
            if not scores.empty else None
        ),
        "lowest_score": (
            round(float(scores.min()), 4)
            if not scores.empty else None
        )
    }

    print("\nRecommendation diagnostics:")
    print(results)

    return results


def create_evaluation_report(
    interior_metrics,
    furniture_metrics
):
    """
    Combine evaluation results into one report.
    """

    report = pd.DataFrame([
        {
            "pipeline": "Interior",
            **interior_metrics
        },
        {
            "pipeline": "Furniture",
            **furniture_metrics
        }
    ])

    print("\nCombined evaluation report:")
    print(report)

    return report


print("Model evaluation module initialized successfully.")
