
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score
)
from sklearn.decomposition import TruncatedSVD


# ==========================================
# 1. K-MEANS CLUSTERING
# ==========================================

def perform_kmeans(features, n_clusters=4):

    model = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=10,
        random_state=42
    )

    labels = model.fit_predict(features)

    print("K-Means clustering completed.")

    return model, labels


# ==========================================
# 2. ELBOW METHOD
# ==========================================

def calculate_elbow(features, cluster_range=range(2, 11)):

    inertia_values = []

    for k in cluster_range:

        model = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=10,
            random_state=42
        )

        model.fit(features)

        inertia_values.append(model.inertia_)

    results = pd.DataFrame({
        "clusters": list(cluster_range),
        "inertia": inertia_values
    })

    print("Elbow analysis completed.")

    return results


# ==========================================
# 3. DBSCAN CLUSTERING
# ==========================================

def perform_dbscan(
    features,
    eps=1.5,
    min_samples=5
):

    model = DBSCAN(
        eps=eps,
        min_samples=min_samples,
        metric="euclidean"
    )

    labels = model.fit_predict(features)

    print("DBSCAN clustering completed.")

    return model, labels


# ==========================================
# 4. CLUSTER EVALUATION
# ==========================================

def evaluate_clustering(features, labels):

    unique_labels = set(labels)

    valid_clusters = [
        label for label in unique_labels
        if label != -1
    ]

    n_clusters = len(valid_clusters)

    results = {
        "number_of_clusters": n_clusters,
        "noise_points": int(np.sum(labels == -1)),
        "silhouette_score": None,
        "davies_bouldin_score": None
    }

    # Silhouette and DB scores need at least
    # two clusters and fewer clusters than samples.

    if 2 <= n_clusters < len(labels):

        try:

            results["silhouette_score"] = silhouette_score(
                features,
                labels,
                sample_size=min(1000, len(labels)),
                random_state=42
            )

            results["davies_bouldin_score"] = (
                davies_bouldin_score(
                    features,
                    labels
                )
            )

        except ValueError:

            print("Cluster evaluation unavailable.")

    print("Clustering evaluation completed.")

    return results


# ==========================================
# 5. REDUCE DIMENSIONS FOR VISUALIZATION
# ==========================================

def reduce_dimensions(features):

    reducer = TruncatedSVD(
        n_components=2,
        random_state=42
    )

    reduced_features = reducer.fit_transform(features)

    print("Feature dimensionality reduced to 2D.")

    return reduced_features, reducer

print("Clustering module initialized successfully.")
