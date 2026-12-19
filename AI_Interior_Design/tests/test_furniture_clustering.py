
from src.data_loader import load_furniture_data

from src.furniture_preprocessing import (
    preprocess_furniture_data
)

from src.furniture_features import (
    build_furniture_feature_matrix
)

from src.furniture_clustering import (
    reduce_furniture_dimensions,
    perform_furniture_kmeans,
    calculate_furniture_elbow,
    perform_furniture_dbscan,
    evaluate_furniture_clustering,
    create_furniture_cluster_summary
)


def test_furniture_clustering():

    # Step 1: Load furniture dataset.
    raw_data = load_furniture_data()

    # Step 2: Preprocess dataset.
    furniture_data = preprocess_furniture_data(
        raw_data
    )

    # Step 3: Build feature matrix.
    features, artifacts = build_furniture_feature_matrix(
        furniture_data
    )

    # Step 4: Reduce dimensions.
    reduced_features, svd = reduce_furniture_dimensions(
        features,
        n_components=30
    )

    assert reduced_features.shape[0] == len(furniture_data)

    # Step 5: K-Means clustering.
    kmeans_model, kmeans_labels = (
        perform_furniture_kmeans(
            reduced_features,
            n_clusters=5
        )
    )

    assert len(kmeans_labels) == len(furniture_data)

    assert len(set(kmeans_labels)) == 5

    # Step 6: Evaluate K-Means.
    kmeans_metrics = evaluate_furniture_clustering(
        reduced_features,
        kmeans_labels
    )

    assert kmeans_metrics["silhouette_score"] is not None

    # Step 7: Elbow analysis.
    elbow_results = calculate_furniture_elbow(
        reduced_features,
        cluster_range=range(2, 9)
    )

    assert not elbow_results.empty

    # Step 8: DBSCAN clustering.
    dbscan_model, dbscan_labels = (
        perform_furniture_dbscan(
            reduced_features,
            eps=0.25,
            min_samples=8
        )
    )

    assert len(dbscan_labels) == len(furniture_data)

    # Step 9: Evaluate DBSCAN.
    dbscan_metrics = evaluate_furniture_clustering(
        reduced_features,
        dbscan_labels
    )

    # Step 10: Create cluster summary.
    clustered_data, cluster_summary = (
        create_furniture_cluster_summary(
            furniture_data,
            kmeans_labels
        )
    )

    assert "cluster" in clustered_data.columns

    assert not cluster_summary.empty

    print("\nK-Means metrics:")
    print(kmeans_metrics)

    print("\nDBSCAN metrics:")
    print(dbscan_metrics)

    print("\nElbow results:")
    print(elbow_results)

    print("\nCluster summary:")
    print(cluster_summary)

    print("\nAll furniture clustering tests passed.")


if __name__ == "__main__":
    test_furniture_clustering()

print("Furniture clustering test module initialized.")
