
import tempfile

import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from src.model_registry import (
    save_model_bundle,
    load_model_bundle,
    list_model_versions,
    select_best_kmeans_candidate
)


def test_model_registry():

    print("\nTEST 1: Creating sample trained models")

    documents = [
        "modern wooden dining table",
        "wooden dining chair",
        "minimalist glass table",
        "comfortable fabric sofa",
        "luxury leather sofa"
    ]

    vectorizer = TfidfVectorizer()

    text_features = vectorizer.fit_transform(
        documents
    )

    clustering_model = KMeans(
        n_clusters=2,
        random_state=42,
        n_init=10
    )

    clustering_model.fit(
        text_features
    )

    artifacts = {
        "text_vectorizer": vectorizer,
        "clustering_model": clustering_model
    }

    metadata = {
        "algorithm": "KMeans",
        "n_clusters": 2,
        "training_samples": len(documents),
        "silhouette_score": np.float64(0.45),
        "parameters": {
            "random_state": 42,
            "n_init": 10
        }
    }

    with tempfile.TemporaryDirectory() as temporary_directory:

        print("\nTEST 2: Saving interior pipeline")

        interior_version = save_model_bundle(
            pipeline_name="interior",
            artifacts=artifacts,
            metadata=metadata,
            model_root=temporary_directory
        )

        assert interior_version.exists()

        print("\nTEST 3: Saving furniture pipeline")

        furniture_version = save_model_bundle(
            pipeline_name="furniture",
            artifacts=artifacts,
            metadata=metadata,
            model_root=temporary_directory
        )

        assert furniture_version.exists()

        print("\nTEST 4: Loading latest interior model")

        loaded_bundle, loaded_metadata = load_model_bundle(
            pipeline_name="interior",
            model_root=temporary_directory
        )

        assert "artifacts" in loaded_bundle

        assert (
            loaded_metadata["pipeline_name"] == "interior"
        )

        assert (
            loaded_bundle["artifacts"]["text_vectorizer"]
            .transform(["wooden table"]).shape[1]
            == text_features.shape[1]
        )

        print("\nTEST 5: Listing model versions")

        interior_versions = list_model_versions(
            "interior",
            model_root=temporary_directory
        )

        furniture_versions = list_model_versions(
            "furniture",
            model_root=temporary_directory
        )

        print("Interior versions:", interior_versions)
        print("Furniture versions:", furniture_versions)

        assert len(interior_versions) == 1
        assert len(furniture_versions) == 1

        print("\nTEST 6: Loading a specific version")

        specific_bundle, specific_metadata = load_model_bundle(
            pipeline_name="interior",
            version=interior_version.name,
            model_root=temporary_directory
        )

        assert specific_metadata["version"] == interior_version.name

        print("\nTEST 7: Selecting a K-Means candidate")

        comparison = pd.DataFrame([
            {
                "n_clusters": 2,
                "silhouette_score": 0.40,
                "davies_bouldin_score": 0.90,
                "calinski_harabasz_score": 120
            },
            {
                "n_clusters": 3,
                "silhouette_score": 0.55,
                "davies_bouldin_score": 0.70,
                "calinski_harabasz_score": 150
            },
            {
                "n_clusters": 4,
                "silhouette_score": 0.45,
                "davies_bouldin_score": 1.10,
                "calinski_harabasz_score": 130
            }
        ])

        best_candidate = select_best_kmeans_candidate(
            comparison
        )

        print("Selected clusters:", best_candidate["n_clusters"])

        assert best_candidate["n_clusters"] == 3

    print("\nALL MODEL REGISTRY TESTS COMPLETED.")


if __name__ == "__main__":
    test_model_registry()


print("Model registry tests initialized successfully.")
