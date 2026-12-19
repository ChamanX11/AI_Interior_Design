
from datetime import datetime, timezone

from sklearn.cluster import KMeans

from .model_registry import save_model_bundle


# ==========================================
# TRAIN AND SAVE ONE PIPELINE
# ==========================================

def train_and_save_pipeline(
    pipeline_name,
    pipeline_data,
    n_clusters=4
):

    if pipeline_name not in ["interior", "furniture"]:

        raise ValueError(
            "Pipeline must be interior or furniture."
        )

    if not isinstance(pipeline_data, dict):

        raise ValueError("Invalid pipeline data.")

    features = pipeline_data.get("features")

    feature_artifacts = pipeline_data.get("artifacts", {})

    if features is None:

        raise ValueError(
            f"No feature matrix available for {pipeline_name}."
        )

    if features.shape[0] < 2:

        raise ValueError(
            "At least two records are required."
        )

    if n_clusters < 2 or n_clusters > features.shape[0]:

        raise ValueError(
            "Invalid number of clusters."
        )

    # --------------------------------------
    # TRAIN K-MEANS
    # --------------------------------------

    model = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        n_init=10,
        random_state=42
    )

    labels = model.fit_predict(features)

    # --------------------------------------
    # PREPARE MODEL ARTIFACTS
    # --------------------------------------

    artifacts = {
        "kmeans_model": model,
        "feature_artifacts": feature_artifacts,
        "training_labels": labels,
    }

    # --------------------------------------
    # PREPARE METADATA
    # --------------------------------------

    metadata = {
        "pipeline_name": pipeline_name,
        "algorithm": "KMeans",
        "n_clusters": int(n_clusters),
        "training_records": int(features.shape[0]),
        "feature_count": int(features.shape[1]),
        "inertia": float(model.inertia_),
        "random_state": 42,
        "training_status": "completed",
        "trained_at": datetime.now(
            timezone.utc
        ).isoformat(),
    }

    # --------------------------------------
    # SAVE VERSIONED MODEL BUNDLE
    # --------------------------------------

    version_directory = save_model_bundle(
        pipeline_name=pipeline_name,
        artifacts=artifacts,
        metadata=metadata
    )

    metadata["version"] = version_directory.name

    print(
        f"{pipeline_name.title()} pipeline "
        f"trained and saved successfully."
    )

    return {
        "model": model,
        "labels": labels,
        "metadata": metadata,
        "version_directory": str(version_directory)
    }


print("Model training module initialized successfully.")
