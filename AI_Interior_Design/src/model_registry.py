
from pathlib import Path
from datetime import datetime, timezone
import json
import re

import joblib
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_ROOT = PROJECT_ROOT / "models"


def json_serializer(value):
    """Convert NumPy values into JSON-compatible values."""

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value)

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, Path):
        return str(value)

    raise TypeError(
        f"Object of type {type(value).__name__} is not JSON serializable."
    )


def validate_pipeline_name(pipeline_name):
    """Allow safe folder names for model pipelines."""

    if not re.fullmatch(
        r"[A-Za-z0-9_-]+",
        str(pipeline_name)
    ):
        raise ValueError("Invalid pipeline name.")

    return pipeline_name


def save_model_bundle(
    pipeline_name,
    artifacts,
    metadata,
    model_root=DEFAULT_MODEL_ROOT
):
    """
    Save a model bundle and its metadata as a new version.

    Artifacts can include fitted vectorizers, encoders,
    scalers, clustering models and other trained objects.
    """

    pipeline_name = validate_pipeline_name(
        pipeline_name
    )

    if not isinstance(artifacts, dict) or not artifacts:
        raise ValueError(
            "Artifacts must be a non-empty dictionary."
        )

    if not isinstance(metadata, dict):
        raise ValueError(
            "Metadata must be a dictionary."
        )

    pipeline_directory = Path(model_root) / pipeline_name

    pipeline_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now(
        timezone.utc
    ).strftime("%Y%m%d_%H%M%S_%f")

    version_directory = (
        pipeline_directory / f"version_{timestamp}"
    )

    version_directory.mkdir(
        parents=True,
        exist_ok=False
    )

    bundle_path = version_directory / "model_bundle.joblib"

    metadata_path = version_directory / "metadata.json"

    bundle = {
        "pipeline_name": pipeline_name,
        "artifacts": artifacts,
        "saved_at": datetime.now(
            timezone.utc
        ).isoformat()
    }

    # Save the trained objects.
    joblib.dump(bundle, bundle_path)

    complete_metadata = {
        **metadata,
        "pipeline_name": pipeline_name,
        "version": f"version_{timestamp}",
        "saved_at": datetime.now(
            timezone.utc
        ).isoformat(),
        "bundle_file": "model_bundle.joblib"
    }

    # Save experiment information.
    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            complete_metadata,
            file,
            indent=4,
            default=json_serializer
        )

    # Update the latest-version pointer.
    latest_path = pipeline_directory / "latest.json"

    latest_information = {
        "version": f"version_{timestamp}",
        "metadata_file": str(
            Path(f"version_{timestamp}") / "metadata.json"
        ),
        "bundle_file": str(
            Path(f"version_{timestamp}") / "model_bundle.joblib"
        )
    }

    temporary_latest_path = (
        pipeline_directory / "latest.tmp"
    )

    with open(
        temporary_latest_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            latest_information,
            file,
            indent=4
        )

    temporary_latest_path.replace(latest_path)

    print(
        f"Saved {pipeline_name} model: "
        f"version_{timestamp}"
    )

    return version_directory


def load_model_bundle(
    pipeline_name,
    version=None,
    model_root=DEFAULT_MODEL_ROOT
):
    """
    Load either the latest version or a specified version.
    """

    pipeline_name = validate_pipeline_name(
        pipeline_name
    )

    pipeline_directory = Path(model_root) / pipeline_name

    if not pipeline_directory.exists():
        raise FileNotFoundError(
            f"Pipeline not found: {pipeline_name}"
        )

    if version is None:

        latest_path = pipeline_directory / "latest.json"

        if not latest_path.exists():
            raise FileNotFoundError(
                "No latest model version was found."
            )

        with open(
            latest_path,
            "r",
            encoding="utf-8"
        ) as file:

            latest_information = json.load(file)

        version = latest_information["version"]

    if not re.fullmatch(
        r"version_[A-Za-z0-9_-]+",
        str(version)
    ):
        raise ValueError("Invalid model version.")

    version_directory = pipeline_directory / version

    bundle_path = version_directory / "model_bundle.joblib"

    metadata_path = version_directory / "metadata.json"

    if not bundle_path.exists() or not metadata_path.exists():
        raise FileNotFoundError(
            f"Incomplete model version: {version}"
        )

    # Only load joblib files generated by this trusted project.
    bundle = joblib.load(bundle_path)

    with open(
        metadata_path,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    print(
        f"Loaded {pipeline_name} model: {version}"
    )

    return bundle, metadata


def list_model_versions(
    pipeline_name,
    model_root=DEFAULT_MODEL_ROOT
):
    """
    List all saved versions of a pipeline.
    """

    pipeline_name = validate_pipeline_name(
        pipeline_name
    )

    pipeline_directory = Path(model_root) / pipeline_name

    if not pipeline_directory.exists():
        return []

    versions = sorted(
        [
            directory.name
            for directory in pipeline_directory.iterdir()
            if directory.is_dir()
            and directory.name.startswith("version_")
        ],
        reverse=True
    )

    print(
        f"Found {len(versions)} versions "
        f"for {pipeline_name}."
    )

    return versions


def select_best_kmeans_candidate(comparison_df):
    """
    Select a candidate using metric ranks.

    Higher silhouette and Calinski-Harabasz are preferred.
    Lower Davies-Bouldin is preferred.

    This is a comparison heuristic, not proof of
    the globally optimal clustering model.
    """

    required_columns = [
        "n_clusters",
        "silhouette_score",
        "davies_bouldin_score",
        "calinski_harabasz_score"
    ]

    missing = [
        column for column in required_columns
        if column not in comparison_df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing evaluation columns: {missing}"
        )

    valid = comparison_df.dropna(
        subset=[
            "silhouette_score",
            "davies_bouldin_score",
            "calinski_harabasz_score"
        ]
    ).copy()

    if valid.empty:
        raise ValueError(
            "No valid K-Means candidates available."
        )

    valid["silhouette_rank"] = valid[
        "silhouette_score"
    ].rank(ascending=False)

    valid["davies_bouldin_rank"] = valid[
        "davies_bouldin_score"
    ].rank(ascending=True)

    valid["calinski_harabasz_rank"] = valid[
        "calinski_harabasz_score"
    ].rank(ascending=False)

    valid["combined_rank"] = (
        valid["silhouette_rank"]
        + valid["davies_bouldin_rank"]
        + valid["calinski_harabasz_rank"]
    )

    best_candidate = valid.sort_values(
        "combined_rank"
    ).iloc[0]

    print("\nSelected K-Means candidate:")
    print(best_candidate)

    return best_candidate


print("Model registry initialized successfully.")
