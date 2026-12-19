
from pathlib import Path
import joblib
import json
from datetime import datetime

# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_DIR = PROJECT_ROOT / "models"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

PIPELINE_PATH = MODEL_DIR / "feature_pipeline.joblib"
FEATURE_PATH = MODEL_DIR / "feature_matrix.joblib"
KMEANS_PATH = MODEL_DIR / "kmeans_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"


# ==========================================
# SAVE FEATURE PIPELINE
# ==========================================

def save_feature_pipeline(artifacts):

    joblib.dump(
        artifacts,
        PIPELINE_PATH
    )

    print("Feature pipeline saved successfully.")


# ==========================================
# LOAD FEATURE PIPELINE
# ==========================================

def load_feature_pipeline():

    if not PIPELINE_PATH.exists():

        raise FileNotFoundError(
            "Saved feature pipeline not found."
        )

    artifacts = joblib.load(PIPELINE_PATH)

    print("Feature pipeline loaded successfully.")

    return artifacts


# ==========================================
# SAVE FEATURE MATRIX
# ==========================================

def save_feature_matrix(features):

    joblib.dump(
        features,
        FEATURE_PATH
    )

    print("Feature matrix saved successfully.")


# ==========================================
# LOAD FEATURE MATRIX
# ==========================================

def load_feature_matrix():

    if not FEATURE_PATH.exists():

        raise FileNotFoundError(
            "Saved feature matrix not found."
        )

    features = joblib.load(FEATURE_PATH)

    print("Feature matrix loaded successfully.")

    return features


# ==========================================
# SAVE K-MEANS MODEL
# ==========================================

def save_kmeans_model(model):

    joblib.dump(
        model,
        KMEANS_PATH
    )

    print("K-Means model saved successfully.")


# ==========================================
# LOAD K-MEANS MODEL
# ==========================================

def load_kmeans_model():

    if not KMEANS_PATH.exists():

        raise FileNotFoundError(
            "Saved K-Means model not found."
        )

    model = joblib.load(KMEANS_PATH)

    print("K-Means model loaded successfully.")

    return model


# ==========================================
# SAVE MODEL METADATA
# ==========================================

def save_model_metadata(metadata):

    metadata["saved_at"] = datetime.now().isoformat()

    with open(
        METADATA_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4
        )

    print("Model metadata saved successfully.")


# ==========================================
# LOAD MODEL METADATA
# ==========================================

def load_model_metadata():

    if not METADATA_PATH.exists():

        raise FileNotFoundError(
            "Model metadata not found."
        )

    with open(
        METADATA_PATH,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    print("Model metadata loaded successfully.")

    return metadata


print("Model manager initialized successfully.")
