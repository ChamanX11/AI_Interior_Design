
from pathlib import Path

import pandas as pd

from  .data_loader import (
    load_interior_data,
    load_furniture_data,
)

from .preprocessing import preprocess_interior_data
from .feature_engineering import build_feature_matrix

from .furniture_preprocessing import preprocess_furniture_data
from .furniture_features import build_furniture_feature_matrix

from .model_registry import load_model_bundle


PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_interior_pipeline():
    """
    Load and prepare the interior design dataset.
    Build its text, categorical and colour feature matrix.
    """

    raw_data = load_interior_data()

    cleaned_data = preprocess_interior_data(raw_data)

    feature_matrix, feature_artifacts = build_feature_matrix(
        cleaned_data
    )

    return {
        "data": cleaned_data,
        "features": feature_matrix,
        "artifacts": feature_artifacts,
    }


def load_furniture_pipeline():
    """
    Load and prepare the IKEA furniture catalogue.
    Build its text, categorical and numerical feature matrix.
    """

    raw_data = load_furniture_data()

    if raw_data.empty:
        return {
            "data": pd.DataFrame(),
            "features": None,
            "artifacts": {},
        }

    cleaned_data = preprocess_furniture_data(raw_data)

    feature_matrix, feature_artifacts = (
        build_furniture_feature_matrix(cleaned_data)
    )

    return {
        "data": cleaned_data,
        "features": feature_matrix,
        "artifacts": feature_artifacts,
    }


def load_saved_model_information(pipeline_name):
    """
    Read the latest saved model bundle, if available.
    """

    try:
        bundle, metadata = load_model_bundle(pipeline_name)

        return {
            "available": True,
            "bundle": bundle,
            "metadata": metadata,
        }

    except (FileNotFoundError, OSError, ValueError) as error:
        print(
            f"No usable saved model found for "
            f"{pipeline_name}: {error}"
        )

        return {
            "available": False,
            "bundle": {},
            "metadata": {},
        }


def get_interior_summary(df):
    """
    Generate overview statistics for the interior dataset.
    """

    if df.empty:
        return {}

    style_counts = (
        df["style_tags"]
        .value_counts()
        .to_dict()
        if "style_tags" in df.columns
        else {}
    )

    material_counts = (
        df["material_type"]
        .value_counts()
        .to_dict()
        if "material_type" in df.columns
        else {}
    )

    return {
        "total_designs": len(df),
        "unique_styles": (
            df["style_tags"].nunique()
            if "style_tags" in df.columns
            else 0
        ),
        "unique_materials": (
            df["material_type"].nunique()
            if "material_type" in df.columns
            else 0
        ),
        "style_counts": style_counts,
        "material_counts": material_counts,
    }


def get_furniture_summary(df):
    """
    Generate overview statistics for the furniture catalogue.
    """

    if df.empty:
        return {}

    prices = (
        pd.to_numeric(df["price"], errors="coerce")
        if "price" in df.columns
        else pd.Series(dtype=float)
    )

    valid_prices = prices.dropna()

    return {
        "total_products": len(df),
        "unique_categories": (
            df["category"].nunique()
            if "category" in df.columns
            else 0
        ),
        "average_price": (
            round(valid_prices.mean(), 2)
            if not valid_prices.empty
            else 0
        ),
        "minimum_price": (
            round(valid_prices.min(), 2)
            if not valid_prices.empty
            else 0
        ),
        "maximum_price": (
            round(valid_prices.max(), 2)
            if not valid_prices.empty
            else 0
        ),
        "category_counts": (
            df["category"].value_counts().to_dict()
            if "category" in df.columns
            else {}
        ),
    }


def prepare_dashboard_data():
    """
    Prepare both independent pipelines for the dashboard.

    Interior and furniture features remain separate.
    """

    print("Preparing dashboard data...")

    interior_pipeline = load_interior_pipeline()

    furniture_pipeline = load_furniture_pipeline()

    interior_model = load_saved_model_information("interior")

    furniture_model = load_saved_model_information("furniture")

    dashboard_data = {
        "interior": interior_pipeline,
        "furniture": furniture_pipeline,

        "interior_summary": get_interior_summary(
            interior_pipeline["data"]
        ),

        "furniture_summary": get_furniture_summary(
            furniture_pipeline["data"]
        ),

        "saved_models": {
            "interior": interior_model,
            "furniture": furniture_model,
        },
    }

    print("Dashboard data preparation completed.")

    return dashboard_data


print("Dashboard services initialized successfully.")
