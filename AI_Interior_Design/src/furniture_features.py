
import numpy as np
import pandas as pd

from scipy.sparse import hstack, csr_matrix

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def create_encoder():
    """Support different scikit-learn versions."""

    try:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=True
        )
    except TypeError:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse=True
        )


def extract_furniture_text_features(df):
    """Convert product descriptions into TF-IDF features."""

    text_data = (
        df["search_text"]
        .fillna("unknown")
        .astype(str)
    )

    vectorizer = TfidfVectorizer(
        max_features=1500,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True
    )

    text_features = vectorizer.fit_transform(text_data)

    print("Furniture text features created:", text_features.shape)

    return text_features, vectorizer


def extract_furniture_categorical_features(df):
    """Encode product categories and availability."""

    categorical_data = df[
        ["category", "sellable_online"]
    ].copy()

    categorical_data["sellable_online"] = (
        categorical_data["sellable_online"].astype(str)
    )

    encoder = create_encoder()

    categorical_features = encoder.fit_transform(
        categorical_data
    )

    print(
        "Furniture categorical features created:",
        categorical_features.shape
    )

    return categorical_features, encoder


def extract_furniture_numerical_features(df):
    """Scale price, dimensions and product measurements."""

    numerical_columns = [
        "price",
        "depth",
        "height",
        "width",
        "dimension_volume",
        "discount_percentage",
        "depth_was_missing",
        "height_was_missing",
        "width_was_missing"
    ]

    numerical_data = df[numerical_columns].copy()

    numerical_data = numerical_data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    numerical_data = numerical_data.fillna(
        numerical_data.median()
    )

    scaler = StandardScaler()

    numerical_features = scaler.fit_transform(
        numerical_data
    )

    print(
        "Furniture numerical features created:",
        numerical_features.shape
    )

    return numerical_features, scaler


def build_furniture_feature_matrix(df):
    """Combine all furniture feature groups."""

    if df.empty:
        raise ValueError("Cannot build features from an empty dataset.")

    required_columns = [
        "search_text",
        "category",
        "sellable_online",
        "price",
        "depth",
        "height",
        "width",
        "dimension_volume",
        "discount_percentage",
        "depth_was_missing",
        "height_was_missing",
        "width_was_missing"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing feature columns: {missing_columns}"
        )

    text_features, text_vectorizer = (
        extract_furniture_text_features(df)
    )

    categorical_features, categorical_encoder = (
        extract_furniture_categorical_features(df)
    )

    numerical_features, numerical_scaler = (
        extract_furniture_numerical_features(df)
    )

    # Convert numerical features to sparse format.
    numerical_sparse = csr_matrix(numerical_features)

    # Combine all independent feature groups.
    furniture_features = hstack(
        [
            text_features,
            categorical_features,
            numerical_sparse
        ],
        format="csr"
    )

    artifacts = {
        "text_vectorizer": text_vectorizer,
        "categorical_encoder": categorical_encoder,
        "numerical_scaler": numerical_scaler,
        "numerical_columns": [
            "price",
            "depth",
            "height",
            "width",
            "dimension_volume",
            "discount_percentage",
            "depth_was_missing",
            "height_was_missing",
            "width_was_missing"
        ]
    }

    print("\nFurniture feature engineering completed.")
    print("Feature matrix shape:", furniture_features.shape)
    print("Feature matrix type:", type(furniture_features))
    print("Feature matrix format:", furniture_features.format)

    return furniture_features, artifacts


if __name__ == "__main__":

    from data_loader import load_furniture_data

    from furniture_preprocessing import (
        preprocess_furniture_data
    )

    raw_data = load_furniture_data()

    furniture_data = preprocess_furniture_data(raw_data)

    features, artifacts = build_furniture_feature_matrix(
        furniture_data
    )

    print("\nFeature matrix dimensions:")
    print(features.shape)

    print("\nText vocabulary size:")
    print(
        len(
            artifacts["text_vectorizer"].vocabulary_
        )
    )

    print("\nFeature engineering test completed successfully.")

print("Furniture feature engineering module initialized successfully.")
