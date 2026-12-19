import numpy as np
import pandas as pd
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from scipy.sparse import hstack, csr_matrix


# ==========================================
# 1. TEXT FEATURE EXTRACTION
# ==========================================

def extract_text_features(df):

    text_data = (
        df["design_description"].fillna("") + " " +
        df["user_preference"].fillna("") + " " +
        df["style_tags"].fillna("")
    )

    vectorizer = TfidfVectorizer(
        max_features=500,
        stop_words="english",
        ngram_range=(1, 2)
    )

    text_features = vectorizer.fit_transform(text_data)

    print("TF-IDF text features extracted:", text_features.shape)

    return text_features, vectorizer


# ==========================================
# 2. CATEGORICAL FEATURE EXTRACTION
# ==========================================

def extract_categorical_features(df):

    categorical_data = df[
        ["style_tags", "material_type"]
    ].fillna("unknown")

    try:
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        )

    except TypeError:
        # Compatibility with older scikit-learn
        encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse=False
        )

    categorical_features = encoder.fit_transform(
        categorical_data
    )

    print(
        "Categorical features extracted:",
        categorical_features.shape
    )

    return categorical_features, encoder


# ==========================================
# 3. COLOUR FEATURE EXTRACTION
# ==========================================

def extract_hex_colours(value):

    if not isinstance(value, str):
        return []

    hex_codes = re.findall(
        r"#(?:[0-9a-fA-F]{6})\b",
        value
    )

    rgb_values = []

    for code in hex_codes:

        code = code.lstrip("#")

        rgb = [
            int(code[i:i+2], 16)
            for i in (0, 2, 4)
        ]

        rgb_values.append(rgb)

    return rgb_values


def extract_colour_features(df):

    colour_vectors = []

    for palette in df["color_palette"]:

        rgb_values = extract_hex_colours(palette)

        if rgb_values:

            average_rgb = np.mean(
                rgb_values,
                axis=0
            )

        else:

            average_rgb = [0, 0, 0]

        colour_vectors.append(average_rgb)

    colour_array = np.array(
        colour_vectors,
        dtype=float
    )

    scaler = StandardScaler()

    colour_features = scaler.fit_transform(
        colour_array
    )

    print(
        "Colour features extracted:",
        colour_features.shape
    )

    return colour_features, scaler


# ==========================================
# 4. COMBINED FEATURE MATRIX
# ==========================================

def build_feature_matrix(df):

    text_features, text_vectorizer = (
        extract_text_features(df)
    )

    categorical_features, encoder = (
        extract_categorical_features(df)
    )

    colour_features, colour_scaler = (
        extract_colour_features(df)
    )

    combined_features = hstack([
        text_features,
        csr_matrix(categorical_features),
        csr_matrix(colour_features)
    ]).tocsr()

    print(
        "Combined feature matrix:",
        combined_features.shape
    )

    artifacts = {
        "text_vectorizer": text_vectorizer,
        "categorical_encoder": encoder,
        "colour_scaler": colour_scaler
    }

    return combined_features, artifacts


print("Feature engineering module initialized successfully.")
