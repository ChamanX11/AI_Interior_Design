import pandas as pd
import re

from .data_loader import load_interior_data

# ==========================================
# TEXT CLEANING
# ==========================================

def clean_text(value):
    if pd.isna(value):
        return "unknown"

    value = str(value).lower().strip()

    value = re.sub(r"\s+", " ", value)

    value = re.sub(r"[^a-z0-9#,\s-]", "", value)

    return value


# ==========================================
# PREPROCESS INTERIOR DATA
# ==========================================

def preprocess_interior_data(df):

    processed_df = df.copy()

    # Remove duplicate records
    processed_df = processed_df.drop_duplicates()

    # Handle missing values
    text_columns = [
        "style_tags",
        "design_description",
        "user_preference",
        "material_type",
        "color_palette"
    ]

    for column in text_columns:

        processed_df[column] = (
            processed_df[column].fillna("unknown")
        )

    # Normalize textual features
    for column in text_columns:

        processed_df[column] = (
            processed_df[column].apply(clean_text)
        )

    # Normalize categorical labels
    processed_df["style_tags"] = (
        processed_df["style_tags"].str.strip().str.lower()
    )

    processed_df["material_type"] = (
        processed_df["material_type"].str.strip().str.lower()
    )

    processed_df = processed_df.reset_index(drop=True)

    print("Interior preprocessing completed.")

    return processed_df


# ==========================================
# EXECUTION TEST
# ==========================================

if __name__ == "__main__":

    raw_data = load_interior_data()

    processed_data = preprocess_interior_data(raw_data)

    print("\nProcessed Dataset Shape:")
    print(processed_data.shape)

    print("\nProcessed Dataset Preview:")
    print(processed_data.head())

    print("\nPreprocessing completed successfully.")


print("Preprocessing module initialized successfully.")
