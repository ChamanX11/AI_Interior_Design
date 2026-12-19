
import re
import pandas as pd


REQUIRED_COLUMNS = [
    "item_id",
    "name",
    "category",
    "price",
    "sellable_online",
    "short_description",
    "designer",
    "depth",
    "height",
    "width"
]

DIMENSION_COLUMNS = ["depth", "height", "width"]


def validate_furniture_data(df):
    """Check whether the furniture dataset has essential columns."""

    missing_columns = [
        column for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Furniture dataset is missing columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("Furniture dataset is empty.")

    print("Furniture dataset validation successful.")
    return True


def clean_furniture_text(value):
    """Normalize furniture text fields."""

    if pd.isna(value):
        return "unknown"

    value = str(value).lower().strip()
    value = re.sub(r"\s+", " ", value)
    value = re.sub(r"[^a-z0-9\s&/-]", "", value)

    return value


def extract_old_price(value):
    """Convert IKEA old-price text into a numeric value."""

    if pd.isna(value):
        return None

    value = str(value).strip()

    if value.lower() == "no old price":
        return None

    cleaned = re.sub(r"[^0-9.]", "", value)

    try:
        return float(cleaned) if cleaned else None
    except ValueError:
        return None


def preprocess_furniture_data(df):
    """Clean and prepare IKEA furniture catalogue."""

    validate_furniture_data(df)

    processed_df = df.copy()

    # Remove unnecessary exported index column.
    processed_df = processed_df.drop(
        columns=["Unnamed: 0"],
        errors="ignore"
    )

    # Create a unique identifier for each dataset row.
    processed_df = processed_df.reset_index(drop=True)
    processed_df["product_row_id"] = [
        f"FURN-{index + 1:05d}"
        for index in range(len(processed_df))
    ]

    # Preserve the original item_id.
    processed_df["item_id"] = (
        processed_df["item_id"].astype(str)
    )

    # Clean text columns.
    text_columns = [
        "name",
        "category",
        "short_description",
        "designer",
        "other_colors"
    ]

    for column in text_columns:
        if column not in processed_df.columns:
            processed_df[column] = "unknown"

        processed_df[column] = (
            processed_df[column]
            .apply(clean_furniture_text)
        )

    # Convert price columns into numeric values.
    processed_df["price"] = pd.to_numeric(
        processed_df["price"],
        errors="coerce"
    )

    if processed_df["price"].isna().any():
        raise ValueError(
            "Some furniture prices could not be converted."
        )

    if (processed_df["price"] <= 0).any():
        raise ValueError("Furniture prices must be positive.")

    if "old_price" in processed_df.columns:
        processed_df["old_price"] = (
            processed_df["old_price"]
            .apply(extract_old_price)
        )

    # Normalize online availability.
    processed_df["sellable_online"] = (
        processed_df["sellable_online"]
        .astype(str)
        .str.lower()
        .map({"true": True, "false": False})
        .fillna(False)
        .astype(bool)
    )

    # Preserve missing-dimension information.
    for column in DIMENSION_COLUMNS:

        processed_df[column] = pd.to_numeric(
            processed_df[column],
            errors="coerce"
        )

        processed_df[f"{column}_was_missing"] = (
            processed_df[column].isna()
        )

        # Replace invalid non-positive measurements with missing.
        processed_df.loc[
            processed_df[column] <= 0,
            column
        ] = float("nan")

        # Impute using category median first.
        category_medians = (
            processed_df.groupby("category")[column]
            .transform("median")
        )

        processed_df[column] = (
            processed_df[column]
            .fillna(category_medians)
        )

        # Use global median if a category has no valid measurement.
        processed_df[column] = (
            processed_df[column]
            .fillna(processed_df[column].median())
        )

    # Build a combined searchable product description.
    processed_df["search_text"] = (
        processed_df["name"].fillna("unknown") + " " +
        processed_df["category"].fillna("unknown") + " " +
        processed_df["short_description"].fillna("unknown") + " " +
        processed_df["designer"].fillna("unknown")
    )

    # Calculate approximate product volume.
    processed_df["dimension_volume"] = (
        processed_df["depth"] *
        processed_df["height"] *
        processed_df["width"]
    )

    # Calculate discount only when old price is greater.
    processed_df["discount_percentage"] = 0.0

    valid_discount = (
        processed_df["old_price"].notna() &
        (processed_df["old_price"] > processed_df["price"])
    )

    processed_df.loc[
        valid_discount,
        "discount_percentage"
    ] = (
        (
            processed_df.loc[valid_discount, "old_price"] -
            processed_df.loc[valid_discount, "price"]
        ) /
        processed_df.loc[valid_discount, "old_price"]
    ) * 100

    print("Furniture preprocessing completed.")
    print("Processed furniture shape:", processed_df.shape)

    return processed_df


if __name__ == "__main__":

    from data_loader import load_furniture_data

    raw_furniture = load_furniture_data()

    furniture = preprocess_furniture_data(
        raw_furniture
    )

    print("\nFurniture preview:")
    print(
        furniture[
            [
                "product_row_id",
                "name",
                "category",
                "price",
                "depth",
                "height",
                "width"
            ]
        ].head()
    )

    print("\nRemaining missing dimensions:")
    print(furniture[DIMENSION_COLUMNS].isna().sum())

    print("\nFurniture preprocessing test completed.")

print("Furniture preprocessing module initialized successfully.")
