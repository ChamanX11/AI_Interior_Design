
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def build_interior_profile(interior_row):
    """
    Convert one interior design record into a
    searchable preference profile.
    """

    description = str(
        interior_row.get("design_description", "")
    )

    preference = str(
        interior_row.get("user_preference", "")
    )

    style = str(
        interior_row.get("style_tags", "")
    )

    material = str(
        interior_row.get("material_type", "")
    )

    profile = (
        f"{description} "
        f"{preference} "
        f"{style} "
        f"{material}"
    )

    return profile.strip()


def build_furniture_profile(furniture_row):
    """
    Build a product profile using actual catalogue fields.
    """

    name = str(furniture_row.get("name", ""))

    category = str(furniture_row.get("category", ""))

    description = str(
        furniture_row.get("short_description", "")
    )

    designer = str(
        furniture_row.get("designer", "")
    )

    return (
        f"{name} {category} {description} {designer}"
    ).strip()


def recommend_compatible_furniture(
    interior_row,
    furniture_df,
    furniture_artifacts,
    category=None,
    min_price=None,
    max_price=None,
    online_only=False,
    top_n=5
):
    """
    Recommend real furniture products based on
    semantic compatibility with an interior record.

    Compatibility is based on text similarity.
    It is not a verified aesthetic or visual match.
    """

    if furniture_df.empty:
        raise ValueError("Furniture dataset is empty.")

    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    if min_price is not None and min_price < 0:
        raise ValueError("Minimum price cannot be negative.")

    if max_price is not None and max_price < 0:
        raise ValueError("Maximum price cannot be negative.")

    if (
        min_price is not None
        and max_price is not None
        and min_price > max_price
    ):
        raise ValueError("Invalid price range.")

    vectorizer = furniture_artifacts.get("text_vectorizer")

    if vectorizer is None:
        raise ValueError("Furniture text vectorizer is missing.")

    # Build the interior's text profile.
    interior_profile = build_interior_profile(interior_row)

    if not interior_profile.strip():
        raise ValueError("Interior profile is empty.")

    # Start with all real furniture records.
    candidates = furniture_df.copy()

    # Apply optional product category filter.
    if category and category != "All":
        candidates = candidates[
            candidates["category"] == category
        ]

    # Apply budget constraints.
    if min_price is not None:
        candidates = candidates[
            candidates["price"] >= min_price
        ]

    if max_price is not None:
        candidates = candidates[
            candidates["price"] <= max_price
        ]

    # Apply online availability constraint.
    if online_only:
        candidates = candidates[
            candidates["sellable_online"] == True
        ]

    if candidates.empty:
        print("No furniture products match these filters.")
        return candidates

    # Transform the interior profile.
    interior_vector = vectorizer.transform([
        interior_profile
    ])

    if interior_vector.nnz == 0:
        print("Interior profile has no matching vocabulary.")
        return pd.DataFrame()

    # Build furniture text profiles.
    furniture_profiles = candidates.apply(
        build_furniture_profile,
        axis=1
    )

    furniture_vectors = vectorizer.transform(
        furniture_profiles
    )

    # Calculate cross-domain semantic similarity.
    compatibility_scores = cosine_similarity(
        interior_vector,
        furniture_vectors
    ).flatten()

    candidates = candidates.copy()

    candidates["compatibility_score"] = (
        compatibility_scores * 100
    )

    # Remove zero-similarity results.
    candidates = candidates[
        candidates["compatibility_score"] > 0
    ]

    if candidates.empty:
        print("No semantically compatible products found.")
        return candidates

    # Rank candidates.
    candidates = candidates.sort_values(
        by=["compatibility_score", "price"],
        ascending=[False, True]
    )

    candidates["compatibility_reason"] = (
        "Ranked by textual similarity to the interior profile."
    )

    output_columns = [
        "product_row_id",
        "item_id",
        "name",
        "category",
        "price",
        "compatibility_score",
        "compatibility_reason"
    ]

    optional_columns = [
        "short_description",
        "designer",
        "depth",
        "height",
        "width",
        "sellable_online",
        "link",
        "other_colors"
    ]

    for column in optional_columns:
        if column in candidates.columns:
            output_columns.append(column)

    recommendations = candidates[
        output_columns
    ].head(top_n).reset_index(drop=True)

    print(
        f"Generated {len(recommendations)} "
        "cross-domain furniture recommendations."
    )

    return recommendations


def recommend_for_multiple_interiors(
    interior_df,
    furniture_df,
    furniture_artifacts,
    top_n=5
):
    """
    Generate furniture recommendations for every
    interior design record.
    """

    all_recommendations = []

    for _, interior_row in interior_df.iterrows():

        recommendations = recommend_compatible_furniture(
            interior_row=interior_row,
            furniture_df=furniture_df,
            furniture_artifacts=furniture_artifacts,
            top_n=top_n
        )

        if recommendations.empty:
            continue

        interior_id = interior_row.get(
            "Image_id",
            "unknown"
        )

        recommendations["interior_id"] = interior_id

        recommendations["interior_style"] = (
            interior_row.get("style_tags", "unknown")
        )

        all_recommendations.append(recommendations)

    if not all_recommendations:
        return pd.DataFrame()

    combined = pd.concat(
        all_recommendations,
        ignore_index=True
    )

    print(
        "Multiple-interior recommendation generation completed."
    )

    return combined


print("Cross-domain compatibility engine initialized successfully.")
