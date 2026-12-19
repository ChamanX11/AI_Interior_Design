
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def validate_price_range(min_price=None, max_price=None):
    """Validate the user's budget range."""

    if min_price is not None and min_price < 0:
        raise ValueError("Minimum price cannot be negative.")

    if max_price is not None and max_price < 0:
        raise ValueError("Maximum price cannot be negative.")

    if (
        min_price is not None
        and max_price is not None
        and min_price > max_price
    ):
        raise ValueError("Minimum price cannot exceed maximum price.")


def recommend_furniture(
    furniture_df,
    artifacts,
    user_query="",
    category=None,
    min_price=None,
    max_price=None,
    online_only=False,
    top_n=5
):
    """
    Recommend real furniture products using TF-IDF
    text similarity and catalogue filters.
    """

    if furniture_df.empty:
        raise ValueError("Furniture dataset is empty.")

    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    validate_price_range(min_price, max_price)

    required_columns = [
        "product_row_id",
        "search_text",
        "name",
        "category",
        "price"
    ]

    missing = [
        column for column in required_columns
        if column not in furniture_df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    vectorizer = artifacts.get("text_vectorizer")

    if vectorizer is None:
        raise ValueError(
            "Text vectorizer not found in furniture artifacts."
        )

    # Start with the complete furniture catalogue.
    candidates = furniture_df.copy()

    # Apply category filter.
    if category and category != "All":
        candidates = candidates[
            candidates["category"] == category
        ]

    # Apply minimum budget.
    if min_price is not None:
        candidates = candidates[
            candidates["price"] >= min_price
        ]

    # Apply maximum budget.
    if max_price is not None:
        candidates = candidates[
            candidates["price"] <= max_price
        ]

    # Apply online availability filter.
    if online_only:
        candidates = candidates[
            candidates["sellable_online"] == True
        ]

    if candidates.empty:
        print("No products match the selected filters.")
        return candidates

    # Convert user requirements into TF-IDF features.
    user_query = str(user_query).strip()

    if not user_query:
        raise ValueError(
            "Please enter a furniture search description."
        )

    query_vector = vectorizer.transform([user_query])

    if query_vector.nnz == 0:
        print("No matching vocabulary found for this query.")
        return pd.DataFrame()

    # Transform actual product descriptions.
    product_vectors = vectorizer.transform(
        candidates["search_text"].fillna("").astype(str)
    )

    # Calculate cosine similarity.
    similarities = cosine_similarity(
        query_vector,
        product_vectors
    ).flatten()

    candidates = candidates.copy()

    candidates["recommendation_score"] = similarities

    # Remove products with no textual similarity.
    candidates = candidates[
        candidates["recommendation_score"] > 0
    ]

    if candidates.empty:
        print("No relevant products found.")
        return candidates

    # Rank products from highest to lowest similarity.
    candidates = candidates.sort_values(
        by=["recommendation_score", "price"],
        ascending=[False, True]
    )

    # Add recommendation explanations.
    candidates["recommendation_reason"] = (
        "Matched with your furniture search description."
    )

    result_columns = [
        "product_row_id",
        "item_id",
        "name",
        "category",
        "price",
        "recommendation_score",
        "recommendation_reason"
    ]

    # Include useful catalogue details when available.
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
            result_columns.append(column)

    recommendations = candidates[
        result_columns
    ].head(top_n).reset_index(drop=True)

    print(
        f"Generated {len(recommendations)} furniture recommendations."
    )

    return recommendations


def recommend_similar_products(
    furniture_df,
    artifacts,
    product_row_id,
    top_n=5
):
    """
    Find products similar to a selected catalogue product.
    """

    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    if product_row_id not in furniture_df["product_row_id"].values:
        raise ValueError("Selected product was not found.")

    vectorizer = artifacts.get("text_vectorizer")

    if vectorizer is None:
        raise ValueError("Furniture text vectorizer is missing.")

    product_vectors = vectorizer.transform(
        furniture_df["search_text"].fillna("").astype(str)
    )

    selected_index = furniture_df.index[
        furniture_df["product_row_id"] == product_row_id
    ][0]

    selected_vector = vectorizer.transform([
        furniture_df.loc[selected_index, "search_text"]
    ])

    similarities = cosine_similarity(
        selected_vector,
        product_vectors
    ).flatten()

    results = furniture_df.copy()

    results["recommendation_score"] = similarities

    # Exclude the selected product itself.
    results = results[
        results["product_row_id"] != product_row_id
    ]

    results = results[
        results["recommendation_score"] > 0
    ]

    results = results.sort_values(
        "recommendation_score",
        ascending=False
    )

    columns = [
        "product_row_id",
        "name",
        "category",
        "price",
        "recommendation_score"
    ]

    if "link" in results.columns:
        columns.append("link")

    recommendations = results[
        columns
    ].head(top_n).reset_index(drop=True)

    print(
        f"Found {len(recommendations)} similar products."
    )

    return recommendations


print("Furniture recommendation engine initialized successfully.")
