
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from .compatibility_engine import build_interior_profile


def calculate_text_similarity(vectorizer, query, product_text):
    """
    Calculate cosine similarity between a query and
    a collection of furniture product descriptions.
    """

    query = str(query).strip()

    if not query:
        return [0.0] * len(product_text)

    query_vector = vectorizer.transform([query])

    if query_vector.nnz == 0:
        return [0.0] * len(product_text)

    product_vectors = vectorizer.transform(
        pd.Series(product_text).fillna("").astype(str)
    )

    scores = cosine_similarity(
        query_vector,
        product_vectors
    ).flatten()

    return scores.tolist()


def calculate_budget_affordability(
    prices,
    max_price
):
    """
    Higher score means the product is more affordable
    relative to the selected maximum budget.
    """

    if max_price is None or max_price <= 0:
        return [None] * len(prices)

    scores = []

    for price in prices:
        if price <= max_price:
            score = (
                (max_price - price) / max_price
            ) * 100
        else:
            score = 0.0

        scores.append(max(0.0, min(100.0, score)))

    return scores


def calculate_design_compatibility(
    interior_row,
    furniture_df,
    furniture_artifacts,
    max_price=None,
    min_price=None,
    category=None,
    online_only=False,
    top_n=5
):
    """
    Calculate a multi-component design compatibility score.

    The score is a ranking heuristic, not a validated
    measure of aesthetic quality.
    """

    if furniture_df.empty:
        raise ValueError("Furniture dataset is empty.")

    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    if min_price is not None and min_price < 0:
        raise ValueError("Minimum price cannot be negative.")

    if max_price is not None and max_price <= 0:
        raise ValueError("Maximum price must be positive.")

    if (
        min_price is not None
        and max_price is not None
        and min_price > max_price
    ):
        raise ValueError("Minimum price cannot exceed maximum price.")

    vectorizer = furniture_artifacts.get("text_vectorizer")

    if vectorizer is None:
        raise ValueError("Furniture text vectorizer is missing.")

    required_columns = [
        "search_text",
        "price",
        "name",
        "category"
    ]

    missing = [
        column for column in required_columns
        if column not in furniture_df.columns
    ]

    if missing:
        raise ValueError(f"Missing furniture columns: {missing}")

    # Apply product filters first.
    candidates = furniture_df.copy()

    if category and category != "All":
        candidates = candidates[
            candidates["category"] == category
        ]

    if min_price is not None:
        candidates = candidates[
            candidates["price"] >= min_price
        ]

    if max_price is not None:
        candidates = candidates[
            candidates["price"] <= max_price
        ]

    if online_only:
        candidates = candidates[
            candidates["sellable_online"] == True
        ]

    if candidates.empty:
        print("No products satisfy the selected filters.")
        return candidates

    # Extract actual interior attributes.
    interior_profile = build_interior_profile(interior_row)

    style = str(
        interior_row.get("style_tags", "")
    ).strip()

    material = str(
        interior_row.get("material_type", "")
    ).strip()

    if not interior_profile:
        raise ValueError("Interior profile is empty.")

    product_text = candidates["search_text"].fillna("")

    # Component 1: Overall semantic relevance.
    semantic_scores = calculate_text_similarity(
        vectorizer,
        interior_profile,
        product_text
    )

    # Component 2: Style relevance.
    style_scores = calculate_text_similarity(
        vectorizer,
        style,
        product_text
    )

    # Component 3: Material relevance.
    material_scores = calculate_text_similarity(
        vectorizer,
        material,
        product_text
    )

    # Component 4: Budget affordability.
    budget_scores = calculate_budget_affordability(
        candidates["price"].tolist(),
        max_price
    )

    candidates["semantic_score"] = [
        score * 100 for score in semantic_scores
    ]

    candidates["style_score"] = [
        score * 100 for score in style_scores
    ]

    candidates["material_score"] = [
        score * 100 for score in material_scores
    ]

    candidates["budget_score"] = budget_scores

    # Activate only components with available inputs.
    weights = {
        "semantic_score": 0.50,
        "style_score": 0.20,
        "material_score": 0.20,
        "budget_score": 0.10
    }

    active_weights = {
        "semantic_score": weights["semantic_score"],
        "style_score": weights["style_score"],
        "material_score": weights["material_score"]
    }

    if max_price is not None:
        active_weights["budget_score"] = weights["budget_score"]

    total_weight = sum(active_weights.values())

    # Calculate normalized weighted compatibility.
    combined_scores = []

    for index in candidates.index:

        score = 0.0

        for component, weight in active_weights.items():

            component_value = candidates.loc[
                index, component
            ]

            if pd.notna(component_value):
                score += (
                    float(component_value) * weight
                )

        combined_scores.append(
            score / total_weight
        )

    candidates["design_compatibility_score"] = (
        combined_scores
    )

    # Sort the final recommendations.
    candidates = candidates.sort_values(
        by=[
            "design_compatibility_score",
            "semantic_score"
        ],
        ascending=False
    )

    candidates["scoring_method"] = (
        "Weighted semantic, style, material and affordability scores."
    )

    output_columns = [
        "product_row_id",
        "item_id",
        "name",
        "category",
        "price",
        "semantic_score",
        "style_score",
        "material_score",
        "budget_score",
        "design_compatibility_score",
        "scoring_method"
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
        "scored design recommendations."
    )

    return recommendations

print("Intelligent design scoring module initialized successfully.")
