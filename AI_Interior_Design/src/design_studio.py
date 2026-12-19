
import re
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def safe_text(value):
    """Convert missing or invalid values into clean text."""

    if value is None or pd.isna(value):
        return ""

    return re.sub(r"\s+", " ", str(value)).strip().lower()


def build_interior_text(row):
    """Create a searchable profile for an interior design record."""

    columns = [
        "style_tags",
        "design_description",
        "user_preference",
        "material_type",
        "color_palette",
    ]

    return " ".join(
        safe_text(row.get(column, ""))
        for column in columns
    )


def build_product_text(row):
    """Create a searchable profile for a furniture catalogue product."""

    columns = [
        "name",
        "category",
        "short_description",
        "designer",
    ]

    return " ".join(
        safe_text(row.get(column, ""))
        for column in columns
    )


def prepare_vectorizer(interior_profiles, furniture_profiles, brief):
    """Fit one shared text space for cross-domain comparison."""

    corpus = (
        [safe_text(brief)]
        + interior_profiles
        + furniture_profiles
    )

    vectorizer = TfidfVectorizer(
        max_features=5000,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
    )

    matrix = vectorizer.fit_transform(corpus)

    return vectorizer, matrix


def calculate_budget_fit(price, max_item_price):
    """
    Calculate a transparent budget-fit score.

    Products over the maximum item price are filtered out separately.
    Lower-priced eligible products receive a higher affordability score.
    """

    if max_item_price is None or max_item_price <= 0:
        return 100.0

    if price is None or pd.isna(price) or price <= 0:
        return 0.0

    return float(
        min(100.0, (max_item_price / price) * 100.0)
    )


def recommend_room_concept(
    interior_df,
    furniture_df,
    design_brief,
    preferred_style=None,
    preferred_material=None,
    category=None,
    max_item_price=None,
    online_only=False,
    top_n=8,
):
    """
    Generate an integrated interior and furniture recommendation.

    The engine:
    1. Finds relevant interior inspiration.
    2. Builds a design context from the best matching interior.
    3. Ranks actual furniture catalogue products.
    4. Applies category, price and online availability filters.
    5. Returns ranked recommendations and a summary report.

    max_item_price is a per-product price limit, not a complete-room budget.
    """

    if not design_brief or not design_brief.strip():
        raise ValueError("Please provide a design brief.")

    if interior_df.empty:
        raise ValueError("Interior dataset is empty.")

    if furniture_df.empty:
        raise ValueError("Furniture dataset is empty.")

    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    if max_item_price is not None and max_item_price < 0:
        raise ValueError("Maximum item price cannot be negative.")

    interiors = interior_df.reset_index(drop=True).copy()
    products = furniture_df.reset_index(drop=True).copy()

    interiors["_profile"] = interiors.apply(
        build_interior_text,
        axis=1
    )

    products["_profile"] = products.apply(
        build_product_text,
        axis=1
    )

    brief = safe_text(design_brief)

    if preferred_style:
        brief += " " + safe_text(preferred_style)

    if preferred_material:
        brief += " " + safe_text(preferred_material)

    interior_profiles = interiors["_profile"].tolist()
    furniture_profiles = products["_profile"].tolist()

    vectorizer, matrix = prepare_vectorizer(
        interior_profiles,
        furniture_profiles,
        brief
    )

    brief_vector = matrix[0:1]

    interior_start = 1
    furniture_start = interior_start + len(interiors)

    interior_matrix = matrix[
        interior_start:furniture_start
    ]

    furniture_matrix = matrix[
        furniture_start:
    ]

    # --------------------------------------------------------
    # STEP 1: RANK INTERIOR INSPIRATION
    # --------------------------------------------------------

    interior_similarities = cosine_similarity(
        brief_vector,
        interior_matrix
    ).flatten()

    interiors["interior_similarity"] = interior_similarities

    interiors["interior_score"] = (
        interiors["interior_similarity"] * 100
    ).round(2)

    if preferred_style and "style_tags" in interiors.columns:

        style_match = (
            interiors["style_tags"]
            .apply(safe_text)
            .str.contains(
                re.escape(safe_text(preferred_style)),
                regex=True
            )
        )

        interiors["interior_score"] += (
            style_match.astype(float) * 10
        )

    if preferred_material and "material_type" in interiors.columns:

        material_match = (
            interiors["material_type"]
            .apply(safe_text)
            .str.contains(
                re.escape(safe_text(preferred_material)),
                regex=True
            )
        )

        interiors["interior_score"] += (
            material_match.astype(float) * 8
        )

    interiors = interiors.sort_values(
        "interior_score",
        ascending=False
    )

    interior_recommendations = interiors.head(5).copy()

    best_interior = interior_recommendations.iloc[0]

    selected_interior_profile = best_interior["_profile"]

    # --------------------------------------------------------
    # STEP 2: BUILD THE FINAL DESIGN CONTEXT
    # --------------------------------------------------------

    design_context = (
        brief + " " + selected_interior_profile
    )

    context_vector = vectorizer.transform(
        [design_context]
    )

    # --------------------------------------------------------
    # STEP 3: FILTER REAL FURNITURE PRODUCTS
    # --------------------------------------------------------

    products["price"] = pd.to_numeric(
        products["price"],
        errors="coerce"
    )

    products = products[
        products["price"].notna()
        & (products["price"] > 0)
    ].copy()

    if category:
        products = products[
            products["category"].apply(safe_text)
            == safe_text(category)
        ]

    if max_item_price is not None:
        products = products[
            products["price"] <= max_item_price
        ]

    if online_only and "sellable_online" in products.columns:

        online_values = (
            products["sellable_online"]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        products = products[
            online_values.isin(["true", "1", "yes"])
        ]

    if products.empty:

        return {
            "interior_recommendations": interior_recommendations.drop(
                columns=["_profile"],
                errors="ignore"
            ),
            "furniture_recommendations": pd.DataFrame(),
            "selected_interior": best_interior.drop(
                labels=["_profile"],
                errors="ignore"
            ).to_dict(),
            "report": {
                "status": "no_matching_products",
                "design_brief": design_brief,
                "products_found": 0,
                "message": (
                    "No furniture products matched the selected filters."
                ),
            },
        }

    # --------------------------------------------------------
    # STEP 4: CALCULATE CROSS-DOMAIN SIMILARITY
    # --------------------------------------------------------

    product_positions = products.index.to_numpy()

    product_vectors = furniture_matrix[
        product_positions
    ]

    similarities = cosine_similarity(
        context_vector,
        product_vectors
    ).flatten()

    products["semantic_similarity"] = similarities

    products["semantic_score"] = (
        products["semantic_similarity"] * 100
    ).round(2)

    # --------------------------------------------------------
    # STEP 5: CALCULATE BUDGET FIT AND FINAL SCORE
    # --------------------------------------------------------

    products["budget_score"] = products["price"].apply(
        lambda price: calculate_budget_fit(
            price,
            max_item_price
        )
    )

    if max_item_price is None:

        products["compatibility_score"] = (
            products["semantic_score"]
        )

    else:

        products["compatibility_score"] = (
            products["semantic_score"] * 0.85
            + products["budget_score"] * 0.15
        )

    products["compatibility_score"] = (
        products["compatibility_score"]
        .clip(0, 100)
        .round(2)
    )

    # --------------------------------------------------------
    # STEP 6: PREPARE PRODUCT RESULTS
    # --------------------------------------------------------

    products = products.sort_values(
        by=[
            "compatibility_score",
            "semantic_score",
        ],
        ascending=False
    )

    result_columns = [
        "product_row_id",
        "item_id",
        "name",
        "category",
        "price",
        "designer",
        "short_description",
        "depth",
        "height",
        "width",
        "link",
        "semantic_score",
        "budget_score",
        "compatibility_score",
    ]

    result_columns = [
        column
        for column in result_columns
        if column in products.columns
    ]

    furniture_recommendations = (
        products[result_columns]
        .head(top_n)
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # STEP 7: GENERATE DESIGN REPORT
    # --------------------------------------------------------

    report = {
        "status": "success",
        "design_brief": design_brief,
        "selected_style": preferred_style or "Not specified",
        "selected_material": preferred_material or "Not specified",
        "selected_category": category or "All categories",
        "maximum_item_price": max_item_price,
        "interior_matches": len(interior_recommendations),
        "products_found": len(furniture_recommendations),
        "average_compatibility": round(
            furniture_recommendations[
                "compatibility_score"
            ].mean(),
            2
        ),
        "estimated_selected_product_cost": round(
            furniture_recommendations["price"].sum(),
            2
        ),
        "best_interior_score": round(
            float(best_interior["interior_score"]),
            2
        ),
    }

    return {
        "interior_recommendations": interior_recommendations.drop(
            columns=["_profile"],
            errors="ignore"
        ),
        "furniture_recommendations": furniture_recommendations,
        "selected_interior": best_interior.drop(
            labels=["_profile"],
            errors="ignore"
        ).to_dict(),
        "report": report,
    }


print("Integrated AI design studio engine initialized successfully.")
