
from src.data_loader import (
    load_interior_data,
    load_furniture_data
)

from src.preprocessing import preprocess_interior_data

from src.furniture_preprocessing import (
    preprocess_furniture_data
)

from src.furniture_features import (
    build_furniture_feature_matrix
)

from src.compatibility_engine import (
    recommend_compatible_furniture,
    recommend_for_multiple_interiors
)


def test_compatibility_engine():

    print("\nLoading both datasets...")

    raw_interiors = load_interior_data()
    raw_furniture = load_furniture_data()

    interiors = preprocess_interior_data(
        raw_interiors
    )

    furniture = preprocess_furniture_data(
        raw_furniture
    )

    print("\nBuilding furniture feature pipeline...")

    furniture_features, furniture_artifacts = (
        build_furniture_feature_matrix(furniture)
    )

    print(
        "Furniture feature matrix:",
        furniture_features.shape
    )

    # TEST 1: Single interior recommendation.
    print("\nTEST 1: Single interior compatibility")

    selected_interior = interiors.iloc[0]

    recommendations = recommend_compatible_furniture(
        interior_row=selected_interior,
        furniture_df=furniture,
        furniture_artifacts=furniture_artifacts,
        top_n=5
    )

    print("\nSelected interior:")
    print(
        selected_interior[
            [
                "style_tags",
                "material_type",
                "design_description"
            ]
        ]
    )

    print("\nRecommended furniture:")
    print(recommendations)

    assert isinstance(recommendations, type(furniture.head(0)))

    if not recommendations.empty:
        assert "compatibility_score" in recommendations.columns

        assert recommendations["compatibility_score"].between(
            0, 100
        ).all()

    # TEST 2: Category-based compatibility.
    print("\nTEST 2: Category filtering")

    selected_category = furniture.iloc[0]["category"]

    category_results = recommend_compatible_furniture(
        interior_row=selected_interior,
        furniture_df=furniture,
        furniture_artifacts=furniture_artifacts,
        category=selected_category,
        top_n=5
    )

    if not category_results.empty:
        assert all(
            category_results["category"] == selected_category
        )

    # TEST 3: Budget filtering.
    print("\nTEST 3: Budget filtering")

    minimum_price = furniture["price"].min()
    maximum_price = furniture["price"].max()

    budget_results = recommend_compatible_furniture(
        interior_row=selected_interior,
        furniture_df=furniture,
        furniture_artifacts=furniture_artifacts,
        min_price=minimum_price,
        max_price=maximum_price,
        top_n=5
    )

    if not budget_results.empty:
        assert budget_results["price"].between(
            minimum_price,
            maximum_price
        ).all()

    # TEST 4: Multiple interior recommendations.
    print("\nTEST 4: Multiple interior recommendations")

    sample_interiors = interiors.head(5)

    multiple_results = recommend_for_multiple_interiors(
        interior_df=sample_interiors,
        furniture_df=furniture,
        furniture_artifacts=furniture_artifacts,
        top_n=3
    )

    print("\nMultiple interior results:")
    print(multiple_results.head(10))

    if not multiple_results.empty:
        assert "interior_id" in multiple_results.columns
        assert "interior_style" in multiple_results.columns

    print("\nALL COMPATIBILITY TESTS COMPLETED.")


if __name__ == "__main__":
    test_compatibility_engine()


print("Compatibility engine tests initialized successfully.")
