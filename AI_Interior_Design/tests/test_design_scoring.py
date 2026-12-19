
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

from src.design_scoring import (
    calculate_design_compatibility
)


def test_design_scoring():

    print("\nLoading datasets...")

    raw_interiors = load_interior_data()
    raw_furniture = load_furniture_data()

    interiors = preprocess_interior_data(raw_interiors)
    furniture = preprocess_furniture_data(raw_furniture)

    print("\nBuilding furniture feature matrix...")

    features, artifacts = build_furniture_feature_matrix(
        furniture
    )

    print("Feature matrix:", features.shape)

    # Test 1: Full compatibility scoring.
    print("\nTEST 1: Full design compatibility scoring")

    selected_interior = interiors.iloc[0]

    recommendations = calculate_design_compatibility(
        interior_row=selected_interior,
        furniture_df=furniture,
        furniture_artifacts=artifacts,
        max_price=furniture["price"].max(),
        top_n=5
    )

    print("\nRecommendations:")
    print(recommendations)

    if not recommendations.empty:

        assert recommendations[
            "design_compatibility_score"
        ].between(0, 100).all()

        assert recommendations[
            "semantic_score"
        ].between(0, 100).all()

        assert recommendations[
            "style_score"
        ].between(0, 100).all()

        assert recommendations[
            "material_score"
        ].between(0, 100).all()

        assert recommendations[
            "budget_score"
        ].between(0, 100).all()

    # Test 2: Budget filtering.
    print("\nTEST 2: Budget filtering")

    budget = furniture["price"].median()

    budget_results = calculate_design_compatibility(
        interior_row=selected_interior,
        furniture_df=furniture,
        furniture_artifacts=artifacts,
        max_price=budget,
        top_n=5
    )

    if not budget_results.empty:
        assert (
            budget_results["price"] <= budget
        ).all()

    # Test 3: Category filtering.
    print("\nTEST 3: Category filtering")

    selected_category = furniture.iloc[0]["category"]

    category_results = calculate_design_compatibility(
        interior_row=selected_interior,
        furniture_df=furniture,
        furniture_artifacts=artifacts,
        category=selected_category,
        top_n=5
    )

    if not category_results.empty:
        assert all(
            category_results["category"] == selected_category
        )

    # Test 4: Online availability.
    print("\nTEST 4: Online availability")

    online_results = calculate_design_compatibility(
        interior_row=selected_interior,
        furniture_df=furniture,
        furniture_artifacts=artifacts,
        online_only=True,
        top_n=5
    )

    if not online_results.empty:
        assert online_results["sellable_online"].all()

    print("\nALL DESIGN SCORING TESTS COMPLETED.")


if __name__ == "__main__":
    test_design_scoring()


print("Design scoring tests initialized successfully.")
