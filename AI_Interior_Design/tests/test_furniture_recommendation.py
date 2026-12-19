
from src.data_loader import load_furniture_data
from src.furniture_preprocessing import preprocess_furniture_data
from src.furniture_features import build_furniture_feature_matrix

from src.furniture_recommendation import (
    recommend_furniture,
    recommend_similar_products
)


def test_furniture_recommendations():

    print("\nLoading furniture dataset...")

    raw_data = load_furniture_data()

    furniture_data = preprocess_furniture_data(
        raw_data
    )

    print("\nBuilding furniture features...")

    features, artifacts = build_furniture_feature_matrix(
        furniture_data
    )

    print("Feature matrix shape:", features.shape)

    # Test 1: Search using a real product name.
    query = furniture_data.iloc[0]["name"]

    print("\nTEST 1: Text-based recommendations")

    recommendations = recommend_furniture(
        furniture_df=furniture_data,
        artifacts=artifacts,
        user_query=query,
        top_n=5
    )

    print(recommendations)

    assert len(recommendations) > 0
    assert "recommendation_score" in recommendations.columns

    # Test 2: Category filtering.
    print("\nTEST 2: Category filtering")

    selected_category = furniture_data.iloc[0]["category"]

    category_results = recommend_furniture(
        furniture_df=furniture_data,
        artifacts=artifacts,
        user_query=query,
        category=selected_category,
        top_n=5
    )

    if not category_results.empty:
        assert all(
            category_results["category"] == selected_category
        )

    # Test 3: Budget filtering.
    print("\nTEST 3: Budget filtering")

    min_budget = furniture_data["price"].min()
    max_budget = furniture_data["price"].max()

    budget_results = recommend_furniture(
        furniture_df=furniture_data,
        artifacts=artifacts,
        user_query=query,
        min_price=min_budget,
        max_price=max_budget,
        top_n=5
    )

    if not budget_results.empty:
        assert budget_results["price"].between(
            min_budget,
            max_budget
        ).all()

    # Test 4: Similar product recommendations.
    print("\nTEST 4: Similar product recommendations")

    selected_product = furniture_data.iloc[0]["product_row_id"]

    similar_products = recommend_similar_products(
        furniture_df=furniture_data,
        artifacts=artifacts,
        product_row_id=selected_product,
        top_n=5
    )

    print(similar_products)

    assert selected_product not in (
        similar_products["product_row_id"].values
    )

    print("\nALL FURNITURE RECOMMENDATION TESTS COMPLETED.")


if __name__ == "__main__":
    test_furniture_recommendations()


print("Furniture recommendation tests initialized successfully.")
