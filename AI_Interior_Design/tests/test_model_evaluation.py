
from src.data_loader import (
    load_interior_data,
    load_furniture_data
)

from src.preprocessing import preprocess_interior_data

from src.feature_engineering import build_feature_matrix

from src.furniture_preprocessing import (
    preprocess_furniture_data
)

from src.furniture_features import (
    build_furniture_feature_matrix
)

from src.model_evaluation import (
    reduce_features_for_evaluation,
    evaluate_clustering_model,
    compare_kmeans_models,
    evaluate_recommendation_results,
    create_evaluation_report
)

from src.design_scoring import (
    calculate_design_compatibility
)


def test_model_evaluation():

    print("\n========== INTERIOR MODEL EVALUATION ==========")

    raw_interiors = load_interior_data()

    interiors = preprocess_interior_data(
        raw_interiors
    )

    interior_features, interior_artifacts = (
        build_feature_matrix(interiors)
    )

    interior_reduced, interior_reducer = (
        reduce_features_for_evaluation(
            interior_features,
            n_components=20
        )
    )

    from sklearn.cluster import KMeans

    interior_model = KMeans(
        n_clusters=4,
        random_state=42,
        n_init=10
    )

    interior_labels = interior_model.fit_predict(
        interior_reduced
    )

    interior_metrics = evaluate_clustering_model(
        interior_reduced,
        interior_labels
    )

    interior_comparison = compare_kmeans_models(
        interior_reduced,
        cluster_range=range(2, 8)
    )

    print("\nInterior K-Means comparison:")
    print(interior_comparison)

    print("\n========== FURNITURE MODEL EVALUATION ==========")

    raw_furniture = load_furniture_data()

    furniture = preprocess_furniture_data(
        raw_furniture
    )

    furniture_features, furniture_artifacts = (
        build_furniture_feature_matrix(furniture)
    )

    furniture_reduced, furniture_reducer = (
        reduce_features_for_evaluation(
            furniture_features,
            n_components=30
        )
    )

    furniture_model = KMeans(
        n_clusters=5,
        random_state=42,
        n_init=10
    )

    furniture_labels = furniture_model.fit_predict(
        furniture_reduced
    )

    furniture_metrics = evaluate_clustering_model(
        furniture_reduced,
        furniture_labels
    )

    furniture_comparison = compare_kmeans_models(
        furniture_reduced,
        cluster_range=range(2, 8)
    )

    print("\nFurniture K-Means comparison:")
    print(furniture_comparison)

    print("\n========== RECOMMENDATION EVALUATION ==========")

    selected_interior = interiors.iloc[0]

    recommendations = calculate_design_compatibility(
        interior_row=selected_interior,
        furniture_df=furniture,
        furniture_artifacts=furniture_artifacts,
        max_price=furniture["price"].max(),
        top_n=10
    )

    if not recommendations.empty:

        recommendation_metrics = (
            evaluate_recommendation_results(
                recommendations=recommendations,
                score_column="design_compatibility_score",
                catalogue_df=furniture
            )
        )

        print("\nRecommendation metrics:")
        print(recommendation_metrics)

    else:
        print("No recommendations available for diagnostics.")

    print("\n========== COMBINED EVALUATION REPORT ==========")

    evaluation_report = create_evaluation_report(
        interior_metrics,
        furniture_metrics
    )

    print(evaluation_report)

    print("\nMODEL EVALUATION TEST COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    test_model_evaluation()


print("Model evaluation tests initialized successfully.")
