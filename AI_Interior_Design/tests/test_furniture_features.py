
from src.data_loader import load_furniture_data

from src.furniture_preprocessing import (
    preprocess_furniture_data
)

from src.furniture_features import (
    build_furniture_feature_matrix
)


def test_furniture_features():

    raw_data = load_furniture_data()

    processed_data = preprocess_furniture_data(
        raw_data
    )

    features, artifacts = build_furniture_feature_matrix(
        processed_data
    )

    # Check feature matrix.
    assert features.shape[0] == len(processed_data)

    assert features.shape[1] > 0

    assert features.nnz > 0

    # Check fitted machine-learning components.
    assert "text_vectorizer" in artifacts

    assert "categorical_encoder" in artifacts

    assert "numerical_scaler" in artifacts

    # Check product alignment.
    assert len(processed_data["product_row_id"]) == features.shape[0]

    print("\nFurniture feature tests passed.")

    print("\nNumber of furniture products:")
    print(features.shape[0])

    print("\nTotal generated features:")
    print(features.shape[1])

    print("\nNon-zero feature values:")
    print(features.nnz)

    print("\nFurniture feature engineering test completed.")


if __name__ == "__main__":
    test_furniture_features()

print("Furniture feature test module initialized.")
