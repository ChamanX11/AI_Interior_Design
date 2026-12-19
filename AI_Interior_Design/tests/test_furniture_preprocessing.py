
from src.data_loader import load_furniture_data
from src.furniture_preprocessing import (
    preprocess_furniture_data
)


def test_furniture_preprocessing():

    raw_data = load_furniture_data()

    processed_data = preprocess_furniture_data(
        raw_data
    )

    assert not processed_data.empty

    assert "product_row_id" in processed_data.columns

    assert "search_text" in processed_data.columns

    assert "dimension_volume" in processed_data.columns

    assert processed_data["price"].notna().all()

    assert processed_data["price"].gt(0).all()

    assert processed_data[
        ["depth", "height", "width"]
    ].notna().all().all()

    assert processed_data["product_row_id"].is_unique

    print("\nAll furniture preprocessing tests passed.")

    print("\nFinal furniture shape:")
    print(processed_data.shape)

    print("\nFurniture categories:")
    print(processed_data["category"].nunique())

    print("\nTest completed successfully.")


if __name__ == "__main__":
    test_furniture_preprocessing()

print("Furniture preprocessing test module initialized.")
