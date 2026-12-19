
from data_loader import load_interior_data
from preprocessing import preprocess_interior_data

from color_intelligence import (
    extract_hex_colors,
    hex_to_rgb,
    rgb_to_lab,
    delta_e_cie76,
    analyze_palette,
    compare_color_palettes,
    create_color_analysis_table
)


def test_color_intelligence():

    print("\nTEST 1: Extract hexadecimal colours")

    colors = extract_hex_colors(
        "#D8C3A5, #A3B18A, #6B705C"
    )

    print("Extracted colours:", colors)

    assert len(colors) == 3

    print("\nTEST 2: Hexadecimal to RGB")

    rgb = hex_to_rgb("#FFFFFF")

    print("RGB:", rgb)

    assert rgb == (255, 255, 255)

    print("\nTEST 3: RGB to CIELAB")

    lab = rgb_to_lab((255, 255, 255))

    print("CIELAB:", lab)

    assert abs(lab[0] - 100) < 0.1

    print("\nTEST 4: Delta E calculation")

    distance = delta_e_cie76(
        (50, 0, 0),
        (50, 10, 0)
    )

    print("Colour distance:", distance)

    assert distance == 10.0

    print("\nTEST 5: Interior palette analysis")

    palette = analyze_palette(
        "#D8C3A5, #A3B18A, #6B705C"
    )

    print(palette)

    assert palette["color_count"] == 3
    assert palette["average_lab"] is not None

    print("\nTEST 6: Palette comparison")

    comparison = compare_color_palettes(
        "#D8C3A5, #A3B18A",
        "#C6B58A, #87936D"
    )

    print(comparison)

    assert 0 <= comparison[
        "color_similarity_score"
    ] <= 100

    print("\nTEST 7: Analyze actual interior dataset")

    raw_data = load_interior_data()

    interiors = preprocess_interior_data(raw_data)

    color_table = create_color_analysis_table(
        interiors
    )

    print("\nColour analysis preview:")
    print(color_table.head())

    assert len(color_table) == len(interiors)

    assert "average_lab" in color_table.columns

    print("\nALL COLOUR INTELLIGENCE TESTS COMPLETED.")


if __name__ == "__main__":
    test_color_intelligence()


print("Colour intelligence tests initialized successfully.")
