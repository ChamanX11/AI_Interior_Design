
import re
import numpy as np
import pandas as pd


HEX_PATTERN = re.compile(r"#(?:[0-9a-fA-F]{6})\b")


def extract_hex_colors(palette):
    """
    Extract valid six-digit hexadecimal colours.
    """

    if pd.isna(palette):
        return []

    colors = HEX_PATTERN.findall(str(palette))

    # Normalize to uppercase and remove duplicates.
    colors = list(dict.fromkeys(
        color.upper() for color in colors
    ))

    return colors


def hex_to_rgb(hex_color):
    """
    Convert hexadecimal colour into RGB values.
    """

    hex_color = str(hex_color).strip().lstrip("#")

    if not re.fullmatch(r"[0-9a-fA-F]{6}", hex_color):
        raise ValueError(f"Invalid hexadecimal colour: {hex_color}")

    return tuple(
        int(hex_color[index:index + 2], 16)
        for index in (0, 2, 4)
    )


def rgb_to_lab(rgb):
    """
    Convert sRGB values into CIELAB using D65 white point.
    """

    rgb = np.array(rgb, dtype=float) / 255.0

    # Convert sRGB to linear RGB.
    mask = rgb > 0.04045

    rgb = np.where(
        mask,
        ((rgb + 0.055) / 1.055) ** 2.4,
        rgb / 12.92
    )

    # Linear RGB to XYZ.
    transformation = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041]
    ])

    xyz = np.dot(transformation, rgb)

    # Normalize using D65 reference white.
    reference_white = np.array([
        0.95047,
        1.00000,
        1.08883
    ])

    xyz = xyz / reference_white

    delta = 6 / 29

    def lab_function(value):
        return np.where(
            value > delta ** 3,
            np.cbrt(value),
            value / (3 * delta ** 2) + 4 / 29
        )

    transformed = lab_function(xyz)

    x, y, z = transformed

    lightness = 116 * y - 16
    a = 500 * (x - y)
    b = 200 * (y - z)

    return (
        float(lightness),
        float(a),
        float(b)
    )


def delta_e_cie76(lab1, lab2):
    """
    Calculate CIE76 colour distance.
    Lower values indicate closer colours.
    """

    return float(
        np.linalg.norm(
            np.array(lab1) - np.array(lab2)
        )
    )


def describe_color(lab):
    """
    Provide a simple descriptive colour classification.
    """

    lightness, a, b = lab

    if lightness >= 88:
        return "Very light"

    if lightness <= 18:
        return "Very dark"

    if abs(a) < 12 and abs(b) < 12:
        return "Neutral"

    if a > 12 and b > 12:
        return "Warm reddish"

    if a < -12 and b > 12:
        return "Yellow-green"

    if a < -12 and b < -12:
        return "Cool green-blue"

    if a > 12 and b < -12:
        return "Reddish purple"

    if b > 12:
        return "Warm yellow"

    if b < -12:
        return "Cool blue"

    return "Muted colour"


def analyze_palette(palette):
    """
    Analyze an interior colour palette.
    """

    hex_colors = extract_hex_colors(palette)

    if not hex_colors:
        return {
            "colors": [],
            "color_count": 0,
            "average_rgb": None,
            "average_lab": None,
            "descriptions": [],
            "pairwise_distances": []
        }

    rgb_values = [
        hex_to_rgb(color)
        for color in hex_colors
    ]

    lab_values = [
        rgb_to_lab(rgb)
        for rgb in rgb_values
    ]

    average_rgb = np.mean(
        np.array(rgb_values),
        axis=0
    )

    average_lab = np.mean(
        np.array(lab_values),
        axis=0
    )

    pairwise_distances = []

    for first_index in range(len(lab_values)):
        for second_index in range(
            first_index + 1,
            len(lab_values)
        ):
            distance = delta_e_cie76(
                lab_values[first_index],
                lab_values[second_index]
            )

            pairwise_distances.append(distance)

    return {
        "colors": hex_colors,
        "color_count": len(hex_colors),
        "average_rgb": tuple(
            round(value, 2)
            for value in average_rgb
        ),
        "average_lab": tuple(
            round(value, 2)
            for value in average_lab
        ),
        "descriptions": [
            describe_color(lab)
            for lab in lab_values
        ],
        "pairwise_distances": pairwise_distances
    }


def compare_color_palettes(
    interior_palette,
    furniture_palette
):
    """
    Compare two actual hexadecimal palettes.

    This function is ready for use when reliable
    furniture colour hex values become available.
    """

    interior_colors = extract_hex_colors(
        interior_palette
    )

    furniture_colors = extract_hex_colors(
        furniture_palette
    )

    if not interior_colors or not furniture_colors:
        raise ValueError(
            "Both palettes must contain valid hex colours."
        )

    interior_lab = [
        rgb_to_lab(hex_to_rgb(color))
        for color in interior_colors
    ]

    furniture_lab = [
        rgb_to_lab(hex_to_rgb(color))
        for color in furniture_colors
    ]

    distances = []

    for interior_color in interior_lab:
        for furniture_color in furniture_lab:

            distance = delta_e_cie76(
                interior_color,
                furniture_color
            )

            distances.append(distance)

    average_distance = float(np.mean(distances))

    # A transparent, heuristic similarity scale.
    similarity_score = max(
        0.0,
        100.0 * (1 - average_distance / 100.0)
    )

    return {
        "average_delta_e": round(average_distance, 2),
        "color_similarity_score": round(
            similarity_score, 2
        ),
        "closest_color_distance": round(
            min(distances), 2
        )
    }


def create_color_analysis_table(interior_df):
    """
    Generate colour analysis for every interior record.
    """

    results = []

    for _, row in interior_df.iterrows():

        palette = row.get("color_palette", "")

        analysis = analyze_palette(palette)

        results.append({
            "Image_id": row.get("Image_id", "unknown"),
            "style_tags": row.get("style_tags", "unknown"),
            "color_count": analysis["color_count"],
            "colors": ", ".join(analysis["colors"]),
            "average_rgb": analysis["average_rgb"],
            "average_lab": analysis["average_lab"],
            "color_descriptions": ", ".join(
                analysis["descriptions"]
            )
        })

    result_df = pd.DataFrame(results)

    print(
        "Colour analysis completed:",
        result_df.shape
    )

    return result_df


print("AI colour intelligence module initialized successfully.")
