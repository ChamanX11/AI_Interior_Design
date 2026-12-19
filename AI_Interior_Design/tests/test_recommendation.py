
from src.data_loader import load_interior_data

from src.preprocessing import preprocess_interior_data

from src.feature_engineering import build_feature_matrix

from src.recommendation_engine import recommend_interiors


# ==========================================
# LOAD DATA
# ==========================================

print("\n========== LOADING DATA ==========")

df = load_interior_data()

processed_df = preprocess_interior_data(df)


# ==========================================
# FEATURE ENGINEERING
# ==========================================

print("\n========== BUILDING FEATURES ==========")

features, artifacts = build_feature_matrix(
    processed_df
)


# ==========================================
# USER PREFERENCES
# ==========================================

user_query = (
    "Scandinavian minimalist living room "
    "with natural wood and neutral colours"
)

preferred_style = "scandinavian"

preferred_material = "wood"


# ==========================================
# GENERATE RECOMMENDATIONS
# ==========================================

print("\n========== GENERATING RECOMMENDATIONS ==========")

recommendations = recommend_interiors(
    df=processed_df,
    artifacts=artifacts,
    user_query=user_query,
    preferred_style=preferred_style,
    preferred_material=preferred_material,
    top_n=10
)


# ==========================================
# DISPLAY RESULTS
# ==========================================

print("\n========== TOP RECOMMENDATIONS ==========")

print(
    recommendations[
        [
            "Image_id",
            "style_tags",
            "material_type",
            "recommendation_score",
            "recommendation_reason"
        ]
    ].to_string(index=False)
)


# ==========================================
# SAVE RESULTS
# ==========================================

recommendations.to_csv(
    "data/interior_recommendations.csv",
    index=False
)

print("\nRECOMMENDATION ENGINE TEST COMPLETED.")

print("Recommendation testing module executed.")
