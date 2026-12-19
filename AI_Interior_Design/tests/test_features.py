from src.data_loader import load_interior_dataset
from src.preprocessing import preprocess_interior_data
from src.feature_engineering import build_feature_matrix

# ==========================================
# LOAD AND PREPROCESS DATA
# ==========================================

print("\n========== LOADING DATA ==========")

df = load_interior_dataset()

processed_df = preprocess_interior_data(df)


# ==========================================
# FEATURE ENGINEERING
# ==========================================

print("\n========== FEATURE ENGINEERING ==========")

feature_matrix, artifacts = build_feature_matrix(
    processed_df
)


# ==========================================
# RESULTS
# ==========================================

print("\n========== FEATURE RESULTS ==========")

print("Number of records:", feature_matrix.shape[0])

print("Number of numerical features:", feature_matrix.shape[1])

print("Matrix type:", type(feature_matrix))

print("\nAvailable artifacts:")

print(list(artifacts.keys()))

print("\nFEATURE ENGINEERING COMPLETED SUCCESSFULLY.")


print("Feature testing module executed.")
