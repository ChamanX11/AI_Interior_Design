
from pathlib import Path
import pandas as pd

# ==========================================
# DATASET PATH
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INTERIOR_DATASET = (
    PROJECT_ROOT / "data" / ("C:/Users/Chamanpreet Kaur/OneDrive/Desktop/AI_Interior_Design/data/interior_design_dataset.csv")
)

FURNITURE_DATASET = (
    PROJECT_ROOT / "data" / ("C:/Users/Chamanpreet Kaur/OneDrive/Desktop/AI_Interior_Design/data/IKEA_SA_Furniture_Web_Scrapings_sss.csv")
)


# ==========================================
# LOAD INTERIOR DATASET
# ==========================================

def load_interior_data():

    if not INTERIOR_DATASET.exists():
        raise FileNotFoundError(
            f"Interior dataset not found: {INTERIOR_DATASET}"
        )

    df = pd.read_csv("C:/Users/Chamanpreet Kaur/OneDrive/Desktop/AI_Interior_Design/data/interior_design_dataset.csv")

    print("Interior dataset loaded:", df.shape)

    return df


# ==========================================
# LOAD FURNITURE DATASET
# ==========================================

def load_furniture_data():

    if not FURNITURE_DATASET.exists():

        print("Furniture dataset not available.")

        return pd.DataFrame()

    df = pd.read_csv("C:/Users/Chamanpreet Kaur/OneDrive/Desktop/AI_Interior_Design/data/IKEA_SA_Furniture_Web_Scrapings_sss.csv")

    print("Furniture dataset loaded:", df.shape)

    return df
print("Data loader initialized successfully.")
