
import numpy as np
import pandas as pd

from sklearn.metrics.pairwise import cosine_similarity


# ==========================================
# 1. PREPARE INTERIOR TEXT
# ==========================================

def prepare_interior_text(df):

    text_data = (
        df["design_description"].fillna("") + " " +
        df["user_preference"].fillna("") + " " +
        df["style_tags"].fillna("") + " " +
        df["material_type"].fillna("")
    )

    return text_data


# ==========================================
# 2. HYBRID RECOMMENDATION ENGINE
# ==========================================

def recommend_interiors(
    df,
    artifacts,
    user_query,
    preferred_style=None,
    preferred_material=None,
    top_n=5
):

    if df.empty:
        raise ValueError("Interior dataset is empty.")

    vectorizer = artifacts["text_vectorizer"]

    # Generate text features for user query
    query_vector = vectorizer.transform([user_query])

    # Generate text features for interior records
    interior_text = prepare_interior_text(df)

    interior_vectors = vectorizer.transform(interior_text)

    # Calculate semantic similarity
    semantic_scores = cosine_similarity(
        query_vector,
        interior_vectors
    ).flatten()

    # Style matching score
    if preferred_style:

        style_scores = (
            df["style_tags"]
            .fillna("")
            .str.lower()
            .str.contains(
                preferred_style.lower(),
                regex=False
            )
            .astype(float)
            .to_numpy()
        )

    else:

        style_scores = np.zeros(len(df))

    # Material matching score
    if preferred_material:

        material_scores = (
            df["material_type"]
            .fillna("")
            .str.lower()
            .str.contains(
                preferred_material.lower(),
                regex=False
            )
            .astype(float)
            .to_numpy()
        )

    else:

        material_scores = np.zeros(len(df))

    # ======================================
    # HYBRID SCORING
    # ======================================

    if preferred_style and preferred_material:

        final_scores = (
            0.60 * semantic_scores +
            0.25 * style_scores +
            0.15 * material_scores
        )

    elif preferred_style:

        final_scores = (
            0.70 * semantic_scores +
            0.30 * style_scores
        )

    elif preferred_material:

        final_scores = (
            0.75 * semantic_scores +
            0.25 * material_scores
        )

    else:

        final_scores = semantic_scores

    # ======================================
    # RANK RECOMMENDATIONS
    # ======================================

    results = df.copy()

    results["semantic_similarity"] = semantic_scores

    results["recommendation_score"] = final_scores

    results["recommendation_score"] = (
        results["recommendation_score"] * 100
    ).round(2)

    results = results.sort_values(
        by="recommendation_score",
        ascending=False
    )

    results = results.drop_duplicates(
        subset=["Image_id"]
    )

    results = results.head(top_n).reset_index(drop=True)

    # ======================================
    # EXPLANATION GENERATION
    # ======================================

    explanations = []

    for _, row in results.iterrows():

        reasons = []

        if preferred_style:

            if preferred_style.lower() in str(
                row["style_tags"]
            ).lower():

                reasons.append("Matching interior style")

        if preferred_material:

            if preferred_material.lower() in str(
                row["material_type"]
            ).lower():

                reasons.append("Matching material")

        if row["semantic_similarity"] > 0:

            reasons.append("Description similarity")

        explanations.append(", ".join(reasons) or "Text relevance")

    results["recommendation_reason"] = explanations

    print("Interior recommendations generated.")

    return results


print("Recommendation engine initialized successfully.")
