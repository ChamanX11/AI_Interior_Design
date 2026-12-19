
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def product_text(row):
    """Build searchable text from actual catalogue fields."""

    columns = [
        "name",
        "category",
        "short_description",
        "designer",
        "other_colors",
    ]

    values = []

    for column in columns:
        value = row.get(column, "")

        if pd.notna(value):
            values.append(str(value))

    return " ".join(values).strip().lower()


def allocate_category_budgets(
    selected_products,
    total_budget,
):
    """
    Allocate the total budget proportionally to the
    selected products' current category spending.
    """

    if selected_products.empty:
        return pd.DataFrame()

    required_columns = {
        "planned_category",
        "line_total",
        "requested_quantity",
    }

    missing = required_columns - set(selected_products.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    allocation = (
        selected_products.groupby("planned_category")
        .agg(
            current_spending=("line_total", "sum"),
            quantity=("requested_quantity", "sum"),
        )
        .reset_index()
    )

    total_spending = allocation["current_spending"].sum()

    if total_spending <= 0:
        allocation["budget_share"] = 0.0
        allocation["allocated_budget"] = 0.0
        return allocation

    allocation["budget_share"] = (
        allocation["current_spending"]
        / total_spending
    )

    allocation["allocated_budget"] = (
        allocation["budget_share"]
        * float(total_budget)
    )

    return allocation


def find_room_alternatives(
    furniture_df,
    selected_products,
    total_budget,
    alternatives_per_category=5,
):
    """
    Find similar products in the same category.

    Alternatives must:
    - Belong to the same category.
    - Be different from the selected catalogue item.
    - Fit the category's allocated budget at the requested quantity.

    Similarity is text-based, not a verified visual or aesthetic match.
    """

    if furniture_df.empty or selected_products.empty:
        return pd.DataFrame(), pd.DataFrame()

    products = furniture_df.copy()

    products["price"] = pd.to_numeric(
        products["price"],
        errors="coerce",
    )

    products = products[
        products["price"].notna()
        & (products["price"] > 0)
    ].copy()

    products["_search_text"] = products.apply(
        product_text,
        axis=1,
    )

    selected = selected_products.copy()

    selected["unit_price"] = pd.to_numeric(
        selected["unit_price"],
        errors="coerce",
    )

    allocation = allocate_category_budgets(
        selected,
        total_budget,
    )

    if allocation.empty:
        return pd.DataFrame(), allocation

    alternatives = []

    for _, selected_row in selected.iterrows():

        category = selected_row["planned_category"]
        quantity = int(selected_row["requested_quantity"])
        selected_id = selected_row.get("product_row_id")

        category_budget_rows = allocation[
            allocation["planned_category"] == category
        ]

        if category_budget_rows.empty:
            continue

        category_budget = float(
            category_budget_rows.iloc[0]["allocated_budget"]
        )

        maximum_unit_price = category_budget / quantity

        category_products = products[
            products["category"].astype(str) == str(category)
        ].copy()

        if selected_id is not None and "product_row_id" in category_products:
            category_products = category_products[
                category_products["product_row_id"].astype(str)
                != str(selected_id)
            ]

        category_products = category_products[
            category_products["price"] <= maximum_unit_price
        ]

        if category_products.empty:
            continue

        source_text = product_text(selected_row)

        if not source_text.strip():
            continue

        corpus = (
            [source_text]
            + category_products["_search_text"].tolist()
        )

        vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=1000,
        )

        try:
            matrix = vectorizer.fit_transform(corpus)
        except ValueError:
            continue

        similarities = cosine_similarity(
            matrix[0:1],
            matrix[1:],
        ).flatten()

        category_products["similarity_score"] = (
            similarities * 100
        )

        category_products = category_products.sort_values(
            ["similarity_score", "price"],
            ascending=[False, True],
        ).head(alternatives_per_category)

        for _, alternative in category_products.iterrows():

            alternative_record = alternative.drop(
                labels=["_search_text"],
                errors="ignore",
            ).to_dict()

            alternative_record["planned_category"] = category
            alternative_record["requested_quantity"] = quantity
            alternative_record["unit_price"] = float(
                alternative["price"]
            )
            alternative_record["alternative_total"] = (
                float(alternative["price"]) * quantity
            )
            alternative_record["category_budget"] = category_budget
            alternative_record["savings_vs_selected"] = (
                float(selected_row["unit_price"])
                - float(alternative["price"])
            ) * quantity

            alternative_record["selected_product_name"] = (
                selected_row.get("name", "Selected product")
            )

            alternatives.append(alternative_record)

    alternatives_df = pd.DataFrame(alternatives)

    return alternatives_df, allocation


print("Room alternatives and category budget allocation initialized successfully.")
