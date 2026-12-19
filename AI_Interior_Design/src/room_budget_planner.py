
import pandas as pd

from .design_studio import recommend_room_concept


def get_compatibility_score(product):
    """Read the available compatibility score safely."""

    possible_columns = [
        "compatibility_score",
        "design_score",
        "score",
        "recommendation_score",
    ]

    for column in possible_columns:
        if column in product.index:
            try:
                return float(product[column])
            except (TypeError, ValueError):
                pass

    return 0.0


def optimise_room_budget(candidate_groups, total_budget):
    """
    Select at most one SKU per category.

    The requested quantity is multiplied by the unit price.
    Priority:
    1. Cover as many requested categories as possible.
    2. Maximise compatibility score.
    3. Prefer lower spending when scores are tied.
    """

    budget_cents = int(round(float(total_budget) * 100))

    # spend -> (covered categories, score sum, selected products)
    states = {
        0: (0, 0.0, [])
    }

    for group in candidate_groups:
        quantity = int(group["quantity"])
        candidates = group["products"]

        updated_states = dict(states)

        for current_spend, state in states.items():
            current_count, current_score, current_products = state

            for product in candidates:
                try:
                    unit_price = float(product.get("price", 0))
                except (TypeError, ValueError):
                    continue

                if unit_price <= 0:
                    continue

                line_total = unit_price * quantity
                line_cents = int(round(line_total * 100))
                new_spend = current_spend + line_cents

                if new_spend > budget_cents:
                    continue

                score = get_compatibility_score(
                    pd.Series(product)
                )

                selected_product = dict(product)
                selected_product["requested_quantity"] = quantity
                selected_product["unit_price"] = unit_price
                selected_product["line_total"] = line_total
                selected_product["planned_category"] = group["category"]

                new_products = current_products + [
                    selected_product
                ]

                new_state = (
                    current_count + 1,
                    current_score + score,
                    new_products,
                )

                existing = updated_states.get(new_spend)

                if existing is None:
                    updated_states[new_spend] = new_state
                else:
                    existing_key = (
                        existing[0],
                        existing[1],
                    )
                    new_key = (
                        new_state[0],
                        new_state[1],
                    )

                    if new_key > existing_key:
                        updated_states[new_spend] = new_state

        states = updated_states

    best_spend = 0
    best_state = states[0]

    for spend, state in states.items():
        current_key = (
            state[0],
            state[1],
            -spend,
        )
        best_key = (
            best_state[0],
            best_state[1],
            -best_spend,
        )

        if current_key > best_key:
            best_spend = spend
            best_state = state

    selected_products = pd.DataFrame(best_state[2])

    return selected_products, best_spend / 100


def create_room_plan(
    interior_df,
    furniture_df,
    design_brief,
    selected_categories,
    total_budget,
    preferred_style=None,
    preferred_material=None,
    online_only=False,
    candidates_per_category=8,
    requested_quantities=None,
):
    """Create a quantity-aware furniture shopping plan."""

    if furniture_df.empty:
        raise ValueError("Furniture dataset is empty.")

    if not selected_categories:
        raise ValueError("Select at least one furniture category.")

    total_budget = float(total_budget)

    if total_budget <= 0:
        raise ValueError("Budget must be greater than zero.")

    requested_quantities = requested_quantities or {}

    candidate_groups = []
    unavailable_categories = []

    for category in selected_categories:

        quantity = int(requested_quantities.get(category, 1))

        if quantity < 1:
            raise ValueError(
                f"Quantity for {category} must be at least 1."
            )

        # A product's unit price must leave room for its full quantity.
        maximum_unit_price = total_budget / quantity

        result = recommend_room_concept(
            interior_df=interior_df,
            furniture_df=furniture_df,
            design_brief=design_brief,
            preferred_style=preferred_style,
            preferred_material=preferred_material,
            category=category,
            max_item_price=maximum_unit_price,
            online_only=online_only,
            top_n=candidates_per_category,
        )

        recommendations = result.get(
            "furniture_recommendations",
            pd.DataFrame(),
        )

        if recommendations is None or recommendations.empty:
            unavailable_categories.append(category)
            continue

        candidates = recommendations.copy()

        candidates["price"] = pd.to_numeric(
            candidates["price"],
            errors="coerce",
        )

        candidates = candidates[
            candidates["price"].notna()
            & (candidates["price"] > 0)
        ]

        candidates = candidates[
            candidates["price"] * quantity <= total_budget
        ]

        if candidates.empty:
            unavailable_categories.append(category)
            continue

        candidate_groups.append({
            "category": category,
            "quantity": quantity,
            "products": candidates.to_dict("records"),
        })

    selected_products, total_spent = optimise_room_budget(
        candidate_groups,
        total_budget,
    )

    if selected_products.empty:
        return {
            "status": "no_products",
            "products": selected_products,
            "category_summary": pd.DataFrame(),
            "report": {
                "total_budget": total_budget,
                "total_spent": 0.0,
                "remaining_budget": total_budget,
                "budget_utilisation": 0.0,
                "categories_requested": len(selected_categories),
                "categories_covered": 0,
                "categories_not_covered": list(selected_categories),
                "products_selected": 0,
                "total_units": 0,
                "average_compatibility": 0.0,
            },
        }

    covered_categories = selected_products[
        "planned_category"
    ].tolist()

    not_covered = [
        category
        for category in selected_categories
        if category not in covered_categories
    ]

    selected_products["line_total"] = (
        selected_products["unit_price"]
        * selected_products["requested_quantity"]
    )

    category_summary = (
        selected_products.groupby("planned_category")
        .agg(
            products_selected=("name", "count"),
            units_requested=("requested_quantity", "sum"),
            category_spending=("line_total", "sum"),
            average_compatibility=(
                "compatibility_score",
                "mean",
            ) if "compatibility_score" in selected_products.columns
            else ("line_total", "count"),
        )
        .reset_index()
    )

    if "compatibility_score" not in selected_products.columns:
        category_summary["average_compatibility"] = 0.0

    total_units = int(
        selected_products["requested_quantity"].sum()
    )

    remaining_budget = max(
        0.0,
        total_budget - total_spent,
    )

    utilisation = (
        total_spent / total_budget * 100
        if total_budget > 0
        else 0.0
    )

    score_values = selected_products.apply(
        get_compatibility_score,
        axis=1,
    )

    average_compatibility = (
        float(score_values.mean())
        if not score_values.empty
        else 0.0
    )

    status = (
        "complete"
        if not not_covered
        else "partial"
    )

    report = {
        "total_budget": total_budget,
        "total_spent": total_spent,
        "remaining_budget": remaining_budget,
        "budget_utilisation": utilisation,
        "categories_requested": len(selected_categories),
        "categories_covered": len(covered_categories),
        "categories_not_covered": not_covered,
        "products_selected": len(selected_products),
        "total_units": total_units,
        "average_compatibility": average_compatibility,
        "status": status,
    }

    return {
        "status": status,
        "products": selected_products,
        "category_summary": category_summary,
        "report": report,
    }


print("Quantity-aware room planner initialized successfully.")
