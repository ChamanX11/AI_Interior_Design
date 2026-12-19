
import pandas as pd


def rectangles_overlap(a, b, clearance=0.0):
    """Return True when two rectangles overlap or violate clearance."""

    return not (
        a["x"] + a["width"] + clearance <= b["x"]
        or b["x"] + b["width"] + clearance <= a["x"]
        or a["y"] + a["depth"] + clearance <= b["y"]
        or b["y"] + b["depth"] + clearance <= a["y"]
    )


def create_wall_opening(
    wall,
    offset,
    opening_width,
    room_width,
    room_length,
    inward_depth,
    label,
):
    """
    Convert a door or window into a reserved rectangular zone.

    For top/bottom walls, offset is measured from the left.
    For left/right walls, offset is measured from the bottom.
    """

    wall = str(wall).lower()
    offset = float(offset)
    opening_width = float(opening_width)
    inward_depth = float(inward_depth)

    if opening_width <= 0 or inward_depth <= 0:
        raise ValueError(
            f"{label} width and clearance depth must be positive."
        )

    if wall in ("top", "bottom"):
        if offset < 0 or offset + opening_width > room_width:
            raise ValueError(
                f"{label} does not fit along the selected wall."
            )

        x = offset
        y = (
            room_length - inward_depth
            if wall == "top"
            else 0.0
        )
        width = opening_width
        depth = inward_depth

    elif wall in ("left", "right"):
        if offset < 0 or offset + opening_width > room_length:
            raise ValueError(
                f"{label} does not fit along the selected wall."
            )

        x = (
            room_width - inward_depth
            if wall == "right"
            else 0.0
        )
        y = offset
        width = inward_depth
        depth = opening_width

    else:
        raise ValueError(
            f"Invalid wall for {label}. Choose top, bottom, left or right."
        )

    if (
        x < 0
        or y < 0
        or x + width > room_width
        or y + depth > room_length
    ):
        raise ValueError(
            f"{label} clearance zone exceeds the room boundaries."
        )

    return {
        "x": x,
        "y": y,
        "width": width,
        "depth": depth,
        "label": label,
        "obstacle_type": label.lower(),
    }


def find_candidate_positions(
    placed,
    obstacles,
    room_width,
    room_length,
    wall_clearance,
    clearance,
):
    """Generate candidate coordinates from room and rectangle edges."""

    x_positions = {float(wall_clearance)}
    y_positions = {float(wall_clearance)}

    rectangles = list(placed) + list(obstacles)

    for item in rectangles:

        x_positions.add(
            item["x"] + item["width"] + clearance
        )

        y_positions.add(
            item["y"] + item["depth"] + clearance
        )

    # Also consider positions immediately before existing rectangles.
    for item in rectangles:

        x_positions.add(
            item["x"] - clearance
        )

        y_positions.add(
            item["y"] - clearance
        )

    valid_x = [
        x for x in x_positions
        if wall_clearance <= x < room_width
    ]

    valid_y = [
        y for y in y_positions
        if wall_clearance <= y < room_length
    ]

    return [
        (x, y)
        for y in sorted(valid_y)
        for x in sorted(valid_x)
    ]


def can_place_item(
    x,
    y,
    width,
    depth,
    room_width,
    room_length,
    placed,
    obstacles,
    clearance,
    wall_clearance,
):
    """Check room boundaries, furniture spacing and reserved zones."""

    if x < wall_clearance or y < wall_clearance:
        return False

    if x + width > room_width - wall_clearance:
        return False

    if y + depth > room_length - wall_clearance:
        return False

    candidate = {
        "x": x,
        "y": y,
        "width": width,
        "depth": depth,
    }

    for existing in placed:
        if rectangles_overlap(candidate, existing, clearance):
            return False

    # Obstacles already include their own reserved clearance area.
    for obstacle in obstacles:
        if rectangles_overlap(candidate, obstacle, 0.0):
            return False

    return True


def plan_room_layout(
    selected_products,
    room_width,
    room_length,
    clearance=0.0,
    wall_clearance=0.0,
    obstacles=None,
):
    """
    Place selected furniture in a rectangular room.

    Furniture dimensions, room dimensions, clearances and obstacle
    dimensions must all use the same unit.

    obstacles is a list of dictionaries containing:
    x, y, width, depth, label and obstacle_type.
    """

    if selected_products.empty:
        raise ValueError("No selected furniture products available.")

    room_width = float(room_width)
    room_length = float(room_length)
    clearance = float(clearance)
    wall_clearance = float(wall_clearance)

    if room_width <= 0 or room_length <= 0:
        raise ValueError("Room dimensions must be greater than zero.")

    if clearance < 0 or wall_clearance < 0:
        raise ValueError("Clearances cannot be negative.")

    if (
        room_width <= 2 * wall_clearance
        or room_length <= 2 * wall_clearance
    ):
        raise ValueError("Wall clearance leaves no usable room area.")

    required_columns = {"width", "depth", "name"}
    missing = required_columns - set(selected_products.columns)

    if missing:
        raise ValueError(
            f"Furniture data is missing columns: {sorted(missing)}"
        )

    obstacles = obstacles or []

    # Validate all obstacle rectangles.
    for obstacle in obstacles:

        required = {"x", "y", "width", "depth"}
        missing_obstacle = required - set(obstacle)

        if missing_obstacle:
            raise ValueError(
                f"Obstacle is missing fields: {sorted(missing_obstacle)}"
            )

        if (
            obstacle["width"] <= 0
            or obstacle["depth"] <= 0
            or obstacle["x"] < 0
            or obstacle["y"] < 0
            or obstacle["x"] + obstacle["width"] > room_width
            or obstacle["y"] + obstacle["depth"] > room_length
        ):
            raise ValueError(
                f"Invalid obstacle position or dimensions: "
                f"{obstacle.get('label', 'Obstacle')}"
            )

    items = []
    warnings = []

    for _, product in selected_products.iterrows():

        try:
            width = float(product["width"])
            depth = float(product["depth"])
            quantity = int(product.get("requested_quantity", 1))
        except (TypeError, ValueError):
            warnings.append(
                f"Invalid dimensions or quantity: "
                f"{product.get('name', 'Unknown product')}"
            )
            continue

        if (
            pd.isna(width)
            or pd.isna(depth)
            or width <= 0
            or depth <= 0
            or quantity < 1
        ):
            warnings.append(
                f"Missing or invalid dimensions: "
                f"{product.get('name', 'Unknown product')}"
            )
            continue

        for unit_number in range(1, quantity + 1):

            items.append({
                "name": str(product["name"]),
                "category": str(
                    product.get("planned_category", "Furniture")
                ),
                "product_row_id": product.get("product_row_id"),
                "unit_number": unit_number,
                "original_width": width,
                "original_depth": depth,
                "area": width * depth,
            })

    # Larger items are considered first.
    items.sort(
        key=lambda item: item["area"],
        reverse=True,
    )

    placed = []
    unplaced = []

    for item in items:

        orientations = [
            (
                item["original_width"],
                item["original_depth"],
                "Normal",
            ),
            (
                item["original_depth"],
                item["original_width"],
                "Rotated 90 degrees",
            ),
        ]

        if item["original_width"] == item["original_depth"]:
            orientations = orientations[:1]

        best_position = None

        positions = find_candidate_positions(
            placed=placed,
            obstacles=obstacles,
            room_width=room_width,
            room_length=room_length,
            wall_clearance=wall_clearance,
            clearance=clearance,
        )

        for x, y in positions:

            for width, depth, orientation in orientations:

                if can_place_item(
                    x=x,
                    y=y,
                    width=width,
                    depth=depth,
                    room_width=room_width,
                    room_length=room_length,
                    placed=placed,
                    obstacles=obstacles,
                    clearance=clearance,
                    wall_clearance=wall_clearance,
                ):
                    best_position = {
                        **item,
                        "x": x,
                        "y": y,
                        "width": width,
                        "depth": depth,
                        "orientation": orientation,
                        "placement_status": "Placed",
                    }
                    break

            if best_position is not None:
                break

        if best_position is None:
            unplaced.append({
                **item,
                "placement_status": "Could not place",
            })
        else:
            placed.append(best_position)

    layout_df = pd.DataFrame(placed)
    unplaced_df = pd.DataFrame(unplaced)
    obstacles_df = pd.DataFrame(obstacles)

    placed_area = (
        layout_df["width"] * layout_df["depth"]
    ).sum() if not layout_df.empty else 0.0

    room_area = room_width * room_length

    report = {
        "room_width": room_width,
        "room_length": room_length,
        "room_area": room_area,
        "placed_items": len(layout_df),
        "unplaced_items": len(unplaced_df),
        "requested_items": len(items),
        "furniture_footprint": float(placed_area),
        "footprint_utilisation": (
            float(placed_area / room_area * 100)
            if room_area > 0
            else 0.0
        ),
        "warnings": warnings,
        "status": (
            "complete"
            if len(unplaced_df) == 0 and len(items) > 0
            else "partial"
        ),
    }

    return {
        "layout": layout_df,
        "unplaced": unplaced_df,
        "obstacles": obstacles_df,
        "report": report,
    }


print("Door-aware spatial room planner initialized successfully.")
