import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.dashboard_services import prepare_dashboard_data
from src.recommendation_engine import recommend_interiors
from src.furniture_recommendation import recommend_furniture


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Interior Design Studio",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# 2. DESIGN SYSTEM
# ============================================================
COLORS = {
    "background": "#080F0D",
    "sidebar": "#0B1511",
    "card": "#10251D",
    "elevated": "#193329",
    "sage": "#A5B99F",
    "muted_sage": "#718A78",
    "champagne": "#C5A46D",
    "text": "#F1F0E8",
    "secondary": "#B8C5B7",
    "border": "#30483B",
    "white": "#FFFFFF",

    "emerald": "#174C38",
    "gold": "#D6B77C",
    "bronze": "#92704D",
    "sapphire": "#233D60",
    "burgundy": "#552630",
    "amethyst": "#49314F",
}


st.markdown(
    """
    <style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@400;500;600;700&display=swap');

/* ==========================================
   EMERALD NOIR — GLOBAL DESIGN SYSTEM
========================================== */

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background-color: #080F0D;
    color: #F1F0E8;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background-color: #0B1511;
    border-right: 1px solid #30483B;
}

[data-testid="stSidebar"] * {
    color: #F1F0E8;
}

/* HEADINGS */
h1, h2, h3 {
    font-family: 'Playfair Display', serif !important;
    color: #F1F0E8 !important;
}

/* MAIN TITLE */
.main-title {
    font-family: 'Playfair Display', serif;
    font-size: 43px;
    font-weight: 600;
    color: #F1F0E8;
    line-height: 1.2;
    margin-bottom: 8px;
}

.subtitle {
    font-size: 14px;
    color: #B8C5B7;
    margin-bottom: 25px;
    letter-spacing: 0.4px;
}

.eyebrow {
    color: #D6B77C;
    font-size: 11px;
    letter-spacing: 3px;
    text-transform: uppercase;
    font-weight: 700;
    margin-bottom: 10px;
}

/* HERO SECTION */
.hero {
    background: linear-gradient(
        115deg,
        #10251D 0%,
        #193329 55%,
        #263C32 100%
    );
    border: 1px solid #30483B;
    border-radius: 18px;
    padding: 34px;
    margin-bottom: 28px;
    position: relative;
    overflow: hidden;
}

.hero-title {
    font-family: 'Playfair Display', serif;
    font-size: 35px;
    font-weight: 600;
    color: #F1F0E8;
    margin-bottom: 10px;
}

.hero-description {
    color: #B8C5B7;
    font-size: 14px;
    max-width: 650px;
    line-height: 1.8;
}

.hero-label {
    color: #D6B77C;
    font-size: 11px;
    letter-spacing: 3px;
    margin-bottom: 12px;
    font-weight: 700;
}

/* METRIC CARDS */
.metric-card {
    background: #10251D;
    border: 1px solid #30483B;
    border-radius: 14px;
    padding: 21px;
    min-height: 120px;
    transition: all 0.25s ease;
}

.metric-card:hover {
    border-color: #A5B99F;
    transform: translateY(-3px);
}

.metric-label {
    color: #B8C5B7;
    font-size: 12px;
    letter-spacing: 0.8px;
    margin-bottom: 12px;
}

.metric-value {
    color: #F1F0E8;
    font-size: 29px;
    font-weight: 700;
}

.metric-caption {
    color: #A5B99F;
    font-size: 11px;
    margin-top: 7px;
}

/* SECTION HEADINGS */
.section-heading {
    font-family: 'Playfair Display', serif;
    font-size: 24px;
    color: #F1F0E8;
    margin-top: 25px;
    margin-bottom: 15px;
}

/* CONTENT CARDS */
.content-card {
    background: #10251D;
    border: 1px solid #30483B;
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 15px;
}

/* PRODUCT DETAILS */
.product-name {
    color: #F1F0E8;
    font-size: 17px;
    font-weight: 600;
}

.product-detail {
    color: #B8C5B7;
    font-size: 12px;
    margin-top: 7px;
    line-height: 1.6;
}

.price {
    color: #D6B77C;
    font-size: 19px;
    font-weight: 700;
    margin-top: 10px;
}

/* TAGS */
.tag {
    display: inline-block;
    background: #193329;
    color: #DCE5D9;
    padding: 5px 10px;
    border: 1px solid #30483B;
    border-radius: 20px;
    font-size: 11px;
    margin: 4px 4px 4px 0;
}

/* FOOTER */
.footer {
    border-top: 1px solid #30483B;
    padding-top: 18px;
    margin-top: 45px;
    text-align: center;
    color: #849487;
    font-size: 11px;
    letter-spacing: 1px;
}

/* STREAMLIT METRICS */
div[data-testid="stMetric"] {
    background: #10251D;
    border: 1px solid #30483B;
    padding: 16px;
    border-radius: 12px;
}

div[data-testid="stMetricLabel"] {
    color: #B8C5B7 !important;
}

div[data-testid="stMetricValue"] {
    color: #F1F0E8 !important;
}

/* BUTTONS */
.stButton > button {
    background-color: #174C38;
    color: #F1F0E8;
    border: 1px solid #30483B;
    border-radius: 9px;
    padding: 8px 20px;
    font-weight: 700;
    transition: all 0.2s ease;
}

.stButton > button:hover {
    background-color: #193329;
    color: #FFFFFF;
    border: 1px solid #C5A46D;
}

/* TEXT INPUTS */
.stTextInput input,
.stNumberInput input {
    background-color: #10251D !important;
    color: #F1F0E8 !important;
    border: 1px solid #30483B !important;
}

/* DROPDOWNS */
.stSelectbox div[data-baseweb="select"] {
    background-color: #10251D;
    color: #F1F0E8;
}

/* DATAFRAMES */
[data-testid="stDataFrame"] {
    border: 1px solid #30483B;
    border-radius: 10px;
}

  
/* =================================
   EMERALD NOIR — LUXURY WIDGET THEME
================================= */

/* Widget labels */
.stSelectbox label,
.stNumberInput label,
.stTextInput label,
.stTextArea label,
.stSlider label,
.stCheckbox label,
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p {
    color: #F1F0E8 !important;
    font-weight: 500 !important;
}

/* Text inputs */
.stTextInput input,
.stNumberInput input,
.stTextArea textarea {
    background-color: #10251D !important;
    color: #F1F0E8 !important;
    border: 1px solid #30483B !important;
    border-radius: 8px !important;
}

/* Input placeholders */
.stTextInput input::placeholder,
.stTextArea textarea::placeholder {
    color: #849487 !important;
    opacity: 1 !important;
}

/* Dropdown */
.stSelectbox [data-baseweb="select"] > div {
    background-color: #10251D !important;
    color: #F1F0E8 !important;
    border-color: #30483B !important;
    border-radius: 8px !important;
}

.stSelectbox [data-baseweb="select"] * {
    color: #F1F0E8 !important;
}

/* Dropdown options */
[data-baseweb="popover"],
[data-baseweb="menu"] {
    background-color: #10251D !important;
    border: 1px solid #30483B !important;
}

[role="option"] {
    background-color: #10251D !important;
    color: #F1F0E8 !important;
}

[role="option"]:hover {
    background-color: #193329 !important;
}

/* Checkbox */
.stCheckbox span,
.stCheckbox label {
    color: #F1F0E8 !important;
}

/* Slider */
.stSlider [data-testid="stTickBar"],
.stSlider [data-testid="stTickBar"] * {
    color: #B8C5B7 !important;
}

/* Slider track */
.stSlider [data-baseweb="slider"] div {
    border-color: #A5B99F;
}

/* Focus states */
.stTextInput input:focus,
.stNumberInput input:focus,
.stTextArea textarea:focus {
    border-color: #C5A46D !important;
    box-shadow: 0 0 0 1px #C5A46D !important;
}

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# 3. LOAD DASHBOARD DATA
# ============================================================

@st.cache_resource(show_spinner="Preparing AI design pipelines...")
def get_dashboard_data():
    return prepare_dashboard_data()


try:
    dashboard = get_dashboard_data()

    interior_df = dashboard["interior"]["data"]
    furniture_df = dashboard["furniture"]["data"]

    interior_artifacts = dashboard["interior"]["artifacts"]
    furniture_artifacts = dashboard["furniture"]["artifacts"]

    interior_summary = dashboard["interior_summary"]
    furniture_summary = dashboard["furniture_summary"]

except Exception as error:
    st.error("The dashboard could not load its datasets.")
    st.exception(error)
    st.stop()


# ============================================================
# 4. REUSABLE UI FUNCTIONS
# ============================================================

def page_header(eyebrow, title, description):
    st.markdown(
        f"""
        <div class="eyebrow">{eyebrow}</div>
        <div class="main-title">{title}</div>
        <div class="subtitle">{description}</div>
        """,
        unsafe_allow_html=True
    )


def metric_card(label, value, caption=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-caption">{caption}</div>
        </div>
        """,
        unsafe_allow_html=True
)


def section_heading(title):
    st.markdown(
        f'<div class="section-heading">{title}</div>',
        unsafe_allow_html=True
    )


def style_plotly(fig, height=350):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family="DM Sans",
            color=COLORS["text"]
        ),
        margin=dict(l=15, r=15, t=35, b=15),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(color=COLORS["secondary"])
        )
    )

    # Make all chart text clearly visible
    fig.update_layout(
        title_font=dict(
            family="Playfair Display",
            size=19,
            color="#F1F0E8"
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            font=dict(
                family="DM Sans",
                size=12,
                color="#F1F0E8"
            )
        )
    )

    fig.update_xaxes(
        tickfont=dict(color="#A6B1A5"),
        title_font=dict(color="#F1F0E8"),
        gridcolor="#344438"
    )

    fig.update_yaxes(
        tickfont=dict(color="#A6B1A5"),
        title_font=dict(color="#F1F0E8"),
        gridcolor="#344438"
    )

    fig.update_xaxes(
        gridcolor="#344438",
        linecolor="#344438"
    )

    fig.update_yaxes(
        gridcolor="#344438",
        linecolor="#344438"
    )

    return fig


def display_furniture_cards(products):
    if products.empty:
        st.info("No matching furniture products were found.")
        return

    for _, product in products.iterrows():

        name = product.get("name", "Unnamed product")
        category = product.get("category", "Uncategorised")
        price = product.get("price", "N/A")
        designer = product.get("designer", "Not specified")
        description = product.get("short_description", "")

        st.markdown(
            f"""
            <div class="content-card">
                <div class="product-name">{name}</div>
                <div class="product-detail">
                    Category: {category}<br>
                    Designer: {designer}
                </div>
                <div class="price">Price: {price}</div>
                <div class="product-detail">{description}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

        product_link = product.get("link")

        if pd.notna(product_link) and str(product_link).startswith("http"):
            st.markdown(
                f"[View catalogue product]({product_link})"
            )


# ============================================================
# 5. SIDEBAR NAVIGATION
with st.sidebar:
    st.html("""
    <div style="padding: 18px 5px 25px 5px;">

        <div style="
            color:#C6B58A;
            font-size:12px;
            letter-spacing:4px;
            font-weight:700;">
            # ✦ DESIGN INTELLIGENCE
        </div>

        <div style="
            font-family:'Playfair Display',serif;
            font-size:25px;
            color:#F1F0E8;
            margin-top:10px;">
            Interior Studio
        </div>

        <div style="
            color:#A6B1A5;
            font-size:11px;
            margin-top:7px;">
            AI-powered design discovery
        </div>

    </div>
    """)  

    selected_page = st.radio(
    "Navigation",
    [
        "Overview",
        "Interior Explorer",
        "AI Interior Recommendations",
        "Furniture Discovery",
        # "Design Studio",
        "Room Budget Planner",
        "Colour Intelligence",
        "ML Analytics",
        "Model Centre"
    ],
    label_visibility="collapsed"
)

    st.markdown("---")

    st.markdown(
        "<div class='eyebrow'>DATA STATUS</div>",
        unsafe_allow_html=True
    )

    st.caption(
        f"Interior records: {len(interior_df):,}"
    )

    st.caption(
        f"Furniture products: {len(furniture_df):,}"
    )

    st.markdown("---")

    st.caption("AI INTERIOR DESIGN STUDIO")
    st.caption("Version 1.0")


# ============================================================
# 6. OVERVIEW PAGE
# ============================================================

if selected_page == "Overview":

    page_header(
        "YOUR CREATIVE INTELLIGENCE WORKSPACE",
        "Design beyond imagination.",
        "Discover interior aesthetics, explore real furniture products "
        "and use machine learning to support design decisions."
    )

    st.markdown(
        """
        <div class="hero">
            <div class="hero-label">AI INTERIOR DESIGN STUDIO</div>
            <div class="hero-title">
                Where intelligent discovery meets timeless design.
            </div>
            <div class="hero-description">
                An integrated design intelligence platform combining
                interior design knowledge, furniture catalogue discovery,
                machine learning and recommendation systems.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    section_heading("Platform at a glance")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        metric_card(
            "INTERIOR DESIGNS",
            f"{len(interior_df):,}",
            "Design inspiration records"
        )

    with col2:
        metric_card(
            "FURNITURE PRODUCTS",
            f"{len(furniture_df):,}",
            "Real catalogue products"
        )

    with col3:
        metric_card(
            "INTERIOR STYLES",
            interior_summary.get("unique_styles", 0),
            "Distinct design styles"
        )

    with col4:
        metric_card(
            "FURNITURE CATEGORIES",
            furniture_summary.get("unique_categories", 0),
            "Product classifications"
        )

    section_heading("Interior design intelligence")

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:

        if "style_tags" in interior_df.columns:

            style_data = (
                interior_df["style_tags"]
                .value_counts()
                .reset_index()
            )

            style_data.columns = ["Style", "Count"]

            fig = px.bar(
                style_data,
                x="Style",
                y="Count",
                title="Interior styles distribution",
                color="Count",
                color_continuous_scale=[
                    "#344438",
                    "#68765D",
                    "#A3B18A",
                    "#C6B58A"
                ]
            )

            fig = style_plotly(fig)
            fig.update_layout(showlegend=False)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    with chart_col2:

        if "material_type" in interior_df.columns:

            material_data = (
                interior_df["material_type"]
                .value_counts()
                .reset_index()
            )

            material_data.columns = ["Material", "Count"]

            fig = px.pie(
                material_data,
                names="Material",
                values="Count",
                hole=0.62,
                title="Material composition",
                color_discrete_sequence=[
                    "#A3B18A",
                    "#C6B58A",
                    "#68765D",
                    "#526653",
                    "#D6C9A7",
                    "#344438",
                    "#819078",
                    "#B3A78B"
                ]
            )

            fig.update_traces(
                textposition="inside",
                textinfo="percent+label"
            )

            fig = style_plotly(fig)

            st.plotly_chart(
                fig,
                use_container_width=True
            )

    section_heading("Furniture catalogue intelligence")

    if not furniture_df.empty:

        category_data = (
            furniture_df["category"]
            .value_counts()
            .head(10)
            .reset_index()
        )

        category_data.columns = ["Category", "Products"]

        fig = px.bar(
            category_data,
            x="Products",
            y="Category",
            orientation="h",
            title="Top furniture categories",
            color="Products",
            color_continuous_scale=[
                "#344438",
                "#A3B18A",
                "#C6B58A"
            ]
        )

        fig = style_plotly(fig, height=420)
        fig.update_layout(
            yaxis=dict(autorange="reversed"),
            showlegend=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.markdown(
        """
        <div class="footer">
            AI INTERIOR DESIGN STUDIO · DESIGN INTELLIGENCE · 2026
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# 7. INTERIOR EXPLORER
# ============================================================

elif selected_page == "Interior Explorer":

    page_header(
        "DESIGN DISCOVERY",
        "Interior Explorer",
        "Explore design records using styles, materials and descriptions."
    )

    col1, col2 = st.columns(2)

    styles = sorted(
        interior_df["style_tags"].dropna().unique().tolist()
    )

    materials = sorted(
        interior_df["material_type"].dropna().unique().tolist()
    )

    with col1:
        selected_style = st.selectbox(
            "Choose interior style",
            ["All styles"] + styles
        )

    with col2:
        selected_material = st.selectbox(
            "Choose material",
            ["All materials"] + materials
        )

    filtered_df = interior_df.copy()

    if selected_style != "All styles":
        filtered_df = filtered_df[
            filtered_df["style_tags"] == selected_style
        ]

    if selected_material != "All materials":
        filtered_df = filtered_df[
            filtered_df["material_type"] == selected_material
        ]

    st.markdown("---")

    st.markdown(
    """
    <style>
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p {
        color: #FFFFFF !important;
        opacity: 1 !important;
    }
    </style>
    """,
    unsafe_allow_html=True
) 

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Matching designs", len(filtered_df))

    with col2:
        st.metric(
            "Available styles",
            filtered_df["style_tags"].nunique()
        )

    section_heading("Design records")

    display_columns = [
        column for column in [
            "Image_id",
            "style_tags",
            "material_type",
            "design_description",
            "user_preference",
            "color_palette"
        ]
        if column in filtered_df.columns
    ]

    st.dataframe(
        filtered_df[display_columns],
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 8. AI INTERIOR RECOMMENDATIONS
# ============================================================

elif selected_page == "AI Interior Recommendations":

    page_header(
        "INTELLIGENT DESIGN DISCOVERY",
        "AI Interior Recommendations",
        "Describe the interior you have in mind and discover "
        "relevant design records from your dataset."
    )

    user_query = st.text_area(
        "Describe your ideal interior",
        placeholder=(
            "Example: A peaceful natural living room with wooden "
            "furniture, neutral colours and minimalist decoration."
        ),
        height=110
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        style_options = ["Any style"] + sorted(
            interior_df["style_tags"].dropna().unique().tolist()
        )

        preferred_style = st.selectbox(
            "Preferred style",
            style_options
        )

    with col2:
        material_options = ["Any material"] + sorted(
            interior_df["material_type"].dropna().unique().tolist()
        )

        preferred_material = st.selectbox(
            "Preferred material",
            material_options
        )

    with col3:
        top_n = st.slider(
            "Number of recommendations",
            min_value=3,
            max_value=15,
            value=5
        )

    if st.button("Discover Interior Designs"):

        if not user_query.strip():
            st.warning("Please describe your preferred interior first.")

        else:

            with st.spinner("Finding relevant interior designs..."):

                try:

                    results = recommend_interiors(
                        df=interior_df,
                        artifacts=interior_artifacts,
                        user_query=user_query,
                        preferred_style=(
                            None if preferred_style == "Any style"
                            else preferred_style
                        ),
                        preferred_material=(
                            None if preferred_material == "Any material"
                            else preferred_material
                        ),
                        top_n=top_n
                    )

                    if results.empty:
                        st.info("No recommendations were generated.")

                    else:

                        st.success(
                            f"Found {len(results)} design recommendations."
                        )

                        st.dataframe(
                            results,
                            use_container_width=True,
                            hide_index=True
                        )

                except Exception as error:
                    st.error("Recommendation generation failed.")
                    st.exception(error)


# ============================================================
# 9. FURNITURE DISCOVERY
# ============================================================

elif selected_page == "Furniture Discovery":

    page_header(
        "REAL PRODUCT DISCOVERY",
        "Furniture Catalogue",
        "Explore actual furniture catalogue records and find products "
        "using text relevance, category and budget filters."
    )

    if furniture_df.empty:

        st.warning(
            "Furniture dataset is unavailable. "
            "Check data/furniture_dataset.csv."
        )

    else:

        categories = sorted(
            furniture_df["category"].dropna().unique().tolist()
        )

        col1, col2 = st.columns(2)

        with col1:
            category = st.selectbox(
                "Furniture category",
                ["All categories"] + categories
            )

        with col2:
            max_available_price = float(
                furniture_df["price"].max()
            )

            max_budget = st.number_input(
                "Maximum budget",
                min_value=0.0,
                max_value=max_available_price,
                value=max_available_price,
                step=100.0
            )

        search_query = st.text_input(
            "Search furniture",
            placeholder="Example: wooden dining table"
        )

        online_only = st.checkbox(
            "Show online-sellable products only",
            value=False
        )

        top_n = st.slider(
            "Number of products",
            min_value=3,
            max_value=20,
            value=8
        )

        if st.button("Search Furniture"):

            if not search_query.strip():
                st.warning("Enter a furniture search description.")

            else:

                with st.spinner("Searching furniture catalogue..."):

                    try:

                        results = recommend_furniture(
                            furniture_df=furniture_df,
                            artifacts=furniture_artifacts,
                            user_query=search_query,
                            category=(
                                None if category == "All categories"
                                else category
                            ),
                            max_price=max_budget,
                            online_only=online_only,
                            top_n=top_n
                        )

                        display_furniture_cards(results)

                    except Exception as error:
                        st.error("Furniture search failed.")
                        st.exception(error)

        section_heading("Catalogue preview")

        st.dataframe(
            furniture_df[
                [
                    column for column in [
                        "name",
                        "category",
                        "price",
                        "designer",
                        "depth",
                        "height",
                        "width"
                    ]
                    if column in furniture_df.columns
                ]
            ].head(20),
            use_container_width=True,
            hide_index=True
        )


# ============================================================
# 10. ROOM BUDGET PLANNER
# ============================================================

elif selected_page == "Room Budget Planner":

    page_header(
        "SMART SPACE & BUDGET PLANNING",
        "Room Budget Planner",
        "Plan your room furnishing expenses using products "
        "available in your furniture catalogue."
    )

    if furniture_df.empty:

        st.warning(
            "Furniture dataset is unavailable. "
            "Please check data/furniture_dataset.csv."
        )

    elif "price" not in furniture_df.columns or "category" not in furniture_df.columns:

        st.error(
            "The furniture dataset must contain price and category columns."
        )

    else:

        budget_df = furniture_df.copy()

        budget_df["price"] = pd.to_numeric(
            budget_df["price"],
            errors="coerce"
        )

        budget_df = budget_df.dropna(
            subset=["price", "category"]
        )

        budget_df = budget_df[
            budget_df["price"] > 0
        ]

        if budget_df.empty:

            st.warning(
                "No valid furniture prices are available "
                "for budget planning."
            )

        else:

            section_heading("Your room requirements")

            col1, col2 = st.columns(2)

            with col1:

                room_type = st.selectbox(
                    "Select room type",
                    [
                        "Living Room",
                        "Bedroom",
                        "Dining Room",
                        "Home Office",
                        "Guest Room",
                        "Studio Apartment"
                    ],
                    key="budget_room_type"
                )

            with col2:

                total_budget = st.number_input(
                    "Total furnishing budget (dataset price units)",
                    min_value=1.0,
                    value=10000.0,
                    step=500.0,
                    key="room_total_budget"
                )

            categories = sorted(
                budget_df["category"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            section_heading("Furniture categories")

            selected_categories = st.multiselect(
                "Choose categories to include in your room plan",
                categories,
                default=categories[:min(4, len(categories))],
                key="budget_categories"
            )

            products_per_category = st.slider(
                "Maximum products per category",
                min_value=1,
                max_value=5,
                value=2,
                key="budget_product_limit"
            )

            if not selected_categories:

                st.info(
                    "Select at least one furniture category "
                    "to create your budget plan."
                )

            else:

                category_budget = (
                    total_budget / len(selected_categories)
                )

                section_heading("Budget allocation")

                allocation_df = pd.DataFrame({
                    "Furniture category": selected_categories,
                    "Allocated budget": [
                        category_budget
                        for _ in selected_categories
                    ]
                })

                st.dataframe(
                    allocation_df,
                    use_container_width=True,
                    hide_index=True
                )

                st.caption(
                    "The total budget is divided equally among "
                    "your selected categories."
                )

                section_heading("Recommended furniture plan")

                planned_products = []
                total_estimated_cost = 0.0

                for category_name in selected_categories:

                    category_products = budget_df[
                        budget_df["category"].astype(str)
                        == category_name
                    ].copy()

                    category_products = category_products[
                        category_products["price"]
                        <= category_budget
                    ]

                    category_products = category_products.sort_values(
                        "price",
                        ascending=True
                    )

                    selected_products = []
                    category_spending = 0.0

                    for _, product in category_products.iterrows():

                        if len(selected_products) >= products_per_category:
                            break

                        product_price = float(product["price"])

                        if (
                            category_spending + product_price
                            <= category_budget
                        ):

                            selected_products.append(product)
                            category_spending += product_price

                    st.markdown("### " + category_name)

                    st.caption(
                        f"Category allocation: "
                        f"{category_budget:,.2f}"
                    )

                    if selected_products:

                        category_result = pd.DataFrame(
                            selected_products
                        )

                        display_columns = [
                            column for column in [
                                "name",
                                "category",
                                "price",
                                "designer",
                                "short_description"
                            ]
                            if column in category_result.columns
                        ]

                        st.dataframe(
                            category_result[display_columns],
                            use_container_width=True,
                            hide_index=True
                        )

                        st.caption(
                            f"Category spending: "
                            f"{category_spending:,.2f}"
                        )

                        for product in selected_products:

                            planned_products.append({
                                "Product": product.get(
                                    "name", "Unnamed product"
                                ),
                                "Category": category_name,
                                "Price": float(product["price"])
                            })

                        total_estimated_cost += category_spending

                    else:

                        st.info(
                            "No products in this category fit "
                            "the allocated budget."
                        )

                st.markdown("---")

                section_heading("Your room budget summary")

                remaining_budget = (
                    total_budget - total_estimated_cost
                )

                metric1, metric2, metric3 = st.columns(3)

                with metric1:

                    st.metric(
                        "Total budget",
                        f"{total_budget:,.2f}"
                    )

                with metric2:

                    st.metric(
                        "Estimated spending",
                        f"{total_estimated_cost:,.2f}"
                    )

                with metric3:

                    st.metric(
                        "Remaining budget",
                        f"{remaining_budget:,.2f}"
                    )

                if planned_products:

                    section_heading("Complete furnishing summary")

                    final_plan = pd.DataFrame(planned_products)

                    st.dataframe(
                        final_plan,
                        use_container_width=True,
                        hide_index=True
                    )

                    st.download_button(
                        "Download room budget plan",
                        data=final_plan.to_csv(index=False),
                        file_name="room_budget_plan.csv",
                        mime="text/csv"
                    )

                    if remaining_budget >= 0:

                        st.success(
                            "Your furnishing plan is within budget."
                        )

                    else:

                        st.warning(
                            "Your furnishing plan exceeds the budget."
                        )

                else:

                    st.warning(
                        "No products could be selected. "
                        "Try increasing your budget."
                    )

# ============================================================
# 11. COLOUR INTELLIGENCE
# ============================================================
elif selected_page == "Colour Intelligence":
    st.markdown(
        """
        <div style="font-family:'Playfair Display',serif;
                    font-size:25px;color:#F1F0E8;
                    margin:30px 0 8px;">
            Emerald Noir Studio Palette
        </div>
        <div style="color:#B8C5B7;font-size:13px;margin-bottom:20px;">
            Signature colours of the Interior Design Studio
        </div>
        """,
        unsafe_allow_html=True
    )
    # SELECT A DESIGN FROM THE ORIGINAL DATASET

    design_options = (
        interior_df["Image_id"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    selected_design_id = st.selectbox(
        "Choose a design",
        design_options,
        key="colour_design_selector"
    )

    selected_design = interior_df[
        interior_df["Image_id"].astype(str) == selected_design_id
    ].iloc[0]

    # EXTRACT ORIGINAL HEX COLOURS

    raw_palette = selected_design["color_palette"]

    if pd.notna(raw_palette):

        colours = [
            colour.strip()
            for colour in str(raw_palette).split(",")
            if colour.strip().startswith("#")
            and len(colour.strip()) == 7
            and all(
                character in "0123456789ABCDEFabcdef"
                for character in colour.strip()[1:]
            )
        ]

    else:
        colours = []

    palette_index = selected_design_id
    emerald_palette = [
        ("Deep Obsidian", "#080F0D"),
        ("Forest Shadow", "#0B1511"),
        ("Emerald", "#174C38"),
        ("Deep Jade", "#10251D"),
        ("Forest Green", "#193329"),
        ("Sage", "#A5B99F"),
        ("Muted Sage", "#718A78"),
        ("Champagne", "#C5A46D"),
        ("Antique Gold", "#D6B77C"),
        ("Bronze", "#92704D"),
        ("Sapphire", "#233D60"),
        ("Burgundy", "#552630"),
        ("Amethyst", "#49314F")
    ]

    palette_html = """
    <div style="
        display:grid;
        grid-template-columns:repeat(auto-fit,minmax(135px,1fr));
        gap:14px;
        margin-bottom:30px;">
    """

    for name, hex_code in emerald_palette:
        palette_html += f"""
        <div style="
            background:#10251D;
            border:1px solid #30483B;
            border-radius:12px;
            overflow:hidden;">
            <div style="
                height:75px;
                background-color:{hex_code};">
            </div>
            <div style="padding:10px;">
                <div style="color:#F1F0E8;
                            font-size:12px;
                            font-weight:600;">
                    {name}
                </div>
                <div style="color:#B8C5B7;
                            font-size:11px;
                            margin-top:4px;">
                    {hex_code}
                </div>
            </div>
        </div>
        """

    palette_html += "</div>"

    st.html(palette_html)

    st.markdown("---")

    section_heading("Select Your Emerald Noir Colours")

    st.caption("Choose one or more signature studio colours.")

    selected_emerald_colours = []

    palette_columns = st.columns(4)

    for index, (name, hex_code) in enumerate(emerald_palette):

        with palette_columns[index % 4]:

            if st.checkbox(
                f"{name} ({hex_code})",
                key=f"emerald_select_{index}"
            ):
                selected_emerald_colours.append({
                    "Colour": name,
                    "HEX Code": hex_code
                })

    if selected_emerald_colours:

        section_heading("Your Selected Palette")

        selected_columns = st.columns(
            min(len(selected_emerald_colours), 4)
        )

        for index, colour in enumerate(selected_emerald_colours):

            with selected_columns[index % 4]:

                st.html(f"""
                <div style="
                    background:{colour['HEX Code']};
                    height:75px;
                    border-radius:10px;
                    border:1px solid #30483B;
                    margin-bottom:6px;">
                </div>
                """)

                st.caption(
                    f"{colour['Colour']} — {colour['HEX Code']}"
                )

        st.success(
            f"{len(selected_emerald_colours)} colours selected!"
        )

        st.download_button(
            "Download Selected Palette",
            data=pd.DataFrame(
                selected_emerald_colours
            ).to_csv(index=False),
            file_name="emerald_noir_selected_palette.csv",
            mime="text/csv"
        )

    else:

        st.info("Select colours to build your custom palette.")

    st.markdown("---")

    if colours:
        st.markdown("---")

        section_heading("Original Colour Palette")

        st.caption(
            "These colours are extracted directly from your dataset."
        )

        palette_columns = st.columns(len(colours))

        for index, colour in enumerate(colours):

            with palette_columns[index]:

                st.markdown(
                    f"""
                    <div style="
                        background-color:{colour};
                        height:90px;
                        border-radius:12px;
                        border:1px solid #30483B;">
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.markdown(
                    f"<p style='text-align:center;'>{colour}</p>",
                    unsafe_allow_html=True
                )

        st.markdown("---")

        section_heading("Customise Your Palette")

        st.caption(
            "Select a colour below to experiment with your own palette."
        )

        selected_colours = []

        for index, colour in enumerate(colours):

            new_colour = st.color_picker(
                f"Colour {index + 1}",
                value=colour,
                key=f"palette_{palette_index}_{index}"
            )

            selected_colours.append(new_colour)

        st.markdown("---")

        section_heading("Your Custom Palette")

        custom_columns = st.columns(len(selected_colours))

        for index, colour in enumerate(selected_colours):

            with custom_columns[index]:

                st.markdown(
                    f"""
                    <div style="
                        background-color:{colour};
                        height:85px;
                        border-radius:12px;
                        border:1px solid #30483B;">
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.caption(colour)

        st.success(
            f"Your palette contains {len(selected_colours)} colours."
        )

        st.dataframe(
            pd.DataFrame({
                "Colour": [
                    f"Colour {i + 1}"
                    for i in range(len(selected_colours))
                ],
                "HEX Code": selected_colours
            }),
            use_container_width=True,
            hide_index=True
        )

    else:
        st.info(
            "No valid hexadecimal colours were found in this design."
        )

# ============================================================
# 12. ML ANALYTICS
# ============================================================

elif selected_page == "ML Analytics":

    page_header(
        "MACHINE LEARNING LAB",
        "ML Analytics",
        "Inspect clustering behaviour and explore the interior "
        "design feature space."
    )

    import numpy as np
    from scipy.sparse import issparse
    from sklearn.decomposition import PCA, TruncatedSVD

    from src.clustering import perform_kmeans

    feature_matrix = dashboard["interior"]["features"]

    # -----------------------------------------
    # FEATURE MATRIX VALIDATION
    # -----------------------------------------

    if feature_matrix is None:

        st.warning("Interior feature matrix is unavailable.")

    elif feature_matrix.shape[0] < 2:

        st.warning("At least two interior records are required.")

    elif feature_matrix.shape[1] < 2:

        st.warning(
            "At least two features are required for "
            "two-dimensional visualisation."
        )

    else:

        section_heading("Clustering Configuration")

        cluster_count = st.slider(
            "Number of KMeans clusters",
            min_value=2,
            max_value=min(10, feature_matrix.shape[0]),
            value=min(4, feature_matrix.shape[0]),
            key="ml_cluster_count"
        )

        if st.button(
            "Run Interior Clustering",
            key="run_interior_clustering"
        ):

            with st.spinner(
                "Training KMeans and preparing visualisation..."
            ):

                try:

                    # ---------------------------------
                    # KMEANS CLUSTERING
                    # ---------------------------------

                    model, labels = perform_kmeans(
                        feature_matrix,
                        n_clusters=cluster_count
                    )

                    labels = np.asarray(labels).reshape(-1)

                    # ---------------------------------
                    # DIMENSIONALITY REDUCTION
                    # ---------------------------------

                    if issparse(feature_matrix):

                        reducer = TruncatedSVD(
                            n_components=2,
                            random_state=42
                        )

                    else:

                        reducer = PCA(
                            n_components=2,
                            random_state=42
                        )

                    reduced_features = reducer.fit_transform(
                        feature_matrix
                    )

                    reduced_features = np.asarray(
                        reduced_features,
                        dtype=float
                    )

                    # ---------------------------------
                    # VALIDATE REDUCED FEATURES
                    # ---------------------------------

                    if reduced_features.ndim != 2:

                        raise ValueError(
                            "Dimensionality reduction must return "
                            "a two-dimensional array."
                        )

                    if reduced_features.shape[1] != 2:

                        raise ValueError(
                            "Expected exactly two components."
                        )

                    if len(reduced_features) != len(labels):

                        raise ValueError(
                            "Feature and cluster label counts do not match."
                        )

                    # ---------------------------------
                    # VISUALISATION DATAFRAME
                    # ---------------------------------

                    plot_df = pd.DataFrame(
                        reduced_features,
                        columns=[
                            "Component 1",
                            "Component 2"
                        ]
                    )

                    plot_df["Cluster"] = labels.astype(str)

                    # ---------------------------------
                    # CLUSTER SCATTER PLOT
                    # ---------------------------------

                    fig = px.scatter(
                        plot_df,
                        x="Component 1",
                        y="Component 2",
                        color="Cluster",
                        title="Interior Design Cluster Visualisation",
                        color_discrete_sequence=[
                            "#A3B18A",
                            "#C6B58A",
                            "#68765D",
                            "#819078",
                            "#D6C9A7",
                            "#526653",
                            "#B3A78B",
                            "#344438",
                            "#E0D5BC",
                            "#91A18A"
                        ],
                        opacity=0.85
                    )

                    fig.update_traces(
                        marker=dict(size=9)
                    )

                    fig = style_plotly(
                        fig,
                        height=500
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                    # ---------------------------------
                    # CLUSTER SUMMARY
                    # ---------------------------------

                    section_heading("Clustering Summary")

                    metric1, metric2, metric3 = st.columns(3)

                    with metric1:

                        st.metric(
                            "Total Records",
                            len(labels)
                        )

                    with metric2:

                        st.metric(
                            "Clusters Generated",
                            cluster_count
                        )

                    with metric3:

                        st.metric(
                            "Features Analysed",
                            feature_matrix.shape[1]
                        )

                    # ---------------------------------
                    # CLUSTER DISTRIBUTION
                    # ---------------------------------

                    section_heading("Cluster Distribution")

                    cluster_summary = (
                        plot_df["Cluster"]
                        .value_counts()
                        .sort_index()
                        .reset_index()
                    )

                    cluster_summary.columns = [
                        "Cluster",
                        "Number of Records"
                    ]

                    st.dataframe(
                        cluster_summary,
                        use_container_width=True,
                        hide_index=True
                    )

                    distribution_fig = px.bar(
                        cluster_summary,
                        x="Cluster",
                        y="Number of Records",
                        color="Cluster",
                        title="Records Across Interior Clusters",
                        color_discrete_sequence=[
                            "#A3B18A",
                            "#C6B58A",
                            "#68765D",
                            "#819078",
                            "#D6C9A7",
                            "#526653"
                        ]
                    )

                    distribution_fig = style_plotly(
                        distribution_fig,
                        height=350
                    )

                    st.plotly_chart(
                        distribution_fig,
                        use_container_width=True
                    )

                    # ---------------------------------
                    # EXPLAINED VARIANCE
                    # ---------------------------------

                    if hasattr(
                        reducer,
                        "explained_variance_ratio_"
                    ):

                        explained_variance = (
                            reducer.explained_variance_ratio_
                        )

                        total_variance = (
                            explained_variance.sum() * 100
                        )

                        section_heading(
                            "Dimensionality Reduction Analysis"
                        )

                        st.metric(
                            "Variance Explained by 2 Components",
                            f"{total_variance:.2f}%"
                        )

                        variance_df = pd.DataFrame({
                            "Component": [
                                "Component 1",
                                "Component 2"
                            ],
                            "Explained Variance (%)": [
                                value * 100
                                for value in explained_variance
                            ]
                        })

                        st.dataframe(
                            variance_df,
                            use_container_width=True,
                            hide_index=True
                        )

                    # ---------------------------------
                    # SUCCESS MESSAGE
                    # ---------------------------------

                    st.success(
                        f"Successfully generated {cluster_count} "
                        f"clusters across {len(labels)} interior records."
                    )

                except Exception as error:

                    st.error(
                        "Clustering could not be completed."
                    )

                    st.exception(error)

    print("ML Analytics section rendered successfully.")



# ============================================================
# 13. MODEL CENTRE
# ============================================================

elif selected_page == "Model Centre":

    page_header(
        "MODEL MANAGEMENT",
        "Model Centre",
        "Train, save, inspect and manage your independent "
        "interior design and furniture machine learning pipelines."
    )

    from src.model_training import train_and_save_pipeline
    from src.dashboard_services import load_saved_model_information

    # ==========================================
    # MODEL TRAINING AND MANAGEMENT
    # ==========================================

    for pipeline_name in ["interior", "furniture"]:

        section_heading(
            pipeline_name.capitalize() + " Pipeline"
        )

        pipeline_data = dashboard[pipeline_name]

        feature_matrix = pipeline_data.get("features")

        if feature_matrix is None:

            st.warning(
                f"No feature matrix is available for "
                f"the {pipeline_name} pipeline."
            )

            continue

        total_records = feature_matrix.shape[0]
        total_features = feature_matrix.shape[1]

        metric1, metric2 = st.columns(2)

        with metric1:

            st.metric(
                "Training Records",
                f"{total_records:,}"
            )

        with metric2:

            st.metric(
                "Feature Dimensions",
                f"{total_features:,}"
            )

        if total_records < 2:

            st.warning(
                "At least two records are required for training."
            )

            continue

        cluster_count = st.number_input(
            "Number of K-Means clusters",
            min_value=2,
            max_value=min(10, total_records),
            value=min(4, total_records),
            step=1,
            key=f"{pipeline_name}_model_clusters"
        )

        if st.button(
            f"Train and Save {pipeline_name.capitalize()} Model",
            key=f"train_save_{pipeline_name}",
            use_container_width=True
        ):

            with st.spinner(
                f"Training {pipeline_name} pipeline..."
            ):

                try:

                    training_result = train_and_save_pipeline(
                        pipeline_name=pipeline_name,
                        pipeline_data=pipeline_data,
                        n_clusters=int(cluster_count)
                    )

                    st.success(
                        f"{pipeline_name.capitalize()} model "
                        "trained and saved successfully!"
                    )

                    st.metric(
                        "Model Inertia",
                        f"{training_result['metadata']['inertia']:,.2f}"
                    )

                    st.caption(
                        "Saved version: "
                        + str(
                            training_result["metadata"]["version"]
                        )
                    )

                except Exception as error:

                    st.error(
                        f"{pipeline_name.capitalize()} model "
                        "training failed."
                    )

                    st.exception(error)

        # ======================================
        # LOAD SAVED MODEL INFORMATION
        # ======================================

        model_info = load_saved_model_information(
            pipeline_name
        )

        if model_info["available"]:

            metadata = model_info["metadata"]

            st.success(
                f"{pipeline_name.capitalize()} model bundle available."
            )

            st.markdown("**Saved Model Information**")

            info1, info2, info3 = st.columns(3)

            with info1:

                st.metric(
                    "Algorithm",
                    metadata.get("algorithm", "Unknown")
                )

            with info2:

                st.metric(
                    "Clusters",
                    metadata.get("n_clusters", "N/A")
                )

            with info3:

                st.metric(
                    "Training Records",
                    metadata.get("training_records", "N/A")
                )

            with st.expander(
                "View complete model metadata"
            ):

                st.json(metadata)

        else:

            st.warning(
                f"No saved model bundle is currently available "
                f"for the {pipeline_name} pipeline. "
                "Train the model to create its first saved version."
            )

        st.markdown("---")

    # ==========================================
    # MODEL STORAGE INFORMATION
    # ==========================================

    section_heading("Model Storage")

    st.caption(
        "Each pipeline is trained independently. "
        "Versioned model bundles, fitted feature artifacts "
        "and metadata are stored in your local models directory."
    )

    st.info(
        "Training a pipeline creates a new model version. "
        "Previously saved versions are preserved."
    )


# ============================================================
# 14. APPLICATION FOOTER
# ============================================================

st.markdown(
    """
    <div class="footer">
        AI INTERIOR DESIGN STUDIO
        <br><br>
        INTELLIGENCE · AESTHETICS · DISCOVERY
    </div>
    """,
    unsafe_allow_html=True
)


print("AI Interior Design Studio dashboard rendered successfully.")
