# dashboard.py
# Install: py -m pip install streamlit plotly pandas

import streamlit as st
import pandas as pd
import plotly.express as px
import json

st.set_page_config(
    page_title="Barcelona Travel Data Dashboard",
    page_icon="🏖️",
    layout="wide"
)

st.markdown("""
<style>
    .main { background-color: #0f1117; }
    h1 { color: #f4a261 !important; }
    h2, h3 { color: #e0e0e0 !important; }
</style>
""", unsafe_allow_html=True)

# ── LOAD DATA ────────────────────────────────────────────
@st.cache_data
def load_restaurants():
    return pd.read_csv("barcelona-guide/data/barcelona_restaurants_clean.csv")

@st.cache_data
def load_reviews():
    return pd.read_csv("barcelona-guide/data/barcelona_reviews_clean.csv")

@st.cache_data
def load_wikivoyage():
    with open("barcelona-guide/data/barcelona_wikivoyage.json", encoding="utf-8") as f:
        return json.load(f)

rest = load_restaurants()
reviews = load_reviews()
wiki = load_wikivoyage()

# ── HEADER ───────────────────────────────────────────────
st.title("🏖️ Barcelona Travel Data Dashboard")
st.markdown("**Data analysis for the Intelligent City Travel Guide project**")
st.divider()

# ── METRICS ──────────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
col1.metric("🍽️ Restaurants", f"{len(rest):,}")
col2.metric("⭐ Avg Rating", f"{rest['Rating'].mean():.2f}/5")
col3.metric("💬 Reviews", f"{len(reviews):,}")
col4.metric("📖 Wikivoyage Chunks", len(wiki))

st.divider()

# ── TABS ─────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(["🍽️ Restaurants", "💬 Reviews", "📖 Wikivoyage"])

DARK = dict(plot_bgcolor="#1e2130", paper_bgcolor="#1e2130", font_color="#e0e0e0")

# ── TAB 1: RESTAURANTS ───────────────────────────────────
with tab1:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Rating Distribution")
        fig = px.histogram(
            rest, x="Rating", nbins=20,
            color_discrete_sequence=["#f4a261"],
            title="Restaurant Ratings in Barcelona"
        )
        fig.update_layout(**DARK)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Price Range Breakdown")
        price_counts = rest["Price Range"].value_counts().reset_index()
        price_counts.columns = ["Price Range", "Count"]
        fig2 = px.pie(
            price_counts, values="Count", names="Price Range",
            color_discrete_sequence=px.colors.sequential.Oranges_r,
            title="Price Range Distribution"
        )
        fig2.update_layout(**DARK)
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Top 10 Cuisines")
    all_cuisines = []
    for val in rest["Cuisine Style"].dropna():
        try:
            cuisines = eval(val) if isinstance(val, str) else []
            all_cuisines.extend(cuisines)
        except:
            pass
    cuisine_df = pd.Series(all_cuisines).value_counts().head(10).reset_index()
    cuisine_df.columns = ["Cuisine", "Count"]
    fig3 = px.bar(
        cuisine_df, x="Count", y="Cuisine", orientation="h",
        color="Count", color_continuous_scale="Oranges",
        title="Most Common Cuisine Types"
    )
    fig3.update_layout(**DARK, yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("🔍 Filter Restaurants")
    rating_filter = st.slider("Minimum Rating", 1.0, 5.0, 4.0, 0.1)
    filtered = rest[rest["Rating"] >= rating_filter].sort_values("Rating", ascending=False)
    st.dataframe(
        filtered[["Name", "Cuisine Style", "Rating", "Price Range"]].head(20),
        use_container_width=True
    )

# ── TAB 2: REVIEWS ───────────────────────────────────────
with tab2:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Review Score Distribution")
        fig4 = px.histogram(
            reviews, x="rating", nbins=10,
            color_discrete_sequence=["#457b9d"],
            title="Review Scores (0–50 scale)"
        )
        fig4.update_layout(**DARK)
        st.plotly_chart(fig4, use_container_width=True)

    with col2:
        st.subheader("Reviews by Language")
        lang_counts = reviews["language"].value_counts().reset_index()
        lang_counts.columns = ["Language", "Count"]
        fig5 = px.bar(
            lang_counts.head(10), x="Language", y="Count",
            color="Count", color_continuous_scale="Blues",
            title="Top Languages"
        )
        fig5.update_layout(**DARK)
        st.plotly_chart(fig5, use_container_width=True)

    st.subheader("📝 Sample Reviews")
    sample = reviews[["title", "text", "rating", "language"]].dropna().head(10)
    st.dataframe(sample, use_container_width=True)

# ── TAB 3: WIKIVOYAGE ────────────────────────────────────
with tab3:
    st.subheader("Wikivoyage Data Overview")

    sections = [c["metadata"]["section"] for c in wiki]
    titles = [c["metadata"]["title"] for c in wiki]

    sec_df = pd.Series(sections).value_counts().reset_index()
    sec_df.columns = ["Section", "Count"]

    col1, col2 = st.columns(2)
    with col1:
        fig6 = px.bar(
            sec_df, x="Section", y="Count",
            color="Count", color_continuous_scale="Greens",
            title="Chunks by Wikivoyage Section"
        )
        fig6.update_layout(**DARK)
        st.plotly_chart(fig6, use_container_width=True)

    with col2:
        title_df = pd.Series(titles).value_counts().reset_index()
        title_df.columns = ["Article", "Chunks"]
        fig7 = px.pie(
            title_df, values="Chunks", names="Article",
            title="Chunks by Barcelona District/Article",
            color_discrete_sequence=px.colors.sequential.Greens_r
        )
        fig7.update_layout(**DARK)
        st.plotly_chart(fig7, use_container_width=True)

    st.subheader("📄 Sample Chunks")
    for chunk in wiki[:5]:
        with st.expander(f"📍 {chunk['metadata']['title']} — {chunk['metadata']['section']}"):
            st.write(chunk["text"][:500] + "...")

st.divider()
st.caption("Barcelona Intelligent Travel Guide · Text Mining Project 2026")