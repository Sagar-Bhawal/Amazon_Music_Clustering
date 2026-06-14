import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

# PAGE CONFIG

st.set_page_config(
    page_title="Amazon Music Clustering Dashboard",
    layout="wide"
)

# TITLE

st.title("🎵 Amazon Music Clustering Dashboard")
st.markdown("Music Segmentation using K-Means Clustering")

# LOAD DATA

@st.cache_data
def load_data():
    return pd.read_csv("clustered_songs.csv")

df = load_data()

# SIDEBAR

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Overview",
        "Cluster Analysis",
        "Song Explorer",
        "Recommendations"
    ]
)

# PAGE 1 : OVERVIEW

if page == "Overview":

    st.header("📊 Dataset Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Total Songs",
            f"{len(df):,}"
        )

    with col2:
        st.metric(
            "Clusters",
            df["cluster"].nunique()
        )

    with col3:
        st.metric(
            "Artists",
            df["name_artists"].nunique()
        )

    st.subheader("Cluster Distribution")

    cluster_count = (
        df["cluster"]
        .value_counts()
        .sort_index()
        .reset_index()
    )

    cluster_count.columns = ["cluster", "count"]

    fig = px.bar(
        cluster_count,
        x="cluster",
        y="count",
        color="cluster",
        title="Number of Songs per Cluster"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# PAGE 2 : CLUSTER ANALYSIS

elif page == "Cluster Analysis":

    st.header("🔍 Cluster Analysis")

    features = [
        "danceability",
        "energy",
        "loudness",
        "speechiness",
        "acousticness",
        "instrumentalness",
        "liveness",
        "valence",
        "tempo",
        "duration_ms"
    ]

    # PCA
    
    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(
        df[features]
    )

    pca = PCA(
        n_components=2,
        random_state=42
    )

    pca_data = pca.fit_transform(
        X_scaled
    )

    pca_df = pd.DataFrame(
        pca_data,
        columns=["PC1", "PC2"]
    )

    pca_df["cluster"] = df["cluster"]

    st.subheader("PCA Cluster Visualization")

    sample_size = min(
        5000,
        len(pca_df)
    )

    fig = px.scatter(
        pca_df.sample(
            sample_size,
            random_state=42
        ),
        x="PC1",
        y="PC2",
        color="cluster",
        title="PCA Visualization of Clusters"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Cluster Profile")

    cluster_profile = (
        df.groupby("cluster")[features]
        .mean()
        .round(3)
    )

    st.dataframe(
        cluster_profile,
        use_container_width=True
    )

# PAGE 3 : SONG EXPLORER

elif page == "Song Explorer":

    st.header("🎧 Song Explorer")

    selected_cluster = st.selectbox(
        "Choose Cluster",
        sorted(df["cluster"].unique())
    )

    cluster_data = df[
        df["cluster"] == selected_cluster
    ]

    st.write(
        f"Songs in Cluster {selected_cluster}: {len(cluster_data):,}"
    )

    display_cols = [
        col for col in [
            "name_song",
            "name_artists",
            "genres"
        ]
        if col in df.columns
    ]

    st.dataframe(
        cluster_data[display_cols].head(100),
        use_container_width=True
    )

# PAGE 4 : RECOMMENDATIONS

elif page == "Recommendations":

    st.header("🎵 Song Recommendations")

    song = st.selectbox(
        "Select a Song",
        sorted(df["name_song"].dropna().unique())
    )

    selected_song = df[
        df["name_song"] == song
    ]

    song_cluster = (
        selected_song["cluster"]
        .iloc[0]
    )

    st.success(
        f"Selected song belongs to Cluster {song_cluster}"
    )

    recommendations = df[
        (df["cluster"] == song_cluster)
        &
        (df["name_song"] != song)
    ]

    n_recommendations = min(
        10,
        len(recommendations)
    )

    recommendations = recommendations.sample(
        n=n_recommendations,
        random_state=42
    )

    st.subheader("Recommended Songs")

    display_cols = [
        col for col in [
            "name_song",
            "name_artists",
            "genres"
        ]
        if col in recommendations.columns
    ]

    st.dataframe(
        recommendations[display_cols],
        use_container_width=True
    )