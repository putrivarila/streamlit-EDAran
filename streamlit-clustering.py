from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import (
    pairwise_distances,
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)
from sklearn.neighbors import NearestNeighbors


# ============================================================
# PAGE CONFIG & VISUAL STYLE
# ============================================================
st.set_page_config(
    page_title="EDAran | Clustering",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #18243A;
        --muted: #718096;
        --blue: #3EB489;
        --violet: #7657D5;
        --mint: #18A999;
        --line: #E7ECF4;
        --surface: #FFFFFF;
    }
    .stApp {
        background: #F7FAF8;
        color: var(--ink);
    }
    [data-testid="stHeader"] { background: rgba(246,248,252,.86); }
    [data-testid="stSidebar"] {
        background: #EAF6EF;
        border-right: 1px solid #D9EDE2;
    }
    [data-testid="stSidebar"] * { color: #244D3D; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #648071;
    }
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
        color: #315C49;
    }
    [data-testid="stSidebar"] hr { border-color: #D4E9DC; }
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background: #FFFFFF;
        border-color: #CFE5D7;
    }
    [data-testid="stSidebar"] .stButton button,
    [data-testid="stSidebar"] [data-testid="stFormSubmitButton"] button {
        background: #D8F0E2;
        color: #245D45;
        border: 1px solid #BFE2CD;
        border-radius: 10px;
        font-weight: 700;
    }
    .block-container {
        max-width: 1440px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }
    .hero {
        background: #E4F4EA;
        border: 1px solid #D5EBDD;
        border-radius: 22px;
        padding: 30px 34px;
        color: #244D3D;
        margin-bottom: 22px;
        box-shadow: 0 8px 24px rgba(49,105,75,.06);
    }
    .hero-kicker {
        color: #438968;
        text-transform: uppercase;
        letter-spacing: .16em;
        font-size: 11px;
        font-weight: 800;
        margin-bottom: 10px;
    }
    .hero h1 {
        color: #214C39;
        font-size: clamp(28px, 3.1vw, 42px);
        line-height: 1.12;
        margin: 0 0 10px 0;
        font-weight: 800;
    }
    .hero p {
        color: #587765;
        font-size: 15px;
        max-width: 760px;
        margin: 0;
        line-height: 1.6;
    }
    .section-kicker {
        color: #6D7D98;
        font-size: 11px;
        letter-spacing: .13em;
        text-transform: uppercase;
        font-weight: 800;
        margin-bottom: 4px;
    }
    .method-card {
        border: 1px solid #E6EAF2;
        border-radius: 16px;
        background: #FFFFFF;
        padding: 18px;
        min-height: 170px;
        box-shadow: 0 5px 18px rgba(30,50,90,.035);
    }
    .method-number {
        font-size: 11px;
        font-weight: 800;
        letter-spacing: .1em;
        color: #8A97AC;
        margin-bottom: 10px;
    }
    .method-title {
        color: #1B2942;
        font-size: 19px;
        font-weight: 800;
        margin-bottom: 7px;
    }
    .method-copy {
        color: #6D7B91;
        font-size: 13px;
        line-height: 1.55;
    }
    .soft-note {
        background: #EDF7F0;
        border-left: 4px solid #8CCDAA;
        border-radius: 9px;
        padding: 12px 15px;
        color: #245747;
        font-size: 13px;
        line-height: 1.55;
    }
    .success-note {
        background: #EDF7F0;
        border-left: 4px solid #18A999;
        border-radius: 9px;
        padding: 12px 15px;
        color: #24574F;
        font-size: 13px;
        line-height: 1.55;
    }
    div[data-testid="stMetric"] {
        background: white;
        border: 1px solid #E8ECF3;
        border-radius: 14px;
        padding: 14px 16px;
        box-shadow: 0 4px 16px rgba(30,50,90,.035);
    }
    div[data-testid="stMetricLabel"] p {
        color: #75839A;
        font-size: 12px;
        font-weight: 650;
    }
    div[data-testid="stMetricValue"] {
        color: #1D2B45;
        font-weight: 800;
    }
    div[data-testid="stButton"] button,
    div[data-testid="stDownloadButton"] button {
        border-radius: 10px;
        font-weight: 700;
        min-height: 2.65rem;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid #E8ECF3;
        border-radius: 12px;
        overflow: hidden;
    }
    .small-muted {
        color: #78869C;
        font-size: 12px;
    }
    footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# CORE FUNCTIONS
# ============================================================
@st.cache_data(show_spinner=False)
def load_csv_bytes(file_bytes: bytes) -> pd.DataFrame:
    from io import BytesIO
    return pd.read_csv(BytesIO(file_bytes))


@st.cache_data(show_spinner=False)
def prepare_and_reduce(
    data: pd.DataFrame,
    selected_features: tuple,
    n_components: int,
):
    features = list(selected_features)
    X = data[features].copy()
    missing_total = int(X.isna().sum().sum())

    if missing_total:
        X = X.fillna(X.median(numeric_only=True))

    constant_features = [
        col for col in X.columns
        if X[col].nunique(dropna=True) <= 1
    ]
    if constant_features:
        X = X.drop(columns=constant_features)

    if X.shape[1] < 2:
        raise ValueError("Pilih minimal dua variabel numerik yang memiliki variasi.")

    if X.isna().any().any():
        raise ValueError("Masih terdapat nilai kosong setelah penanganan data.")

    scaler = StandardScaler()
    X_scaled_array = scaler.fit_transform(X)

    n_components = min(
        int(n_components),
        X_scaled_array.shape[1],
        X_scaled_array.shape[0],
    )
    pca = PCA(n_components=n_components)
    X_pca_array = pca.fit_transform(X_scaled_array)

    pc_names = [f"PC{i}" for i in range(1, n_components + 1)]
    X_scaled = pd.DataFrame(X_scaled_array, columns=X.columns, index=X.index)
    X_pca = pd.DataFrame(X_pca_array, columns=pc_names, index=X.index)

    pca_summary = pd.DataFrame({
        "Komponen": pc_names,
        "Eigenvalue": pca.explained_variance_,
        "Varians Dijelaskan (%)": pca.explained_variance_ratio_ * 100,
        "Varians Kumulatif (%)": np.cumsum(pca.explained_variance_ratio_) * 100,
    })

    return (
        X,
        X_scaled,
        X_pca,
        pca_summary,
        missing_total,
        constant_features,
    )


def _metric_values(X, labels, exclude_noise=False):
    labels = np.asarray(labels)

    if exclude_noise:
        mask = labels != -1
        X_eval = np.asarray(X)[mask]
        labels_eval = labels[mask]
        noise_count = int(np.sum(~mask))
    else:
        X_eval = np.asarray(X)
        labels_eval = labels
        noise_count = 0

    n_clusters = len(np.unique(labels_eval))
    result = {
        "Jumlah Cluster": int(n_clusters),
        "Jumlah Noise": noise_count,
        "Silhouette Score": np.nan,
        "Davies-Bouldin Index": np.nan,
        "Calinski-Harabasz Index": np.nan,
    }

    if n_clusters >= 2 and len(labels_eval) > n_clusters:
        result["Silhouette Score"] = float(silhouette_score(X_eval, labels_eval))
        result["Davies-Bouldin Index"] = float(davies_bouldin_score(X_eval, labels_eval))
        result["Calinski-Harabasz Index"] = float(calinski_harabasz_score(X_eval, labels_eval))

    return result


@st.cache_data(show_spinner=False)
def run_kmeans(X_pca: pd.DataFrame, k: int):
    model = KMeans(n_clusters=int(k), random_state=42, n_init=10)
    labels = model.fit_predict(X_pca)
    metrics = _metric_values(X_pca, labels)
    return labels, metrics, model.cluster_centers_


@st.cache_data(show_spinner=False)
def run_dbscan(X_pca: pd.DataFrame, eps: float, min_samples: int):
    model = DBSCAN(eps=float(eps), min_samples=int(min_samples))
    labels = model.fit_predict(X_pca)
    metrics = _metric_values(X_pca, labels, exclude_noise=True)
    return labels, metrics


def kmedoids_pam(X, k, max_iter=100, n_init=20, random_state=42):
    """K-Medoids dengan pendekatan Partitioning Around Medoids (PAM)."""
    X = np.asarray(X, dtype=float)
    n_samples = X.shape[0]
    if not 2 <= k < n_samples:
        raise ValueError("Jumlah cluster harus minimal 2 dan lebih kecil dari jumlah data.")

    distance_matrix = pairwise_distances(X, metric="euclidean")
    rng = np.random.default_rng(random_state)

    best_total_cost = np.inf
    best_labels = None
    best_medoids = None

    for _ in range(n_init):
        medoids = rng.choice(n_samples, size=k, replace=False)

        for _ in range(max_iter):
            current_distances = distance_matrix[:, medoids]
            current_cost = np.min(current_distances, axis=1).sum()

            medoid_set = set(medoids.tolist())
            non_medoids = np.array([
                idx for idx in range(n_samples) if idx not in medoid_set
            ])

            best_swap_cost = current_cost
            best_swap_medoids = None

            for medoid_position in range(k):
                other_medoids = np.delete(medoids, medoid_position)
                distance_to_other_medoids = np.min(
                    distance_matrix[:, other_medoids], axis=1
                )
                candidate_costs = np.minimum(
                    distance_to_other_medoids[:, np.newaxis],
                    distance_matrix[:, non_medoids],
                ).sum(axis=0)

                best_candidate_position = np.argmin(candidate_costs)
                candidate_cost = candidate_costs[best_candidate_position]

                if candidate_cost < best_swap_cost - 1e-10:
                    best_swap_cost = candidate_cost
                    best_swap_medoids = medoids.copy()
                    best_swap_medoids[medoid_position] = (
                        non_medoids[best_candidate_position]
                    )

            if best_swap_medoids is None:
                break
            medoids = best_swap_medoids

        final_distances = distance_matrix[:, medoids]
        final_labels = np.argmin(final_distances, axis=1)
        final_cost = np.min(final_distances, axis=1).sum()

        if final_cost < best_total_cost:
            best_total_cost = final_cost
            best_labels = final_labels.copy()
            best_medoids = medoids.copy()

    return best_labels, best_medoids, float(best_total_cost)


@st.cache_data(show_spinner=False)
def run_kmedoids(X_pca: pd.DataFrame, k: int):
    labels, medoids, cost = kmedoids_pam(
        X_pca, k=int(k), max_iter=100, n_init=20, random_state=42
    )
    metrics = _metric_values(X_pca, labels)
    return labels, medoids, cost, metrics


def cluster_names(labels, method):
    if method == "DBSCAN":
        return [
            "Noise" if int(label) == -1 else f"Cluster {int(label)}"
            for label in labels
        ]
    return [f"Cluster {int(label)}" for label in labels]


def distribution_table(labels, method):
    names = pd.Series(cluster_names(labels, method), name="Kelompok")
    counts = names.value_counts()
    ordered = sorted(
        counts.index,
        key=lambda value: (-1 if value == "Noise" else int(value.split()[-1])),
    )
    result = pd.DataFrame({
        "Kelompok": ordered,
        "Jumlah Responden": [int(counts[value]) for value in ordered],
    })
    result["Persentase"] = (
        result["Jumlah Responden"] / len(labels) * 100
    ).round(2)
    return result


def profile_tables(X_original, X_scaled, labels, method, statistic="mean"):
    names = cluster_names(labels, method)
    original = X_original.copy()
    original["Kelompok"] = names
    scaled = X_scaled.copy()
    scaled["Kelompok"] = names

    if statistic == "median":
        profile_original = original.groupby("Kelompok").median(numeric_only=True)
        profile_scaled = scaled.groupby("Kelompok").median(numeric_only=True)
    else:
        profile_original = original.groupby("Kelompok").mean(numeric_only=True)
        profile_scaled = scaled.groupby("Kelompok").mean(numeric_only=True)

    order = sorted(
        profile_original.index,
        key=lambda value: (-1 if value == "Noise" else int(value.split()[-1])),
    )
    return profile_original.loc[order], profile_scaled.loc[order]


def scatter_figure(X_pca, labels, method, medoids=None):
    plot_data = X_pca[["PC1", "PC2"]].copy()
    plot_data["Kelompok"] = cluster_names(labels, method)
    plot_data["Responden"] = np.arange(1, len(plot_data) + 1)

    color_map = {
        "Cluster 0": "#2563EB",
        "Cluster 1": "#F59E0B",
        "Noise": "#C026D3"
        }

    fig = px.scatter(
        plot_data,
        x="PC1",
        y="PC2",
        color="Kelompok",
        hover_data={"Responden": True, "PC1": ":.3f", "PC2": ":.3f"},
        title=f"Peta Persebaran {method}",
        color_discrete_map=color_map,
        opacity=0.82,
    )
    fig.update_traces(marker=dict(size=10, line=dict(width=0.6, color="white")))
    fig.update_layout(
        height=490,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="white",
        margin=dict(l=12, r=12, t=58, b=12),
        legend_title_text="Kelompok",
        font=dict(family="Arial", color="#35435B"),
    )
    fig.update_xaxes(title="Komponen Utama 1 (PC1)", gridcolor="#E9EEF5", zeroline=False)
    fig.update_yaxes(title="Komponen Utama 2 (PC2)", gridcolor="#E9EEF5", zeroline=False)

    if medoids is not None:
        medoid_points = X_pca.iloc[medoids]
        fig.add_trace(go.Scatter(
            x=medoid_points["PC1"],
            y=medoid_points["PC2"],
            mode="markers",
            name="Medoid",
            marker=dict(
                symbol="x",
                size=19,
                color="#E34B5F",
                line=dict(width=3, color="#8E2433"),
            ),
            hovertext=[f"Medoid responden {int(i)+1}" for i in medoids],
            hoverinfo="text",
        ))
    return fig


def bar_distribution_figure(labels, method):
    dist = distribution_table(labels, method)
    fig = px.bar(
        dist,
        x="Kelompok",
        y="Jumlah Responden",
        text="Jumlah Responden",
        color="Kelompok",
        color_discrete_sequence=["#3EB489", "#26765B", "#78CDB0", "#175B46", "#A6E2CB", "#4D9F82"],
        title="Komposisi Anggota Kelompok",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        height=350,
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="white",
        margin=dict(l=10, r=10, t=55, b=10),
    )
    fig.update_yaxes(gridcolor="#E9EEF5")
    return fig


def heatmap_figure(profile_scaled, title):
    fig, ax = plt.subplots(
        figsize=(max(10, profile_scaled.shape[1] * 0.9), max(3.2, profile_scaled.shape[0] * 0.85))
    )
    sns.heatmap(
        profile_scaled,
        annot=True,
        fmt=".2f",
        cmap="YlGn",
        center=0,
        linewidths=0.5,
        cbar_kws={"label": "Rata-rata terstandardisasi"},
        ax=ax,
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=14)
    ax.set_xlabel("Variabel")
    ax.set_ylabel("Kelompok")
    ax.tick_params(axis="x", rotation=42)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    return fig


# ============================================================
# OPTIONAL PARAMETER SEARCH
# ============================================================
@st.cache_data(show_spinner=False)
def search_kmeans_k(X_pca):
    rows = []
    for k in range(2, 9):
        labels, metrics, _ = run_kmeans(X_pca, k)
        rows.append({
            "Jumlah Cluster (K)": k,
            "Silhouette Score": metrics["Silhouette Score"],
            "Davies-Bouldin Index": metrics["Davies-Bouldin Index"],
            "Calinski-Harabasz Index": metrics["Calinski-Harabasz Index"],
        })
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def search_dbscan_parameters(X_pca):
    rows = []
    for min_samples in range(2, 9):
        for eps in np.round(np.arange(0.2, 5.01, 0.1), 2):
            labels = DBSCAN(
                eps=float(eps), min_samples=int(min_samples)
            ).fit_predict(X_pca)
            non_noise = labels[labels != -1]
            rows.append({
                "Epsilon": float(eps),
                "Min Samples": int(min_samples),
                "Jumlah Cluster": int(len(np.unique(non_noise))),
                "Jumlah Noise": int(np.sum(labels == -1)),
                "Noise (%)": float(np.mean(labels == -1) * 100),
            })
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def evaluate_dbscan_eps(X_pca):
    rows = []
    for eps in np.round(np.arange(2.1, 2.71, 0.1), 2):
        labels = DBSCAN(eps=float(eps), min_samples=2).fit_predict(X_pca)
        metrics = _metric_values(X_pca, labels, exclude_noise=True)
        if metrics["Jumlah Cluster"] >= 2:
            rows.append({
                "Epsilon": float(eps),
                "Min Samples": 2,
                "Jumlah Cluster": metrics["Jumlah Cluster"],
                "Jumlah Noise": metrics["Jumlah Noise"],
                "Noise (%)": float(np.mean(labels == -1) * 100),
                "Silhouette Score": metrics["Silhouette Score"],
                "Davies-Bouldin Index": metrics["Davies-Bouldin Index"],
                "Calinski-Harabasz Index": metrics["Calinski-Harabasz Index"],
            })
    return pd.DataFrame(rows)


@st.cache_data(show_spinner=False)
def search_kmedoids_k(X_pca):
    rows = []
    for k in range(2, 9):
        labels, medoids, cost = kmedoids_pam(
            X_pca, k=k, max_iter=100, n_init=20, random_state=42
        )
        metrics = _metric_values(X_pca, labels)
        rows.append({
            "Jumlah Cluster (K)": k,
            "Silhouette Score": metrics["Silhouette Score"],
            "Davies-Bouldin Index": metrics["Davies-Bouldin Index"],
            "Calinski-Harabasz Index": metrics["Calinski-Harabasz Index"],
            "Total Cost": cost,
        })
    return pd.DataFrame(rows)


# ============================================================
# SIDEBAR: DATASET, NAVIGATION, PARAMETERS
# ============================================================
st.sidebar.markdown(
    """
    <div style="padding: 8px 4px 16px 4px;">
      <div style="font-size:11px;letter-spacing:.18em;color:#438968;font-weight:800;">
        EDARAN ANALYTICS
      </div>
      <div style="font-size:23px;font-weight:850;color:#214C39;margin-top:4px;">
        Clustering
      </div>
      <div style="font-size:12px;color:#587765;margin-top:5px;">
        Explore · Cluster · Understand
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

default_path = Path(__file__).parent / "DatasetEDAranModel.csv"
uploaded_file = st.sidebar.file_uploader(
    "Pilih dataset CSV",
    type=["csv"],
    help="Unggah dataset lain jika ingin melakukan analisis tambahan.",
)

try:
    if uploaded_file is not None:
        raw_df = load_csv_bytes(uploaded_file.getvalue())
        dataset_name = uploaded_file.name
    elif default_path.exists():
        raw_df = pd.read_csv(default_path)
        dataset_name = "DatasetEDAranModel.csv"
    else:
        st.error("Dataset belum tersedia. Silakan unggah file CSV.")
        st.stop()
except Exception as error:
    st.error(f"Dataset tidak dapat dibaca: {error}")
    st.stop()

numeric_columns = raw_df.select_dtypes(include=np.number).columns.tolist()
if len(numeric_columns) < 2:
    st.error("Dataset harus memiliki minimal dua kolom numerik.")
    st.stop()

st.sidebar.caption(f"Dataset aktif: **{dataset_name}**")

selected_features = st.sidebar.multiselect(
    "Variabel untuk clustering",
    options=numeric_columns,
    default=numeric_columns,
    help="Pilih variabel numerik yang akan digunakan untuk membentuk kelompok.",
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Navigasi**")
page = st.sidebar.radio(
    "Pilih halaman",
    [
        "Beranda",
        "Eksplorasi Data",
        "Persiapan Data",
        "K-Means",
        "DBSCAN",
        "K-Medoids",
        "Perbandingan",
        "Unduh Hasil",
    ],
    label_visibility="collapsed",
)

st.sidebar.markdown("---")
if "analysis_config" not in st.session_state:
    st.session_state.analysis_config = {
        "pca_components": 6,
        "kmeans_k": 2,
        "dbscan_eps": 2.3,
        "dbscan_min_samples": 2,
        "kmedoids_k": 3,
        "k_distance_neighbors": 8,
    }

cfg = st.session_state.analysis_config

with st.sidebar.expander("⚙️ Pengaturan model", expanded=False):
    with st.form("model_settings"):
        pca_components_input = st.slider(
            "Jumlah komponen PCA",
            min_value=2,
            max_value=min(10, len(numeric_columns)),
            value=min(cfg["pca_components"], min(10, len(numeric_columns))),
            help="Enam komponen utama menjadi pengaturan awal analisis.",
        )
        st.markdown("**K-Means**")
        kmeans_k_input = st.slider("Jumlah cluster", 2, 8, cfg["kmeans_k"])
        st.markdown("**DBSCAN**")
        dbscan_eps_input = st.slider("Epsilon (eps)", 0.2, 5.0, float(cfg["dbscan_eps"]), 0.1)
        dbscan_min_input = st.slider("Min Samples", 2, 8, cfg["dbscan_min_samples"])
        k_distance_input = st.slider("Tetangga untuk K-Distance", 2, 15, cfg["k_distance_neighbors"])
        st.markdown("**K-Medoids**")
        kmedoids_k_input = st.slider("Jumlah cluster ", 2, 8, cfg["kmedoids_k"])
        apply_settings = st.form_submit_button("Terapkan pengaturan", use_container_width=True)

    if apply_settings:
        st.session_state.analysis_config = {
            "pca_components": pca_components_input,
            "kmeans_k": kmeans_k_input,
            "dbscan_eps": dbscan_eps_input,
            "dbscan_min_samples": dbscan_min_input,
            "kmedoids_k": kmedoids_k_input,
            "k_distance_neighbors": k_distance_input,
        }
        st.rerun()

cfg = st.session_state.analysis_config

if not selected_features:
    st.warning("Pilih setidaknya dua variabel numerik pada panel samping.")
    st.stop()

try:
    (
        X_original,
        X_scaled,
        X_pca,
        pca_summary,
        missing_total,
        constant_features,
    ) = prepare_and_reduce(
        raw_df,
        tuple(selected_features),
        cfg["pca_components"],
    )
except Exception as error:
    st.error(f"Persiapan data belum dapat dilakukan: {error}")
    st.stop()

if X_pca.shape[1] < 2:
    st.error("Visualisasi membutuhkan setidaknya dua komponen utama.")
    st.stop()

with st.spinner("Menyiapkan hasil clustering..."):
    labels_kmeans, metrics_kmeans, centers_kmeans = run_kmeans(
        X_pca, cfg["kmeans_k"]
    )
    labels_dbscan, metrics_dbscan = run_dbscan(
        X_pca, cfg["dbscan_eps"], cfg["dbscan_min_samples"]
    )
    labels_kmedoids, medoids_kmedoids, kmedoids_cost, metrics_kmedoids = run_kmedoids(
        X_pca, cfg["kmedoids_k"]
    )

result_df = raw_df.copy()
result_df["Cluster_KMeans"] = labels_kmeans
result_df["Cluster_DBSCAN"] = labels_dbscan
result_df["Cluster_KMedoids"] = labels_kmedoids


# ============================================================
# SHARED PAGE HELPERS
# ============================================================
def page_header(kicker, title, description):
    st.markdown(
        f"""
        <div style="margin-bottom:18px;">
          <div class="section-kicker">{kicker}</div>
          <h2 style="margin:0;color:#1B2942;font-size:29px;font-weight:850;">{title}</h2>
          <p style="margin:7px 0 0 0;color:#718096;font-size:14px;line-height:1.6;">
            {description}
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_metric_row(metrics, method):
    if method == "DBSCAN":
        cols = st.columns(5)
        cols[0].metric("Jumlah cluster", metrics["Jumlah Cluster"])
        cols[1].metric("Data noise", metrics["Jumlah Noise"])
        noise_pct = metrics["Jumlah Noise"] / len(X_pca) * 100
        cols[2].metric("Proporsi noise", f"{noise_pct:.2f}%")
        cols[3].metric(
            "Silhouette",
            "—" if pd.isna(metrics["Silhouette Score"]) else f'{metrics["Silhouette Score"]:.4f}',
        )
        cols[4].metric(
            "Davies-Bouldin",
            "—" if pd.isna(metrics["Davies-Bouldin Index"]) else f'{metrics["Davies-Bouldin Index"]:.4f}',
        )
    else:
        cols = st.columns(4)
        cols[0].metric("Jumlah cluster", metrics["Jumlah Cluster"])
        cols[1].metric("Silhouette", f'{metrics["Silhouette Score"]:.4f}')
        cols[2].metric("Davies-Bouldin", f'{metrics["Davies-Bouldin Index"]:.4f}')
        cols[3].metric("Calinski-Harabasz", f'{metrics["Calinski-Harabasz Index"]:.4f}')


def show_profile(labels, method):
    st.markdown("#### Karakteristik setiap kelompok")
    stat_choice = st.radio(
        "Ringkasan statistik",
        ["Rata-rata", "Median"],
        horizontal=True,
        key=f"profile_stat_{method}",
    )
    statistic = "mean" if stat_choice == "Rata-rata" else "median"
    profile_original, profile_scaled = profile_tables(
        X_original, X_scaled, labels, method, statistic
    )
    st.caption(
        "Tabel pertama menunjukkan nilai dalam satuan aslinya. "
        "Heatmap menunjukkan posisi relatif setiap kelompok setelah standardisasi."
    )
    st.dataframe(profile_original.round(2), use_container_width=True)
    fig, ax = plt.subplots(
        figsize=(max(10, profile_scaled.shape[1] * 0.9), max(3.2, profile_scaled.shape[0] * 0.85))
    )
    sns.heatmap(
        profile_scaled,
        annot=True,
        fmt=".2f",
        cmap="YlGn",
        center=0,
        linewidths=0.5,
        cbar_kws={"label": "Nilai relatif terstandardisasi"},
        ax=ax,
    )
    ax.set_title(f"Profil {method}", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Variabel")
    ax.set_ylabel("Kelompok")
    ax.tick_params(axis="x", rotation=42)
    ax.tick_params(axis="y", rotation=0)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def show_evaluation_explainer():
    with st.expander("Bagaimana membaca hasil evaluasi?"):
        st.markdown(
            """
            - **Silhouette Score** mengukur seberapa dekat suatu data dengan kelompoknya dibandingkan kelompok lain. Nilai yang lebih tinggi umumnya lebih baik.
            - **Davies-Bouldin Index** membandingkan kekompakan dan jarak antarkelompok. Nilai yang lebih rendah umumnya lebih baik.
            - **Calinski-Harabasz Index** membandingkan variasi antarkelompok dengan variasi di dalam kelompok. Nilai yang lebih tinggi umumnya lebih baik.
            """
        )


# ============================================================
# PAGE: BERANDA
# ============================================================
if page == "Beranda":
    st.markdown(
        f"""
        <div class="hero">
          <div class="hero-kicker">EDARAN ANALYTICS · CLUSTERING</div>
          <h1>Preferensi dan Strategi Pemanfaatan Sumber dan Media dalam Mengakses Referensi Akademik oleh Sivitas Akademika</h1>
          <p>
            Eksplorasi preferensi dan strategi sivitas akademika dalam memilih, mengakses, dan memanfaatkan sumber 
            serta media referensi akademik. Identifikasi pola pengelompokan melalui tiga algoritma clustering, amati 
            karakteristik setiap kelompok, dan bandingkan hasil analisisnya.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total responden", f"{len(raw_df):,}")
    c2.metric("Variabel terpilih", len(selected_features))
    c3.metric("Komponen utama", X_pca.shape[1])
    c4.metric(
        "Informasi dipertahankan",
        f'{pca_summary["Varians Dijelaskan (%)"].sum():.2f}%',
    )

    st.markdown("### Tiga pendekatan, satu tujuan")
    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown(
            """
            <div class="method-card">
              <div class="method-number">01 · CENTROID-BASED</div>
              <div class="method-title">K-Means</div>
              <div class="method-copy">
                Membagi data ke sejumlah kelompok berdasarkan kedekatan
                terhadap titik pusat (centroid). 
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            """
            <div class="method-card">
              <div class="method-number">02 · DENSITY-BASED</div>
              <div class="method-title">DBSCAN</div>
              <div class="method-copy">
                Membentuk kelompok dari area yang memiliki kepadatan data
                tinggi. Data yang tidak memenuhi pola kepadatan dapat
                dikenali sebagai noise.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            """
            <div class="method-card">
              <div class="method-number">03 · MEDOID-BASED</div>
              <div class="method-title">K-Medoids</div>
              <div class="method-copy">
                Membentuk kelompok berdasarkan objek perwakilan (medoid)
                yang benar-benar berasal dari data. Metode ini menggunakan
                pendekatan PAM untuk mencari medoid terbaik.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Ringkasan hasil saat ini")
    current_summary = pd.DataFrame([
    {
        "Metode": "K-Means",
        "Cluster": metrics_kmeans["Jumlah Cluster"],
        "Silhouette": metrics_kmeans["Silhouette Score"],
        "Davies-Bouldin": metrics_kmeans["Davies-Bouldin Index"],
        "Calinski-Harabasz": metrics_kmeans["Calinski-Harabasz Index"],
    },
    {
        "Metode": "DBSCAN",
        "Cluster": metrics_dbscan["Jumlah Cluster"],
        "Silhouette": metrics_dbscan["Silhouette Score"],
        "Davies-Bouldin": metrics_dbscan["Davies-Bouldin Index"],
        "Calinski-Harabasz": metrics_dbscan["Calinski-Harabasz Index"],
    },
    {
        "Metode": "K-Medoids",
        "Cluster": metrics_kmedoids["Jumlah Cluster"],
        "Silhouette": metrics_kmedoids["Silhouette Score"],
        "Davies-Bouldin": metrics_kmedoids["Davies-Bouldin Index"],
        "Calinski-Harabasz": metrics_kmedoids["Calinski-Harabasz Index"],
    },
    ])

    st.dataframe(
    current_summary.round(4),
    hide_index=True,
    use_container_width=True
    )

    st.markdown(
        """
        <div class="soft-note">
          <b>Mulai dari mana?</b><br>
          Buka <b>Eksplorasi Data</b> untuk mengenali isi dataset, lanjutkan ke
          masing-masing metode untuk melihat hasilnya, lalu gunakan halaman
          <b>Perbandingan</b> untuk membaca perbedaan ketiganya.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# PAGE: EKSPLORASI DATA
# ============================================================
elif page == "Eksplorasi Data":
    page_header(
        "DATA OVERVIEW",
        "Eksplorasi Data",
        "Kenali komposisi responden, isi variabel, dan pola awal sebelum membentuk kelompok.",
    )

    a, b, c = st.columns(3)
    a.metric("Jumlah baris", len(raw_df))
    b.metric("Jumlah kolom", raw_df.shape[1])
    c.metric("Data kosong", int(raw_df.isna().sum().sum()))

    st.markdown("#### Filter data")
    filter_col1, filter_col2 = st.columns(2)
    view_df = raw_df.copy()

    if "Fakultas" in raw_df.columns:
        faculties = ["Semua"] + sorted(raw_df["Fakultas"].dropna().astype(str).unique().tolist())
        chosen_faculty = filter_col1.selectbox("Fakultas", faculties)
        if chosen_faculty != "Semua":
            view_df = view_df[view_df["Fakultas"].astype(str) == chosen_faculty]

    if "Program_Studi" in raw_df.columns:
        programs = sorted(view_df["Program_Studi"].dropna().astype(str).unique().tolist())
        chosen_programs = filter_col2.multiselect(
            "Program studi",
            programs,
            default=programs,
        )
        if chosen_programs:
            view_df = view_df[view_df["Program_Studi"].astype(str).isin(chosen_programs)]

    st.caption(f"Menampilkan {len(view_df)} dari {len(raw_df)} responden.")
    st.dataframe(view_df, use_container_width=True, height=360)

    if "Sumber_Utama" in view_df.columns:
        st.markdown("#### Sumber informasi yang paling banyak digunakan")
        source_counts = (
            view_df["Sumber_Utama"]
            .fillna("Tidak diisi")
            .value_counts()
            .rename_axis("Sumber")
            .reset_index(name="Jumlah Responden")
        )
        fig = px.bar(
            source_counts,
            x="Jumlah Responden",
            y="Sumber",
            orientation="h",
            text="Jumlah Responden",
            color="Jumlah Responden",
            color_continuous_scale="Blues",
        )
        fig.update_layout(
            height=max(350, 38 * len(source_counts)),
            coloraxis_showscale=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="white",
            yaxis={"categoryorder": "total ascending"},
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Statistik variabel numerik")
    st.dataframe(raw_df[numeric_columns].describe().T.round(2), use_container_width=True)

    with st.expander("Lihat korelasi antarvariabel numerik"):
        corr = raw_df[numeric_columns].corr()
        fig, ax = plt.subplots(figsize=(12, 7))
        sns.heatmap(
            corr,
            cmap="YlGn",
            center=0,
            annot=True,
            fmt=".2f",
            linewidths=.4,
            ax=ax,
        )
        ax.set_title("Korelasi Variabel Numerik")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)


# ============================================================
# PAGE: PERSIAPAN DATA
# ============================================================
elif page == "Persiapan Data":
    page_header(
        "DATA PREPARATION",
        "Persiapan Data",
        "Variabel numerik diseragamkan skalanya, kemudian diringkas menjadi komponen utama untuk proses clustering.",
    )

    st.markdown("#### Variabel yang digunakan")
    st.write(", ".join(selected_features))
    if constant_features:
        st.warning(
            "Variabel tanpa variasi dikeluarkan dari perhitungan: "
            + ", ".join(constant_features)
        )

    a, b, c = st.columns(3)
    a.metric("Variabel awal", len(selected_features))
    b.metric("Variabel aktif", X_scaled.shape[1])
    c.metric("Nilai kosong yang ditangani", missing_total)

    st.markdown("#### 1. Standardisasi")
    st.write(
        "StandardScaler mengubah setiap variabel agar memiliki rata-rata mendekati "
        "0 dan standar deviasi mendekati 1. Dengan begitu, variabel berskala besar "
        "tidak otomatis mendominasi perhitungan jarak."
    )
    st.dataframe(X_scaled.head(10).round(3), use_container_width=True)

    st.markdown("#### 2. Reduksi dimensi dengan PCA")
    st.write(
        f"Saat ini digunakan **{X_pca.shape[1]} komponen utama**. "
        f"Komponen tersebut mempertahankan **{pca_summary['Varians Dijelaskan (%)'].sum():.2f}%** "
        "variasi dari variabel yang dianalisis."
    )

    fig = px.line(
        pca_summary,
        x="Komponen",
        y="Varians Kumulatif (%)",
        markers=True,
        title="Varians Kumulatif PCA",
    )
    fig.add_hline(y=80, line_dash="dash", line_color="#3EB489", annotation_text="80%")
    fig.add_hline(y=90, line_dash="dash", line_color="#26765B", annotation_text="90%")
    fig.update_layout(
        height=380,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="white",
        yaxis=dict(range=[0, 105], gridcolor="#E9EEF5"),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(pca_summary.round(4), hide_index=True, use_container_width=True)

    with st.expander("Lihat data hasil PCA"):
        st.dataframe(X_pca.head(15).round(4), use_container_width=True)

    st.markdown(
        """
        <div class="soft-note">
          <b>Mengapa PCA digunakan?</b><br>
          PCA merangkum informasi dari beberapa variabel menjadi komponen utama.
          Hasilnya membantu menyederhanakan data dan menyediakan ruang yang sama
          untuk divisualisasikan serta dianalisis dengan ketiga metode clustering.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# PAGE: K-MEANS
# ============================================================
elif page == "K-Means":
    page_header(
        "METHOD 01",
        "K-Means Clustering",
        "Kelompok dibentuk berdasarkan kedekatan setiap responden terhadap centroid atau titik pusat kelompok.",
    )

    st.markdown(
        f'<div class="soft-note">Pengaturan aktif: <b>K = {cfg["kmeans_k"]}</b>. '
        "Ubah jumlah cluster melalui menu Pengaturan model di sidebar.</div>",
        unsafe_allow_html=True,
    )
    st.write("")
    show_metric_row(metrics_kmeans, "K-Means")

    left, right = st.columns([1.45, 1])
    with left:
        st.plotly_chart(
            scatter_figure(X_pca, labels_kmeans, "K-Means"),
            use_container_width=True,
        )
    with right:
        st.plotly_chart(
            bar_distribution_figure(labels_kmeans, "K-Means"),
            use_container_width=True,
        )
        st.dataframe(
            distribution_table(labels_kmeans, "K-Means"),
            hide_index=True,
            use_container_width=True,
        )

    show_profile(labels_kmeans, "K-Means")
    show_evaluation_explainer()

    st.markdown("#### Eksplorasi jumlah cluster")
    st.write(
        "Uji beberapa nilai K untuk melihat perubahan kualitas pengelompokan. "
        "Tabel akan muncul setelah tombol dijalankan."
    )
    if st.button("Uji K = 2 sampai 8", key="run_kmeans_search", type="primary"):
        with st.spinner("Menghitung evaluasi beberapa nilai K..."):
            st.session_state.kmeans_search_result = search_kmeans_k(X_pca)

    if "kmeans_search_result" in st.session_state:
        search_result = st.session_state.kmeans_search_result
        st.dataframe(search_result.round(4), hide_index=True, use_container_width=True)
        best_sil = search_result.loc[search_result["Silhouette Score"].idxmax()]
        best_dbi = search_result.loc[search_result["Davies-Bouldin Index"].idxmin()]
        best_ch = search_result.loc[search_result["Calinski-Harabasz Index"].idxmax()]
        st.info(
            f"Nilai K tertinggi menurut Silhouette: **{int(best_sil['Jumlah Cluster (K)'])}** · "
            f"Davies-Bouldin: **{int(best_dbi['Jumlah Cluster (K)'])}** · "
            f"Calinski-Harabasz: **{int(best_ch['Jumlah Cluster (K)'])}**."
        )
    show_evaluation_explainer()


# ============================================================
# PAGE: DBSCAN
# ============================================================
elif page == "DBSCAN":
    page_header(
        "METHOD 02",
        "DBSCAN Clustering",
        "Kelompok dibentuk dari kepadatan titik. Responden yang berada di area dengan kepadatan rendah dapat teridentifikasi sebagai noise.",
    )

    st.markdown(
        f'<div class="soft-note">Pengaturan aktif: <b>eps = {cfg["dbscan_eps"]:.1f}</b> · '
        f'<b>Min Samples = {cfg["dbscan_min_samples"]}</b>. '
        "Ubah parameter melalui menu Pengaturan model di sidebar.</div>",
        unsafe_allow_html=True,
    )
    st.write("")
    show_metric_row(metrics_dbscan, "DBSCAN")

    left, right = st.columns([1.45, 1])
    with left:
        st.plotly_chart(
            scatter_figure(X_pca, labels_dbscan, "DBSCAN"),
            use_container_width=True,
        )
    with right:
        st.plotly_chart(
            bar_distribution_figure(labels_dbscan, "DBSCAN"),
            use_container_width=True,
        )
        st.dataframe(
            distribution_table(labels_dbscan, "DBSCAN"),
            hide_index=True,
            use_container_width=True,
        )

    if metrics_dbscan["Jumlah Cluster"] < 2:
        st.warning(
            "Konfigurasi saat ini belum menghasilkan setidaknya dua cluster. "
            "Coba sesuaikan nilai eps atau Min Samples."
        )
    if metrics_dbscan["Jumlah Noise"] > 0:
        st.info(
            f"Ada {metrics_dbscan['Jumlah Noise']} responden yang terdeteksi sebagai noise. "
            "Noise bukan cluster tambahan; titik tersebut tidak memenuhi kriteria "
            "kepadatan untuk dimasukkan ke cluster."
        )

    show_profile(labels_dbscan, "DBSCAN")
    show_evaluation_explainer()

    st.markdown("#### K-Distance Plot")
    st.write(
        "K-Distance Plot membantu memperkirakan nilai eps. Perhatikan bagian kurva "
        "yang mulai menanjak tajam sebagai petunjuk awal batas jarak."
    )
    n_neighbors = min(cfg["k_distance_neighbors"], len(X_pca))
    nn = NearestNeighbors(n_neighbors=n_neighbors)
    distances, _ = nn.fit(X_pca).kneighbors(X_pca)
    k_distances = np.sort(distances[:, -1])
    kd_df = pd.DataFrame({
        "Urutan Responden": np.arange(1, len(k_distances) + 1),
        "Jarak ke Tetangga ke-k": k_distances,
    })
    fig = px.line(
        kd_df,
        x="Urutan Responden",
        y="Jarak ke Tetangga ke-k",
        title=f"K-Distance Plot ({n_neighbors}-Nearest Neighbors)",
    )
    fig.update_layout(
        height=370,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="white",
        yaxis=dict(gridcolor="#E9EEF5"),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Pencarian parameter")
    st.write(
        "Jelajahi kombinasi eps dan Min Samples untuk melihat jumlah cluster "
        "serta proporsi noise yang terbentuk."
    )
    if st.button("Jalankan pencarian parameter DBSCAN", key="run_dbscan_search", type="primary"):
        with st.spinner("Menguji kombinasi parameter DBSCAN..."):
            st.session_state.dbscan_search_result = search_dbscan_parameters(X_pca)
            st.session_state.dbscan_eps_evaluation = evaluate_dbscan_eps(X_pca)

    if "dbscan_search_result" in st.session_state:
        scan = st.session_state.dbscan_search_result
        valid = scan[scan["Jumlah Cluster"] >= 2].copy()
        candidates = valid[valid["Noise (%)"] <= 20].copy()
        candidates = candidates.sort_values(
            ["Noise (%)", "Jumlah Cluster", "Epsilon"]
        )
        st.metric("Kombinasi dengan ≥ 2 cluster", len(valid))
        st.metric("Kombinasi dengan noise ≤ 20%", len(candidates))
        st.markdown("**Kandidat parameter dengan noise maksimal 20%**")
        st.dataframe(
            candidates.head(30).round(3),
            hide_index=True,
            use_container_width=True,
        )
        st.caption(
            "Kandidat ditampilkan sebagai bahan eksplorasi. Pilihan parameter tetap "
            "perlu mempertimbangkan jumlah cluster, noise, dan karakteristik data."
        )
        st.markdown("**Evaluasi eps 2,1–2,7 dengan Min Samples = 2**")
        st.dataframe(
            st.session_state.dbscan_eps_evaluation.round(4),
            hide_index=True,
            use_container_width=True,
        )


# ============================================================
# PAGE: K-MEDOIDS
# ============================================================
elif page == "K-Medoids":
    page_header(
        "METHOD 03",
        "K-Medoids Clustering",
        "Setiap kelompok direpresentasikan oleh medoid, yaitu responden aktual yang paling mewakili kelompok berdasarkan total jarak.",
    )

    st.markdown(
        f'<div class="soft-note">Pengaturan aktif: <b>K = {cfg["kmedoids_k"]}</b> · '
        "Algoritma: <b>Partitioning Around Medoids (PAM)</b>.</div>",
        unsafe_allow_html=True,
    )
    st.write("")
    show_metric_row(metrics_kmedoids, "K-Medoids")
    st.metric("Total Cost", f"{kmedoids_cost:.4f}")

    left, right = st.columns([1.45, 1])
    with left:
        st.plotly_chart(
            scatter_figure(
                X_pca, labels_kmedoids, "K-Medoids", medoids=medoids_kmedoids
            ),
            use_container_width=True,
        )
    with right:
        st.plotly_chart(
            bar_distribution_figure(labels_kmedoids, "K-Medoids"),
            use_container_width=True,
        )
        st.dataframe(
            distribution_table(labels_kmedoids, "K-Medoids"),
            hide_index=True,
            use_container_width=True,
        )

    st.markdown("#### Responden yang menjadi medoid")
    medoid_view = raw_df.iloc[medoids_kmedoids].copy()
    medoid_view.insert(0, "Nomor Responden", medoids_kmedoids + 1)
    medoid_view.insert(
        1,
        "Kelompok",
        [f"Cluster {i}" for i in range(len(medoids_kmedoids))]
    )
    st.dataframe(medoid_view, use_container_width=True)

    st.markdown(
        """
        <div class="soft-note">
          <b>Makna tanda X pada grafik:</b><br>
          Tanda X menunjukkan medoid. Berbeda dari centroid yang merupakan
          titik hasil perhitungan, medoid selalu merupakan salah satu observasi
          yang benar-benar ada di dalam dataset.
        </div>
        """,
        unsafe_allow_html=True,
    )

    show_profile(labels_kmedoids, "K-Medoids")
    show_evaluation_explainer()

    st.markdown("#### Eksplorasi jumlah cluster")
    st.write(
        "Bandingkan beberapa nilai K untuk melihat perubahan Silhouette Score, "
        "Davies-Bouldin Index, Calinski-Harabasz Index, dan total cost."
    )

    if st.button(
        "Uji K = 2 sampai 8",
        key="run_kmedoids_search",
        type="primary"
    ):
        with st.spinner(
            "Menghitung beberapa konfigurasi K-Medoids. "
            "Proses ini dapat memerlukan waktu..."
        ):
            st.session_state.kmedoids_search_result = search_kmedoids_k(X_pca)

    if "kmedoids_search_result" in st.session_state:
        search_result = st.session_state.kmedoids_search_result.copy()

        # Ranking Silhouette Score (tertinggi = terbaik)
        search_result["Rank_Silhouette"] = (
            search_result["Silhouette Score"]
            .rank(ascending=False, method="min")
        )

        # Ranking Davies-Bouldin Index (terendah = terbaik)
        search_result["Rank_Davies_Bouldin"] = (
            search_result["Davies-Bouldin Index"]
            .rank(ascending=True, method="min")
        )

        # Ranking Calinski-Harabasz Index (tertinggi = terbaik)
        search_result["Rank_Calinski_Harabasz"] = (
            search_result["Calinski-Harabasz Index"]
            .rank(ascending=False, method="min")
        )

        # Menghitung total ranking ketiga metrik
        search_result["Total_Rank"] = search_result[
            [
                "Rank_Silhouette",
                "Rank_Davies_Bouldin",
                "Rank_Calinski_Harabasz"
            ]
        ].sum(axis=1)

        # Menampilkan tabel hasil evaluasi dan ranking
        st.markdown("#### Hasil evaluasi dan ranking K-Medoids")

        st.dataframe(
            search_result.round(4),
            hide_index=True,
            use_container_width=True
        )

        # Memilih K dengan total ranking terkecil
        best = search_result.loc[
            search_result["Total_Rank"].idxmin()
        ]

        st.success(
            f"K terbaik berdasarkan Total Ranking adalah "
            f"**K = {int(best['Jumlah Cluster (K)'])}** "
            f"dengan Total Rank = {best['Total_Rank']:.0f}."
        )

        st.caption(
            "Pemilihan K dilakukan berdasarkan penjumlahan ranking "
            "Silhouette Score, Davies-Bouldin Index, dan "
            "Calinski-Harabasz Index. Total ranking terkecil "
            "menjadi konfigurasi yang direkomendasikan."
        )

# ============================================================
# PAGE: COMPARISON
# ============================================================
elif page == "Perbandingan":
    page_header(
        "MODEL COMPARISON",
        "Bandingkan Hasil Clustering",
        "Lihat bagaimana ketiga metode membentuk kelompok dan bagaimana kualitas hasilnya diukur.",
    )

    comparison = pd.DataFrame([
        {
            "Metode": "K-Means",
            "Jumlah Cluster": metrics_kmeans["Jumlah Cluster"],
            "Noise": 0,
            "Silhouette Score": metrics_kmeans["Silhouette Score"],
            "Davies-Bouldin Index": metrics_kmeans["Davies-Bouldin Index"],
            "Calinski-Harabasz Index": metrics_kmeans["Calinski-Harabasz Index"],
        },
        {
            "Metode": "DBSCAN",
            "Jumlah Cluster": metrics_dbscan["Jumlah Cluster"],
            "Noise": metrics_dbscan["Jumlah Noise"],
            "Silhouette Score": metrics_dbscan["Silhouette Score"],
            "Davies-Bouldin Index": metrics_dbscan["Davies-Bouldin Index"],
            "Calinski-Harabasz Index": metrics_dbscan["Calinski-Harabasz Index"],
        },
        {
            "Metode": "K-Medoids",
            "Jumlah Cluster": metrics_kmedoids["Jumlah Cluster"],
            "Noise": 0,
            "Silhouette Score": metrics_kmedoids["Silhouette Score"],
            "Davies-Bouldin Index": metrics_kmedoids["Davies-Bouldin Index"],
            "Calinski-Harabasz Index": metrics_kmedoids["Calinski-Harabasz Index"],
        },
    ])

    st.markdown("#### Ringkasan metrik")
    st.dataframe(comparison.round(4), hide_index=True, use_container_width=True)

    metric_to_show = st.selectbox(
        "Pilih metrik untuk dibandingkan",
        [
            "Silhouette Score",
            "Davies-Bouldin Index",
            "Calinski-Harabasz Index",
        ],
    )
    fig = px.bar(
        comparison,
        x="Metode",
        y=metric_to_show,
        color="Metode",
        text=metric_to_show,
        title=f"Perbandingan {metric_to_show}",
        color_discrete_sequence=["#3EB489", "#26765B", "#78CDB0", "#175B46", "#A6E2CB", "#4D9F82"],
    )
    fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    fig.update_layout(
        height=400,
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="white",
        yaxis=dict(gridcolor="#E9EEF5"),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Distribusi anggota kelompok")
    distribution_frames = []
    for method, labels in [
        ("K-Means", labels_kmeans),
        ("DBSCAN", labels_dbscan),
        ("K-Medoids", labels_kmedoids),
    ]:
        temp = distribution_table(labels, method)
        temp.insert(0, "Metode", method)
        distribution_frames.append(temp)
    distribution_all = pd.concat(distribution_frames, ignore_index=True)
    st.dataframe(distribution_all, hide_index=True, use_container_width=True)

    st.markdown(
        """
        <div class="soft-note">
          <b>Catatan interpretasi:</b><br>
          K-Means dan K-Medoids membagi seluruh responden ke dalam cluster.
          DBSCAN dapat menyisakan noise. Untuk DBSCAN, metrik evaluasi dihitung
          pada responden non-noise saja. Karena cakupan data yang dinilai berbeda,
          hasil metrik perlu dibaca bersama jumlah cluster, distribusi anggota,
          dan proporsi noise—bukan berdasarkan satu angka saja.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# PAGE: DOWNLOAD
# ============================================================
elif page == "Unduh Hasil":
    page_header(
        "EXPORT CENTER",
        "Unduh Hasil Analisis",
        "Simpan label cluster dan ringkasan evaluasi untuk digunakan dalam laporan atau analisis lanjutan.",
    )

    st.markdown("#### Dataset dengan label clustering")
    st.dataframe(result_df.head(15), use_container_width=True)

    csv_bytes = result_df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "⬇ Unduh seluruh hasil clustering (CSV)",
        data=csv_bytes,
        file_name="hasil_clustering_EDAran.csv",
        mime="text/csv",
        type="primary",
        use_container_width=True,
    )

    summary = pd.DataFrame([
        {
            "Metode": "K-Means",
            **metrics_kmeans,
        },
        {
            "Metode": "DBSCAN",
            **metrics_dbscan,
        },
        {
            "Metode": "K-Medoids",
            **metrics_kmedoids,
            "Total Cost": kmedoids_cost,
        },
    ])
    st.markdown("#### Ringkasan evaluasi")
    st.dataframe(summary.round(4), hide_index=True, use_container_width=True)

    st.download_button(
        "⬇ Unduh ringkasan evaluasi (CSV)",
        data=summary.to_csv(index=False).encode("utf-8-sig"),
        file_name="ringkasan_evaluasi_clustering.csv",
        mime="text/csv",
        use_container_width=True,
    )


# ============================================================
# FOOTER
# ============================================================
st.markdown("---")
st.markdown(
    """
    <div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;
                color:#8A96A9;font-size:11px;padding:4px 2px 10px 2px;">
      <span><b style="color:#53627A;">EDAran Clustering</b> · Data exploration and clustering</span>
      <span>K-Means · DBSCAN · K-Medoids</span>
    </div>
    """,
    unsafe_allow_html=True,
)
