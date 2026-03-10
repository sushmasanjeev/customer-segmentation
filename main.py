# ============================================================
#  Customer Segmentation System — main.py
#  Full Pipeline: Load → Clean → EDA → Features → Cluster → Visualize → Dashboard
# ============================================================

import os
import warnings
import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score
from scipy.cluster.hierarchy import dendrogram, linkage

warnings.filterwarnings("ignore")

# ── Output directory ────────────────────────────────────────
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

DATA_PATH = os.path.join(os.path.dirname(__file__), "data", "mall_customers.csv")


# ============================================================
# STEP 1 — DATA LOADING
# ============================================================
def load_data(path: str) -> pd.DataFrame:
    print("\n" + "=" * 55)
    print("  STEP 1: Loading Dataset")
    print("=" * 55)

    if not os.path.exists(path):
        print(f"[INFO] Dataset not found at '{path}'.")
        print("[INFO] Generating synthetic mall-customer data …")
        np.random.seed(42)
        n = 200
        df = pd.DataFrame({
            "CustomerID":   range(1, n + 1),
            "Gender":       np.random.choice(["Male", "Female"], n),
            "Age":          np.random.randint(18, 70, n),
            "AnnualIncome": np.random.randint(15, 140, n),
            "SpendingScore": np.random.randint(1, 100, n),
        })
        df.to_csv(path, index=False)
        print(f"[INFO] Synthetic dataset saved → {path}")
    else:
        df = pd.read_csv(path)
        print(f"[INFO] Dataset loaded from → {path}")

    print(f"\nShape      : {df.shape}")
    print(f"Columns    : {list(df.columns)}")
    print(f"\nFirst 5 rows:\n{df.head()}")
    print(f"\nMissing values:\n{df.isnull().sum()}")
    return df


# ============================================================
# STEP 2 — DATA CLEANING & PREPROCESSING
# ============================================================
def preprocess(df: pd.DataFrame):
    print("\n" + "=" * 55)
    print("  STEP 2: Data Cleaning & Preprocessing")
    print("=" * 55)

    df = df.drop_duplicates()
    df = df.fillna(df.median(numeric_only=True))

    # Standardise column names
    rename_map = {}
    for col in df.columns:
        c = col.strip().replace(" ", "")
        if "income" in col.lower():
            c = "AnnualIncome"
        elif "spending" in col.lower() or "score" in col.lower():
            c = "SpendingScore"
        rename_map[col] = c
    df.rename(columns=rename_map, inplace=True)

    # Encode Gender
    if "Gender" in df.columns:
        le = LabelEncoder()
        df["Gender"] = le.fit_transform(df["Gender"].astype(str))
        print("[INFO] 'Gender' encoded  (Male=1 / Female=0)")

    feature_cols = ["Age", "AnnualIncome", "SpendingScore"]
    feature_cols = [c for c in feature_cols if c in df.columns]

    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[feature_cols])
    scaled_df = pd.DataFrame(scaled, columns=feature_cols)

    print(f"[INFO] Features scaled   : {feature_cols}")
    print(f"[INFO] Final shape       : {df.shape}")
    return df, scaled_df, feature_cols


# ============================================================
# STEP 3 — EXPLORATORY DATA ANALYSIS
# ============================================================
def eda(df: pd.DataFrame, feature_cols: list):
    print("\n" + "=" * 55)
    print("  STEP 3: Exploratory Data Analysis")
    print("=" * 55)

    num_cols = [c for c in feature_cols if c in df.columns]

    # — Distribution plots ——————————————————————————————————
    fig, axes = plt.subplots(1, len(num_cols), figsize=(5 * len(num_cols), 4))
    if len(num_cols) == 1:
        axes = [axes]
    for ax, col in zip(axes, num_cols):
        ax.hist(df[col], bins=20, color="steelblue", edgecolor="black", alpha=0.85)
        ax.set_title(f"Distribution of {col}", fontsize=12)
        ax.set_xlabel(col)
        ax.set_ylabel("Count")
    plt.suptitle("Feature Distributions", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "distributions.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {out}")

    # — Correlation heatmap ————————————————————————————————
    plt.figure(figsize=(7, 5))
    corr = df[num_cols].corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f",
                linewidths=0.5, square=True)
    plt.title("Feature Correlation Heatmap", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "heatmap.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {out}")

    # — Gender vs Spending (if available) ——————————————————
    if "Gender" in df.columns and "SpendingScore" in df.columns:
        plt.figure(figsize=(6, 4))
        sns.boxplot(x="Gender", y="SpendingScore", data=df,
                    palette="Set2", width=0.5)
        plt.xticks([0, 1], ["Female", "Male"])
        plt.title("Gender vs Spending Score", fontsize=13, fontweight="bold")
        plt.tight_layout()
        out = os.path.join(OUTPUT_DIR, "gender_spending.png")
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[SAVED] {out}")

    print("[INFO] EDA complete.")


# ============================================================
# STEP 4 — FIND OPTIMAL K  (Elbow + Silhouette)
# ============================================================
def find_optimal_k(scaled_df: pd.DataFrame, k_max: int = 10) -> int:
    print("\n" + "=" * 55)
    print("  STEP 4: Finding Optimal Number of Clusters")
    print("=" * 55)

    inertia, silhouettes = [], []
    K_range = range(2, k_max + 1)

    for k in K_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(scaled_df)
        inertia.append(km.inertia_)
        silhouettes.append(silhouette_score(scaled_df, labels))

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))

    axes[0].plot(list(K_range), inertia, "bo-", linewidth=2, markersize=7)
    axes[0].set_xlabel("Number of Clusters (K)")
    axes[0].set_ylabel("Inertia")
    axes[0].set_title("Elbow Method")
    axes[0].grid(True, linestyle="--", alpha=0.6)

    axes[1].plot(list(K_range), silhouettes, "rs-", linewidth=2, markersize=7)
    axes[1].set_xlabel("Number of Clusters (K)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].set_title("Silhouette Scores")
    axes[1].grid(True, linestyle="--", alpha=0.6)

    plt.suptitle("Optimal K Selection", fontsize=14, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "elbow_curve.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {out}")

    best_k = int(K_range[int(np.argmax(silhouettes))])
    print(f"[INFO] Best K by Silhouette Score = {best_k}")
    return best_k


# ============================================================
# STEP 5 — CLUSTERING
# ============================================================
def run_clustering(df: pd.DataFrame, scaled_df: pd.DataFrame, k: int):
    print("\n" + "=" * 55)
    print(f"  STEP 5: Applying Clustering Algorithms  (K={k})")
    print("=" * 55)

    # K-Means
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    df["KMeans_Cluster"] = km.fit_predict(scaled_df)
    print(f"[KMeans]       Distribution:\n{df['KMeans_Cluster'].value_counts().to_string()}")

    # Hierarchical
    hc = AgglomerativeClustering(n_clusters=k)
    df["HC_Cluster"] = hc.fit_predict(scaled_df)
    print(f"\n[Hierarchical] Distribution:\n{df['HC_Cluster'].value_counts().to_string()}")

    # DBSCAN
    db = DBSCAN(eps=0.5, min_samples=5)
    df["DBSCAN_Cluster"] = db.fit_predict(scaled_df)
    n_db = len(set(df["DBSCAN_Cluster"])) - (1 if -1 in df["DBSCAN_Cluster"].values else 0)
    print(f"\n[DBSCAN]       Clusters found: {n_db}  (−1 = noise)")
    print(f"               Distribution:\n{df['DBSCAN_Cluster'].value_counts().to_string()}")

    # Dendrogram
    linked = linkage(scaled_df, method="ward")
    plt.figure(figsize=(12, 5))
    dendrogram(linked, truncate_mode="lastp", p=30, leaf_rotation=90)
    plt.title("Hierarchical Clustering Dendrogram", fontsize=13, fontweight="bold")
    plt.xlabel("Sample index")
    plt.ylabel("Distance")
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "dendrogram.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n[SAVED] {out}")

    return df


# ============================================================
# STEP 6 — EVALUATION
# ============================================================
def evaluate(scaled_df: pd.DataFrame, df: pd.DataFrame):
    print("\n" + "=" * 55)
    print("  STEP 6: Cluster Evaluation")
    print("=" * 55)

    results = []
    for algo, col in [("KMeans", "KMeans_Cluster"),
                      ("Hierarchical", "HC_Cluster")]:
        labels = df[col]
        if labels.nunique() < 2:
            continue
        sil = silhouette_score(scaled_df, labels)
        dbi = davies_bouldin_score(scaled_df, labels)
        results.append({"Algorithm": algo,
                         "Silhouette ↑": round(sil, 4),
                         "Davies-Bouldin ↓": round(dbi, 4)})
        print(f"[{algo:14s}]  Silhouette={sil:.4f}   Davies-Bouldin={dbi:.4f}")

    # DBSCAN — only if more than one non-noise cluster
    db_labels = df["DBSCAN_Cluster"]
    valid = db_labels[db_labels != -1]
    if valid.nunique() >= 2:
        sil = silhouette_score(scaled_df[db_labels != -1], valid)
        dbi = davies_bouldin_score(scaled_df[db_labels != -1], valid)
        results.append({"Algorithm": "DBSCAN",
                         "Silhouette ↑": round(sil, 4),
                         "Davies-Bouldin ↓": round(dbi, 4)})
        print(f"[{'DBSCAN':14s}]  Silhouette={sil:.4f}   Davies-Bouldin={dbi:.4f}")

    return pd.DataFrame(results)


# ============================================================
# STEP 7 — VISUALISATION
# ============================================================
def visualize(df: pd.DataFrame, scaled_df: pd.DataFrame, feature_cols: list):
    print("\n" + "=" * 55)
    print("  STEP 7: Visualising Clusters")
    print("=" * 55)

    palette = "tab10"

    # — 2-D scatter (Income vs Spending) ———————————————————
    if "AnnualIncome" in df.columns and "SpendingScore" in df.columns:
        plt.figure(figsize=(9, 6))
        scatter = plt.scatter(
            df["AnnualIncome"], df["SpendingScore"],
            c=df["KMeans_Cluster"], cmap=palette, s=80, edgecolors="k", linewidths=0.4
        )
        plt.colorbar(scatter, label="Cluster")
        plt.xlabel("Annual Income (k$)")
        plt.ylabel("Spending Score (1-100)")
        plt.title("Customer Segments — K-Means", fontsize=13, fontweight="bold")
        plt.tight_layout()
        out = os.path.join(OUTPUT_DIR, "clusters_2d.png")
        plt.savefig(out, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[SAVED] {out}")

    # — PCA 2-D ————————————————————————————————————————————
    pca = PCA(n_components=2, random_state=42)
    pca_result = pca.fit_transform(scaled_df)
    var = pca.explained_variance_ratio_ * 100

    plt.figure(figsize=(9, 6))
    plt.scatter(pca_result[:, 0], pca_result[:, 1],
                c=df["KMeans_Cluster"], cmap=palette, s=70,
                edgecolors="k", linewidths=0.4)
    plt.xlabel(f"PC1 ({var[0]:.1f}% variance)")
    plt.ylabel(f"PC2 ({var[1]:.1f}% variance)")
    plt.title("PCA — Customer Segments", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "pca_clusters.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {out}")

    # — Cluster profiles ———————————————————————————————————
    profile = df.groupby("KMeans_Cluster")[feature_cols].mean()
    profile.plot(kind="bar", figsize=(10, 5), colormap="Set2", edgecolor="black")
    plt.title("Cluster Feature Profiles (Mean Values)", fontsize=13, fontweight="bold")
    plt.xlabel("Cluster")
    plt.xticks(rotation=0)
    plt.legend(loc="upper right")
    plt.tight_layout()
    out = os.path.join(OUTPUT_DIR, "cluster_profiles.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[SAVED] {out}")

    print("[INFO] All static visualisations saved.")


# ============================================================
# STEP 8 — INTERACTIVE PLOTLY DASHBOARD
# ============================================================
def build_dashboard(df: pd.DataFrame, scaled_df: pd.DataFrame,
                    feature_cols: list, eval_df: pd.DataFrame):
    print("\n" + "=" * 55)
    print("  STEP 8: Building Interactive Dashboard")
    print("=" * 55)

    k = df["KMeans_Cluster"].nunique()
    colors = px.colors.qualitative.Bold

    # Segment labels
    seg_labels = {
        0: "💎 Premium",
        1: "😴 Passive",
        2: "🤔 Careful",
        3: "🔥 Impulsive",
        4: "🎯 Standard",
    }
    df["Segment"] = df["KMeans_Cluster"].map(
        lambda x: seg_labels.get(x, f"Cluster {x}")
    )

    # PCA for 3-D tab
    pca3 = PCA(n_components=3, random_state=42)
    pc = pca3.fit_transform(scaled_df)
    df["PC1"], df["PC2"], df["PC3"] = pc[:, 0], pc[:, 1], pc[:, 2]

    # Build figure with tabs via dropdown
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "Annual Income vs Spending Score",
            "Age vs Spending Score",
            "Cluster Size Distribution",
            "Cluster Feature Means",
        ),
        specs=[[{"type": "scatter"}, {"type": "scatter"}],
               [{"type": "bar"},    {"type": "bar"}]],
        vertical_spacing=0.14,
        horizontal_spacing=0.10,
    )

    for cid in sorted(df["KMeans_Cluster"].unique()):
        sub = df[df["KMeans_Cluster"] == cid]
        label = seg_labels.get(cid, f"Cluster {cid}")
        col = colors[cid % len(colors)]

        # Top-left
        if "AnnualIncome" in df.columns and "SpendingScore" in df.columns:
            fig.add_trace(go.Scatter(
                x=sub["AnnualIncome"], y=sub["SpendingScore"],
                mode="markers", name=label,
                marker=dict(color=col, size=8, opacity=0.8,
                            line=dict(width=0.5, color="black")),
                showlegend=True,
            ), row=1, col=1)

        # Top-right
        if "Age" in df.columns and "SpendingScore" in df.columns:
            fig.add_trace(go.Scatter(
                x=sub["Age"], y=sub["SpendingScore"],
                mode="markers", name=label,
                marker=dict(color=col, size=8, opacity=0.8,
                            line=dict(width=0.5, color="black")),
                showlegend=False,
            ), row=1, col=2)

    # Cluster sizes
    sizes = df["Segment"].value_counts().reset_index()
    sizes.columns = ["Segment", "Count"]
    fig.add_trace(go.Bar(
        x=sizes["Segment"], y=sizes["Count"],
        marker_color=colors[:len(sizes)],
        showlegend=False,
    ), row=2, col=1)

    # Cluster feature means
    profile = df.groupby("KMeans_Cluster")[feature_cols].mean().reset_index()
    for i, feat in enumerate(feature_cols):
        fig.add_trace(go.Bar(
            name=feat,
            x=[seg_labels.get(r, str(r)) for r in profile["KMeans_Cluster"]],
            y=profile[feat],
            marker_color=colors[i % len(colors)],
            showlegend=(True if i == 0 else False),
        ), row=2, col=2)

    fig.update_layout(
        title_text="🛍️  Customer Segmentation — Interactive Dashboard",
        title_font_size=20,
        height=750,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        barmode="group",
    )
    fig.update_xaxes(title_text="Annual Income (k$)", row=1, col=1)
    fig.update_yaxes(title_text="Spending Score",     row=1, col=1)
    fig.update_xaxes(title_text="Age",                row=1, col=2)
    fig.update_yaxes(title_text="Spending Score",     row=1, col=2)

    out = os.path.join(OUTPUT_DIR, "dashboard.html")
    fig.write_html(out)
    print(f"[SAVED] {out}")
    print("[INFO] Open dashboard.html in any browser to explore segments interactively.")


# ============================================================
# STEP 9 — CLUSTER PROFILING REPORT
# ============================================================
def print_report(df: pd.DataFrame, feature_cols: list, eval_df: pd.DataFrame):
    print("\n" + "=" * 55)
    print("  STEP 9: Cluster Profile Report")
    print("=" * 55)

    profile = df.groupby("KMeans_Cluster")[feature_cols].agg(["mean", "std"])
    profile.columns = [f"{c}_{s}" for c, s in profile.columns]
    profile["Count"] = df.groupby("KMeans_Cluster").size()
    print(profile.to_string())

    print("\n── Evaluation Scores ──────────────────────────────")
    if not eval_df.empty:
        print(eval_df.to_string(index=False))

    print("\n── Segment Labels (K-Means) ───────────────────────")
    seg_labels = {0: "💎 Premium Customers",
                  1: "😴 Passive Customers",
                  2: "🤔 Careful Spenders",
                  3: "🔥 Impulsive Buyers",
                  4: "🎯 Standard Customers"}
    for cid in sorted(df["KMeans_Cluster"].unique()):
        lbl = seg_labels.get(cid, f"Cluster {cid}")
        cnt = (df["KMeans_Cluster"] == cid).sum()
        print(f"   Cluster {cid}  →  {lbl}  ({cnt} customers)")


# ============================================================
# MAIN PIPELINE
# ============================================================
def main():
    print("\n" + "╔" + "═" * 53 + "╗")
    print("║   CUSTOMER SEGMENTATION SYSTEM — FULL PIPELINE   ║")
    print("╚" + "═" * 53 + "╝")

    df                       = load_data(DATA_PATH)
    df, scaled_df, feat_cols = preprocess(df)
    eda(df, feat_cols)
    best_k                   = find_optimal_k(scaled_df)
    df                       = run_clustering(df, scaled_df, best_k)
    eval_df                  = evaluate(scaled_df, df)
    visualize(df, scaled_df, feat_cols)
    build_dashboard(df, scaled_df, feat_cols, eval_df)
    print_report(df, feat_cols, eval_df)

    print("\n" + "=" * 55)
    print("  ✅  Pipeline complete!  All outputs saved to:")
    print(f"      {OUTPUT_DIR}")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    main()
