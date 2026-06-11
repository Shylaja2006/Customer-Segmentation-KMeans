
import os
import sys
from typing import List, Tuple

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score


DATA_FILE = "Mall_Customers.csv"
OUT_DIR = "outputs"


def ensure_out_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        print(f"Data file not found: {path}")
        sys.exit(1)
    df = pd.read_csv(path)
    return df


def validate_columns(df: pd.DataFrame, required: List[str]) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        print("Missing required columns:", missing)
        sys.exit(1)


def save_plot(fig, out_path: str) -> None:
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_distributions(df: pd.DataFrame, out_dir: str) -> None:
    fig = plt.figure(figsize=(8, 5))
    sns.histplot(df["Age"].dropna(), bins=20, kde=True)
    plt.title("Age Distribution")
    save_plot(fig, os.path.join(out_dir, "age_distribution.png"))

    fig = plt.figure(figsize=(8, 5))
    sns.histplot(df["Annual Income (k$)"].dropna(), bins=20, kde=True)
    plt.title("Annual Income Distribution")
    save_plot(fig, os.path.join(out_dir, "income_distribution.png"))

    fig = plt.figure(figsize=(8, 5))
    sns.histplot(df["Spending Score (1-100)"].dropna(), bins=20, kde=True)
    plt.title("Spending Score Distribution")
    save_plot(fig, os.path.join(out_dir, "spending_distribution.png"))


def compute_elbow(X_scaled: np.ndarray, k_range: range, out_dir: str) -> List[float]:
    wcss = []
    for k in k_range:
        kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        wcss.append(kmeans.inertia_)

    fig = plt.figure(figsize=(8, 5))
    plt.plot(list(k_range), wcss, marker='o')
    plt.title("Elbow Method")
    plt.xlabel("Number of Clusters")
    plt.ylabel("WCSS")
    plt.grid(True)
    save_plot(fig, os.path.join(out_dir, "elbow.png"))

    return wcss


def compute_silhouette_scores(X_scaled: np.ndarray, k_range: range, out_dir: str) -> List[float]:
    scores = []
    for k in k_range:
        if k < 2:
            scores.append(np.nan)
            continue
        kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        score = silhouette_score(X_scaled, labels)
        scores.append(score)

    fig = plt.figure(figsize=(8, 5))
    plt.plot(list(k_range), scores, marker='o')
    plt.title("Silhouette Scores")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Silhouette Score")
    plt.grid(True)
    save_plot(fig, os.path.join(out_dir, "silhouette.png"))

    return scores


def run_kmeans(X_scaled: np.ndarray, X_orig: np.ndarray, n_clusters: int) -> Tuple[np.ndarray, np.ndarray]:
    kmeans = KMeans(n_clusters=n_clusters, init='k-means++', random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    centroids_scaled = kmeans.cluster_centers_
    return labels, centroids_scaled


def plot_clusters(X_orig: np.ndarray, labels: np.ndarray, centroids_orig: np.ndarray, out_dir: str) -> None:
    fig = plt.figure(figsize=(10, 7))
    scatter = plt.scatter(X_orig[:, 0], X_orig[:, 1], c=labels, cmap='tab10', s=60)
    plt.scatter(centroids_orig[:, 0], centroids_orig[:, 1], s=300, marker='X', c='black')
    plt.title("Customer Segmentation (K-Means)")
    plt.xlabel("Annual Income (k$)")
    plt.ylabel("Spending Score (1-100)")
    save_plot(fig, os.path.join(out_dir, "clusters.png"))


def main():
    ensure_out_dir(OUT_DIR)
    df = load_data(DATA_FILE)

    print("Dataset Shape:", df.shape)
    print(df.head())

    required = ["CustomerID", "Gender", "Age", "Annual Income (k$)", "Spending Score (1-100)"]
    validate_columns(df, required)

    print('\nMissing Values')
    print(df.isnull().sum())
    plot_distributions(df, OUT_DIR)

    features = ["Annual Income (k$)", "Spending Score (1-100)"]
    X = df[features].values.astype(float)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    k_range = range(1, 11)
    wcss = compute_elbow(X_scaled, k_range, OUT_DIR)
    sil_scores = compute_silhouette_scores(X_scaled, k_range, OUT_DIR)

    sil_valid = [(k, s) for k, s in zip(k_range, sil_scores) if not np.isnan(s)]
    if sil_valid:
        best_k = max(sil_valid, key=lambda t: t[1])[0]
    else:
        best_k = 5

    print(f"Selected number of clusters: {best_k}")

    labels, centroids_scaled = run_kmeans(X_scaled, X, best_k)
    df['Cluster'] = labels

    centroids_orig = scaler.inverse_transform(centroids_scaled)

    out_csv = os.path.join(OUT_DIR, "Customer_Segmentation_Result.csv")
    df.to_csv(out_csv, index=False)

    print('\nCluster Counts')
    print(df['Cluster'].value_counts())

    sil_score = silhouette_score(X_scaled, labels) if len(set(labels)) > 1 else float('nan')
    print('\nSilhouette Score:', sil_score)

    plot_clusters(X, labels, centroids_orig, OUT_DIR)

    print(f"Results and plots saved to '{OUT_DIR}/'")


if __name__ == "__main__":
    main()