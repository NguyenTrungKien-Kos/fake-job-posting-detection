"""Unsupervised learning analysis: TruncatedSVD, t-SNE, KMeans clustering, and ablation."""

from __future__ import annotations

from pathlib import Path
import json
import sys
import time
from typing import Any, Dict, List, Tuple
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import Normalizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import format_feature_name, load_raw_splits, load_saved_preprocessor  # noqa: E402
from src.modeling import (  # noqa: E402
    RANDOM_STATE,
    evaluate_binary_classifier,
)

warnings.filterwarnings("ignore", category=UserWarning)
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 140
plt.rcParams["axes.unicode_minus"] = False


def fit_truncated_svd(
    X_train: sparse.spmatrix,
    n_components: int = 200,
    random_state: int = RANDOM_STATE,
) -> Tuple[TruncatedSVD, np.ndarray]:
    """Fit TruncatedSVD (LSA) strictly on X_train sparse matrix."""
    svd = TruncatedSVD(n_components=min(n_components, *X_train.shape), random_state=random_state)
    X_svd = svd.fit_transform(X_train)
    return svd, X_svd


def compute_tsne_projection(
    X_svd: np.ndarray,
    y_train: np.ndarray,
    n_svd_dims: int = 50,
    sample_size: int = 3000,
    perplexity: float = 30.0,
    random_state: int = RANDOM_STATE,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a 2D t-SNE embedding on a stratified training subsample."""
    n_total = len(y_train)
    if sample_size <= n_total - len(np.unique(y_train)):
        splitter = StratifiedShuffleSplit(
            n_splits=1, train_size=sample_size, random_state=random_state
        )
        sub_idx, _ = next(splitter.split(X_svd, y_train))
    else:
        sub_idx = np.arange(n_total)

    X_sub = X_svd[sub_idx, :n_svd_dims]
    tsne = TSNE(
        n_components=2,
        perplexity=min(perplexity, len(sub_idx) - 1),
        init="pca",
        learning_rate="auto",
        random_state=random_state,
    )
    coords = tsne.fit_transform(X_sub)
    return sub_idx, coords, y_train[sub_idx]


def evaluate_kmeans_k_range(
    X_norm: np.ndarray,
    k_values: range = range(2, 11),
    silhouette_sample_size: int = 3000,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, Dict[int, KMeans]]:
    """Sweep KMeans cluster counts and record inertia (Elbow) and Silhouette scores."""
    rows: List[Dict[str, Any]] = []
    fitted_kmeans: Dict[int, KMeans] = {}
    sample_n = min(silhouette_sample_size, X_norm.shape[0])

    for k in k_values:
        if k < 2 or k >= sample_n:
            continue
        km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
        labels = km.fit_predict(X_norm)
        if len(np.unique(labels)) < k:
            continue
        sil = float(
            silhouette_score(
                X_norm,
                labels,
                sample_size=sample_n,
                random_state=random_state,
            )
        )
        fitted_kmeans[k] = km
        rows.append(
            {
                "k": int(k),
                "inertia": round(float(km.inertia_), 2),
                "silhouette_score": round(sil, 4),
            }
        )

    if not rows:
        raise ValueError("KMeans needs enough distinct samples for at least two clusters.")
    return pd.DataFrame(rows), fitted_kmeans


def summarize_clusters(
    X_train: sparse.spmatrix,
    y_train: np.ndarray,
    cluster_labels: np.ndarray,
    feature_names: np.ndarray,
    top_terms_k: int = 8,
) -> pd.DataFrame:
    """Summarize cluster sizes, fraud rates, and top TF-IDF terms per cluster."""
    overall_fake_rate = float(np.mean(y_train))
    tfidf_cols = [i for i, name in enumerate(feature_names) if name.startswith(("title_tfidf__", "text_tfidf__"))]
    X_tfidf = X_train[:, tfidf_cols]
    tfidf_names = feature_names[tfidf_cols]

    # Locate interpretable binary metadata flags if present in feature_names
    name_to_idx = {str(name): idx for idx, name in enumerate(feature_names)}
    logo_idx = name_to_idx.get("binary__has_company_logo")
    missing_prof_idx = name_to_idx.get("binary__missing_company_profile")
    tele_idx = name_to_idx.get("binary__telecommuting")

    rows: List[Dict[str, Any]] = []
    total_samples = len(y_train)
    for cid in sorted(np.unique(cluster_labels)):
        mask = cluster_labels == cid
        y_c = y_train[mask]
        n_c = int(mask.sum())
        n_fake = int((y_c == 1).sum())
        n_real = n_c - n_fake
        fake_rate = float(n_fake / n_c) if n_c else 0.0
        risk_ratio = (fake_rate / overall_fake_rate) if overall_fake_rate > 0 else 0.0

        mean_tfidf = np.asarray(X_tfidf[mask].mean(axis=0)).ravel()
        top_idx = np.argsort(mean_tfidf)[-top_terms_k:][::-1]
        top_terms = [
            format_feature_name(str(tfidf_names[i])).replace("[text] ", "").replace("[title] ", "title:")
            for i in top_idx
            if mean_tfidf[i] > 0
        ]

        row: Dict[str, Any] = {
            "cluster_id": int(cid),
            "n_samples": n_c,
            "share_pct": round(n_c / total_samples * 100.0, 2),
            "n_real": n_real,
            "n_fake": n_fake,
            "fake_rate_pct": round(fake_rate * 100.0, 2),
            "risk_ratio_vs_avg": round(risk_ratio, 2),
            "top_tfidf_terms": ", ".join(top_terms),
        }
        if logo_idx is not None:
            logo_vals = X_train[mask, logo_idx].toarray().ravel()
            row["has_logo_pct"] = round(float((logo_vals > 0).mean() * 100.0), 1)
        if missing_prof_idx is not None:
            miss_vals = X_train[mask, missing_prof_idx].toarray().ravel()
            row["missing_profile_pct"] = round(float((miss_vals > 0).mean() * 100.0), 1)
        if tele_idx is not None:
            tele_vals = X_train[mask, tele_idx].toarray().ravel()
            row["telecommuting_pct"] = round(float((tele_vals > 0).mean() * 100.0), 1)

        rows.append(row)

    return pd.DataFrame(rows).sort_values("fake_rate_pct", ascending=False).reset_index(drop=True)


def run_svd_ablation(
    X_train: sparse.spmatrix,
    y_train: np.ndarray,
    X_val: sparse.spmatrix,
    y_val: np.ndarray,
    svd_full: TruncatedSVD,
    X_train_svd: np.ndarray,
    dims_to_test: Tuple[int, ...] = (50, 100, 200),
) -> pd.DataFrame:
    """Compare LogisticRegression (class_weight='balanced') on full sparse features vs SVD."""
    records: List[Dict[str, Any]] = []

    t0 = time.perf_counter()
    clf_full = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)
    clf_full.fit(X_train, y_train)
    fit_full = time.perf_counter() - t0
    m_full = evaluate_binary_classifier(clf_full, X_val, y_val)
    records.append(
        {
            "representation": f"Full Sparse ({X_train.shape[1]:,} dims)",
            "n_features": int(X_train.shape[1]),
            "explained_variance_pct": 100.0,
            "fit_time_sec": round(fit_full, 3),
            "val_accuracy": round(float(m_full["accuracy"]), 4),
            "val_precision": round(float(m_full["precision"]), 4),
            "val_recall": round(float(m_full["recall"]), 4),
            "val_f1": round(float(m_full["f1"]), 4),
            "val_roc_auc": round(float(m_full["roc_auc"]), 4),
            "val_average_precision": round(float(m_full["average_precision"]), 4),
        }
    )

    # Pre-transform X_val once using the fitted 200-D SVD and slice leading components
    X_val_svd = svd_full.transform(X_val)
    cum_var = np.cumsum(svd_full.explained_variance_ratio_)

    for dim in dims_to_test:
        if dim > X_train_svd.shape[1]:
            continue
        X_tr_d = X_train_svd[:, :dim]
        X_va_d = X_val_svd[:, :dim]
        t0 = time.perf_counter()
        clf_svd = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE)
        clf_svd.fit(X_tr_d, y_train)
        fit_svd = time.perf_counter() - t0
        m_svd = evaluate_binary_classifier(clf_svd, X_va_d, y_val)
        records.append(
            {
                "representation": f"TruncatedSVD ({dim} dims)",
                "n_features": int(dim),
                "explained_variance_pct": round(float(cum_var[dim - 1] * 100.0), 2),
                "fit_time_sec": round(fit_svd, 3),
                "val_accuracy": round(float(m_svd["accuracy"]), 4),
                "val_precision": round(float(m_svd["precision"]), 4),
                "val_recall": round(float(m_svd["recall"]), 4),
                "val_f1": round(float(m_svd["f1"]), 4),
                "val_roc_auc": round(float(m_svd["roc_auc"]), 4),
                "val_average_precision": round(float(m_svd["average_precision"]), 4),
            }
        )

    return pd.DataFrame(records)


def plot_svd_variance_and_2d(
    svd_full: TruncatedSVD,
    X_train_svd: np.ndarray,
    y_train: np.ndarray,
    tsne_coords: np.ndarray,
    tsne_y: np.ndarray,
    out_path: Path,
) -> None:
    """Plot cumulative explained variance of TruncatedSVD alongside 2D SVD & t-SNE maps."""
    cum_var = np.cumsum(svd_full.explained_variance_ratio_) * 100.0
    dims = np.arange(1, len(cum_var) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0))

    # Panel 1: Cumulative explained variance
    axes[0].plot(dims, cum_var, color="#1d3557", linewidth=2.2)
    for ref_dim, col in [(50, "#457b9d"), (100, "#2a9d8f"), (200, "#e76f51")]:
        if ref_dim <= len(cum_var):
            val = cum_var[ref_dim - 1]
            axes[0].axvline(ref_dim, linestyle="--", color=col, alpha=0.75, linewidth=1.2)
            axes[0].scatter([ref_dim], [val], color=col, zorder=5)
            axes[0].annotate(
                f"{ref_dim}D: {val:.1f}%",
                xy=(ref_dim, val),
                xytext=(max(ref_dim - 45, 5), min(val + 4.0, 96)),
                fontsize=8.5,
                fontweight="bold",
                color=col,
            )
    axes[0].set_title("TruncatedSVD — Phương sai tích lũy", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Số chiều (n_components)")
    axes[0].set_ylabel("Explained Variance Ratio tích lũy (%)")
    axes[0].set_ylim(0, max(cum_var[-1] * 1.18, 25))

    # Panel 2: 2D TruncatedSVD projection
    real_mask = y_train == 0
    fake_mask = y_train == 1
    axes[1].scatter(
        X_train_svd[real_mask, 0], X_train_svd[real_mask, 1],
        s=10, alpha=0.28, color="#2a9d8f", label=f"Real (0) n={real_mask.sum():,}", rasterized=True
    )
    axes[1].scatter(
        X_train_svd[fake_mask, 0], X_train_svd[fake_mask, 1],
        s=18, alpha=0.75, color="#e63946", label=f"Fake (1) n={fake_mask.sum():,}", rasterized=True
    )
    axes[1].set_title("Chiếu 2D bằng TruncatedSVD (Train)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("SVD Component 1")
    axes[1].set_ylabel("SVD Component 2")
    axes[1].legend(loc="upper right", fontsize=8.5, markerscale=1.4)

    # Panel 3: 2D t-SNE projection on 50D SVD
    t_real = tsne_y == 0
    t_fake = tsne_y == 1
    axes[2].scatter(
        tsne_coords[t_real, 0], tsne_coords[t_real, 1],
        s=12, alpha=0.35, color="#2a9d8f", label=f"Real (0) n={t_real.sum():,}", rasterized=True
    )
    axes[2].scatter(
        tsne_coords[t_fake, 0], tsne_coords[t_fake, 1],
        s=24, alpha=0.85, color="#e63946", label=f"Fake (1) n={t_fake.sum():,}", rasterized=True
    )
    axes[2].set_title("Chiếu 2D bằng t-SNE sau TruncatedSVD", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("t-SNE Dim 1")
    axes[2].set_ylabel("t-SNE Dim 2")
    axes[2].legend(loc="upper right", fontsize=8.5, markerscale=1.4)

    fig.suptitle(
        "Học máy không giám sát — Giảm chiều dữ liệu (TruncatedSVD & t-SNE trên tập Train)",
        fontsize=13, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_kmeans_analysis(
    df_k: pd.DataFrame,
    selected_k: int,
    df_clusters: pd.DataFrame,
    overall_fake_pct: float,
    tsne_coords: np.ndarray,
    tsne_clusters: np.ndarray,
    out_path: Path,
) -> None:
    """Plot Elbow/Silhouette selection, cluster fraud rates, and t-SNE cluster map."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5))

    # 1. Elbow Method
    axes[0, 0].plot(df_k["k"], df_k["inertia"], marker="o", color="#264653", linewidth=2)
    axes[0, 0].axvline(selected_k, linestyle="--", color="#e63946", linewidth=1.3, label=f"Selected k={selected_k}")
    axes[0, 0].set_title("Elbow Method — Inertia theo số cụm k", fontsize=11, fontweight="bold")
    axes[0, 0].set_xlabel("Số cụm (k)")
    axes[0, 0].set_ylabel("Inertia (SSE)")
    axes[0, 0].set_xticks(df_k["k"])
    axes[0, 0].legend(loc="upper right")

    # 2. Silhouette Score
    axes[0, 1].plot(df_k["k"], df_k["silhouette_score"], marker="s", color="#2a9d8f", linewidth=2)
    sel_sil = float(df_k.loc[df_k["k"] == selected_k, "silhouette_score"].iloc[0])
    axes[0, 1].axvline(selected_k, linestyle="--", color="#e63946", linewidth=1.3)
    axes[0, 1].scatter([selected_k], [sel_sil], color="#e63946", s=70, zorder=5, label=f"k={selected_k} (Sil={sel_sil:.4f})")
    axes[0, 1].set_title("Silhouette Score theo số cụm k", fontsize=11, fontweight="bold")
    axes[0, 1].set_xlabel("Số cụm (k)")
    axes[0, 1].set_ylabel("Silhouette Score")
    axes[0, 1].set_xticks(df_k["k"])
    axes[0, 1].legend(loc="upper right")

    # 3. Fake rate per cluster
    df_c_plot = df_clusters.sort_values("fake_rate_pct", ascending=True).reset_index(drop=True)
    y_labels = [
        f"Cluster {int(r['cluster_id'])} (n={int(r['n_samples']):,})"
        for _, r in df_c_plot.iterrows()
    ]
    bar_colors = [
        "#e63946" if r["fake_rate_pct"] >= overall_fake_pct * 1.5 else (
            "#f4a261" if r["fake_rate_pct"] > overall_fake_pct else "#457b9d"
        )
        for _, r in df_c_plot.iterrows()
    ]
    bars = axes[1, 0].barh(y_labels, df_c_plot["fake_rate_pct"], color=bar_colors)
    axes[1, 0].axvline(
        overall_fake_pct, linestyle="--", color="#1d3557", linewidth=1.4,
        label=f"Trung bình toàn tập Train ({overall_fake_pct:.2f}%)"
    )
    axes[1, 0].set_xlim(0, max(df_c_plot["fake_rate_pct"].max() * 1.25, overall_fake_pct * 1.5))
    axes[1, 0].set_xlabel("Tỉ lệ tin giả trong cụm (%)")
    axes[1, 0].set_title(f"Tỉ lệ Tin giả (Fake) theo từng cụm KMeans (k={selected_k})", fontsize=11, fontweight="bold")
    axes[1, 0].legend(loc="lower right", fontsize=8.5)
    for bar, (_, r) in zip(bars, df_c_plot.iterrows()):
        w = bar.get_width()
        axes[1, 0].text(
            w + 0.2, bar.get_y() + bar.get_height() / 2,
            f"{w:.2f}% ({int(r['n_fake'])}/{int(r['n_samples'])})",
            va="center", fontsize=8.5,
        )

    # 4. t-SNE colored by KMeans cluster
    palette = sns.color_palette("tab10", n_colors=selected_k)
    for cid in range(selected_k):
        cmask = tsne_clusters == cid
        axes[1, 1].scatter(
            tsne_coords[cmask, 0], tsne_coords[cmask, 1],
            s=14, alpha=0.65, color=palette[cid], label=f"Cluster {cid}", rasterized=True
        )
    axes[1, 1].set_title(f"Phân bố các cụm KMeans (k={selected_k}) trên không gian t-SNE", fontsize=11, fontweight="bold")
    axes[1, 1].set_xlabel("t-SNE Dim 1")
    axes[1, 1].set_ylabel("t-SNE Dim 2")
    axes[1, 1].legend(loc="best", fontsize=8, ncol=2, markerscale=1.4)

    fig.suptitle(
        "Học máy không giám sát — Phân cụm KMeans & Khám phá nhóm tin tuyển dụng rủi ro cao",
        fontsize=13, fontweight="bold", y=1.01,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_comparison(df_ablation: pd.DataFrame, out_path: Path) -> None:
    """Plot Validation F1/PR-AUC vs Fit Time across Full Sparse and TruncatedSVD."""
    df_plot = df_ablation.iloc[::-1].reset_index(drop=True)
    y_pos = np.arange(len(df_plot))
    h = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6), sharey=True)

    b1 = axes[0].barh(y_pos + h / 2, df_plot["val_f1"], h, label="Validation F1 (Fake)", color="#e76f51")
    b2 = axes[0].barh(y_pos - h / 2, df_plot["val_average_precision"], h, label="Validation PR-AUC", color="#264653")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(df_plot["representation"], fontsize=9.5)
    axes[0].set_xlim(0, 1.12)
    axes[0].set_xlabel("Score")
    axes[0].set_title("Hiệu năng phân loại (LogisticRegression balanced)", fontsize=11, fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=8.5)
    for bars in (b1, b2):
        for bar in bars:
            w = bar.get_width()
            axes[0].text(w + 0.01, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", fontsize=8.5)

    b3 = axes[1].barh(y_pos, df_plot["fit_time_sec"], 0.45, color="#457b9d")
    axes[1].set_xlim(0, max(df_plot["fit_time_sec"].max() * 1.25, 0.5))
    axes[1].set_xlabel("Thời gian huấn luyện (giây)")
    axes[1].set_title("Tốc độ huấn luyện (Full Sparse vs TruncatedSVD)", fontsize=11, fontweight="bold")
    for bar in b3:
        w = bar.get_width()
        axes[1].text(w + 0.03, bar.get_y() + bar.get_height() / 2, f"{w:.3f}s", va="center", fontsize=8.5)

    fig.suptitle(
        f"Đối chiếu giảm chiều dữ liệu (TruncatedSVD) với ma trận gốc ({df_ablation.iloc[0]['n_features']:,} đặc trưng)",
        fontsize=12.5, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run_unsupervised_pipeline() -> Dict[str, Any]:
    """Execute full unsupervised pipeline and save CSV/JSON reports and figures."""
    data_dir = PROJECT_ROOT / "data"
    models_dir = PROJECT_ROOT / "models"
    reports_dir = PROJECT_ROOT / "reports"
    figures_dir = reports_dir / "figures"
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    preprocessor = load_saved_preprocessor(models_dir / "preprocessor.joblib")
    raw_splits = load_raw_splits(data_dir, legacy=getattr(preprocessor, "split_version_", 1) == 1)
    X_train_raw, y_train = raw_splits["train"]
    X_val_raw, y_val = raw_splits["val"]

    # Transform using the saved preprocessor so TF-IDF indices match feature_names 100%
    X_train = sparse.csr_matrix(preprocessor.transform(X_train_raw))
    X_val = sparse.csr_matrix(preprocessor.transform(X_val_raw))
    feature_names = preprocessor.named_steps["column_transformer"].get_feature_names_out()

    print(f"Loaded X_train={X_train.shape}, X_val={X_val.shape} | Fake rate={y_train.mean()*100:.2f}%")

    # 1. Dimensionality Reduction: TruncatedSVD (200D) + t-SNE (2D)
    print("\n=== 1. Dimensionality Reduction (TruncatedSVD & t-SNE) ===")
    svd_full, X_train_svd = fit_truncated_svd(X_train, n_components=200, random_state=RANDOM_STATE)
    cum_var = np.cumsum(svd_full.explained_variance_ratio_)
    report_dims = sorted({d for d in (2, 10, 50, 100, 150, 200) if d <= len(cum_var)} | {len(cum_var)})
    for d in report_dims:
        print(f"  SVD {d:>3} components -> explained variance = {cum_var[d - 1]*100:.2f}%")

    sub_idx, tsne_coords, tsne_y = compute_tsne_projection(
        X_train_svd, y_train, n_svd_dims=50, sample_size=3000, random_state=RANDOM_STATE
    )

    # 2. KMeans Clustering on L2-normalized SVD-100 space
    cluster_dims = min(100, X_train_svd.shape[1])
    print(f"\n=== 2. KMeans Clustering (Elbow & Silhouette on L2-normalized SVD-{cluster_dims}) ===")
    normalizer = Normalizer(copy=True)
    X_norm = normalizer.fit_transform(X_train_svd[:, :cluster_dims])
    df_k, fitted_kmeans = evaluate_kmeans_k_range(
        X_norm, k_values=range(2, 11), silhouette_sample_size=3000, random_state=RANDOM_STATE
    )
    print(df_k.to_string(index=False))

    # Select best k >= 4 by silhouette score to obtain meaningful thematic job groups
    min_k = 4 if df_k["k"].max() >= 4 else 2
    candidates = df_k[df_k["k"] >= min_k]
    selected_k = int(candidates.sort_values("silhouette_score", ascending=False).iloc[0]["k"])
    km_best = fitted_kmeans[selected_k]
    cluster_labels = km_best.labels_
    print(f"\nSelected k={selected_k} (highest Silhouette among k >= {min_k})")

    df_clusters = summarize_clusters(X_train, y_train, cluster_labels, feature_names, top_terms_k=8)
    print("\n=== Cluster Fraud Summary ===")
    print(df_clusters.to_string(index=False))

    # 3. Ablation: Full Sparse vs TruncatedSVD for LogisticRegression
    print("\n=== 3. Dimensionality Reduction Ablation (LogisticRegression class_weight='balanced') ===")
    df_ablation = run_svd_ablation(
        X_train, y_train, X_val, y_val, svd_full, X_train_svd,
        dims_to_test=tuple(sorted({50, 100, len(cum_var)})),
    )
    print(df_ablation.to_string(index=False))

    # Save reports and figures
    df_k.to_csv(reports_dir / "unsupervised_k_selection.csv", index=False)
    df_clusters.to_csv(reports_dir / "unsupervised_clusters.csv", index=False)
    df_ablation.to_csv(reports_dir / "svd_ablation.csv", index=False)

    plot_svd_variance_and_2d(
        svd_full, X_train_svd, y_train, tsne_coords, tsne_y,
        figures_dir / "13_svd_variance_and_2d.png",
    )
    plot_kmeans_analysis(
        df_k, selected_k, df_clusters, float(y_train.mean() * 100.0),
        tsne_coords, cluster_labels[sub_idx],
        figures_dir / "14_kmeans_clusters.png",
    )
    plot_ablation_comparison(
        df_ablation,
        figures_dir / "15_svd_ablation_comparison.png",
    )

    summary_payload: Dict[str, Any] = {
        "train_shape": list(X_train.shape),
        "train_fake_rate_pct": round(float(y_train.mean() * 100.0), 2),
        "svd_explained_variance_pct": {
            str(d): round(float(cum_var[d - 1] * 100.0), 2) for d in report_dims
        },
        "tsne_subsample_size": int(len(sub_idx)),
        "kmeans_selected_k": selected_k,
        "kmeans_selection_basis": f"Highest Silhouette Score among k >= {min_k} on L2-normalized SVD-{cluster_dims}",
        "highest_risk_cluster": df_clusters.iloc[0].to_dict(),
        "lowest_risk_cluster": df_clusters.iloc[-1].to_dict(),
    }
    with open(reports_dir / "unsupervised_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)

    print(f"\nSaved unsupervised reports and 3 figures to: {reports_dir}")
    return summary_payload


if __name__ == "__main__":
    run_unsupervised_pipeline()
