"""Run Step 5: Final test-set evaluation and report-ready visualizations."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import (  # noqa: E402
    evaluate_models_on_test,
    extract_top_features,
    load_models_for_evaluation,
    load_raw_splits,
    load_saved_preprocessor,
)
from src.package_model import resolve_best_model_info  # noqa: E402

warnings.filterwarnings("ignore", category=UserWarning)
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 140
plt.rcParams["axes.unicode_minus"] = False

CURVE_COLORS: Dict[str, str] = {
    "tuned_linear_svc": "#d62828",
    "tuned_mlp": "#1d3557",
    "tuned_logistic_regression": "#2a9d8f",
    "tuned_xgboost": "#f77f00",
    "tuned_random_forest": "#6a4c93",
    "baseline_multinomial_nb": "#8d99ae",
    "baseline_multinomial_nb_tfidf": "#adb5bd",
}


def plot_confusion_matrices(df_eval: pd.DataFrame, out_path: Path) -> None:
    """Plot 2x4 grid of confusion matrices for all models on the test set."""
    n_models = len(df_eval)
    fig, axes = plt.subplots(2, 4, figsize=(17.5, 8.6))
    axes_flat = axes.flat

    for idx, row in df_eval.iterrows():
        ax = axes_flat[idx]
        cm = np.array([[int(row["tn"]), int(row["fp"])], [int(row["fn"]), int(row["tp"])]])
        row_sums = cm.sum(axis=1, keepdims=True)
        pcts = np.divide(cm, np.maximum(row_sums, 1)) * 100.0

        annot = np.array(
            [
                [f"TN = {cm[0, 0]:,}\n({pcts[0, 0]:.1f}%)", f"FP = {cm[0, 1]:,}\n({pcts[0, 1]:.1f}%)"],
                [f"FN = {cm[1, 0]:,}\n({pcts[1, 0]:.1f}%)", f"TP = {cm[1, 1]:,}\n({pcts[1, 1]:.1f}%)"],
            ]
        )
        sns.heatmap(
            cm,
            annot=annot,
            fmt="",
            cmap="Blues" if row["stage"] == "Tuned" else "Greys",
            cbar=False,
            linewidths=0.8,
            linecolor="white",
            annot_kws={"fontsize": 9.5, "fontweight": "bold"},
            ax=ax,
        )
        ax.set_xticklabels(["Pred: Real (0)", "Pred: Fake (1)"], fontsize=8.5)
        ax.set_yticklabels(["True: Real (0)", "True: Fake (1)"], fontsize=8.5, rotation=0)
        ax.set_title(
            f"{row['model_name']}\nF1(Fake)={row['f1_fake']:.4f} | Bỏ sót FN={row['fn']}, Báo nhầm FP={row['fp']}",
            fontsize=9.5,
            fontweight="bold",
            pad=8,
        )

    # Use remaining panel for error-analysis summary table
    for extra_idx in range(n_models, len(axes_flat)):
        ax = axes_flat[extra_idx]
        ax.axis("off")
        if extra_idx == n_models:
            best = df_eval.iloc[0]
            total_test = int(best["tn"] + best["fp"] + best["fn"] + best["tp"])
            total_fake = int(best["fn"] + best["tp"])
            total_real = int(best["tn"] + best["fp"])
            summary_lines = [
                "Tóm tắt tập Test",
                f"• Tổng mẫu: {total_test:,}",
                f"• Tin thật (0): {total_real:,} ({total_real / total_test * 100:.2f}%)",
                f"• Tin giả (1): {total_fake:,} ({total_fake / total_test * 100:.2f}%)",
                "",
                "Mô hình tốt nhất (theo F1):",
                f"• {best['model_name']}",
                f"• Bắt đúng (TP): {best['tp']}/{total_fake}",
                f"• Bỏ sót (FN): {best['fn']} tin giả",
                f"• Báo nhầm (FP): {best['fp']} tin thật",
            ]
            ax.text(
                0.05,
                0.92,
                "\n".join(summary_lines),
                va="top",
                ha="left",
                fontsize=9.5,
                bbox={"boxstyle": "round,pad=0.6", "facecolor": "#f8f9fa", "edgecolor": "#ced4da"},
            )

    fig.suptitle(
        "Step 5 — Confusion Matrices trên Tập Test (Bỏ sót Tin giả FN vs Báo nhầm Tin thật FP)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_test_metric_comparison(df_eval: pd.DataFrame, out_path: Path) -> None:
    """Plot bar charts comparing Precision, Recall, F1 (Fake), Accuracy, ROC-AUC, and PR-AUC."""
    df_plot = df_eval.sort_values("f1_fake", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(df_plot))

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), sharey=True)

    # Panel 1: Precision / Recall / F1 of class 1 (Fake)
    h1 = 0.25
    bars_p = axes[0].barh(y_pos + h1, df_plot["precision_fake"], h1, label="Precision (Fake=1)", color="#457b9d")
    bars_r = axes[0].barh(y_pos, df_plot["recall_fake"], h1, label="Recall (Fake=1)", color="#f4a261")
    bars_f = axes[0].barh(y_pos - h1, df_plot["f1_fake"], h1, label="F1-score (Fake=1)", color="#e63946")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(df_plot["model_name"], fontsize=9.5)
    axes[0].set_xlim(0, 1.12)
    axes[0].set_xlabel("Score")
    axes[0].set_title("Lớp 1 (Tin giả): Precision, Recall & F1-score", fontsize=11, fontweight="bold")
    axes[0].legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=3,
        frameon=True,
        fontsize=8.8,
    )
    for bars in (bars_p, bars_r, bars_f):
        for bar in bars:
            w = bar.get_width()
            axes[0].text(w + 0.01, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=8)

    # Panel 2: PR-AUC, ROC-AUC, Accuracy
    bars_ap = axes[1].barh(y_pos + h1, df_plot["pr_auc"], h1, label="PR-AUC (Avg Precision)", color="#264653")
    bars_roc = axes[1].barh(y_pos, df_plot["roc_auc"], h1, label="ROC-AUC", color="#2a9d8f")
    bars_acc = axes[1].barh(y_pos - h1, df_plot["accuracy"], h1, label="Accuracy", color="#8d99ae")
    axes[1].set_xlim(0, 1.12)
    axes[1].set_xlabel("Score")
    axes[1].set_title("Chỉ số tổng hợp: PR-AUC, ROC-AUC & Accuracy", fontsize=11, fontweight="bold")
    axes[1].legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=3,
        frameon=True,
        fontsize=8.8,
    )
    for bars in (bars_ap, bars_roc, bars_acc):
        for bar in bars:
            w = bar.get_width()
            axes[1].text(w + 0.01, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=8)

    fig.suptitle(
        "Step 5 — So sánh hiệu năng các mô hình trên Tập Test (Xếp hạng theo F1 lớp Tin giả)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_roc_and_pr_curves(
    df_eval: pd.DataFrame,
    curves: Dict[str, Dict[str, np.ndarray]],
    prevalence: float,
    out_path: Path,
) -> None:
    """Plot side-by-side ROC Curve and Precision-Recall Curve on the test set."""
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8))

    for _, row in df_eval.iterrows():
        key = str(row["model_key"])
        name = str(row["model_name"])
        color = CURVE_COLORS.get(key, None)
        ls = "-" if row["stage"] == "Tuned" else "--"
        lw = 2.2 if row["stage"] == "Tuned" else 1.5
        c_data = curves[key]

        axes[0].plot(
            c_data["fpr"],
            c_data["tpr"],
            linestyle=ls,
            linewidth=lw,
            color=color,
            label=f"{name} (AUC = {row['roc_auc']:.4f})",
        )
        axes[1].plot(
            c_data["pr_recall"],
            c_data["pr_precision"],
            linestyle=ls,
            linewidth=lw,
            color=color,
            label=f"{name} (AP = {row['pr_auc']:.4f})",
        )

    axes[0].plot([0, 1], [0, 1], linestyle=":", color="#495057", linewidth=1.2, label="Random (AUC = 0.5000)")
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_ylim(0.0, 1.02)
    axes[0].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].set_title("ROC Curve (Test Set)", fontsize=11.5, fontweight="bold")
    axes[0].legend(loc="lower right", fontsize=8.2)

    axes[1].axhline(
        prevalence,
        linestyle=":",
        color="#495057",
        linewidth=1.2,
        label=f"Baseline prevalence (AP = {prevalence:.4f})",
    )
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_ylim(0.0, 1.02)
    axes[1].set_xlabel("Recall (Tin giả)")
    axes[1].set_ylabel("Precision (Tin giả)")
    axes[1].set_title("Precision-Recall Curve (Test Set)", fontsize=11.5, fontweight="bold")
    axes[1].legend(loc="lower left", fontsize=8.2)

    fig.suptitle(
        "Step 5 — Đường cong ROC & Precision-Recall trên Tập Test",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_top_important_features(df_features: pd.DataFrame, out_path: Path, top_k: int = 15) -> None:
    """Plot top weighted keywords/features predicting Fake (1) vs Real (0) jobs."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 10.5))

    panels = [
        (
            axes[0, 0],
            "tuned_linear_svc",
            "fake_positive",
            "LinearSVC (Tuned) — Top đặc trưng đẩy về Tin giả (Fake = 1)",
            "#d62828",
            "Trọng số dương (+w)",
        ),
        (
            axes[0, 1],
            "tuned_linear_svc",
            "real_negative",
            "LinearSVC (Tuned) — Top đặc trưng đẩy về Tin thật (Real = 0)",
            "#2a9d8f",
            "Trọng số âm (-w)",
        ),
        (
            axes[1, 0],
            "tuned_logistic_regression",
            "fake_positive",
            "Logistic Regression (Tuned) — Top đặc trưng đẩy về Tin giả (Fake = 1)",
            "#e76f51",
            "Hệ số hồi quy (+coef)",
        ),
        (
            axes[1, 1],
            "tuned_xgboost",
            "importance",
            "XGBoost (Tuned) — Top đặc trưng quan trọng nhất (Feature Importance)",
            "#f77f00",
            "Gain Importance",
        ),
    ]

    for ax, model_key, direction, title, color, xlabel in panels:
        sub = (
            df_features[
                (df_features["model_key"] == model_key) & (df_features["direction"] == direction)
            ]
            .head(top_k)
            .iloc[::-1]
        )
        if sub.empty:
            ax.set_visible(False)
            continue

        vals = sub["importance_or_weight"].to_numpy()
        labels = sub["feature_label"].tolist()
        y_pos = np.arange(len(sub))
        bars = ax.barh(y_pos, vals, color=color, alpha=0.9)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.8)
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.set_title(title, fontsize=10.5, fontweight="bold")

        if direction == "real_negative":
            min_v = float(vals.min())
            ax.set_xlim(min_v * 1.22, 0.05)
            for bar in bars:
                w = bar.get_width()
                ax.text(w - abs(min_v) * 0.02, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", ha="right", fontsize=8)
        else:
            max_v = float(vals.max())
            ax.set_xlim(0.0, max_v * 1.18)
            for bar in bars:
                w = bar.get_width()
                ax.text(w + max_v * 0.015, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", ha="left", fontsize=8)

    fig.suptitle(
        "Step 5 — Phân tích đặc trưng quan trọng dẫn đến dự đoán Tin giả (1) & Tin thật (0)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    data_dir = PROJECT_ROOT / "data"
    models_dir = PROJECT_ROOT / "models"
    reports_dir = PROJECT_ROOT / "reports"
    figures_dir = reports_dir / "figures"

    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load preprocessor & align raw splits so TF-IDF column indices match saved models 100%
    preprocessor = load_saved_preprocessor(models_dir / "preprocessor.joblib")
    raw_splits = load_raw_splits(data_dir, legacy=getattr(preprocessor, "split_version_", 1) == 1)
    X_train_raw, y_train = raw_splits["train"]
    X_val_raw, y_val = raw_splits["val"]
    X_test_raw, y_test = raw_splits["test"]

    X_test_aligned = preprocessor.transform(X_test_raw)
    X_train_aligned = preprocessor.transform(X_train_raw)

    # Sanity check on validation alignment using best_model (without touching test for tuning)
    models, notes = load_models_for_evaluation(
        models_dir=models_dir,
        reports_dir=reports_dir,
        X_train_aligned=X_train_aligned,
        y_train=y_train,
    )

    best_info = resolve_best_model_info(models_dir, reports_dir)
    best_key = best_info["model_key"]
    validation_model = models.get(best_key)
    if validation_model is None:
        validation_model = joblib.load(best_info["model_path"])
    X_val_aligned = preprocessor.transform(X_val_raw)
    val_pred_check = validation_model.predict(X_val_aligned)

    val_f1_check = float(f1_score(y_val, val_pred_check, zero_division=0))
    print(
        f"Alignment check | {best_key} Val F1={val_f1_check:.4f} | "
        f"Test shape={X_test_aligned.shape} (real={int((y_test == 0).sum())}, fake={int((y_test == 1).sum())})"
    )

    # 2. Single final evaluation on held-out Test set
    print("\n=== Step 5.1 & 5.2: Final Evaluation on Held-Out Test Set ===")
    df_eval, eval_details, curves = evaluate_models_on_test(
        models=models,
        X_test=X_test_aligned,
        y_test=y_test,
        notes=notes,
    )
    display_cols = [
        "model_name",
        "accuracy",
        "precision_fake",
        "recall_fake",
        "f1_fake",
        "roc_auc",
        "pr_auc",
        "tn",
        "fp",
        "fn",
        "tp",
    ]
    print(df_eval[display_cols].to_string(index=False))

    df_eval.to_csv(reports_dir / "test_evaluation.csv", index=False)

    # 3. Feature importance & top keywords analysis
    print("\n=== Step 5.3: Extracting Top Fake-Predicting Features ===")
    feature_names = preprocessor.named_steps["column_transformer"].get_feature_names_out()
    df_features = extract_top_features(models=models, feature_names=feature_names, top_n=25)
    df_features.to_csv(reports_dir / "top_fake_features.csv", index=False)

    top_svc_fake = df_features[
        (df_features["model_key"] == "tuned_linear_svc") & (df_features["direction"] == "fake_positive")
    ].head(10)
    print("Top 10 features predicting Fake (LinearSVC):")
    print(top_svc_fake[["rank", "feature_label", "importance_or_weight"]].to_string(index=False))

    # 4. Generate 4 report-ready visualizations
    prevalence = float((y_test == 1).mean())
    plot_confusion_matrices(df_eval, figures_dir / "09_test_confusion_matrices.png")
    plot_test_metric_comparison(df_eval, figures_dir / "10_test_model_comparison.png")
    plot_roc_and_pr_curves(df_eval, curves, prevalence, figures_dir / "11_test_roc_and_pr_curves.png")
    plot_top_important_features(df_features, figures_dir / "12_top_important_features.png", top_k=15)

    best_row = df_eval.iloc[0]
    payload: Dict[str, Any] = {
        "evaluation_split": "test",
        "n_test": int(len(y_test)),
        "n_real": int((y_test == 0).sum()),
        "n_fake": int((y_test == 1).sum()),
        "fake_prevalence": round(prevalence, 6),
        "validation_selected_model_key": best_key,
        "best_test_model_key": str(best_row["model_key"]),
        "best_test_model_name": str(best_row["model_name"]),
        "best_test_f1_fake": float(best_row["f1_fake"]),
        "best_test_pr_auc": float(best_row["pr_auc"]),
        "best_test_roc_auc": float(best_row["roc_auc"]),
        "models": eval_details,
        "top_15_fake_features_best_model": df_features[
            (df_features["model_key"] == str(best_row["model_key"]))
            & (df_features["direction"] == "fake_positive")
        ]
        .head(15)
        .to_dict(orient="records"),
    }
    with open(reports_dir / "test_evaluation_details.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(
        f"\nSaved Step 5 reports & figures to {reports_dir} | "
        f"Best Test Model: {best_row['model_name']} "
        f"(F1={best_row['f1_fake']:.4f}, Precision={best_row['precision_fake']:.4f}, "
        f"Recall={best_row['recall_fake']:.4f}, PR-AUC={best_row['pr_auc']:.4f}, ROC-AUC={best_row['roc_auc']:.4f})"
    )


if __name__ == "__main__":
    main()
