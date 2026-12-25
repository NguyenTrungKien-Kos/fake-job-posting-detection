"""Run Step 4: Baseline benchmarking, model comparison, and StratifiedKFold tuning."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modeling import (  # noqa: E402
    load_processed_splits,
    run_all_tuning,
    run_baselines_and_resampling_study,
)

warnings.filterwarnings("ignore", category=UserWarning)
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 140
plt.rcParams["axes.unicode_minus"] = False


def plot_baseline_and_resampling(df_base: pd.DataFrame, out_path: Path) -> None:
    """Plot validation F1, PR-AUC (AP), Precision, and Recall across baselines and resampling."""
    df_plot = df_base.sort_values("f1", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(df_plot))
    height = 0.36

    fig, ax = plt.subplots(figsize=(11, 5.2))
    bars_f1 = ax.barh(y_pos - height / 2, df_plot["f1"], height, label="Validation F1", color="#2a9d8f")
    bars_ap = ax.barh(y_pos + height / 2, df_plot["average_precision"], height, label="Validation PR-AUC (AP)", color="#264653")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(df_plot["model_name"], fontsize=9.5)
    ax.set_xlim(0, 1.08)
    ax.set_xlabel("Score")
    ax.set_title("Step 4.1 — Baselines & Class-Imbalance Handling (Validation Set)", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right")

    for bars in (bars_f1, bars_ap):
        for bar in bars:
            w = bar.get_width()
            ax.text(w + 0.01, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_model_comparison(df_all: pd.DataFrame, out_path: Path) -> None:
    """Plot Validation F1, Average Precision, Precision, and Recall across all models."""
    df_plot = df_all.sort_values("val_f1", ascending=True).reset_index(drop=True)
    y_pos = np.arange(len(df_plot))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.6), sharey=True)

    # Left panel: F1 & PR-AUC (Average Precision)
    h = 0.36
    b1 = axes[0].barh(y_pos - h / 2, df_plot["val_f1"], h, label="Validation F1", color="#e76f51")
    b2 = axes[0].barh(y_pos + h / 2, df_plot["val_average_precision"], h, label="Validation AP (PR-AUC)", color="#264653")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(df_plot["model_name"], fontsize=9.5)
    axes[0].set_xlim(0, 1.09)
    axes[0].set_xlabel("Score")
    axes[0].set_title("Primary Metrics: F1 & Average Precision", fontsize=11, fontweight="bold")
    axes[0].legend(loc="lower right")
    for bars in (b1, b2):
        for bar in bars:
            w = bar.get_width()
            axes[0].text(w + 0.01, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=8.5)

    # Right panel: Precision & Recall trade-off
    b3 = axes[1].barh(y_pos - h / 2, df_plot["val_precision"], h, label="Validation Precision", color="#457b9d")
    b4 = axes[1].barh(y_pos + h / 2, df_plot["val_recall"], h, label="Validation Recall", color="#f4a261")
    axes[1].set_xlim(0, 1.09)
    axes[1].set_xlabel("Score")
    axes[1].set_title("Precision vs Recall Trade-off", fontsize=11, fontweight="bold")
    axes[1].legend(loc="lower right")
    for bars in (b3, b4):
        for bar in bars:
            w = bar.get_width()
            axes[1].text(w + 0.01, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=8.5)

    fig.suptitle("Step 4 — Model Comparison (Baseline vs Tuned Models on Validation Set)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_unified_comparison_table(df_base: pd.DataFrame, df_tuned: pd.DataFrame) -> pd.DataFrame:
    """Combine key baselines with tuned models into one ranked comparison DataFrame."""
    keep_baselines = df_base[
        df_base["model_name"].isin(
            [
                "Baseline: MultinomialNB (TF-IDF)",
                "Baseline: MultinomialNB (All Features)",
                "Baseline: LogReg (Original)",
            ]
        )
    ].copy()

    base_rows = pd.DataFrame(
        {
            "model_name": keep_baselines["model_name"],
            "stage": "Baseline",
            "search_method": keep_baselines["strategy"],
            "cv_f1_mean": np.nan,
            "cv_ap_mean": np.nan,
            "val_accuracy": keep_baselines["accuracy"].round(4),
            "val_precision": keep_baselines["precision"].round(4),
            "val_recall": keep_baselines["recall"].round(4),
            "val_f1": keep_baselines["f1"].round(4),
            "val_roc_auc": keep_baselines["roc_auc"].round(4),
            "val_average_precision": keep_baselines["average_precision"].round(4),
            "fit_or_search_sec": keep_baselines["fit_time_sec"],
            "best_params": "{}",
        }
    )

    tuned_rows = pd.DataFrame(
        {
            "model_name": df_tuned["model_name"],
            "stage": "Tuned",
            "search_method": df_tuned["search_method"],
            "cv_f1_mean": df_tuned["cv_f1_mean"],
            "cv_ap_mean": df_tuned["cv_ap_mean"],
            "val_accuracy": df_tuned["val_accuracy"],
            "val_precision": df_tuned["val_precision"],
            "val_recall": df_tuned["val_recall"],
            "val_f1": df_tuned["val_f1"],
            "val_roc_auc": df_tuned["val_roc_auc"],
            "val_average_precision": df_tuned["val_average_precision"],
            "fit_or_search_sec": df_tuned["search_time_sec"],
            "best_params": df_tuned["best_params"].apply(lambda d: json.dumps(d)),
        }
    )

    combined = pd.concat([tuned_rows, base_rows], ignore_index=True)
    return combined.sort_values(["val_f1", "val_average_precision"], ascending=False).reset_index(drop=True)


def main() -> None:
    processed_dir = PROJECT_ROOT / "data" / "processed"
    models_dir = PROJECT_ROOT / "models"
    reports_dir = PROJECT_ROOT / "reports"
    figures_dir = reports_dir / "figures"

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    splits = load_processed_splits(processed_dir)
    preprocessor = joblib.load(models_dir / "preprocessor.joblib")
    train_raw = pd.read_csv(processed_dir / "train.csv")
    print(
        f"Loaded splits | X_train={splits['X_train'].shape} (fake={int((splits['y_train'] == 1).sum())}), "
        f"X_val={splits['X_val'].shape} (fake={int((splits['y_val'] == 1).sum())})"
    )

    # 1. Baselines & imbalance handling comparison
    print("\n=== Step 4.1: Baselines & Resampling Comparison (Validation Set) ===")
    tfidf_cols = preprocessor.named_steps["column_transformer"].output_indices_["text_tfidf"].stop
    df_base, base_models = run_baselines_and_resampling_study(splits, tfidf_cols)
    print(df_base[["model_name", "accuracy", "precision", "recall", "f1", "average_precision", "fit_time_sec"]].to_string(index=False))

    df_base.to_csv(reports_dir / "baseline_and_resampling_comparison.csv", index=False)
    joblib.dump(base_models["baseline_multinomial_nb_tfidf"], models_dir / "baseline_multinomial_nb_tfidf.joblib")
    joblib.dump(base_models["baseline_multinomial_nb"], models_dir / "baseline_multinomial_nb.joblib")
    plot_baseline_and_resampling(df_base, figures_dir / "07_baseline_resampling_comparison.png")

    # 2. Multi-model hyperparameter tuning with StratifiedKFold (optimizing F1)
    print("\n=== Step 4.2 & 4.3: Model Comparison & StratifiedKFold Hyperparameter Tuning ===")
    df_tuned, tuned_models, tuning_details = run_all_tuning(
        splits, train_raw, preprocessor, n_splits=5, refit_metric="f1"
    )

    for key, est in tuned_models.items():
        model_path = models_dir / f"tuned_{key}.joblib"
        joblib.dump(est, model_path)

    best_row = df_tuned.sort_values(["val_f1", "val_average_precision"], ascending=False).iloc[0]
    best_key = str(best_row["key"])
    best_model = tuned_models[best_key]
    joblib.dump(best_model, models_dir / "best_model.joblib")

    # 3. Unified comparison table & reports
    df_comparison = build_unified_comparison_table(df_base, df_tuned)
    df_comparison.to_csv(reports_dir / "model_comparison.csv", index=False)
    plot_model_comparison(df_comparison, figures_dir / "08_model_comparison_cv_val.png")

    tuning_payload = {
        "cv_strategy": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)",
        "primary_metric": "f1",
        "secondary_metrics": ["average_precision", "precision", "recall", "roc_auc"],
        "best_model_key": best_key,
        "best_model_name": str(best_row["model_name"]),
        "best_model_val_f1": float(best_row["val_f1"]),
        "best_model_val_ap": float(best_row["val_average_precision"]),
        "models": tuning_details,
    }
    with open(reports_dir / "tuning_results.json", "w", encoding="utf-8") as f:
        json.dump(tuning_payload, f, indent=2)

    print("\n=== Final Model Comparison Summary (Ranked by Validation F1) ===")
    display_cols = [
        "model_name",
        "stage",
        "cv_f1_mean",
        "cv_ap_mean",
        "val_accuracy",
        "val_precision",
        "val_recall",
        "val_f1",
        "val_average_precision",
    ]
    print(df_comparison[display_cols].to_string(index=False))
    print(
        f"\nBest tuned model saved to models/best_model.joblib: "
        f"{best_row['model_name']} (Val F1={best_row['val_f1']:.4f}, Val AP={best_row['val_average_precision']:.4f})"
    )


if __name__ == "__main__":
    main()
