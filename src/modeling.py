"""Step 4: Baseline modeling, multi-model comparison, and StratifiedKFold tuning."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from typing import Any, Callable, Dict, List, Tuple
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

RANDOM_STATE = 42

SCORING_METRICS: Dict[str, str] = {
    "f1": "f1",
    "average_precision": "average_precision",
    "precision": "precision",
    "recall": "recall",
    "roc_auc": "roc_auc",
}


@dataclass(frozen=True)
class TuningSpec:
    """Configuration for tuning a single candidate model family."""

    key: str
    display_name: str
    search_type: str  # "grid" or "random"
    estimator_factory: Callable[[float], BaseEstimator]
    param_space: Dict[str, Any]
    n_iter: int | None = None
    n_jobs: int = -1


def load_processed_splits(processed_dir: Path) -> Dict[str, Any]:
    """Load preprocessed train/val matrices (keeping test set untouched for Step 5)."""
    splits: Dict[str, Any] = {
        "X_train": sparse.load_npz(processed_dir / "X_train.npz"),
        "y_train": np.load(processed_dir / "y_train.npy"),
        "X_val": sparse.load_npz(processed_dir / "X_val.npz"),
        "y_val": np.load(processed_dir / "y_val.npy"),
    }

    optional_resamples = [
        ("smote", "X_train_smote.npz", "y_train_smote.npy"),
        ("undersample", "X_train_undersample.npz", "y_train_undersample.npy"),
    ]
    for prefix, x_file, y_file in optional_resamples:
        x_path = processed_dir / x_file
        y_path = processed_dir / y_file
        if x_path.exists() and y_path.exists():
            splits[f"X_train_{prefix}"] = sparse.load_npz(x_path)
            splits[f"y_train_{prefix}"] = np.load(y_path)

    return splits


def get_positive_scores(estimator: BaseEstimator, X: sparse.spmatrix | np.ndarray) -> np.ndarray:
    """Return continuous positive-class scores via predict_proba or decision_function."""
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(X)[:, 1]
    if hasattr(estimator, "decision_function"):
        return estimator.decision_function(X)
    return estimator.predict(X).astype(float)


def evaluate_binary_classifier(
    estimator: BaseEstimator,
    X: sparse.spmatrix | np.ndarray,
    y_true: np.ndarray,
) -> Dict[str, float | int]:
    """Compute imbalanced-aware classification metrics and confusion matrix counts."""
    y_pred = estimator.predict(X)
    y_score = get_positive_scores(estimator, X)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "average_precision": float(average_precision_score(y_true, y_score)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _fit_and_evaluate(
    name: str,
    model_family: str,
    strategy: str,
    estimator: BaseEstimator,
    X_train: sparse.spmatrix | np.ndarray,
    y_train: np.ndarray,
    X_val: sparse.spmatrix | np.ndarray,
    y_val: np.ndarray,
) -> Tuple[BaseEstimator, Dict[str, Any]]:
    t0 = time.perf_counter()
    estimator.fit(X_train, y_train)
    fit_time = time.perf_counter() - t0
    metrics = evaluate_binary_classifier(estimator, X_val, y_val)
    record: Dict[str, Any] = {
        "model_name": name,
        "model_family": model_family,
        "strategy": strategy,
        "fit_time_sec": round(fit_time, 3),
        **metrics,
    }
    return estimator, record


def run_baselines_and_resampling_study(
    splits: Dict[str, Any],
    tfidf_cols: int,
) -> Tuple[pd.DataFrame, Dict[str, BaseEstimator]]:
    """Run fast TF-IDF baselines and compare imbalance strategies on the validation set."""
    X_train = splits["X_train"]
    y_train = splits["y_train"]
    X_val = splits["X_val"]
    y_val = splits["y_val"]

    records: List[Dict[str, Any]] = []
    fitted_models: Dict[str, BaseEstimator] = {}

    # 1. Multinomial Naive Bayes strictly on TF-IDF columns (fast benchmark)
    nb_tfidf, nb_tfidf_rec = _fit_and_evaluate(
        name="Baseline: MultinomialNB (TF-IDF)",
        model_family="MultinomialNB",
        strategy="tfidf_only",
        estimator=MultinomialNB(alpha=1.0),
        X_train=X_train[:, :tfidf_cols],
        y_train=y_train,
        X_val=X_val[:, :tfidf_cols],
        y_val=y_val,
    )
    records.append(nb_tfidf_rec)
    fitted_models["baseline_multinomial_nb_tfidf"] = nb_tfidf

    # 2. Multinomial Naive Bayes on full non-negative preprocessed features
    nb_full, nb_full_rec = _fit_and_evaluate(
        name="Baseline: MultinomialNB (All Features)",
        model_family="MultinomialNB",
        strategy="original",
        estimator=MultinomialNB(alpha=1.0),
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
    )
    records.append(nb_full_rec)
    fitted_models["baseline_multinomial_nb"] = nb_full

    # 3. Logistic Regression baseline across imbalance handling strategies
    lr_configs: List[Tuple[str, str, BaseEstimator, sparse.spmatrix, np.ndarray]] = [
        (
            "Baseline: LogReg (Original)",
            "original",
            LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            X_train,
            y_train,
        ),
        (
            "Baseline: LogReg (class_weight=balanced)",
            "class_weight_balanced",
            LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE),
            X_train,
            y_train,
        ),
    ]
    if "X_train_smote" in splits and "y_train_smote" in splits:
        lr_configs.append(
            (
                "Baseline: LogReg (SMOTE)",
                "smote",
                LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                splits["X_train_smote"],
                splits["y_train_smote"],
            )
        )
    if "X_train_undersample" in splits and "y_train_undersample" in splits:
        lr_configs.append(
            (
                "Baseline: LogReg (RandomUnderSampler)",
                "undersample",
                LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                splits["X_train_undersample"],
                splits["y_train_undersample"],
            )
        )

    for label, strategy, clf, x_tr, y_tr in lr_configs:
        fitted_lr, rec = _fit_and_evaluate(
            name=label,
            model_family="LogisticRegression",
            strategy=strategy,
            estimator=clf,
            X_train=x_tr,
            y_train=y_tr,
            X_val=X_val,
            y_val=y_val,
        )
        records.append(rec)
        fitted_models[f"baseline_logreg_{strategy}"] = fitted_lr

    df_results = pd.DataFrame(records).sort_values("f1", ascending=False).reset_index(drop=True)
    return df_results, fitted_models


def _has_cuda_gpu() -> bool:
    """Detect whether a CUDA GPU is available (e.g., on Google Colab)."""
    try:
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def get_tuning_specs(pos_weight: float) -> List[TuningSpec]:
    """Return hyperparameter tuning specifications for 5 diverse model families."""
    from xgboost import XGBClassifier

    half_pos = round(pos_weight * 0.5, 2)
    full_pos = round(pos_weight, 2)
    use_cuda = _has_cuda_gpu()
    xgb_device = "cuda" if use_cuda else "cpu"

    return [
        TuningSpec(
            key="logistic_regression",
            display_name="Logistic Regression (Tuned)",
            search_type="grid",
            estimator_factory=lambda _pw: LogisticRegression(
                max_iter=2000,
                random_state=RANDOM_STATE,
            ),
            param_space={
                "C": [0.5, 1.0, 2.0, 5.0, 10.0, 20.0],
                "class_weight": [None, "balanced"],
                "solver": ["liblinear"],
            },
            n_jobs=-1,
        ),
        TuningSpec(
            key="linear_svc",
            display_name="LinearSVC (Tuned)",
            search_type="grid",
            estimator_factory=lambda _pw: LinearSVC(
                max_iter=3000,
                dual="auto",
                random_state=RANDOM_STATE,
            ),
            param_space={
                "C": [0.1, 0.25, 0.5, 1.0, 2.0],
                "loss": ["hinge", "squared_hinge"],
                "class_weight": [None, "balanced"],
            },
            n_jobs=-1,
        ),
        TuningSpec(
            key="random_forest",
            display_name="Random Forest (Tuned)",
            search_type="random",
            estimator_factory=lambda _pw: RandomForestClassifier(
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
            param_space={
                "n_estimators": [100, 150, 200],
                "max_depth": [None, 30, 50],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2],
                "max_features": ["sqrt", 0.01],
                "class_weight": ["balanced", "balanced_subsample", None],
            },
            n_iter=6,
            n_jobs=1,
        ),
        TuningSpec(
            key="xgboost",
            display_name="XGBoost (Tuned)",
            search_type="random",
            estimator_factory=lambda _pw: XGBClassifier(
                tree_method="hist",
                device=xgb_device,
                eval_metric="aucpr",
                max_bin=128,
                n_jobs=1 if use_cuda else -1,
                random_state=RANDOM_STATE,
            ),
            param_space={
                "n_estimators": [150, 200, 300],
                "max_depth": [4, 5, 6],
                "learning_rate": [0.05, 0.1, 0.15],
                "subsample": [0.75, 0.85, 1.0],
                "colsample_bytree": [0.15, 0.25, 0.35],
                "min_child_weight": [1, 3, 5],
                "reg_lambda": [1.0, 5.0, 10.0],
                "scale_pos_weight": [1.0, half_pos, full_pos],
            },
            n_iter=8,
            n_jobs=1 if use_cuda else 2,
        ),
        TuningSpec(
            key="mlp",
            display_name="MLP Neural Network (Tuned)",
            search_type="random",
            estimator_factory=lambda _pw: MLPClassifier(
                max_iter=15,
                early_stopping=True,
                validation_fraction=0.1,
                n_iter_no_change=3,
                random_state=RANDOM_STATE,
            ),
            param_space={
                "hidden_layer_sizes": [(64,), (128,)],
                "alpha": [1e-4, 1e-3, 1e-2],
                "learning_rate_init": [5e-4, 1e-3, 2e-3],
                "batch_size": [256],
            },
            n_iter=4,
            n_jobs=1,
        ),
    ]


def _serialize_params(params: Dict[str, Any]) -> Dict[str, Any]:
    """Convert parameter values into JSON-safe Python primitives."""
    serialized: Dict[str, Any] = {}
    for k, v in params.items():
        k = k.removeprefix("classifier__")
        if isinstance(v, tuple):
            serialized[k] = list(v)
        elif isinstance(v, (np.integer, np.floating)):
            serialized[k] = v.item()
        else:
            serialized[k] = v
    return serialized


def tune_model_spec(
    spec: TuningSpec,
    X_train: sparse.spmatrix | np.ndarray,
    y_train: np.ndarray,
    X_val: sparse.spmatrix | np.ndarray,
    y_val: np.ndarray,
    cv: StratifiedKFold,
    refit_metric: str = "f1",
    *,
    cv_features: pd.DataFrame,
    column_transformer: ColumnTransformer,
    cache_dir: str,
) -> Tuple[BaseEstimator, Dict[str, Any], Dict[str, Any]]:
    """Run GridSearchCV or RandomizedSearchCV with StratifiedKFold and evaluate on validation."""
    pos_weight = float((y_train == 0).sum() / max(int((y_train == 1).sum()), 1))
    estimator = spec.estimator_factory(pos_weight)
    # Only row-local features may be shared across folds. Learn vocabulary,
    # IDF, category frequencies and scales anew on each fold's training rows.
    pipeline = Pipeline(
        [("features", clone(column_transformer)), ("classifier", estimator)],
        memory=cache_dir,
    )
    param_space = {f"classifier__{k}": v for k, v in spec.param_space.items()}
    search_options = dict(
        estimator=pipeline, scoring=SCORING_METRICS, refit=False, cv=cv, n_jobs=spec.n_jobs,
        error_score="raise",
    )

    if spec.search_type == "grid":
        search = GridSearchCV(param_grid=param_space, **search_options)
    elif spec.search_type == "random":
        search = RandomizedSearchCV(
            param_distributions=param_space,
            n_iter=spec.n_iter or 10,
            random_state=RANDOM_STATE,
            **search_options,
        )
    else:
        raise ValueError(f"Unsupported search_type: {spec.search_type}")

    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        search.fit(cv_features, y_train)
        cv_results = search.cv_results_
        ranks = cv_results[f"rank_test_{refit_metric}"]
        best_idx = int(np.argmin(ranks))
        best_params = cv_results["params"][best_idx]
        # Refit on the exact matrix produced by the saved Step 3 preprocessor.
        best_estimator = clone(estimator).set_params(
            **{k.removeprefix("classifier__"): v for k, v in best_params.items()}
        )
        best_estimator.fit(X_train, y_train)
    search_time = time.perf_counter() - t0

    cv_f1_mean = float(cv_results["mean_test_f1"][best_idx])
    cv_f1_std = float(cv_results["std_test_f1"][best_idx])
    cv_ap_mean = float(cv_results["mean_test_average_precision"][best_idx])
    cv_ap_std = float(cv_results["std_test_average_precision"][best_idx])
    cv_prec_mean = float(cv_results["mean_test_precision"][best_idx])
    cv_rec_mean = float(cv_results["mean_test_recall"][best_idx])
    cv_roc_mean = float(cv_results["mean_test_roc_auc"][best_idx])

    val_metrics = evaluate_binary_classifier(best_estimator, X_val, y_val)
    best_params_json = _serialize_params(best_params)

    summary_row: Dict[str, Any] = {
        "key": spec.key,
        "model_name": spec.display_name,
        "search_method": "GridSearchCV" if spec.search_type == "grid" else f"RandomizedSearchCV (n_iter={spec.n_iter})",
        "n_candidates": len(cv_results["params"]),
        "search_time_sec": round(search_time, 2),
        "cv_f1_mean": round(cv_f1_mean, 4),
        "cv_f1_std": round(cv_f1_std, 4),
        "cv_ap_mean": round(cv_ap_mean, 4),
        "cv_ap_std": round(cv_ap_std, 4),
        "cv_precision_mean": round(cv_prec_mean, 4),
        "cv_recall_mean": round(cv_rec_mean, 4),
        "cv_roc_auc_mean": round(cv_roc_mean, 4),
        "val_accuracy": round(float(val_metrics["accuracy"]), 4),
        "val_precision": round(float(val_metrics["precision"]), 4),
        "val_recall": round(float(val_metrics["recall"]), 4),
        "val_f1": round(float(val_metrics["f1"]), 4),
        "val_roc_auc": round(float(val_metrics["roc_auc"]), 4),
        "val_average_precision": round(float(val_metrics["average_precision"]), 4),
        "val_tn": val_metrics["tn"],
        "val_fp": val_metrics["fp"],
        "val_fn": val_metrics["fn"],
        "val_tp": val_metrics["tp"],
        "best_params": best_params_json,
    }

    # Capture top-5 candidates for transparency in tuning_results.json
    ranked_indices = np.argsort(ranks, kind="stable")[:5]
    top_candidates = [
        {
            "rank": int(ranks[idx]),
            "params": _serialize_params(cv_results["params"][idx]),
            "cv_f1_mean": round(float(cv_results["mean_test_f1"][idx]), 4),
            "cv_f1_std": round(float(cv_results["std_test_f1"][idx]), 4),
            "cv_ap_mean": round(float(cv_results["mean_test_average_precision"][idx]), 4),
        }
        for idx in ranked_indices
    ]

    detail_record = {
        **summary_row,
        "top_candidates": top_candidates,
    }
    return best_estimator, summary_row, detail_record


def run_all_tuning(
    splits: Dict[str, Any],
    train_raw: pd.DataFrame,
    preprocessor: Pipeline,
    n_splits: int = 5,
    refit_metric: str = "f1",
) -> Tuple[pd.DataFrame, Dict[str, BaseEstimator], Dict[str, Any]]:
    """Tune all candidate models with StratifiedKFold and rank by validation F1."""
    X_train = splits["X_train"]
    y_train = splits["y_train"]
    X_val = splits["X_val"]
    y_val = splits["y_val"]
    if not np.array_equal(train_raw["fraudulent"].to_numpy(), y_train):
        raise ValueError("train.csv and y_train.npy are misaligned. Run src/prepare_data.py again.")
    cv_features = preprocessor.named_steps["feature_engineering"].transform(train_raw.drop(columns="fraudulent"))
    column_transformer = preprocessor.named_steps["column_transformer"]
    # Keep only the columns actually consumed by the transformer in the CV cache.
    fields = [
        field
        for _, _, columns in column_transformer.transformers
        for field in ([columns] if isinstance(columns, str) else columns)
    ]
    cv_features = cv_features.loc[:, fields]

    pos_weight = float((y_train == 0).sum() / max(int((y_train == 1).sum()), 1))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    specs = get_tuning_specs(pos_weight)

    summary_rows: List[Dict[str, Any]] = []
    tuned_models: Dict[str, BaseEstimator] = {}
    details_by_key: Dict[str, Any] = {}

    with TemporaryDirectory(prefix="fake-job-cv-") as cache_dir:
        for spec in specs:
            print(f"\n--- Tuning {spec.display_name} ({spec.search_type.upper()}, {n_splits}-fold StratifiedKFold, refit='{refit_metric}') ---")
            best_est, row, detail = tune_model_spec(
                spec=spec,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                cv=cv,
                refit_metric=refit_metric,
                cv_features=cv_features,
                column_transformer=column_transformer,
                cache_dir=cache_dir,
            )
            tuned_models[spec.key] = best_est
            summary_rows.append(row)
            details_by_key[spec.key] = detail
            print(
                f"Done in {row['search_time_sec']:.1f}s | "
                f"CV F1={row['cv_f1_mean']:.4f}±{row['cv_f1_std']:.4f}, CV AP={row['cv_ap_mean']:.4f} | "
                f"Val F1={row['val_f1']:.4f}, Val AP={row['val_average_precision']:.4f}"
            )
            print(f"Best params: {row['best_params']}")

    df_tuned = pd.DataFrame(summary_rows).sort_values("val_f1", ascending=False).reset_index(drop=True)
    return df_tuned, tuned_models, details_by_key
