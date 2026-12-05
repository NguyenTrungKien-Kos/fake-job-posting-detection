"""Step 5: Final test-set evaluation, curve computation, and feature importance analysis."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator
import sklearn.compose._column_transformer as _ct_mod
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from xgboost import XGBClassifier

from src.modeling import RANDOM_STATE, TFIDF_FEATURE_SLICE, get_positive_scores
from src.preprocessing import split_dataset

MODEL_SPECS: List[Tuple[str, str, str, bool]] = [
    # (model_key, display_name, stage, tfidf_only)
    ("tuned_linear_svc", "LinearSVC (Tuned)", "Tuned", False),
    ("tuned_mlp", "MLP Neural Network (Tuned)", "Tuned", False),
    ("tuned_logistic_regression", "Logistic Regression (Tuned)", "Tuned", False),
    ("tuned_xgboost", "XGBoost (Tuned)", "Tuned", False),
    ("tuned_random_forest", "Random Forest (Tuned)", "Tuned", False),
    ("baseline_multinomial_nb", "Baseline: MultinomialNB (All Features)", "Baseline", False),
    ("baseline_multinomial_nb_tfidf", "Baseline: MultinomialNB (TF-IDF)", "Baseline", True),
]


def _install_sklearn_compat_shims() -> None:
    """Allow unpickling sklearn 1.6.x ColumnTransformer artifacts on newer sklearn."""
    if not hasattr(_ct_mod, "_RemainderColsList"):
        class _RemainderColsList(list):
            pass

        _ct_mod._RemainderColsList = _RemainderColsList


def load_saved_preprocessor(preprocessor_path: Path):
    """Load the fitted preprocessor pipeline from Step 3/4 with version shims."""
    _install_sklearn_compat_shims()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
        preprocessor = joblib.load(preprocessor_path)

    ct = preprocessor.named_steps.get("column_transformer")
    if ct is not None:
        for name, trans, _ in ct.transformers_:
            if name == "numeric" and not hasattr(trans, "clip"):
                trans.clip = False
    return preprocessor


def load_raw_splits(data_dir: Path) -> Dict[str, Tuple[pd.DataFrame, np.ndarray]]:
    """Load raw train/val/test splits from `data/processed/` or recreate from raw CSV."""
    processed_dir = data_dir / "processed"
    split_files = {
        "train": processed_dir / "train.csv",
        "val": processed_dir / "val.csv",
        "test": processed_dir / "test.csv",
    }
    if all(path.exists() for path in split_files.values()):
        loaded: Dict[str, Tuple[pd.DataFrame, np.ndarray]] = {}
        for split_name, path in split_files.items():
            df_split = pd.read_csv(path)
            y_split = df_split["fraudulent"].astype(int).to_numpy()
            X_split = df_split.drop(columns=["fraudulent"])
            loaded[split_name] = (X_split, y_split)
        return loaded

    raw_csv = data_dir / "fake_job_postings.csv"
    if not raw_csv.exists():
        raise FileNotFoundError(
            f"Neither processed CSV splits in {processed_dir} nor raw dataset {raw_csv} were found."
        )
    df = pd.read_csv(raw_csv)
    X_tr, X_va, X_te, y_tr, y_va, y_te = split_dataset(
        df, target_col="fraudulent", train_size=0.70, val_size=0.15, test_size=0.15, random_state=RANDOM_STATE
    )
    return {
        "train": (X_tr, y_tr.to_numpy()),
        "val": (X_va, y_va.to_numpy()),
        "test": (X_te, y_te.to_numpy()),
    }


def _fit_xgboost_from_tuning_params(
    reports_dir: Path,
    X_train: sparse.spmatrix,
    y_train: np.ndarray,
) -> Tuple[BaseEstimator, str]:
    """Refit a single XGBClassifier using the exact Step-4 tuned hyperparameters."""
    tuning_path = reports_dir / "tuning_results.json"
    with open(tuning_path, "r", encoding="utf-8") as f:
        payload = json.load(f)
    xgb_params = dict(payload["models"]["xgboost"]["best_params"])

    clf = XGBClassifier(
        tree_method="hist",
        device="cpu",
        eval_metric="aucpr",
        max_bin=128,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        **xgb_params,
    )
    clf.fit(X_train, y_train)
    note = (
        "Fallback CPU refit with exact Step-4 best_params "
        "(saved Colab tuned_xgboost.joblib failed to unserialize under local XGBoost version)"
    )
    return clf, note


def load_models_for_evaluation(
    models_dir: Path,
    reports_dir: Path,
    X_train_aligned: sparse.spmatrix | None = None,
    y_train: np.ndarray | None = None,
) -> Tuple[Dict[str, BaseEstimator], Dict[str, str]]:
    """Load all saved Step-4 models, with safe fallback for cross-version XGBoost pickles."""
    loaded_models: Dict[str, BaseEstimator] = {}
    notes: Dict[str, str] = {}

    for key, _name, _stage, _tfidf_only in MODEL_SPECS:
        model_path = models_dir / f"{key}.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Missing model artifact: {model_path}")
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
                warnings.filterwarnings("ignore", category=UserWarning)
                loaded_models[key] = joblib.load(model_path)
            notes[key] = "Loaded exact Step-4 saved artifact"
        except Exception as exc:
            if key == "tuned_xgboost" and X_train_aligned is not None and y_train is not None:
                print(
                    f"[Warning] Could not unpickle {model_path.name} ({type(exc).__name__}: {exc}). "
                    "Running single CPU refit with exact Step-4 best_params..."
                )
                est, note = _fit_xgboost_from_tuning_params(reports_dir, X_train_aligned, y_train)
                loaded_models[key] = est
                notes[key] = note
            else:
                raise

    return loaded_models, notes


def evaluate_models_on_test(
    models: Dict[str, BaseEstimator],
    X_test: sparse.spmatrix,
    y_test: np.ndarray,
    notes: Dict[str, str] | None = None,
) -> Tuple[pd.DataFrame, Dict[str, Any], Dict[str, Dict[str, np.ndarray]]]:
    """Evaluate all models ONCE on the held-out test set and collect ROC/PR curves."""
    rows: List[Dict[str, Any]] = []
    details: Dict[str, Any] = {}
    curves: Dict[str, Dict[str, np.ndarray]] = {}

    for key, display_name, stage, tfidf_only in MODEL_SPECS:
        estimator = models[key]
        X_eval = X_test[:, : min(TFIDF_FEATURE_SLICE, X_test.shape[1])] if tfidf_only else X_test

        y_pred = estimator.predict(X_eval)
        y_score = get_positive_scores(estimator, X_eval)

        tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
        acc = float(accuracy_score(y_test, y_pred))
        prec_fake = float(precision_score(y_test, y_pred, pos_label=1, zero_division=0))
        rec_fake = float(recall_score(y_test, y_pred, pos_label=1, zero_division=0))
        f1_fake = float(f1_score(y_test, y_pred, pos_label=1, zero_division=0))
        macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        roc_auc = float(roc_auc_score(y_test, y_score))
        pr_auc = float(average_precision_score(y_test, y_score))

        cls_report = classification_report(
            y_test,
            y_pred,
            labels=[0, 1],
            target_names=["Real (0)", "Fake (1)"],
            output_dict=True,
            zero_division=0,
        )

        fpr, tpr, _ = roc_curve(y_test, y_score)
        pr_prec, pr_rec, _ = precision_recall_curve(y_test, y_score)
        curves[key] = {
            "fpr": fpr,
            "tpr": tpr,
            "pr_precision": pr_prec,
            "pr_recall": pr_rec,
            "roc_auc": np.array([roc_auc]),
            "pr_auc": np.array([pr_auc]),
        }

        row = {
            "model_key": key,
            "model_name": display_name,
            "stage": stage,
            "accuracy": round(acc, 4),
            "precision_fake": round(prec_fake, 4),
            "recall_fake": round(rec_fake, 4),
            "f1_fake": round(f1_fake, 4),
            "roc_auc": round(roc_auc, 4),
            "pr_auc": round(pr_auc, 4),
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
            "precision_real": round(float(cls_report["Real (0)"]["precision"]), 4),
            "recall_real": round(float(cls_report["Real (0)"]["recall"]), 4),
            "f1_real": round(float(cls_report["Real (0)"]["f1-score"]), 4),
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
            "artifact_source": (notes or {}).get(key, ""),
        }
        rows.append(row)
        details[key] = {
            **row,
            "classification_report": cls_report,
        }

    df_eval = (
        pd.DataFrame(rows)
        .sort_values(["f1_fake", "pr_auc"], ascending=False)
        .reset_index(drop=True)
    )
    return df_eval, details, curves


def format_feature_name(raw_name: str) -> str:
    """Make ColumnTransformer feature names readable for reports and plots."""
    if raw_name.startswith("title_tfidf__"):
        return f"[title] {raw_name[len('title_tfidf__'):]}"
    if raw_name.startswith("text_tfidf__"):
        return f"[text] {raw_name[len('text_tfidf__'):]}"
    if raw_name.startswith("categorical__"):
        return f"[cat] {raw_name[len('categorical__'):]}"
    if raw_name.startswith("numeric__"):
        return f"[num] {raw_name[len('numeric__'):]}"
    if raw_name.startswith("binary__"):
        return f"[bin] {raw_name[len('binary__'):]}"
    return raw_name


def extract_top_features(
    models: Dict[str, BaseEstimator],
    feature_names: np.ndarray,
    top_n: int = 20,
) -> pd.DataFrame:
    """Extract top keywords/features driving fake-job predictions across interpretable models."""
    records: List[Dict[str, Any]] = []
    formatted_names = np.array([format_feature_name(str(name)) for name in feature_names])

    # 1. Signed linear coefficients (positive => Fake (1), negative => Real (0))
    for key, display_name in [
        ("tuned_linear_svc", "LinearSVC (Tuned)"),
        ("tuned_logistic_regression", "Logistic Regression (Tuned)"),
    ]:
        est = models.get(key)
        if est is None or not hasattr(est, "coef_"):
            continue
        coefs = np.asarray(est.coef_).ravel()
        top_pos_idx = np.argsort(coefs)[-top_n:][::-1]
        for rank, idx in enumerate(top_pos_idx, start=1):
            records.append(
                {
                    "model_key": key,
                    "model_name": display_name,
                    "direction": "fake_positive",
                    "rank": rank,
                    "raw_feature": str(feature_names[idx]),
                    "feature_label": str(formatted_names[idx]),
                    "importance_or_weight": round(float(coefs[idx]), 6),
                }
            )
        top_neg_idx = np.argsort(coefs)[:top_n]
        for rank, idx in enumerate(top_neg_idx, start=1):
            records.append(
                {
                    "model_key": key,
                    "model_name": display_name,
                    "direction": "real_negative",
                    "rank": rank,
                    "raw_feature": str(feature_names[idx]),
                    "feature_label": str(formatted_names[idx]),
                    "importance_or_weight": round(float(coefs[idx]), 6),
                }
            )

    # 2. Tree-based global feature importances
    for key, display_name in [
        ("tuned_xgboost", "XGBoost (Tuned)"),
        ("tuned_random_forest", "Random Forest (Tuned)"),
    ]:
        est = models.get(key)
        if est is None or not hasattr(est, "feature_importances_"):
            continue
        importances = np.asarray(est.feature_importances_).ravel()
        top_idx = np.argsort(importances)[-top_n:][::-1]
        for rank, idx in enumerate(top_idx, start=1):
            records.append(
                {
                    "model_key": key,
                    "model_name": display_name,
                    "direction": "importance",
                    "rank": rank,
                    "raw_feature": str(feature_names[idx]),
                    "feature_label": str(formatted_names[idx]),
                    "importance_or_weight": round(float(importances[idx]), 6),
                }
            )

    # 3. MultinomialNB log-likelihood ratio: log P(x|fake) - log P(x|real)
    nb_est = models.get("baseline_multinomial_nb")
    if nb_est is not None and hasattr(nb_est, "feature_log_prob_"):
        log_ratio = nb_est.feature_log_prob_[1] - nb_est.feature_log_prob_[0]
        top_idx = np.argsort(log_ratio)[-top_n:][::-1]
        for rank, idx in enumerate(top_idx, start=1):
            records.append(
                {
                    "model_key": "baseline_multinomial_nb",
                    "model_name": "Baseline: MultinomialNB (All Features)",
                    "direction": "fake_log_odds",
                    "rank": rank,
                    "raw_feature": str(feature_names[idx]),
                    "feature_label": str(formatted_names[idx]),
                    "importance_or_weight": round(float(log_ratio[idx]), 6),
                }
            )

    return pd.DataFrame(records)
