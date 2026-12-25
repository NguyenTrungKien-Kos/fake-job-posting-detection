"""Step 6.1: Package preprocessing (Feature Engineering + ColumnTransformer) and best model into one joblib Pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Dict
import warnings

import joblib
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation import load_saved_preprocessor  # noqa: E402
from src.modeling import get_positive_scores  # noqa: E402

DEFAULT_PIPELINE_FILENAME = "fake_job_pipeline.joblib"


def resolve_best_model_info(models_dir: Path, reports_dir: Path) -> Dict[str, str]:
    """Use only Step 4 validation scores to choose the model to deploy."""
    tuning_path = reports_dir / "tuning_results.json"
    if tuning_path.exists():
        with open(tuning_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
        model_key = f"tuned_{payload['best_model_key']}"
        model_name = str(payload.get("best_model_name", model_key))
        candidate_path = models_dir / f"{model_key}.joblib"
        if candidate_path.exists():
            return {
                "model_key": model_key,
                "model_name": model_name,
                "model_path": str(candidate_path),
                "selection_basis": "Step 4 validation F1 for Fake=1, then average precision",
            }

    best_path = models_dir / "best_model.joblib"
    if best_path.exists():
        return {
            "model_key": "best_model",
            "model_name": "Best Tuned Model (Step 4)",
            "model_path": str(best_path),
            "selection_basis": "Fallback to models/best_model.joblib from Step 4",
        }

    raise FileNotFoundError(
        f"No validation-selected model found in {models_dir}. Run src/train.py first."
    )


def _sanitize_column_transformer(column_transformer: Any) -> Any:
    """Replace sklearn 1.6.x _RemainderColsList shim objects with plain Python lists."""
    if hasattr(column_transformer, "_remainder") and isinstance(column_transformer._remainder, tuple):
        name, trans, cols = column_transformer._remainder
        column_transformer._remainder = (name, trans, list(cols))

    if hasattr(column_transformer, "transformers_"):
        cleaned_transformers = []
        for name, trans, cols in column_transformer.transformers_:
            if type(cols).__name__ == "_RemainderColsList":
                cols = list(cols)
            cleaned_transformers.append((name, trans, cols))
        column_transformer.transformers_ = cleaned_transformers

    return column_transformer


def build_full_pipeline(
    models_dir: Path | None = None,
    reports_dir: Path | None = None,
    output_path: Path | None = None,
) -> tuple[Pipeline, Dict[str, Any]]:
    """Assemble preprocessing Pipeline + best classifier into one Pipeline and dump via joblib."""
    models_dir = models_dir or (PROJECT_ROOT / "models")
    reports_dir = reports_dir or (PROJECT_ROOT / "reports")
    output_path = output_path or (models_dir / DEFAULT_PIPELINE_FILENAME)

    preprocessor_path = models_dir / "preprocessor.joblib"
    if not preprocessor_path.exists():
        raise FileNotFoundError(f"Missing fitted preprocessor: {preprocessor_path}")

    best_info = resolve_best_model_info(models_dir=models_dir, reports_dir=reports_dir)
    preprocessor = load_saved_preprocessor(preprocessor_path)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
        warnings.filterwarnings("ignore", category=UserWarning)
        classifier = joblib.load(best_info["model_path"])

    feature_engineering = preprocessor.named_steps["feature_engineering"]
    column_transformer = _sanitize_column_transformer(preprocessor.named_steps["column_transformer"])
    if classifier.n_features_in_ != len(column_transformer.get_feature_names_out()):
        raise ValueError("Classifier and preprocessor have different feature counts. Run src/train.py again.")

    full_pipeline = Pipeline(
        steps=[
            ("feature_engineering", feature_engineering),
            ("column_transformer", column_transformer),
            ("classifier", classifier),
        ]
    )
    full_pipeline.split_version_ = getattr(preprocessor, "split_version_", 1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(full_pipeline, output_path, compress=3)

    pipeline_path = output_path.resolve()
    if pipeline_path.is_relative_to(PROJECT_ROOT):
        pipeline_path = pipeline_path.relative_to(PROJECT_ROOT)
    metadata: Dict[str, Any] = {
        "pipeline_path": pipeline_path.as_posix(),
        "model_key": best_info["model_key"],
        "model_name": best_info["model_name"],
        "source_model_artifact": Path(best_info["model_path"]).name,
        "source_preprocessor_artifact": preprocessor_path.name,
        "selection_basis": best_info["selection_basis"],
        "pipeline_steps": [name for name, _ in full_pipeline.steps],
        "supports_predict_proba": bool(hasattr(full_pipeline, "predict_proba")),
        "file_size_bytes": int(output_path.stat().st_size),
    }
    return full_pipeline, metadata


def verify_packaged_pipeline(
    pipeline_path: Path,
    test_csv_path: Path,
) -> Dict[str, Any]:
    """Load the saved single-file pipeline from disk and verify metrics on raw test.csv."""
    loaded_pipeline: Pipeline = joblib.load(pipeline_path)

    df_test = pd.read_csv(test_csv_path)
    y_test = df_test["fraudulent"].astype(int).to_numpy()
    X_test = df_test.drop(columns=["fraudulent"])

    y_pred = loaded_pipeline.predict(X_test)
    y_score = get_positive_scores(loaded_pipeline, X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

    return {
        "n_test_samples": int(len(y_test)),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision_fake": round(float(precision_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
        "recall_fake": round(float(recall_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
        "f1_fake": round(float(f1_score(y_test, y_pred, pos_label=1, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_score)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_score)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def main() -> None:
    models_dir = PROJECT_ROOT / "models"
    reports_dir = PROJECT_ROOT / "reports"
    output_path = models_dir / DEFAULT_PIPELINE_FILENAME
    test_csv_path = PROJECT_ROOT / "data" / "processed" / "test.csv"

    _, metadata = build_full_pipeline(
        models_dir=models_dir,
        reports_dir=reports_dir,
        output_path=output_path,
    )

    if test_csv_path.exists():
        metrics = verify_packaged_pipeline(output_path, test_csv_path)
        metadata["verified_test_metrics"] = metrics

    info_path = reports_dir / "packaged_model_info.json"
    info_path.parent.mkdir(parents=True, exist_ok=True)
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"Saved full pipeline to: {output_path} ({metadata['file_size_bytes'] / (1024 * 1024):.2f} MB)")
    print(f"Selected model: {metadata['model_name']} ({metadata['model_key']})")
    print(f"Pipeline steps: {' -> '.join(metadata['pipeline_steps'])}")
    if "verified_test_metrics" in metadata:
        m = metadata["verified_test_metrics"]
        print(
            f"Verified on raw test.csv ({m['n_test_samples']:,} rows): "
            f"F1(Fake)={m['f1_fake']:.4f}, Precision={m['precision_fake']:.4f}, "
            f"Recall={m['recall_fake']:.4f}, PR-AUC={m['pr_auc']:.4f}, ROC-AUC={m['roc_auc']:.4f}, "
            f"CM=[TN={m['tn']}, FP={m['fp']}, FN={m['fn']}, TP={m['tp']}]"
        )
    print(f"Saved packaging metadata to: {info_path}")


if __name__ == "__main__":
    main()
