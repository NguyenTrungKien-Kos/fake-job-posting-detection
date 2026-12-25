"""Run Step 3: stratified split, leakage-free preprocessing, resampling, and artifact saving."""

from __future__ import annotations

from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from scipy import sparse

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import (  # noqa: E402
    build_preprocessor,
    resample_training_data,
    split_dataset,
)


def _describe_split(name: str, y: pd.Series | np.ndarray) -> str:
    arr = np.asarray(y)
    total = len(arr)
    n_fake = int((arr == 1).sum())
    n_real = int((arr == 0).sum())
    pct_fake = (n_fake / total * 100.0) if total else 0.0
    return f"{name:<18} total={total:6,} | real(0)={n_real:6,} | fake(1)={n_fake:5,} ({pct_fake:.2f}%)"


def main() -> None:
    raw_path = PROJECT_ROOT / "data" / "fake_job_postings.csv"
    processed_dir = PROJECT_ROOT / "data" / "processed"
    models_dir = PROJECT_ROOT / "models"
    processed_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw_path)
    print(f"Loaded dataset: {df.shape[0]:,} rows x {df.shape[1]} columns")

    # 1. Stratified split BEFORE any fitting (70% train / 15% val / 15% test)
    X_train_raw, X_val_raw, X_test_raw, y_train, y_val, y_test = split_dataset(df)

    print("\n=== 1. Stratified Split (70 / 15 / 15) ===")
    print(f"Duplicate postings excluded: {len(df) - len(y_train) - len(y_val) - len(y_test):,}")
    print(_describe_split("Train (raw)", y_train))
    print(_describe_split("Validation (raw)", y_val))
    print(_describe_split("Test (raw)", y_test))

    # Save raw splits for reproducibility / inspection
    X_train_raw.assign(fraudulent=y_train).to_csv(processed_dir / "train.csv", index=False)
    X_val_raw.assign(fraudulent=y_val).to_csv(processed_dir / "val.csv", index=False)
    X_test_raw.assign(fraudulent=y_test).to_csv(processed_dir / "test.csv", index=False)

    # 2. Fit preprocessing pipeline strictly on X_train_raw
    preprocessor = build_preprocessor(max_title_features=2000, max_text_features=10000)
    # ColumnTransformer can emit dense arrays for a small vocabulary.
    X_train_proc = sparse.csr_matrix(preprocessor.fit_transform(X_train_raw))
    X_val_proc = sparse.csr_matrix(preprocessor.transform(X_val_raw))
    X_test_proc = sparse.csr_matrix(preprocessor.transform(X_test_raw))

    ct = preprocessor.named_steps["column_transformer"]
    print("\n=== 2. Feature Matrix Summary ===")
    print(f"X_train_proc shape: {X_train_proc.shape} (nnz={X_train_proc.nnz:,})")
    print(f"X_val_proc   shape: {X_val_proc.shape} (nnz={X_val_proc.nnz:,})")
    print(f"X_test_proc  shape: {X_test_proc.shape} (nnz={X_test_proc.nnz:,})")
    for name, trans, _ in ct.transformers_:
        if name == "remainder":
            continue
        if hasattr(trans, "get_feature_names_out"):
            n_feats = len(trans.get_feature_names_out())
        elif name == "numeric":
            n_feats = len(ct.transformers_[3][2])
        else:
            n_feats = len(ct.transformers_[4][2])
        print(f"  - {name:<14}: {n_feats:,} features")

    # Sanity check: ensure no NaNs or Infs in sparse matrices
    for split_name, mat in [("train", X_train_proc), ("val", X_val_proc), ("test", X_test_proc)]:
        if np.isnan(mat.data).any() or np.isinf(mat.data).any():
            raise ValueError(f"Found NaN or Inf in {split_name} matrix!")
    print("Sanity check passed: 0 NaN / Inf values across train, val, test matrices.")

    # Save transformed matrices and fitted preprocessor
    sparse.save_npz(processed_dir / "X_train.npz", X_train_proc)
    sparse.save_npz(processed_dir / "X_val.npz", X_val_proc)
    sparse.save_npz(processed_dir / "X_test.npz", X_test_proc)
    np.save(processed_dir / "y_train.npy", y_train.to_numpy())
    np.save(processed_dir / "y_val.npy", y_val.to_numpy())
    np.save(processed_dir / "y_test.npy", y_test.to_numpy())

    preprocessor_path = models_dir / "preprocessor.joblib"
    # Retain the split convention when a notebook moves only the models and raw CSV.
    preprocessor.split_version_ = 2
    joblib.dump(preprocessor, preprocessor_path)
    print(f"Saved preprocessor pipeline to: {preprocessor_path}")

    # 3. Handle class imbalance ONLY on training split
    X_train_smote, y_train_smote = resample_training_data(X_train_proc, y_train, method="smote", random_state=42)
    X_train_under, y_train_under = resample_training_data(X_train_proc, y_train, method="undersample", random_state=42)

    print("\n=== 3. Training Set Resampling (Val/Test untouched) ===")
    print(_describe_split("Train (original)", y_train))
    print(_describe_split("Train (SMOTE)", y_train_smote))
    print(_describe_split("Train (UnderSample)", y_train_under))

    sparse.save_npz(processed_dir / "X_train_smote.npz", sparse.csr_matrix(X_train_smote))
    np.save(processed_dir / "y_train_smote.npy", np.asarray(y_train_smote))
    sparse.save_npz(processed_dir / "X_train_undersample.npz", sparse.csr_matrix(X_train_under))
    np.save(processed_dir / "y_train_undersample.npy", np.asarray(y_train_under))
    print(f"Saved processed matrices to: {processed_dir}")


if __name__ == "__main__":
    main()
