"""Regression checks using small in-memory records and temporary artifacts."""

import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from src import prepare_data
from src.evaluation import load_raw_splits
from src.modeling import TuningSpec, load_processed_splits, run_all_tuning, run_baselines_and_resampling_study
from src.package_model import build_full_pipeline
from src.preprocessing import TextNormalizer, build_preprocessor, split_dataset
from src.risk_analysis import analyze_job_risks
from src.unsupervised import fit_truncated_svd, summarize_clusters


def postings():
    return pd.DataFrame(
        {
            "job_id": range(100),
            "title": ["Data engineer", "Payroll typist"] * 50,
            "description": [f"Join our engineering team in office {i}" for i in range(100)],
            "fraudulent": [0, 1] * 50,
        }
    )


class PreprocessingTests(unittest.TestCase):
    def test_no_duplicates_across_splits_or_label_columns(self):
        df = postings()
        df = pd.concat([df, df.iloc[:20].assign(job_id=range(100, 120))])
        train, val, test, *_ = split_dataset(df)
        self.assertEqual([len(train), len(val), len(test)], [70, 15, 15])
        all_inputs = pd.concat([train, val, test])
        self.assertFalse(all_inputs.duplicated().any())
        self.assertNotIn("job_id", all_inputs)
        self.assertNotIn("fraudulent", all_inputs)
        self.assertEqual(sum(map(len, split_dataset(df, legacy=True)[:3])), 120)

    def test_dense_preprocessing_and_small_minority(self):
        df = postings()
        df["fraudulent"] = (df.job_id < 6).astype(int)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "data").mkdir()
            df.to_csv(root / "data/fake_job_postings.csv", index=False)
            with patch.object(prepare_data, "PROJECT_ROOT", root), redirect_stdout(io.StringIO()):
                prepare_data.main()
            splits = load_processed_splits(root / "data/processed")
            self.assertTrue(sparse.isspmatrix_csr(splits["X_train"]))
            self.assertEqual(len(set(np.bincount(splits["y_train_smote"]))), 1)
            self.assertEqual(len(splits["y_val"]), 15)
            self.assertEqual(len(load_raw_splits(root / "data")["test"][0]), 15)

    def test_missing_values_match_empty_record(self):
        missing = {
            "company_profile": np.nan,
            "requirements": pd.NA,
            "has_company_logo": pd.NA,
            "telecommuting": np.nan,
            "has_questions": "",
        }
        self.assertEqual(analyze_job_risks(missing), analyze_job_risks({}))
        self.assertEqual(TextNormalizer().clean(pd.NA), "")
        self.assertEqual(TextNormalizer().clean("Did <b>engineers</b> just apply?"), "engineers apply")


class ModelingTests(unittest.TestCase):
    def setUp(self):
        self.train, self.val, _, self.y, y_val, _ = split_dataset(postings())
        self.pre = build_preprocessor()
        self.splits = {
            "X_train": self.pre.fit_transform(self.train),
            "X_val": self.pre.transform(self.val),
            "y_train": self.y.to_numpy(),
            "y_val": y_val.to_numpy(),
        }

    def test_tfidf_baseline_and_clusters_exclude_metadata(self):
        ct = self.pre.named_steps["column_transformer"]
        names = ct.get_feature_names_out()
        width = ct.output_indices_["text_tfidf"].stop
        self.assertLess(width, len(names))
        _, models = run_baselines_and_resampling_study(self.splits, width)
        self.assertEqual(models["baseline_multinomial_nb_tfidf"].n_features_in_, width)
        matrix = sparse.csr_matrix(self.splits["X_train"])
        _, coords = fit_truncated_svd(matrix)
        self.assertEqual(coords.shape[1], min(matrix.shape))
        clusters = summarize_clusters(matrix, self.y.to_numpy(), self.y.to_numpy(), names, top_terms_k=100)
        for terms in clusters["top_tfidf_terms"]:
            self.assertNotRegex(terms, r"\[(cat|bin|num)\]")

    def test_cv_fits_only_training_rows_and_refits_saved_features(self):
        spec = TuningSpec("lr", "LR", "grid", lambda _: LogisticRegression(), {"C": [1.0]}, n_jobs=1)
        transformer = type(self.pre.named_steps["column_transformer"])
        fit_transform = transformer.fit_transform
        fold_sizes = []

        def track_fit(estimator, X, *args, **kwargs):
            fold_sizes.append(len(X))
            return fit_transform(estimator, X, *args, **kwargs)

        with (
            patch("src.modeling.get_tuning_specs", return_value=[spec]),
            patch.object(transformer, "fit_transform", track_fit),
            redirect_stdout(io.StringIO()),
        ):
            _, models, details = run_all_tuning(
                self.splits, self.train.assign(fraudulent=self.y), self.pre, n_splits=2
            )
        self.assertEqual(fold_sizes, [35, 35])
        self.assertEqual(models["lr"].n_features_in_, self.splits["X_train"].shape[1])
        self.assertEqual(details["lr"]["best_params"], {"C": 1.0})

    def test_package_uses_validation_even_if_test_winner_differs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            joblib.dump(self.pre, root / "preprocessor.joblib")
            svm = LinearSVC().fit(self.splits["X_train"], self.y)
            joblib.dump(svm, root / "tuned_linear_svc.joblib")
            (root / "tuned_mlp.joblib").touch()
            (root / "tuning_results.json").write_text(json.dumps({"best_model_key": "linear_svc"}))
            (root / "test_evaluation_details.json").write_text(
                json.dumps({"best_test_model_key": "tuned_mlp"})
            )
            path = root / "out/model.joblib"
            _, info = build_full_pipeline(root, root, path)
            self.assertEqual(info["model_key"], "tuned_linear_svc")
            self.assertFalse(info["supports_predict_proba"])
            np.testing.assert_array_equal(
                joblib.load(path).predict(self.val), svm.predict(self.splits["X_val"])
            )


if __name__ == "__main__":
    unittest.main()
