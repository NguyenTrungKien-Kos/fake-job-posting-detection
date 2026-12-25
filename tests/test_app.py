"""Streamlit smoke tests using the packaged model and demo data."""

import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import streamlit as st
from streamlit.testing.v1 import AppTest

from app.app import load_pipeline_and_info
from app.prediction import FLAG_LABELS, predict_scenarios
from app.samples import EMPTY_SAMPLE
from src.risk_analysis import analyze_job_risks


class ScenarioTests(unittest.TestCase):
    def test_all_combinations_keep_known_inputs_and_do_not_modify_record(self):
        pipeline = Mock(spec=["predict", "predict_proba", "classes_"])
        pipeline.predict.return_value = [0, 1, 0, 1]
        pipeline.classes_ = np.array([1, 0])
        pipeline.predict_proba.return_value = np.array([[0.2, 0.8], [0.9, 0.1]] * 2)
        record = {**EMPTY_SAMPLE, "has_company_logo": 1}
        results = predict_scenarios(pipeline, record)
        inputs = pipeline.predict.call_args.args[0]
        self.assertEqual(len(inputs), 4)
        self.assertTrue(inputs.has_company_logo.eq(1).all())
        self.assertEqual(len(inputs[["has_questions", "telecommuting"]].drop_duplicates()), 4)
        self.assertIsNone(record["has_questions"])
        self.assertEqual(results.prob_fake.tolist(), [0.2, 0.9, 0.2, 0.9])

    def test_unknown_flags_do_not_generate_warnings_or_positive_signals(self):
        warnings, positives = analyze_job_risks(EMPTY_SAMPLE)
        for item in warnings + positives:
            self.assertNotRegex(item.title.lower(), "logo|sàng lọc|từ xa")
        negative = analyze_job_risks({"has_company_logo": 0})[0]
        self.assertTrue(any("Không có logo" in item.title for item in negative))
        positive = analyze_job_risks({"has_company_logo": 1})[1]
        self.assertTrue(any("Có logo" in item.title for item in positive))

    def test_pay_range_in_salary_field_alone_triggers_a_check(self):
        for salary in ("$1000.00-$2500.00 per week", "USD 20–30/hour", "1000 to 2000 weekly"):
            with self.subTest(salary=salary):
                warnings, _ = analyze_job_risks({"salary_range": salary})
                salary_checks = [item for item in warnings if "Khoảng lương" in item.title]
                self.assertEqual(len(salary_checks), 1)
                self.assertEqual(salary_checks[0].severity, "low")


class AppTests(unittest.TestCase):
    def setUp(self):
        script = Path(__file__).resolve().parents[1] / "app/app.py"
        self.app = AppTest.from_file(str(script), default_timeout=90).run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)

    def test_both_title_and_description_are_required(self):
        self.app.text_area(key="input_benefits").input("Paid holidays").run()
        self.app.button[0].click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(len(self.app.warning), 2)
        self.assertFalse(self.app.main.metric)
        self.app.text_input(key="input_title").input("Engineer").run()
        self.assertIn("mô tả", self.app.warning[0].value)
        self.assertFalse(self.app.main.metric)
        self.app.text_input(key="input_title").input("  ")
        self.app.text_area(key="input_description").input("Maintain our systems").run()
        self.assertIn("tiêu đề", self.app.warning[0].value)
        self.assertFalse(self.app.main.metric)

    def test_manual_entry_defaults_to_unknown_and_shows_scenarios(self):
        for key in FLAG_LABELS:
            self.assertEqual(self.app.selectbox(key=f"input_{key}").value, "Không rõ")
        self.app.text_input(key="input_title").input("Engineer")
        self.app.text_area(key="input_description").input("Maintain our systems")
        self.app.button[0].click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(len(self.app.dataframe[0].value), 8)
        expected_caption = (
            "chưa được hiệu chuẩn"
            if hasattr(load_pipeline_and_info()[0], "predict_proba")
            else "không cung cấp xác suất"
        )
        self.assertTrue(any(expected_caption in item.value for item in self.app.caption))
        self.assertTrue(any("không thay đổi dự đoán" in item.value for item in self.app.caption))
        self.app.selectbox(key="input_has_questions").select("Có").run()
        self.assertEqual(len(self.app.dataframe[0].value), 4)

    def test_mixed_predictions_do_not_give_a_single_label(self):
        pipeline = Mock(spec=["predict", "steps", "named_steps"])
        pipeline.steps = [("classifier", object())]
        pipeline.named_steps = dict(pipeline.steps)
        pipeline.predict.return_value = [1, 0] * 4
        st.cache_resource.clear()
        self.addCleanup(st.cache_resource.clear)
        with patch("joblib.load", return_value=pipeline):
            self.app.text_input(key="input_title").input("Analyst")
            self.app.text_area(key="input_description").input("Analyze customer data.")
            self.app.button[0].click().run()
        self.assertFalse(self.app.exception)
        self.assertIn("Chưa thể đưa ra", self.app.warning[0].value)
        self.assertFalse(self.app.main.metric)

    def test_decision_score_is_not_displayed_as_a_probability(self):
        pipeline = Mock(spec=["predict", "decision_function", "steps", "named_steps"])
        pipeline.steps = [("classifier", object())]
        pipeline.named_steps = dict(pipeline.steps)
        pipeline.predict.return_value = [1]
        pipeline.decision_function.return_value = [0.25]
        st.cache_resource.clear()
        self.addCleanup(st.cache_resource.clear)
        with patch("joblib.load", return_value=pipeline):
            self.app.selectbox(key="selected_sample").select_index(1).run()
        self.assertFalse(self.app.exception)
        self.assertIn("Tin giả (Fake)", self.app.warning[0].value)
        self.assertFalse(self.app.main.metric)
        pipeline.decision_function.assert_not_called()

    def test_select_samples_and_reset(self):
        for index in range(1, 6):
            self.app.selectbox(key="selected_sample").select_index(index).run()
            self.assertFalse(self.app.exception)
            self.assertTrue(self.app.text_input(key="input_title").value)
            results = [
                box.value for box in [*self.app.warning, *self.app.info] if "Dự đoán của mô hình" in box.value
            ]
            self.assertEqual(len(results), 1)
            self.assertFalse(self.app.dataframe)
            self.assertFalse(any("Độ tin cậy" in item.label for item in self.app.main.metric))
        self.app.sidebar.button[0].click().run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.text_input(key="input_title").value, "")
        for key in FLAG_LABELS:
            self.assertEqual(self.app.selectbox(key=f"input_{key}").value, "Không rõ")
        self.assertFalse(self.app.main.metric)


if __name__ == "__main__":
    unittest.main()
