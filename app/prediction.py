"""Evaluate all compatible inputs when the user cannot confirm a binary flag."""

from itertools import product
from typing import Any

import pandas as pd

FLAG_LABELS = {
    "has_company_logo": "Có logo công ty",
    "telecommuting": "Làm việc từ xa",
    "has_questions": "Có câu hỏi sàng lọc",
}


def predict_scenarios(pipeline: Any, record: dict) -> pd.DataFrame:
    """Keep known flags fixed and evaluate up to eight possibilities in one batch."""
    unknown = [key for key in FLAG_LABELS if pd.isna(record.get(key))]
    # The fitted pipeline only accepts 0/1. Passing a missing value would silently
    # encode it as 0. Do not assign a probability distribution to the missing flags.
    inputs = pd.DataFrame([
        {**record, **dict(zip(unknown, values, strict=True))}
        for values in product((0, 1), repeat=len(unknown))
    ])
    results = inputs[unknown].copy()
    results["label"] = pipeline.predict(inputs)
    if hasattr(pipeline, "predict_proba"):
        fake_index = list(pipeline.classes_).index(1)
        results["prob_fake"] = pipeline.predict_proba(inputs)[:, fake_index]
    return results
