"""Data splitting, cleaning, feature engineering, and preprocessing pipeline."""

from __future__ import annotations

import html
import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, OneHotEncoder

TEXT_COLUMNS: List[str] = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits",
    "department",
]

MISSING_FLAG_COLUMNS: List[str] = [
    "company_profile",
    "requirements",
    "benefits",
    "salary_range",
    "department",
]

CATEGORICAL_COLUMNS: List[str] = [
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function",
    "country",
]

BINARY_COLUMNS: List[str] = [
    "telecommuting",
    "has_company_logo",
    "has_questions",
    *[f"missing_{col}" for col in MISSING_FLAG_COLUMNS],
]

LENGTH_SOURCE_COLUMNS: List[str] = [
    "company_profile",
    "description",
    "requirements",
    "benefits",
]

NUMERIC_COLUMNS: List[str] = [
    f"{col}_{metric}"
    for col in LENGTH_SOURCE_COLUMNS
    for metric in ("char_len", "word_count")
]

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_WHITESPACE_RE = re.compile(r"\s+")


# Extra NLTK English stopwords surviving the tokenizer used for the packaged
# model. Keep train and inference identical even on machines without corpora.
_STOPWORDS = ENGLISH_STOP_WORDS.union(
    "ain aren couldn did didn does doesn doing don hadn hasn haven having isn "
    "just ll ma mightn mustn needn shan shouldn theirs ve wasn weren won wouldn".split()
)


class TextNormalizer:
    """Clean HTML/URLs, remove stopwords, and lemmatize tokens with caching."""

    def __init__(self, lemmatize: bool = False) -> None:
        self.stopwords = _STOPWORDS
        self._lemma_cache: Dict[str, str] = {}
        self._lemmatizer = None
        if lemmatize:
            from nltk.stem import WordNetLemmatizer

            self._lemmatizer = WordNetLemmatizer()

    def _lemmatize_token(self, token: str) -> str:
        if self._lemmatizer is None:
            return token
        cached = self._lemma_cache.get(token)
        if cached is not None:
            return cached
        lemma = self._lemmatizer.lemmatize(token)
        self._lemma_cache[token] = lemma
        return lemma

    def clean(self, text: object) -> str:
        """Normalize a single text value into space-separated cleaned tokens."""
        if pd.isna(text):
            return ""
        value = html.unescape(str(text)).lower()
        value = _URL_RE.sub(" ", value)
        value = _HTML_TAG_RE.sub(" ", value)
        value = _NON_ALPHA_RE.sub(" ", value)
        value = _WHITESPACE_RE.sub(" ", value).strip()
        if not value:
            return ""

        tokens = [
            self._lemmatize_token(tok)
            for tok in value.split()
            if len(tok) > 1 and tok not in self.stopwords
        ]
        return " ".join(tokens)


def extract_country(location_series: pd.Series) -> pd.Series:
    """Extract top-level country code from `location` strings like 'US, NY, New York'."""
    country = location_series.fillna("Unknown").astype(str).str.split(",").str[0].str.strip()
    return country.replace({"": "Unknown"})


class JobPostingFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless row-level feature engineering for job postings (no data leakage)."""

    # Old joblib artifacts predate this option and were trained without WordNet.
    lemmatize = False

    def __init__(self, lemmatize: bool = False) -> None:
        self.lemmatize = lemmatize

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "JobPostingFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()
        normalizer = TextNormalizer(lemmatize=self.lemmatize)

        # 1. Binary missing indicators before filling NAs
        for col in MISSING_FLAG_COLUMNS:
            if col in df.columns:
                missing_mask = df[col].isna() | (df[col].astype(str).str.strip() == "")
                df[f"missing_{col}"] = missing_mask.astype(int)
            else:
                df[f"missing_{col}"] = 1

        # 2. Fill missing text values and compute length features
        for col in TEXT_COLUMNS:
            if col in df.columns:
                df[col] = df[col].fillna("").astype(str)
            else:
                df[col] = ""

        for col in LENGTH_SOURCE_COLUMNS:
            df[f"{col}_char_len"] = df[col].str.len().astype(float)
            df[f"{col}_word_count"] = df[col].str.split().str.len().astype(float)

        # 3. Clean text and combine fields
        cleaned_fields = {col: df[col].map(normalizer.clean) for col in TEXT_COLUMNS}
        df["cleaned_title"] = cleaned_fields["title"]
        df["combined_text"] = (
            cleaned_fields["title"]
            + " "
            + cleaned_fields["department"]
            + " "
            + cleaned_fields["company_profile"]
            + " "
            + cleaned_fields["description"]
            + " "
            + cleaned_fields["requirements"]
            + " "
            + cleaned_fields["benefits"]
        ).str.strip()

        # 4. Categorical and binary columns
        df["country"] = extract_country(df["location"]) if "location" in df.columns else "Unknown"
        for col in CATEGORICAL_COLUMNS:
            if col != "country":
                df[col] = df[col].fillna("Unknown").astype(str).replace({"": "Unknown"}) if col in df.columns else "Unknown"

        for col in ("telecommuting", "has_company_logo", "has_questions"):
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int) if col in df.columns else 0

        return df


def split_dataset(
    df: pd.DataFrame,
    target_col: str = "fraudulent",
    train_size: float = 0.70,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42,
    legacy: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Split unique postings. Use legacy=True only to reproduce the original demo split."""
    if min(train_size, val_size, test_size) <= 0:
        raise ValueError("All split fractions must be positive.")
    if not np.isclose(train_size + val_size + test_size, 1.0):
        raise ValueError("train_size + val_size + test_size must equal 1.0")

    if not legacy:
        df = df.drop_duplicates(subset=df.columns.drop("job_id", errors="ignore"))

    drop_cols = [c for c in (target_col, "job_id") if c in df.columns]
    X = df.drop(columns=drop_cols)
    y = df[target_col].astype(int)

    # The old 1 - 0.70 rounded up to one extra held-out row on EMSCAD.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        train_size=None if legacy else train_size,
        test_size=(1.0 - train_size) if legacy else None,
        stratify=y,
        random_state=random_state,
    )

    val_ratio_of_temp = val_size / (val_size + test_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        train_size=val_ratio_of_temp,
        stratify=y_temp,
        random_state=random_state,
    )

    return (
        X_train.reset_index(drop=True),
        X_val.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_val.reset_index(drop=True),
        y_test.reset_index(drop=True),
    )


def build_preprocessor(
    max_title_features: int = 2000,
    max_text_features: int = 10000,
    lemmatize: bool = False,
) -> Pipeline:
    """Create the full preprocessing Pipeline (feature engineering + ColumnTransformer)."""
    column_transformer = ColumnTransformer(
        transformers=[
            (
                "title_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=max_title_features,
                    min_df=2,
                    sublinear_tf=True,
                ),
                "cleaned_title",
            ),
            (
                "text_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=max_text_features,
                    min_df=3,
                    sublinear_tf=True,
                ),
                "combined_text",
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", min_frequency=5),
                CATEGORICAL_COLUMNS,
            ),
            (
                "numeric",
                MaxAbsScaler(),
                NUMERIC_COLUMNS,
            ),
            (
                "binary",
                "passthrough",
                BINARY_COLUMNS,
            ),
        ],
        sparse_threshold=0.3,
    )

    return Pipeline(
        steps=[
            ("feature_engineering", JobPostingFeatureEngineer(lemmatize=lemmatize)),
            ("column_transformer", column_transformer),
        ]
    )


def resample_training_data(
    X_train: sparse.spmatrix | np.ndarray,
    y_train: pd.Series | np.ndarray,
    method: str = "smote",
    random_state: int = 42,
):
    """Apply SMOTE or RandomUnderSampler ONLY on training data."""
    method_key = method.lower()
    if method_key == "none":
        return X_train, y_train
    if method_key == "smote":
        from imblearn.over_sampling import SMOTE

        minority_size = int(pd.Series(y_train).value_counts().min())
        if minority_size < 2:
            raise ValueError("SMOTE requires at least two training samples per class.")
        sampler = SMOTE(random_state=random_state, k_neighbors=min(5, minority_size - 1))
        return sampler.fit_resample(X_train, y_train)
    if method_key == "undersample":
        from imblearn.under_sampling import RandomUnderSampler

        sampler = RandomUnderSampler(random_state=random_state)
        return sampler.fit_resample(X_train, y_train)
    raise ValueError(f"Unsupported resampling method: {method}. Choose 'smote', 'undersample', or 'none'.")
