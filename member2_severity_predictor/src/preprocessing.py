"""Leakage-free preprocessing pipeline for Montgomery County Accident Severity Prediction.

Implements:
- Global seed reproducibility (SEED = 42)
- Memory-safe two-pass chunked stratified sampling (150,000 rows)
- Domain feature engineering (temporal features) and strict leakage column removal
- Stratified 70 / 15 / 15 train / validation / test split BEFORE fitting statistics
- Train-only numeric median imputation, sentinel cleaning, Top-15 categorical encoding,
  one-hot alignment, and StandardScaler normalization to float32
- Square-root tempered balanced class weights for minority severity classes
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

SEED = 42

CLASS_NAMES: List[str] = [
    "No Accident",
    "Property Damage",
    "Personal Injury",
    "Fatal",
]

TARGET_COL = "Accident_Severity"

TARGET_SOURCE_COLS: List[str] = [
    "Accident",
    "Property Damage",
    "Personal Injury",
    "Fatal",
]

LEAKY_POST_STOP_COLS: List[str] = [
    "Contributed To Accident",
    "Search Conducted",
    "Search Disposition",
    "Search Outcome",
    "Search Reason",
    "Search Reason For Stop",
    "Search Type",
    "Search Arrest Reason",
]

ID_REDUNDANT_COLS: List[str] = [
    "SeqID",
    "Geolocation",
    "Agency",
]

HIGH_CARDINALITY_COLS: List[str] = [
    "Description",
    "Location",
    "Model",
    "Driver City",
    "Charge",
]

RAW_TEMPORAL_COLS: List[str] = [
    "Date Of Stop",
    "Time Of Stop",
]

KNOWN_NUMERIC_COLS: List[str] = [
    "Year",
    "Latitude",
    "Longitude",
    "Month",
    "DayOfWeek",
    "IsWeekend",
    "Hour",
    "IsNight",
]


def set_global_seeds(seed: int = SEED) -> None:
    """Set reproducible random seeds across Python, NumPy, and TensorFlow."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf

        tf.keras.utils.set_random_seed(seed)
    except ImportError:
        pass


def _is_yes(series: pd.Series) -> np.ndarray:
    """Return boolean mask where string-normalized values equal 'yes'."""
    return (
        series.fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .eq("yes")
        .to_numpy(dtype=bool)
    )


def construct_severity_target(df: pd.DataFrame) -> np.ndarray:
    """Construct the 4-class ordinal target Accident_Severity.

    Class mapping (highest severity takes precedence):
        0: No Accident (default)
        1: Property Damage (Property Damage == 'Yes' or Accident == 'Yes',
           without Personal Injury or Fatal)
        2: Personal Injury (Personal Injury == 'Yes', without Fatal)
        3: Fatal (Fatal == 'Yes')
    """
    n = len(df)
    severity = np.zeros(n, dtype=np.uint8)

    accident_yes = _is_yes(df["Accident"])
    prop_dmg_yes = _is_yes(df["Property Damage"])
    injury_yes = _is_yes(df["Personal Injury"])
    fatal_yes = _is_yes(df["Fatal"])

    severity[prop_dmg_yes | accident_yes] = 1
    severity[injury_yes] = 2
    severity[fatal_yes] = 3
    return severity


def _allocate_stratified_counts(
    class_counts: np.ndarray, sample_size: int
) -> np.ndarray:
    """Allocate exact per-class sample sizes summing to sample_size using largest remainder."""
    total = int(class_counts.sum())
    if sample_size >= total:
        return class_counts.copy()

    raw_targets = (class_counts / total) * sample_size
    floored = np.floor(raw_targets).astype(np.int64)
    remainders = raw_targets - floored

    # Guarantee every non-empty class has at least 1 sample if possible
    for c in range(len(class_counts)):
        if class_counts[c] > 0 and floored[c] == 0:
            floored[c] = 1

    # Adjust to hit exact sample_size
    diff = sample_size - int(floored.sum())
    if diff > 0:
        order = np.argsort(-remainders)
        for idx in order:
            if diff == 0:
                break
            if floored[idx] < class_counts[idx]:
                floored[idx] += 1
                diff -= 1
    elif diff < 0:
        order = np.argsort(remainders)
        for idx in order:
            if diff == 0:
                break
            if floored[idx] > 1:
                floored[idx] -= 1
                diff += 1

    # Cap by available class counts
    floored = np.minimum(floored, class_counts)
    assert int(floored.sum()) == sample_size, (
        f"Allocated sample count {floored.sum()} != {sample_size}"
    )
    return floored


def load_stratified_sample_two_pass(
    csv_path: str | Path,
    sample_size: int = 150_000,
    chunksize: int = 100_000,
    seed: int = SEED,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Memory-safe two-pass chunked stratified sampling from Traffic_Violations.csv.

    Pass 1 reads only the 4 target source columns in chunks to construct the 4-class
    target label across the entire dataset and pick reproducible stratified row indices.
    Pass 2 reads the full CSV in chunks and keeps only the selected row indices.

    Returns:
        sampled_df: DataFrame with exactly `sample_size` rows and `Accident_Severity`.
        dataset_stats: Full-dataset and sampled class counts/percentages for EDA.
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    # Pass 1: Read only target source columns to compute labels for every row
    target_chunks: List[np.ndarray] = []
    for chunk in pd.read_csv(
        csv_path,
        usecols=TARGET_SOURCE_COLS,
        chunksize=chunksize,
        low_memory=False,
    ):
        target_chunks.append(construct_severity_target(chunk))

    y_all = np.concatenate(target_chunks)
    total_rows = int(len(y_all))
    full_counts = np.bincount(y_all, minlength=len(CLASS_NAMES))

    alloc_counts = _allocate_stratified_counts(full_counts, sample_size)
    rng = np.random.default_rng(seed)

    selected_idx_parts: List[np.ndarray] = []
    for cls_id in range(len(CLASS_NAMES)):
        cls_indices = np.flatnonzero(y_all == cls_id)
        k = int(alloc_counts[cls_id])
        if k > 0:
            chosen = rng.choice(cls_indices, size=k, replace=False)
            selected_idx_parts.append(chosen)

    selected_indices = np.sort(np.concatenate(selected_idx_parts))

    # Pass 2: Stream CSV in chunks and keep only rows in selected_indices
    sampled_chunks: List[pd.DataFrame] = []
    row_offset = 0
    ptr = 0
    n_selected = len(selected_indices)

    for chunk in pd.read_csv(csv_path, chunksize=chunksize, low_memory=False):
        chunk_len = len(chunk)
        chunk_end = row_offset + chunk_len

        end_ptr = int(np.searchsorted(selected_indices, chunk_end, side="left"))
        if end_ptr > ptr:
            local_idx = selected_indices[ptr:end_ptr] - row_offset
            sub = chunk.iloc[local_idx].copy()
            sub[TARGET_COL] = y_all[selected_indices[ptr:end_ptr]].astype(np.int64)
            sampled_chunks.append(sub)
            ptr = end_ptr

        row_offset = chunk_end
        if ptr >= n_selected:
            break

    sampled_df = pd.concat(sampled_chunks, ignore_index=True)

    # Deterministically shuffle sampled rows so classes/dates are well mixed
    sampled_df = sampled_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    sample_counts = np.bincount(
        sampled_df[TARGET_COL].to_numpy(dtype=np.int64), minlength=len(CLASS_NAMES)
    )

    dataset_stats = {
        "total_rows": total_rows,
        "sample_rows": int(len(sampled_df)),
        "class_names": CLASS_NAMES,
        "full_counts": {int(i): int(full_counts[i]) for i in range(len(CLASS_NAMES))},
        "full_pct": {
            int(i): float(full_counts[i] / total_rows * 100.0)
            for i in range(len(CLASS_NAMES))
        },
        "sample_counts": {
            int(i): int(sample_counts[i]) for i in range(len(CLASS_NAMES))
        },
        "sample_pct": {
            int(i): float(sample_counts[i] / len(sampled_df) * 100.0)
            for i in range(len(CLASS_NAMES))
        },
    }
    return sampled_df, dataset_stats


def engineer_and_clean_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply deterministic temporal feature engineering, leakage removal, and sentinel cleaning.

    Does NOT fit any dataset statistics (safe to call before train/val/test split or at inference).
    """
    out = df.copy()

    # 1. Temporal features from Date Of Stop
    if "Date Of Stop" in out.columns:
        dt = pd.to_datetime(out["Date Of Stop"], format="%m/%d/%Y", errors="coerce")
        missing_mask = out["Date Of Stop"].notna() & dt.isna()
        if missing_mask.any():
            dt.loc[missing_mask] = pd.to_datetime(
                out.loc[missing_mask, "Date Of Stop"], errors="coerce"
            )
        out["Month"] = dt.dt.month.astype(float)
        out["DayOfWeek"] = dt.dt.dayofweek.astype(float)
        out["IsWeekend"] = np.where(
            dt.notna(), (dt.dt.dayofweek >= 5).astype(float), np.nan
        )
    else:
        for col in ("Month", "DayOfWeek", "IsWeekend"):
            if col not in out.columns:
                out[col] = np.nan

    # 2. Temporal features from Time Of Stop
    if "Time Of Stop" in out.columns:
        time_str = out["Time Of Stop"].fillna("").astype(str).str.strip()
        hour_str = time_str.str.extract(r"^(\d{1,2}):", expand=False)
        hour = pd.to_numeric(hour_str, errors="coerce")
        hour = hour.where((hour >= 0) & (hour <= 23), np.nan)
        out["Hour"] = hour.astype(float)
        out["IsNight"] = np.where(
            hour.notna(), ((hour >= 20) | (hour < 6)).astype(float), np.nan
        )
    else:
        for col in ("Hour", "IsNight"):
            if col not in out.columns:
                out[col] = np.nan

    # 3. Drop target source, leaky post-stop, ID/redundant, high-cardinality, raw temporal cols
    cols_to_drop = (
        TARGET_SOURCE_COLS
        + LEAKY_POST_STOP_COLS
        + ID_REDUNDANT_COLS
        + HIGH_CARDINALITY_COLS
        + RAW_TEMPORAL_COLS
        + [TARGET_COL]
    )
    existing_drops = [c for c in cols_to_drop if c in out.columns]
    out = out.drop(columns=existing_drops)

    # 4. Coerce known numeric columns & clean domain sentinel values
    for num_col in KNOWN_NUMERIC_COLS:
        if num_col in out.columns:
            out[num_col] = pd.to_numeric(out[num_col], errors="coerce")

    if "Year" in out.columns:
        out.loc[(out["Year"] < 1950) | (out["Year"] > 2026), "Year"] = np.nan
    if "Latitude" in out.columns:
        out.loc[out["Latitude"] == 0.0, "Latitude"] = np.nan
    if "Longitude" in out.columns:
        out.loc[out["Longitude"] == 0.0, "Longitude"] = np.nan

    return out


def _clean_categorical_series(series: pd.Series) -> pd.Series:
    """Normalize raw categorical series values and fill missing with 'Missing'."""
    s = series.where(series.notna(), "Missing").astype(str).str.strip()
    s = s.replace({"": "Missing", "nan": "Missing", "NaN": "Missing", "None": "Missing"})
    return s


def stratified_train_val_test_split(
    X: pd.DataFrame,
    y: np.ndarray,
    seed: int = SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Perform leakage-free stratified 70% Train / 15% Validation / 15% Test split."""
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=seed
    )
    return (
        X_train.reset_index(drop=True),
        X_val.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_train.astype(np.int64),
        y_val.astype(np.int64),
        y_test.astype(np.int64),
    )


def fit_preprocessor(
    X_train_df: pd.DataFrame, top_k: int = 15
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Fit all preprocessing transformations strictly on X_train_df.

    Returns:
        X_train_scaled (np.float32)
        preprocessor dict ready to serialize to saved_models/preprocessor.pkl
    """
    df = X_train_df.copy()

    numeric_cols = [
        c
        for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
    ]
    categorical_cols = [c for c in df.columns if c not in numeric_cols]

    # 1. Fit numeric medians on X_train only
    numeric_medians: Dict[str, float] = {}
    for col in numeric_cols:
        med = float(df[col].median())
        if np.isnan(med):
            med = 0.0
        numeric_medians[col] = med
        df[col] = df[col].fillna(med).astype(np.float32)

    # 2. Fit Top-K categories on X_train only; map rare/unseen to "Other"
    top_k_categories: Dict[str, List[str]] = {}
    for col in categorical_cols:
        cleaned = _clean_categorical_series(df[col])
        top_cats = cleaned.value_counts().nlargest(top_k).index.tolist()
        top_k_categories[col] = top_cats
        df[col] = cleaned.where(cleaned.isin(top_cats), "Other")

    # 3. One-hot encode categoricals
    encoded_df = pd.get_dummies(
        df, columns=categorical_cols, prefix=categorical_cols, dtype=np.float32
    )
    feature_columns: List[str] = encoded_df.columns.tolist()

    # 4. Fit StandardScaler strictly on X_train
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(
        encoded_df.to_numpy(dtype=np.float64)
    ).astype(np.float32)

    preprocessor: Dict[str, Any] = {
        "numeric_cols": numeric_cols,
        "numeric_medians": numeric_medians,
        "categorical_cols": categorical_cols,
        "top_k_categories": top_k_categories,
        "feature_columns": feature_columns,
        "scaler": scaler,
        "class_names": CLASS_NAMES,
        "top_k": top_k,
        "seed": SEED,
    }
    return X_train_scaled, preprocessor


def transform_features(
    X_df: pd.DataFrame, preprocessor: Dict[str, Any]
) -> np.ndarray:
    """Transform an engineered DataFrame (Val/Test/Inference) using fitted preprocessor."""
    df = X_df.copy()

    numeric_cols: List[str] = preprocessor["numeric_cols"]
    numeric_medians: Dict[str, float] = preprocessor["numeric_medians"]
    categorical_cols: List[str] = preprocessor["categorical_cols"]
    top_k_categories: Dict[str, List[str]] = preprocessor["top_k_categories"]
    feature_columns: List[str] = preprocessor["feature_columns"]
    scaler: StandardScaler = preprocessor["scaler"]

    # Ensure every expected numeric column exists and apply train medians
    for col in numeric_cols:
        if col not in df.columns:
            df[col] = numeric_medians[col]
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(
                numeric_medians[col]
            )
        df[col] = df[col].astype(np.float32)

    # Ensure every expected categorical column exists and map unseen/rare -> "Other"
    for col in categorical_cols:
        if col not in df.columns:
            cleaned = pd.Series(["Missing"] * len(df), index=df.index)
        else:
            cleaned = _clean_categorical_series(df[col])
        allowed = set(top_k_categories[col])
        df[col] = cleaned.where(cleaned.isin(allowed), "Other")

    # Keep only expected raw columns before dummy encoding
    df = df[numeric_cols + categorical_cols]

    encoded_df = pd.get_dummies(
        df, columns=categorical_cols, prefix=categorical_cols, dtype=np.float32
    )
    encoded_df = encoded_df.reindex(columns=feature_columns, fill_value=0.0)

    X_scaled = scaler.transform(encoded_df.to_numpy(dtype=np.float64)).astype(
        np.float32
    )
    return X_scaled


def transform_raw_record(
    raw_input_dict: Dict[str, Any], preprocessor: Dict[str, Any]
) -> np.ndarray:
    """Transform a single raw traffic stop dictionary into a scaled (1, D) float32 array."""
    raw_df = pd.DataFrame([raw_input_dict])
    engineered_df = engineer_and_clean_features(raw_df)
    return transform_features(engineered_df, preprocessor)


def compute_tempered_class_weights(
    y_train: np.ndarray, power: float = 0.5
) -> Tuple[Dict[int, float], Dict[int, float]]:
    """Compute balanced class weights on y_train and apply square-root tempering.

    Returns:
        tempered_weights: {class_id: weight ** power}
        raw_balanced_weights: {class_id: balanced_weight}
    """
    classes = np.arange(len(CLASS_NAMES), dtype=np.int64)
    balanced = compute_class_weight(
        class_weight="balanced", classes=classes, y=y_train
    )
    tempered = balanced ** power

    raw_dict = {int(c): float(w) for c, w in zip(classes, balanced)}
    tempered_dict = {int(c): float(w) for c, w in zip(classes, tempered)}
    return tempered_dict, raw_dict


def save_preprocessing_artifacts(
    preprocessor: Dict[str, Any], saved_models_dir: str | Path
) -> Dict[str, Path]:
    """Save scaler.pkl, feature_columns.pkl, and preprocessor.pkl for Member 3 integration."""
    out_dir = Path(saved_models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scaler_path = out_dir / "scaler.pkl"
    feature_cols_path = out_dir / "feature_columns.pkl"
    preprocessor_path = out_dir / "preprocessor.pkl"

    joblib.dump(preprocessor["scaler"], scaler_path)
    joblib.dump(preprocessor["feature_columns"], feature_cols_path)
    joblib.dump(preprocessor, preprocessor_path)

    return {
        "scaler": scaler_path,
        "feature_columns": feature_cols_path,
        "preprocessor": preprocessor_path,
    }


def prepare_datasets(
    csv_path: str | Path,
    sample_size: int = 150_000,
    chunksize: int = 100_000,
    top_k: int = 15,
    seed: int = SEED,
) -> Dict[str, Any]:
    """End-to-end leakage-free data preparation pipeline."""
    set_global_seeds(seed)
    sampled_df, dataset_stats = load_stratified_sample_two_pass(
        csv_path=csv_path,
        sample_size=sample_size,
        chunksize=chunksize,
        seed=seed,
    )

    y = sampled_df[TARGET_COL].to_numpy(dtype=np.int64)
    X_engineered = engineer_and_clean_features(sampled_df)

    X_train_df, X_val_df, X_test_df, y_train, y_val, y_test = (
        stratified_train_val_test_split(X_engineered, y, seed=seed)
    )

    X_train, preprocessor = fit_preprocessor(X_train_df, top_k=top_k)
    X_val = transform_features(X_val_df, preprocessor)
    X_test = transform_features(X_test_df, preprocessor)

    class_weights, raw_balanced_weights = compute_tempered_class_weights(
        y_train, power=0.5
    )

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "preprocessor": preprocessor,
        "class_weights": class_weights,
        "raw_balanced_weights": raw_balanced_weights,
        "dataset_stats": dataset_stats,
        "engineered_columns": list(X_engineered.columns),
    }
