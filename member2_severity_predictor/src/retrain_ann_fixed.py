"""Standalone retraining script for Tabular ANN v2 (Selective StandardScaler Fix).

Fixes the out-of-distribution scaling spikes caused by applying StandardScaler to rare
one-hot encoded binary columns (e.g., Alcohol_Yes: +21.7 sigma, Commercial Vehicle_Yes:
+15.6 sigma, Work Zone_Yes: +61.3 sigma, HAZMAT_Yes: +102.0 sigma).

Safety:
    Does NOT overwrite existing v1 artifacts (`best_ann.keras`, `preprocessor.pkl`,
    `scaler.pkl`, `feature_columns.pkl`, `metrics.json`). Writes all new artifacts to:
        - saved_models/best_ann_v2.keras
        - saved_models/preprocessor_v2.pkl
        - saved_models/scaler_v2.pkl
        - saved_models/feature_columns_v2.pkl
        - reports/metrics_v2.json

Example usage:
    python src/retrain_ann_fixed.py
    python src/retrain_ann_fixed.py --use-focal-loss --focal-gamma 2.0 --epochs 40
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.compose import ColumnTransformer
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
from tensorflow.keras import layers, models, regularizers
from tensorflow.keras.callbacks import Callback, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import (  # noqa: E402
    CLASS_NAMES,
    SEED,
    TARGET_COL,
    _clean_categorical_series,
    compute_tempered_class_weights,
    engineer_and_clean_features,
    load_stratified_sample_two_pass,
    set_global_seeds,
    stratified_train_val_test_split,
    transform_raw_record,
)

# Exact 8 numeric columns from preprocessing.py / metrics.json.
# Note: IsWeekend and IsNight are binary {0, 1} numeric columns, while the remaining
# 6 are continuous. All 151 one-hot categorical dummy columns are left unscaled {0, 1}.
EXPECTED_NUMERIC_COLS: List[str] = [
    "Latitude",
    "Longitude",
    "Year",
    "Month",
    "DayOfWeek",
    "IsWeekend",
    "Hour",
    "IsNight",
]


@tf.keras.utils.register_keras_serializable(package="member2_v2")
class SparseCategoricalFocalLoss(tf.keras.losses.Loss):
    """Multi-class focal loss for sparse integer labels with optional per-class alpha."""

    def __init__(
        self,
        gamma: float = 2.0,
        alpha: Optional[List[float]] = None,
        from_logits: bool = False,
        name: str = "sparse_categorical_focal_loss",
        **kwargs,
    ) -> None:
        super().__init__(name=name, **kwargs)
        self.gamma = float(gamma)
        self.alpha = [float(a) for a in alpha] if alpha is not None else None
        self.from_logits = bool(from_logits)

    def call(self, y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
        y_true_int = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        if self.from_logits:
            probs = tf.nn.softmax(y_pred, axis=-1)
        else:
            probs = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

        num_classes = tf.shape(probs)[-1]
        y_true_oh = tf.one_hot(y_true_int, depth=num_classes, dtype=probs.dtype)
        pt = tf.reduce_sum(y_true_oh * probs, axis=-1)

        focal_factor = tf.pow(1.0 - pt, self.gamma)
        ce = -tf.math.log(tf.clip_by_value(pt, 1e-7, 1.0))
        loss = focal_factor * ce

        if self.alpha is not None:
            alpha_vec = tf.constant(self.alpha, dtype=probs.dtype)
            alpha_t = tf.gather(alpha_vec, y_true_int)
            loss = alpha_t * loss

        return loss

    def get_config(self) -> Dict[str, Any]:
        cfg = super().get_config()
        cfg.update(
            {
                "gamma": self.gamma,
                "alpha": self.alpha,
                "from_logits": self.from_logits,
            }
        )
        return cfg


class ValMacroF1Callback(Callback):
    """Logs validation macro-F1 at the end of every epoch for monitoring/checkpointing."""

    def __init__(self, X_val: np.ndarray, y_val: np.ndarray, batch_size: int = 512) -> None:
        super().__init__()
        self.X_val = X_val
        self.y_val = y_val
        self.batch_size = batch_size

    def on_epoch_end(self, epoch: int, logs: Optional[Dict[str, Any]] = None) -> None:
        probs = self.model.predict(self.X_val, batch_size=self.batch_size, verbose=0)
        preds = np.argmax(probs, axis=1)
        macro_f1 = float(f1_score(self.y_val, preds, average="macro", zero_division=0))
        if logs is not None:
            logs["val_macro_f1"] = macro_f1


def fit_selective_preprocessor(
    X_train_df: pd.DataFrame,
    top_k: int = 15,
    scale_binary_numeric: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Fit preprocessor strictly on X_train using ColumnTransformer for selective scaling.

    Applies StandardScaler ONLY to numeric columns; leaves all 151 one-hot categorical
    dummy columns untouched as clean {0.0, 1.0} values via remainder='passthrough'.
    """
    df = X_train_df.copy()

    numeric_cols = [
        c
        for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])
    ]
    categorical_cols = [c for c in df.columns if c not in numeric_cols]

    # 1. Fit train-only numeric medians
    numeric_medians: Dict[str, float] = {}
    for col in numeric_cols:
        med = float(df[col].median())
        if np.isnan(med):
            med = 0.0
        numeric_medians[col] = med
        df[col] = df[col].fillna(med).astype(np.float32)

    # 2. Fit train-only Top-K categories; map rare/unseen to "Other"
    top_k_categories: Dict[str, List[str]] = {}
    for col in categorical_cols:
        cleaned = _clean_categorical_series(df[col])
        top_cats = cleaned.value_counts().nlargest(top_k).index.tolist()
        top_k_categories[col] = top_cats
        df[col] = cleaned.where(cleaned.isin(top_cats), "Other")

    # 3. Ensure deterministic column order: numeric first, then categorical one-hot dummies
    df = df[numeric_cols + categorical_cols]
    encoded_df = pd.get_dummies(
        df, columns=categorical_cols, prefix=categorical_cols, dtype=np.float32
    )
    feature_columns: List[str] = encoded_df.columns.tolist()

    # Verify numeric columns occupy the exact leading indices so passthrough preserves order
    assert feature_columns[: len(numeric_cols)] == numeric_cols, (
        "Numeric columns must precede categorical dummy columns to preserve schema order."
    )

    if scale_binary_numeric:
        scaled_cols = list(numeric_cols)
    else:
        scaled_cols = [c for c in numeric_cols if c not in {"IsWeekend", "IsNight"}]

    scaled_indices = [feature_columns.index(c) for c in scaled_cols]

    # Keep numeric positions unchanged when using ColumnTransformer by verifying contiguous prefix
    # or reordering cleanly if IsWeekend/IsNight are passed through.
    scaler = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), scaled_indices),
        ],
        remainder="passthrough",
        sparse_threshold=0.0,
    )

    X_raw_np = encoded_df.to_numpy(dtype=np.float64)
    X_transformed = scaler.fit_transform(X_raw_np).astype(np.float32)

    # If a subset of numeric cols was passed through, ColumnTransformer moved scaled_indices
    # to the front; update feature_columns to reflect the exact transformed column order.
    if scaled_indices != list(range(len(scaled_indices))):
        passthrough_indices = [i for i in range(len(feature_columns)) if i not in scaled_indices]
        ordered_feature_columns = [feature_columns[i] for i in scaled_indices] + [
            feature_columns[i] for i in passthrough_indices
        ]
    else:
        ordered_feature_columns = feature_columns

    # When transform_raw_record() is called in existing preprocessing.py, it calls:
    #   encoded_df = encoded_df.reindex(columns=feature_columns, fill_value=0.0)
    #   scaler.transform(encoded_df.to_numpy(dtype=np.float64))
    # Therefore we assert scaled_indices is a prefix when keeping exact feature_columns order.
    if scaled_indices != list(range(len(scaled_indices))):
        raise ValueError(
            "Non-prefix scaled_indices detected. Keep scale_binary_numeric=True to stay "
            "100% drop-in compatible with existing src/preprocessing.py transform_raw_record()."
        )

    preprocessor_v2: Dict[str, Any] = {
        "numeric_cols": numeric_cols,
        "numeric_medians": numeric_medians,
        "categorical_cols": categorical_cols,
        "top_k_categories": top_k_categories,
        "feature_columns": ordered_feature_columns,
        "scaled_cols": scaled_cols,
        "passthrough_cols": [c for c in ordered_feature_columns if c not in scaled_cols],
        "scaler": scaler,
        "scaler_type": "ColumnTransformer(StandardScaler on numeric only, passthrough on one-hot)",
        "class_names": CLASS_NAMES,
        "top_k": top_k,
        "seed": SEED,
    }
    return X_transformed, preprocessor_v2


def transform_with_preprocessor(
    X_df: pd.DataFrame, preprocessor: Dict[str, Any]
) -> np.ndarray:
    """Transform an engineered DataFrame using a fitted v2 selective preprocessor."""
    df = X_df.copy()

    numeric_cols: List[str] = preprocessor["numeric_cols"]
    numeric_medians: Dict[str, float] = preprocessor["numeric_medians"]
    categorical_cols: List[str] = preprocessor["categorical_cols"]
    top_k_categories: Dict[str, List[str]] = preprocessor["top_k_categories"]
    feature_columns: List[str] = preprocessor["feature_columns"]
    scaler = preprocessor["scaler"]

    for col in numeric_cols:
        if col not in df.columns:
            df[col] = numeric_medians[col]
        else:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(numeric_medians[col])
        df[col] = df[col].astype(np.float32)

    for col in categorical_cols:
        if col not in df.columns:
            cleaned = pd.Series(["Missing"] * len(df), index=df.index)
        else:
            cleaned = _clean_categorical_series(df[col])
        allowed = set(top_k_categories[col])
        df[col] = cleaned.where(cleaned.isin(allowed), "Other")

    df = df[numeric_cols + categorical_cols]
    encoded_df = pd.get_dummies(
        df, columns=categorical_cols, prefix=categorical_cols, dtype=np.float32
    )
    encoded_df = encoded_df.reindex(columns=feature_columns, fill_value=0.0)
    return scaler.transform(encoded_df.to_numpy(dtype=np.float64)).astype(np.float32)


def build_ann_v2(
    input_dim: int,
    num_classes: int = 4,
    l2_strength: float = 1e-4,
    use_batchnorm: bool = True,
    use_focal_loss: bool = False,
    focal_gamma: float = 2.0,
    focal_alpha: Optional[List[float]] = None,
    learning_rate: float = 1e-3,
) -> tf.keras.Model:
    """Build 4-class regularized Tabular ANN with optional BatchNormalization & Focal Loss."""
    l2_reg = regularizers.l2(l2_strength)
    model_layers: List[layers.Layer] = [layers.Input(shape=(input_dim,))]

    for units, drop_rate in ((256, 0.25), (128, 0.20), (64, 0.10)):
        model_layers.append(
            layers.Dense(units, activation=None if use_batchnorm else "relu", kernel_regularizer=l2_reg)
        )
        if use_batchnorm:
            model_layers.append(layers.BatchNormalization())
            model_layers.append(layers.Activation("relu"))
        model_layers.append(layers.Dropout(drop_rate))

    model_layers.append(layers.Dense(num_classes, activation="softmax"))
    model = models.Sequential(model_layers, name="Tabular_ANN_v2_SelectiveScaler")

    if use_focal_loss:
        loss_fn: Any = SparseCategoricalFocalLoss(
            gamma=focal_gamma,
            alpha=focal_alpha,
            from_logits=False,
        )
    else:
        loss_fn = "sparse_categorical_crossentropy"

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss=loss_fn,
        metrics=["accuracy"],
    )
    return model


def evaluate_split(
    model: tf.keras.Model, X: np.ndarray, y: np.ndarray
) -> Tuple[Dict[str, Any], np.ndarray, np.ndarray]:
    """Compute loss, accuracy, macro-F1, weighted-F1, classification report & confusion matrix."""
    loss, acc = model.evaluate(X, y, batch_size=512, verbose=0)
    probs = model.predict(X, batch_size=512, verbose=0)
    preds = np.argmax(probs, axis=1)
    macro_f1 = float(f1_score(y, preds, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y, preds, average="weighted", zero_division=0))
    report_text = classification_report(
        y, preds, target_names=CLASS_NAMES, digits=4, zero_division=0
    )
    report_dict = classification_report(
        y, preds, target_names=CLASS_NAMES, output_dict=True, zero_division=0
    )
    cm_raw = confusion_matrix(y, preds, labels=list(range(len(CLASS_NAMES))))
    row_sums = cm_raw.sum(axis=1, keepdims=True)
    cm_pct = np.round(np.divide(cm_raw * 100.0, np.where(row_sums == 0, 1, row_sums)), 2)

    metrics = {
        "loss": float(loss),
        "accuracy": float(acc),
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class_recall": {
            CLASS_NAMES[i]: float(report_dict[CLASS_NAMES[i]]["recall"])
            for i in range(len(CLASS_NAMES))
        },
        "classification_report_text": report_text,
        "classification_report_dict": report_dict,
        "confusion_matrix_raw": cm_raw.tolist(),
        "confusion_matrix_pct": cm_pct.tolist(),
    }
    return metrics, preds, probs


def build_raw_stop_record(
    violation_type: str = "Citation",
    vehicle_type: str = "02 - Automobile",
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Construct a traffic stop record matching app.py / pipeline.py defaults."""
    hour = float((overrides or {}).get("Hour", 14))
    hour = max(0.0, min(23.0, hour))
    dow = float((overrides or {}).get("DayOfWeek", 2))
    state = str((overrides or {}).get("State", "MD"))

    rec: Dict[str, Any] = {
        "Violation Type": violation_type,
        "VehicleType": vehicle_type,
        "Month": 6.0,
        "DayOfWeek": dow,
        "IsWeekend": 1.0 if dow >= 5.0 else 0.0,
        "Hour": hour,
        "IsNight": 1.0 if (hour >= 20.0 or hour < 6.0) else 0.0,
        "Belts": "No",  # Seatbelt Worn = Yes -> Belts violation = No
        "Alcohol": "No",
        "Work Zone": "No",
        "SubAgency": "4th District, Wheaton",
        "Color": "BLACK",
        "Year": 2018,
        "State": state,
        "Driver State": state,
        "DL State": state,
        "Commercial Vehicle": "No",
        "Commercial License": "No",
        "HAZMAT": "No",
        "Article": "Transportation Article",
        "Arrest Type": "A - Marked Patrol",
        "Make": "HONDA",
        "Race": "WHITE",
        "Gender": "M",
        "Latitude": 39.0458,
        "Longitude": -77.0947,
    }
    if overrides:
        for k, v in overrides.items():
            rec[k] = v
        # Recompute derived temporal indicators after overrides
        h = max(0.0, min(23.0, float(rec["Hour"])))
        d = float(rec["DayOfWeek"])
        rec["Hour"] = h
        rec["IsNight"] = 1.0 if (h >= 20.0 or h < 6.0) else 0.0
        rec["IsWeekend"] = 1.0 if d >= 5.0 else 0.0
    return rec


def run_single_prediction(
    model: tf.keras.Model,
    preprocessor: Dict[str, Any],
    record: Dict[str, Any],
) -> Tuple[Dict[str, float], str, float]:
    """Run single-record inference and return (probs_dict, argmax_label, max_abs_feature)."""
    X_row = transform_raw_record(record, preprocessor)
    max_abs = float(np.max(np.abs(X_row)))
    probs = model.predict(X_row, verbose=0)[0].astype(float)
    s = float(np.sum(probs))
    if s > 0:
        probs = probs / s
    class_names = preprocessor["class_names"]
    pred_id = int(np.argmax(probs))
    probs_dict = {str(class_names[i]): float(probs[i]) for i in range(len(class_names))}
    return probs_dict, str(class_names[pred_id]), max_abs


def run_side_by_side_sensitivity_tests(
    v1_model_path: Path,
    v1_prep_path: Path,
    v2_model_path: Path,
    v2_prep_path: Path,
) -> List[Dict[str, Any]]:
    """Run identical sensitivity scenarios on v1 and v2 models and print side-by-side table."""
    v2_model = tf.keras.models.load_model(v2_model_path)
    v2_prep = joblib.load(v2_prep_path)

    has_v1 = v1_model_path.exists() and v1_prep_path.exists()
    v1_model = tf.keras.models.load_model(v1_model_path) if has_v1 else None
    v1_prep = joblib.load(v1_prep_path) if has_v1 else None

    scenarios: List[Tuple[str, str, str, Dict[str, Any]]] = [
        ("1. Baseline safe (red_light)", "Citation", "02 - Automobile", {}),
        ("2. Alcohol only (Yes)", "Citation", "02 - Automobile", {"Alcohol": "Yes"}),
        ("3. Late night only (Hour=3)", "Citation", "02 - Automobile", {"Hour": 3}),
        ("4. Seatbelt=No only (Belts=Yes)", "Citation", "02 - Automobile", {"Belts": "Yes"}),
        (
            "5. User combo (Alc=Y, Hr=4, Sun, Comm=Y)",
            "Citation",
            "02 - Automobile",
            {"Alcohol": "Yes", "Hour": 4, "DayOfWeek": 6, "Commercial Vehicle": "Yes"},
        ),
        (
            "6. Combined high-risk (Alc=Y,NoBelt,Hr=3,Sun,Comm=Y,WZ=Y)",
            "Citation",
            "02 - Automobile",
            {
                "Alcohol": "Yes",
                "Belts": "Yes",
                "Hour": 3,
                "DayOfWeek": 6,
                "Commercial Vehicle": "Yes",
                "Work Zone": "Yes",
            },
        ),
        (
            "7. High-risk w/o Comm/WZ (Alc=Y,NoBelt,Hr=3,Sun)",
            "Citation",
            "02 - Automobile",
            {"Alcohol": "Yes", "Belts": "Yes", "Hour": 3, "DayOfWeek": 6},
        ),
        ("8. Commercial Vehicle only (Yes)", "Citation", "02 - Automobile", {"Commercial Vehicle": "Yes"}),
        ("9. Work Zone only (Yes)", "Citation", "02 - Automobile", {"Work Zone": "Yes"}),
        ("10. HAZMAT only (Yes)", "Citation", "02 - Automobile", {"HAZMAT": "Yes"}),
        ("11. Warning (car / green_light)", "Warning", "02 - Automobile", {}),
        ("12. Motorcycle (Citation)", "Citation", "01 - Motorcycle", {}),
        ("13. Light Duty Truck (Citation)", "Citation", "05 - Light Duty Truck", {}),
        ("14. Heavy Duty Truck / Bus (Citation)", "Citation", "06 - Heavy Duty Truck", {}),
    ]

    print("\n" + "=" * 124)
    print("SIDE-BY-SIDE SENSITIVITY TEST: v1 (all scaled) vs. v2 (numeric-only StandardScaler)")
    print("=" * 124)
    header = (
        f"{'Scenario':<52} | {'Ver':>3} | {'No Acc':>7} | {'PropDmg':>7} | "
        f"{'Injury':>7} | {'Fatal':>6} | {'Crash%':>7} | {'max|X|':>6} | Pred"
    )
    print(header)
    print("-" * len(header))

    results_log: List[Dict[str, Any]] = []
    for name, vtype, veh, ovr in scenarios:
        rec = build_raw_stop_record(violation_type=vtype, vehicle_type=veh, overrides=ovr)
        entry: Dict[str, Any] = {"scenario": name}

        if has_v1 and v1_model is not None and v1_prep is not None:
            p1, lbl1, max1 = run_single_prediction(v1_model, v1_prep, rec)
            crash1 = (1.0 - p1["No Accident"]) * 100.0
            print(
                f"{name:<52} | {'v1':>3} | {p1['No Accident']*100:6.2f}% | "
                f"{p1['Property Damage']*100:6.2f}% | {p1['Personal Injury']*100:6.2f}% | "
                f"{p1['Fatal']*100:5.2f}% | {crash1:6.2f}% | {max1:6.2f} | {lbl1}"
            )
            entry["v1"] = {
                "probs": p1,
                "pred": lbl1,
                "crash_pct": round(crash1, 4),
                "max_abs_x": round(max1, 4),
            }

        p2, lbl2, max2 = run_single_prediction(v2_model, v2_prep, rec)
        crash2 = (1.0 - p2["No Accident"]) * 100.0
        print(
            f"{'':<52} | {'v2':>3} | {p2['No Accident']*100:6.2f}% | "
            f"{p2['Property Damage']*100:6.2f}% | {p2['Personal Injury']*100:6.2f}% | "
            f"{p2['Fatal']*100:5.2f}% | {crash2:6.2f}% | {max2:6.2f} | {lbl2}"
        )
        print("-" * len(header))
        entry["v2"] = {
            "probs": p2,
            "pred": lbl2,
            "crash_pct": round(crash2, 4),
            "max_abs_x": round(max2, 4),
        }
        results_log.append(entry)

    return results_log


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Retrain Member 2 Tabular ANN with selective StandardScaler (numeric cols only)."
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=PROJECT_ROOT / "data" / "Traffic_Violations.csv",
        help="Path to Traffic_Violations.csv",
    )
    parser.add_argument("--sample-size", type=int, default=150_000, help="Stratified sample size")
    parser.add_argument("--chunksize", type=int, default=100_000, help="CSV streaming chunk size")
    parser.add_argument("--top-k", type=int, default=15, help="Top-K categories per categorical col")
    parser.add_argument("--epochs", type=int, default=35, help="Max training epochs")
    parser.add_argument("--batch-size", type=int, default=256, help="Training batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial Adam learning rate")
    parser.add_argument("--l2", type=float, default=1e-4, help="L2 weight decay strength")
    parser.add_argument(
        "--weight-power",
        type=float,
        default=0.5,
        help="Tempering exponent for balanced class weights (0.5 = sqrt)",
    )
    parser.add_argument(
        "--no-batchnorm",
        action="store_true",
        help="Disable BatchNormalization (use Dropout + L2 only)",
    )
    parser.add_argument(
        "--use-focal-loss",
        action="store_true",
        help="Use SparseCategoricalFocalLoss instead of cross-entropy",
    )
    parser.add_argument(
        "--focal-gamma",
        type=float,
        default=2.0,
        help="Focusing parameter gamma when --use-focal-loss is enabled",
    )
    parser.add_argument(
        "--monitor",
        choices=["val_loss", "val_macro_f1"],
        default="val_loss",
        help="Metric monitored by ModelCheckpoint and EarlyStopping",
    )
    parser.add_argument("--patience", type=int, default=6, help="EarlyStopping patience")
    parser.add_argument("--seed", type=int, default=SEED, help="Global reproducibility seed")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    set_global_seeds(args.seed)

    saved_dir = PROJECT_ROOT / "saved_models"
    reports_dir = PROJECT_ROOT / "reports"
    saved_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    v2_model_path = saved_dir / "best_ann_v2.keras"
    v2_prep_path = saved_dir / "preprocessor_v2.pkl"
    v2_scaler_path = saved_dir / "scaler_v2.pkl"
    v2_feat_path = saved_dir / "feature_columns_v2.pkl"
    v2_metrics_path = reports_dir / "metrics_v2.json"

    print("=" * 80)
    print("MEMBER 2 TABULAR ANN v2 RETRAINING (SELECTIVE STANDARDSCALER)")
    print("=" * 80)
    print(f"CSV Path       : {args.csv_path}")
    print(f"Sample Size    : {args.sample_size:,} (seed={args.seed})")
    print(f"Loss           : {'FocalLoss(gamma=' + str(args.focal_gamma) + ')' if args.use_focal_loss else 'SparseCategoricalCrossentropy'}")
    print(f"BatchNorm      : {not args.no_batchnorm}")
    print(f"Monitor Metric : {args.monitor}")
    print(f"Output Model   : {v2_model_path}")
    print(f"Output Prep    : {v2_prep_path}")
    print("(Existing v1 best_ann.keras / preprocessor.pkl will NOT be modified.)\n")

    # 1. Two-pass stratified sampling & identical feature engineering + split
    print("[1/5] Loading stratified sample and engineering features...")
    sampled_df, dataset_stats = load_stratified_sample_two_pass(
        csv_path=args.csv_path,
        sample_size=args.sample_size,
        chunksize=args.chunksize,
        seed=args.seed,
    )
    y = sampled_df[TARGET_COL].to_numpy(dtype=np.int64)
    X_eng = engineer_and_clean_features(sampled_df)

    X_train_df, X_val_df, X_test_df, y_train, y_val, y_test = (
        stratified_train_val_test_split(X_eng, y, seed=args.seed)
    )

    # 2. Selective scaling: StandardScaler on 8 numeric columns ONLY; passthrough on 151 one-hot cols
    print("[2/5] Fitting ColumnTransformer (StandardScaler on numeric cols ONLY)...")
    X_train, preprocessor_v2 = fit_selective_preprocessor(
        X_train_df, top_k=args.top_k, scale_binary_numeric=True
    )
    X_val = transform_with_preprocessor(X_val_df, preprocessor_v2)
    X_test = transform_with_preprocessor(X_test_df, preprocessor_v2)

    assert X_train.shape[1] == 159, f"Expected 159 features, got {X_train.shape[1]}"
    assert set(preprocessor_v2["numeric_cols"]) == set(EXPECTED_NUMERIC_COLS), (
        f"Unexpected numeric columns: {preprocessor_v2['numeric_cols']}"
    )

    # Verify one-hot dummy columns are strictly {0.0, 1.0}
    n_num = len(preprocessor_v2["numeric_cols"])
    dummy_vals = X_train[:, n_num:]
    assert np.all((dummy_vals == 0.0) | (dummy_vals == 1.0)), (
        "One-hot dummy columns must remain unscaled {0, 1}!"
    )
    assert not np.isnan(X_train).any() and not np.isinf(X_train).any(), "NaN/Inf in X_train"
    assert not np.isnan(X_val).any() and not np.isinf(X_val).any(), "NaN/Inf in X_val"
    assert not np.isnan(X_test).any() and not np.isinf(X_test).any(), "NaN/Inf in X_test"

    print(f"  [OK] Shapes: X_train={X_train.shape}, X_val={X_val.shape}, X_test={X_test.shape}")
    print(f"  [OK] Scaled numeric cols ({n_num}): {preprocessor_v2['numeric_cols']}")
    print(
        f"  [OK] Passthrough one-hot cols ({X_train.shape[1] - n_num}): "
        f"min={float(dummy_vals.min()):.1f}, max={float(dummy_vals.max()):.1f} (strict {{0, 1}})"
    )

    # Save v2 preprocessing artifacts
    joblib.dump(preprocessor_v2["scaler"], v2_scaler_path)
    joblib.dump(preprocessor_v2["feature_columns"], v2_feat_path)
    joblib.dump(preprocessor_v2, v2_prep_path)

    # 3. Class weights & model build
    class_weights, raw_balanced_weights = compute_tempered_class_weights(
        y_train, power=args.weight_power
    )
    print(f"  [OK] Tempered class weights (power={args.weight_power}): "
          f"{ {k: round(v, 4) for k, v in class_weights.items()} }")

    focal_alpha = None
    fit_class_weight = class_weights
    if args.use_focal_loss:
        # Normalize tempered weights into focal alpha and avoid double-weighting via class_weight
        w_arr = np.array([class_weights[i] for i in range(len(CLASS_NAMES))], dtype=float)
        focal_alpha = (w_arr / np.mean(w_arr)).tolist()
        fit_class_weight = None
        print(f"  [OK] Focal loss alpha (normalized): {[round(a, 4) for a in focal_alpha]}")

    print("[3/5] Building and training Tabular ANN v2...")
    model = build_ann_v2(
        input_dim=X_train.shape[1],
        num_classes=len(CLASS_NAMES),
        l2_strength=args.l2,
        use_batchnorm=not args.no_batchnorm,
        use_focal_loss=args.use_focal_loss,
        focal_gamma=args.focal_gamma,
        focal_alpha=focal_alpha,
        learning_rate=args.lr,
    )
    model.summary()

    monitor_mode = "min" if args.monitor == "val_loss" else "max"
    callbacks: List[Callback] = [
        ValMacroF1Callback(X_val, y_val),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-5,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=str(v2_model_path),
            monitor=args.monitor,
            mode=monitor_mode,
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor=args.monitor,
            mode=monitor_mode,
            patience=args.patience,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        class_weight=fit_class_weight,
        callbacks=callbacks,
        verbose=2,
    )

    # Reload best checkpoint from disk to verify serialization
    best_v2_model = tf.keras.models.load_model(v2_model_path)

    # 4. Evaluate on validation & untouched test set
    print("\n[4/5] Evaluating best_ann_v2.keras on Validation and untouched Test sets...")
    val_metrics, _, _ = evaluate_split(best_v2_model, X_val, y_val)
    test_metrics, _, _ = evaluate_split(best_v2_model, X_test, y_test)

    v1_metrics_path = reports_dir / "metrics.json"
    v1_test_summary = None
    if v1_metrics_path.exists():
        v1_json = json.loads(v1_metrics_path.read_text(encoding="utf-8"))
        v1_test_summary = v1_json.get("test_metrics")
        v1_recalls = {
            c: v1_json.get("test_classification_report_dict", {}).get(c, {}).get("recall")
            for c in CLASS_NAMES
        }
        print("\n--- Test Set Comparison (22,500 untouched rows) ---")
        print(
            f"  v1 | Loss={v1_test_summary['loss']:.4f} | Acc={v1_test_summary['accuracy']*100:.2f}% | "
            f"Macro-F1={v1_test_summary['macro_f1']:.4f} | Weighted-F1={v1_test_summary['weighted_f1']:.4f}"
        )
        print(
            "     | Recalls: "
            + ", ".join(f"{c}={v1_recalls[c]*100:.2f}%" for c in CLASS_NAMES if v1_recalls[c] is not None)
        )
    else:
        print("\n--- Test Set Metrics (v2, 22,500 untouched rows) ---")

    print(
        f"  v2 | Loss={test_metrics['loss']:.4f} | Acc={test_metrics['accuracy']*100:.2f}% | "
        f"Macro-F1={test_metrics['macro_f1']:.4f} | Weighted-F1={test_metrics['weighted_f1']:.4f}"
    )
    print(
        "     | Recalls: "
        + ", ".join(f"{c}={test_metrics['per_class_recall'][c]*100:.2f}%" for c in CLASS_NAMES)
    )
    print("\n--- v2 Test Classification Report ---")
    print(test_metrics["classification_report_text"])

    # 5. Side-by-side sensitivity comparison (v1 vs v2)
    print("[5/5] Running side-by-side sensitivity comparison...")
    sensitivity_results = run_side_by_side_sensitivity_tests(
        v1_model_path=saved_dir / "best_ann.keras",
        v1_prep_path=saved_dir / "preprocessor.pkl",
        v2_model_path=v2_model_path,
        v2_prep_path=v2_prep_path,
    )

    metrics_payload: Dict[str, Any] = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "seed": args.seed,
        "config": {
            "sample_size": args.sample_size,
            "top_k": args.top_k,
            "epochs_max": args.epochs,
            "epochs_run": len(history.history.get("loss", [])),
            "batch_size": args.batch_size,
            "lr": args.lr,
            "l2": args.l2,
            "weight_power": args.weight_power,
            "batchnorm": not args.no_batchnorm,
            "use_focal_loss": args.use_focal_loss,
            "focal_gamma": args.focal_gamma if args.use_focal_loss else None,
            "focal_alpha": focal_alpha,
            "monitor": args.monitor,
        },
        "dataset_stats": dataset_stats,
        "feature_summary": {
            "encoded_feature_count": len(preprocessor_v2["feature_columns"]),
            "scaled_numeric_cols": preprocessor_v2["scaled_cols"],
            "passthrough_onehot_count": len(preprocessor_v2["passthrough_cols"]),
        },
        "raw_balanced_weights": raw_balanced_weights,
        "tempered_class_weights": class_weights,
        "val_metrics": val_metrics,
        "test_metrics": {
            "loss": test_metrics["loss"],
            "accuracy": test_metrics["accuracy"],
            "macro_f1": test_metrics["macro_f1"],
            "weighted_f1": test_metrics["weighted_f1"],
            "per_class_recall": test_metrics["per_class_recall"],
        },
        "test_classification_report_text": test_metrics["classification_report_text"],
        "test_classification_report_dict": test_metrics["classification_report_dict"],
        "test_confusion_matrix_raw": test_metrics["confusion_matrix_raw"],
        "test_confusion_matrix_pct": test_metrics["confusion_matrix_pct"],
        "v1_test_metrics_ref": v1_test_summary,
        "sensitivity_comparison": sensitivity_results,
    }
    v2_metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print(f"\n[DONE] Saved v2 artifacts without modifying v1:")
    print(f"  - {v2_model_path}")
    print(f"  - {v2_prep_path}")
    print(f"  - {v2_scaler_path}")
    print(f"  - {v2_feat_path}")
    print(f"  - {v2_metrics_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
