"""Automated end-to-end verification for Member 2: Accident Severity Predictor.

Checks:
1. All required deliverables in notebooks/, saved_models/, plots/, src/, reports/, and root exist and are > 0 bytes.
2. `best_ann.keras`, `preprocessor.pkl`, `scaler.pkl`, and `feature_columns.pkl` reload cleanly and match shapes.
3. `predict_accident_severity()` runs on 3 realistic sample traffic stops and returns valid probabilities summing to 1.0.
4. Prints a comprehensive summary of saved metrics, file sizes, and verification status.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference import predict_accident_severity  # noqa: E402

REQUIRED_FILES = [
    "notebooks/01_eda_and_training.ipynb",
    "saved_models/best_ann.keras",
    "saved_models/scaler.pkl",
    "saved_models/feature_columns.pkl",
    "saved_models/preprocessor.pkl",
    "plots/eda_class_distribution.png",
    "plots/learning_curves.png",
    "plots/confusion_matrix.png",
    "src/download_data.py",
    "src/preprocessing.py",
    "src/inference.py",
    "src/verify_project.py",
    "reports/results_summary.md",
    "README.md",
]

REQUIRED_PREPROCESSOR_KEYS = [
    "numeric_cols",
    "numeric_medians",
    "categorical_cols",
    "top_k_categories",
    "feature_columns",
    "scaler",
    "class_names",
]


def verify_files() -> None:
    print("=" * 72)
    print("1. FILE EXISTENCE & SIZE CHECK")
    print("=" * 72)
    missing_or_empty = []
    for rel_path in REQUIRED_FILES:
        full_path = PROJECT_ROOT / rel_path
        if not full_path.exists():
            print(f"  [FAIL] Missing: {rel_path}")
            missing_or_empty.append(rel_path)
        else:
            size = full_path.stat().st_size
            if size <= 0:
                print(f"  [FAIL] Empty (0 bytes): {rel_path}")
                missing_or_empty.append(rel_path)
            else:
                print(f"  [OK]   {rel_path:<42} ({size:>10,} bytes)")

    if missing_or_empty:
        raise AssertionError(f"Missing or empty required files: {missing_or_empty}")


def verify_model_and_preprocessor() -> None:
    print("\n" + "=" * 72)
    print("2. MODEL & PREPROCESSOR RELOAD CHECK")
    print("=" * 72)
    models_dir = PROJECT_ROOT / "saved_models"
    model = tf.keras.models.load_model(models_dir / "best_ann.keras")
    preprocessor = joblib.load(models_dir / "preprocessor.pkl")
    scaler = joblib.load(models_dir / "scaler.pkl")
    feature_columns = joblib.load(models_dir / "feature_columns.pkl")

    missing_keys = [k for k in REQUIRED_PREPROCESSOR_KEYS if k not in preprocessor]
    if missing_keys:
        raise AssertionError(f"preprocessor.pkl missing keys: {missing_keys}")

    if preprocessor["feature_columns"] != feature_columns:
        raise AssertionError("Mismatch between preprocessor['feature_columns'] and feature_columns.pkl")

    expected_dim = len(feature_columns)
    model_input_dim = int(model.input_shape[-1])
    scaler_dim = int(scaler.n_features_in_)

    assert model_input_dim == expected_dim, (
        f"Model input dim ({model_input_dim}) != feature_columns ({expected_dim})"
    )
    assert scaler_dim == expected_dim, (
        f"Scaler feature dim ({scaler_dim}) != feature_columns ({expected_dim})"
    )
    assert int(model.output_shape[-1]) == 4, (
        f"Expected 4 output classes, got {model.output_shape[-1]}"
    )

    print(f"  [OK] Keras model loaded: input_dim={model_input_dim}, output_classes=4")
    print(f"  [OK] preprocessor.pkl keys verified: {REQUIRED_PREPROCESSOR_KEYS}")
    print(
        f"  [OK] Numeric features: {len(preprocessor['numeric_cols'])}, "
        f"Categorical features: {len(preprocessor['categorical_cols'])}, "
        f"Encoded total: {expected_dim}"
    )


def verify_inference() -> None:
    print("\n" + "=" * 72)
    print("3. SAMPLE INFERENCE VERIFICATION (3 REALISTIC TRAFFIC STOPS)")
    print("=" * 72)

    samples = [
        (
            "Case 1: Routine Daytime Warning (Sedan, No Alcohol, No Belt Flag)",
            {
                "Date Of Stop": "05/14/2024",
                "Time Of Stop": "10:30:00",
                "SubAgency": "2nd District, Bethesda",
                "Belts": "No",
                "Alcohol": "No",
                "Work Zone": "No",
                "Commercial License": "No",
                "HAZMAT": "No",
                "Commercial Vehicle": "No",
                "State": "MD",
                "VehicleType": "02 - Automobile",
                "Year": 2021,
                "Make": "TOYOTA",
                "Color": "SILVER",
                "Violation Type": "Warning",
                "Article": "Transportation Article",
                "Race": "WHITE",
                "Gender": "F",
                "Driver State": "MD",
                "DL State": "MD",
                "Arrest Type": "A - Marked Patrol",
                "Latitude": 38.9847,
                "Longitude": -77.0947,
            },
        ),
        (
            "Case 2: Late-Night Alcohol + Seatbelt Violation Citation",
            {
                "Date Of Stop": "11/16/2024",
                "Time Of Stop": "01:45:00",
                "SubAgency": "4th District, Wheaton",
                "Belts": "Yes",
                "Alcohol": "Yes",
                "Work Zone": "No",
                "Commercial License": "No",
                "HAZMAT": "No",
                "Commercial Vehicle": "No",
                "State": "MD",
                "VehicleType": "02 - Automobile",
                "Year": 2012,
                "Make": "HONDA",
                "Color": "BLACK",
                "Violation Type": "Citation",
                "Article": "Transportation Article",
                "Race": "HISPANIC",
                "Gender": "M",
                "Driver State": "MD",
                "DL State": "MD",
                "Arrest Type": "A - Marked Patrol",
                "Latitude": 39.0398,
                "Longitude": -77.0553,
            },
        ),
        (
            "Case 3: Evening Motorcycle Red-Light Citation",
            {
                "Date Of Stop": "07/20/2024",
                "Time Of Stop": "21:15:00",
                "SubAgency": "3rd District, Silver Spring",
                "Belts": "No",
                "Alcohol": "No",
                "Work Zone": "No",
                "Commercial License": "No",
                "HAZMAT": "No",
                "Commercial Vehicle": "No",
                "State": "MD",
                "VehicleType": "01 - Motorcycle",
                "Year": 2018,
                "Make": "SUZUKI",
                "Color": "RED",
                "Violation Type": "Citation",
                "Article": "Transportation Article",
                "Race": "BLACK",
                "Gender": "M",
                "Driver State": "MD",
                "DL State": "MD",
                "Arrest Type": "A - Marked Patrol",
                "Latitude": 38.9907,
                "Longitude": -77.0261,
            },
        ),
    ]

    for title, payload in samples:
        result = predict_accident_severity(payload)
        probs = result["class_probabilities"]
        prob_vals = list(probs.values())
        prob_sum = float(np.sum(prob_vals))

        assert 0 <= result["predicted_class_id"] <= 3, "Invalid predicted_class_id"
        assert all(0.0 <= p <= 1.0 and np.isfinite(p) for p in prob_vals), (
            f"Invalid probabilities: {probs}"
        )
        assert abs(prob_sum - 1.0) < 1e-5, f"Probabilities do not sum to 1.0: {prob_sum}"

        print(f"\n  {title}")
        print(
            f"    -> Predicted: [{result['predicted_class_id']}] {result['predicted_label']} "
            f"(prob sum = {prob_sum:.6f})"
        )
        for cls_name, p in probs.items():
            print(f"       {cls_name:<18}: {p * 100:6.2f}%")


def print_metrics_summary() -> None:
    metrics_path = PROJECT_ROOT / "reports" / "metrics.json"
    print("\n" + "=" * 72)
    print("4. MODEL PERFORMANCE METRICS SUMMARY")
    print("=" * 72)
    if not metrics_path.exists():
        print("  [WARN] reports/metrics.json not found.")
        return

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    val = metrics.get("validation_comparison", {})
    for model_name, vals in val.items():
        print(
            f"  [VAL]  {model_name:<24} | Loss: {vals['loss']:.4f} | "
            f"Acc: {vals['accuracy']:.4f} | Macro F1: {vals['macro_f1']:.4f} | "
            f"Weighted F1: {vals['weighted_f1']:.4f}"
        )
    test = metrics.get("test_metrics", {})
    if test:
        print(
            f"  [TEST] {'Best Improved ANN':<24} | Loss: {test['loss']:.4f} | "
            f"Acc: {test['accuracy']:.4f} | Macro F1: {test['macro_f1']:.4f} | "
            f"Weighted F1: {test['weighted_f1']:.4f}"
        )


def main() -> int:
    verify_files()
    verify_model_and_preprocessor()
    verify_inference()
    print_metrics_summary()
    print("\n" + "=" * 72)
    print("ALL AUTOMATED VERIFICATION CHECKS PASSED SUCCESSFULLY!")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
