"""Standalone inference module for Member 3 end-to-end integration.

Loads `saved_models/best_ann.keras` and `saved_models/preprocessor.pkl` and exposes
`predict_accident_severity(raw_input_dict)` for single-row traffic stop prediction.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import tensorflow as tf

try:
    from src.preprocessing import transform_raw_record
except ImportError:
    from preprocessing import transform_raw_record

_MODEL_CACHE: Dict[str, Any] = {}
_PREPROCESSOR_CACHE: Dict[str, Dict[str, Any]] = {}


def _default_saved_models_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "saved_models"


def load_artifacts(
    saved_models_dir: Optional[str | Path] = None,
    force_reload: bool = False,
):
    """Load and cache the trained Keras model and fitted preprocessor dictionary."""
    models_dir = (
        Path(saved_models_dir)
        if saved_models_dir is not None
        else _default_saved_models_dir()
    )
    key = str(models_dir.resolve())

    if force_reload or key not in _MODEL_CACHE:
        model_path = models_dir / "best_ann.keras"
        if not model_path.exists():
            raise FileNotFoundError(f"Saved model not found: {model_path}")
        _MODEL_CACHE[key] = tf.keras.models.load_model(model_path)

    if force_reload or key not in _PREPROCESSOR_CACHE:
        prep_path = models_dir / "preprocessor.pkl"
        if not prep_path.exists():
            raise FileNotFoundError(f"Saved preprocessor not found: {prep_path}")
        _PREPROCESSOR_CACHE[key] = joblib.load(prep_path)

    return _MODEL_CACHE[key], _PREPROCESSOR_CACHE[key]


def predict_accident_severity(
    raw_input_dict: Dict[str, Any],
    saved_models_dir: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Predict accident severity class and probabilities for a single traffic stop.

    Args:
        raw_input_dict: Raw traffic stop fields (e.g. Date Of Stop, Time Of Stop,
            SubAgency, Belts, Alcohol, Year, VehicleType, Make, Color, Violation Type,
            Article, Race, Gender, Latitude, Longitude, etc.). Missing fields are
            handled cleanly via train-fitted medians and 'Missing'/'Other' encoding.
        saved_models_dir: Optional path to `saved_models/`. Defaults to the repo's
            `saved_models/` folder.

    Returns:
        Dictionary with keys:
            - predicted_class_id (int): 0, 1, 2, or 3
            - predicted_label (str): Human-readable severity label
            - class_probabilities (dict[str, float]): Probability for each class
    """
    model, preprocessor = load_artifacts(saved_models_dir=saved_models_dir)
    X_row = transform_raw_record(raw_input_dict, preprocessor)

    probs = model.predict(X_row, verbose=0)[0].astype(float)
    # Normalize minor float32 rounding error if any
    prob_sum = float(np.sum(probs))
    if prob_sum > 0:
        probs = probs / prob_sum

    class_names = preprocessor["class_names"]
    predicted_class_id = int(np.argmax(probs))
    predicted_label = str(class_names[predicted_class_id])
    class_probabilities = {
        str(class_names[i]): float(probs[i]) for i in range(len(class_names))
    }

    return {
        "predicted_class_id": predicted_class_id,
        "predicted_label": predicted_label,
        "class_probabilities": class_probabilities,
    }


if __name__ == "__main__":
    sample_stop = {
        "Date Of Stop": "11/14/2023",
        "Time Of Stop": "22:45:00",
        "SubAgency": "4th District, Wheaton",
        "Belts": "Yes",
        "Alcohol": "Yes",
        "Work Zone": "No",
        "State": "MD",
        "VehicleType": "02 - Automobile",
        "Year": 2016,
        "Make": "HONDA",
        "Color": "BLACK",
        "Violation Type": "Citation",
        "Article": "Transportation Article",
        "Race": "WHITE",
        "Gender": "M",
        "Driver State": "MD",
        "DL State": "MD",
        "Arrest Type": "A - Marked Patrol",
        "Latitude": 39.04,
        "Longitude": -77.05,
    }
    print(predict_accident_severity(sample_stop))
