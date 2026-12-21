# Member 2: Tabular ANN Accident Severity Predictor

**AIC 380 Deep Learning Capstone — *Automated Traffic Violation & Accident Severity Predictor***

This module implements a reproducible, strictly leakage-free tabular deep learning pipeline that predicts 4-class ordinal accident severity (`0: No Accident`, `1: Property Damage`, `2: Personal Injury`, `3: Fatal`) from Montgomery County, MD traffic stop records (`Traffic_Violations.csv`).

---

## Repository Structure

```text
member2_severity_predictor/
├── data/
│   └── Traffic_Violations.csv          # Montgomery County Open Data (537.75 MB, 1,315,032 rows)
├── notebooks/
│   └── 01_eda_and_training.ipynb       # Fully executed end-to-end EDA, training & evaluation notebook
├── plots/
│   ├── eda_class_distribution.png      # 300 DPI full vs. 150k stratified class distribution
│   ├── learning_curves.png             # 300 DPI 2x2 Baseline vs. Improved ANN learning curves
│   └── confusion_matrix.png            # 300 DPI raw counts & row-normalized recall % on Test Set
├── reports/
│   ├── metrics.json                    # Structured JSON metrics from the executed run
│   └── results_summary.md              # Detailed report, tables, & Fatal-class scarcity analysis
├── saved_models/
│   ├── best_ann.keras                  # Saved Improved Regularized ANN (Keras 3 format)
│   ├── preprocessor.pkl                # Complete inference preprocessor dictionary
│   ├── scaler.pkl                      # Fitted StandardScaler (train-only)
│   └── feature_columns.pkl             # Ordered 159 encoded feature column names
├── src/
│   ├── download_data.py                # Streaming HTTP downloader & CSV validator
│   ├── preprocessing.py                # Two-pass stratified sampler & leakage-free pipeline
│   ├── inference.py                    # Member 3 single-row prediction helper
│   └── verify_project.py               # End-to-end automated verification suite
└── README.md
```

---

## Key Results Summary

### Validation Comparison (Identical 70/15/15 Splits & Sqrt-Tempered Class Weights)

| Model | Regularization / Callbacks | Best Val Epoch | Val Loss | Val Accuracy | Val Macro F1 | Val Weighted F1 |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: |
| **Model 1: Baseline ANN** | None (25 epochs) | 9 (not restored) | 0.4633 | 0.8831 | 0.3916 | 0.8945 |
| **Model 2: Improved ANN** | L2(`1e-4`), Dropout(`0.20/0.15/0.10`), ReduceLROnPlateau, EarlyStopping | **32 (restored)** | **0.3558** | **0.9048** | 0.3743 | **0.9036** |

### Untouched Test Set Performance (Model 2 — Improved Regularized ANN)

- **Test Loss:** `0.3570` | **Test Accuracy:** `90.70%` | **Test Macro F1:** `0.4033` | **Test Weighted F1:** `0.9067`

```text
                 precision    recall  f1-score   support

    No Accident     0.9526    0.9534    0.9530     21045
Property Damage     0.2602    0.2116    0.2334      1054
Personal Injury     0.2059    0.3028    0.2451       393
          Fatal     0.3333    0.1250    0.1818         8

       accuracy                         0.9070     22500
      macro avg     0.4380    0.3982    0.4033     22500
   weighted avg     0.9069    0.9070    0.9067     22500
```

> **Note on `Fatal` Class Scarcity (~0.028%–0.034% prevalence):** Out of 1,315,032 traffic stops in Montgomery County, only 450 (`0.0342%`) are fatal (52 in the 150k stratified sample: 37 train / 7 val / 8 test). Square-root tempering (`weight ** 0.5`, scaling the `Fatal` weight from `709.46` down to `26.64`) prevents gradient instability while enabling detection of minority injury and fatal crashes. See [`reports/results_summary.md`](reports/results_summary.md) for full analysis.

---

## Reproducing & Verifying Locally (Windows PowerShell)

```powershell
# 1. Activate the Python 3.12 virtual environment
.\venv\Scripts\Activate.ps1

# 2. Download / validate dataset (skipped automatically if >500 MB already exists)
python src/download_data.py

# 3. Re-execute the full training & evaluation notebook in-place
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=member2-venv notebooks/01_eda_and_training.ipynb

# 4. Run automated verification
python src/verify_project.py
```

---

## Copy-Paste Integration Code for Member 3

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(r"C:\Users\ahmad\Desktop\member2_severity_predictor")))
from src.inference import predict_accident_severity

traffic_stop = {
    "Date Of Stop": "07/20/2024",
    "Time Of Stop": "21:15:00",
    "SubAgency": "3rd District, Silver Spring",
    "Belts": "No",
    "Alcohol": "No",
    "Work Zone": "No",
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
}

result = predict_accident_severity(traffic_stop)
print(result)
# {
#   'predicted_class_id': ...,
#   'predicted_label': '...',
#   'class_probabilities': {
#       'No Accident': ...,
#       'Property Damage': ...,
#       'Personal Injury': ...,
#       'Fatal': ...
#   }
# }
```
