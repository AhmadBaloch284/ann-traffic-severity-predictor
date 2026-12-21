# Member 2 Results Summary — Tabular ANN Accident Severity Predictor

**Course / Project:** AIC 380 Deep Learning Capstone — *Automated Traffic Violation & Accident Severity Predictor*  
**Module Owner:** Member 2 (Tabular ANN Accident Severity Predictor)  
**Dataset:** Montgomery County, MD Traffic Violations (`data/Traffic_Violations.csv`, 537.75 MB, 1,315,032 rows, 43 columns)  
**Reproducibility Seed:** `42` (`PYTHONHASHSEED`, `random`, `numpy`, `tf.keras.utils.set_random_seed(42)`)

---

## 1. Methodology & Anti-Leakage Engineering

### 1.1 Memory-Safe Two-Pass Stratified Sampling
To run reliably within 16 GB RAM without loading the entire 1.315M-row CSV at once:
- **Pass 1 (`chunksize=100_000`):** Streamed only the 4 target source columns (`Accident`, `Property Damage`, `Personal Injury`, `Fatal`) to build the ordinal 4-class target `Accident_Severity` (`0 = No Accident`, `1 = Property Damage`, `2 = Personal Injury`, `3 = Fatal`, with highest severity taking precedence).
- **Pass 2 (`chunksize=100_000`):** Extracted an exact, reproducible **150,000-row stratified sample** preserving true class proportions across all 4 classes.

| Class ID | Severity Label | Full Dataset Count | Full Dataset (%) | 150k Sample Count | 150k Sample (%) | Train (70%) | Val (15%) | Test (15%) |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | No Accident | 1,230,013 | 93.5348% | 140,302 | 93.5347% | 98,211 | 21,046 | 21,045 |
| `1` | Property Damage | 61,581 | 4.6829% | 7,024 | 4.6827% | 4,917 | 1,053 | 1,054 |
| `2` | Personal Injury | 22,988 | 1.7481% | 2,622 | 1.7480% | 1,835 | 394 | 393 |
| `3` | Fatal | 450 | 0.0342% | 52 | 0.0347% | 37 | 7 | 8 |
| **Total** | **All Stops** | **1,315,032** | **100.0000%** | **150,000** | **100.0000%** | **105,000** | **22,500** | **22,500** |

### 1.2 Feature Engineering & Strict Leakage Prevention
- **Temporal features engineered:** `Month`, `DayOfWeek`, `IsWeekend` (from `Date Of Stop`); `Hour`, `IsNight` (from `Time Of Stop`), followed by dropping raw `Date Of Stop` and `Time Of Stop`.
- **Target & leaky columns removed prior to splitting:**
  - Target source columns (4): `Accident`, `Property Damage`, `Personal Injury`, `Fatal`
  - Post-stop / leaky columns (8): `Contributed To Accident`, `Search Conducted`, `Search Disposition`, `Search Outcome`, `Search Reason`, `Search Reason For Stop`, `Search Type`, `Search Arrest Reason`
  - ID / redundant columns (3): `SeqID`, `Geolocation`, `Agency`
  - High-cardinality text / statute columns (5): `Description`, `Location`, `Model`, `Driver City`, `Charge`
- **Leakage-free split & train-only fitting:** Performed stratified **70% / 15% / 15%** splitting before fitting any preprocessing statistics. On `X_train` strictly:
  - Cleaned domain sentinels (`Year < 1950` or `Year > 2026` → `NaN`; `Latitude == 0.0` or `Longitude == 0.0` → `NaN`).
  - Fitted numeric median imputation across 8 numeric features (`Latitude`, `Longitude`, `Year`, `Month`, `DayOfWeek`, `IsWeekend`, `Hour`, `IsNight`).
  - Retained Top-15 most frequent categories per categorical feature (18 categorical columns) seen in `X_train`, mapping rare/unseen categories to `"Other"`.
  - One-hot encoded and aligned Validation/Test to the exact **159** training feature columns (`fill_value=0.0`), then fitted `StandardScaler` on `X_train` and cast all matrices to `float32`.

### 1.3 Class Imbalance Handling (Square-Root Tempered Weights)
Balanced weights computed on `y_train` via `sklearn.utils.class_weight.compute_class_weight('balanced', ...)` were tempered by `weight ** 0.5` to strongly boost minority severity classes without destabilizing gradients from the ultra-rare `Fatal` class:

| Class ID | Label | Train Count | Raw Balanced Weight | Sqrt-Tempered Weight (`w ** 0.5`) |
| :---: | :--- | ---: | ---: | ---: |
| `0` | No Accident | 98,211 | 0.2673 | 0.5170 |
| `1` | Property Damage | 4,917 | 5.3386 | 2.3105 |
| `2` | Personal Injury | 1,835 | 14.3052 | 3.7822 |
| `3` | Fatal | 37 | 709.4595 | 26.6357 |

---

## 2. Controlled Experiment Results (Validation Comparison)

Both models were trained on identical preprocessed splits (`input_dim = 159`), identical `Adam(lr=1e-3)`, `sparse_categorical_crossentropy`, `batch_size=256`, and identical square-root tempered class weights:

- **Model 1 — Baseline ANN:** `256 -> 128 -> 64 -> 4 (softmax)`, 25 epochs, no regularization, no early stopping.
- **Model 2 — Improved Regularized ANN:** `256 (L2=1e-4) -> Dropout(0.20) -> 128 (L2=1e-4) -> Dropout(0.15) -> 64 (L2=1e-4) -> Dropout(0.10) -> 4 (softmax)`, up to 35 epochs with `ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-5)` and `EarlyStopping(patience=6, restore_best_weights=True)`.

| Model | Epochs Run | Best Val Epoch | Val Loss | Val Accuracy | Val Macro F1 | Val Weighted F1 |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| **Model 1: Baseline ANN** | 25 | 9 (not restored) | 0.4633 | 0.8831 | 0.3916 | 0.8945 |
| **Model 2: Improved Regularized ANN** | 35 | **32 (restored)** | **0.3558** | **0.9048** | 0.3743 | **0.9036** |

### Key Generalization Findings (See `plots/learning_curves.png`)
- **Baseline Overfitting:** Without regularization or early stopping, Model 1's training loss fell steeply to `0.1208`, while validation loss bottomed out at Epoch 9 (`0.3325`) and degraded sharply to `0.4633` by Epoch 25, dragging validation accuracy down to `88.31%`.
- **Regularization & Scheduling Impact:** Model 2 reduced validation loss by **23.2%** (`0.4633 → 0.3558`), improved validation accuracy by **+2.17 percentage points** (`88.31% → 90.48%`), and improved validation weighted F1 (`0.8945 → 0.9036`), while maintaining tight train–validation convergence (`train_loss = 0.3221` vs. `val_loss = 0.3558`). Model 2 was selected as the final model.

---

## 3. Untouched Test Set Evaluation (Selected Model: Improved Regularized ANN)

Evaluated **once** on the untouched 22,500-row Test Set:
- **Test Loss:** `0.3570`
- **Test Accuracy:** `0.9070` (90.70%)
- **Test Macro F1:** `0.4033`
- **Test Weighted F1:** `0.9067`

### Full Classification Report (4 Decimal Places)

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

### Confusion Matrix Summary (See `plots/confusion_matrix.png`)

| True \ Predicted | No Accident | Property Damage | Personal Injury | Fatal | Row Recall (%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **No Accident** (21,045) | 20,064 | 595 | 385 | 1 | 95.34% |
| **Property Damage** (1,054) | 757 | 223 | 74 | 0 | 21.16% |
| **Personal Injury** (393) | 234 | 39 | 119 | 1 | 30.28% |
| **Fatal** (8) | 7 | 0 | 0 | 1 | 12.50% |

---

## 4. Discussion of `Fatal` Class Scarcity (~0.028%–0.034% Prevalence)

Fatal traffic stops represent an extraordinarily rare tail event—historically ~0.028% in earlier Montgomery County portal snapshots and **0.0342%** (`450 / 1,315,032` rows) in the current downloaded snapshot. Under a memory-safe 150,000-row stratified sample, this yields only **52 total `Fatal` records** (**37 Train / 7 Val / 8 Test**):

1. **Statistical Variance & Support Sensitivity:** With only 8 `Fatal` samples in the test set, a single correct or missed prediction swings `Fatal` recall by `12.5 percentage points`. Notably, despite extreme scarcity and strict removal of post-stop leaky columns, the regularized model still correctly identified **1 of 8** untouched `Fatal` cases (`12.50%` recall) while generating only **2 false-positive `Fatal` alerts** across 22,492 non-fatal stops (`33.33%` precision).
2. **Why Tempering Was Essential:** Using untempered balanced weights (`709.46x` for `Fatal` vs. `0.27x` for `No Accident`) causes huge per-batch loss spikes whenever a mini-batch contains a `Fatal` example, degrading calibration across all classes. Square-root tempering (`26.64x`) preserved smooth convergence while allowing the network to detect minority `Property Damage` (`21.16%` recall), `Personal Injury` (`30.28%` recall), and `Fatal` (`12.50%` recall) stops.
3. **Practical Deployment Guidance for Member 3:** In downstream alert systems, consumers should inspect the continuous `class_probabilities` vector (e.g., triggering human review when `P(Personal Injury) + P(Fatal)` exceeds an operational risk threshold) rather than relying solely on hard `argmax` labels.

---

## 5. Integration Guide for Member 3

All required artifacts are stored in `saved_models/`:
- `saved_models/best_ann.keras`
- `saved_models/preprocessor.pkl` (stores `numeric_cols`, `numeric_medians`, `categorical_cols`, `top_k_categories`, `feature_columns`, `scaler`, `class_names`)
- `saved_models/scaler.pkl`
- `saved_models/feature_columns.pkl`

### Copy-Paste Integration Snippet

```python
import sys
from pathlib import Path

# Point to Member 2's repository root
sys.path.insert(0, str(Path(r"C:\Users\ahmad\Desktop\member2_severity_predictor")))

from src.inference import predict_accident_severity

raw_stop = {
    "Date Of Stop": "11/16/2024",
    "Time Of Stop": "01:45:00",
    "SubAgency": "4th District, Wheaton",
    "Belts": "Yes",
    "Alcohol": "Yes",
    "Work Zone": "No",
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
}

prediction = predict_accident_severity(raw_stop)
print(prediction["predicted_class_id"])   # 0, 1, 2, or 3
print(prediction["predicted_label"])      # e.g., "Personal Injury"
print(prediction["class_probabilities"])  # {'No Accident': ..., 'Property Damage': ..., ...}
```
