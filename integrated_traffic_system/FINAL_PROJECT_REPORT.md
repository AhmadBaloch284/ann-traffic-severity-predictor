# AIC 380 Deep Learning Capstone — Final Project Report

## Automated Traffic Violation & Accident Severity Predictor
**An End-to-End Multimodal Deep Learning System Combining Computer Vision (ResNet-18) and Regularized Tabular Neural Networks**

---

## 1. Problem Statement

Roadway crashes remain a leading cause of preventable injury and fatality, yet traffic enforcement cameras and police stop databases are typically analyzed in isolation. Automated traffic cameras can identify regulatory violations (such as red-light running, stop-sign violations, excessive speed zones, and vulnerable road users like motorcycles), while municipal citation records capture situational stop context (time of day, alcohol involvement, seatbelt compliance, work zones, and vehicle metadata).

This capstone project designs, trains, evaluates, and integrates a **two-stage multimodal deep learning system**:
1. **Part 1 — Computer Vision Traffic Violation Classifier (PyTorch ResNet-18):** Classifies cropped roadway imagery into **23 distinct traffic sign, traffic signal, and vehicle/pedestrian classes** via transfer learning and partial fine-tuning.
2. **Part 2 — Tabular Accident Severity Predictor (TensorFlow/Keras ANN):** Predicts 4-class ordinal accident severity (`0: No Accident`, `1: Property Damage`, `2: Personal Injury`, `3: Fatal`) from strictly pre-outcome Montgomery County traffic stop attributes without data leakage.
3. **Part 3 — Multimodal Semantic Bridge & Streamlit Web Application:** Translates Part 1's visual detections into structured Montgomery County stop features (`Violation Type`, `VehicleType`, `Description`, `Charge`), merges them with operator-supplied situational context, and executes real-time end-to-end severity risk scoring.

---

## 2. Dataset Descriptions

### 2.1 Part 1 — Cropped Traffic Sign, Signal & Vehicle Image Dataset
- **Scope:** **6,554 cropped RGB traffic images** across **23 visual classes** spanning traffic signals (`red_light`, `green_light`), regulatory signs (`stop_sign`, `no_entry`, `no_left_turn`, `no_right_turn`, `no_overtaking`, `no_stopping`, `no_u-turn`), speed-limit signs (`speed_limit_20` through `speed_limit_120`), and road users (`car`, `bus`, `truck`, `motorcycle`, `person`).
- **Evaluation Split:** Stratified Train / Validation / Test split with an untouched **984-image test set** covering all 23 classes (per-class test support ranging from 9 for `no_u-turn` to 60 for `stop_sign` and `speed_limit_30`).
- **Input Normalization:** Resized to `224 × 224 × 3` RGB and normalized using ImageNet channel statistics (`mean = [0.485, 0.456, 0.406]`, `std = [0.229, 0.224, 0.225]`).

### 2.2 Part 2 — Montgomery County, MD Traffic Violations Dataset
- **Source:** Montgomery County Open Data Portal (`Traffic_Violations.csv`, **537.75 MB**, **1,315,032 rows**, **43 raw columns**).
- **Target Construction (`Accident_Severity`):** Ordinal 4-class label constructed with highest-severity precedence:
  - `0: No Accident` (default)
  - `1: Property Damage` (`Property Damage == 'Yes'` or `Accident == 'Yes'`, without Personal Injury or Fatal)
  - `2: Personal Injury` (`Personal Injury == 'Yes'`, without Fatal)
  - `3: Fatal` (`Fatal == 'Yes'`)
- **Memory-Safe Two-Pass Stratified Sampling:** To operate cleanly within 16 GB RAM without loading the entire 1.315M-row CSV at once, Pass 1 streams only the 4 target columns in 100,000-row chunks to compute exact dataset proportions, and Pass 2 extracts a reproducible **150,000-row stratified sample** (`SEED = 42`):

| Class ID | Severity Label | Full Dataset Count | Full Dataset (%) | 150k Sample Count | 150k Sample (%) | Train (70%) | Val (15%) | Test (15%) |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | No Accident | 1,230,013 | 93.5348% | 140,302 | 93.5347% | 98,211 | 21,046 | 21,045 |
| `1` | Property Damage | 61,581 | 4.6829% | 7,024 | 4.6827% | 4,917 | 1,053 | 1,054 |
| `2` | Personal Injury | 22,988 | 1.7481% | 2,622 | 1.7480% | 1,835 | 394 | 393 |
| `3` | Fatal | 450 | 0.0342% | 52 | 0.0347% | 37 | 7 | 8 |
| **Total** | **All Stops** | **1,315,032** | **100.0000%** | **150,000** | **100.0000%** | **105,000** | **22,500** | **22,500** |

---

## 3. Leakage-Free Preprocessing Pipeline

Strict anti-leakage engineering was enforced throughout both modules:

1. **Deterministic Feature Engineering (Pre-Split):**
   - Extracted `Month`, `DayOfWeek`, and `IsWeekend` from `Date Of Stop`, and `Hour` and `IsNight` (`Hour >= 20` or `Hour < 6`) from `Time Of Stop`; then dropped raw date/time strings.
   - Cleaned domain sentinel anomalies (`Year < 1950` or `Year > 2026` → `NaN`; `Latitude == 0.0` or `Longitude == 0.0` → `NaN`).
2. **Strict Removal of Target, Post-Stop Leaky, ID & High-Cardinality Columns (22 columns dropped):**
   - *Target sources (4):* `Accident`, `Property Damage`, `Personal Injury`, `Fatal`
   - *Post-stop / outcome-leaky columns (8):* `Contributed To Accident`, `Search Conducted`, `Search Disposition`, `Search Outcome`, `Search Reason`, `Search Reason For Stop`, `Search Type`, `Search Arrest Reason`
   - *ID / redundant columns (3):* `SeqID`, `Geolocation`, `Agency`
   - *High-cardinality text / statute columns (5):* `Description`, `Location`, `Model`, `Driver City`, `Charge`
   - *Raw temporal columns (2):* `Date Of Stop`, `Time Of Stop`
3. **Split Before Fit (`70% / 15% / 15%` Stratified):**
   - Performed stratified splitting (`105,000 / 22,500 / 22,500`) **before** fitting any statistics.
   - Fitted numeric median imputation strictly on `X_train` (8 numeric features: `Latitude`, `Longitude`, `Year`, `Month`, `DayOfWeek`, `IsWeekend`, `Hour`, `IsNight`).
   - Fitted Top-15 most frequent category vocabularies strictly on `X_train` across 18 categorical features, mapping rare/unseen categories to `"Other"`.
   - One-hot encoded and aligned Validation/Test to the exact **159** training feature columns (`fill_value=0.0`), fitted `StandardScaler` on `X_train`, and cast tensors to `float32`.
4. **Class Imbalance Mitigation (Square-Root Tempered Class Weights):**
   - Raw inverse-frequency weights from `compute_class_weight('balanced')` assign `709.46×` weight to `Fatal` (only 37 training records), causing severe gradient volatility. Applying square-root tempering (`weight ** 0.5`) yields stable weights: **`0.5170`** (`No Accident`), **`2.3105`** (`Property Damage`), **`3.7822`** (`Personal Injury`), and **`26.6357`** (`Fatal`).

---

## 4. Model Architectures

### 4.1 Part 1 — Vision Classifier (ResNet-18 Transfer Learning)
- **Backbone:** Pretrained ImageNet `torchvision.models.resnet18`.
- **Classification Head:** Replaced final linear layer with `nn.Sequential(nn.Dropout(0.3), nn.Linear(512, 23))`.
- **Controlled Adaptation:**
  - *Experiment 1 (Feature Extraction):* All convolutional layers frozen; only the `fc` head trained.
  - *Experiment 2 (Partial Fine-Tuning):* Unfroze final residual stage (`layer4`) plus `fc` head so high-level domain-specific sign/signal textures adapt cleanly without overfitting lower-level edge filters.

### 4.2 Part 2 — Tabular Accident Severity Predictor (Keras MLP / ANN)
- **Model 1 — Baseline Unregularized ANN:**
  - `Input(159) -> Dense(256, relu) -> Dense(128, relu) -> Dense(64, relu) -> Dense(4, softmax)`
  - `Adam(lr=1e-3)`, `sparse_categorical_crossentropy`, `batch_size=256`, `epochs=25`, no regularization or early stopping.
- **Model 2 — Improved Regularized ANN:**
  - `Input(159) -> Dense(256, relu, l2=1e-4) -> Dropout(0.20) -> Dense(128, relu, l2=1e-4) -> Dropout(0.15) -> Dense(64, relu, l2=1e-4) -> Dropout(0.10) -> Dense(4, softmax)`
  - `ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-5)` + `EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)`, trained up to 35 epochs on identical splits and tempered class weights.

---

## 5. Controlled Experiment Results

### 5.1 Part 1 — Vision Model Comparison (ResNet-18, 23 Classes)

| Experiment | Trainable Layers | Best Val Epoch | Best Val Loss | Best Val Accuracy | Untouched Test Accuracy | Untouched Test Macro F1 |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: |
| **Exp 1: Feature Extraction** | `fc` only | 10 | `0.9828` | `66.84%` | — | — |
| **Exp 2: Partial Fine-Tuning** | `layer4` + `fc` | **11** | **`0.1883`** | **`94.30%`** | **`93.50%`** | **`0.9396`** |

- **Key Result:** Unfreezing `layer4` reduced validation loss by **80.8%** (`0.9828 → 0.1883`) and improved validation accuracy by **+27.46 percentage points** (`66.84% → 94.30%`). On the untouched 984-image test set, the model achieved **93.50% accuracy**, **0.9396 Macro F1**, and **1.0000 F1** on 6 safety-critical regulatory classes (`red_light`, `stop_sign`, `no_entry`, `no_overtaking`, `no_stopping`, `no_u-turn`).

### 5.2 Part 2 — Tabular ANN Validation Comparison

| Model | Epochs Run | Best Val Epoch | Val Loss | Val Accuracy | Val Macro F1 | Val Weighted F1 |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| **Model 1: Baseline ANN** | 25 | 9 (not restored) | `0.4633` | `88.31%` | `0.3916` | `0.8945` |
| **Model 2: Improved Regularized ANN** | 35 | **32 (restored)** | **`0.3558`** | **`90.48%`** | `0.3743` | **`0.9036`** |

- **Key Result:** Model 1 exhibited severe overfitting after Epoch 9 (`train_loss = 0.1208` vs. `val_loss = 0.4633`). L2 regularization, progressive Dropout, learning-rate decay, and best-weight restoration cut validation loss by **23.2%** (`0.4633 → 0.3558`) and raised validation accuracy by **+2.17 percentage points**.

### 5.3 Part 2 — Untouched Test Set Classification Report (22,500 Stops)

- **Test Loss:** `0.3570` | **Test Accuracy:** `90.70%` | **Test Macro F1:** `0.4033` | **Test Weighted F1:** `0.9067`

| Severity Class | Precision | Recall | F1-Score | Support |
| :--- | ---: | ---: | ---: | ---: |
| **No Accident** | `0.9526` | `0.9534` | `0.9530` | 21,045 |
| **Property Damage** | `0.2602` | `0.2116` | `0.2334` | 1,054 |
| **Personal Injury** | `0.2059` | `0.3028` | `0.2451` | 393 |
| **Fatal** | `0.3333` | `0.1250` | `0.1818` | 8 |
| **Macro Avg** | **`0.4380`** | **`0.3982`** | **`0.4033`** | **22,500** |
| **Weighted Avg** | **`0.9069`** | **`0.9070`** | **`0.9067`** | **22,500** |

---

## 6. Multimodal Integration Bridge & Web Application

Because Part 1 (visual camera frames) and Part 2 (tabular police stop records) come from distinct modalities and datasets, `pipeline.py` implements an interpretable **Semantic Bridge (`bridge_vision_to_tabular`)**:

```text
[Traffic Image (224×224 RGB)]
         │
         ▼
[Part 1: ResNet-18 Classifier (PyTorch)] ──► Top-1 Class + Confidence + Top-5 Probs
         │
         ▼
[Semantic Bridge] ──► Maps 23 Visual Classes to Montgomery County Attributes:
         │             • Regulatory / Speed Signs → Violation Type="Citation", VehicleType="02 - Automobile"
         │             • motorcycle              → Violation Type="Citation", VehicleType="01 - Motorcycle"
         │             • truck / bus             → Violation Type="Citation", VehicleType="05 - Light / 06 - Heavy Duty Truck"
         │             • green_light/car/person  → Violation Type="Warning",  VehicleType="02 - Automobile"
         │             + Merges Operator Context (Belts, Alcohol, Work Zone, Hour, DayOfWeek, SubAgency, Color, Year, State)
         ▼
[Train-Fitted Preprocessor (preprocessor.pkl)] ──► 159 Standardized float32 Features
         │
         ▼
[Part 2: Regularized ANN (Keras)] ──► 4-Class Severity Prediction + Risk Probabilities + JSON Export
```

The integrated **Streamlit application (`app.py`)** presents three interactive tabs:
1. **Live End-to-End Predictor:** Upload a custom image or select one of 4 built-in demo images (`red_light_sample.png`, `stop_sign_sample.png`, `speed_limit_80_sample.png`, `motorcycle_sample.png`), inspect Top-5 ResNet-18 probabilities, review the Semantic Bridge translation, adjust situational stop context, run Tabular ANN severity scoring, and export results as JSON.
2. **Controlled Experiments & Evaluation Metrics:** KPI cards, controlled comparison tables, and all five 300 DPI evaluation plots.
3. **System Architecture & Viva Reference:** Visual pipeline flowchart, anti-leakage audit checklist, class-imbalance methodology, and error-analysis takeaways.

---

## 7. Error Analysis

### 7.1 Part 1 — Computer Vision Errors
- **Vehicle Body Overlap:** The three lowest-F1 classes are visually similar multi-panel vehicles: `truck` (`F1 = 0.7379`, with 9 trucks predicted as `bus` and 8 as `car`), `bus` (`F1 = 0.7826`, 5 predicted as `truck`, 4 as `car`), and `motorcycle` (`F1 = 0.8387`, 2 predicted as `person` due to visible riders).
- **Speed-Limit Digit Similarity:** Minor confusions occur between curved-digit signs in low-resolution crops (e.g., 4 `speed_limit_60` images predicted as `speed_limit_50`, and 2 `speed_limit_120` predicted as `speed_limit_70`/`80`).
- **Strength on High-Risk Enforcement Signs:** Critical violation triggers (`red_light`, `stop_sign`, `no_entry`, `no_overtaking`, `no_stopping`, `no_u-turn`) achieved **100% precision and 100% recall (`1.0000` F1)**.

### 7.2 Part 2 — Tabular Severity Errors & `Fatal` Class Scarcity
- **Extreme Minority Scarcity (`0.0342%`):** With only 450 `Fatal` rows across 1.315M stops (37 train / 7 val / 8 test in the 150k sample), single-sample flips swing `Fatal` recall by `12.5%`. Even under strict anti-leakage rules, the regularized ANN detected **1 of 8** untouched fatal crashes (`12.50%` recall) with only **2 false-positive `Fatal` alarms** across 22,492 non-fatal stops (`33.33%` precision).
- **Overlapping Pre-Stop Distributions:** Many `Property Damage` (71.8% predicted `No Accident`) and `Personal Injury` (59.5% predicted `No Accident`) stops share identical pre-stop observables (e.g., daytime sedan stop with no alcohol flag) because crash occurrence depends heavily on unobserved physical dynamics (impact velocity, road surface friction, driver reaction time).
- **Deployment Implication:** Downstream traffic-safety dashboards should trigger tiered alerts using continuous probability risk scores (e.g., `P(Personal Injury) + P(Fatal)`) rather than relying solely on hard `argmax` class IDs.

---

## 8. Conclusion & Future Work

This capstone successfully delivered a rigorous, reproducible, and fully integrated multimodal deep learning system bridging **PyTorch computer vision (93.50% Test Accuracy, 0.9396 Macro F1)** and **TensorFlow/Keras tabular risk modeling (90.70% Test Accuracy, 0.9067 Weighted F1)** inside a one-click Streamlit web application. Future iterations could incorporate object detection (YOLO/RT-DETR) to localize multiple signs and vehicles per dashcam frame, integrate real-time weather/road-surface telemetry to sharpen tabular injury/fatal recall, and apply post-hoc temperature scaling for calibrated multi-class risk thresholds.
