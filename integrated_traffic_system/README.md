# Automated Traffic Violation & Accident Severity Predictor

**AIC 380 Deep Learning Capstone — Integrated Multimodal Application (Parts 1, 2 & 3)**

An end-to-end multimodal deep learning system combining a **PyTorch ResNet-18 Computer Vision Classifier (23 traffic classes)** with a **TensorFlow/Keras Regularized Tabular ANN (4 accident severity classes, 159 features)** through an interpretable **Semantic Bridge** and interactive **Streamlit Web Application**.

---

## Quick Launch (Windows)

Double-click **`RUN_APP.bat`** inside this folder, or run from PowerShell:

```powershell
cd "C:\Users\ahmad\OneDrive\Desktop\ANN\integrated_traffic_system"
C:\Users\ahmad\Desktop\member2_severity_predictor\venv\Scripts\streamlit.exe run app.py
```

Then open **`http://localhost:8501`** in your browser.

---

## Project Structure

```text
integrated_traffic_system/
├── app.py                        # 3-tab Streamlit web application
├── pipeline.py                   # VisionClassifier + Semantic Bridge + Tabular ANN pipeline
├── verify_integration.py         # Automated end-to-end verification suite
├── RUN_APP.bat                   # One-click Windows launcher
├── FINAL_PROJECT_REPORT.md       # Complete capstone report & viva reference
├── README.md                     # Setup and usage guide
├── requirements.txt              # Python package dependencies
├── preprocessing.py              # Part 2 leakage-free preprocessing module
├── inference.py                  # Part 2 standalone inference helper
├── models/
│   ├── best_resnet18.pth         # Part 1 partially fine-tuned ResNet-18 (23 classes)
│   ├── class_names.json          # Ordered 23 Part 1 class names
│   ├── best_ann.keras            # Part 2 regularized Keras ANN (4 severity classes)
│   ├── preprocessor.pkl          # Train-fitted 159-feature preprocessor dictionary
│   ├── scaler.pkl                # Train-fitted StandardScaler
│   └── feature_columns.pkl       # Exact 159 encoded feature names
├── assets/
│   ├── part1_results.txt
│   ├── part1_learning_curves.png
│   ├── part1_confusion_matrix.png
│   ├── part2_results_summary.md
│   ├── eda_class_distribution.png
│   ├── part2_learning_curves.png
│   └── part2_confusion_matrix.png
└── sample_images/
    ├── red_light_sample.png
    ├── stop_sign_sample.png
    ├── speed_limit_80_sample.png
    └── motorcycle_sample.png
```

---

## Headline Performance Metrics

| Module | Model | Dataset | Test Accuracy | Test Macro F1 | Key Highlight |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **Part 1 (Vision)** | Partially Fine-Tuned ResNet-18 (`layer4` + `fc`) | 6,554 cropped images (23 classes, 984 test) | **93.50%** | **0.9396** | `1.0000` F1 on `red_light`, `stop_sign`, `no_entry`, `no_stopping` |
| **Part 2 (Tabular)** | Regularized ANN (`L2=1e-4`, Dropout `0.20/0.15/0.10`, Callbacks) | 150,000 stratified stops (from 1.315M rows, 159 features) | **90.70%** | **0.4033** | `-23.2%` Val Loss vs. baseline; `0.9067` Weighted F1; zero post-stop leakage |

---

## Running Automated Verification

```powershell
C:\Users\ahmad\Desktop\member2_severity_predictor\venv\Scripts\python.exe verify_integration.py
```

This verifies all 26 deliverables, reloads both PyTorch and Keras models cleanly, and runs end-to-end multimodal inference across all 4 built-in sample images and 3 realistic traffic-stop risk profiles.
