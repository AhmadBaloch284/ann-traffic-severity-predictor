# Automated Traffic Violation & Accident Severity Predictor

**AIC 380 Deep Learning Capstone**

An end-to-end multimodal deep learning system combining a PyTorch ResNet-18 computer-vision classifier (23 traffic classes) with a TensorFlow/Keras regularized tabular ANN (4 accident-severity classes, 159 features), connected through an interpretable semantic bridge and an interactive Streamlit web application.

## Repository structure

- `integrated_traffic_system/` — Integrated application: Streamlit app (`app.py`), multimodal pipeline (`pipeline.py`), preprocessing and inference helpers, verification suite, final project report, and requirements.
- `member2_severity_predictor/` — Tabular ANN severity predictor: leakage-free preprocessing, data download, inference and verification code in `src/`, the executed EDA/training notebook, and results reports/metrics.
- `part1_deliverables/` — Part 1 ResNet-18 traffic-sign/violation classifier notebook and results summary.

## Headline results (from project reports)

| Module | Model | Test accuracy | Test macro F1 |
| :--- | :--- | ---: | ---: |
| Part 1 (Vision) | Partially fine-tuned ResNet-18, 23 classes | 93.50% | 0.9396 |
| Part 2 (Tabular) | Regularized ANN, 4 severity classes | 90.70% | 0.4033 |

See `integrated_traffic_system/FINAL_PROJECT_REPORT.md` and `member2_severity_predictor/reports/results_summary.md` for full details.

## Notes

Large artifacts are not stored in this repository: the raw Montgomery County traffic-violations dataset, trained model weights/checkpoints, virtual environments, caches, and plot/sample images are excluded via `.gitignore`. Use `member2_severity_predictor/src/download_data.py` to fetch the dataset and the notebooks to retrain the models.


## Model files note

The v2 trained model files (`.keras` / `.pkl`) are **not** included in this repository, so a fresh clone cannot run the v2 model directly. Use `retrain_ann_fixed.py` in the severity predictor folder to retrain, or place the trained model files from the original machine into the expected paths before running `app.py`.
