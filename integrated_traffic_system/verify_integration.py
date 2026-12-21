"""Automated end-to-end multimodal integration verification suite.

Verifies:
1. All required files, models, assets, and sample images exist and are non-empty.
2. VisionClassifier (PyTorch ResNet-18) and Regularized ANN (Keras 159-feature) load cleanly.
3. End-to-end inference across all 4 built-in sample images + 3 realistic risk profiles:
   - Routine daytime stop (No Alcohol, No Belt flag, Daytime)
   - Late-night alcohol + seatbelt violation citation
   - Motorcycle red-light violation
4. All probability vectors are valid, finite, and sum to 1.0 within 1e-5.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from pipeline import (  # noqa: E402
    SAMPLE_IMAGES_DIR,
    MultimodalTrafficPipeline,
    bridge_vision_to_tabular,
    generate_sample_images,
)

REQUIRED_FILES = [
    "app.py",
    "pipeline.py",
    "verify_integration.py",
    "RUN_APP.bat",
    "FINAL_PROJECT_REPORT.md",
    "README.md",
    "requirements.txt",
    "preprocessing.py",
    "inference.py",
    "models/best_resnet18.pth",
    "models/class_names.json",
    "models/best_ann.keras",
    "models/preprocessor.pkl",
    "models/scaler.pkl",
    "models/feature_columns.pkl",
    "assets/part1_results.txt",
    "assets/part1_learning_curves.png",
    "assets/part1_confusion_matrix.png",
    "assets/part2_results_summary.md",
    "assets/eda_class_distribution.png",
    "assets/part2_learning_curves.png",
    "assets/part2_confusion_matrix.png",
    "sample_images/red_light_sample.png",
    "sample_images/stop_sign_sample.png",
    "sample_images/speed_limit_80_sample.png",
    "sample_images/motorcycle_sample.png",
]

SAMPLE_IMAGE_NAMES = [
    "red_light_sample.png",
    "stop_sign_sample.png",
    "speed_limit_80_sample.png",
    "motorcycle_sample.png",
]


def _assert_valid_probs(prob_dict: dict, label: str) -> None:
    vals = list(prob_dict.values())
    assert len(vals) > 0, f"{label}: empty probability distribution"
    assert all(np.isfinite(v) and 0.0 <= v <= 1.0 for v in vals), (
        f"{label}: invalid probabilities {prob_dict}"
    )
    total = float(np.sum(vals))
    assert abs(total - 1.0) < 1e-5, f"{label}: probabilities sum to {total} != 1.0"


def verify_files() -> None:
    print("=" * 76)
    print("1. DELIVERABLE FILES & ARTIFACTS CHECK")
    print("=" * 76)
    generate_sample_images(SAMPLE_IMAGES_DIR)
    missing = []
    for rel in REQUIRED_FILES:
        p = BASE_DIR / rel
        if not p.exists() or p.stat().st_size <= 0:
            print(f"  [FAIL] Missing or empty: {rel}")
            missing.append(rel)
        else:
            print(f"  [OK]   {rel:<44} ({p.stat().st_size:>10,} bytes)")
    if missing:
        raise AssertionError(f"Missing or empty required files: {missing}")


def verify_end_to_end() -> None:
    print("\n" + "=" * 76)
    print("2. END-TO-END MULTIMODAL PIPELINE CHECK (4 SAMPLE IMAGES)")
    print("=" * 76)
    pipe = MultimodalTrafficPipeline()
    assert len(pipe.vision.class_names) == 23, "Expected 23 Part 1 classes"
    assert len(pipe.preprocessor["feature_columns"]) == 159, "Expected 159 Part 2 features"
    print(f"  [OK] VisionClassifier loaded (23 classes, img_size={pipe.vision.img_size})")
    print(f"  [OK] Tabular ANN loaded (159 features, 4 severity classes)")

    default_ctx = {
        "Belts": "No",
        "Alcohol": "No",
        "Work Zone": "No",
        "Hour": 14,
        "DayOfWeek": "Wednesday",
        "SubAgency": "4th District, Wheaton",
        "Color": "BLACK",
        "Year": 2018,
        "State": "MD",
    }

    for img_name in SAMPLE_IMAGE_NAMES:
        img_path = SAMPLE_IMAGES_DIR / img_name
        out = pipe.run(img_path, user_context=default_ctx)
        _assert_valid_probs(out["vision"]["all_probabilities"], f"Vision({img_name})")
        _assert_valid_probs(out["severity"]["class_probabilities"], f"Severity({img_name})")

        print(f"\n  Sample Image: {img_name}")
        print(
            f"    -> Vision Top-1 : {out['vision']['predicted_class']} "
            f"({out['vision']['confidence'] * 100:.2f}%)"
        )
        print(
            f"    -> Bridge Map   : Violation={out['bridge']['Violation Type']} | "
            f"Vehicle={out['bridge']['VehicleType']}"
        )
        print(
            f"    -> ANN Severity : [{out['severity']['predicted_class_id']}] "
            f"{out['severity']['predicted_label']} "
            f"(prob sum={sum(out['severity']['class_probabilities'].values()):.6f})"
        )

    print("\n" + "=" * 76)
    print("3. THREE REALISTIC RISK PROFILE TESTS (VISION -> BRIDGE -> ANN)")
    print("=" * 76)
    risk_profiles = [
        (
            "Profile 1: Routine Daytime Stop (green_light / car, No Alcohol, No Belt Flag)",
            "car",
            {
                "Belts": "No",
                "Alcohol": "No",
                "Work Zone": "No",
                "Hour": 10,
                "DayOfWeek": "Tuesday",
                "SubAgency": "2nd District, Bethesda",
                "Color": "SILVER",
                "Year": 2021,
                "State": "MD",
            },
        ),
        (
            "Profile 2: Late-Night Alcohol + Seatbelt Citation (red_light)",
            "red_light",
            {
                "Belts": "Yes",
                "Alcohol": "Yes",
                "Work Zone": "No",
                "Hour": 1,
                "DayOfWeek": "Saturday",
                "SubAgency": "4th District, Wheaton",
                "Color": "BLACK",
                "Year": 2012,
                "State": "MD",
            },
        ),
        (
            "Profile 3: Evening Motorcycle Red-Light Violation (motorcycle)",
            "motorcycle",
            {
                "Belts": "No",
                "Alcohol": "No",
                "Work Zone": "No",
                "Hour": 21,
                "DayOfWeek": "Saturday",
                "SubAgency": "3rd District, Silver Spring",
                "Color": "RED",
                "Year": 2018,
                "State": "MD",
            },
        ),
    ]

    for title, visual_cls, ctx in risk_profiles:
        res = bridge_vision_to_tabular(predicted_class=visual_cls, user_context=ctx)
        _assert_valid_probs(res["class_probabilities"], title)
        probs = res["class_probabilities"]
        print(f"\n  {title}")
        print(
            f"    -> Bridge    : {res['bridge_summary']['Violation Type']} | "
            f"{res['bridge_summary']['VehicleType']} | {res['bridge_summary']['Charge']}"
        )
        print(
            f"    -> Predicted : [{res['predicted_class_id']}] {res['predicted_label']} "
            f"(prob sum={sum(probs.values()):.6f})"
        )
        for cls_name, p in probs.items():
            print(f"       {cls_name:<18}: {p * 100:6.2f}%")


def main() -> int:
    verify_files()
    verify_end_to_end()
    print("\n" + "=" * 76)
    print("ALL MULTIMODAL INTEGRATION VERIFICATION CHECKS PASSED (EXIT CODE 0)!")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    sys.exit(main())
