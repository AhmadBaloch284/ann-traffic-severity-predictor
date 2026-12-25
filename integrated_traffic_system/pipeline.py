"""Unified Multimodal Inference Pipeline: Part 1 (ResNet-18 Vision) -> Semantic Bridge -> Part 2 (Tabular ANN).

Provides:
- VisionClassifier: Loads models/best_resnet18.pth on CPU and classifies 23 traffic violation/sign/vehicle classes.
- SeverityPredictor: Loads models/best_ann.keras and models/preprocessor.pkl (159-feature schema).
- bridge_vision_to_tabular(predicted_class, user_context): Maps visual detections into Montgomery County
  traffic stop attributes and executes Tabular ANN severity inference.
- MultimodalTrafficPipeline: Convenience wrapper executing end-to-end image + context prediction.
- generate_sample_images(): Creates 4 high-contrast demo test images in sample_images/.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from preprocessing import transform_raw_record  # noqa: E402

MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"
SAMPLE_IMAGES_DIR = BASE_DIR / "sample_images"

# Active Tabular ANN artifacts (v2 uses selective StandardScaler on 8 numeric cols only;
# v1 files remain in models/ as backup)
DEFAULT_ANN_MODEL_FILENAME = "best_ann_v2.keras"
DEFAULT_PREPROCESSOR_FILENAME = "preprocessor_v2.pkl"
DEFAULT_SCALER_FILENAME = "scaler_v2.pkl"
DEFAULT_FEATURE_COLUMNS_FILENAME = "feature_columns_v2.pkl"

DAY_NAME_TO_INT: Dict[str, int] = {
    "monday": 0,
    "tuesday": 1,
    "wednesday": 2,
    "thursday": 3,
    "friday": 4,
    "saturday": 5,
    "sunday": 6,
}

# Semantic mapping from Part 1's 23 visual classes to Montgomery County traffic stop attributes
VISUAL_CLASS_MAPPING: Dict[str, Dict[str, str]] = {
    "red_light": {
        "Violation Type": "Citation",
        "VehicleType": "02 - Automobile",
        "Description": "DRIVER FAILURE TO STOP AT STEADY CIRCULAR RED SIGNAL",
        "Charge": "21-202(h1)",
        "RiskRationale": "Signalized intersection red-light violation carries high T-bone / side-impact collision risk.",
    },
    "stop_sign": {
        "Violation Type": "Citation",
        "VehicleType": "02 - Automobile",
        "Description": "DRIVER FAILURE TO STOP AT STOP SIGN LINE",
        "Charge": "21-707(a)",
        "RiskRationale": "Failure to obey stop sign creates right-of-way intersection conflict.",
    },
    "no_entry": {
        "Violation Type": "Citation",
        "VehicleType": "02 - Automobile",
        "Description": "DRIVER FAILURE TO OBEY PROPERLY PLACED TRAFFIC CONTROL DEVICE (DO NOT ENTER)",
        "Charge": "21-201(a1)",
        "RiskRationale": "Wrong-way / restricted entry creates head-on collision exposure.",
    },
    "no_u-turn": {
        "Violation Type": "Citation",
        "VehicleType": "02 - Automobile",
        "Description": "DRIVER MAKING PROHIBITED U-TURN AT TRAFFIC CONTROL SIGN",
        "Charge": "21-602(a)",
        "RiskRationale": "Illegal U-turn cuts across opposing traffic lanes.",
    },
    "no_overtaking": {
        "Violation Type": "Citation",
        "VehicleType": "02 - Automobile",
        "Description": "DRIVER PASSING IN DESIGNATED NO-PASSING ZONE",
        "Charge": "21-307(b)",
        "RiskRationale": "Prohibited overtaking increases oncoming lane collision severity.",
    },
    "no_left_turn": {
        "Violation Type": "Citation",
        "VehicleType": "02 - Automobile",
        "Description": "DRIVER FAILURE TO OBEY PROPERLY PLACED TRAFFIC CONTROL DEVICE (NO LEFT TURN)",
        "Charge": "21-201(a1)",
        "RiskRationale": "Prohibited left turn crosses oncoming vehicular and pedestrian flow.",
    },
    "no_right_turn": {
        "Violation Type": "Citation",
        "VehicleType": "02 - Automobile",
        "Description": "DRIVER FAILURE TO OBEY PROPERLY PLACED TRAFFIC CONTROL DEVICE (NO RIGHT TURN)",
        "Charge": "21-201(a1)",
        "RiskRationale": "Prohibited right turn introduces unexpected conflict at signalized crosswalks.",
    },
    "no_stopping": {
        "Violation Type": "Citation",
        "VehicleType": "02 - Automobile",
        "Description": "STOPPING/STANDING VEHICLE IN PROHIBITED NO-STOPPING ZONE",
        "Charge": "21-1003(aa)",
        "RiskRationale": "Obstructed active travel lane increases rear-end collision hazard.",
    },
    "motorcycle": {
        "Violation Type": "Citation",
        "VehicleType": "01 - Motorcycle",
        "Description": "MOTORCYCLE MOVING VIOLATION / UNSAFE LANE OPERATION",
        "Charge": "21-1303(c)",
        "RiskRationale": "Vulnerable two-wheeled road user with heightened injury severity on impact.",
    },
    "truck": {
        "Violation Type": "Citation",
        "VehicleType": "05 - Light Duty Truck",
        "Description": "COMMERCIAL / TRUCK MOVING VIOLATION — FAILURE TO OBEY TRAFFIC DEVICE",
        "Charge": "21-201(a1)",
        "RiskRationale": "Higher vehicle mass increases kinetic energy transfer in crashes.",
    },
    "bus": {
        "Violation Type": "Citation",
        "VehicleType": "06 - Heavy Duty Truck",
        "Description": "HEAVY TRANSIT / BUS TRAFFIC CONTROL VIOLATION",
        "Charge": "21-201(a1)",
        "RiskRationale": "Heavy-duty multi-passenger vehicle with longer braking distances.",
    },
    "green_light": {
        "Violation Type": "Warning",
        "VehicleType": "02 - Automobile",
        "Description": "ROUTINE SIGNALIZED INTERSECTION OBSERVATION / ADVISORY WARNING",
        "Charge": "21-202(b)",
        "RiskRationale": "Permissive green signal; routine administrative warning profile.",
    },
    "car": {
        "Violation Type": "Warning",
        "VehicleType": "02 - Automobile",
        "Description": "ROUTINE PASSENGER AUTOMOBILE EQUIPMENT / ADVISORY WARNING",
        "Charge": "22-201.1",
        "RiskRationale": "Standard passenger automobile stop without active regulatory sign violation.",
    },
    "person": {
        "Violation Type": "Warning",
        "VehicleType": "02 - Automobile",
        "Description": "PEDESTRIAN RIGHT-OF-WAY ADVISORY / CROSSWALK CAUTION WARNING",
        "Charge": "21-502(a2)",
        "RiskRationale": "Pedestrian presence detected near roadway; advisory warning issued.",
    },
}

# Populate all speed_limit_* classes uniformly
for _spd in (20, 30, 40, 50, 60, 70, 80, 100, 120):
    VISUAL_CLASS_MAPPING[f"speed_limit_{_spd}"] = {
        "Violation Type": "Citation",
        "VehicleType": "02 - Automobile",
        "Description": f"EXCEEDING POSTED MAXIMUM SPEED LIMIT ({_spd} ZONE)",
        "Charge": "21-801.1",
        "RiskRationale": f"Excessive speed relative to posted {_spd} limit elevates stopping distance and crash energy.",
    }


def _get_visual_mapping(predicted_class: str) -> Dict[str, str]:
    """Resolve mapping entry for any of the 23 visual classes (with safe speed_limit fallback)."""
    key = predicted_class.strip().lower()
    if key in VISUAL_CLASS_MAPPING:
        return dict(VISUAL_CLASS_MAPPING[key])
    if key.startswith("speed_limit_"):
        spd = key.replace("speed_limit_", "")
        return {
            "Violation Type": "Citation",
            "VehicleType": "02 - Automobile",
            "Description": f"EXCEEDING POSTED MAXIMUM SPEED LIMIT ({spd} ZONE)",
            "Charge": "21-801.1",
            "RiskRationale": f"Excessive speed in a posted {spd} speed zone.",
        }
    return {
        "Violation Type": "Citation",
        "VehicleType": "02 - Automobile",
        "Description": "DRIVER FAILURE TO OBEY PROPERLY PLACED TRAFFIC CONTROL DEVICE",
        "Charge": "21-201(a1)",
        "RiskRationale": "General traffic violation detected from visual input.",
    }


REGION_MODES: List[str] = [
    "Full Frame",
    "Traffic Signal Focus (Upper Center)",
    "Road Vehicle Focus (Lower Center)",
]

# COCO traffic object IDs for Faster R-CNN MobileNetV3-Large FPN auto-cropping
COCO_PRIORITY_CONTROL_IDS: Dict[int, str] = {
    10: "traffic light",
    13: "stop sign",
}
COCO_TRAFFIC_OBJECT_IDS: Dict[int, str] = {
    1: "person",
    3: "car",
    4: "motorcycle",
    6: "bus",
    8: "truck",
    10: "traffic light",
    13: "stop sign",
}

_DETECTOR_CACHE: Dict[str, Any] = {}


def get_object_detector():
    """Lazy-load and cache high-resolution Faster R-CNN MobileNetV3-Large FPN (800px) on CPU."""
    if "fasterrcnn_fpn" not in _DETECTOR_CACHE:
        from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn

        detector = fasterrcnn_mobilenet_v3_large_fpn(weights="DEFAULT")
        detector.eval()
        _DETECTOR_CACHE["fasterrcnn_fpn"] = detector
    return _DETECTOR_CACHE["fasterrcnn_fpn"]


def get_ssd_detector():
    """Backwards-compatible alias returning the cached high-resolution FPN detector."""
    return get_object_detector()


def _draw_bbox_annotation(
    pil_rgb: Image.Image,
    bbox: Tuple[int, int, int, int],
    tag_text: str,
) -> Image.Image:
    """Draw a crisp green bounding box and compact label pill on an RGB PIL image."""
    w, h = pil_rgb.size
    px1, py1, px2, py2 = bbox
    annotated = pil_rgb.copy()
    draw = ImageDraw.Draw(annotated)
    line_w = max(3, int(round(min(w, h) * 0.009)))
    green = (34, 197, 94)
    draw.rectangle([px1, py1, px2, py2], outline=green, width=line_w)

    font = _load_bold_font(max(13, int(round(min(w, h) * 0.038))))
    tb = draw.textbbox((0, 0), tag_text, font=font)
    tw, th = tb[2] - tb[0], tb[3] - tb[1]
    tag_y1 = max(0, py1 - th - 8)
    tag_x2 = min(w, px1 + tw + 12)
    draw.rectangle([px1, tag_y1, tag_x2, tag_y1 + th + 8], fill=green)
    draw.text((px1 + 6, tag_y1 + 4 - tb[1]), tag_text, fill=(255, 255, 255), font=font)
    return annotated


def _pad_and_clamp_box(
    x1: float, y1: float, x2: float, y2: float, w: int, h: int, pad_ratio: float
) -> Tuple[int, int, int, int]:
    """Expand a bounding box by pad_ratio on each side and clamp within image bounds."""
    bw = x2 - x1
    bh = y2 - y1
    px1 = max(0, int(round(x1 - bw * pad_ratio)))
    py1 = max(0, int(round(y1 - bh * pad_ratio)))
    px2 = min(w, int(round(x2 + bw * pad_ratio)))
    py2 = min(h, int(round(y2 + bh * pad_ratio)))
    px2 = max(px1 + 1, px2)
    py2 = max(py1 + 1, py2)
    return (px1, py1, px2, py2)


def _detect_red_sign_contour(
    pil_rgb: Image.Image,
    min_area_ratio: float = 0.008,
    min_aspect: float = 0.7,
    max_aspect: float = 1.4,
) -> Optional[Tuple[Tuple[int, int, int, int], str]]:
    """Brighten shaded scenes via CLAHE and locate circular/octagonal red-bordered signs.

    Combines CLAHE (clipLimit=3.0) + HSV red-ring contour filtering (aspect 0.7–1.4,
    area >= 0.8% of image) with a cv2.HoughCircles fallback verified against the red mask.
    Returns ((x1, y1, x2, y2), source_tag) or None.
    """
    import cv2

    rgb_np = np.array(pil_rgb)
    h, w = rgb_np.shape[:2]
    img_area = float(w * h)
    if img_area <= 0:
        return None

    # Brighten shaded / underexposed scenes via CLAHE on LAB L-channel (preserves hue)
    lab = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_ch)
    enhanced_rgb = cv2.cvtColor(cv2.merge([l_enhanced, a_ch, b_ch]), cv2.COLOR_LAB2RGB)

    hsv = cv2.cvtColor(enhanced_rgb, cv2.COLOR_RGB2HSV)
    lower_red1 = np.array([0, 55, 45], dtype=np.uint8)
    upper_red1 = np.array([12, 255, 255], dtype=np.uint8)
    lower_red2 = np.array([162, 55, 45], dtype=np.uint8)
    upper_red2 = np.array([179, 255, 255], dtype=np.uint8)

    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_mask = cv2.bitwise_or(mask1, mask2)

    ksize = max(3, int(round(min(w, h) * 0.012)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    red_mask_closed = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)

    # Pass A: HSV red-ring contours
    contours, _ = cv2.findContours(
        red_mask_closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    best_box: Optional[Tuple[int, int, int, int]] = None
    best_area = 0.0

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area_ratio * img_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw < 16 or bh < 16:
            continue
        aspect = bw / float(bh)
        if not (min_aspect <= aspect <= max_aspect):
            continue
        bbox_area = float(bw * bh)
        fill_ratio = area / bbox_area if bbox_area > 0 else 0.0
        if fill_ratio < 0.42:
            continue
        if area > best_area:
            best_area = area
            best_box = (x, y, x + bw, y + bh)

    if best_box is not None:
        return (best_box, "hsv_red_sign")

    # Pass B: HoughCircles fallback on CLAHE-enhanced grayscale verified against red ring mask
    min_r = max(12, int(round(math.sqrt((min_area_ratio * img_area) / math.pi))))
    max_r = max(min_r + 4, int(round(min(w, h) * 0.45)))
    gray_blur = cv2.GaussianBlur(l_enhanced, (7, 7), 1.5)
    circles = cv2.HoughCircles(
        gray_blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(20, min_r),
        param1=90,
        param2=32,
        minRadius=min_r,
        maxRadius=max_r,
    )
    if circles is not None:
        best_circle_box: Optional[Tuple[int, int, int, int]] = None
        best_red_ring_score = 0.0
        for cx, cy, rad in np.round(circles[0, :]).astype(int):
            if rad < min_r:
                continue
            x1, y1 = max(0, cx - rad), max(0, cy - rad)
            x2, y2 = min(w, cx + rad), min(h, cy + rad)
            bw, bh = x2 - x1, y2 - y1
            if bw < 16 or bh < 16:
                continue
            aspect = bw / float(bh)
            if not (min_aspect <= aspect <= max_aspect):
                continue
            # Check red pixel coverage along the outer ring (0.68r..1.05r)
            yy, xx = np.ogrid[y1:y2, x1:x2]
            dist_sq = (xx - cx) ** 2 + (yy - cy) ** 2
            ring_mask = (dist_sq >= int((0.68 * rad) ** 2)) & (
                dist_sq <= int((1.05 * rad) ** 2)
            )
            ring_px = int(np.count_nonzero(ring_mask))
            if ring_px <= 0:
                continue
            red_in_ring = int(np.count_nonzero(red_mask_closed[y1:y2, x1:x2][ring_mask]))
            ring_red_ratio = red_in_ring / float(ring_px)
            if ring_red_ratio >= 0.22 and ring_red_ratio > best_red_ring_score:
                best_red_ring_score = ring_red_ratio
                best_circle_box = (x1, y1, x2, y2)

        if best_circle_box is not None:
            return (best_circle_box, "hough_red_sign")

    return None


def _verify_traffic_light_color(
    cropped_rgb: Image.Image,
    detector_score: float,
    min_lamp_area_ratio: float = 0.025,
) -> Optional[Tuple[str, float]]:
    """Verify illuminated red vs. green lamp color inside a detected traffic light box.

    Handles both horizontal and vertical traffic light housings (preventing horizontal
    signals in dashcam footage from being misclassified as trucks/buses).
    Returns ('red_light' or 'green_light', calibrated_confidence) or None if inconclusive.
    """
    import cv2

    rgb_np = np.array(cropped_rgb.convert("RGB"))
    h, w = rgb_np.shape[:2]
    box_area = float(w * h)
    if box_area <= 0:
        return None

    hsv = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2HSV)
    v_channel = hsv[:, :, 2].astype(np.float32) / 255.0

    # Illuminated red lamp mask (both ends of HSV hue wheel)
    red_mask1 = cv2.inRange(
        hsv, np.array([0, 75, 85], dtype=np.uint8), np.array([12, 255, 255], dtype=np.uint8)
    )
    red_mask2 = cv2.inRange(
        hsv, np.array([162, 75, 85], dtype=np.uint8), np.array([179, 255, 255], dtype=np.uint8)
    )
    red_mask = cv2.bitwise_or(red_mask1, red_mask2) > 0

    # Illuminated green / teal-green LED traffic lamp mask
    green_mask = (
        cv2.inRange(
            hsv,
            np.array([40, 60, 80], dtype=np.uint8),
            np.array([95, 255, 255], dtype=np.uint8),
        )
        > 0
    )

    red_ratio = float(np.count_nonzero(red_mask)) / box_area
    green_ratio = float(np.count_nonzero(green_mask)) / box_area

    # Intensity-weighted red vs. green energy inside the detected lamp box
    red_energy = float(np.sum(v_channel[red_mask])) / box_area
    green_energy = float(np.sum(v_channel[green_mask])) / box_area

    if red_ratio > min_lamp_area_ratio and red_energy > green_energy * 1.25:
        dominance = red_energy / (red_energy + green_energy + 1e-6)
        conf = min(0.995, max(0.74, 0.56 + 0.24 * dominance + 0.18 * float(detector_score)))
        return ("red_light", float(conf))

    if green_ratio > min_lamp_area_ratio and green_energy > red_energy * 1.25:
        dominance = green_energy / (red_energy + green_energy + 1e-6)
        conf = min(0.995, max(0.74, 0.56 + 0.24 * dominance + 0.18 * float(detector_score)))
        return ("green_light", float(conf))

    return None


def auto_crop_traffic_object(
    pil_image: Image.Image,
    detector: Any = None,
    traffic_light_threshold: float = 0.25,
    stop_sign_threshold: float = 0.35,
    vehicle_threshold: float = 0.65,
    control_padding: float = 0.20,
    sign_padding: float = 0.15,
    vehicle_padding: float = 0.15,
) -> Dict[str, Any]:
    """Detect and tightly crop the highest-priority traffic object via a 4-tier cascade.

    Cascade order:
        1. High-Res Faster R-CNN FPN Traffic Control: `traffic light` (id 10, score >= 0.25)
           or `stop sign` (id 13, score >= 0.35) with 20% padding.
        2. Low-Light Circular Red-Sign Cropper: CLAHE (clipLimit=3.0) + HSV red-ring contours
           + cv2.HoughCircles (aspect 0.7–1.4, area >= 0.8%) with 15% padding, labeled "Traffic Sign".
        3. High-Confidence COCO Vehicle/Person (`car` 3, `motorcycle` 4, `bus` 6, `truck` 8,
           `person` 1) with score >= 0.65 and 15% padding.
        4. Center-cropped square fallback when nothing passes Tiers 1–3.
    """
    import torch
    from torchvision.transforms import functional as TF

    pil_rgb = pil_image.convert("RGB")
    w, h = pil_rgb.size
    det = detector if detector is not None else get_object_detector()

    img_tensor = TF.to_tensor(pil_rgb)
    with torch.no_grad():
        outputs = det([img_tensor])[0]

    boxes = outputs["boxes"].cpu().numpy()
    labels = outputs["labels"].cpu().numpy()
    scores = outputs["scores"].cpu().numpy()

    control_candidates: List[Tuple[float, int, np.ndarray]] = []
    vehicle_candidates: List[Tuple[float, int, np.ndarray]] = []

    for box, lbl, sc in zip(boxes, labels, scores):
        lbl_int = int(lbl)
        sc_float = float(sc)
        if lbl_int not in COCO_TRAFFIC_OBJECT_IDS:
            continue
        x1, y1, x2, y2 = box
        if (x2 - x1) < 8 or (y2 - y1) < 8:
            continue
        if lbl_int == 10 and sc_float >= traffic_light_threshold:
            control_candidates.append((sc_float, lbl_int, box))
        elif lbl_int == 13 and sc_float >= stop_sign_threshold:
            control_candidates.append((sc_float, lbl_int, box))
        elif lbl_int not in COCO_PRIORITY_CONTROL_IDS and sc_float >= vehicle_threshold:
            vehicle_candidates.append((sc_float, lbl_int, box))

    # Tier 1: Traffic Light (>= 0.25) / Stop Sign (>= 0.35) priority with 20% padding
    if control_candidates:
        control_candidates.sort(key=lambda item: item[0], reverse=True)
        best_score, best_lbl, best_box = control_candidates[0]
        bbox = _pad_and_clamp_box(
            float(best_box[0]),
            float(best_box[1]),
            float(best_box[2]),
            float(best_box[3]),
            w,
            h,
            control_padding,
        )
        label_name = COCO_TRAFFIC_OBJECT_IDS[best_lbl]
        cropped_image = pil_rgb.crop(bbox)
        annotated = _draw_bbox_annotation(
            pil_rgb, bbox, f"{label_name} {best_score * 100:.0f}%"
        )
        return {
            "annotated_frame": annotated,
            "cropped_image": cropped_image,
            "detected": True,
            "bbox": bbox,
            "detector_label": label_name,
            "detector_score": best_score,
            "crop_source": "coco_control",
        }

    # Tier 2: CLAHE + HSV Red-Ring Contour + HoughCircles Sign Cropper (aspect 0.7-1.4, area >= 0.8%)
    red_sign_match = _detect_red_sign_contour(pil_rgb)
    if red_sign_match is not None:
        red_sign_box, sign_source = red_sign_match
        bbox = _pad_and_clamp_box(
            float(red_sign_box[0]),
            float(red_sign_box[1]),
            float(red_sign_box[2]),
            float(red_sign_box[3]),
            w,
            h,
            sign_padding,
        )
        cropped_image = pil_rgb.crop(bbox)
        annotated = _draw_bbox_annotation(pil_rgb, bbox, "Traffic Sign")
        return {
            "annotated_frame": annotated,
            "cropped_image": cropped_image,
            "detected": True,
            "bbox": bbox,
            "detector_label": "Traffic Sign",
            "detector_score": 1.0,
            "crop_source": sign_source,
        }

    # Tier 3: High-confidence COCO Vehicle / Person Fallback (score >= 0.65, 15% padding)
    if vehicle_candidates:
        vehicle_candidates.sort(key=lambda item: item[0], reverse=True)
        best_score, best_lbl, best_box = vehicle_candidates[0]
        bbox = _pad_and_clamp_box(
            float(best_box[0]),
            float(best_box[1]),
            float(best_box[2]),
            float(best_box[3]),
            w,
            h,
            vehicle_padding,
        )
        label_name = COCO_TRAFFIC_OBJECT_IDS[best_lbl]
        cropped_image = pil_rgb.crop(bbox)
        annotated = _draw_bbox_annotation(
            pil_rgb, bbox, f"{label_name} {best_score * 100:.0f}%"
        )
        return {
            "annotated_frame": annotated,
            "cropped_image": cropped_image,
            "detected": True,
            "bbox": bbox,
            "detector_label": label_name,
            "detector_score": best_score,
            "crop_source": "coco_vehicle",
        }

    # Tier 4: Center-cropped square fallback
    side = min(w, h)
    cx1 = (w - side) // 2
    cy1 = (h - side) // 2
    center_crop = pil_rgb.crop((cx1, cy1, cx1 + side, cy1 + side))
    return {
        "annotated_frame": pil_rgb.copy(),
        "cropped_image": center_crop,
        "detected": False,
        "bbox": None,
        "detector_label": None,
        "detector_score": 0.0,
        "crop_source": "center_square",
    }


def crop_region(pil_img: Image.Image, region_mode: str = "Full Frame") -> Image.Image:
    """Crop a targeted region of interest before resizing to 224x224.

    Helps prevent distant traffic signals or roadway vehicles in wide-angle scenes
    from being drowned out by sky, trees, or surrounding buildings.
    """
    w, h = pil_img.size
    if region_mode == "Traffic Signal Focus (Upper Center)":
        x1, y1 = int(0.20 * w), int(0.00 * h)
        x2, y2 = int(0.80 * w), int(0.55 * h)
    elif region_mode == "Road Vehicle Focus (Lower Center)":
        x1, y1 = int(0.15 * w), int(0.35 * h)
        x2, y2 = int(0.85 * w), int(0.95 * h)
    else:
        return pil_img

    x2 = max(x1 + 1, min(w, x2))
    y2 = max(y1 + 1, min(h, y2))
    return pil_img.crop((x1, y1, x2, y2))


class VisionClassifier:
    """Part 1 Computer Vision Classifier (Partially Fine-Tuned ResNet-18, 23 Classes)."""

    def __init__(
        self,
        checkpoint_path: Union[str, Path] = MODELS_DIR / "best_resnet18.pth",
        class_names_path: Union[str, Path] = MODELS_DIR / "class_names.json",
    ) -> None:
        import torch
        import torch.nn as nn
        from torchvision import models, transforms

        self.torch = torch
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"ResNet-18 checkpoint not found: {self.checkpoint_path}")

        checkpoint = torch.load(
            self.checkpoint_path, map_location="cpu", weights_only=False
        )

        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            state_dict = checkpoint["model_state_dict"]
            self.class_names: List[str] = list(checkpoint.get("class_names", []))
            self.num_classes: int = int(checkpoint.get("num_classes", len(self.class_names) or 23))
            self.img_size: int = int(checkpoint.get("img_size", 224))
            self.imagenet_mean = list(checkpoint.get("imagenet_mean", [0.485, 0.456, 0.406]))
            self.imagenet_std = list(checkpoint.get("imagenet_std", [0.229, 0.224, 0.225]))
        else:
            state_dict = checkpoint
            self.class_names = []
            self.num_classes = 23
            self.img_size = 224
            self.imagenet_mean = [0.485, 0.456, 0.406]
            self.imagenet_std = [0.229, 0.224, 0.225]

        if not self.class_names:
            cn_path = Path(class_names_path)
            if cn_path.exists():
                self.class_names = json.loads(cn_path.read_text(encoding="utf-8"))
                self.num_classes = len(self.class_names)

        model = models.resnet18(weights=None)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, self.num_classes),
        )
        model.load_state_dict(state_dict)
        model.eval()
        self.model = model

        self.transform = transforms.Compose(
            [
                transforms.Resize((self.img_size, self.img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=self.imagenet_mean, std=self.imagenet_std),
            ]
        )
        self._detector = None

    def _get_detector(self):
        """Lazy-load and cache Faster R-CNN MobileNetV3-Large FPN (800px) on CPU."""
        if self._detector is None:
            self._detector = get_object_detector()
        return self._detector

    def auto_crop_traffic_object(
        self,
        pil_image: Image.Image,
        traffic_light_threshold: float = 0.25,
        stop_sign_threshold: float = 0.35,
        vehicle_threshold: float = 0.65,
    ) -> Dict[str, Any]:
        """Detect and tightly crop the primary traffic object using Faster R-CNN FPN + CLAHE fallback."""
        return auto_crop_traffic_object(
            pil_image=pil_image,
            detector=self._get_detector(),
            traffic_light_threshold=traffic_light_threshold,
            stop_sign_threshold=stop_sign_threshold,
            vehicle_threshold=vehicle_threshold,
        )

    def predict_image(
        self,
        image: Union[str, Path, Image.Image],
        top_k: int = 5,
        region_mode: str = "Full Frame",
        auto_crop: bool = True,
    ) -> Dict[str, Any]:
        """Classify a traffic image (auto-cropped via Faster R-CNN FPN by default) and return top-1 + top-5."""
        if isinstance(image, (str, Path)):
            pil_img = Image.open(image).convert("RGB")
        elif isinstance(image, Image.Image):
            pil_img = image.convert("RGB")
        else:
            raise TypeError(f"Unsupported image input type: {type(image)}")

        if region_mode != "Full Frame":
            region_img = crop_region(pil_img, region_mode=region_mode)
            if auto_crop:
                crop_info = self.auto_crop_traffic_object(region_img)
            else:
                crop_info = {
                    "annotated_frame": region_img.copy(),
                    "cropped_image": region_img.copy(),
                    "detected": False,
                    "bbox": None,
                    "detector_label": None,
                    "detector_score": 0.0,
                }
        elif auto_crop:
            crop_info = self.auto_crop_traffic_object(pil_img)
        else:
            crop_info = {
                "annotated_frame": pil_img.copy(),
                "cropped_image": pil_img.copy(),
                "detected": False,
                "bbox": None,
                "detector_label": None,
                "detector_score": 0.0,
            }

        focused_img = crop_info["cropped_image"]
        tensor = self.transform(focused_img).unsqueeze(0)
        with self.torch.no_grad():
            logits = self.model(tensor)
            probs = self.torch.softmax(logits, dim=1)[0].cpu().numpy().astype(float)

        prob_sum = float(np.sum(probs))
        if prob_sum > 0:
            probs = probs / prob_sum

        # Horizontal & vertical traffic light HSV lamp color verification
        if (
            crop_info.get("detected")
            and crop_info.get("detector_label") == "traffic light"
        ):
            verified = _verify_traffic_light_color(
                focused_img, detector_score=float(crop_info.get("detector_score", 0.5))
            )
            if verified is not None and verified[0] in self.class_names:
                v_cls, v_conf = verified
                v_idx = self.class_names.index(v_cls)
                target_conf = max(v_conf, float(probs[v_idx]))
                target_conf = min(0.9999, target_conf)
                other_mask = np.ones(len(probs), dtype=bool)
                other_mask[v_idx] = False
                other_sum = float(np.sum(probs[other_mask]))
                rem = 1.0 - target_conf
                if other_sum > 0:
                    probs[other_mask] = probs[other_mask] * (rem / other_sum)
                else:
                    probs[other_mask] = rem / max(1, len(probs) - 1)
                probs[v_idx] = target_conf

        top_indices = np.argsort(-probs)[: min(top_k, len(self.class_names))]
        top5 = [
            {
                "class_name": str(self.class_names[idx]),
                "probability": float(probs[idx]),
            }
            for idx in top_indices
        ]

        best_idx = int(top_indices[0])
        pred_cls_name = str(self.class_names[best_idx])
        pred_conf = float(probs[best_idx])

        # Label the green bounding box with the fine-grained ResNet-18 class
        base_for_annot = crop_region(pil_img, region_mode=region_mode) if region_mode != "Full Frame" else pil_img
        if crop_info["detected"] and crop_info["bbox"] is not None:
            annotated_out = _draw_bbox_annotation(
                base_for_annot,
                crop_info["bbox"],
                f"{pred_cls_name} {pred_conf * 100:.0f}%",
            )
        else:
            annotated_out = crop_info["annotated_frame"]

        return {
            "predicted_class": pred_cls_name,
            "confidence": pred_conf,
            "top5": top5,
            "all_probabilities": {
                str(self.class_names[i]): float(probs[i])
                for i in range(len(self.class_names))
            },
            "region_mode": region_mode,
            "focused_image": focused_img,
            "cropped_image": focused_img,
            "annotated_frame": annotated_out,
            "auto_crop_detected": crop_info["detected"],
            "crop_source": crop_info.get("crop_source", "manual"),
            "detector_label": crop_info["detector_label"],
            "detector_score": crop_info["detector_score"],
            "bbox": crop_info["bbox"],
        }

    def predict(
        self,
        image: Union[str, Path, Image.Image],
        top_k: int = 5,
        region_mode: str = "Full Frame",
        auto_crop: bool = True,
    ) -> Dict[str, Any]:
        """Alias for predict_image() for backwards compatibility."""
        return self.predict_image(
            image=image, top_k=top_k, region_mode=region_mode, auto_crop=auto_crop
        )

    def predict_video(
        self,
        video_path: Union[str, Path],
        sample_fps: float = 1.0,
        max_frames: int = 30,
        region_mode: str = "Full Frame",
        auto_crop: bool = True,
    ) -> Dict[str, Any]:
        """Sample frames from a traffic video via OpenCV, auto-crop traffic objects, and run ResNet-18.

        Samples `sample_fps` frames per second (up to `max_frames` total for fast CPU inference),
        runs Faster R-CNN FPN auto-cropping by default before 224x224 resize, identifies the
        highest-confidence detected violation frame (BGR -> RGB), and builds a timeline.
        """
        import cv2

        vpath = Path(video_path)
        if not vpath.exists():
            raise FileNotFoundError(f"Video file not found: {vpath}")

        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            raise ValueError(f"Could not open video file: {vpath}")

        non_violation_classes = {"car", "green_light", "person"}
        timeline: List[Dict[str, Any]] = []
        best_violation: Optional[Dict[str, Any]] = None
        best_overall: Optional[Dict[str, Any]] = None

        try:
            native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if not math.isfinite(native_fps) or native_fps <= 0.0:
                native_fps = 30.0

            effective_sample_fps = max(0.1, float(sample_fps))
            frame_step = max(1, int(round(native_fps / effective_sample_fps)))

            frame_idx = 0
            sampled_count = 0

            while sampled_count < max_frames:
                ret, frame_bgr = cap.read()
                if not ret:
                    break

                if frame_idx % frame_step == 0:
                    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                    pil_frame = Image.fromarray(frame_rgb)
                    pred = self.predict_image(
                        pil_frame,
                        top_k=5,
                        region_mode=region_mode,
                        auto_crop=auto_crop,
                    )
                    ts_sec = round(frame_idx / native_fps, 2)

                    timeline.append(
                        {
                            "timestamp_sec": ts_sec,
                            "predicted_class": pred["predicted_class"],
                            "confidence": pred["confidence"],
                        }
                    )

                    candidate = {
                        "predicted_class": pred["predicted_class"],
                        "confidence": pred["confidence"],
                        "best_frame": pred["annotated_frame"],
                        "annotated_frame": pred["annotated_frame"],
                        "cropped_image": pred["cropped_image"],
                        "auto_crop_detected": pred["auto_crop_detected"],
                        "crop_source": pred.get("crop_source", "manual"),
                        "detector_label": pred["detector_label"],
                        "detector_score": pred["detector_score"],
                        "best_timestamp_sec": ts_sec,
                        "top5": pred["top5"],
                        "all_probabilities": pred["all_probabilities"],
                    }

                    if (
                        best_overall is None
                        or candidate["confidence"] > best_overall["confidence"]
                    ):
                        best_overall = candidate

                    if candidate["predicted_class"] not in non_violation_classes:
                        if (
                            best_violation is None
                            or candidate["confidence"] > best_violation["confidence"]
                        ):
                            best_violation = candidate

                    sampled_count += 1

                frame_idx += 1
        finally:
            cap.release()

        if best_overall is None:
            raise ValueError(f"No readable frames found in video: {vpath}")

        # Prefer highest-confidence regulatory/vehicle violation if confidently detected
        chosen = (
            best_violation
            if (best_violation is not None and best_violation["confidence"] >= 0.40)
            else best_overall
        )

        return {
            "predicted_class": chosen["predicted_class"],
            "confidence": chosen["confidence"],
            "best_frame": chosen["best_frame"],
            "annotated_frame": chosen["annotated_frame"],
            "cropped_image": chosen["cropped_image"],
            "auto_crop_detected": chosen["auto_crop_detected"],
            "crop_source": chosen.get("crop_source", "manual"),
            "detector_label": chosen["detector_label"],
            "detector_score": chosen["detector_score"],
            "best_timestamp_sec": chosen["best_timestamp_sec"],
            "top5": chosen["top5"],
            "all_probabilities": chosen["all_probabilities"],
            "timeline": timeline,
            "frames_sampled": len(timeline),
            "video_fps": round(native_fps, 2),
            "region_mode": region_mode,
        }


_ANN_MODEL_CACHE: Dict[str, Any] = {}
_PREPROCESSOR_CACHE: Dict[str, Dict[str, Any]] = {}


def load_tabular_artifacts(
    models_dir: Union[str, Path] = MODELS_DIR,
    force_reload: bool = False,
    model_filename: str = DEFAULT_ANN_MODEL_FILENAME,
    preprocessor_filename: str = DEFAULT_PREPROCESSOR_FILENAME,
) -> Tuple[Any, Dict[str, Any]]:
    """Load and cache Part 2 Keras ANN model and fitted 159-feature preprocessor."""
    import tensorflow as tf

    mdir = Path(models_dir).resolve()
    key = f"{mdir}|{model_filename}|{preprocessor_filename}"

    if force_reload or key not in _ANN_MODEL_CACHE:
        ann_path = mdir / model_filename
        if not ann_path.exists():
            raise FileNotFoundError(f"Tabular ANN model not found: {ann_path}")
        _ANN_MODEL_CACHE[key] = tf.keras.models.load_model(ann_path)

    if force_reload or key not in _PREPROCESSOR_CACHE:
        prep_path = mdir / preprocessor_filename
        if not prep_path.exists():
            raise FileNotFoundError(f"Preprocessor pickle not found: {prep_path}")
        _PREPROCESSOR_CACHE[key] = joblib.load(prep_path)

    return _ANN_MODEL_CACHE[key], _PREPROCESSOR_CACHE[key]


def _normalize_day_of_week(val: Any) -> float:
    if isinstance(val, (int, float, np.integer, np.floating)):
        return float(int(val) % 7)
    if isinstance(val, str):
        s = val.strip().lower()
        if s in DAY_NAME_TO_INT:
            return float(DAY_NAME_TO_INT[s])
        try:
            return float(int(s) % 7)
        except ValueError:
            pass
    return 2.0  # Wednesday default


def bridge_vision_to_tabular(
    predicted_class: str,
    user_context: Optional[Dict[str, Any]] = None,
    models_dir: Union[str, Path] = MODELS_DIR,
    model_filename: str = DEFAULT_ANN_MODEL_FILENAME,
    preprocessor_filename: str = DEFAULT_PREPROCESSOR_FILENAME,
) -> Dict[str, Any]:
    """Bridge Part 1 visual detection to Part 2 Montgomery County tabular attributes & predict severity.

    Args:
        predicted_class: Top-1 class label predicted by VisionClassifier (23 classes).
        user_context: Situational stop context dict (Belts, Alcohol, Work Zone, Hour, DayOfWeek,
            SubAgency, Color, Year, State, Commercial Vehicle, HAZMAT, Month, Make, Race, Gender, etc.).
        models_dir: Path to models/ containing best_ann_v2.keras and preprocessor_v2.pkl.
        model_filename: Keras model filename inside models_dir (defaults to v2).
        preprocessor_filename: Preprocessor pickle filename inside models_dir (defaults to v2).

    Returns:
        Dict with:
            - predicted_class_id (int: 0..3)
            - predicted_label (str)
            - class_probabilities (dict[str, float], sums to 1.0)
            - mapped_features (dict[str, Any], exact traffic stop record passed to preprocessor)
            - bridge_summary (dict[str, str], semantic mapping metadata)
    """
    ctx = dict(user_context or {})
    mapping = _get_visual_mapping(predicted_class)
    is_heavy = predicted_class.strip().lower() in {"truck", "bus"}

    hour = float(ctx.get("Hour", 14))
    hour = max(0.0, min(23.0, hour))
    is_night = 1.0 if (hour >= 20.0 or hour < 6.0) else 0.0

    dow = _normalize_day_of_week(ctx.get("DayOfWeek", 2))
    is_weekend = 1.0 if dow >= 5.0 else 0.0

    state = str(ctx.get("State", "MD"))

    mapped_features: Dict[str, Any] = {
        # Semantic Bridge populated attributes (from Part 1 Vision output)
        "Violation Type": mapping["Violation Type"],
        "VehicleType": mapping["VehicleType"],
        "Description": mapping["Description"],
        "Charge": mapping["Charge"],
        # Temporal features (numeric, used directly by preprocessing.py)
        "Month": float(ctx.get("Month", 6)),
        "DayOfWeek": dow,
        "IsWeekend": is_weekend,
        "Hour": hour,
        "IsNight": is_night,
        # Situational & Vehicle Context (from UI / caller)
        "Belts": str(ctx.get("Belts", "No")),
        "Alcohol": str(ctx.get("Alcohol", "No")),
        "Work Zone": str(ctx.get("Work Zone", "No")),
        "SubAgency": str(ctx.get("SubAgency", "4th District, Wheaton")),
        "Color": str(ctx.get("Color", "BLACK")),
        "Year": int(ctx.get("Year", 2018)),
        "State": state,
        "Driver State": str(ctx.get("Driver State", state)),
        "DL State": str(ctx.get("DL State", state)),
        "Commercial Vehicle": str(
            ctx.get("Commercial Vehicle", "Yes" if is_heavy else "No")
        ),
        "Commercial License": str(
            ctx.get("Commercial License", "Yes" if is_heavy else "No")
        ),
        "HAZMAT": str(ctx.get("HAZMAT", "No")),
        # Realistic Montgomery County defaults for remaining schema columns
        "Article": str(ctx.get("Article", "Transportation Article")),
        "Arrest Type": str(ctx.get("Arrest Type", "A - Marked Patrol")),
        "Make": str(ctx.get("Make", "HONDA")),
        "Race": str(ctx.get("Race", "WHITE")),
        "Gender": str(ctx.get("Gender", "M")),
        "Latitude": float(ctx.get("Latitude", 39.0458)),
        "Longitude": float(ctx.get("Longitude", -77.0947)),
    }

    # Allow explicit override if Date Of Stop / Time Of Stop was passed directly
    if "Date Of Stop" in ctx and ctx["Date Of Stop"]:
        mapped_features["Date Of Stop"] = ctx["Date Of Stop"]
    if "Time Of Stop" in ctx and ctx["Time Of Stop"]:
        mapped_features["Time Of Stop"] = ctx["Time Of Stop"]

    model, preprocessor = load_tabular_artifacts(
        models_dir=models_dir,
        model_filename=model_filename,
        preprocessor_filename=preprocessor_filename,
    )
    X_row = transform_raw_record(mapped_features, preprocessor)

    probs = model.predict(X_row, verbose=0)[0].astype(float)
    prob_sum = float(np.sum(probs))
    if prob_sum > 0:
        probs = probs / prob_sum

    class_names = preprocessor["class_names"]
    pred_id = int(np.argmax(probs))
    pred_label = str(class_names[pred_id])
    class_probs = {
        str(class_names[i]): float(probs[i]) for i in range(len(class_names))
    }

    return {
        "predicted_class_id": pred_id,
        "predicted_label": pred_label,
        "class_probabilities": class_probs,
        "mapped_features": mapped_features,
        "bridge_summary": {
            "visual_class": predicted_class,
            "Violation Type": mapping["Violation Type"],
            "VehicleType": mapping["VehicleType"],
            "Description": mapping["Description"],
            "Charge": mapping["Charge"],
            "RiskRationale": mapping["RiskRationale"],
        },
    }


class MultimodalTrafficPipeline:
    """End-to-end multimodal inference pipeline combining Part 1 Vision + Part 2 Tabular ANN."""

    def __init__(
        self,
        models_dir: Union[str, Path] = MODELS_DIR,
        ann_model_filename: str = DEFAULT_ANN_MODEL_FILENAME,
        preprocessor_filename: str = DEFAULT_PREPROCESSOR_FILENAME,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.ann_model_filename = ann_model_filename
        self.preprocessor_filename = preprocessor_filename
        self.vision = VisionClassifier(
            checkpoint_path=self.models_dir / "best_resnet18.pth",
            class_names_path=self.models_dir / "class_names.json",
        )
        self.ann_model, self.preprocessor = load_tabular_artifacts(
            models_dir=self.models_dir,
            model_filename=self.ann_model_filename,
            preprocessor_filename=self.preprocessor_filename,
        )

    def run(
        self,
        image: Union[str, Path, Image.Image],
        user_context: Optional[Dict[str, Any]] = None,
        override_visual_class: Optional[str] = None,
        region_mode: str = "Full Frame",
    ) -> Dict[str, Any]:
        """Execute Image -> VisionClassifier -> Semantic Bridge -> Tabular ANN."""
        vision_result = self.vision.predict_image(
            image, top_k=5, region_mode=region_mode
        )
        active_class = override_visual_class or vision_result["predicted_class"]
        severity_result = bridge_vision_to_tabular(
            predicted_class=active_class,
            user_context=user_context,
            models_dir=self.models_dir,
            model_filename=self.ann_model_filename,
            preprocessor_filename=self.preprocessor_filename,
        )
        return {
            "vision": vision_result,
            "bridge": severity_result["bridge_summary"],
            "severity": {
                "predicted_class_id": severity_result["predicted_class_id"],
                "predicted_label": severity_result["predicted_label"],
                "class_probabilities": severity_result["class_probabilities"],
            },
            "mapped_features": severity_result["mapped_features"],
        }


def _load_bold_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\calibrib.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def generate_sample_images(out_dir: Union[str, Path] = SAMPLE_IMAGES_DIR) -> Dict[str, Path]:
    """Generate 4 clean, high-contrast test images for instant live demonstration."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    size = 256
    created: Dict[str, Path] = {}

    # 1. Red Traffic Light (realistic cropped traffic signal box)
    img = Image.new("RGB", (size, size), (195, 212, 226))
    draw = ImageDraw.Draw(img)
    # Subtle sky gradient & pole
    draw.rectangle([118, 224, 138, 256], fill=(70, 75, 80))
    # Dark housing box with rounded look
    draw.rounded_rectangle([72, 16, 184, 232], radius=16, fill=(28, 30, 34), outline=(12, 12, 14), width=4)
    # Visors / lamp recesses
    # Red lamp (BRIGHT ON with glow halo)
    draw.ellipse([88, 26, 168, 106], fill=(120, 12, 12))
    draw.ellipse([96, 34, 160, 98], fill=(255, 28, 28))
    draw.ellipse([110, 46, 136, 70], fill=(255, 165, 165))
    # Amber lamp (OFF)
    draw.ellipse([96, 106, 160, 170], fill=(58, 46, 18), outline=(18, 18, 20), width=3)
    # Green lamp (OFF)
    draw.ellipse([96, 174, 160, 224], fill=(18, 44, 28), outline=(18, 18, 20), width=3)
    p1 = out / "red_light_sample.png"
    img.save(p1)
    created["red_light_sample.png"] = p1

    # 2. STOP Sign (crisp red octagon with white inner border and bold STOP text)
    img = Image.new("RGB", (size, size), (210, 222, 232))
    draw = ImageDraw.Draw(img)
    cx, cy = size // 2, size // 2

    def octagon_pts(radius: float) -> List[Tuple[float, float]]:
        pts = []
        for i in range(8):
            ang = math.radians(22.5 + i * 45)
            pts.append((cx + radius * math.cos(ang), cy + radius * math.sin(ang)))
        return pts

    draw.polygon(octagon_pts(112), fill=(210, 20, 25))
    draw.polygon(octagon_pts(104), fill=(255, 255, 255))
    draw.polygon(octagon_pts(97), fill=(208, 18, 24))
    font_stop = _load_bold_font(62)
    bbox = draw.textbbox((0, 0), "STOP", font=font_stop)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((cx - tw / 2 - bbox[0], cy - th / 2 - bbox[1]), "STOP", fill=(255, 255, 255), font=font_stop)
    p2 = out / "stop_sign_sample.png"
    img.save(p2)
    created["stop_sign_sample.png"] = p2

    # 3. Speed Limit 80 Sign (classic circular red-ring sign with crisp white disk and bold "80")
    img = Image.new("RGB", (size, size), (208, 218, 226))
    draw = ImageDraw.Draw(img)
    draw.ellipse([16, 16, 240, 240], fill=(225, 20, 24), outline=(160, 15, 18), width=3)
    draw.ellipse([44, 44, 212, 212], fill=(250, 250, 250))
    font_80 = _load_bold_font(96)
    bbox = draw.textbbox((0, 0), "80", font=font_80)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((cx - tw / 2 - bbox[0], cy - th / 2 - bbox[1]), "80", fill=(18, 18, 18), font=font_80)
    p3 = out / "speed_limit_80_sample.png"
    img.save(p3)
    created["speed_limit_80_sample.png"] = p3

    # 4. Motorcycle with rider (realistic roadway crop composition)
    img = Image.new("RGB", (size, size), (148, 152, 156))
    draw = ImageDraw.Draw(img)
    # Textured asphalt roadway + faint lane marking
    draw.rectangle([0, 0, size, 88], fill=(176, 188, 198))
    draw.rectangle([0, 88, size, size], fill=(92, 95, 100))
    draw.line([(0, 120), (size, 120)], fill=(190, 190, 185), width=3)
    # Shadow under motorcycle
    draw.ellipse([36, 204, 224, 226], fill=(48, 50, 54))
    # Rear and front spoked wheels
    for wx in (76, 182):
        draw.ellipse([wx - 34, 150, wx + 34, 218], fill=(18, 18, 20))
        draw.ellipse([wx - 23, 161, wx + 23, 207], fill=(135, 138, 144))
        for deg in range(0, 180, 30):
            rad = math.radians(deg)
            dx, dy = int(22 * math.cos(rad)), int(22 * math.sin(rad))
            draw.line([(wx - dx, 184 - dy), (wx + dx, 184 + dy)], fill=(45, 48, 52), width=2)
        draw.ellipse([wx - 7, 177, wx + 7, 191], fill=(35, 38, 42))
    # Frame, exhaust, engine, fork
    draw.line([(60, 188), (126, 176)], fill=(185, 190, 196), width=7)
    draw.polygon([(94, 144), (148, 142), (154, 182), (104, 184)], fill=(38, 40, 44))
    draw.line([(182, 184), (150, 104)], fill=(58, 62, 68), width=7)
    draw.line([(76, 184), (114, 160)], fill=(52, 54, 58), width=6)
    # Curved sport tank, fairing & headlight
    draw.polygon([(112, 126), (156, 118), (164, 142), (114, 146)], fill=(25, 28, 34))
    draw.polygon([(152, 108), (180, 118), (174, 144), (150, 136)], fill=(195, 24, 30))
    draw.ellipse([172, 116, 186, 130], fill=(252, 246, 200))
    # Rider silhouette (dark riding jacket, bent leg on footpeg, arms to handlebars, helmet)
    draw.polygon([(92, 128), (124, 130), (132, 162), (110, 166)], fill=(34, 42, 58))  # thigh/jeans
    draw.line([(118, 158), (116, 186)], fill=(26, 28, 34), width=11)  # lower leg + boot
    draw.polygon([(82, 74), (118, 74), (128, 130), (88, 132)], fill=(26, 28, 32))  # torso jacket
    draw.line([(114, 86), (148, 108)], fill=(30, 32, 36), width=10)  # arm gripping handlebar
    draw.ellipse([90, 36, 124, 72], fill=(28, 30, 36), outline=(14, 14, 18), width=2)  # helmet
    draw.polygon([(110, 46), (125, 48), (124, 60), (110, 58)], fill=(175, 200, 220))  # helmet visor
    p4 = out / "motorcycle_sample.png"
    img.save(p4)
    created["motorcycle_sample.png"] = p4

    return created


if __name__ == "__main__":
    files = generate_sample_images()
    print("Generated sample images:", {k: str(v) for k, v in files.items()})
