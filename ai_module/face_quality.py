"""Face quality assessment: decides whether a detected face is usable."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List

import cv2
import numpy as np

from ai_module import config
from ai_module.face_detection import DetectedFace


@dataclass
class QualityResult:
    passed: bool
    reasons: List[str] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)


def _crop(frame: np.ndarray, bbox: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    x1, y1 = max(x1, 0), max(y1, 0)
    x2, y2 = min(x2, w), min(y2, h)
    return frame[y1:y2, x1:x2]


def assess_quality(frame: np.ndarray, face: DetectedFace) -> QualityResult:
    reasons: List[str] = []
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = face.bbox
    m = config.QUALITY_EDGE_MARGIN_PX

    # 1. Visibility: is the whole face inside the frame?
    if x1 < m or y1 < m or x2 > w - m or y2 > h - m:
        reasons.append("cut off by frame edge")

    # 2. Size
    if face.width < config.QUALITY_MIN_FACE_PX:
        reasons.append("too small")

    # 3. Detector confidence
    if face.score < config.QUALITY_MIN_DET_SCORE:
        reasons.append("low detection confidence")

    # 4/5. Blur and brightness on a fixed-size grayscale crop,
    # so numbers are comparable between near and far faces.
    crop = _crop(frame, face.bbox)
    blur = 0.0
    brightness = 0.0
    if crop.size == 0:
        reasons.append("empty crop")
    else:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (112, 112))
        blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness = float(gray.mean())
        if blur < config.QUALITY_MIN_BLUR:
            reasons.append("blurry")
        if brightness < config.QUALITY_MIN_BRIGHTNESS:
            reasons.append("too dark")
        elif brightness > config.QUALITY_MAX_BRIGHTNESS:
            reasons.append("too bright")

    # 6. Pose from the 5 landmarks: left eye, right eye, nose, left mouth, right mouth
    le, re, nose = face.landmarks[0], face.landmarks[1], face.landmarks[2]
    eye_dist = float(np.linalg.norm(re - le)) + 1e-6
    eye_mid_x = (le[0] + re[0]) / 2.0
    yaw = abs(float(nose[0] - eye_mid_x)) / eye_dist          # 0 = facing camera
    roll = abs(math.degrees(math.atan2(float(re[1] - le[1]), float(re[0] - le[0]))))
    if yaw > config.QUALITY_MAX_YAW:
        reasons.append("head turned")
    if roll > config.QUALITY_MAX_ROLL_DEG:
        reasons.append("head tilted")

    metrics = {
        "size": float(face.width),
        "score": face.score,
        "blur": blur,
        "brightness": brightness,
        "yaw": yaw,
        "roll": roll,
    }
    return QualityResult(passed=not reasons, reasons=reasons, metrics=metrics)