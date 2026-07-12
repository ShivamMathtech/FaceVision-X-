from __future__ import annotations

import cv2
import numpy as np


def analyze_face_quality(face_bgr: np.ndarray) -> dict:
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    brightness = float(gray.mean())
    contrast = float(gray.std())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    h, w = gray.shape[:2]
    size_score = float(np.clip(min(h, w) / 220.0, 0.0, 1.0))
    brightness_score = 1.0 - min(abs(brightness - 128.0) / 128.0, 1.0)
    contrast_score = float(np.clip(contrast / 64.0, 0.0, 1.0))
    sharpness_score = float(np.clip(sharpness / 450.0, 0.0, 1.0))
    overall = 0.25 * size_score + 0.25 * brightness_score + 0.20 * contrast_score + 0.30 * sharpness_score

    return {
        "overall": float(overall),
        "brightness": brightness,
        "contrast": contrast,
        "sharpness": sharpness,
        "size_score": size_score,
        "recommendations": _recommendations(brightness, contrast, sharpness, min(h, w)),
    }


def _recommendations(brightness: float, contrast: float, sharpness: float, size: int) -> list[str]:
    recs = []
    if brightness < 70:
        recs.append("Increase front lighting.")
    elif brightness > 205:
        recs.append("Reduce overexposure.")
    if contrast < 25:
        recs.append("Use more even and higher-contrast lighting.")
    if sharpness < 60:
        recs.append("Hold the camera steady and improve focus.")
    if size < 90:
        recs.append("Move closer to the camera.")
    if not recs:
        recs.append("Capture quality is suitable for this demo.")
    return recs
