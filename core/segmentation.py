from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np


def segment_face(frame_bgr: np.ndarray, bbox: Tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    """
    Foreground segmentation around a detected face using GrabCut.
    Returns (visualized_frame, binary_mask).
    """
    h, w = frame_bgr.shape[:2]
    x, y, bw, bh = bbox
    x1 = max(0, x - int(bw * 0.25))
    y1 = max(0, y - int(bh * 0.25))
    x2 = min(w - 1, x + bw + int(bw * 0.25))
    y2 = min(h - 1, y + bh + int(bh * 0.45))

    mask = np.zeros((h, w), np.uint8)
    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)

    rect = (x1, y1, max(2, x2 - x1), max(2, y2 - y1))
    try:
        cv2.grabCut(frame_bgr, mask, rect, bg_model, fg_model, 4, cv2.GC_INIT_WITH_RECT)
        binary = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    except cv2.error:
        binary = np.zeros((h, w), dtype=np.uint8)
        center = (x + bw // 2, y + bh // 2)
        axes = (max(1, int(bw * 0.55)), max(1, int(bh * 0.72)))
        cv2.ellipse(binary, center, axes, 0, 0, 360, 255, -1)

    segmented = cv2.bitwise_and(frame_bgr, frame_bgr, mask=binary)
    return segmented, binary


def overlay_mask(frame_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    overlay = frame_bgr.copy()
    tint = np.zeros_like(frame_bgr)
    tint[:, :, 1] = mask
    return cv2.addWeighted(overlay, 0.72, tint, 0.28, 0)
