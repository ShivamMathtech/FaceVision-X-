from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

BBox = Tuple[int, int, int, int]


@dataclass
class FaceDetection:
    bbox: BBox
    confidence: float
    crop: np.ndarray


class HaarFaceDetector:
    """Offline face detector using OpenCV's bundled Haar cascade."""

    def __init__(
        self,
        scale_factor: float = 1.1,
        min_neighbors: int = 5,
        min_face_size: int = 60,
    ) -> None:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.detector = cv2.CascadeClassifier(cascade_path)
        if self.detector.empty():
            raise RuntimeError("Could not load OpenCV Haar face detector.")
        self.scale_factor = scale_factor
        self.min_neighbors = min_neighbors
        self.min_face_size = min_face_size

    def detect(self, frame_bgr: np.ndarray) -> List[FaceDetection]:
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        boxes = self.detector.detectMultiScale(
            gray,
            scaleFactor=self.scale_factor,
            minNeighbors=self.min_neighbors,
            minSize=(self.min_face_size, self.min_face_size),
        )

        results: List[FaceDetection] = []
        h, w = frame_bgr.shape[:2]
        for x, y, bw, bh in boxes:
            pad_x = int(bw * 0.08)
            pad_y = int(bh * 0.10)
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(w, x + bw + pad_x)
            y2 = min(h, y + bh + pad_y)
            crop = frame_bgr[y1:y2, x1:x2].copy()
            # Haar does not expose confidence; use a conservative pseudo-score.
            confidence = min(0.99, 0.70 + min(bw, bh) / max(h, w) * 0.5)
            results.append(FaceDetection((x1, y1, x2 - x1, y2 - y1), confidence, crop))
        return results
