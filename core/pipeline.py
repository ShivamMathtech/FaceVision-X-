from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import cv2
import numpy as np

from core.database import FaceDatabase
from core.descriptors import extract_descriptor
from core.detector import HaarFaceDetector
from core.recognition import recognize
from core.tracker import CentroidTracker


@dataclass
class ProcessedFace:
    bbox: tuple[int, int, int, int]
    track_id: int | None
    name: str
    similarity: float
    score: float


class FacePipeline:
    def __init__(self, db: FaceDatabase, threshold: float = 0.82) -> None:
        self.db = db
        self.detector = HaarFaceDetector()
        self.tracker = CentroidTracker()
        self.threshold = threshold

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        enable_recognition: bool = True,
        enable_tracking: bool = True,
    ) -> tuple[np.ndarray, List[ProcessedFace]]:
        detections = self.detector.detect(frame_bgr)
        boxes = [item.bbox for item in detections]
        tracks = self.tracker.update(boxes) if enable_tracking else {}

        people = self.db.get_embeddings() if enable_recognition else []
        output = frame_bgr.copy()
        results: List[ProcessedFace] = []

        for det in detections:
            x, y, w, h = det.bbox
            track_id = None
            if tracks:
                center = np.array([x + w / 2, y + h / 2])
                track_id = min(
                    tracks,
                    key=lambda tid: np.linalg.norm(center - np.array(tracks[tid].centroid)),
                )

            name = "Face"
            similarity = 0.0
            score = 0.0
            if enable_recognition and people:
                descriptor = extract_descriptor(det.crop)
                match = recognize(descriptor, people, threshold=self.threshold)
                name = match.name
                similarity = match.similarity
                score = match.score

            label = name
            if track_id is not None:
                label = f"ID {track_id} | {label}"
            if enable_recognition:
                label += f" | {score:.1f}%"

            color = (76, 224, 120) if name not in ("Unknown", "Face") else (0, 180, 255)
            cv2.rectangle(output, (x, y), (x + w, y + h), color, 2)
            cv2.rectangle(output, (x, max(0, y - 28)), (x + max(180, w), y), color, -1)
            cv2.putText(
                output,
                label,
                (x + 6, max(18, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (5, 12, 20),
                1,
                cv2.LINE_AA,
            )
            results.append(ProcessedFace(det.bbox, track_id, name, similarity, score))
        return output, results
