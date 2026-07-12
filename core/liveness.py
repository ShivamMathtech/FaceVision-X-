from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np


@dataclass
class LivenessResult:
    label: str
    score: float
    motion_score: float
    texture_score: float
    notes: list[str]


class LivenessAnalyzer:
    """
    Experimental passive liveness estimator.

    This is intentionally labeled as a heuristic. It combines temporal motion,
    focus variation, and high-frequency texture. It must not be used as the sole
    control for access, identity, or safety-critical decisions.
    """

    def __init__(self) -> None:
        self.previous_gray: Optional[np.ndarray] = None

    def reset(self) -> None:
        self.previous_gray = None

    def analyze(self, face_bgr: np.ndarray) -> LivenessResult:
        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (128, 128))

        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        fft = np.fft.fftshift(np.fft.fft2(gray.astype(np.float32)))
        spectrum = np.log1p(np.abs(fft))
        center = spectrum[48:80, 48:80].mean()
        outer = (spectrum.mean() * spectrum.size - spectrum[48:80, 48:80].sum()) / (
            spectrum.size - 32 * 32
        )
        texture_score = float(np.clip((outer / (center + 1e-6)) * 1.8, 0.0, 1.0))

        motion_score = 0.0
        notes = []
        if self.previous_gray is not None:
            diff = cv2.absdiff(gray, self.previous_gray)
            motion_score = float(np.clip(diff.mean() / 18.0, 0.0, 1.0))
        else:
            notes.append("Capture more than one frame for motion analysis.")
        self.previous_gray = gray

        focus_score = float(np.clip(lap_var / 500.0, 0.0, 1.0))
        score = 0.45 * motion_score + 0.35 * texture_score + 0.20 * focus_score

        if score >= 0.62:
            label = "Likely live"
        elif score >= 0.38:
            label = "Uncertain"
        else:
            label = "Presentation risk"

        if lap_var < 45:
            notes.append("Low focus or flat display texture detected.")
        if motion_score < 0.08:
            notes.append("Limited natural motion observed.")
        notes.append("Heuristic result only; use challenge-response or depth hardware for production.")
        return LivenessResult(label, float(score), motion_score, texture_score, notes)
