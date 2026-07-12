from __future__ import annotations

import cv2
import numpy as np


def _normalize_face(face_bgr: np.ndarray, size: int = 96) -> np.ndarray:
    if face_bgr is None or face_bgr.size == 0:
        raise ValueError("Empty face crop.")
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    gray = cv2.equalizeHist(gray)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    return gray.astype(np.float32) / 255.0


def extract_descriptor(face_bgr: np.ndarray) -> np.ndarray:
    """
    Lightweight offline descriptor for demos.

    It combines low-frequency DCT coefficients, block intensity statistics,
    and gradient histograms. It is not a replacement for ArcFace/FaceNet.
    """
    gray = _normalize_face(face_bgr)

    dct = cv2.dct(gray)
    dct_features = dct[:20, :20].flatten()

    # 8x8 block means and standard deviations.
    block_features = []
    for y in range(0, 96, 12):
        for x in range(0, 96, 12):
            block = gray[y:y + 12, x:x + 12]
            block_features.extend([float(block.mean()), float(block.std())])

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    hist = np.zeros(18, dtype=np.float32)
    bins = np.floor(angle / 20).astype(int) % 18
    for idx in range(18):
        hist[idx] = magnitude[bins == idx].sum()

    descriptor = np.concatenate(
        [dct_features.astype(np.float32), np.asarray(block_features, dtype=np.float32), hist]
    )
    descriptor -= descriptor.mean()
    norm = np.linalg.norm(descriptor) + 1e-8
    return (descriptor / norm).astype(np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32).flatten()
    b = np.asarray(b, dtype=np.float32).flatten()
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
    return float(np.dot(a, b) / denom)


def similarity_to_score(similarity: float) -> float:
    """Map cosine similarity to a UI-friendly 0-100 score."""
    score = (similarity + 1.0) * 50.0
    return float(np.clip(score, 0.0, 100.0))
