from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

BBox = Tuple[int, int, int, int]


@dataclass
class Track:
    track_id: int
    bbox: BBox
    centroid: Tuple[int, int]
    missing: int = 0
    age: int = 1


class CentroidTracker:
    def __init__(self, max_missing: int = 20, max_distance: float = 120.0) -> None:
        self.max_missing = int(max_missing)
        self.max_distance = float(max_distance)
        self.next_id = 1
        self.tracks: Dict[int, Track] = {}

    @staticmethod
    def _centroid(bbox: BBox) -> Tuple[int, int]:
        x, y, w, h = bbox
        return (int(x + w / 2), int(y + h / 2))

    def update(self, detections: List[BBox]) -> Dict[int, Track]:
        if not detections:
            for track in self.tracks.values():
                track.missing += 1
                track.age += 1
            self._prune()
            return dict(self.tracks)

        det_centroids = np.array([self._centroid(box) for box in detections], dtype=np.float32)

        if not self.tracks:
            for box, center in zip(detections, det_centroids):
                self._register(box, tuple(map(int, center)))
            return dict(self.tracks)

        track_ids = list(self.tracks.keys())
        track_centroids = np.array(
            [self.tracks[tid].centroid for tid in track_ids], dtype=np.float32
        )
        distances = np.linalg.norm(
            track_centroids[:, None, :] - det_centroids[None, :, :], axis=2
        )

        used_tracks = set()
        used_dets = set()
        flat_order = np.argsort(distances, axis=None)
        rows, cols = np.unravel_index(flat_order, distances.shape)

        for row, col in zip(rows, cols):
            if row in used_tracks or col in used_dets:
                continue
            if distances[row, col] > self.max_distance:
                continue
            tid = track_ids[row]
            self.tracks[tid].bbox = detections[col]
            self.tracks[tid].centroid = tuple(map(int, det_centroids[col]))
            self.tracks[tid].missing = 0
            self.tracks[tid].age += 1
            used_tracks.add(row)
            used_dets.add(col)

        for row, tid in enumerate(track_ids):
            if row not in used_tracks:
                self.tracks[tid].missing += 1
                self.tracks[tid].age += 1

        for col, box in enumerate(detections):
            if col not in used_dets:
                self._register(box, tuple(map(int, det_centroids[col])))

        self._prune()
        return dict(self.tracks)

    def _register(self, bbox: BBox, centroid: Tuple[int, int]) -> None:
        self.tracks[self.next_id] = Track(self.next_id, bbox, centroid)
        self.next_id += 1

    def _prune(self) -> None:
        for tid in [tid for tid, tr in self.tracks.items() if tr.missing > self.max_missing]:
            del self.tracks[tid]
