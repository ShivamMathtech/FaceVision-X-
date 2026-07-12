from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import cv2

from core.pipeline import FacePipeline


def process_video(
    input_path: Path,
    output_path: Path,
    pipeline: FacePipeline,
    enable_recognition: bool = True,
    enable_tracking: bool = True,
    progress_callback: Optional[Callable[[float], None]] = None,
) -> dict:
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise RuntimeError("Could not open input video.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 24.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1

    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create output video.")

    processed = 0
    face_observations = 0
    unique_track_ids = set()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        annotated, results = pipeline.process_frame(
            frame,
            enable_recognition=enable_recognition,
            enable_tracking=enable_tracking,
        )
        writer.write(annotated)
        processed += 1
        face_observations += len(results)
        unique_track_ids.update(item.track_id for item in results if item.track_id is not None)
        if progress_callback and processed % 5 == 0:
            progress_callback(min(processed / total, 1.0))

    cap.release()
    writer.release()
    if progress_callback:
        progress_callback(1.0)

    return {
        "frames": processed,
        "face_observations": face_observations,
        "unique_tracks": len(unique_track_ids),
        "fps": fps,
        "output_path": str(output_path),
    }
