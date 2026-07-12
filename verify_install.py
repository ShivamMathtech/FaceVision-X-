from pathlib import Path
import tempfile

import cv2
import numpy as np
import pandas as pd
import streamlit
from PIL import Image

from core.database import FaceDatabase
from core.detector import HaarFaceDetector
from core.tracker import CentroidTracker


def main() -> None:
    test_db = Path(tempfile.gettempdir()) / "facevision_verify.db"
    test_db.unlink(missing_ok=True)

    db = FaceDatabase(test_db)
    detector = HaarFaceDetector()
    tracker = CentroidTracker()
    tracks = tracker.update([(10, 10, 80, 80)])

    assert db.stats()["people"] == 0
    assert not detector.detector.empty()
    assert len(tracks) == 1

    test_db.unlink(missing_ok=True)
    print("FaceVision X installation check passed.")
    print(f"OpenCV: {cv2.__version__}")
    print(f"NumPy: {np.__version__}")
    print(f"Pandas: {pd.__version__}")
    print(f"Streamlit: {streamlit.__version__}")


if __name__ == "__main__":
    main()
