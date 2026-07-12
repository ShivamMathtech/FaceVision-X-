from __future__ import annotations

import tempfile
from pathlib import Path
from typing import BinaryIO

import cv2
import numpy as np
from PIL import Image


def uploaded_image_to_bgr(uploaded_file: BinaryIO) -> np.ndarray:
    image = Image.open(uploaded_file).convert("RGB")
    return cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)


def save_uploaded_file(uploaded_file: BinaryIO, suffix: str) -> Path:
    temp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    temp.write(uploaded_file.getbuffer())
    temp.flush()
    temp.close()
    return Path(temp.name)
