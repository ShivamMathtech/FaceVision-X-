from pathlib import Path

APP_NAME = "FaceVision X"
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FACES_DIR = DATA_DIR / "faces"
EXPORTS_DIR = DATA_DIR / "exports"
TEMP_DIR = DATA_DIR / "temp"
DB_PATH = DATA_DIR / "facevision.db"

DEFAULT_MATCH_THRESHOLD = 0.82
DEFAULT_DETECTION_SCALE = 1.1
DEFAULT_MIN_NEIGHBORS = 5
DEFAULT_MIN_FACE_SIZE = 60

for directory in (DATA_DIR, FACES_DIR, EXPORTS_DIR, TEMP_DIR):
    directory.mkdir(parents=True, exist_ok=True)
