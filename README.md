# FaceVision X — Local Face Operations Suite

FaceVision X is a modular, local-first Python application for demonstrating common face-analysis workflows:

- Face detection
- Local identity enrollment
- Face recognition
- Multi-face video tracking
- Face retrieval / gallery search
- Face foreground segmentation
- Passive liveness / presentation-risk heuristics
- Face image quality analysis
- SQLite people database
- Operations logging and CSV export

## Important limitations

This project is a **research and learning demo**, not a production biometric-security system.

- The bundled recognition descriptor is lightweight and fully offline. It is not ArcFace, FaceNet, or an audited biometric SDK.
- The liveness module uses motion, focus, and texture heuristics. It cannot prove that a person is live.
- Do not use this software for covert surveillance, public-space identification, policing, immigration, credit, employment, or any other high-impact decision.
- Process biometric data only with informed consent and a documented retention policy.

## Architecture

```text
Streamlit UI
  ├── Detector: OpenCV Haar cascade
  ├── Descriptor: DCT + intensity blocks + gradient histogram
  ├── Recognition: cosine similarity and thresholding
  ├── Tracking: centroid-based multi-object tracker
  ├── Retrieval: top-k descriptor ranking
  ├── Segmentation: GrabCut face foreground mask
  ├── Liveness: motion + texture + focus heuristic
  ├── Quality: blur, brightness, contrast and crop size
  └── Storage: SQLite + local face crops + operation logs
```

## Windows setup

1. Install Python 3.10, 3.11, or 3.12.
2. Open PowerShell in this folder.
3. Run:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Or double-click `run_windows.bat`.

## Linux / macOS setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Or:

```bash
chmod +x run_linux.sh
./run_linux.sh
```

## Verify the installation

After installing the requirements, run:

```bash
python verify_install.py
```

A successful setup prints `FaceVision X installation check passed.`

## Recommended workflow

1. Open **Enroll Identity**.
2. Upload or capture a clear face image.
3. Enter the name and enroll.
4. Open **Recognition** and test another image.
5. Open **Face Tracking** to process an MP4.
6. Use **Face Retrieval** to search the enrolled gallery.
7. Review **Operations Logs**.

## Data layout

```text
data/
  facevision.db     # SQLite database
  faces/            # enrolled face crops
  exports/          # processed video exports
  temp/             # temporary files
```

Delete the `data/facevision.db` file and the contents of `data/faces/` to reset all local biometric data.

## Production upgrade path

For a production-grade, consent-based deployment:

- Replace `core/descriptors.py` with an audited embedding model such as ArcFace via ONNX Runtime.
- Replace Haar detection with RetinaFace, SCRFD, or YOLO-face.
- Add encrypted-at-rest storage and key management.
- Add role-based access control and an audit retention policy.
- Add active challenge-response liveness and depth/IR sensors.
- Add calibrated thresholds, evaluation datasets, bias testing, and human review.
- Add explicit consent capture and deletion/export workflows.

## Tests

```bash
python -m unittest discover -s tests
```
