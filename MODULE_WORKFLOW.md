# Module Working Procedure

## 1. Detection

Input image or video frame → grayscale conversion → histogram equalization → Haar face detector → padded face crop.

## 2. Enrollment

Detected face crop → quality analysis → offline descriptor extraction → descriptor stored in SQLite → face crop saved in `data/faces/`.

## 3. Recognition

Detected face crop → descriptor extraction → cosine similarity against all enrolled descriptors → threshold decision → result logged.

## 4. Tracking

Frame detections → centroid calculation → distance matrix → nearest valid assignment → stable track ID → missing-track timeout.

## 5. Retrieval

Query face → descriptor → similarity ranking → top-k gallery results.

## 6. Segmentation

Detected bounding box → expanded rectangle → GrabCut foreground estimation → binary mask → overlay and isolated foreground output.

## 7. Liveness / Spoofing

Face crop sequence → frame-to-frame motion score + frequency texture score + sharpness score → heuristic risk label.

## 8. Quality

Face crop → brightness + contrast + Laplacian sharpness + minimum face size → overall quality score and recommendations.

## 9. Logging

Enrollment, recognition, tracking, retrieval, segmentation, liveness checks and alerts are stored in SQLite and can be exported as CSV.
