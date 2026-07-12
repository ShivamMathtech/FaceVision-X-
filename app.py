from __future__ import annotations

import io
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from config import APP_NAME, DEFAULT_MATCH_THRESHOLD, EXPORTS_DIR
from core.database import FaceDatabase
from core.descriptors import extract_descriptor
from core.detector import HaarFaceDetector
from core.liveness import LivenessAnalyzer
from core.pipeline import FacePipeline
from core.quality import analyze_face_quality
from core.recognition import rank_matches, recognize
from core.segmentation import overlay_mask, segment_face
from utils.io import save_uploaded_file, uploaded_image_to_bgr
from utils.video import process_video


st.set_page_config(
    page_title="FaceVision X",
    page_icon="◉",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --bg: #07111f;
        --panel: #0c1929;
        --panel2: #0f2237;
        --line: #1c3854;
        --text: #e8f2ff;
        --muted: #8da5bf;
        --blue: #2f80ff;
        --green: #39e37d;
        --amber: #ffb547;
    }
    .stApp { background: linear-gradient(135deg, #06101d 0%, #081827 50%, #06111d 100%); color: var(--text); }
    [data-testid="stSidebar"] { background: #06101c; border-right: 1px solid var(--line); }
    [data-testid="stMetric"] {
        background: linear-gradient(145deg, #0d1d30, #0b1726);
        border: 1px solid #1c3957;
        border-radius: 14px;
        padding: 14px 16px;
        box-shadow: 0 8px 24px rgba(0,0,0,.18);
    }
    .hero {
        padding: 18px 22px;
        border: 1px solid #1d3d5f;
        border-radius: 16px;
        background: linear-gradient(120deg, rgba(47,128,255,.16), rgba(44,222,159,.06));
        margin-bottom: 14px;
    }
    .hero h1 { margin: 0; font-size: 30px; }
    .hero p { color: #9db2c8; margin: 6px 0 0; }
    .panel {
        border: 1px solid #1d3955;
        border-radius: 14px;
        padding: 14px;
        background: rgba(11,26,42,.86);
    }
    .badge-live { color: #40e67f; font-weight: 700; }
    .small-muted { color: #8da5bf; font-size: 13px; }
    .warning-box {
        border-left: 4px solid #ffb547;
        background: rgba(255,181,71,.08);
        padding: 10px 14px;
        border-radius: 8px;
        color: #d8e5f3;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_services():
    db = FaceDatabase()
    detector = HaarFaceDetector()
    liveness = LivenessAnalyzer()
    return db, detector, liveness


db, detector, liveness = get_services()

st.sidebar.markdown("## ◉ FaceVision **X**")
st.sidebar.caption("AI Vision Master Suite · Local Demo")
page = st.sidebar.radio(
    "Workspace",
    [
        "Dashboard",
        "Enroll Identity",
        "Recognition",
        "Face Tracking",
        "Face Retrieval",
        "Segmentation",
        "Liveness / Spoofing",
        "Face Quality",
        "People Database",
        "Operations Logs",
        "System Settings",
    ],
)

st.sidebar.markdown("---")
st.sidebar.markdown("**Privacy mode:** Local processing")
st.sidebar.caption("No cloud upload is performed by this application.")
st.sidebar.markdown(
    '<div class="warning-box">Use only with informed consent. This demo is not suitable for covert surveillance, policing, or high-stakes access control.</div>',
    unsafe_allow_html=True,
)


def hero(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def show_detection_preview(image_bgr: np.ndarray, recognize_faces: bool = False, threshold: float = DEFAULT_MATCH_THRESHOLD):
    pipeline = FacePipeline(db, threshold=threshold)
    annotated, results = pipeline.process_frame(
        image_bgr, enable_recognition=recognize_faces, enable_tracking=False
    )
    st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
    return results


def get_single_face(image_bgr: np.ndarray):
    faces = detector.detect(image_bgr)
    if not faces:
        st.error("No face was detected. Use a clear, front-facing image.")
        return None
    if len(faces) > 1:
        st.warning("Multiple faces detected. The largest face will be used.")
    return max(faces, key=lambda item: item.bbox[2] * item.bbox[3])


if page == "Dashboard":
    hero("FaceVision X — Master Console", "Recognition, tracking, retrieval, segmentation, liveness and biometric data operations in one local workspace.")
    stats = db.stats()
    events = db.list_events(100)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Enrolled identities", stats["people"])
    c2.metric("Recognition events", stats["recognitions"])
    c3.metric("All operations", stats["events"])
    c4.metric("Security alerts", stats["alerts"])
    c5.metric("System status", "Online", "Local")

    left, right = st.columns([1.55, 1])
    with left:
        st.subheader("Live image analysis")
        source = st.radio("Input", ["Camera snapshot", "Upload image"], horizontal=True)
        uploaded = st.camera_input("Capture frame") if source == "Camera snapshot" else st.file_uploader(
            "Upload JPG/PNG", type=["jpg", "jpeg", "png"], key="dash_upload"
        )
        if uploaded:
            image = uploaded_image_to_bgr(uploaded)
            results = show_detection_preview(image, recognize_faces=True)
            st.caption(f"Faces detected: {len(results)}")

    with right:
        st.subheader("Recent activity")
        if events:
            event_df = pd.DataFrame(events)
            event_df["created_at"] = pd.to_datetime(event_df["created_at"], errors="coerce").dt.strftime("%Y-%m-%d %H:%M:%S")
            st.dataframe(
                event_df[["created_at", "event_type", "person_name", "confidence", "source"]].head(12),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No operations have been logged yet.")

elif page == "Enroll Identity":
    hero("Enroll Identity", "Create a local biometric profile from a clear consented face image.")
    name = st.text_input("Person name")
    external_id = st.text_input("External ID (optional)")
    notes = st.text_area("Notes (optional)")
    source = st.radio("Image source", ["Upload", "Camera"], horizontal=True)
    uploaded = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"]) if source == "Upload" else st.camera_input("Capture enrollment image")

    if uploaded:
        image = uploaded_image_to_bgr(uploaded)
        face = get_single_face(image)
        if face:
            col1, col2 = st.columns([1.4, 1])
            with col1:
                preview = image.copy()
                x, y, w, h = face.bbox
                cv2.rectangle(preview, (x, y), (x + w, y + h), (70, 230, 130), 3)
                st.image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB), use_container_width=True)
            with col2:
                quality = analyze_face_quality(face.crop)
                st.metric("Capture quality", f"{quality['overall']*100:.1f}%")
                st.write(f"Sharpness: {quality['sharpness']:.1f}")
                st.write(f"Brightness: {quality['brightness']:.1f}")
                for item in quality["recommendations"]:
                    st.caption("• " + item)

            if st.button("Enroll face", type="primary", use_container_width=True):
                if not name.strip():
                    st.error("Enter a person name.")
                elif quality["overall"] < 0.30:
                    st.error("Image quality is too low for reliable enrollment.")
                else:
                    try:
                        descriptor = extract_descriptor(face.crop)
                        person_id = db.add_person(name, face.crop, descriptor, external_id, notes)
                        st.success(f"Identity enrolled with database ID {person_id}.")
                    except Exception as exc:
                        st.error(f"Enrollment failed: {exc}")

elif page == "Recognition":
    hero("Face Recognition", "Match detected faces against your local enrolled gallery.")
    threshold = st.slider("Match threshold", 0.50, 0.98, DEFAULT_MATCH_THRESHOLD, 0.01)
    source = st.radio("Image source", ["Upload", "Camera"], horizontal=True)
    uploaded = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"], key="rec_upload") if source == "Upload" else st.camera_input("Capture recognition frame")

    if uploaded:
        image = uploaded_image_to_bgr(uploaded)
        faces = detector.detect(image)
        if not faces:
            st.error("No face detected.")
        else:
            people = db.get_embeddings()
            if not people:
                st.warning("No identities are enrolled. Enroll at least one person first.")
            annotated = image.copy()
            rows = []
            for face in faces:
                descriptor = extract_descriptor(face.crop)
                match = recognize(descriptor, people, threshold)
                x, y, w, h = face.bbox
                color = (65, 225, 120) if match.person_id else (0, 170, 255)
                cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 3)
                cv2.putText(annotated, f"{match.name} {match.score:.1f}%", (x, max(25, y - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, .65, color, 2, cv2.LINE_AA)
                rows.append({"Name": match.name, "Score": round(match.score, 2), "Similarity": round(match.similarity, 4)})
                db.log_event(
                    "RECOGNITION",
                    match.person_id,
                    match.name,
                    match.similarity,
                    "image",
                    {"threshold": threshold},
                )
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), use_container_width=True)
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

elif page == "Face Tracking":
    hero("Face Tracking", "Track multiple faces across an uploaded video and optionally recognize enrolled identities.")
    video = st.file_uploader("Upload MP4/AVI/MOV", type=["mp4", "avi", "mov", "mkv"])
    enable_recognition = st.toggle("Enable recognition", value=True)
    threshold = st.slider("Recognition threshold", 0.50, 0.98, DEFAULT_MATCH_THRESHOLD, 0.01, key="track_threshold")

    if video and st.button("Process video", type="primary"):
        suffix = Path(video.name).suffix or ".mp4"
        input_path = save_uploaded_file(video, suffix)
        output_path = EXPORTS_DIR / f"tracked_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
        pipeline = FacePipeline(db, threshold)
        progress = st.progress(0.0)
        try:
            summary = process_video(
                input_path,
                output_path,
                pipeline,
                enable_recognition=enable_recognition,
                enable_tracking=True,
                progress_callback=progress.progress,
            )
            db.log_event("VIDEO_TRACKING", source=video.name, details=summary)
            st.success("Video processing completed.")
            m1, m2, m3 = st.columns(3)
            m1.metric("Frames", summary["frames"])
            m2.metric("Face observations", summary["face_observations"])
            m3.metric("Unique tracks", summary["unique_tracks"])
            st.video(str(output_path))
            with open(output_path, "rb") as handle:
                st.download_button("Download processed video", handle, output_path.name, "video/mp4")
        except Exception as exc:
            st.error(f"Video processing failed: {exc}")
        finally:
            try:
                input_path.unlink(missing_ok=True)
            except OSError:
                pass

elif page == "Face Retrieval":
    hero("Face Retrieval", "Search the enrolled gallery using a query face and return the closest matches.")
    query = st.file_uploader("Upload query face", type=["jpg", "jpeg", "png"], key="retrieval")
    top_k = st.slider("Number of results", 1, 10, 5)
    if query:
        image = uploaded_image_to_bgr(query)
        face = get_single_face(image)
        if face:
            people = db.get_embeddings()
            if not people:
                st.warning("The gallery is empty.")
            else:
                descriptor = extract_descriptor(face.crop)
                matches = rank_matches(descriptor, people, top_k)
                cols = st.columns(min(5, len(matches)))
                for idx, match in enumerate(matches):
                    with cols[idx % len(cols)]:
                        if match.image_path and Path(match.image_path).exists():
                            st.image(match.image_path, use_container_width=True)
                        st.markdown(f"**{match.name}**")
                        st.caption(f"Similarity: {match.similarity:.4f} · Score: {match.score:.1f}%")
                db.log_event("FACE_RETRIEVAL", source=query.name, details={"top_k": top_k})

elif page == "Segmentation":
    hero("Face Segmentation", "Create a foreground mask around each detected face using local GrabCut segmentation.")
    uploaded = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"], key="seg")
    if uploaded:
        image = uploaded_image_to_bgr(uploaded)
        faces = detector.detect(image)
        if not faces:
            st.error("No face detected.")
        else:
            face = max(faces, key=lambda item: item.bbox[2] * item.bbox[3])
            segmented, mask = segment_face(image, face.bbox)
            overlay = overlay_mask(image, mask)
            c1, c2, c3 = st.columns(3)
            c1.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption="Original", use_container_width=True)
            c2.image(mask, caption="Binary mask", use_container_width=True)
            c3.image(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), caption="Mask overlay", use_container_width=True)
            st.image(cv2.cvtColor(segmented, cv2.COLOR_BGR2RGB), caption="Segmented result", use_container_width=True)
            db.log_event("SEGMENTATION", source=uploaded.name, details={"faces": len(faces)})

elif page == "Liveness / Spoofing":
    hero("Liveness / Spoofing", "Estimate presentation-attack risk using temporal motion and texture heuristics.")
    st.warning("This module is experimental. A single image cannot prove liveness. For production, use active challenges, depth/IR hardware, and audited PAD models.")
    source = st.radio("Input", ["Camera snapshot sequence", "Upload image"], horizontal=True)
    uploaded = st.camera_input("Capture frame. Capture multiple times for motion analysis.") if source == "Camera snapshot sequence" else st.file_uploader(
        "Upload image", type=["jpg", "jpeg", "png"], key="live_upload"
    )
    if st.button("Reset liveness session"):
        liveness.reset()
        st.success("Liveness session reset.")
    if uploaded:
        image = uploaded_image_to_bgr(uploaded)
        face = get_single_face(image)
        if face:
            result = liveness.analyze(face.crop)
            c1, c2 = st.columns([1.3, 1])
            c1.image(cv2.cvtColor(face.crop, cv2.COLOR_BGR2RGB), use_container_width=True)
            with c2:
                st.metric("Liveness score", f"{result.score*100:.1f}%")
                st.metric("Decision", result.label)
                st.progress(float(result.score))
                st.write(f"Motion score: {result.motion_score*100:.1f}%")
                st.write(f"Texture score: {result.texture_score*100:.1f}%")
                for note in result.notes:
                    st.caption("• " + note)
            event = "LIVENESS_ALERT" if result.label == "Presentation risk" else "LIVENESS_CHECK"
            db.log_event(event, confidence=result.score, source=source, details=result.__dict__)

elif page == "Face Quality":
    hero("Face Quality Analysis", "Measure brightness, blur, contrast and crop quality before enrollment or recognition.")
    uploaded = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"], key="quality")
    if uploaded:
        image = uploaded_image_to_bgr(uploaded)
        face = get_single_face(image)
        if face:
            metrics = analyze_face_quality(face.crop)
            c1, c2 = st.columns([1.2, 1])
            c1.image(cv2.cvtColor(face.crop, cv2.COLOR_BGR2RGB), use_container_width=True)
            with c2:
                st.metric("Overall quality", f"{metrics['overall']*100:.1f}%")
                st.progress(float(metrics["overall"]))
                st.write(f"Brightness: {metrics['brightness']:.1f}")
                st.write(f"Contrast: {metrics['contrast']:.1f}")
                st.write(f"Sharpness: {metrics['sharpness']:.1f}")
                for item in metrics["recommendations"]:
                    st.caption("• " + item)

elif page == "People Database":
    hero("People Database", "Review and remove local enrolled identities.")
    people = db.list_people()
    if not people:
        st.info("No identities are enrolled.")
    else:
        for person in people:
            with st.container(border=True):
                c1, c2, c3 = st.columns([1, 3, 1])
                if Path(person["image_path"]).exists():
                    c1.image(person["image_path"], use_container_width=True)
                c2.markdown(f"### {person['name']}")
                c2.write(f"Database ID: {person['id']}")
                c2.write(f"External ID: {person['external_id'] or '—'}")
                c2.caption(person["notes"] or "No notes")
                if c3.button("Delete", key=f"delete_{person['id']}"):
                    db.delete_person(int(person["id"]))
                    st.rerun()

elif page == "Operations Logs":
    hero("Operations Logs", "Audit local enrollment, recognition, tracking, retrieval and security events.")
    limit = st.slider("Rows", 25, 500, 100, 25)
    events = db.list_events(limit)
    if events:
        df = pd.DataFrame(events)
        df["created_at"] = pd.to_datetime(df["created_at"], errors="coerce")
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button(
            "Export logs as CSV",
            df.to_csv(index=False).encode("utf-8"),
            "facevision_logs.csv",
            "text/csv",
        )
    else:
        st.info("No events logged.")

elif page == "System Settings":
    hero("System Settings", "Review runtime, storage, thresholds and privacy controls.")
    st.subheader("Recognition configuration")
    st.slider("Recommended threshold", 0.50, 0.98, DEFAULT_MATCH_THRESHOLD, 0.01, disabled=True)
    st.subheader("Storage")
    st.code(str(db.db_path))
    st.write(f"Export directory: `{EXPORTS_DIR}`")
    st.subheader("Operational boundaries")
    st.markdown(
        """
        - Process images only with informed consent and a legitimate purpose.
        - Do not use the demo to identify strangers, monitor public spaces, or make legal/employment decisions.
        - The included descriptor and liveness modules are lightweight offline demos, not production biometric models.
        - Encrypt the data directory and define a retention policy before real-world use.
        """
    )
