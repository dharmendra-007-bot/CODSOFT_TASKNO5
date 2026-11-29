from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import streamlit as st


MAX_IMAGE_SIZE = 20 * 1024 * 1024
MAX_VIDEO_SIZE = 200 * 1024 * 1024
MAX_VIDEO_DIMENSION = 1280


@st.cache_resource
def load_face_detector() -> cv2.CascadeClassifier:
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        raise RuntimeError(f"OpenCV could not load its Haar cascade: {cascade_path}")
    return detector


def decode_image(image_bytes: bytes) -> np.ndarray:
    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("This image could not be decoded. Try a JPG, PNG, or WEBP file.")
    return image


def detect_faces(
    image: np.ndarray,
    detector: cv2.CascadeClassifier,
    min_neighbors: int,
) -> list[tuple[int, int, int, int]]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    rectangles = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=min_neighbors,
        minSize=(30, 30),
    )
    return [tuple(int(value) for value in rectangle) for rectangle in rectangles]


def annotate_faces(
    image: np.ndarray,
    faces: list[tuple[int, int, int, int]],
) -> np.ndarray:
    annotated = image.copy()
    for index, (x, y, width, height) in enumerate(faces, start=1):
        cv2.rectangle(annotated, (x, y), (x + width, y + height), (76, 195, 127), 2)
        label_y = max(y - 9, 18)
        cv2.putText(
            annotated,
            f"Face {index}",
            (x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (76, 195, 127),
            2,
            cv2.LINE_AA,
        )
    return annotated


def process_video(
    video_bytes: bytes,
    detector: cv2.CascadeClassifier,
    min_neighbors: int,
    update_progress: Callable[[float, str], None],
) -> tuple[bytes, int, float]:
    with tempfile.TemporaryDirectory(prefix="facelens-") as directory:
        input_path = Path(directory) / "input-video"
        output_path = Path(directory) / "detected-faces.mp4"
        input_path.write_bytes(video_bytes)

        capture = cv2.VideoCapture(str(input_path))
        if not capture.isOpened():
            capture.release()
            raise ValueError("This video could not be opened. Try an MP4, MOV, or WEBM file.")

        fps = capture.get(cv2.CAP_PROP_FPS)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = fps if np.isfinite(fps) and fps > 0 else 25.0
        success, frame = capture.read()
        if not success or frame is None:
            capture.release()
            raise ValueError("The uploaded video contains no readable frames.")

        original_height, original_width = frame.shape[:2]
        resize_factor = min(
            1.0,
            MAX_VIDEO_DIMENSION / max(original_width, original_height),
        )
        output_width = max(1, round(original_width * resize_factor))
        output_height = max(1, round(original_height * resize_factor))
        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (output_width, output_height),
        )
        if not writer.isOpened():
            capture.release()
            writer.release()
            raise RuntimeError("OpenCV could not create the processed video.")

        frame_count = 0
        maximum_faces = 0
        try:
            while success and frame is not None:
                if frame.shape[1] != output_width or frame.shape[0] != output_height:
                    frame = cv2.resize(frame, (output_width, output_height))
                faces = detect_faces(frame, detector, min_neighbors)
                maximum_faces = max(maximum_faces, len(faces))
                writer.write(annotate_faces(frame, faces))
                frame_count += 1

                if frame_count % 10 == 0:
                    fraction = min(frame_count / total_frames, 1.0) if total_frames > 0 else 0.0
                    update_progress(fraction, f"Scanning frame {frame_count:,}…")
                success, frame = capture.read()
        finally:
            capture.release()
            writer.release()

        if frame_count == 0 or not output_path.is_file():
            raise RuntimeError("OpenCV did not produce a processed video.")
        update_progress(1.0, f"Processed {frame_count:,} frames.")
        return output_path.read_bytes(), frame_count, maximum_faces


def main() -> None:
    st.set_page_config(page_title="FaceLens", page_icon="🔎", layout="wide")
    st.markdown(
        """
        <style>
        .block-container { max-width: 1120px; padding-top: 2rem; }
        [data-testid="stSidebar"] { background: #f5f7f3; }
        .hero-kicker { color: #438061; font-size: .75rem; font-weight: 700;
                       letter-spacing: .12em; text-transform: uppercase; }
        .hero-title { margin: .35rem 0 .45rem; color: #20352a;
                      font-size: 2.6rem; font-weight: 700; letter-spacing: -.04em; }
        .hero-copy { margin-bottom: 1.5rem; color: #6b7970; }
        </style>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("## 🔎 FaceLens")
        st.caption("Face detection, running locally with Python and OpenCV.")
        st.divider()
        min_neighbors = st.slider(
            "Detection sensitivity",
            min_value=2,
            max_value=8,
            value=5,
            help="Lower values detect more faces but can add false detections.",
        )
        st.caption("More sensitive  ←  →  More precise")
        st.divider()
        st.markdown("**Privacy**")
        st.caption("Uploaded media is processed on this machine and is not sent to an external service.")
        st.caption("The detector finds face locations; it does not identify people.")

    st.markdown('<div class="hero-kicker">Face detection studio</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-title">Find every face.</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-copy">Analyze a photo or scan a video using a pre-trained Haar cascade.</div>',
        unsafe_allow_html=True,
    )

    image_tab, video_tab = st.tabs(["Photo", "Video"])
    with image_tab:
        image_file = st.file_uploader(
            "Choose a photo",
            type=["jpg", "jpeg", "png", "webp"],
            help="Photos up to 20 MB.",
            key="photo_upload",
        )
        camera_photo = st.camera_input("Or take a photo")
        selected_image = image_file or camera_photo
        if selected_image is not None:
            if selected_image.size > MAX_IMAGE_SIZE:
                st.error("This photo is larger than 20 MB.")
            else:
                try:
                    detector = load_face_detector()
                    image = decode_image(selected_image.getvalue())
                    faces = detect_faces(image, detector, min_neighbors)
                    result = annotate_faces(image, faces)
                    st.image(result, channels="BGR", use_container_width=True)
                    st.metric("Faces found", len(faces))
                    if not faces:
                        st.info("No faces detected. Try a clearer, front-facing photo.")
                except (RuntimeError, ValueError, cv2.error) as error:
                    st.error(str(error))

    with video_tab:
        video_file = st.file_uploader(
            "Choose a video",
            type=["mp4", "mov", "webm", "avi"],
            help="Videos up to 200 MB. Audio is not included in the processed video.",
            key="video_upload",
        )
        if video_file is not None:
            if video_file.size > MAX_VIDEO_SIZE:
                st.error("This video is larger than 200 MB.")
            else:
                st.caption("Every video frame is scanned. Longer videos take more time.")
                try:
                    detector = load_face_detector()
                    progress = st.progress(0, text="Preparing video…")
                    video_bytes, frame_count, maximum_faces = process_video(
                        video_file.getvalue(),
                        detector,
                        min_neighbors,
                        lambda value, text: progress.progress(value, text=text),
                    )
                    st.video(video_bytes, format="video/mp4")
                    st.success(
                        f"Scanned {frame_count:,} frames. "
                        f"Maximum faces in one frame: {maximum_faces}."
                    )
                except (RuntimeError, ValueError, cv2.error) as error:
                    st.error(str(error))


if __name__ == "__main__":
    main()
