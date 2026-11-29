import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from app import annotate_faces, decode_image, detect_faces, process_video


class FaceDetectionTests(unittest.TestCase):
    def test_decode_image_rejects_invalid_bytes(self) -> None:
        with self.assertRaisesRegex(ValueError, "could not be decoded"):
            decode_image(b"not an image")

    def test_detect_faces_passes_sensitivity_and_returns_integer_boxes(self) -> None:
        class FakeDetector:
            def detectMultiScale(self, image, **kwargs):
                self.image_shape = image.shape
                self.options = kwargs
                return np.array([[4, 5, 24, 25]], dtype=np.int32)

        detector = FakeDetector()
        image = np.zeros((40, 50, 3), dtype=np.uint8)

        faces = detect_faces(image, detector, min_neighbors=3)

        self.assertEqual(faces, [(4, 5, 24, 25)])
        self.assertEqual(detector.options["minNeighbors"], 3)
        self.assertEqual(detector.image_shape, (40, 50))

    def test_annotate_faces_does_not_mutate_source_image(self) -> None:
        image = np.zeros((40, 50, 3), dtype=np.uint8)

        annotated = annotate_faces(image, [(5, 5, 20, 20)])

        self.assertFalse(np.any(image))
        self.assertTrue(np.any(annotated))

    def test_process_video_scans_frames_and_returns_playable_video(self) -> None:
        class FakeDetector:
            def detectMultiScale(self, image, **kwargs):
                return ()

        with tempfile.TemporaryDirectory() as directory:
            input_path = Path(directory) / "sample.mp4"
            writer = cv2.VideoWriter(
                str(input_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                10,
                (64, 48),
            )
            if not writer.isOpened():
                self.skipTest("OpenCV's MP4V encoder is unavailable.")
            writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
            writer.write(np.full((48, 64, 3), 255, dtype=np.uint8))
            writer.release()

            progress_updates = []
            video_bytes, frame_count, maximum_faces = process_video(
                input_path.read_bytes(),
                FakeDetector(),
                min_neighbors=5,
                update_progress=lambda value, text: progress_updates.append((value, text)),
            )

        self.assertEqual(frame_count, 2)
        self.assertEqual(maximum_faces, 0)
        self.assertGreater(len(video_bytes), 0)
        self.assertEqual(progress_updates[-1][0], 1.0)


if __name__ == "__main__":
    unittest.main()
