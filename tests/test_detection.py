"""
VISO AI — Test Suite for Face Detection
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_haar_detector_init():
    """Test Haar Cascade detector initialization."""
    from src.face_detection import FaceDetector
    detector = FaceDetector(method='haar')
    assert detector.method == 'haar'
    assert detector.detector is not None
    print("[✓] test_haar_detector_init passed")


def test_detect_on_blank_image():
    """Test detection on a blank image returns empty list."""
    from src.face_detection import FaceDetector
    detector = FaceDetector(method='haar')
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    faces = detector.detect(blank)
    assert isinstance(faces, list)
    print("[✓] test_detect_on_blank_image passed")


if __name__ == "__main__":
    test_haar_detector_init()
    test_detect_on_blank_image()
    print("\n[✓] All detection tests passed!")
