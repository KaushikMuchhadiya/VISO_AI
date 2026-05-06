"""
VISO AI — Quick Setup Verification Script
==========================================
Run this to verify all dependencies and modules are working.
No webcam required.

Usage:
    cd /home/gaurav/Desktop/VISO_AI
    source venv/bin/activate
    python test_setup.py
"""

import sys
import os

print("=" * 55)
print("  🧠 VISO AI — Setup Verification")
print("=" * 55)
print()

# ---- Check Python Version ----
print(f"  Python: {sys.version.split()[0]}", end="")
print("  ✅" if sys.version_info >= (3, 10) else "  ⚠️ (3.10+ recommended)")

# ---- Check Dependencies ----
deps = {
    "numpy": "NumPy",
    "cv2": "OpenCV",
    "dlib": "dlib",
    "face_recognition": "face_recognition",
    "sklearn": "scikit-learn",
    "yaml": "PyYAML",
    "PIL": "Pillow",
    "pandas": "Pandas",
    "matplotlib": "Matplotlib",
    "tqdm": "tqdm",
}

all_ok = True
for module, name in deps.items():
    try:
        lib = __import__(module)
        version = getattr(lib, '__version__', 'OK')
        print(f"  ✅ {name:20s} → {version}")
    except ImportError:
        print(f"  ❌ {name:20s} → NOT INSTALLED")
        all_ok = False

print()

# ---- Check Project Structure ----
print("  📁 Project Structure Check:")
required_files = [
    "README.md",
    "requirements.txt",
    ".gitignore",
    "config/config.yaml",
    "src/__init__.py",
    "src/face_detection.py",
    "src/face_preprocessing.py",
    "src/feature_extraction.py",
    "src/classifier.py",
    "src/database.py",
    "src/recognition_pipeline.py",
    "src/utils.py",
    "app/main.py",
    "app/webcam_recognizer.py",
    "app/register_face.py",
]

project_root = os.path.dirname(os.path.abspath(__file__))
for f in required_files:
    path = os.path.join(project_root, f)
    exists = os.path.exists(path)
    print(f"  {'✅' if exists else '❌'} {f}")
    if not exists:
        all_ok = False

print()

# ---- Check Haar Cascade ----
print("  🔍 Face Detection Models:")
try:
    import cv2
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    if os.path.exists(cascade_path):
        print(f"  ✅ Haar Cascade: Available")
    else:
        print(f"  ❌ Haar Cascade: NOT FOUND")
        all_ok = False
except Exception as e:
    print(f"  ❌ Haar Cascade check failed: {e}")
    all_ok = False

# ---- Check dlib face detector ----
try:
    import dlib
    detector = dlib.get_frontal_face_detector()
    print(f"  ✅ dlib HOG Detector: Available")
except Exception as e:
    print(f"  ❌ dlib HOG Detector: {e}")
    all_ok = False

print()

# ---- Quick Functional Test ----
print("  🧪 Quick Functional Test:")
try:
    import numpy as np
    import cv2
    
    # Create a test image (blank)
    test_img = np.zeros((480, 640, 3), dtype=np.uint8)
    
    # Test Haar cascade on blank image
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    gray = cv2.cvtColor(test_img, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray)
    print(f"  ✅ Haar detection on blank image: {len(faces)} faces (expected: 0)")
    
    # Test classifier with dummy data
    from sklearn.svm import SVC
    X = np.random.randn(20, 128)
    y = [0] * 10 + [1] * 10
    clf = SVC(probability=True)
    clf.fit(X, y)
    pred = clf.predict(np.random.randn(1, 128))
    print(f"  ✅ SVM classifier: Working (prediction={pred[0]})")
    
    # Test face_recognition encoding
    import face_recognition
    # Just verify it imports
    print(f"  ✅ face_recognition: Imported successfully")
    
except Exception as e:
    print(f"  ❌ Functional test failed: {e}")
    all_ok = False

print()
print("=" * 55)
if all_ok:
    print("  🎉 ALL CHECKS PASSED! VISO AI is ready!")
else:
    print("  ⚠️  Some checks failed. Fix the issues above.")
print("=" * 55)
print()
print("  Next: Run face detection with webcam:")
print("    python src/face_detection.py")
print()
