"""
VISO AI — Face Registration Module
=====================================
Register new faces into the database via webcam or image files.
"""

import sys
import os
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.face_detection import FaceDetector
from src.feature_extraction import FeatureExtractor
from src.database import FaceDatabase
from src.utils import load_config, ensure_dirs


def register_from_webcam(name, num_samples=5, detection_method=None):
    """
    Register a new face by capturing images from webcam.
    
    Args:
        name (str): Person's name
        num_samples (int): Number of face samples to capture
        detection_method (str): Face detection method
    """
    config = load_config()
    ensure_dirs()
    
    print(f"\n📸 Registering: {name}")
    print(f"[→] Will capture {num_samples} face samples")
    print(f"[→] Press 'c' to capture, 'q' to finish\n")
    
    # Initialize modules
    detector = FaceDetector(method=detection_method)
    extractor = FeatureExtractor()
    database = FaceDatabase()
    
    # Setup camera
    cap = cv2.VideoCapture(config['camera']['source'])
    if not cap.isOpened():
        print("[✗] Cannot open webcam!")
        return False
    
    captured = 0
    save_dir = os.path.join('data', 'raw', name)
    os.makedirs(save_dir, exist_ok=True)
    
    # Create window once outside the loop
    cv2.namedWindow("VISO AI — Face Registration", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("VISO AI — Face Registration", 1280, 720)
    
    while captured < num_samples:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect faces
        faces = detector.detect(frame)
        annotated = frame.copy()
        
        status = f"Registering: {name} | Captured: {captured}/{num_samples} | Press 'c'"
        cv2.putText(annotated, status, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        for (x, y, w, h) in faces:
            cv2.rectangle(annotated, (x, y), (x + w, y + h), (255, 0, 255), 2)
        
        cv2.imshow("VISO AI — Face Registration", annotated)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('c') and len(faces) > 0:
            # Capture and process
            box = faces[0]
            embedding = extractor.extract(frame, face_box=box)
            
            if embedding is not None:
                # Save face image
                x, y, w, h = box
                face_crop = frame[y:y+h, x:x+w]
                img_path = os.path.join(save_dir, f"{name}_{captured+1}.jpg")
                cv2.imwrite(img_path, face_crop)
                
                # Add to database
                database.add_face(name, embedding, img_path)
                captured += 1
                print(f"   ✓ Sample {captured}/{num_samples} captured")
            else:
                print("   ⚠ Failed to extract embedding, try again")
        
        elif key == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    if captured > 0:
        print(f"\n[✓] Successfully registered {name} with {captured} samples!")
        return True
    else:
        print(f"\n[✗] No samples captured for {name}")
        return False


def register_from_images(name, image_dir):
    """
    Register a new face from a directory of images.
    
    Args:
        name (str): Person's name
        image_dir (str): Directory containing face images
    """
    if not os.path.exists(image_dir):
        print(f"[✗] Directory not found: {image_dir}")
        return False
    
    detector = FaceDetector()
    extractor = FeatureExtractor()
    database = FaceDatabase()
    
    image_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
    image_files = [
        f for f in os.listdir(image_dir)
        if f.lower().endswith(image_extensions)
    ]
    
    if not image_files:
        print(f"[✗] No images found in {image_dir}")
        return False
    
    print(f"\n📸 Registering: {name} from {len(image_files)} images")
    
    registered = 0
    for img_file in image_files:
        img_path = os.path.join(image_dir, img_file)
        image = cv2.imread(img_path)
        
        if image is None:
            print(f"   ⚠ Cannot read: {img_file}")
            continue
        
        faces = detector.detect(image)
        if not faces:
            print(f"   ⚠ No face found in: {img_file}")
            continue
        
        embedding = extractor.extract(image, face_box=faces[0])
        if embedding is not None:
            database.add_face(name, embedding, img_path)
            registered += 1
            print(f"   ✓ Processed: {img_file}")
    
    print(f"\n[✓] Registered {registered}/{len(image_files)} images for {name}")
    return registered > 0


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Register a new face')
    parser.add_argument('--name', type=str, required=True, help='Person name')
    parser.add_argument('--source', type=str, default='webcam',
                        choices=['webcam', 'images'], help='Registration source')
    parser.add_argument('--image-dir', type=str, default=None,
                        help='Image directory (for --source images)')
    parser.add_argument('--samples', type=int, default=5,
                        help='Number of webcam samples (default: 5)')
    
    args = parser.parse_args()
    
    if args.source == 'webcam':
        register_from_webcam(args.name, num_samples=args.samples)
    elif args.source == 'images':
        if args.image_dir is None:
            print("[✗] Please provide --image-dir for image registration")
        else:
            register_from_images(args.name, args.image_dir)
