"""
VISO AI — Recognition Pipeline Module
=======================================
Connects all modules into a complete face recognition pipeline:
  Input → Detection → Preprocessing → Feature Extraction → Classification → Output
"""

import cv2
import numpy as np
import os
import yaml
from datetime import datetime

from src.face_detection import FaceDetector
from src.face_preprocessing import FacePreprocessor
from src.feature_extraction import FeatureExtractor
from src.classifier import FaceClassifier
from src.database import FaceDatabase


def load_config():
    """Load configuration from config.yaml"""
    config_path = os.path.join(os.path.dirname(__file__), '..', 'config', 'config.yaml')
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


class RecognitionPipeline:
    """
    Complete Face Recognition Pipeline.
    
    Connects: Detection → Preprocessing → Feature Extraction → Classification
    
    Usage:
        pipeline = RecognitionPipeline()
        pipeline.load_database()
        results = pipeline.recognize(frame)
    """

    def __init__(self, detection_method=None, extraction_method=None, classifier_method=None):
        """
        Initialize the complete recognition pipeline.
        
        Args:
            detection_method (str): Face detection method
            extraction_method (str): Feature extraction method
            classifier_method (str): Classifier method
        """
        self.config = load_config()
        
        print("=" * 50)
        print("🧠 VISO AI — Initializing Recognition Pipeline")
        print("=" * 50)
        
        # Initialize all modules
        self.detector = FaceDetector(method=detection_method)
        self.preprocessor = FacePreprocessor()
        self.extractor = FeatureExtractor(method=extraction_method)
        self.classifier = FaceClassifier(method=classifier_method)
        self.database = FaceDatabase()
        
        self.is_ready = False
        print("=" * 50)
        print("✅ Pipeline initialized successfully!")
        print("=" * 50)

    def load_database(self):
        """
        Load face embeddings from database and train the classifier.
        """
        embeddings, labels = self.database.get_all()
        
        if len(embeddings) == 0:
            print("[⚠] Database is empty — no faces registered yet")
            self.is_ready = False
            return
        
        # Train classifier
        self.classifier.train(embeddings, labels)
        self.is_ready = True
        
        print(f"[✓] Database loaded: {len(embeddings)} faces, "
              f"{self.database.get_person_count()} persons")

    def recognize(self, image):
        """
        Run face recognition on a single image/frame.
        
        Args:
            image (numpy.ndarray): Input image (BGR format)
            
        Returns:
            list: List of dicts with keys:
                  - 'box': (x, y, w, h)
                  - 'name': predicted name or 'Unknown'
                  - 'confidence': confidence score
                  - 'embedding': face embedding vector
        """
        results = []
        
        # Step 1: Detect faces
        face_boxes = self.detector.detect(image)
        
        if not face_boxes:
            return results
        
        # Step 2-4: For each detected face
        for box in face_boxes:
            try:
                # Step 2: Preprocess
                # (We pass the original image + box to extractor for dlib method)
                
                # Step 3: Extract embedding
                embedding = self.extractor.extract(image, face_box=box)
                
                if embedding is None:
                    results.append({
                        'box': box,
                        'name': self.config['recognition']['unknown_label'],
                        'confidence': 0.0,
                        'embedding': None
                    })
                    continue
                
                # Step 4: Classify
                if self.is_ready:
                    name, confidence = self.classifier.predict(embedding)
                    
                    # BALANCED STRICTURE: Permitting movement variation
                    if confidence < 0.65: # Lowered requirement (from 0.85) for motion blur
                        name = self.config['recognition']['unknown_label']
                        confidence = 0.0
                else:
                    name = self.config['recognition']['unknown_label']
                    confidence = 0.0
                
                # Optional: Get landmarks for liveness detection
                landmarks = self.extractor.get_landmarks(image, box)
                
                results.append({
                    'box': box,
                    'name': name,
                    'confidence': confidence,
                    'embedding': embedding,
                    'landmarks': landmarks
                })
                
            except Exception as e:
                print(f"[⚠] Error processing face at {box}: {e}")
                results.append({
                    'box': box,
                    'name': 'Error',
                    'confidence': 0.0,
                    'embedding': None
                })
        
        return results

    def recognize_and_draw(self, image):
        """
        Run recognition and draw annotated results on the image.
        
        Args:
            image (numpy.ndarray): Input image
            
        Returns:
            tuple: (annotated_image, results_list)
        """
        results = self.recognize(image)
        annotated = image.copy()
        
        for result in results:
            x, y, w, h = result['box']
            name = result['name']
            confidence = result['confidence']
            
            # Color: Green for known, Red for unknown
            if name == self.config['recognition']['unknown_label']:
                color = (0, 0, 255)  # Red
            else:
                color = (0, 255, 0)  # Green
            
            # Draw bounding box
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            
            # Draw label background
            label = f"{name} ({confidence:.2f})"
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(
                annotated, (x, y - label_size[1] - 10), (x + label_size[0], y),
                color, cv2.FILLED
            )
            
            # Draw label text
            cv2.putText(
                annotated, label, (x, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
            )
        
        return annotated, results

    def register_face(self, name, image, face_box=None):
        """
        Register a new face into the database.
        
        Args:
            name (str): Person's name
            image (numpy.ndarray): Image containing the face
            face_box (tuple, optional): Face bounding box. Auto-detected if None.
            
        Returns:
            bool: True if registration successful
        """
        # Detect face if box not provided
        if face_box is None:
            boxes = self.detector.detect(image)
            if not boxes:
                print(f"[✗] No face detected in image for '{name}'")
                return False
            face_box = boxes[0]  # Use first detected face
        
        # Extract embedding
        embedding = self.extractor.extract(image, face_box=face_box)
        
        if embedding is None:
            print(f"[✗] Failed to extract embedding for '{name}'")
            return False
        
        # Save face image
        save_dir = os.path.join('data', 'raw', name)
        os.makedirs(save_dir, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        img_path = os.path.join(save_dir, f"{name}_{timestamp}.jpg")
        
        x, y, w, h = face_box
        face_crop = image[y:y+h, x:x+w]
        cv2.imwrite(img_path, face_crop)
        
        # Add to database
        self.database.add_face(name, embedding, img_path)
        
        # Retrain classifier
        self.load_database()
        
        print(f"[✓] Face registered: {name}")
        return True


# --- Quick Test ---
if __name__ == "__main__":
    print("=" * 50)
    print("VISO AI — Recognition Pipeline Test")
    print("=" * 50)
    
    pipeline = RecognitionPipeline(
        detection_method='haar',
        classifier_method='cosine'
    )
    
    print(f"\n[→] Pipeline ready: {pipeline.is_ready}")
    print(f"[→] Persons in DB: {pipeline.database.get_person_count()}")
    print("[✓] Pipeline test completed")
