"""
VISO AI — Face Preprocessing Module
=====================================
Handles face image preprocessing:
  - Cropping & Resizing
  - Face Alignment using facial landmarks
  - Normalization
  - Data Augmentation
"""

import cv2
import numpy as np
import os
import yaml


def load_config():
    """Load configuration from config.yaml"""
    config_path = os.path.join(os.path.dirname(__file__), '..', 'config', 'config.yaml')
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


class FacePreprocessor:
    """
    Face Preprocessor — prepares detected face images for feature extraction.
    
    Usage:
        preprocessor = FacePreprocessor()
        processed_face = preprocessor.preprocess(image, face_box)
    """

    def __init__(self):
        """Initialize preprocessor with config settings."""
        self.config = load_config()
        self.target_size = tuple(self.config['preprocessing']['target_size'])
        self.normalize = self.config['preprocessing']['normalize']
        self.align_faces = self.config['preprocessing']['align_faces']
        
        # Initialize dlib's facial landmark predictor for alignment
        if self.align_faces:
            self._init_landmark_predictor()

    def _init_landmark_predictor(self):
        """Initialize dlib's 68-point facial landmark predictor."""
        try:
            import dlib
            predictor_path = os.path.join(
                'models', 'face_detector', 'shape_predictor_68_face_landmarks.dat'
            )
            if os.path.exists(predictor_path):
                self.landmark_predictor = dlib.shape_predictor(predictor_path)
                self.face_detector_dlib = dlib.get_frontal_face_detector()
                print("[✓] Facial landmark predictor initialized")
            else:
                print(f"[⚠] Landmark model not found at {predictor_path}")
                print("    Download: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
                self.align_faces = False
                self.landmark_predictor = None
        except ImportError:
            print("[⚠] dlib not installed, face alignment disabled")
            self.align_faces = False
            self.landmark_predictor = None

    def crop_face(self, image, box, margin=0.2):
        """
        Crop face region from image with margin.
        
        Args:
            image (numpy.ndarray): Input image
            box (tuple): Face bounding box (x, y, w, h)
            margin (float): Margin around the face (fraction of face size)
            
        Returns:
            numpy.ndarray: Cropped face image
        """
        x, y, w, h = box
        img_h, img_w = image.shape[:2]
        
        # Add margin
        margin_x = int(w * margin)
        margin_y = int(h * margin)
        
        x1 = max(0, x - margin_x)
        y1 = max(0, y - margin_y)
        x2 = min(img_w, x + w + margin_x)
        y2 = min(img_h, y + h + margin_y)
        
        face_crop = image[y1:y2, x1:x2]
        return face_crop

    def resize_face(self, face_image):
        """
        Resize face image to target size.
        
        Args:
            face_image (numpy.ndarray): Cropped face image
            
        Returns:
            numpy.ndarray: Resized face image
        """
        if face_image.size == 0:
            raise ValueError("Empty face image received")
        
        resized = cv2.resize(face_image, self.target_size, interpolation=cv2.INTER_AREA)
        return resized

    def normalize_image(self, image):
        """
        Normalize pixel values to [0, 1] range.
        
        Args:
            image (numpy.ndarray): Input image (0-255)
            
        Returns:
            numpy.ndarray: Normalized image (0.0-1.0)
        """
        return image.astype(np.float32) / 255.0

    def align_face(self, image, box):
        """
        Align face using eye positions from facial landmarks.
        
        Args:
            image (numpy.ndarray): Input image
            box (tuple): Face bounding box (x, y, w, h)
            
        Returns:
            numpy.ndarray: Aligned face image
        """
        if not self.align_faces or self.landmark_predictor is None:
            return self.crop_face(image, box)
        
        import dlib
        
        x, y, w, h = box
        rect = dlib.rectangle(x, y, x + w, y + h)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Get 68 facial landmarks
        landmarks = self.landmark_predictor(gray, rect)
        
        # Get eye centers (landmarks 36-41 = left eye, 42-47 = right eye)
        left_eye = np.mean([(landmarks.part(i).x, landmarks.part(i).y) for i in range(36, 42)], axis=0)
        right_eye = np.mean([(landmarks.part(i).x, landmarks.part(i).y) for i in range(42, 48)], axis=0)
        
        # Calculate angle between eyes
        dy = right_eye[1] - left_eye[1]
        dx = right_eye[0] - left_eye[0]
        angle = np.degrees(np.arctan2(dy, dx))
        
        # Get center between eyes
        eye_center = ((left_eye[0] + right_eye[0]) / 2, (left_eye[1] + right_eye[1]) / 2)
        
        # Rotation matrix
        M = cv2.getRotationMatrix2D(eye_center, angle, scale=1.0)
        
        # Apply rotation
        aligned = cv2.warpAffine(image, M, (image.shape[1], image.shape[0]))
        
        # Crop aligned face
        aligned_face = self.crop_face(aligned, box)
        return aligned_face

    def preprocess(self, image, box):
        """
        Complete preprocessing pipeline for a single face.
        
        Args:
            image (numpy.ndarray): Input image (BGR)
            box (tuple): Face bounding box (x, y, w, h)
            
        Returns:
            numpy.ndarray: Preprocessed face image ready for feature extraction
        """
        # Step 1: Align or crop face
        if self.align_faces:
            face = self.align_face(image, box)
        else:
            face = self.crop_face(image, box)
        
        # Step 2: Resize to target size
        face = self.resize_face(face)
        
        # Step 3: Normalize if enabled
        if self.normalize:
            face = self.normalize_image(face)
        
        return face

    def preprocess_batch(self, image, boxes):
        """
        Preprocess multiple faces from a single image.
        
        Args:
            image (numpy.ndarray): Input image
            boxes (list): List of face bounding boxes
            
        Returns:
            list: List of preprocessed face images
        """
        processed_faces = []
        for box in boxes:
            try:
                face = self.preprocess(image, box)
                processed_faces.append(face)
            except Exception as e:
                print(f"[⚠] Error preprocessing face at {box}: {e}")
                continue
        
        return processed_faces

    def augment(self, face_image):
        """
        Apply data augmentation to a face image.
        
        Args:
            face_image (numpy.ndarray): Face image
            
        Returns:
            list: List of augmented images (including original)
        """
        aug_config = self.config['preprocessing']['augmentation']
        if not aug_config['enabled']:
            return [face_image]
        
        augmented = [face_image]
        
        # Horizontal flip
        if aug_config.get('flip_horizontal', True):
            flipped = cv2.flip(face_image, 1)
            augmented.append(flipped)
        
        # Rotation
        rotation_range = aug_config.get('rotation_range', 15)
        for angle in [-rotation_range, rotation_range]:
            h, w = face_image.shape[:2]
            M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            rotated = cv2.warpAffine(face_image, M, (w, h))
            augmented.append(rotated)
        
        # Brightness adjustment
        brightness_range = aug_config.get('brightness_range', [0.8, 1.2])
        for factor in brightness_range:
            bright = np.clip(face_image * factor, 0, 255).astype(np.uint8) \
                if face_image.max() > 1 else np.clip(face_image * factor, 0.0, 1.0)
            augmented.append(bright)
        
        return augmented

    @staticmethod
    def save_face(face_image, save_path, filename):
        """
        Save a processed face image to disk.
        
        Args:
            face_image (numpy.ndarray): Face image to save
            save_path (str): Directory to save in
            filename (str): Filename
        """
        os.makedirs(save_path, exist_ok=True)
        filepath = os.path.join(save_path, filename)
        
        # Convert back to 0-255 if normalized
        if face_image.max() <= 1.0:
            face_image = (face_image * 255).astype(np.uint8)
        
        cv2.imwrite(filepath, face_image)
        return filepath


# --- Quick Test ---
if __name__ == "__main__":
    print("=" * 50)
    print("VISO AI — Face Preprocessing Module Test")
    print("=" * 50)
    
    preprocessor = FacePreprocessor()
    print(f"[→] Target size: {preprocessor.target_size}")
    print(f"[→] Normalize: {preprocessor.normalize}")
    print(f"[→] Face alignment: {preprocessor.align_faces}")
    print("[✓] Preprocessor ready")
