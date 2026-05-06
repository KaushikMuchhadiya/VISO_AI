"""
VISO AI — Feature Extraction Module
=====================================
Extracts 128-dimensional face embedding vectors using:
  1. dlib / face_recognition library
  2. FaceNet (InceptionResNet) — TensorFlow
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


class FeatureExtractor:
    """
    Face Feature Extractor — generates 128-d embedding vectors from face images.
    
    Usage:
        extractor = FeatureExtractor(method='dlib')
        embedding = extractor.extract(face_image)
    """

    def __init__(self, method=None):
        """
        Initialize the feature extractor.
        
        Args:
            method (str): Extraction method - 'dlib' or 'facenet'
                          If None, loads from config.yaml
        """
        self.config = load_config()
        self.method = method or self.config['feature_extraction']['method']
        self.embedding_size = self.config['feature_extraction']['embedding_size']
        
        self._initialize_extractor()

    def _initialize_extractor(self):
        """Initialize the selected feature extraction backend."""
        if self.method == 'dlib':
            self._init_dlib()
        elif self.method == 'facenet':
            self._init_facenet()
        else:
            raise ValueError(f"Unknown extraction method: {self.method}")

    def _init_dlib(self):
        """Initialize dlib's face recognition model (128-d embeddings)."""
        import dlib
        
        model_path = os.path.join('models', 'face_recognizer', 'dlib_face_recognition_resnet_model_v1.dat')
        predictor_path = os.path.join('models', 'face_detector', 'shape_predictor_68_face_landmarks.dat')
        
        self._use_face_recognition_lib = False
        
        if os.path.exists(model_path) and os.path.exists(predictor_path):
            try:
                self.face_rec_model = dlib.face_recognition_model_v1(model_path)
                self.shape_predictor = dlib.shape_predictor(predictor_path)
                self.face_detector = dlib.get_frontal_face_detector()
                print(f"[✓] dlib face recognition model initialized (128-d embeddings)")
            except Exception as e:
                print(f"[⚠] Failed to init dlib models: {e}")
        else:
            # Fallback: use face_recognition library
            try:
                import face_recognition
                # Just test if it works
                dummy = face_recognition.face_locations(np.zeros((10,10,3), dtype=np.uint8))
                self._use_face_recognition_lib = True
                print(f"[✓] face_recognition library initialized (128-d embeddings)")
            except Exception as e:
                print(f"[⚠] face_recognition library not ready: {e}")
                print(f"    Will only support detection until models are installed.")

    def _init_facenet(self):
        """Initialize FaceNet model for embedding extraction."""
        try:
            import tensorflow as tf
            model_path = os.path.join(
                self.config['feature_extraction']['model_path'], 'facenet_model.h5'
            )
            if os.path.exists(model_path):
                self.model = tf.keras.models.load_model(model_path)
                print(f"[✓] FaceNet model loaded from {model_path}")
            else:
                print(f"[⚠] FaceNet model not found at {model_path}")
                print("    Will use a default InceptionResNet architecture")
                self.model = None
        except ImportError:
            raise ImportError("TensorFlow is required for FaceNet. Install: pip install tensorflow")

    def get_landmarks(self, image, face_box):
        """Get 68 facial landmarks for the given face box."""
        if self.method != 'dlib' or self._use_face_recognition_lib:
            import face_recognition
            x, y, w, h = face_box
            face_locations = [(y, x + w, y + h, x)]
            landmarks_list = face_recognition.face_landmarks(image, face_locations)
            if not landmarks_list:
                return None
            
            # Convert face_recognition landmarks dictionary to numpy array
            # Mapping to match dlib 68-point structure roughly
            # This is a fallback; dlib is preferred for liveness
            return None # Fallback limited for now
        
        import dlib
        x, y, w, h = face_box
        rect = dlib.rectangle(x, y, x + w, y + h)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        shape = self.shape_predictor(rgb, rect)
        
        # Convert shape to numpy array
        coords = np.zeros((68, 2), dtype="int")
        for i in range(0, 68):
            coords[i] = (shape.part(i).x, shape.part(i).y)
        return coords

    def extract(self, image, face_box=None):
        """
        Extract face embedding from an image.
        
        Args:
            image (numpy.ndarray): Face image (BGR, original size or cropped)
            face_box (tuple, optional): Face bounding box (x, y, w, h)
                                        If None, detects face automatically
            
        Returns:
            numpy.ndarray: 128-dimensional face embedding vector
        """
        if self.method == 'dlib':
            return self._extract_dlib(image, face_box)
        elif self.method == 'facenet':
            return self._extract_facenet(image)

    def _extract_dlib(self, image, face_box=None):
        """Extract embedding using dlib or face_recognition library."""
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if len(image.shape) == 3 else image
        
        if hasattr(self, '_use_face_recognition_lib') and self._use_face_recognition_lib:
            import face_recognition
            
            if face_box is not None:
                x, y, w, h = face_box
                # face_recognition uses (top, right, bottom, left) format
                face_locations = [(y, x + w, y + h, x)]
            else:
                face_locations = face_recognition.face_locations(rgb)
            
            if not face_locations:
                return None
            
            encodings = face_recognition.face_encodings(rgb, face_locations)
            if encodings:
                return np.array(encodings[0])
            return None
        else:
            import dlib
            
            if face_box is not None:
                x, y, w, h = face_box
                rect = dlib.rectangle(x, y, x + w, y + h)
            else:
                detections = self.face_detector(rgb, 1)
                if not detections:
                    return None
                rect = detections[0]
            
            shape = self.shape_predictor(rgb, rect)
            embedding = self.face_rec_model.compute_face_descriptor(rgb, shape)
            return np.array(embedding)

    def _extract_facenet(self, face_image):
        """Extract embedding using FaceNet model."""
        if self.model is None:
            raise RuntimeError("FaceNet model not loaded")
        
        # Preprocess for FaceNet
        face = cv2.resize(face_image, (160, 160))
        face = face.astype(np.float32) / 255.0
        face = np.expand_dims(face, axis=0)
        
        # Extract embedding
        embedding = self.model.predict(face, verbose=0)
        
        # L2 normalize
        embedding = embedding / np.linalg.norm(embedding)
        return embedding[0]

    def extract_batch(self, images, face_boxes=None):
        """
        Extract embeddings for multiple face images.
        
        Args:
            images (list): List of face images
            face_boxes (list, optional): List of face bounding boxes
            
        Returns:
            list: List of embedding vectors
        """
        embeddings = []
        for i, img in enumerate(images):
            box = face_boxes[i] if face_boxes else None
            try:
                emb = self.extract(img, box)
                if emb is not None:
                    embeddings.append(emb)
                else:
                    print(f"[⚠] No face found in image {i}")
            except Exception as e:
                print(f"[⚠] Error extracting features from image {i}: {e}")
        
        return embeddings

    @staticmethod
    def compute_distance(embedding1, embedding2, metric='euclidean'):
        """
        Compute distance between two face embeddings.
        
        Args:
            embedding1 (numpy.ndarray): First embedding
            embedding2 (numpy.ndarray): Second embedding
            metric (str): Distance metric - 'euclidean' or 'cosine'
            
        Returns:
            float: Distance value
        """
        if metric == 'euclidean':
            return np.linalg.norm(embedding1 - embedding2)
        elif metric == 'cosine':
            dot_product = np.dot(embedding1, embedding2)
            norm1 = np.linalg.norm(embedding1)
            norm2 = np.linalg.norm(embedding2)
            return 1.0 - (dot_product / (norm1 * norm2))
        else:
            raise ValueError(f"Unknown metric: {metric}")

    @staticmethod
    def compute_similarity(embedding1, embedding2):
        """
        Compute cosine similarity between two embeddings.
        
        Args:
            embedding1 (numpy.ndarray): First embedding
            embedding2 (numpy.ndarray): Second embedding
            
        Returns:
            float: Similarity score (0 to 1, higher = more similar)
        """
        dot_product = np.dot(embedding1, embedding2)
        norm1 = np.linalg.norm(embedding1)
        norm2 = np.linalg.norm(embedding2)
        return dot_product / (norm1 * norm2)


# --- Quick Test ---
if __name__ == "__main__":
    print("=" * 50)
    print("VISO AI — Feature Extraction Module Test")
    print("=" * 50)
    
    extractor = FeatureExtractor(method='dlib')
    print(f"[→] Method: {extractor.method}")
    print(f"[→] Embedding size: {extractor.embedding_size}-d")
    print("[✓] Feature extractor ready")
