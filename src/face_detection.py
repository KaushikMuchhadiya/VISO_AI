"""
VISO AI — Face Detection Module
================================
Supports multiple face detection methods:
  1. OpenCV Haar Cascade
  2. dlib HOG-based detector
  3. dlib CNN-based detector
  4. MTCNN (Multi-task Cascaded CNN)
"""

import cv2
import numpy as np
import yaml
import os


def load_config():
    """Load configuration from config.yaml"""
    config_path = os.path.join(os.path.dirname(__file__), '..', 'config', 'config.yaml')
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


class FaceDetector:
    """
    Face Detector class — supports multiple detection backends.
    
    Usage:
        detector = FaceDetector(method='dlib_hog')
        faces = detector.detect(image)
    """

    def __init__(self, method=None):
        """
        Initialize the face detector.
        
        Args:
            method (str): Detection method - 'haar', 'dlib_hog', 'dlib_cnn', 'mtcnn'
                          If None, loads from config.yaml
        """
        self.config = load_config()
        self.method = method or self.config['detection']['method']
        self.confidence_threshold = self.config['detection']['confidence_threshold']
        self.min_face_size = self.config['detection']['min_face_size']
        
        self._initialize_detector()

    def _initialize_detector(self):
        """Initialize the selected face detection backend."""
        if self.method == 'haar':
            self._init_haar()
        elif self.method == 'dlib_hog':
            self._init_dlib_hog()
        elif self.method == 'dlib_cnn':
            self._init_dlib_cnn()
        elif self.method == 'mtcnn':
            self._init_mtcnn()
        elif self.method == 'dnn':
            self._init_dnn()
        else:
            raise ValueError(f"Unknown detection method: {self.method}")

    def _init_haar(self):
        """Initialize OpenCV Haar Cascade detector."""
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.detector = cv2.CascadeClassifier(cascade_path)
        if self.detector.empty():
            raise RuntimeError("Failed to load Haar Cascade classifier")
        print(f"[✓] Haar Cascade face detector initialized")

    def _init_dlib_hog(self):
        """Initialize dlib HOG-based face detector."""
        import dlib
        self.detector = dlib.get_frontal_face_detector()
        print(f"[✓] dlib HOG face detector initialized")

    def _init_dlib_cnn(self):
        """Initialize dlib CNN-based face detector."""
        import dlib
        model_path = os.path.join('models', 'face_detector', 'mmod_human_face_detector.dat')
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"dlib CNN model not found at {model_path}. "
                f"Download from: http://dlib.net/files/mmod_human_face_detector.dat.bz2"
            )
        self.detector = dlib.cnn_face_detection_model_v1(model_path)
        print(f"[✓] dlib CNN face detector initialized")

        from mtcnn import MTCNN
        self.detector = MTCNN(min_face_size=self.min_face_size)
        print(f"[✓] MTCNN face detector initialized")

    def _init_dnn(self):
        """Initialize OpenCV DNN-based SSD face detector."""
        model_file = os.path.join('models', 'face_detector', 'res10_300x300_ssd_iter_140000.caffemodel')
        config_file = os.path.join('models', 'face_detector', 'deploy.prototxt')
        
        # Download models if missing (common GitHub sources)
        if not os.path.exists(model_file) or not os.path.exists(config_file):
            print("[→] Downloading DNN Face Detector models (approx 10MB)...")
            import urllib.request
            os.makedirs("models/face_detector", exist_ok=True)
            try:
                urllib.request.urlretrieve("https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt", config_file)
                urllib.request.urlretrieve("https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel", model_file)
            except Exception as e:
                print(f"[✗] Failed to download DNN models: {e}")
                print("[!] Falling back to Haar Cascade.")
                self.method = 'haar'
                self._init_haar()
                return
            
        self.dnn_net = cv2.dnn.readNetFromCaffe(config_file, model_file)
        print("[✓] DNN Face Detector initialized")

    def detect(self, image):
        """
        Detect faces in the given image.
        
        Args:
            image (numpy.ndarray): Input image (BGR format from OpenCV)
            
        Returns:
            list: List of face bounding boxes as (x, y, w, h) tuples
        """
        if image is None:
            raise ValueError("Input image is None")

        if self.method == 'haar':
            return self._detect_haar(image)
        elif self.method == 'dlib_hog':
            return self._detect_dlib_hog(image)
        elif self.method == 'dlib_cnn':
            return self._detect_dlib_cnn(image)
        elif self.method == 'mtcnn':
            return self._detect_mtcnn(image)
        elif self.method == 'dnn':
            return self._detect_dnn(image)
        
        return self._detect_dnn(image)

    def _detect_dnn(self, image):
        """Detect faces using OpenCV DNN SSD model."""
        h, w = image.shape[:2]
        blob = cv2.dnn.blobFromImage(cv2.resize(image, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
        self.dnn_net.setInput(blob)
        detections = self.dnn_net.forward()
        
        faces = []
        for i in range(0, detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > self.confidence_threshold:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype("int")
                
                startX, startY = max(0, startX), max(0, startY)
                endX, endY = min(w, endX), min(h, endY)
                
                width = endX - startX
                height = endY - startY
                if width > self.min_face_size and height > self.min_face_size:
                    faces.append((startX, startY, width, height))
        return faces

    def _detect_haar(self, image):
        """Detect faces using Haar Cascade."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        scale_factor = self.config['detection']['scale_factor']
        min_neighbors = self.config['detection']['min_neighbors']
        
        faces = self.detector.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=(self.min_face_size, self.min_face_size)
        )
        
        return [(x, y, w, h) for (x, y, w, h) in faces]

    def _detect_dlib_hog(self, image):
        """Detect faces using dlib HOG detector."""
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        detections = self.detector(rgb, 1)
        
        faces = []
        for det in detections:
            x = max(0, det.left())
            y = max(0, det.top())
            w = det.right() - det.left()
            h = det.bottom() - det.top()
            faces.append((x, y, w, h))
        
        return faces

    def _detect_dlib_cnn(self, image):
        """Detect faces using dlib CNN detector."""
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        detections = self.detector(rgb, 1)
        
        faces = []
        for det in detections:
            rect = det.rect
            x = max(0, rect.left())
            y = max(0, rect.top())
            w = rect.right() - rect.left()
            h = rect.bottom() - rect.top()
            if det.confidence >= self.confidence_threshold:
                faces.append((x, y, w, h))
        
        return faces

    def _detect_mtcnn(self, image):
        """Detect faces using MTCNN."""
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        detections = self.detector.detect_faces(rgb)
        
        faces = []
        for det in detections:
            if det['confidence'] >= self.confidence_threshold:
                x, y, w, h = det['box']
                x, y = max(0, x), max(0, y)
                faces.append((x, y, w, h))
        
        return faces

    def detect_and_draw(self, image, color=(0, 255, 0), thickness=2):
        """
        Detect faces and draw bounding boxes on the image.
        
        Args:
            image (numpy.ndarray): Input image
            color (tuple): Bounding box color (B, G, R)
            thickness (int): Bounding box line thickness
            
        Returns:
            tuple: (annotated_image, list_of_face_boxes)
        """
        faces = self.detect(image)
        annotated = image.copy()
        
        for (x, y, w, h) in faces:
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, thickness)
            cv2.putText(
                annotated, f"Face", (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
            )
        
        return annotated, faces


# --- Quick Test ---
if __name__ == "__main__":
    print("=" * 50)
    print("VISO AI — Face Detection Module Test")
    print("=" * 50)
    
    # Initialize detector
    detector = FaceDetector(method='haar')
    
    # Test with webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[✗] Cannot open webcam")
        exit()
    
    print("[→] Press 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        annotated, faces = detector.detect_and_draw(frame)
        cv2.putText(
            annotated, f"Faces: {len(faces)} | Method: {detector.method}",
            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
        )
        
        cv2.imshow("VISO AI - Face Detection", annotated)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("[✓] Test completed")
