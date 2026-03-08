"""
VISO AI — Face Classifier Module
==================================
Classifies face embeddings as Known or Unknown.
Supports:
  1. SVM (Support Vector Machine)
  2. KNN (K-Nearest Neighbors)
  3. Cosine Similarity threshold-based matching
"""

import numpy as np
import os
import pickle
import yaml
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder


def load_config():
    """Load configuration from config.yaml"""
    config_path = os.path.join(os.path.dirname(__file__), '..', 'config', 'config.yaml')
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


class FaceClassifier:
    """
    Face Classifier — classifies face embeddings into known identities.
    
    Usage:
        classifier = FaceClassifier(method='svm')
        classifier.train(embeddings, labels)
        name, confidence = classifier.predict(embedding)
    """

    def __init__(self, method=None):
        """
        Initialize the face classifier.
        
        Args:
            method (str): Classifier method - 'svm', 'knn', 'cosine'
                          If None, loads from config.yaml
        """
        self.config = load_config()
        self.method = method or self.config['classifier']['method']
        self.confidence_threshold = self.config['recognition']['confidence_threshold']
        self.unknown_label = self.config['recognition']['unknown_label']
        self.label_encoder = LabelEncoder()
        self.model = None
        self.is_trained = False
        
        # For cosine similarity method
        self.known_embeddings = {}
        
        self._initialize_classifier()

    def _initialize_classifier(self):
        """Initialize the selected classifier."""
        if self.method == 'svm':
            svm_config = self.config['classifier']['svm']
            self.model = SVC(
                kernel=svm_config['kernel'],
                C=svm_config['C'],
                probability=svm_config['probability']
            )
            print(f"[✓] SVM classifier initialized (kernel={svm_config['kernel']})")
            
        elif self.method == 'knn':
            knn_config = self.config['classifier']['knn']
            self.model = KNeighborsClassifier(
                n_neighbors=knn_config['n_neighbors'],
                weights=knn_config['weights']
            )
            print(f"[✓] KNN classifier initialized (k={knn_config['n_neighbors']})")
            
        elif self.method == 'cosine':
            print(f"[✓] Cosine similarity classifier initialized "
                  f"(threshold={self.config['classifier']['cosine']['threshold']})")
        else:
            raise ValueError(f"Unknown classifier method: {self.method}")

    def train(self, embeddings, labels):
        """
        Train the classifier on face embeddings.
        
        Args:
            embeddings (numpy.ndarray): Array of face embeddings (N x 128)
            labels (list): List of person names/labels
        """
        embeddings = np.array(embeddings)
        labels = np.array(labels)
        
        if len(embeddings) == 0:
            raise ValueError("No embeddings provided for training")
        
        if self.method in ['svm', 'knn']:
            # Encode labels
            encoded_labels = self.label_encoder.fit_transform(labels)
            
            # Train the model
            self.model.fit(embeddings, encoded_labels)
            self.is_trained = True
            
            unique_labels = self.label_encoder.classes_
            print(f"[✓] Classifier trained on {len(embeddings)} samples, "
                  f"{len(unique_labels)} persons: {list(unique_labels)}")
            
        elif self.method == 'cosine':
            # Store embeddings per person
            self.known_embeddings = {}
            for emb, label in zip(embeddings, labels):
                if label not in self.known_embeddings:
                    self.known_embeddings[label] = []
                self.known_embeddings[label].append(emb)
            
            # Compute average embedding per person
            for label in self.known_embeddings:
                embs = np.array(self.known_embeddings[label])
                self.known_embeddings[label] = np.mean(embs, axis=0)
            
            self.is_trained = True
            print(f"[✓] Cosine classifier: {len(self.known_embeddings)} persons registered")

    def predict(self, embedding):
        """
        Predict the identity for a face embedding.
        
        Args:
            embedding (numpy.ndarray): 128-d face embedding
            
        Returns:
            tuple: (predicted_name, confidence_score)
                   Returns (Unknown, 0.0) if below threshold
        """
        if not self.is_trained:
            return (self.unknown_label, 0.0)
        
        embedding = np.array(embedding).reshape(1, -1)
        
        if self.method in ['svm', 'knn']:
            return self._predict_ml(embedding)
        elif self.method == 'cosine':
            return self._predict_cosine(embedding[0])

    def _predict_ml(self, embedding):
        """Predict using SVM or KNN."""
        # Get prediction and probability
        prediction = self.model.predict(embedding)[0]
        probabilities = self.model.predict_proba(embedding)[0]
        
        confidence = float(np.max(probabilities))
        predicted_label = self.label_encoder.inverse_transform([prediction])[0]
        
        # Check confidence threshold
        if confidence < self.confidence_threshold:
            return (self.unknown_label, confidence)
        
        return (predicted_label, confidence)

    def _predict_cosine(self, embedding):
        """Predict using cosine similarity."""
        threshold = self.config['classifier']['cosine']['threshold']
        
        best_match = self.unknown_label
        best_similarity = 0.0
        
        for name, known_emb in self.known_embeddings.items():
            similarity = np.dot(embedding, known_emb) / (
                np.linalg.norm(embedding) * np.linalg.norm(known_emb)
            )
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = name
        
        if best_similarity < threshold:
            return (self.unknown_label, best_similarity)
        
        return (best_match, best_similarity)

    def save_model(self, filepath=None):
        """
        Save the trained classifier model to disk.
        
        Args:
            filepath (str): Path to save the model
        """
        if not self.is_trained:
            raise RuntimeError("Classifier not trained yet")
        
        if filepath is None:
            os.makedirs('models/classifier', exist_ok=True)
            filepath = f'models/classifier/{self.method}_classifier.pkl'
        
        model_data = {
            'method': self.method,
            'model': self.model,
            'label_encoder': self.label_encoder,
            'known_embeddings': self.known_embeddings,
            'is_trained': self.is_trained,
            'confidence_threshold': self.confidence_threshold
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"[✓] Classifier saved to {filepath}")

    def load_model(self, filepath=None):
        """
        Load a trained classifier model from disk.
        
        Args:
            filepath (str): Path to load the model from
        """
        if filepath is None:
            filepath = f'models/classifier/{self.method}_classifier.pkl'
        
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.method = model_data['method']
        self.model = model_data['model']
        self.label_encoder = model_data['label_encoder']
        self.known_embeddings = model_data['known_embeddings']
        self.is_trained = model_data['is_trained']
        self.confidence_threshold = model_data['confidence_threshold']
        
        print(f"[✓] Classifier loaded from {filepath}")


# --- Quick Test ---
if __name__ == "__main__":
    print("=" * 50)
    print("VISO AI — Classifier Module Test")
    print("=" * 50)
    
    # Test with dummy data
    classifier = FaceClassifier(method='svm')
    
    # Create dummy embeddings
    np.random.seed(42)
    embeddings = np.random.randn(20, 128)
    labels = ['Person_A'] * 10 + ['Person_B'] * 10
    
    # Train
    classifier.train(embeddings, labels)
    
    # Predict
    test_embedding = np.random.randn(128)
    name, confidence = classifier.predict(test_embedding)
    print(f"[→] Prediction: {name} (confidence: {confidence:.4f})")
    print("[✓] Classifier test completed")
