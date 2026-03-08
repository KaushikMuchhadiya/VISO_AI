"""
VISO AI — Test Suite for Face Recognition Pipeline
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_classifier_train_predict():
    """Test classifier training and prediction."""
    from src.classifier import FaceClassifier
    
    classifier = FaceClassifier(method='svm')
    
    np.random.seed(42)
    embeddings = np.random.randn(20, 128)
    labels = ['Person_A'] * 10 + ['Person_B'] * 10
    
    classifier.train(embeddings, labels)
    assert classifier.is_trained
    
    test_emb = np.random.randn(128)
    name, confidence = classifier.predict(test_emb)
    assert isinstance(name, str)
    assert isinstance(confidence, float)
    
    print("[✓] test_classifier_train_predict passed")


def test_database_operations():
    """Test database add and retrieve."""
    from src.database import FaceDatabase
    import tempfile
    import json
    
    # Use temp file for test
    with tempfile.NamedTemporaryFile(suffix='.json', delete=False) as f:
        temp_path = f.name
        json.dump({"faces": [], "metadata": {"total": 0, "persons": []}}, f)
    
    db = FaceDatabase(db_type='json')
    db.db_path = temp_path
    
    # Add face
    embedding = np.random.randn(128)
    db.add_face("Test", embedding)
    
    # Retrieve
    embeddings, labels = db.get_all()
    assert len(embeddings) == 1
    assert labels[0] == "Test"
    
    # Cleanup
    os.unlink(temp_path)
    print("[✓] test_database_operations passed")


if __name__ == "__main__":
    test_classifier_train_predict()
    test_database_operations()
    print("\n[✓] All recognition tests passed!")
