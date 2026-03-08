"""
VISO AI — Face Database Module
================================
Manages face data storage:
  - Store face embeddings with labels
  - CRUD operations (Add, Delete, Update, Search)
  - Supports SQLite and JSON backends
"""

import os
import json
import sqlite3
import numpy as np
import yaml
from datetime import datetime


def load_config():
    """Load configuration from config.yaml"""
    config_path = os.path.join(os.path.dirname(__file__), '..', 'config', 'config.yaml')
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


class FaceDatabase:
    """
    Face Database — stores and manages face embeddings.
    
    Usage:
        db = FaceDatabase()
        db.add_face("Gaurav", embedding_vector)
        results = db.search("Gaurav")
        all_data = db.get_all()
    """

    def __init__(self, db_type=None):
        """
        Initialize the face database.
        
        Args:
            db_type (str): Database type - 'sqlite' or 'json'
                           If None, loads from config.yaml
        """
        self.config = load_config()
        self.db_type = db_type or self.config['database']['type']
        
        if self.db_type == 'sqlite':
            self.db_path = self.config['database']['path']
            self._init_sqlite()
        elif self.db_type == 'json':
            self.db_path = self.config['database']['json_path']
            self._init_json()
        else:
            raise ValueError(f"Unknown database type: {self.db_type}")

    def _init_sqlite(self):
        """Initialize SQLite database."""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS faces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                embedding BLOB NOT NULL,
                image_path TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        
        cursor.execute('''
            CREATE INDEX IF NOT EXISTS idx_name ON faces(name)
        ''')
        
        conn.commit()
        conn.close()
        print(f"[✓] SQLite database initialized at {self.db_path}")

    def _init_json(self):
        """Initialize JSON database."""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        
        if not os.path.exists(self.db_path):
            with open(self.db_path, 'w') as f:
                json.dump({"faces": [], "metadata": {"total": 0, "persons": []}}, f, indent=2)
        
        print(f"[✓] JSON database initialized at {self.db_path}")

    def add_face(self, name, embedding, image_path=None):
        """
        Add a new face to the database.
        
        Args:
            name (str): Person's name
            embedding (numpy.ndarray): 128-d face embedding
            image_path (str, optional): Path to the original face image
            
        Returns:
            int: ID of the inserted record
        """
        if self.db_type == 'sqlite':
            return self._add_sqlite(name, embedding, image_path)
        elif self.db_type == 'json':
            return self._add_json(name, embedding, image_path)

    def _add_sqlite(self, name, embedding, image_path):
        """Add face to SQLite database."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        embedding_bytes = embedding.tobytes()
        
        cursor.execute(
            'INSERT INTO faces (name, embedding, image_path) VALUES (?, ?, ?)',
            (name, embedding_bytes, image_path)
        )
        
        face_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        print(f"[✓] Face added: {name} (ID: {face_id})")
        return face_id

    def _add_json(self, name, embedding, image_path):
        """Add face to JSON database."""
        with open(self.db_path, 'r') as f:
            data = json.load(f)
        
        face_id = len(data['faces']) + 1
        
        face_entry = {
            "id": face_id,
            "name": name,
            "embedding": embedding.tolist(),
            "image_path": image_path,
            "created_at": datetime.now().isoformat()
        }
        
        data['faces'].append(face_entry)
        data['metadata']['total'] = len(data['faces'])
        
        if name not in data['metadata']['persons']:
            data['metadata']['persons'].append(name)
        
        with open(self.db_path, 'w') as f:
            json.dump(data, f, indent=2)
        
        print(f"[✓] Face added: {name} (ID: {face_id})")
        return face_id

    def get_all(self):
        """
        Get all face embeddings and labels from database.
        
        Returns:
            tuple: (embeddings_list, labels_list)
        """
        if self.db_type == 'sqlite':
            return self._get_all_sqlite()
        elif self.db_type == 'json':
            return self._get_all_json()

    def _get_all_sqlite(self):
        """Get all from SQLite."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT name, embedding FROM faces')
        rows = cursor.fetchall()
        conn.close()
        
        embeddings = []
        labels = []
        
        for name, emb_bytes in rows:
            embedding = np.frombuffer(emb_bytes, dtype=np.float64)
            embeddings.append(embedding)
            labels.append(name)
        
        return embeddings, labels

    def _get_all_json(self):
        """Get all from JSON."""
        with open(self.db_path, 'r') as f:
            data = json.load(f)
        
        embeddings = []
        labels = []
        
        for face in data['faces']:
            embeddings.append(np.array(face['embedding']))
            labels.append(face['name'])
        
        return embeddings, labels

    def search_by_name(self, name):
        """
        Search for faces by person name.
        
        Args:
            name (str): Person's name to search
            
        Returns:
            list: List of face records
        """
        if self.db_type == 'sqlite':
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute('SELECT id, name, image_path, created_at FROM faces WHERE name = ?', (name,))
            rows = cursor.fetchall()
            conn.close()
            return [{"id": r[0], "name": r[1], "image_path": r[2], "created_at": r[3]} for r in rows]
        
        elif self.db_type == 'json':
            with open(self.db_path, 'r') as f:
                data = json.load(f)
            return [f for f in data['faces'] if f['name'] == name]

    def delete_face(self, face_id):
        """
        Delete a face record by ID.
        
        Args:
            face_id (int): Face record ID
        """
        if self.db_type == 'sqlite':
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute('DELETE FROM faces WHERE id = ?', (face_id,))
            conn.commit()
            conn.close()
        
        elif self.db_type == 'json':
            with open(self.db_path, 'r') as f:
                data = json.load(f)
            data['faces'] = [f for f in data['faces'] if f['id'] != face_id]
            data['metadata']['total'] = len(data['faces'])
            with open(self.db_path, 'w') as f:
                json.dump(data, f, indent=2)
        
        print(f"[✓] Face ID {face_id} deleted")

    def delete_person(self, name):
        """
        Delete all face records for a person.
        
        Args:
            name (str): Person's name
        """
        if self.db_type == 'sqlite':
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute('DELETE FROM faces WHERE name = ?', (name,))
            deleted = cursor.rowcount
            conn.commit()
            conn.close()
        
        elif self.db_type == 'json':
            with open(self.db_path, 'r') as f:
                data = json.load(f)
            before = len(data['faces'])
            data['faces'] = [f for f in data['faces'] if f['name'] != name]
            deleted = before - len(data['faces'])
            data['metadata']['total'] = len(data['faces'])
            if name in data['metadata']['persons']:
                data['metadata']['persons'].remove(name)
            with open(self.db_path, 'w') as f:
                json.dump(data, f, indent=2)
        
        print(f"[✓] Deleted {deleted} records for '{name}'")

    def get_person_count(self):
        """Get the number of unique persons in database."""
        if self.db_type == 'sqlite':
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute('SELECT COUNT(DISTINCT name) FROM faces')
            count = cursor.fetchone()[0]
            conn.close()
            return count
        
        elif self.db_type == 'json':
            with open(self.db_path, 'r') as f:
                data = json.load(f)
            return len(data['metadata']['persons'])

    def get_total_faces(self):
        """Get total number of face records."""
        if self.db_type == 'sqlite':
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute('SELECT COUNT(*) FROM faces')
            count = cursor.fetchone()[0]
            conn.close()
            return count
        
        elif self.db_type == 'json':
            with open(self.db_path, 'r') as f:
                data = json.load(f)
            return data['metadata']['total']

    def list_persons(self):
        """Get list of all registered person names."""
        if self.db_type == 'sqlite':
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            cursor.execute('SELECT DISTINCT name FROM faces ORDER BY name')
            names = [row[0] for row in cursor.fetchall()]
            conn.close()
            return names
        
        elif self.db_type == 'json':
            with open(self.db_path, 'r') as f:
                data = json.load(f)
            return sorted(data['metadata']['persons'])


# --- Quick Test ---
if __name__ == "__main__":
    print("=" * 50)
    print("VISO AI — Database Module Test")
    print("=" * 50)
    
    db = FaceDatabase(db_type='json')
    
    # Add dummy face
    dummy_embedding = np.random.randn(128)
    db.add_face("Test_Person", dummy_embedding)
    
    # Get stats
    print(f"[→] Total persons: {db.get_person_count()}")
    print(f"[→] Total faces: {db.get_total_faces()}")
    print(f"[→] Persons: {db.list_persons()}")
    
    print("[✓] Database test completed")
