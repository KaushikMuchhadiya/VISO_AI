"""
VISO AI — Utility Functions
=============================
Common utility functions used across the project.
"""

import os
import cv2
import numpy as np
import yaml
import time
from datetime import datetime


def load_config():
    """Load configuration from config.yaml"""
    config_path = os.path.join(os.path.dirname(__file__), '..', 'config', 'config.yaml')
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def ensure_dirs():
    """Create all required project directories."""
    dirs = [
        'data/raw',
        'data/processed',
        'data/embeddings',
        'models/face_detector',
        'models/face_recognizer',
        'models/classifier',
        'logs',
        'screenshots',
    ]
    
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        # Create .gitkeep for empty dirs
        gitkeep = os.path.join(d, '.gitkeep')
        if not os.path.exists(gitkeep):
            open(gitkeep, 'w').close()
    
    print("[✓] All project directories created")


def setup_logging(log_level='INFO'):
    """
    Setup logging configuration.
    
    Args:
        log_level (str): Logging level
        
    Returns:
        Logger instance
    """
    import logging
    
    config = load_config()
    log_file = config['logging']['log_file']
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    
    # Create logger
    logger = logging.getLogger('viso_ai')
    logger.setLevel(getattr(logging, log_level))
    
    # File handler
    fh = logging.FileHandler(log_file)
    fh.setLevel(getattr(logging, log_level))
    
    # Console handler
    ch = logging.StreamHandler()
    ch.setLevel(getattr(logging, log_level))
    
    # Formatter
    formatter = logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    fh.setFormatter(formatter)
    ch.setFormatter(formatter)
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    return logger


class FPSCounter:
    """Simple FPS counter for real-time video processing."""
    
    def __init__(self, avg_frames=30):
        self.avg_frames = avg_frames
        self.times = []
    
    def tick(self):
        """Record a frame timestamp."""
        self.times.append(time.time())
        if len(self.times) > self.avg_frames:
            self.times.pop(0)
    
    def get_fps(self):
        """Get the current averaged FPS."""
        if len(self.times) < 2:
            return 0.0
        elapsed = self.times[-1] - self.times[0]
        if elapsed == 0:
            return 0.0
        return (len(self.times) - 1) / elapsed


def draw_fancy_box(image, box, label, confidence, color=(0, 215, 255)):
    """
    Draw a futuristic neon bounding box with corners and glassmorphism label.
    """
    x, y, w, h = box
    t = 2 # thickness
    l = min(40, w // 4, h // 4) # corner length
    
    # Draw main rectangle (thin outline)
    cv2.rectangle(image, (x, y), (x + w, y + h), color, 1)
    
    # Draw neon corners (double thickness)
    thickness = 4
    # Top Left
    cv2.line(image, (x, y), (x + l, y), color, thickness)
    cv2.line(image, (x, y), (x, y + l), color, thickness)
    # Top Right
    cv2.line(image, (x + w, y), (x + w - l, y), color, thickness)
    cv2.line(image, (x + w, y), (x + w, y + l), color, thickness)
    # Bottom Left
    cv2.line(image, (x, y + h), (x + l, y + h), color, thickness)
    cv2.line(image, (x, y + h), (x, y + h - l), color, thickness)
    # Bottom Right
    cv2.line(image, (x + w, y + h), (x + w - l, y + h), color, thickness)
    cv2.line(image, (x + w, y + h), (x + w, y + h - l), color, thickness)
    
    # Draw Label Tag (Futuristic pill shape)
    label_text = f"{label.upper()} | {int(confidence*100)}%"
    (label_w, label_h), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_DUPLEX, 0.6, 1)
    
    # Background for label (Glass effect)
    overlay = image.copy()
    cv2.rectangle(overlay, (x, y - label_h - 20), (x + label_w + 20, y), color, -1)
    cv2.addWeighted(overlay, 0.7, image, 0.3, 0, image)
    
    # Text
    cv2.putText(image, label_text, (x + 10, y - 10), 
                cv2.FONT_HERSHEY_DUPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    
    return image


def print_banner():
    """Print VISO AI banner."""
    banner = """
    ╔══════════════════════════════════════════════════╗
    ║                                                  ║
    ║     🧠  VISO AI — Face Recognition System        ║
    ║         Intelligent • Fast • Accurate            ║
    ║                                                  ║
    ║         Version: 1.0.0                           ║
    ║         Author: Gaurav                           ║
    ║                                                  ║
    ╚══════════════════════════════════════════════════╝
    """
    print(banner)


if __name__ == "__main__":
    print_banner()
    ensure_dirs()
    print("[✓] Utility module ready")
