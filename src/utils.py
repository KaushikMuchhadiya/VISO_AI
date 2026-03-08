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


def draw_fancy_box(image, box, label, confidence, color=(0, 255, 0)):
    """
    Draw a fancy bounding box with rounded corners and label.
    
    Args:
        image (numpy.ndarray): Image to draw on
        box (tuple): (x, y, w, h)
        label (str): Label text
        confidence (float): Confidence score
        color (tuple): Box color (B, G, R)
    """
    x, y, w, h = box
    
    # Draw main rectangle
    cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)
    
    # Corner lines for fancy look
    corner_len = min(20, w // 4, h // 4)
    thickness = 3
    
    # Top-left
    cv2.line(image, (x, y), (x + corner_len, y), color, thickness)
    cv2.line(image, (x, y), (x, y + corner_len), color, thickness)
    # Top-right
    cv2.line(image, (x + w, y), (x + w - corner_len, y), color, thickness)
    cv2.line(image, (x + w, y), (x + w, y + corner_len), color, thickness)
    # Bottom-left
    cv2.line(image, (x, y + h), (x + corner_len, y + h), color, thickness)
    cv2.line(image, (x, y + h), (x, y + h - corner_len), color, thickness)
    # Bottom-right
    cv2.line(image, (x + w, y + h), (x + w - corner_len, y + h), color, thickness)
    cv2.line(image, (x + w, y + h), (x + w, y + h - corner_len), color, thickness)
    
    # Label background
    label_text = f"{label} ({confidence:.0%})"
    (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(image, (x, y - th - 12), (x + tw + 8, y), color, cv2.FILLED)
    cv2.putText(image, label_text, (x + 4, y - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
    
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
