"""
VISO AI — Liveness Detection (Blink Detection)
==============================================
Protects the system from photo/video spoofing by detecting eye blinks.
"""

import numpy as np
from scipy.spatial import distance as dist

class LivenessDetector:
    def __init__(self, blink_threshold=0.25, consecutive_frames=2):
        self.blink_threshold = blink_threshold
        self.consecutive_frames = consecutive_frames
        
        # Landmark indices for eyes in dlib 68-point model
        self.LEFT_EYE = [36, 37, 38, 39, 40, 41]
        self.RIGHT_EYE = [42, 43, 44, 45, 46, 47]

    def eye_aspect_ratio(self, eye_landmarks):
        """Calculate Eye Aspect Ratio (EAR) to detect opening/closing."""
        # Vertical landmarks
        A = dist.euclidean(eye_landmarks[1], eye_landmarks[5])
        B = dist.euclidean(eye_landmarks[2], eye_landmarks[4])
        # Horizontal landmarks
        C = dist.euclidean(eye_landmarks[0], eye_landmarks[3])
        
        # EAR formula
        ear = (A + B) / (2.0 * C)
        return ear

    def detect_blink(self, landmarks):
        """
        Check if eyes are closed based on landmarks.
        Returns EAR value. Normal EAR is ~0.3, blink is < 0.2.
        """
        left_eye = landmarks[self.LEFT_EYE]
        right_eye = landmarks[self.RIGHT_EYE]
        
        left_ear = self.eye_aspect_ratio(left_eye)
        right_ear = self.eye_aspect_ratio(right_eye)
        
        # Average EAR for both eyes
        return (left_ear + right_ear) / 2.0

class BlinkTracker:
    """Tracks blinks for multiple people session-wise."""
    def __init__(self, threshold=0.18):
        self.threshold = threshold
        self.counters = {} # person_name -> frame_counter
        self.blink_counts = {} # person_name -> total_blinks
        self.is_closed = {} # person_name -> bool

    def update(self, name, ear):
        """Update blink state for a person. Returns True if a new blink happened."""
        if name not in self.counters:
            self.counters[name] = 0
            self.blink_counts[name] = 0
            self.is_closed[name] = False
            
        blink_occurred = False
        
        if ear < self.threshold:
            self.counters[name] += 1
            self.is_closed[name] = True
        else:
            # If eyes were closed for enough frames before opening, count as blink
            if self.counters[name] >= 2:
                self.blink_counts[name] += 1
                blink_occurred = True
            
            self.counters[name] = 0
            self.is_closed[name] = False
            
        return blink_occurred, self.blink_counts[name]
