"""
VISO AI — Real-time Webcam Face Recognition
=============================================
Opens webcam feed and runs real-time face recognition.
"""

import sys
import os
import cv2
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.recognition_pipeline import RecognitionPipeline
from src.utils import FPSCounter, draw_fancy_box, load_config
from src.attendance import AttendanceManager
from src.liveness import LivenessDetector, BlinkTracker

def run_webcam(detection_method=None, classifier_method=None):
    """
    Run real-time face recognition using webcam.
    
    Args:
        detection_method (str): Face detection method
        classifier_method (str): Classifier method
    """
    config = load_config()
    
    # Initialize pipeline, attendance manager, and liveness detector
    pipeline = RecognitionPipeline(
        detection_method=detection_method,
        classifier_method=classifier_method
    )
    pipeline.load_database()
    attendance_mgr = AttendanceManager()
    liveness_detector = LivenessDetector()
    blink_tracker = BlinkTracker()
    
    # Setup camera with auto-fallback
    camera_source = config['camera']['source']
    resolution = config['camera']['resolution']
    
    cap = None
    # Try indices 0, 1, 2 if first fails
    for idx in [camera_source, 0, 1, 2]:
        print(f"[→] Trying camera index: {idx}")
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            print(f"[✓] Camera found on index {idx}")
            break
            
    if cap is None or not cap.isOpened():
        print("[✗] Cannot open any webcam! Please check connections.")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])
    
    fps_counter = FPSCounter()
    frame_count = 0
    process_every_n_frames = 1  # Fast for liveness!
    results = []
    
    print("\n🎥 Webcam Recognition + Liveness Started!")
    print("─" * 40)
    print("Security: BLINK TO MARK ATTENDANCE")
    print("Press 'q' to quit")
    print("─" * 40)
    
    # History tracking
    history = []
    max_history = 5
    
    # Create window once outside the loop
    cv2.namedWindow("VISO AI — Face Recognition", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("VISO AI — Face Recognition", 800, 600)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[✗] Cannot read frame")
            break
        
        fps_counter.tick()
        frame_count += 1
        
        # Performance optimization: Process recognition only every N frames
        if frame_count % process_every_n_frames == 0:
            results = pipeline.recognize(frame)
            
            # Update history and MARK ATTENDANCE (with liveness check)
            for r in results:
                name = r['name']
                landmarks = r.get('landmarks')
                
                if name != config['recognition']['unknown_label'] and landmarks is not None:
                    # LIVENESS CHECK: EAR & Blink Tracking
                    ear = liveness_detector.detect_blink(landmarks)
                    blinked, total_blinks = blink_tracker.update(name, ear)
                    
                    r['ear'] = ear
                    r['blinks'] = total_blinks
                    r['is_live'] = total_blinks > 0
                    
                    # Mark attendance ONLY AFTER BLINK (Liveness)
                    if r['is_live']:
                        marked = attendance_mgr.mark_attendance(name)
                        
                        if name not in [h['name'] for h in history]:
                            status = "PRESENT (LIVE)" if marked else "LIVE"
                            history.insert(0, {'name': name, 'time': datetime.now().strftime('%H:%M:%S'), 'status': status})
                            if len(history) > max_history:
                                history.pop()
        
        # Draw results
        annotated = frame.copy()
        h, w = annotated.shape[:2]
        
        # --- DRAW ATTENDANCE DASHBOARD ---
        # Top Header Bar
        overlay = annotated.copy()
        cv2.rectangle(overlay, (0, 0), (w, 50), (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.6, annotated, 0.4, 0, annotated)
        
        # Attendance Status Panel (Right side)
        cv2.rectangle(annotated, (w - 220, 60), (w - 10, 240), (50, 50, 50), 1)
        cv2.putText(annotated, "ACTIVITY & LIVENESS", (w - 210, 80), 
                    cv2.FONT_HERSHEY_DUPLEX, 0.4, (0, 215, 255), 1)
        
        for i, entry in enumerate(history):
            text = f"{entry['name']} - {entry['status']}"
            cv2.putText(annotated, text, (w - 210, 110 + i*25), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

        for result in results:
            # Color based on known/unknown (Neon Theme)
            name = result['name']
            confidence = result['confidence']
            is_live = result.get('is_live', False)
            blinks = result.get('blinks', 0)
            
            if name == config['recognition']['unknown_label']:
                color = (0, 0, 255)   # Red
                label_text = name
            else:
                color = (0, 215, 255) if is_live else (0, 165, 255)
                live_tag = " [LIVE]" if is_live else " [BLINK!]"
                label_text = f"{name}{live_tag}"
            
            # Draw fancy neon bounding box
            draw_fancy_box(annotated, result['box'], label_text, confidence, color)
        
        # Draw Dashboard Info
        stats = attendance_mgr.get_todays_stats()
        info_text = f"ATTENDANCE ACTIVE | TODAY: {stats['total_present']} | DB: {pipeline.database.get_person_count()}"
        cv2.putText(annotated, info_text, (20, 32),
                    cv2.FONT_HERSHEY_DUPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        
        # Show frame
        cv2.imshow("VISO AI — Face Recognition", annotated)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            print("\n[→] Quitting...")
            break
        
        elif key == ord('r'):
            # Register new face using a GUI dialog to avoid freezing
            print("\n📸 Register Mode")
            
            import tkinter as tk
            from tkinter import simpledialog
            
            # Create a hidden secondary window for the dialog
            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)  # Make sure it's on top
            
            name = simpledialog.askstring("VISO AI - Register", "Please enter person's name:", parent=root)
            root.destroy()
            
            if name:
                name = name.strip()
                print(f"[→] Capturing face for '{name}'...")
                print("[→] Press 'c' to capture, 'x' to cancel")
                
                # Window title update to show we are in register mode
                cv2.setWindowTitle("VISO AI — Face Recognition", f"REGISTERING: {name}")
                
                while True:
                    ret, reg_frame = cap.read()
                    if not ret:
                        break
                    
                    # Show detection preview
                    reg_annotated, faces = pipeline.detector.detect_and_draw(reg_frame)
                    
                    # Add fancy status text
                    cv2.rectangle(reg_annotated, (0, 0), (reg_annotated.shape[1], 40), (0, 165, 255), -1)
                    cv2.putText(reg_annotated, f"NAME: {name} | Press 'C' to Capture | 'X' to Cancel",
                                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    
                    cv2.imshow("VISO AI — Face Recognition", reg_annotated)
                    
                    reg_key = cv2.waitKey(1) & 0xFF
                    if reg_key == ord('c'):
                        success = pipeline.register_face(name, reg_frame)
                        if success:
                            # Show success message for 1 second
                            success_img = reg_frame.copy()
                            cv2.rectangle(success_img, (0, 0), (success_img.shape[1], success_img.shape[0]), (0, 200, 0), 10)
                            cv2.putText(success_img, "REGISTERED SUCCESS!", (150, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                            cv2.imshow("VISO AI — Face Recognition", success_img)
                            cv2.waitKey(1500)
                            print(f"[✓] '{name}' registered successfully!")
                        break
                    elif reg_key == ord('x'):
                        print("[→] Registration cancelled")
                        break
                
                # Restore window title
                cv2.setWindowTitle("VISO AI — Face Recognition", "VISO AI — Face Recognition")
        
        elif key == ord('s'):
            # Take screenshot
            os.makedirs('screenshots', exist_ok=True)
            filename = f"screenshots/capture_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(filename, annotated)
            print(f"[✓] Screenshot saved: {filename}")
    
    cap.release()
    cv2.destroyAllWindows()
    print("[✓] Webcam recognition stopped")


if __name__ == "__main__":
    run_webcam()
