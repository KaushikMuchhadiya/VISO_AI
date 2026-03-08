"""
VISO AI — Real-time Webcam Face Recognition
=============================================
Opens webcam feed and runs real-time face recognition.
"""

import sys
import os
import cv2

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.recognition_pipeline import RecognitionPipeline
from src.utils import FPSCounter, draw_fancy_box, load_config


def run_webcam(detection_method=None, classifier_method=None):
    """
    Run real-time face recognition using webcam.
    
    Args:
        detection_method (str): Face detection method
        classifier_method (str): Classifier method
    """
    config = load_config()
    
    # Initialize pipeline
    pipeline = RecognitionPipeline(
        detection_method=detection_method,
        classifier_method=classifier_method
    )
    pipeline.load_database()
    
    # Setup camera
    camera_source = config['camera']['source']
    resolution = config['camera']['resolution']
    
    cap = cv2.VideoCapture(camera_source)
    if not cap.isOpened():
        print("[✗] Cannot open webcam!")
        return
    
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, resolution[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, resolution[1])
    
    fps_counter = FPSCounter()
    
    print("\n🎥 Webcam Recognition Started!")
    print("─" * 40)
    print("Press 'q' to quit")
    print("Press 'r' to register new face")
    print("Press 's' to take screenshot")
    print("─" * 40)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[✗] Cannot read frame")
            break
        
        fps_counter.tick()
        
        # Run recognition
        results = pipeline.recognize(frame)
        
        # Draw results
        annotated = frame.copy()
        
        for result in results:
            x, y, w, h = result['box']
            name = result['name']
            confidence = result['confidence']
            
            # Color based on known/unknown
            if name == config['recognition']['unknown_label']:
                color = (0, 0, 255)   # Red for unknown
            else:
                color = (0, 255, 0)   # Green for known
            
            # Draw fancy bounding box
            draw_fancy_box(annotated, result['box'], name, confidence, color)
        
        # Draw FPS and info
        fps = fps_counter.get_fps()
        info_text = f"FPS: {fps:.1f} | Faces: {len(results)} | DB: {pipeline.database.get_person_count()} persons"
        cv2.putText(annotated, info_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # Draw VISO AI watermark
        cv2.putText(annotated, "VISO AI", (10, annotated.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)
        
        # Show frame
        cv2.imshow("VISO AI — Face Recognition", annotated)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            print("\n[→] Quitting...")
            break
        
        elif key == ord('r'):
            # Register new face
            print("\n📸 Register Mode")
            name = input("Enter person's name: ").strip()
            if name:
                print(f"[→] Capturing face for '{name}'...")
                print("[→] Press 'c' to capture, 'x' to cancel")
                
                while True:
                    ret, reg_frame = cap.read()
                    if not ret:
                        break
                    
                    # Show detection preview
                    reg_annotated, faces = pipeline.detector.detect_and_draw(reg_frame)
                    cv2.putText(reg_annotated, f"Register: {name} | Press 'c' to capture",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    cv2.imshow("VISO AI — Face Recognition", reg_annotated)
                    
                    reg_key = cv2.waitKey(1) & 0xFF
                    if reg_key == ord('c'):
                        success = pipeline.register_face(name, reg_frame)
                        if success:
                            print(f"[✓] '{name}' registered successfully!")
                        break
                    elif reg_key == ord('x'):
                        print("[→] Registration cancelled")
                        break
        
        elif key == ord('s'):
            # Take screenshot
            os.makedirs('screenshots', exist_ok=True)
            from datetime import datetime
            filename = f"screenshots/capture_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(filename, annotated)
            print(f"[✓] Screenshot saved: {filename}")
    
    cap.release()
    cv2.destroyAllWindows()
    print("[✓] Webcam recognition stopped")


if __name__ == "__main__":
    run_webcam()
