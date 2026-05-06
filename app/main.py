"""
VISO AI — Main Application Entry Point
========================================
Initializes and runs the face recognition system.
"""

import sys
import os
import argparse

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import print_banner, ensure_dirs
from src.recognition_pipeline import RecognitionPipeline


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='VISO AI — Intelligent Face Recognition System',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python app/main.py --mode webcam              # Run webcam recognition
  python app/main.py --mode register --name Gaurav  # Register a new face
  python app/main.py --mode test --image test.jpg   # Test on an image
        """
    )
    
    parser.add_argument(
        '--mode', type=str, default='webcam',
        choices=['webcam', 'register', 'test', 'info'],
        help='Operation mode (default: webcam)'
    )
    parser.add_argument(
        '--name', type=str, default=None,
        help='Person name (for register mode)'
    )
    parser.add_argument(
        '--image', type=str, default=None,
        help='Image path (for test mode)'
    )
    parser.add_argument(
        '--detector', type=str, default=None,
        choices=['haar', 'dlib_hog', 'dlib_cnn', 'mtcnn', 'dnn'],
        help='Face detection method'
    )
    parser.add_argument(
        '--classifier', type=str, default=None,
        choices=['svm', 'knn', 'cosine'],
        help='Classifier method'
    )
    
    return parser.parse_args()


def run_info(pipeline):
    """Display database information."""
    print("\n📊 Database Info:")
    print(f"   Total persons: {pipeline.database.get_person_count()}")
    print(f"   Total faces:   {pipeline.database.get_total_faces()}")
    
    persons = pipeline.database.list_persons()
    if persons:
        print(f"   Registered:    {', '.join(persons)}")
    else:
        print("   No faces registered yet")


def main():
    """Main entry point."""
    args = parse_args()
    
    # Print banner
    print_banner()
    
    # Ensure directories exist
    ensure_dirs()
    
    if args.mode == 'webcam':
        print("\n🎥 Starting webcam recognition...")
        print("[→] Press 'q' to quit, 'r' to register a new face\n")
        
        # Import here to avoid circular imports  
        from app.webcam_recognizer import run_webcam
        run_webcam(
            detection_method=args.detector,
            classifier_method=args.classifier
        )
    
    elif args.mode == 'register':
        if args.name is None:
            print("[✗] Please provide a name: --name 'Person Name'")
            sys.exit(1)
        
        print(f"\n📸 Registering face for: {args.name}")
        from app.register_face import register_from_webcam
        register_from_webcam(args.name, detection_method=args.detector)
    
    elif args.mode == 'test':
        if args.image is None:
            print("[✗] Please provide an image: --image 'path/to/image.jpg'")
            sys.exit(1)
        
        print(f"\n🔍 Testing recognition on: {args.image}")
        pipeline = RecognitionPipeline(
            detection_method=args.detector,
            classifier_method=args.classifier
        )
        pipeline.load_database()
        
        import cv2
        image = cv2.imread(args.image)
        if image is None:
            print(f"[✗] Cannot read image: {args.image}")
            sys.exit(1)
        
        annotated, results = pipeline.recognize_and_draw(image)
        
        for r in results:
            print(f"   → {r['name']} (confidence: {r['confidence']:.4f})")
        
        cv2.imshow("VISO AI - Recognition Result", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    
    elif args.mode == 'info':
        pipeline = RecognitionPipeline(
            detection_method=args.detector or 'haar',
            classifier_method=args.classifier or 'cosine'
        )
        run_info(pipeline)


if __name__ == "__main__":
    main()
