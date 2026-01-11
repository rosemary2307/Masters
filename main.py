#!/usr/bin/env python3
"""
Real-time YOLO Detection with Microscope Camera + Object Quantification
Tracks and counts unique objects across frames using pixel similarity
"""

import cv2
from ultralytics import YOLO
import os
import numpy as np
from datetime import datetime
from collections import defaultdict

# ============================================================================
# CONFIGURATION
# ============================================================================
YOLO_MODEL_PATH = "best.pt"
CAMERA_INDEX = 1  # Microscope camera
CONFIDENCE_THRESHOLD = 0.86
SAVE_FOLDER = "detections"
CROPS_FOLDER = "object_crops"

# Tracking parameters
IOU_THRESHOLD = 0.5  # Intersection over Union threshold for matching
SIMILARITY_THRESHOLD = 0.85  # Pixel similarity threshold (0-1)
MAX_FRAMES_MISSING = 30  # Max frames an object can be missing before considered gone

# Create folders
os.makedirs(SAVE_FOLDER, exist_ok=True)
os.makedirs(CROPS_FOLDER, exist_ok=True)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def calculate_iou(box1, box2):
    """Calculate Intersection over Union between two bounding boxes"""
    x1_min, y1_min, x1_max, y1_max = box1
    x2_min, y2_min, x2_max, y2_max = box2
    
    # Calculate intersection area
    x_left = max(x1_min, x2_min)
    y_top = max(y1_min, y2_min)
    x_right = min(x1_max, x2_max)
    y_bottom = min(y1_max, y2_max)
    
    if x_right < x_left or y_bottom < y_top:
        return 0.0
    
    intersection_area = (x_right - x_left) * (y_bottom - y_top)
    
    # Calculate union area
    box1_area = (x1_max - x1_min) * (y1_max - y1_min)
    box2_area = (x2_max - x2_min) * (y2_max - y2_min)
    union_area = box1_area + box2_area - intersection_area
    
    return intersection_area / union_area if union_area > 0 else 0.0


def calculate_image_similarity(img1, img2, method='ssim'):
    """Calculate similarity between two images"""
    # Resize images to same size for comparison
    target_size = (100, 100)
    img1_resized = cv2.resize(img1, target_size)
    img2_resized = cv2.resize(img2, target_size)
    
    if method == 'ssim':
        # Structural Similarity Index
        # Convert to grayscale if needed
        if len(img1_resized.shape) == 3:
            img1_gray = cv2.cvtColor(img1_resized, cv2.COLOR_BGR2GRAY)
            img2_gray = cv2.cvtColor(img2_resized, cv2.COLOR_BGR2GRAY)
        else:
            img1_gray = img1_resized
            img2_gray = img2_resized
        
        # Calculate mean squared error
        mse = np.mean((img1_gray.astype(float) - img2_gray.astype(float)) ** 2)
        
        # Convert MSE to similarity score (0-1)
        max_mse = 255.0 ** 2
        similarity = 1 - (mse / max_mse)
        
        return similarity
    
    elif method == 'histogram':
        # Histogram comparison
        if len(img1_resized.shape) == 3:
            hist1 = cv2.calcHist([img1_resized], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
            hist2 = cv2.calcHist([img2_resized], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
        else:
            hist1 = cv2.calcHist([img1_resized], [0], None, [256], [0, 256])
            hist2 = cv2.calcHist([img2_resized], [0], None, [256], [0, 256])
        
        hist1 = cv2.normalize(hist1, hist1).flatten()
        hist2 = cv2.normalize(hist2, hist2).flatten()
        
        # Correlation method (returns value between -1 and 1)
        similarity = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
        return similarity


def extract_crop(frame, bbox):
    """Extract cropped region from frame given bounding box"""
    x1, y1, x2, y2 = map(int, bbox)
    
    # Ensure coordinates are within frame bounds
    h, w = frame.shape[:2]
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w, x2)
    y2 = min(h, y2)
    
    crop = frame[y1:y2, x1:x2]
    return crop


# ============================================================================
# OBJECT TRACKER CLASS
# ============================================================================

class ObjectTracker:
    def __init__(self, iou_threshold=0.5, similarity_threshold=0.85, max_frames_missing=30):
        self.iou_threshold = iou_threshold
        self.similarity_threshold = similarity_threshold
        self.max_frames_missing = max_frames_missing
        
        self.tracked_objects = {}  # {id: {'bbox', 'crop', 'class', 'last_seen', 'count'}}
        self.next_id = 1
        self.total_unique_objects = 0
        self.class_counts = defaultdict(int)
    
    def update(self, frame, detections):
        """
        Update tracker with new detections
        detections: list of dicts with 'bbox', 'class', 'confidence'
        """
        current_frame_ids = []
        
        # Mark all existing objects as not seen this frame
        for obj_id in self.tracked_objects:
            self.tracked_objects[obj_id]['seen_this_frame'] = False
        
        # Process each detection
        for detection in detections:
            bbox = detection['bbox']
            class_name = detection['class']
            confidence = detection['confidence']
            
            # Extract crop
            crop = extract_crop(frame, bbox)
            
            if crop.size == 0:
                continue
            
            # Try to match with existing tracked objects
            matched_id = None
            best_match_score = 0
            
            for obj_id, obj_data in self.tracked_objects.items():
                # Check if same class
                if obj_data['class'] != class_name:
                    continue
                
                # Calculate IOU
                iou = calculate_iou(bbox, obj_data['bbox'])
                
                if iou > self.iou_threshold:
                    # Calculate image similarity
                    similarity = calculate_image_similarity(crop, obj_data['crop'])
                    
                    # Combined score (weighted average)
                    match_score = 0.6 * iou + 0.4 * similarity
                    
                    if match_score > best_match_score and similarity > self.similarity_threshold:
                        best_match_score = match_score
                        matched_id = obj_id
            
            # If matched, update existing object
            if matched_id is not None:
                self.tracked_objects[matched_id]['bbox'] = bbox
                self.tracked_objects[matched_id]['last_seen'] = 0
                self.tracked_objects[matched_id]['seen_this_frame'] = True
                self.tracked_objects[matched_id]['count'] += 1
                current_frame_ids.append(matched_id)
            else:
                # New object detected
                new_id = self.next_id
                self.next_id += 1
                
                self.tracked_objects[new_id] = {
                    'bbox': bbox,
                    'crop': crop.copy(),
                    'class': class_name,
                    'confidence': confidence,
                    'last_seen': 0,
                    'seen_this_frame': True,
                    'count': 1,
                    'first_detected': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                }
                
                self.total_unique_objects += 1
                self.class_counts[class_name] += 1
                current_frame_ids.append(new_id)
                
                # Save crop of new object
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                crop_filename = f"{CROPS_FOLDER}/{class_name}_id{new_id}_{timestamp}.jpg"
                cv2.imwrite(crop_filename, crop)
                print(f"🆕 New object detected: ID={new_id}, Class={class_name}")
        
        # Update last_seen counter for objects not seen this frame
        objects_to_remove = []
        for obj_id in self.tracked_objects:
            if not self.tracked_objects[obj_id]['seen_this_frame']:
                self.tracked_objects[obj_id]['last_seen'] += 1
                
                # Remove if missing for too long
                if self.tracked_objects[obj_id]['last_seen'] > self.max_frames_missing:
                    objects_to_remove.append(obj_id)
        
        # Remove old objects
        for obj_id in objects_to_remove:
            del self.tracked_objects[obj_id]
        
        return current_frame_ids
    
    def get_stats(self):
        """Get tracking statistics"""
        active_objects = len(self.tracked_objects)
        return {
            'total_unique': self.total_unique_objects,
            'active_now': active_objects,
            'by_class': dict(self.class_counts)
        }
    
    def draw_info(self, frame, current_ids):
        """Draw tracking information on frame"""
        for obj_id in current_ids:
            if obj_id in self.tracked_objects:
                obj = self.tracked_objects[obj_id]
                bbox = obj['bbox']
                x1, y1, x2, y2 = map(int, bbox)
                
                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Draw ID and class
                label = f"ID:{obj_id} {obj['class']}"
                cv2.putText(frame, label, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return frame


# ============================================================================
# LOAD YOLO MODEL
# ============================================================================
print("\n" + "="*60)
print("🔬 LOADING YOLO MODEL...")
print("="*60)

if not os.path.exists(YOLO_MODEL_PATH):
    print(f"❌ ERROR: YOLO model not found at {YOLO_MODEL_PATH}")
    exit(1)

yolo_model = YOLO(YOLO_MODEL_PATH)
print("✅ YOLO model loaded successfully!")
print(f"📋 Classes: {yolo_model.names}")
print("="*60)

# ============================================================================
# INITIALIZE CAMERA
# ============================================================================
print(f"\n🎥 Connecting to camera at index {CAMERA_INDEX}...")

cap = cv2.VideoCapture(CAMERA_INDEX)

if not cap.isOpened():
    print(f"❌ ERROR: Could not open camera at index {CAMERA_INDEX}")
    print("\n💡 TIP: Run 'python3 find_cameras.py' to find available cameras")
    exit(1)

# Get camera properties
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

print("✅ Camera connected successfully!")
print(f"   📐 Resolution: {width}x{height}")
print(f"   🎬 FPS: {fps}")
print("="*60)

# ============================================================================
# INITIALIZE TRACKER
# ============================================================================
tracker = ObjectTracker(
    iou_threshold=IOU_THRESHOLD,
    similarity_threshold=SIMILARITY_THRESHOLD,
    max_frames_missing=MAX_FRAMES_MISSING
)

# ============================================================================
# MAIN DETECTION LOOP
# ============================================================================
print("\n📺 CONTROLS:")
print("   'q' - Quit")
print("   's' - Save current frame")
print("   'r' - Reset tracking")
print("   '+' - Increase confidence threshold")
print("   '-' - Decrease confidence threshold")
print("   'p' - Print current statistics")
print("="*60 + "\n")

frame_count = 0
saved_count = 0

try:
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("❌ Failed to read frame from camera")
            break
        
        frame_count += 1
        
        # Run YOLO detection
        results = yolo_model.predict(
            source=frame,
            conf=CONFIDENCE_THRESHOLD,
            verbose=False
        )
        
        # Extract detections
        detections = []
        for box in results[0].boxes:
            bbox = box.xyxy[0].tolist()  # [x1, y1, x2, y2]
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            class_name = yolo_model.names[cls]
            
            detections.append({
                'bbox': bbox,
                'class': class_name,
                'confidence': conf
            })
        
        # Update tracker
        current_ids = tracker.update(frame, detections)
        
        # Draw tracking info
        display_frame = frame.copy()
        display_frame = tracker.draw_info(display_frame, current_ids)
        
        # Get statistics
        stats = tracker.get_stats()
        
        # Draw statistics panel
        panel_height = 120
        panel = np.zeros((panel_height, width, 3), dtype=np.uint8)
        
        y_pos = 25
        cv2.putText(panel, f"Total Unique Objects: {stats['total_unique']}", 
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        y_pos += 25
        cv2.putText(panel, f"Active Objects: {stats['active_now']}", 
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        y_pos += 25
        cv2.putText(panel, f"Confidence: {CONFIDENCE_THRESHOLD:.2f}", 
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        
        # Draw class counts
        y_pos += 25
        class_text = " | ".join([f"{cls}: {cnt}" for cls, cnt in stats['by_class'].items()])
        if class_text:
            cv2.putText(panel, f"By Class: {class_text}", 
                       (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Combine panel with frame
        final_frame = np.vstack([panel, display_frame])
        
        # Display frame
        cv2.imshow('Microscope - YOLO Detection + Quantification', final_frame)
        
        # Handle keyboard input
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            print("\n👋 Quitting...")
            break
        
        elif key == ord('s'):
            # Save current frame
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            filename = f"{SAVE_FOLDER}/tracked_{timestamp}.jpg"
            cv2.imwrite(filename, final_frame)
            saved_count += 1
            print(f"📸 Frame saved: {filename}")
        
        elif key == ord('r'):
            # Reset tracking
            tracker = ObjectTracker(
                iou_threshold=IOU_THRESHOLD,
                similarity_threshold=SIMILARITY_THRESHOLD,
                max_frames_missing=MAX_FRAMES_MISSING
            )
            print("🔄 Tracking reset")
        
        elif key == ord('+') or key == ord('='):
            # Increase confidence threshold
            CONFIDENCE_THRESHOLD = min(1.0, CONFIDENCE_THRESHOLD + 0.05)
            print(f"📈 Confidence threshold: {CONFIDENCE_THRESHOLD:.2f}")
        
        elif key == ord('-') or key == ord('_'):
            # Decrease confidence threshold
            CONFIDENCE_THRESHOLD = max(0.05, CONFIDENCE_THRESHOLD - 0.05)
            print(f"📉 Confidence threshold: {CONFIDENCE_THRESHOLD:.2f}")
        
        elif key == ord('p'):
            # Print statistics
            print("\n" + "="*60)
            print("📊 CURRENT STATISTICS")
            print("="*60)
            print(f"Total Unique Objects Detected: {stats['total_unique']}")
            print(f"Currently Active Objects: {stats['active_now']}")
            print(f"\nBreakdown by Class:")
            for class_name, count in stats['by_class'].items():
                print(f"  - {class_name}: {count}")
            print("="*60 + "\n")

except KeyboardInterrupt:
    print("\n\n⚠️  Interrupted by user")

finally:
    # Final statistics
    final_stats = tracker.get_stats()
    
    print("\n" + "="*60)
    print("📊 FINAL SESSION SUMMARY")
    print("="*60)
    print(f"Total frames processed: {frame_count}")
    print(f"Frames saved: {saved_count}")
    print(f"\n🔬 DETECTION RESULTS:")
    print(f"Total unique objects detected: {final_stats['total_unique']}")
    print(f"\nBreakdown by class:")
    for class_name, count in final_stats['by_class'].items():
        print(f"  - {class_name}: {count}")
    print("="*60)
    
    cap.release()
    cv2.destroyAllWindows()
    print("\n✅ Camera released and windows closed")
    print("👋 Goodbye!\n")