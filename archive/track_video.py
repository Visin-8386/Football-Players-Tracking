"""
Track football players in video using trained YOLOv11 model
"""
import cv2
import time
from pathlib import Path
from ultralytics import YOLO
from tqdm import tqdm

# === Paths ===
MODEL_PATH = Path(r"D:\Football-Players-Tracking-main\best.pt")
VIDEO_PATH = Path(r"D:\Football-Players-Tracking-main\video.mp4\video.mp4")
OUTPUT_PATH = Path(r"D:\Football-Players-Tracking-main\tracked_output.mp4")

# === Config ===
CONF_THRESHOLD = 0.25
TRACKER = 'botsort.yaml'

# === Classes & Colors ===
CLASS_NAMES = {0: "football", 1: "player"}
CLASS_COLORS = {
    "football": (0, 255, 255),    # Cyan
    "player": (0, 0, 255)          # Red
}

def draw_detections(frame, boxes, class_names, colors):
    """Draw bounding boxes with tracking IDs"""
    annotated = frame.copy()
    
    if boxes is None or len(boxes) == 0:
        return annotated
    
    for box in boxes:
        try:
            # Get coordinates
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            
            # Get class & confidence
            cls_id = int(box.cls[0].cpu().numpy())
            cls_name = class_names.get(cls_id, "unknown")
            conf = float(box.conf[0].cpu().numpy())
            color = colors.get(cls_name, (255, 255, 255))
            
            # Draw box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            
            # Prepare label with tracking ID
            if hasattr(box, 'id') and box.id is not None:
                track_id = int(box.id[0].cpu().numpy())
                label = f"ID:{track_id} {cls_name} {conf:.2f}"
            else:
                label = f"{cls_name} {conf:.2f}"
            
            # Draw label background
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(annotated, (x1, y1-h-10), (x1+w, y1), color, -1)
            cv2.putText(annotated, label, (x1, y1-5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2)
        except Exception as e:
            print(f"Warning: Error drawing box - {e}")
            continue
    
    return annotated

def main():
    # Validate paths
    if not MODEL_PATH.exists():
        print(f"❌ Model not found: {MODEL_PATH}")
        return
    
    if not VIDEO_PATH.exists():
        print(f"❌ Video not found: {VIDEO_PATH}")
        return
    
    print(f"✅ Model: {MODEL_PATH}")
    print(f"✅ Video: {VIDEO_PATH}")
    print(f"📁 Output: {OUTPUT_PATH}")
    
    # Load model
    print(f"\n🤖 Loading model...")
    model = YOLO(str(MODEL_PATH))
    print(f"✅ Model loaded!")
    
    # Open video
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"\n📹 Video Info:")
    print(f"   Resolution: {width}x{height}")
    print(f"   FPS: {fps}")
    print(f"   Frames: {total_frames}")
    print(f"   Duration: {total_frames/fps:.1f}s")
    
    # Setup writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(str(OUTPUT_PATH), fourcc, fps, (width, height))
    
    # Process video
    print(f"\n🎯 Tracking with {TRACKER}...")
    frame_count = 0
    start_time = time.time()
    
    with tqdm(total=total_frames, desc="Processing", unit="frame") as pbar:
        while True:
            success, frame = cap.read()
            if not success:
                break
            
            try:
                # Track objects
                results = model.track(
                    frame,
                    conf=CONF_THRESHOLD,
                    persist=True,
                    tracker=TRACKER,
                    verbose=False
                )
                
                # Get boxes
                boxes = results[0].boxes if len(results) > 0 else []
                
                # Annotate
                annotated = draw_detections(frame, boxes, CLASS_NAMES, CLASS_COLORS)
                writer.write(annotated)
                
            except Exception as e:
                # On error, write original frame
                print(f"\nWarning: Error on frame {frame_count} - {e}")
                writer.write(frame)
            
            frame_count += 1
            
            # Update FPS every 30 frames
            if frame_count % 30 == 0:
                elapsed = time.time() - start_time
                current_fps = frame_count / elapsed if elapsed > 0 else 0
                pbar.set_postfix({'FPS': f'{current_fps:.1f}'})
            
            pbar.update(1)
    
    # Cleanup
    cap.release()
    writer.release()
    
    # Final stats
    elapsed = time.time() - start_time
    avg_fps = frame_count / elapsed if elapsed > 0 else 0
    
    print(f"\n✅ Tracking Complete!")
    print(f"   Frames processed: {frame_count}/{total_frames}")
    print(f"   Time elapsed: {elapsed:.1f}s")
    print(f"   Average FPS: {avg_fps:.1f}")
    print(f"   Output saved: {OUTPUT_PATH}")
    print(f"\n🎬 You can now play the tracked video!")

if __name__ == "__main__":
    main()
