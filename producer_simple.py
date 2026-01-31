
"""
Simple Producer: Reads images from your PC, runs YOLOv5, writes to shared memory.
"""

import cv2
import numpy as np
import mmap
import time
import signal
import sys
import os
import glob


SHM_NAME = "YoloIPC_SharedMemory"
INPUT_WIDTH = 640
INPUT_HEIGHT = 640
CHANNELS = 3
IMAGE_SIZE = INPUT_WIDTH * INPUT_HEIGHT * CHANNELS
SHM_SIZE = IMAGE_SIZE + 1
CONF_THRESHOLD = 0.25
NMS_THRESHOLD = 0.45


CLASS_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
]

running = True

def signal_handler(sig, frame):
    global running
    print("\nStopping producer...")
    running = False

signal.signal(signal.SIGINT, signal_handler)

def draw_detections(frame, detections):
    """Draw bounding boxes on frame."""
    for det in detections:
        x, y, w, h = det['box']
        class_id = det['class_id']
        confidence = det['confidence']
        
       
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # Draw label
        label = f"{CLASS_NAMES[class_id]}: {confidence:.2f}"
        (label_w, label_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x, y - label_h - 10), (x + label_w, y), (0, 255, 0), -1)
        cv2.putText(frame, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    
    return frame

def main():
    global running

    try:
        print("\n" + "="*60)
        print("YOLOv5 IPC PRODUCER - Image Processing Mode")
        print("="*60)
        
        
        print("\nEnter the path to:")
        print("  - A single image file (e.g., C:\\Images\\photo.jpg)")
        print("  - A folder containing images (e.g., C:\\Images\\)")
        print()
        path = input("Path: ").strip().strip('"')
        
        if not os.path.exists(path):
            print(f"Error: Path does not exist: {path}")
            return 1
        
       
        images = []
        if os.path.isfile(path):
           
            img = cv2.imread(path)
            if img is None:
                print(f"Error: Cannot read image: {path}")
                return 1
            images.append((path, img))
            print(f"✓ Loaded 1 image")
        else:
            
            extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.JPG', '*.JPEG', '*.PNG']
            for ext in extensions:
                images.extend([(f, cv2.imread(f)) for f in glob.glob(os.path.join(path, ext))])
            images = [(f, img) for f, img in images if img is not None]
            
            if not images:
                print(f"Error: No valid images found in: {path}")
                return 1
            print(f"✓ Loaded {len(images)} images")
        

        print("\nLoading YOLOv5 model...")
        net = cv2.dnn.readNetFromONNX("yolov5s.onnx")
        print("✓ Model loaded")

        print("Creating shared memory...")
        shm_map = mmap.mmap(-1, SHM_SIZE, tagname=SHM_NAME)
        shm_map[0] = 0
        print(f"✓ Shared memory created: {SHM_NAME}")
        
        print("\n" + "="*60)
        print("PROCESSING STARTED - Press Ctrl+C to stop")
        print("="*60 + "\n")
        
        frame_count = 0
        img_idx = 0
        
        while running:
          
            img_path, frame = images[img_idx]
            img_idx = (img_idx + 1) % len(images)
            
          
            frame = frame.copy()
            orig_h, orig_w = frame.shape[:2]
            
        
            blob = cv2.dnn.blobFromImage(frame, 1/255.0, (INPUT_WIDTH, INPUT_HEIGHT), 
                                         swapRB=True, crop=False)
            
           
            net.setInput(blob)
            output = net.forward()
            
            
            output = output[0]  
            
            detections = []
            for detection in output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id] * detection[4]
                
                if confidence > CONF_THRESHOLD:
                    
                    cx, cy, w, h = detection[0:4]
                    
                   
                    x = int((cx - w/2) * orig_w)
                    y = int((cy - h/2) * orig_h)
                    width = int(w * orig_w)
                    height = int(h * orig_h)
                    
                    detections.append({
                        'box': [x, y, width, height],
                        'class_id': int(class_id),
                        'confidence': float(confidence)
                    })
            
          
            if detections:
                boxes = [d['box'] for d in detections]
                confidences = [d['confidence'] for d in detections]
                indices = cv2.dnn.NMSBoxes(boxes, confidences, CONF_THRESHOLD, NMS_THRESHOLD)
                
                if len(indices) > 0:
                    detections = [detections[i] for i in indices.flatten()]
                else:
                    detections = []
            
           
            frame = draw_detections(frame, detections)
            
           
            frame = cv2.resize(frame, (INPUT_WIDTH, INPUT_HEIGHT))
            
            
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
           
            while running and shm_map[0] != 0:
                time.sleep(0.001)
            
            if not running:
                break
            
           
            shm_map[1:SHM_SIZE] = frame_rgb.tobytes()
            shm_map[0] = 1
            
            frame_count += 1
            print(f"Frame {frame_count}: {len(detections)} detections | {os.path.basename(img_path)}")
            
            time.sleep(0.1)  
        

        shm_map.close()
        print("\nProducer stopped.")
        
    except FileNotFoundError:
        print("Error: yolov5s.onnx not found!")
        return 1
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    sys.exit(main())
