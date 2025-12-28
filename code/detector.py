import cv2
import numpy as np
from typing import Optional, Tuple
from ultralytics import YOLO

class BallDetector:
    def __init__(self, model_path: str = "yolov8m.pt"):
        """
        Initialize the YOLOv8 detector.
        args:
            model_path: Path or name of the YOLOv8 model to load. 
                        'yolov8n.pt' is fastest, 'yolov8m.pt' is a good balance.
                        It will be downloaded automatically if not present.
        """
        print(f"Initializing YOLOv8 Detector with {model_path}...")
        self.model = YOLO(model_path)
        # Class 32 is 'sports ball' in COCO dataset
        self.target_class = 32
        self.conf_threshold = 0.25

    def detect(self, frame) -> Optional[Tuple[int, int]]:
        """
        Detects the ball in the frame using YOLOv8.
        Returns:
            (cx, cy) of the highest confidence ball detection, or None.
        """
        # Run inference
        # verbose=False to reduce clutter
        results = self.model(frame, verbose=False)
        
        best_conf = 0.0
        best_center = None
        
        # Determine valid detections
        # YOLO results[0].boxes contains the detection boxes
        if results and len(results) > 0:
            boxes = results[0].boxes
            
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                
                if cls_id == self.target_class and conf > self.conf_threshold:
                    if conf > best_conf:
                        best_conf = conf
                        # Get box coordinates (x1, y1, x2, y2)
                        x1, y1, x2, y2 = box.xyxy[0].tolist()
                        cx = int((x1 + x2) / 2)
                        cy = int((y1 + y2) / 2)
                        best_center = (cx, cy)
                        
        return best_center
