import cv2
import pandas as pd
import numpy as np
from typing import List, Tuple

def get_video_info(video_path: str):
    """Returns cap, fps, width, height, total_frames"""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Cannot open video {video_path}")
    
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    return cap, fps, width, height, total_frames

def save_annotations(data: List[dict], output_path: str):
    """Saves detections to CSV"""
    df = pd.DataFrame(data)
    # Ensure correct columns order: frame, x, y, visible
    if not df.empty:
        df = df[['frame', 'x', 'y', 'visible']]
    else:
        # Create empty with columns if no data
        df = pd.DataFrame(columns=['frame', 'x', 'y', 'visible'])
        
    df.to_csv(output_path, index=False)

def draw_trajectory(frame, trajectory: List[Tuple[float, float]], color=(0, 0, 255), thickness=2):
    """Draws trajectory on the frame"""
    if len(trajectory) < 2:
        return frame
    
    pts = np.array(trajectory, np.int32)
    pts = pts.reshape((-1, 1, 2))
    cv2.polylines(frame, [pts], False, color, thickness)
    return frame

def create_video_writer(output_path, fps, width, height):
    """Creates a VideoWriter object"""
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    return out
