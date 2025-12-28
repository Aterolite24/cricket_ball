import os
import glob
import cv2
import numpy as np
from tqdm import tqdm
from utils import get_video_info, save_annotations, create_video_writer, draw_trajectory
from detector import BallDetector
from tracker import BallTracker, SAM2_AVAILABLE

DATASET_EXTENSIONS = ['*.mp4', '*.avi', '*.MOV', '*.mov']

def interpolate_detections(detections, max_gap=5):
    """
    Interpolates missing detections in the list of {'frame', 'x', 'y', 'visible'} dicts.
    """
    if not detections:
        return []
    
    df = pd.DataFrame(detections)
    if df.empty:
        return detections
        
    # Mark missing as NaN for interpolation
    df.loc[df['visible'] == 0, ['x', 'y']] = np.nan
    
    # Interpolate
    df['x'] = df['x'].interpolate(method='linear', limit=max_gap, limit_direction='both')
    df['y'] = df['y'].interpolate(method='linear', limit=max_gap, limit_direction='both')
    
    # Fill remaining NaNs with -1 (if gap too large) and update visible
    # Actually, if we interpolated, it means it IS visible now.
    # We should update visible flag if x/y are valid
    
    # Logic: if simple interpolate filled it, it's valid.
    # But we need to be careful not to extrapolate too much if not desired.
    # 'limit=5' avoids long interpolations.
    
    filled_mask = (detections_visible == 0) & (~df['x'].isna())
    # We need to reconstruct the list
    
    output = []
    for i, row in df.iterrows():
        x = row['x']
        y = row['y']
        
        if pd.isna(x) or pd.isna(y):
            output.append({'frame': int(row['frame']), 'x': -1, 'y': -1, 'visible': 0})
        else:
            # If it was originally 0 but now has value, it's interpolated
            # We mark it as visible=1 (inferred)
            output.append({'frame': int(row['frame']), 'x': int(round(x)), 'y': int(round(y)), 'visible': 1})
            
    return output

def process_single_video(video_path, output_dir):
    video_name = os.path.basename(video_path)
    print(f"Processing {video_name}...")
    
    cap, fps, width, height, total_frames = get_video_info(video_path)
    
    # Check if output exists (CSV is safer as it's written last)
    csv_path = os.path.join("annotations", f"{os.path.splitext(video_name)[0]}.csv")
    out_video_path = os.path.join(output_dir, f"out_{video_name}")
    
    if os.path.exists(csv_path) and os.path.exists(out_video_path):
        print(f"Output for {video_name} already exists. Skipping.")
        cap.release()
        return
    detector = BallDetector(model_path="yolov8m.pt")
    
    # Pass 1: Detection
    print("Pass 1: Running Object Detection...")
    raw_detections = []
    
    # For progress bar
    pbar = tqdm(total=total_frames, desc="Detecting")
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
        
        det = detector.detect(frame)
        if det:
            cx, cy = det
            raw_detections.append({'frame': frame_idx, 'x': cx, 'y': cy, 'visible': 1})
        else:
            raw_detections.append({'frame': frame_idx, 'x': -1, 'y': -1, 'visible': 0})
            
        pbar.update(1)
    
    pbar.close()
    
    # Interpolate
    print("Interpolating trajectory...")
    import pandas as pd # Ensure pandas is available locally if not global
    
    # Helper to clean/interpolate
    # Simple pandas interpolation
    df = pd.DataFrame(raw_detections)
    if not df.empty:
        # Set missing to NaN
        df.loc[df['visible'] == 0, ['x', 'y']] = np.nan
        
        # Interpolate
        # limit=5 frames gap filling, inside only (no extrapolation)
        df['x'] = df['x'].interpolate(method='linear', limit=5, limit_area='inside')
        df['y'] = df['y'].interpolate(method='linear', limit=5, limit_area='inside')
        
        # Determine visibility
        # If we have a value now, it is visible
        df['visible'] = df['x'].notna().astype(int)
        
        # Fill remaining NaNs (start/end of video or huge gaps) with -1
        df = df.fillna(-1)
        
        final_annotations = []
        for _, row in df.iterrows():
            final_annotations.append({
                'frame': int(row['frame']),
                'x': int(row['x']),
                'y': int(row['y']),
                'visible': int(row['visible'])
            })
    else:
        final_annotations = raw_detections

    # Pass 2: Visualization
    print("Pass 2: Generating Output Video...")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    
    os.makedirs(output_dir, exist_ok=True)
    out_video_path = os.path.join(output_dir, f"out_{video_name}")
    out = create_video_writer(out_video_path, fps, width, height)
    
    trajectory = []
    
    # Convert list to dict for fast lookup
    det_map = {d['frame']: (d['x'], d['y'], d['visible']) for d in final_annotations}
    
    for i in tqdm(range(total_frames), desc="Writing"):
        ret, frame = cap.read()
        if not ret: break
        
        if i in det_map:
            cx, cy, vis = det_map[i]
            if vis == 1 and cx != -1:
                cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
                trajectory.append((cx, cy))
        
        draw_trajectory(frame, trajectory)
        out.write(frame)
        
    cap.release()
    out.release()
    
    # Save CSV
    csv_path = os.path.join("annotations", f"{os.path.splitext(video_name)[0]}.csv")
    os.makedirs("annotations", exist_ok=True)
    save_annotations(final_annotations, csv_path)
    print(f"Saved results to {out_video_path} and {csv_path}")

def main():
    videos = []
    for ext in DATASET_EXTENSIONS:
        videos.extend(glob.glob(ext))
        
    if not videos:
        # Check subfolders (e.g. data/)
        for ext in DATASET_EXTENSIONS:
            videos.extend(glob.glob(os.path.join('data', ext)))
            
    if not videos:
        print("No videos found in current directory or data/ subdirectory.")
        print("Please place the dataset videos here.")
        return

    print(f"Found {len(videos)} videos.")
    
    for video in videos:
        try:
            process_single_video(video, "results")
        except Exception as e:
            print(f"Failed to process {video}: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()
