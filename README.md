# EdgeFleetAI Cricket Ball Tracking

This project implements a cricket ball tracking pipeline using **YOLOv8 (Object Detection)** and **Trajectory Interpolation** to robustly track the ball even during fast motion or occlusions.

## Setup

1. **Install Dependencies**
   It is recommended to use a virtual environment.
   ```bash
   ./run.sh setup
   ```
   Or manually:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   # ultralytics will be installed
   ```

2. **Dataset**
   Place your video files (`.mp4`, `.avi`, `.mov`) in the `data/` folder.

## Usage

Run the pipeline:
```bash
./run.sh start
```
Or manually:
```bash
python3 code/main.py
```

## Outputs

- **Annotated Videos**: Saved in `results/` folder (filenames prefixed with `out_`).
- **CSV Annotations**: Saved in `annotations/` folder. Format: `frame, x, y, visible`.

## Approach

1. **Detection (Pass 1)**: The system runs **YOLOv8m** (fine-tuned on COCO 'sports ball' class) on every frame to detect candidate ball positions.
2. **Refinement**:
   - **Interpolation**: Linear interpolation fills in missing detections (up to 5 frames gap) to handle fast motion where the detector might miss the ball.
   - **Trajectory Smoothing**: Ensures consistent tracking paths.
3. **Visualization (Pass 2)**: Generates the final video overlaying the tracking dots and trajectory.

## Requirements

- Python 3.10+
- PyTorch
- OpenCV
- Ultralytics (YOLOv8)
- Pandas
