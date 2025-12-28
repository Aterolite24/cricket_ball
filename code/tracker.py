import os
import sys
import numpy as np
import torch
import cv2

# Try to import SAM 2
try:
    from sam2.build_sam import build_sam2_video_predictor
    SAM2_AVAILABLE = True
except ImportError:
    SAM2_AVAILABLE = False
    print("Warning: SAM 2 not installed. Tracker will fail or fallback.")

class BallTracker:
    def __init__(self, model_size="tiny", device="cpu"):
        self.device = device
        self.model_size = model_size
        self.predictor = None
        self.inference_state = None
        self.checkpoint_dir = "checkpoints"
        
        # simplified config mapping
        self.cfg_map = {
            "tiny": "sam2_hiera_t.yaml",
            "small": "sam2_hiera_s.yaml", 
            # add others if needed
        }
        self.ckpt_map = {
            "tiny": "sam2_hiera_tiny.pt",
            "small": "sam2_hiera_small.pt",
        }
        
    def download_checkpoint(self):
        """Downloads the checkpoint if not exists"""
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        ckpt_name = self.ckpt_map.get(self.model_size, "sam2_hiera_tiny.pt")
        ckpt_path = os.path.join(self.checkpoint_dir, ckpt_name)
        
        if not os.path.exists(ckpt_path):
            print(f"Downloading {ckpt_name}...")
            # Use curl or wget
            url = f"https://dl.fbaipublicfiles.com/segment_anything_2/072824/{ckpt_name}"
            ret = os.system(f"wget -P {self.checkpoint_dir} {url}")
            if ret != 0:
                print(f"Failed to download {url}")
                return None
        return ckpt_path

    def initialize(self, video_path):
        if not SAM2_AVAILABLE:
            raise ImportError("SAM 2 library not found")
            
        ckpt_path = self.download_checkpoint()
        if not ckpt_path:
            raise FileNotFoundError("Could not find or download SAM 2 checkpoint")
            
        # We assume the config file is findable by the library or we need to provide path
        # If installed via pip, configs might be in site-packages
        # For now, let's try passing the config name directly if the library supports it,
        # otherwise we might need to be more clever.
        # Note: sam2 code usually expects a config *file* path.
        # We might need to locate the config in site-packages.
        
        try:
            # Attempt to find config
            import sam2
            package_dir = os.path.dirname(sam2.__file__)
            cfg_path = os.path.join(package_dir, "configs", "sam2", self.cfg_map[self.model_size])
            if not os.path.exists(cfg_path):
                 # Fallback: try local relative path if user cloned it (they didn't)
                 # Or just try the name, maybe build_sam2 handles it
                 cfg_path = self.cfg_map[self.model_size]
            
            self.predictor = build_sam2_video_predictor(cfg_path, ckpt_path, device=self.device)
            self.inference_state = self.predictor.init_state(video_path=video_path)
            print("SAM 2 initialized successfully")
        except Exception as e:
            print(f"Error initializing SAM 2: {e}")
            raise

    def track(self, start_frame_idx, start_point):
        """
        Runs tracking from a starting point.
        start_point: (x, y)
        """
        if self.predictor is None:
            return {}

        # Add new point
        # SAM 2 expects points as numpy arrays
        points = np.array([start_point], dtype=np.float32)
        labels = np.array([1], dtype=np.int32) # 1 = positive click
        
        _, out_obj_ids, out_mask_logits = self.predictor.add_new_points_or_box(
            inference_state=self.inference_state,
            frame_idx=start_frame_idx,
            obj_id=1,
            points=points,
            labels=labels,
        )
        
        # Propagate
        results = {}
        for out_frame_idx, out_obj_ids, out_mask_logits in self.predictor.propagate_in_video(self.inference_state):
            # Extract centroid from mask
            # Masks are (N, H, W)
            mask = (out_mask_logits[0] > 0.0).cpu().numpy().astype(np.uint8)
            
            # Assuming single object
            if mask.sum() > 0:
                # Find centroid
                M = cv2.moments(mask[0])
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    results[out_frame_idx] = (cx, cy)
            else:
                 results[out_frame_idx] = (-1, -1)
                 
        return results
