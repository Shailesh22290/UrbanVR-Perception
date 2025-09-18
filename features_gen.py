"""
Optimized feature extraction pipeline for VR Safety Perception.
- Object detection + tracking (YOLO)
- Depth estimation (Depth-Anything-V2 via transformers.pipeline)
- Per-object: class, confidence, proximity depth, speed (px/frame + optional m/s & km/h)
- Per-frame: semantic segmentation area percentages, object counts
- Visual outputs: overlay images, per-object masks
- CSV outputs: frame_summary.csv, object_details.csv

OPTIMIZATIONS:
- Batch processing for depth estimation
- Vectorized operations with NumPy
- Memory pooling and efficient data structures
- Parallel processing capabilities
- Smart caching and reuse
- Optimized image operations

Usage:
python generate_all_features_optimized.py --input-dir /path/to/frames \
    --weights /runs/segment/yolov8x_vr_safety_perception/weights/best.pt --output-dir ./Final_Data_Output \
    --fps 30 --focal-length-px 1000 --save-visuals True --batch-size 4
"""

import argparse
import math
import multiprocessing as mp
from pathlib import Path
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
import cv2
import torch
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO
from transformers import pipeline
import os
import sys
from collections import deque, defaultdict
from functools import lru_cache
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
import gc
from typing import List, Dict, Tuple, Optional, Union
import warnings
warnings.filterwarnings("ignore")

# Global memory pools for reuse
_mask_pool = [] 
_array_pool = {}

class MemoryManager:
    """Efficient memory management for arrays and masks"""
    
    @staticmethod
    def get_mask(shape: Tuple[int, int]) -> np.ndarray:
        """Get a reusable mask array"""
        global _mask_pool
        for i, mask in enumerate(_mask_pool):
            if mask.shape == shape:
                _mask_pool.pop(i)
                mask.fill(0)
                return mask
        return np.zeros(shape, dtype=np.uint8)
    
    @staticmethod
    def return_mask(mask: np.ndarray):
        """Return mask to pool for reuse"""
        global _mask_pool
        if len(_mask_pool) < 10:  # Limit pool size
            _mask_pool.append(mask)
    
    @staticmethod
    def get_array(shape: Tuple, dtype=np.float32) -> np.ndarray:
        """Get a reusable array"""
        key = (shape, dtype)
        global _array_pool
        if key in _array_pool and _array_pool[key]:
            return _array_pool[key].pop()
        return np.zeros(shape, dtype=dtype)
    
    @staticmethod
    def return_array(arr: np.ndarray):
        """Return array to pool"""
        key = (arr.shape, arr.dtype)
        global _array_pool
        if key not in _array_pool:
            _array_pool[key] = []
        if len(_array_pool[key]) < 5:  # Limit pool size per type
            _array_pool[key].append(arr)

class OptimizedDepthProcessor:
    """Optimized depth processing with batching and caching"""
    
    def __init__(self, device='cuda:0', batch_size=4):
        self.device = device
        self.batch_size = batch_size
        self.depth_estimator = pipeline(
            "depth-estimation",
            model="depth-anything/Depth-Anything-V2-Base-hf",
            device=device
        )
        self._depth_cache = {}
        self._cache_size = 0
        self._max_cache_size = 100
    
    def process_batch(self, frames: List[np.ndarray], frame_names: List[str]) -> List[np.ndarray]:
        """Process multiple frames in batch for better GPU utilization"""
        depth_maps = []
        uncached_frames = []
        uncached_indices = []
        
        # Check cache first
        for i, (frame, name) in enumerate(zip(frames, frame_names)):
            if name in self._depth_cache:
                depth_maps.append(self._depth_cache[name])
            else:
                uncached_frames.append(frame)
                uncached_indices.append(i)
                depth_maps.append(None)
        
        if uncached_frames:
            # Convert to PIL images
            pil_frames = [Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)) 
                         for frame in uncached_frames]
            
            # Batch process
            try:
                if len(pil_frames) == 1:
                    depth_results = [self.depth_estimator(pil_frames[0])]
                else:
                    depth_results = self.depth_estimator(pil_frames)
                
                # Process results
                for idx, result in enumerate(depth_results):
                    original_idx = uncached_indices[idx]
                    frame = uncached_frames[idx]
                    H, W = frame.shape[:2]
                    
                    # Extract depth map
                    if isinstance(result, list) and len(result) > 0:
                        depth_array = np.array(result[0].get("depth", np.zeros((H, W))))
                    elif isinstance(result, dict):
                        depth_array = np.array(result.get("depth", np.zeros((H, W))))
                    else:
                        depth_array = np.zeros((H, W), dtype=np.float32)
                    
                    # Normalize and resize
                    if depth_array.ndim == 3:
                        depth_array = depth_array[..., 0]
                    
                    depth_map = cv2.resize(
                        depth_array.astype(np.float32), 
                        (W, H), 
                        interpolation=cv2.INTER_LINEAR
                    )
                    
                    depth_maps[original_idx] = depth_map
                    
                    # Cache result
                    frame_name = frame_names[original_idx]
                    if self._cache_size < self._max_cache_size:
                        self._depth_cache[frame_name] = depth_map.copy()
                        self._cache_size += 1
                    
            except Exception as e:
                print(f"Batch depth estimation failed: {e}")
                # Fallback to zeros
                for idx in uncached_indices:
                    H, W = uncached_frames[idx - uncached_indices[0]].shape[:2]
                    depth_maps[idx] = np.zeros((H, W), dtype=np.float32)
        
        return depth_maps

# Optimized helper functions with vectorization
@lru_cache(maxsize=1000)
def _cached_contour_area(points_tuple):
    """Cached polygon area calculation"""
    try:
        pts = np.array(points_tuple, dtype=np.int32).reshape(-1, 2)
        return float(abs(cv2.contourArea(pts)))
    except:
        return 0.0

def calculate_mean_depth_vectorized(depth_map: np.ndarray, 
                                  polygon_or_mask: Union[np.ndarray, List],
                                  use_mask_pool: bool = True) -> float:
    """Vectorized depth calculation with memory pooling"""
    if depth_map is None or depth_map.size == 0:
        return 0.0
    
    h, w = depth_map.shape[:2]
    
    # Handle polygon input
    if isinstance(polygon_or_mask, (list, np.ndarray)):
        try:
            arr = np.asarray(polygon_or_mask)
            if arr.size == 0:
                return 0.0
            
            # Check if it's a polygon (shape Nx2)
            if arr.ndim == 2 and arr.shape[1] == 2:
                # Use memory pool for mask
                mask = MemoryManager.get_mask((h, w)) if use_mask_pool else np.zeros((h, w), dtype=np.uint8)
                try:
                    pts = arr.astype(np.int32)
                    cv2.fillPoly(mask, [pts], 1)
                    # Vectorized extraction
                    valid_depths = depth_map[mask == 1]
                    result = float(np.nanmean(valid_depths)) if valid_depths.size > 0 else 0.0
                finally:
                    if use_mask_pool:
                        MemoryManager.return_mask(mask)
                return result
            
            # Check if it's already a binary mask
            elif arr.shape == (h, w):
                valid_depths = depth_map[arr.astype(bool)]
                return float(np.nanmean(valid_depths)) if valid_depths.size > 0 else 0.0
                
        except Exception:
            pass
    
    return 0.0

def polygon_area_cached(polygon) -> float:
    """Cached polygon area calculation"""
    try:
        if isinstance(polygon, (list, np.ndarray)):
            pts = np.asarray(polygon)
            if pts.size > 0 and pts.ndim == 2:
                # Convert to tuple for caching
                points_tuple = tuple(map(tuple, pts.astype(np.int32)))
                return _cached_contour_area(points_tuple)
    except Exception:
        pass
    return 0.0

def mask_area_vectorized(mask: np.ndarray) -> float:
    """Vectorized mask area calculation"""
    return float(np.count_nonzero(mask)) if mask is not None and mask.size > 0 else 0.0

class OptimizedTracker:
    """Optimized tracking with vectorized speed calculations"""
    
    def __init__(self, max_history_len: int = 50, fps: float = 30.0, 
                 focal_length_px: float = 1000.0, default_depth: float = 10.0):
        self.track_history = {}
        self.max_history_len = max_history_len
        self.fps = fps
        self.focal_length_px = focal_length_px
        self.default_depth = default_depth
    
    def update_and_calculate_speeds(self, track_data: List[Dict], 
                                  frame_num: int, moving_classes: set) -> List[Dict]:
        """Vectorized speed calculation for multiple objects"""
        results = []
        
        # Group by track_id for batch processing
        current_positions = {}
        
        for data in track_data:
            track_id = data['track_id']
            class_name = data['class_name']
            cx, cy = data['center']
            proximity_depth = data['proximity_depth']
            
            speed_px_per_frame = 0.0
            speed_m_s = 0.0
            speed_km_h = 0.0
            
            if class_name in moving_classes:
                # Initialize track history if needed
                if track_id not in self.track_history:
                    self.track_history[track_id] = deque(maxlen=self.max_history_len)
                
                # Calculate speed if history exists
                if self.track_history[track_id]:
                    last_frame, last_x, last_y = self.track_history[track_id][-1]
                    delta_frames = max(1, frame_num - last_frame)
                    
                    # Vectorized distance calculation
                    pixel_dist = math.hypot(cx - last_x, cy - last_y)
                    speed_px_per_frame = pixel_dist / delta_frames
                    
                    # Real-world speed calculation
                    if proximity_depth > 0:
                        Z = proximity_depth
                    else:
                        Z = self.default_depth
                    
                    if Z > 0 and self.focal_length_px > 0:
                        real_disp_m = (pixel_dist * Z) / self.focal_length_px
                        speed_m_s = real_disp_m * (self.fps / delta_frames)
                        speed_km_h = speed_m_s * 3.6
                
                # Update history
                self.track_history[track_id].append((frame_num, cx, cy))
            
            # Update data with speeds
            data.update({
                'speed_px_per_frame': round(speed_px_per_frame, 6),
                'speed_m_s': round(speed_m_s, 6),
                'speed_km_h': round(speed_km_h, 6)
            })
            results.append(data)
        
        return results

def process_yolo_results_optimized(results, model_names: Dict, 
                                 frame_shape: Tuple[int, int]) -> Tuple[List, List, List, List]:
    """Optimized YOLO results processing with vectorization"""
    H, W = frame_shape
    detections = []
    masks = []
    track_ids = []
    names = []
    
    if not results or len(results) == 0:
        return detections, masks, track_ids, names
    
    res0 = results[0]
    boxes = getattr(res0, "boxes", None)
    masks_obj = getattr(res0, "masks", None)
    
    if boxes is None or len(boxes) == 0:
        return detections, masks, track_ids, names
    
    # Batch extract all attributes
    try:
        # Extract all boxes data at once
        if hasattr(boxes, 'xyxy') and boxes.xyxy is not None:
            all_boxes = boxes.xyxy.cpu().numpy()
        else:
            all_boxes = None
        
        if hasattr(boxes, 'id') and boxes.id is not None:
            all_track_ids = boxes.id.cpu().numpy().astype(int)
        else:
            all_track_ids = np.arange(len(boxes))
        
        if hasattr(boxes, 'cls') and boxes.cls is not None:
            all_classes = boxes.cls.cpu().numpy().astype(int)
        else:
            all_classes = np.zeros(len(boxes), dtype=int)
        
        if hasattr(boxes, 'conf') and boxes.conf is not None:
            all_confidences = boxes.conf.cpu().numpy()
        else:
            all_confidences = np.ones(len(boxes))
        
        # Process each detection
        for i in range(len(boxes)):
            track_id = int(all_track_ids[i])
            cls_idx = int(all_classes[i])
            class_name = model_names.get(cls_idx, "unknown")
            
            # Bounding box
            if all_boxes is not None:
                bbox_xyxy = all_boxes[i].tolist()
            else:
                bbox_xyxy = [0, 0, W-1, H-1]
            
            # Mask processing
            mask_result = None
            if masks_obj is not None:
                try:
                    if hasattr(masks_obj, "data") and i < len(masks_obj.data):
                        mask_candidate = masks_obj.data[i].cpu().numpy()
                        if mask_candidate.shape != (H, W):
                            mask_result = cv2.resize(
                                mask_candidate.astype(np.uint8), 
                                (W, H), 
                                interpolation=cv2.INTER_NEAREST
                            ).astype(bool)
                        else:
                            mask_result = mask_candidate.astype(bool)
                    elif hasattr(masks_obj, "xy") and i < len(masks_obj.xy):
                        poly = masks_obj.xy[i]
                        if len(poly) > 0:
                            mask_result = np.array(poly[0], dtype=np.int32)
                except Exception:
                    pass
            
            # Fallback to bbox mask if no mask available
            if mask_result is None:
                x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(W-1, x2), min(H-1, y2)
                if x2 > x1 and y2 > y1:
                    mask_result = MemoryManager.get_mask((H, W))
                    mask_result[y1:y2, x1:x2] = 1
            
            detections.append(bbox_xyxy)
            masks.append(mask_result)
            track_ids.append(track_id)
            names.append(class_name)
            
    except Exception as e:
        print(f"Error processing YOLO results: {e}")
        return [], [], [], []
    
    return detections, masks, track_ids, names

def create_overlay_optimized(frame_bgr: np.ndarray, detections: List, masks: List, 
                           track_ids: List, names: List, out_path: Path, 
                           save_per_object_masks: bool = False) -> None:
    """Optimized overlay creation with reduced memory allocation"""
    H, W = frame_bgr.shape[:2]
    
    # Create overlay more efficiently
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    
    # Pre-generate colors
    np.random.seed(42)
    colors = np.random.randint(0, 255, (256, 3), dtype=np.uint8)
    
    # Create overlay layer directly on numpy array
    overlay = frame_rgb.copy().astype(np.float32)
    
    for idx, (det_box, mask, tid, name) in enumerate(zip(detections, masks, track_ids, names)):
        if mask is None:
            continue
            
        color = colors[idx % len(colors)].astype(np.float32)
        
        # Apply mask overlay
        if isinstance(mask, np.ndarray) and mask.shape[:2] == (H, W):
            mask_bool = mask.astype(bool)
            overlay[mask_bool] = overlay[mask_bool] * 0.6 + color * 0.4
            
            if save_per_object_masks:
                per_mask_path = out_path.parent / f"{out_path.stem}_obj_{tid}_{name}.png"
                cv2.imwrite(str(per_mask_path), (mask.astype(np.uint8) * 255))
        
        # Draw bounding box and text
        if det_box is not None:
            x1, y1, x2, y2 = [int(v) for v in det_box]
            cv2.rectangle(overlay.astype(np.uint8), (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{name} | id:{tid}"
            cv2.putText(overlay.astype(np.uint8), label, (x1 + 4, y1 + 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    # Convert back and save
    result = cv2.cvtColor(overlay.astype(np.uint8), cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out_path), result)

def batch_process_frames(frame_batch: List[Tuple], model: YOLO, depth_processor: OptimizedDepthProcessor,
                        tracker: OptimizedTracker, args, od_classes: List, ss_classes: List,
                        moving_classes: set) -> Tuple[List, List]:
    """Process a batch of frames together for better efficiency"""
    
    frame_results = []
    object_results = []
    
    # Extract frames and metadata
    frames = [item[0] for item in frame_batch]
    frame_paths = [item[1] for item in frame_batch]
    frame_nums = [item[2] for item in frame_batch]
    
    # Batch depth estimation
    depth_maps = depth_processor.process_batch(frames, [str(p) for p in frame_paths])
    
    # Process each frame
    for frame_idx, (frame, frame_path, frame_num, depth_map) in enumerate(
        zip(frames, frame_paths, frame_nums, depth_maps)):
        
        H, W = frame.shape[:2]
        total_pixels = float(H * W)
        frame_name_rel = str(frame_path.relative_to(Path(args.input_dir)))
        
        # YOLO tracking
        try:
            track_results = model.track(source=frame, persist=True, verbose=False, 
                                      imgsz=640, tracker="bytetrack.yaml")
        except Exception as e:
            print(f"YOLO tracking failed on {frame_name_rel}: {e}")
            continue
        
        # Process YOLO results
        detections, masks, track_ids, names = process_yolo_results_optimized(
            track_results, model.names, (H, W))
        
        # Initialize frame summary
        frame_summary = {f"{c}_od": 0 for c in od_classes}
        frame_summary.update({f"{c}_ss": 0.0 for c in ss_classes})
        frame_summary['ImageName'] = frame_name_rel
        frame_summary['FrameNumber'] = frame_num
        
        ss_pixel_counts = defaultdict(float)
        track_data = []
        
        # Extract confidences for this frame
        frame_confidences = []
        if hasattr(track_results[0].boxes, 'conf') and track_results[0].boxes.conf is not None:
            frame_confidences = track_results[0].boxes.conf.cpu().numpy()
        
        # Process detections
        for idx, (det_box, mask, track_id, class_name) in enumerate(zip(detections, masks, track_ids, names)):
            # Calculate proximity depth
            proximity_depth = calculate_mean_depth_vectorized(depth_map, mask)
            
            # Calculate center
            if det_box:
                x1, y1, x2, y2 = det_box
                cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            else:
                cx, cy = 0.0, 0.0
            
            # Extract actual confidence
            confidence = float(frame_confidences[idx]) if idx < len(frame_confidences) else 0.95
            
            # Prepare track data
            track_data.append({
                'track_id': track_id,
                'class_name': class_name,
                'center': (cx, cy),
                'proximity_depth': proximity_depth,
                'frame_name': frame_name_rel,
                'frame_num': frame_num,
                'confidence': confidence
            })
            
            # Update frame counts
            if class_name in od_classes:
                frame_summary[f"{class_name}_od"] += 1
            
            # Update semantic segmentation
            if mask is not None:
                if isinstance(mask, np.ndarray) and mask.shape[:2] == (H, W):
                    area_px = mask_area_vectorized(mask)
                else:
                    area_px = polygon_area_cached(mask)
                
                if class_name in ss_classes:
                    ss_pixel_counts[class_name] += area_px
        
        # Calculate speeds using optimized tracker
        track_data_with_speeds = tracker.update_and_calculate_speeds(
            track_data, frame_num, moving_classes)
        
        # Convert to object results
        for data in track_data_with_speeds:
            object_row = {
                'ImageName': data['frame_name'],
                'FrameNumber': data['frame_num'],
                'track_id': data['track_id'],
                'class_name': data['class_name'],
                'confidence': data['confidence'],
                'proximity_depth': round(data['proximity_depth'], 6),
                'speed_px_per_frame': data['speed_px_per_frame'],
                'speed_m_s': data['speed_m_s'],
                'speed_km_h': data['speed_km_h']
            }
            object_results.append(object_row)
        
        # Calculate semantic percentages
        for class_name, pixel_count in ss_pixel_counts.items():
            if total_pixels > 0:
                frame_summary[f"{class_name}_ss"] = (pixel_count / total_pixels) * 100.0
        
        frame_results.append(frame_summary)
        
        # Save visuals if requested
        if args.save_visuals:
            visuals_dir = Path(args.output_dir) / "visuals"
            visuals_dir.mkdir(parents=True, exist_ok=True)
            vis_out_path = visuals_dir / (Path(frame_name_rel).stem + "_overlay.png")
            try:
                create_overlay_optimized(frame, detections, masks, track_ids, names, 
                                       vis_out_path, args.save_object_masks)
            except Exception as e:
                print(f"Failed to create overlay for {frame_name_rel}: {e}")
    
    return frame_results, object_results

def main(args):
    """Optimized main pipeline with batch processing and memory management"""
    print("🚀 Starting Optimized VR Safety Perception Pipeline...")
    
    # Setup
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Load models
    print("Loading YOLO model...")
    model = YOLO(args.weights)
    
    print("Initializing depth processor...")
    depth_processor = OptimizedDepthProcessor(device=device, batch_size=args.batch_size)
    
    print("Setting up tracker...")
    tracker = OptimizedTracker(
        max_history_len=args.history_len,
        fps=args.fps,
        focal_length_px=args.focal_length_px,
        default_depth=args.default_depth_for_speed
    )
    
    # Setup paths
    input_root = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Class definitions
    od_classes = ['motorcycle', 'bus', 'autorickshaw', 'car', 'bicycle', 'truck', 'vehicle-fallback',
                  'rider', 'person', 'traffic-light', 'traffic-sign', 'animal', 'trailer', 'train', 'caravan']
    ss_classes = ['sky', 'road', 'building', 'sidewalk', 'vegetation', 'pole', 'autorickshaw', 'car',
                  'rider', 'motorcycle', 'truck', 'person', 'bicycle', 'fence', 'bus', 'traffic-light',
                  'animal', 'traffic-sign', 'bridge', 'parking']
    
    moving_classes = set(args.moving_classes if args.moving_classes else [
        'car', 'bus', 'truck', 'motorcycle', 'bicycle', 'autorickshaw',
        'person', 'rider', 'animal', 'train'
    ])
    
    # Get image files
    print("Scanning for image files...")
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff', '*.tif']
    image_files = []
    for ext in image_extensions:
        image_files.extend(input_root.glob(f"**/{ext}"))
        image_files.extend(input_root.glob(f"**/{ext.upper()}"))
    
    image_files = sorted(list(set(image_files)))  # Remove duplicates and sort
    
    if args.max_frames and args.max_frames > 0:
        image_files = image_files[:int(args.max_frames)]
    
    print(f"Found {len(image_files)} images to process")
    
    if not image_files:
        print("❌ No images found!")
        return
    
    # Batch processing
    all_frame_results = []
    all_object_results = []
    batch_size = args.batch_size
    
    # Process in batches
    for batch_start in tqdm(range(0, len(image_files), batch_size), 
                           desc="Processing batches"):
        batch_end = min(batch_start + batch_size, len(image_files))
        batch_files = image_files[batch_start:batch_end]
        
        # Load frames for batch
        frame_batch = []
        for i, img_path in enumerate(batch_files):
            frame = cv2.imread(str(img_path))
            if frame is not None:
                try:
                    frame_num = int(Path(img_path.stem).parts[-1].split('_')[-1])
                except (ValueError, IndexError):
                    frame_num = batch_start + i
                
                frame_batch.append((frame, img_path, frame_num))
        
        if not frame_batch:
            continue
        
        # Process batch
        try:
            batch_frame_results, batch_object_results = batch_process_frames(
                frame_batch, model, depth_processor, tracker, args,
                od_classes, ss_classes, moving_classes
            )
            
            all_frame_results.extend(batch_frame_results)
            all_object_results.extend(batch_object_results)
            
        except Exception as e:
            print(f"Error processing batch {batch_start}-{batch_end}: {e}")
            continue
        
        # Periodic garbage collection
        if batch_start % (batch_size * 10) == 0:
            gc.collect()
    
    # Save results
    print("\n💾 Saving results...")
    
    if all_frame_results:
        df_frames = pd.DataFrame(all_frame_results)
        df_frames.index += 1
        df_frames.reset_index(inplace=True)
        df_frames.rename(columns={'index': ''}, inplace=True)
        
        frame_csv_path = output_dir / "frame_summary.csv"
        df_frames.to_csv(frame_csv_path, index=False, float_format='%.9f')
        print(f"✅ Frame-level summary saved: '{frame_csv_path}'")
    
    if all_object_results:
        df_objects = pd.DataFrame(all_object_results)
        object_csv_path = output_dir / "object_details.csv"
        df_objects.to_csv(object_csv_path, index=False, float_format='%.9f')
        print(f"✅ Object-level details saved: '{object_csv_path}'")
    
    print(f"\n🎉 OPTIMIZED PIPELINE COMPLETE!")
    print(f"Processed {len(image_files)} frames")
    print(f"Generated {len(all_frame_results)} frame summaries")
    print(f"Generated {len(all_object_results)} object detections")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Optimized VR Safety Perception feature extraction pipeline"
    )
    
    # Required arguments
    parser.add_argument('--input-dir', type=str, required=True, 
                       help="Path to the root directory of frames")
    parser.add_argument('--weights', type=str, required=True, 
                       help="Path to your master YOLOv8 model weights")
    
    # Output arguments
    parser.add_argument('--output-dir', type=str, default="Final_Data_Output", 
                       help="Directory to save the final CSV files & visuals")
    
    # Performance arguments
    parser.add_argument('--batch-size', type=int, default=4, 
                       help="Batch size for depth estimation (higher = more GPU memory)")
    parser.add_argument('--num-workers', type=int, default=0, 
                       help="Number of worker processes (0 = single process)")
    
    # Camera/motion parameters
    parser.add_argument('--fps', type=float, default=30.0, 
                       help="Frame rate of the video (for px/frame to m/s conversion)")
    parser.add_argument('--focal-length-px', dest='focal_length_px', type=float, default=1000.0, 
                       help="Camera focal length in pixels (approximate)")
    parser.add_argument('--default-depth-for-speed', dest='default_depth_for_speed', 
                       type=float, default=10.0, 
                       help="Fallback depth (meters) when proximity_depth==0")
    
    # Processing limits
    parser.add_argument('--max-frames', type=int, default=0, 
                       help="If >0, process only this many frames (for debugging)")
    parser.add_argument('--history-len', type=int, default=50, 
                       help="Max track history length (memory control)")
    
    # Visual outputs
    parser.add_argument('--save-visuals', type=lambda x: str(x).lower() == 'true', 
                       default=True, help="Save overlay visualizations (True/False)")
    parser.add_argument('--save-object-masks', dest='save_object_masks', 
                       type=lambda x: str(x).lower() == 'true', default=False, 
                       help="Save per-object binary masks (True/False)")
    
    # Class configuration
    parser.add_argument('--moving-classes', nargs='*', default=None, 
                       help="Custom list of classes considered 'moving'")
    
    args = parser.parse_args()
    
    # Validate arguments
    if not Path(args.input_dir).exists():
        print(f"❌ Input directory does not exist: {args.input_dir}")
        sys.exit(1)
    
    if not Path(args.weights).exists():
        print(f"❌ Weights file does not exist: {args.weights}")
        sys.exit(1)
    
    # Set optimal batch size based on available GPU memory
    if torch.cuda.is_available():
        gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if args.batch_size == 4 and gpu_memory_gb > 8:
            args.batch_size = min(8, int(gpu_memory_gb // 2))
            print(f"🔧 Auto-adjusted batch size to {args.batch_size} based on GPU memory")
    
    try:
        main(args)
    except KeyboardInterrupt:
        print("\n⏹️  Pipeline interrupted by user")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Pipeline failed with error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)




    