#!/usr/bin/env python3
"""
Integrated Multi-Modal Capture Pipeline

This script combines:
1. Synchronized RGB-D + Event capture (temporal sync)
2. Spatial calibration (transforms events to RGB space)
3. Data export for training pose estimation models

The output is ready for your SMPL-X + Event camera training pipeline:
- RGB frames aligned with depth
- Event frames transformed to RGB coordinate space
- Synchronized timestamps for all modalities

Architecture reminder:
  Training: RGB → SMPL → Diffusion Model ← EROS ← Event Camera
  Testing:  Event Camera → EROS → Diffusion Model → Human 3D Pose
"""

import numpy as np
import cv2
import os
import sys
import json
import glob
from dataclasses import dataclass
from typing import Optional, Tuple, List
import argparse


@dataclass
class CalibrationData:
    """Stores spatial calibration between cameras"""
    transformation_matrix: np.ndarray
    tx: float = 0.0
    ty: float = 0.0
    rotation: float = 0.0
    scale: float = 1.0
    
    @classmethod
    def load(cls, calibration_path: str) -> Optional['CalibrationData']:
        """Load calibration from JSON file"""
        if not os.path.exists(calibration_path):
            return None
        
        with open(calibration_path, 'r') as f:
            data = json.load(f)
        
        # Handle different calibration formats
        if 'transformation_matrix' in data:
            matrix = np.array(data['transformation_matrix'])
        elif 'homography' in data:
            matrix = np.array(data['homography'])
        elif 'alignment_params' in data:
            params = data['alignment_params']
            # Reconstruct matrix from parameters
            calib = cls(
                transformation_matrix=np.eye(3),
                tx=params.get('tx', 0),
                ty=params.get('ty', 0),
                rotation=params.get('rotation', 0),
                scale=params.get('scale', 1)
            )
            calib.transformation_matrix = calib._build_matrix()
            return calib
        else:
            return None
        
        return cls(transformation_matrix=matrix)
    
    def _build_matrix(self) -> np.ndarray:
        """Build transformation matrix from parameters"""
        cx, cy = 320, 240  # Image center
        
        # Translation to origin
        T1 = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=np.float64)
        
        # Scale
        S = np.array([[self.scale, 0, 0], [0, self.scale, 0], [0, 0, 1]], dtype=np.float64)
        
        # Rotation
        theta = np.radians(self.rotation)
        R = np.array([
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta), np.cos(theta), 0],
            [0, 0, 1]
        ], dtype=np.float64)
        
        # Translation back + offset
        T2 = np.array([[1, 0, cx + self.tx], [0, 1, cy + self.ty], [0, 0, 1]], dtype=np.float64)
        
        return T2 @ R @ S @ T1
    
    def transform_events(self, events: np.ndarray) -> np.ndarray:
        """Transform event coordinates to RGB space"""
        if len(events) == 0:
            return events
        
        # Get coordinates
        x = events['x'].astype(np.float64)
        y = events['y'].astype(np.float64)
        
        # Create homogeneous coordinates
        coords = np.vstack([x, y, np.ones_like(x)])
        
        # Transform
        transformed = self.transformation_matrix @ coords
        
        # Convert back from homogeneous
        transformed_x = transformed[0] / transformed[2]
        transformed_y = transformed[1] / transformed[2]
        
        # Create new events array with transformed coordinates
        new_events = events.copy()
        new_events['x'] = np.round(transformed_x).astype(events['x'].dtype)
        new_events['y'] = np.round(transformed_y).astype(events['y'].dtype)
        
        return new_events
    
    def transform_image(self, image: np.ndarray) -> np.ndarray:
        """Transform an event image to RGB space"""
        return cv2.warpPerspective(image, self.transformation_matrix, 
                                   (image.shape[1], image.shape[0]))


class AlignedDataProcessor:
    """Process captured session data with spatial alignment"""
    
    def __init__(self, session_dir: str, calibration: Optional[CalibrationData] = None):
        self.session_dir = session_dir
        self.calibration = calibration
        
        # Load metadata
        self.metadata = self._load_metadata()
        
        # File lists
        self.rgb_files = sorted(glob.glob(os.path.join(session_dir, "rgb", "*.png")))
        self.depth_files = sorted(glob.glob(os.path.join(session_dir, "depth", "*.png")))
        self.event_files = sorted(glob.glob(os.path.join(session_dir, "events", "*.npy")))
        
        # Timing info
        self.rgb_timestamps = self.metadata.get('rgb_timestamps_system', [])
        self.event_timestamps = self.metadata.get('event_timestamps_system', [])
        self.fps = self.metadata.get('rgb_fps', 30)
        self.depth_scale = self.metadata.get('depth_scale', 0.001)
        
    def _load_metadata(self) -> dict:
        """Load session metadata"""
        metadata_path = os.path.join(self.session_dir, "metadata.json")
        if os.path.exists(metadata_path):
            with open(metadata_path, 'r') as f:
                return json.load(f)
        return {}
    
    def get_frame_data(self, frame_idx: int, event_window_ms: float = 33.0) -> dict:
        """
        Get aligned data for a specific frame.
        
        Returns:
            dict with:
                - rgb: RGB image (H, W, 3)
                - depth: Depth in meters (H, W)
                - events: Events in RGB coordinate space
                - event_frame: Accumulated event image aligned to RGB
                - timestamp: Frame timestamp
        """
        data = {
            'frame_idx': frame_idx,
            'rgb': None,
            'depth': None,
            'events': None,
            'event_frame': None,
            'timestamp': None
        }
        
        # Load RGB
        if frame_idx < len(self.rgb_files):
            data['rgb'] = cv2.imread(self.rgb_files[frame_idx])
            if frame_idx < len(self.rgb_timestamps):
                data['timestamp'] = self.rgb_timestamps[frame_idx]
        
        # Load depth
        if frame_idx < len(self.depth_files):
            depth_raw = cv2.imread(self.depth_files[frame_idx], cv2.IMREAD_UNCHANGED)
            if depth_raw is not None:
                data['depth'] = depth_raw.astype(np.float32) * self.depth_scale
        
        # Load events for this time window
        events = self._get_events_for_frame(frame_idx, event_window_ms)
        
        # Apply spatial calibration if available
        if self.calibration is not None and len(events) > 0:
            events = self.calibration.transform_events(events)
            
            # Filter events that are now outside the image bounds
            valid = ((events['x'] >= 0) & (events['x'] < 640) &
                    (events['y'] >= 0) & (events['y'] < 480))
            events = events[valid]
        
        data['events'] = events
        
        # Create event frame
        data['event_frame'] = self._events_to_frame(events)
        
        return data
    
    def _get_events_for_frame(self, frame_idx: int, window_ms: float) -> np.ndarray:
        """Get events corresponding to a frame time window"""
        # Estimate chunk indices based on timing
        # Each chunk is ~10ms, each frame is ~33ms
        chunks_per_frame = window_ms / 10.0
        
        chunk_center = int(frame_idx * chunks_per_frame)
        chunk_half_window = int(chunks_per_frame / 2) + 1
        
        chunk_start = max(0, chunk_center - chunk_half_window)
        chunk_end = min(len(self.event_files), chunk_center + chunk_half_window + 1)
        
        all_events = []
        for i in range(chunk_start, chunk_end):
            events = np.load(self.event_files[i])
            if len(events) > 0:
                all_events.append(events)
        
        if all_events:
            return np.concatenate(all_events)
        return np.array([], dtype=[('x', '<u2'), ('y', '<u2'), ('p', 'u1'), ('t', '<i8')])
    
    def _events_to_frame(self, events: np.ndarray, shape: Tuple[int, int] = (480, 640)) -> np.ndarray:
        """Convert events to grayscale frame"""
        height, width = shape
        frame = np.zeros((height, width), dtype=np.uint8)
        
        if len(events) == 0:
            return frame
        
        valid = ((events['x'] >= 0) & (events['x'] < width) &
                (events['y'] >= 0) & (events['y'] < height))
        events = events[valid]
        
        if len(events) == 0:
            return frame
        
        # Accumulate
        accum = np.zeros((height, width), dtype=np.float32)
        x = events['x'].astype(np.int32)
        y = events['y'].astype(np.int32)
        np.add.at(accum, (y, x), 1)
        
        # Normalize
        if accum.max() > 0:
            p99 = np.percentile(accum[accum > 0], 99)
            accum = np.clip(accum / max(p99, 1), 0, 1)
        
        return (accum * 255).astype(np.uint8)
    
    def export_aligned_dataset(self, output_dir: str, 
                                frame_step: int = 1,
                                event_window_ms: float = 33.0) -> str:
        """
        Export aligned dataset for training.
        
        Creates:
            output_dir/
                rgb/          - RGB frames
                depth/        - Depth maps (meters, float32 .npy)
                events/       - Raw events aligned to RGB space (.npy)
                event_frames/ - Accumulated event frames (.png)
                metadata.json - Dataset info
        
        Args:
            output_dir: Output directory
            frame_step: Export every N frames (default 1 = all)
            event_window_ms: Event accumulation window
        
        Returns:
            Path to output directory
        """
        print(f"\nExporting aligned dataset to: {output_dir}")
        
        # Create directories
        os.makedirs(os.path.join(output_dir, "rgb"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "depth"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "events"), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "event_frames"), exist_ok=True)
        
        exported_frames = []
        
        for frame_idx in range(0, len(self.rgb_files), frame_step):
            data = self.get_frame_data(frame_idx, event_window_ms)
            
            # Progress
            print(f"\rExporting frame {frame_idx + 1}/{len(self.rgb_files)}", end='', flush=True)
            
            # Save RGB
            if data['rgb'] is not None:
                cv2.imwrite(
                    os.path.join(output_dir, "rgb", f"frame_{frame_idx:06d}.png"),
                    data['rgb']
                )
            
            # Save depth as numpy (preserves float precision)
            if data['depth'] is not None:
                np.save(
                    os.path.join(output_dir, "depth", f"depth_{frame_idx:06d}.npy"),
                    data['depth']
                )
            
            # Save aligned events
            if data['events'] is not None and len(data['events']) > 0:
                np.save(
                    os.path.join(output_dir, "events", f"events_{frame_idx:06d}.npy"),
                    data['events']
                )
            
            # Save event frame
            if data['event_frame'] is not None:
                cv2.imwrite(
                    os.path.join(output_dir, "event_frames", f"events_{frame_idx:06d}.png"),
                    data['event_frame']
                )
            
            exported_frames.append({
                'frame_idx': frame_idx,
                'timestamp': data['timestamp'],
                'num_events': len(data['events']) if data['events'] is not None else 0
            })
        
        print(f"\n✓ Exported {len(exported_frames)} frames")
        
        # Save metadata
        export_metadata = {
            'source_session': self.session_dir,
            'num_frames': len(exported_frames),
            'frame_step': frame_step,
            'event_window_ms': event_window_ms,
            'fps': self.fps,
            'resolution': [640, 480],
            'depth_scale': self.depth_scale,
            'spatially_calibrated': self.calibration is not None,
            'frames': exported_frames
        }
        
        with open(os.path.join(output_dir, "metadata.json"), 'w') as f:
            json.dump(export_metadata, f, indent=2)
        
        print(f"✓ Metadata saved")
        return output_dir


def visualize_aligned(session_dir: str, calibration_path: Optional[str] = None):
    """Quick visualization of aligned data"""
    
    # Load calibration
    if calibration_path:
        calibration = CalibrationData.load(calibration_path)
    else:
        # Try default location
        default_path = os.path.join(session_dir, "calibration", "spatial_calibration.json")
        calibration = CalibrationData.load(default_path)
    
    if calibration:
        print("✓ Loaded spatial calibration")
    else:
        print("⚠ No calibration loaded - events will not be aligned")
    
    processor = AlignedDataProcessor(session_dir, calibration)
    
    print(f"\nSession: {session_dir}")
    print(f"RGB frames: {len(processor.rgb_files)}")
    print(f"Event chunks: {len(processor.event_files)}")
    print("\nControls: LEFT/RIGHT = navigate, Q = quit")
    
    cv2.namedWindow('Aligned View', cv2.WINDOW_NORMAL)
    
    frame_idx = 0
    
    while True:
        data = processor.get_frame_data(frame_idx)
        
        # Create visualization
        rgb = data['rgb'] if data['rgb'] is not None else np.zeros((480, 640, 3), dtype=np.uint8)
        event_frame = data['event_frame'] if data['event_frame'] is not None else np.zeros((480, 640), dtype=np.uint8)
        
        # Create overlay
        event_color = np.zeros_like(rgb)
        event_color[:, :, 2] = event_frame  # Red channel
        
        overlay = cv2.addWeighted(rgb, 0.7, event_color, 0.5, 0)
        
        # Add info
        cv2.putText(overlay, f"Frame {frame_idx + 1}/{len(processor.rgb_files)}", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(overlay, f"Events: {len(data['events']) if data['events'] is not None else 0}", 
                   (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        if calibration:
            cv2.putText(overlay, "CALIBRATED", (10, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow('Aligned View', overlay)
        
        key = cv2.waitKey(30) & 0xFF
        
        if key == ord('q') or key == 27:
            break
        elif key == 81 or key == 2:  # LEFT
            frame_idx = max(0, frame_idx - 1)
        elif key == 83 or key == 3:  # RIGHT
            frame_idx = min(len(processor.rgb_files) - 1, frame_idx + 1)
    
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description='Process aligned multi-modal capture data')
    parser.add_argument('session_dir', help='Path to capture session')
    parser.add_argument('--calibration', '-c', help='Path to calibration JSON')
    parser.add_argument('--export', '-e', help='Export aligned dataset to directory')
    parser.add_argument('--visualize', '-v', action='store_true', help='Visualize aligned data')
    parser.add_argument('--frame-step', type=int, default=1, help='Export every N frames')
    parser.add_argument('--event-window', type=float, default=33.0, help='Event window in ms')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.session_dir):
        print(f"Error: {args.session_dir} not found")
        return
    
    # Load calibration
    if args.calibration:
        calibration = CalibrationData.load(args.calibration)
    else:
        default_path = os.path.join(args.session_dir, "calibration", "spatial_calibration.json")
        calibration = CalibrationData.load(default_path)
    
    if calibration:
        print(f"✓ Loaded calibration")
    else:
        print("⚠ No calibration - proceeding without spatial alignment")
    
    if args.visualize:
        visualize_aligned(args.session_dir, args.calibration)
    elif args.export:
        processor = AlignedDataProcessor(args.session_dir, calibration)
        processor.export_aligned_dataset(
            args.export,
            frame_step=args.frame_step,
            event_window_ms=args.event_window
        )
        print(f"\n✓ Dataset exported to: {args.export}")
    else:
        # Default: show info
        processor = AlignedDataProcessor(args.session_dir, calibration)
        print(f"\nSession: {args.session_dir}")
        print(f"RGB frames: {len(processor.rgb_files)}")
        print(f"Depth frames: {len(processor.depth_files)}")
        print(f"Event chunks: {len(processor.event_files)}")
        print(f"Calibrated: {calibration is not None}")
        print("\nUsage:")
        print(f"  Visualize: python3 {sys.argv[0]} {args.session_dir} --visualize")
        print(f"  Export:    python3 {sys.argv[0]} {args.session_dir} --export output_dir/")


if __name__ == "__main__":
    main()
