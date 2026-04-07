#!/usr/bin/env python3
"""
Interactive Camera Alignment Tool

This tool helps you:
1. Manually align the event camera view to the RGB camera view
2. Automatically detect checkerboard for calibration
3. Save and apply spatial transformations

The cameras have similar specs:
- RealSense D415: 640x480, FOV ~69°
- Event Camera: 640x480, FOV ~70°

So alignment is mainly about correcting for:
- Physical mounting offset (translation)
- Slight rotation differences
- Minor scale/zoom differences
"""

import numpy as np
import cv2
import os
import sys
import json
import glob
from dataclasses import dataclass, field
from typing import List, Tuple, Optional


@dataclass
class AlignmentParams:
    """Parameters for aligning event camera to RGB camera"""
    # Translation (pixels)
    tx: float = 0.0
    ty: float = 0.0
    
    # Rotation (degrees)
    rotation: float = 0.0
    
    # Scale
    scale: float = 1.0
    
    # Full homography (if computed from checkerboard)
    homography: Optional[np.ndarray] = None
    
    def to_matrix(self) -> np.ndarray:
        """Convert parameters to transformation matrix"""
        if self.homography is not None:
            return self.homography
        
        # Build transformation matrix
        # Center of image
        cx, cy = 320, 240
        
        # Translation to origin
        T1 = np.array([
            [1, 0, -cx],
            [0, 1, -cy],
            [0, 0, 1]
        ], dtype=np.float64)
        
        # Scale
        S = np.array([
            [self.scale, 0, 0],
            [0, self.scale, 0],
            [0, 0, 1]
        ], dtype=np.float64)
        
        # Rotation
        theta = np.radians(self.rotation)
        R = np.array([
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta), np.cos(theta), 0],
            [0, 0, 1]
        ], dtype=np.float64)
        
        # Translation back + offset
        T2 = np.array([
            [1, 0, cx + self.tx],
            [0, 1, cy + self.ty],
            [0, 0, 1]
        ], dtype=np.float64)
        
        # Combine: T2 @ R @ S @ T1
        return T2 @ R @ S @ T1
    
    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization"""
        d = {
            'tx': self.tx,
            'ty': self.ty,
            'rotation': self.rotation,
            'scale': self.scale,
        }
        if self.homography is not None:
            d['homography'] = self.homography.tolist()
        return d
    
    @classmethod
    def from_dict(cls, d: dict) -> 'AlignmentParams':
        """Create from dictionary"""
        params = cls(
            tx=d.get('tx', 0.0),
            ty=d.get('ty', 0.0),
            rotation=d.get('rotation', 0.0),
            scale=d.get('scale', 1.0),
        )
        if 'homography' in d:
            params.homography = np.array(d['homography'])
        return params


class InteractiveAligner:
    def __init__(self, session_dir: str):
        self.session_dir = session_dir
        self.params = AlignmentParams()
        
        # Load files
        self.rgb_files = sorted(glob.glob(os.path.join(session_dir, "rgb", "*.png")))
        self.event_files = sorted(glob.glob(os.path.join(session_dir, "events", "*.npy")))
        
        # Current frame
        self.current_frame = 0
        self.rgb_image = None
        self.event_image = None
        
        # Checkerboard detection
        self.checkerboard_size = (7, 9)
        self.rgb_corners = None
        self.event_corners = None
        
        # UI state
        self.show_overlay = True
        self.overlay_alpha = 0.5
        
    def load_frame(self, frame_idx: int):
        """Load RGB and event data for a frame"""
        frame_idx = max(0, min(frame_idx, len(self.rgb_files) - 1))
        self.current_frame = frame_idx
        
        # Load RGB
        self.rgb_image = cv2.imread(self.rgb_files[frame_idx])
        
        # Load events (approximate time window)
        # Each chunk is ~10ms, frame is ~33ms, so load ~3-5 chunks
        chunk_start = max(0, frame_idx * 3 - 2)
        chunk_end = min(len(self.event_files), frame_idx * 3 + 5)
        
        all_events = []
        for i in range(chunk_start, chunk_end):
            events = np.load(self.event_files[i])
            if len(events) > 0:
                all_events.append(events)
        
        if all_events:
            combined = np.concatenate(all_events)
            self.event_image = self.events_to_image(combined)
        else:
            self.event_image = np.zeros((480, 640), dtype=np.uint8)
    
    def events_to_image(self, events: np.ndarray, shape: Tuple[int, int] = (480, 640)) -> np.ndarray:
        """Convert events to grayscale image"""
        height, width = shape
        frame = np.zeros((height, width), dtype=np.float32)
        
        valid = ((events['x'] >= 0) & (events['x'] < width) &
                (events['y'] >= 0) & (events['y'] < height))
        events = events[valid]
        
        if len(events) > 0:
            x = events['x'].astype(np.int32)
            y = events['y'].astype(np.int32)
            np.add.at(frame, (y, x), 1)
            
            if frame.max() > 0:
                p99 = np.percentile(frame[frame > 0], 99)
                frame = np.clip(frame / max(p99, 1), 0, 1)
        
        return (frame * 255).astype(np.uint8)
    
    def apply_transform(self, image: np.ndarray) -> np.ndarray:
        """Apply current transformation to event image"""
        H = self.params.to_matrix()
        return cv2.warpPerspective(image, H, (image.shape[1], image.shape[0]))
    
    def create_overlay(self) -> np.ndarray:
        """Create RGB + transformed events overlay"""
        if self.rgb_image is None or self.event_image is None:
            return np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Transform event image
        event_transformed = self.apply_transform(self.event_image)
        
        # Create colored event layer (red channel)
        event_color = np.zeros_like(self.rgb_image)
        event_color[:, :, 2] = event_transformed  # Red channel
        
        # Blend
        overlay = cv2.addWeighted(self.rgb_image, 1.0 - self.overlay_alpha,
                                  event_color, self.overlay_alpha, 0)
        
        return overlay
    
    def create_side_by_side(self) -> np.ndarray:
        """Create side-by-side view"""
        if self.rgb_image is None or self.event_image is None:
            return np.zeros((480, 1280, 3), dtype=np.uint8)
        
        # Transform event image
        event_transformed = self.apply_transform(self.event_image)
        event_color = cv2.cvtColor(event_transformed, cv2.COLOR_GRAY2BGR)
        
        # Add labels
        rgb_labeled = self.rgb_image.copy()
        cv2.putText(rgb_labeled, "RGB", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.putText(event_color, "Events (transformed)", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        return np.hstack([rgb_labeled, event_color])
    
    def detect_checkerboard(self) -> bool:
        """Detect checkerboard in both images"""
        if self.rgb_image is None or self.event_image is None:
            return False
        
        # RGB detection
        gray = cv2.cvtColor(self.rgb_image, cv2.COLOR_BGR2GRAY)
        ret_rgb, self.rgb_corners = cv2.findChessboardCorners(
            gray, self.checkerboard_size,
            cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        
        if ret_rgb:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            self.rgb_corners = cv2.cornerSubPix(gray, self.rgb_corners, (11, 11), (-1, -1), criteria)
        
        # Event detection (try multiple preprocessing)
        ret_event = False
        self.event_corners = None
        
        # Try adaptive threshold
        event_thresh = cv2.adaptiveThreshold(self.event_image, 255, 
                                             cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                             cv2.THRESH_BINARY, 11, 2)
        
        ret_event, self.event_corners = cv2.findChessboardCorners(
            event_thresh, self.checkerboard_size, cv2.CALIB_CB_ADAPTIVE_THRESH
        )
        
        if ret_event:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            self.event_corners = cv2.cornerSubPix(self.event_image, self.event_corners, 
                                                   (5, 5), (-1, -1), criteria)
        
        return ret_rgb and ret_event
    
    def compute_homography_from_corners(self) -> bool:
        """Compute homography from detected corners"""
        if self.rgb_corners is None or self.event_corners is None:
            return False
        
        rgb_pts = self.rgb_corners.reshape(-1, 2)
        event_pts = self.event_corners.reshape(-1, 2)
        
        H, mask = cv2.findHomography(event_pts, rgb_pts, cv2.RANSAC, 5.0)
        
        if H is not None:
            self.params.homography = H
            return True
        return False
    
    def save_calibration(self):
        """Save current calibration"""
        calib_dir = os.path.join(self.session_dir, "calibration")
        os.makedirs(calib_dir, exist_ok=True)
        
        calib_data = {
            'alignment_params': self.params.to_dict(),
            'transformation_matrix': self.params.to_matrix().tolist(),
            'checkerboard_size': list(self.checkerboard_size),
        }
        
        calib_path = os.path.join(calib_dir, "spatial_calibration.json")
        with open(calib_path, 'w') as f:
            json.dump(calib_data, f, indent=2)
        
        print(f"✓ Calibration saved to: {calib_path}")
        return calib_path
    
    def load_calibration(self) -> bool:
        """Load existing calibration"""
        calib_path = os.path.join(self.session_dir, "calibration", "spatial_calibration.json")
        
        if os.path.exists(calib_path):
            with open(calib_path, 'r') as f:
                calib_data = json.load(f)
            
            if 'alignment_params' in calib_data:
                self.params = AlignmentParams.from_dict(calib_data['alignment_params'])
            elif 'homography' in calib_data:
                self.params.homography = np.array(calib_data['homography'])
            
            print(f"✓ Loaded calibration from: {calib_path}")
            return True
        return False
    
    def run(self):
        """Run interactive alignment tool"""
        print("=" * 60)
        print("INTERACTIVE CAMERA ALIGNMENT")
        print("=" * 60)
        print(f"\nSession: {self.session_dir}")
        print(f"RGB frames: {len(self.rgb_files)}")
        print(f"Event chunks: {len(self.event_files)}")
        
        # Try to load existing calibration
        self.load_calibration()
        
        # Load first frame
        self.load_frame(0)
        
        print("\n" + "=" * 60)
        print("CONTROLS")
        print("=" * 60)
        print("Navigation:")
        print("  LEFT/RIGHT - Previous/Next frame")
        print("  HOME/END   - First/Last frame")
        print("\nManual Alignment:")
        print("  W/S        - Move up/down")
        print("  A/D        - Move left/right")
        print("  Q/E        - Rotate CCW/CW")
        print("  Z/X        - Scale down/up")
        print("  R          - Reset alignment")
        print("\nAuto Calibration:")
        print("  C          - Detect checkerboard & compute homography")
        print("\nVisualization:")
        print("  V          - Toggle overlay/side-by-side view")
        print("  +/-        - Adjust overlay opacity")
        print("\nSave/Load:")
        print("  Enter      - Save calibration")
        print("  L          - Load calibration")
        print("  ESC        - Quit")
        print("=" * 60)
        
        cv2.namedWindow('Alignment Tool', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Alignment Tool', 1280, 480)
        
        while True:
            # Create visualization
            if self.show_overlay:
                display = self.create_overlay()
                mode_text = "OVERLAY"
            else:
                display = self.create_side_by_side()
                mode_text = "SIDE-BY-SIDE"
            
            # Add info text
            h = display.shape[0]
            info_lines = [
                f"Frame: {self.current_frame + 1}/{len(self.rgb_files)} | Mode: {mode_text}",
                f"tx={self.params.tx:.1f} ty={self.params.ty:.1f} rot={self.params.rotation:.1f}° scale={self.params.scale:.3f}",
            ]
            
            if self.params.homography is not None:
                info_lines.append("Using HOMOGRAPHY from calibration")
            
            for i, line in enumerate(info_lines):
                cv2.putText(display, line, (10, h - 10 - 20 * (len(info_lines) - 1 - i)),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow('Alignment Tool', display)
            
            # Handle input
            key = cv2.waitKey(30) & 0xFF
            
            if key == 27:  # ESC
                break
            elif key == 81 or key == 2:  # LEFT
                self.load_frame(self.current_frame - 1)
            elif key == 83 or key == 3:  # RIGHT
                self.load_frame(self.current_frame + 1)
            elif key == 80:  # HOME
                self.load_frame(0)
            elif key == 87:  # END
                self.load_frame(len(self.rgb_files) - 1)
            
            # Manual alignment
            elif key == ord('w'):
                self.params.ty -= 5
                self.params.homography = None
            elif key == ord('s'):
                self.params.ty += 5
                self.params.homography = None
            elif key == ord('a'):
                self.params.tx -= 5
                self.params.homography = None
            elif key == ord('d'):
                self.params.tx += 5
                self.params.homography = None
            elif key == ord('q'):
                self.params.rotation -= 0.5
                self.params.homography = None
            elif key == ord('e'):
                self.params.rotation += 0.5
                self.params.homography = None
            elif key == ord('z'):
                self.params.scale *= 0.99
                self.params.homography = None
            elif key == ord('x'):
                self.params.scale *= 1.01
                self.params.homography = None
            elif key == ord('r'):
                self.params = AlignmentParams()
                print("Reset alignment")
            
            # Auto calibration
            elif key == ord('c'):
                print("\nDetecting checkerboard...")
                if self.detect_checkerboard():
                    print("  ✓ Found in both cameras")
                    if self.compute_homography_from_corners():
                        print("  ✓ Homography computed")
                    else:
                        print("  ✗ Failed to compute homography")
                else:
                    print("  ✗ Not found in both cameras")
                    if self.rgb_corners is not None:
                        print("    RGB: ✓")
                    else:
                        print("    RGB: ✗")
                    if self.event_corners is not None:
                        print("    Events: ✓")
                    else:
                        print("    Events: ✗")
            
            # Visualization
            elif key == ord('v'):
                self.show_overlay = not self.show_overlay
            elif key == ord('+') or key == ord('='):
                self.overlay_alpha = min(1.0, self.overlay_alpha + 0.1)
            elif key == ord('-'):
                self.overlay_alpha = max(0.0, self.overlay_alpha - 0.1)
            
            # Save/Load
            elif key == 13:  # Enter
                self.save_calibration()
            elif key == ord('l'):
                self.load_calibration()
        
        cv2.destroyAllWindows()
        print("\n✓ Alignment tool closed")


def main():
    if len(sys.argv) < 2:
        print("Usage: python3 align_cameras.py <session_directory>")
        print("\nThis interactive tool helps align event camera to RGB camera.")
        print("Use manual controls or automatic checkerboard detection.")
        return
    
    session_dir = sys.argv[1]
    
    if not os.path.exists(session_dir):
        print(f"Error: {session_dir} not found")
        return
    
    aligner = InteractiveAligner(session_dir)
    
    try:
        aligner.run()
    except KeyboardInterrupt:
        print("\n\nCancelled")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
