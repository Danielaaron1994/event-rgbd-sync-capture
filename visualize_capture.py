#!/usr/bin/env python3
"""
Visualize Synchronized Capture Data
Shows RGB, Depth, and Events side-by-side
"""

import numpy as np
import cv2
import os
import sys
import json
import glob

class CaptureVisualizer:
    def __init__(self, session_dir):
        """
        Initialize visualizer
        
        Args:
            session_dir: Path to captured session directory
        """
        self.session_dir = session_dir
        self.metadata = None
        
        self.rgb_files = []
        self.depth_files = []
        self.event_files = []
        
    def load_metadata(self):
        """Load session metadata"""
        metadata_path = os.path.join(self.session_dir, "metadata.json")
        
        if not os.path.exists(metadata_path):
            print(f"Error: metadata.json not found in {self.session_dir}")
            return False
        
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)
        
        print("=" * 60)
        print("Session Metadata")
        print("=" * 60)
        
        # Handle different metadata formats
        if 'capture_timestamp' in self.metadata:
            print(f"Timestamp: {self.metadata['capture_timestamp']}")
        elif 'timestamp' in self.metadata:
            print(f"Timestamp: {self.metadata['timestamp']}")
        
        print(f"RGB frames: {self.metadata.get('rgb_frames', 0)}")
        print(f"Depth frames: {self.metadata.get('depth_frames', 0)}")
        print(f"Event chunks: {self.metadata.get('event_chunks', 0)}")
        print(f"Total events: {self.metadata.get('total_events', 0)}")
        
        # Calculate duration from timestamps
        if 'rgb_timestamps' in self.metadata and len(self.metadata['rgb_timestamps']) > 1:
            duration = self.metadata['rgb_timestamps'][-1] - self.metadata['rgb_timestamps'][0]
            fps = len(self.metadata['rgb_timestamps']) / duration
            print(f"Duration: {duration:.2f}s")
            print(f"FPS: {fps:.1f}")
        
        print("=" * 60)
        
        return True
    
    def load_files(self):
        """Load file lists"""
        rgb_dir = os.path.join(self.session_dir, "rgb")
        depth_dir = os.path.join(self.session_dir, "depth")
        events_dir = os.path.join(self.session_dir, "events")
        
        self.rgb_files = sorted(glob.glob(os.path.join(rgb_dir, "*.png")))
        self.depth_files = sorted(glob.glob(os.path.join(depth_dir, "*.png")))
        self.event_files = sorted(glob.glob(os.path.join(events_dir, "*.npy")))
        
        print(f"\nLoaded:")
        print(f"  RGB files: {len(self.rgb_files)}")
        print(f"  Depth files: {len(self.depth_files)}")
        print(f"  Event files: {len(self.event_files)}")
        
        if len(self.rgb_files) == 0:
            print("Error: No RGB files found")
            return False
        
        return True
    
    def create_event_visualization(self, events, width=640, height=480):
        """Create visualization from events"""
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        
        if len(events) == 0:
            return frame
        
        # Filter valid coordinates
        valid_mask = (events['y'] >= 0) & (events['y'] < height) & \
                     (events['x'] >= 0) & (events['x'] < width)
        events = events[valid_mask]
        
        if len(events) == 0:
            return frame
        
        # Separate positive and negative events
        pos_events = events[events['p'] == 1]
        neg_events = events[events['p'] == 0]
        
        # Draw positive events (cyan)
        if len(pos_events) > 0:
            frame[pos_events['y'], pos_events['x']] = [255, 255, 0]
        
        # Draw negative events (magenta)
        if len(neg_events) > 0:
            frame[neg_events['y'], neg_events['x']] = [255, 0, 255]
        
        return frame
    
    def create_depth_colormap(self, depth_image):
        """Create colormap for depth visualization"""
        depth_colormap = cv2.applyColorMap(
            cv2.convertScaleAbs(depth_image, alpha=0.03),
            cv2.COLORMAP_JET
        )
        return depth_colormap
    
    def play_synchronized(self):
        """Play back synchronized data"""
        print("\n" + "=" * 60)
        print("Playing Synchronized Capture")
        print("=" * 60)
        print("\nControls:")
        print("  SPACE - Pause/Resume")
        print("  'q' - Quit")
        print("  ',' - Previous frame")
        print("  '.' - Next frame")
        print("  'r' - Restart")
        print("  's' - Save current frame")
        
        frame_idx = 0
        paused = False
        
        # Calculate fps for playback
        fps = self.metadata.get('fps_rgb', 30)
        delay = int(1000 / fps)
        
        while True:
            # Load RGB
            if frame_idx < len(self.rgb_files):
                rgb_image = cv2.imread(self.rgb_files[frame_idx])
            else:
                rgb_image = np.zeros((480, 640, 3), dtype=np.uint8)
            
            # Load Depth
            if frame_idx < len(self.depth_files):
                depth_image = cv2.imread(self.depth_files[frame_idx], cv2.IMREAD_UNCHANGED)
                depth_colormap = self.create_depth_colormap(depth_image)
            else:
                depth_colormap = np.zeros((480, 640, 3), dtype=np.uint8)
            
            # Load Events (use closest event chunk)
            event_idx = min(frame_idx, len(self.event_files) - 1)
            if event_idx >= 0 and event_idx < len(self.event_files):
                events = np.load(self.event_files[event_idx])
                event_viz = self.create_event_visualization(events)
                num_events = len(events)
            else:
                event_viz = np.zeros((480, 640, 3), dtype=np.uint8)
                num_events = 0
            
            # Add labels
            cv2.putText(rgb_image, "RGB", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(depth_colormap, "Depth", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(event_viz, f"Events ({num_events})", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Add frame info
            info_text = f"Frame: {frame_idx + 1}/{len(self.rgb_files)} | " + \
                       f"Time: {frame_idx / fps:.2f}s | " + \
                       ("PAUSED" if paused else "PLAYING")
            
            cv2.putText(rgb_image, info_text, (10, 460),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Create combined view
            top_row = np.hstack([rgb_image, depth_colormap])
            bottom_row = np.hstack([event_viz, np.zeros_like(event_viz)])
            combined = np.vstack([top_row, bottom_row])
            
            # Display
            cv2.imshow('Synchronized Capture Playback', combined)
            
            # Handle keyboard input
            key = cv2.waitKey(delay if not paused else 0) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord(' '):
                paused = not paused
            elif key == ord(','):  # Previous frame
                frame_idx = max(0, frame_idx - 1)
            elif key == ord('.'):  # Next frame
                frame_idx = min(len(self.rgb_files) - 1, frame_idx + 1)
            elif key == ord('r'):  # Restart
                frame_idx = 0
            elif key == ord('s'):  # Save
                save_path = f"frame_{frame_idx:06d}_combined.png"
                cv2.imwrite(save_path, combined)
                print(f"\nSaved frame to: {save_path}")
            
            # Auto advance if not paused
            if not paused:
                frame_idx += 1
                if frame_idx >= len(self.rgb_files):
                    frame_idx = 0  # Loop
        
        cv2.destroyAllWindows()
    
    def create_summary(self):
        """Create a summary image with sample frames"""
        print("\nCreating summary visualization...")
        
        # Select sample frames (start, middle, end)
        n_samples = min(6, len(self.rgb_files))
        indices = np.linspace(0, len(self.rgb_files) - 1, n_samples, dtype=int)
        
        sample_frames = []
        
        for idx in indices:
            # Load RGB
            rgb = cv2.imread(self.rgb_files[idx])
            rgb_small = cv2.resize(rgb, (320, 240))
            
            # Load Depth
            depth = cv2.imread(self.depth_files[min(idx, len(self.depth_files) - 1)], 
                              cv2.IMREAD_UNCHANGED)
            depth_colormap = self.create_depth_colormap(depth)
            depth_small = cv2.resize(depth_colormap, (320, 240))
            
            # Load Events
            event_idx = min(idx, len(self.event_files) - 1)
            events = np.load(self.event_files[event_idx])
            event_viz = self.create_event_visualization(events)
            event_small = cv2.resize(event_viz, (320, 240))
            
            # Stack RGB + Depth + Events
            combined = np.hstack([rgb_small, depth_small, event_small])
            
            # Add frame number
            cv2.putText(combined, f"Frame {idx}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            sample_frames.append(combined)
        
        # Stack all samples vertically
        summary = np.vstack(sample_frames)
        
        # Save summary
        summary_path = os.path.join(self.session_dir, "summary.png")
        cv2.imwrite(summary_path, summary)
        
        print(f"✓ Summary saved to: {summary_path}")
        
        return summary_path
    
    def run(self):
        """Run visualization"""
        if not self.load_metadata():
            return False
        
        if not self.load_files():
            return False
        
        # Create summary
        self.create_summary()
        
        # Play synchronized
        self.play_synchronized()
        
        return True

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 visualize_capture.py <session_directory>")
        print("\nExample:")
        print("  python3 visualize_capture.py synchronized_capture/session_20251229_143045")
        print("\nOr find latest session:")
        
        # Find latest session
        if os.path.exists("synchronized_capture"):
            sessions = sorted(glob.glob("synchronized_capture/session_*"))
            if sessions:
                latest = sessions[-1]
                print(f"\nLatest session: {latest}")
                print(f"Run: python3 visualize_capture.py {latest}")
        
        return
    
    session_dir = sys.argv[1]
    
    if not os.path.exists(session_dir):
        print(f"Error: Directory not found: {session_dir}")
        return
    
    visualizer = CaptureVisualizer(session_dir)
    visualizer.run()

if __name__ == "__main__":
    main()
