#!/usr/bin/env python3
"""
Timeline-Based Synchronized Capture Visualizer

Key improvements:
1. Uses absolute event timestamps (not frame mapping) - shows all events 
   within a time window regardless of chunk boundaries
2. Depth visualization matches RealSense Viewer (proper histogram equalization,
   TURBO colormap, clipping range)
3. Event visualization matches Metavision Viewer (no blur, sharp pixels,
   proper polarity colors)

Navigation is based on a unified timeline spanning the capture duration.
"""

import numpy as np
import cv2
import os
import sys
import json
import glob
from dataclasses import dataclass
from typing import List, Tuple, Optional


@dataclass
class TimelineConfig:
    """Configuration for timeline visualization"""
    # Depth visualization (matching RealSense Viewer defaults)
    depth_min_m: float = 0.3      # Minimum depth in meters
    depth_max_m: float = 3.0      # Maximum depth in meters
    depth_colormap: int = cv2.COLORMAP_TURBO  # TURBO matches RealSense Viewer
    
    # Event visualization (matching Metavision Viewer)
    event_accumulation_us: int = 33333  # ~33ms for 30fps equivalent
    event_on_color: Tuple[int, int, int] = (255, 255, 255)   # White for ON events (default MV)
    event_off_color: Tuple[int, int, int] = (128, 128, 128)  # Gray for OFF events
    event_background: Tuple[int, int, int] = (0, 0, 0)       # Black background
    

class TimelineVisualizer:
    def __init__(self, session_dir: str, config: Optional[TimelineConfig] = None):
        self.session_dir = session_dir
        self.config = config or TimelineConfig()
        
        # Metadata
        self.metadata = None
        self.version = 1  # Default for old captures
        
        # File lists
        self.rgb_files: List[str] = []
        self.depth_files: List[str] = []
        self.event_files: List[str] = []
        
        # Loaded event data (loaded once for efficiency)
        self.all_events = None
        self.events_loaded = False
        
        # Timeline
        self.timeline_start_us = 0   # Start of timeline in microseconds
        self.timeline_end_us = 0     # End of timeline in microseconds
        self.timeline_duration_us = 0
        self.event_time_offset = 0   # Offset to convert normalized time to raw event time
        
        # RGB frame timing (converted to microseconds relative to timeline)
        self.rgb_times_us: List[int] = []
        
        # Current state
        self.current_time_us = 0     # Current position on timeline
        self.time_step_us = 33333    # Step size (~33ms = 1 frame at 30fps)
        self.playing = False
        
        # Depth scale
        self.depth_scale = 0.001  # Default, will be overwritten from metadata
        
    def load_metadata(self) -> bool:
        """Load metadata"""
        metadata_path = os.path.join(self.session_dir, "metadata.json")
        if not os.path.exists(metadata_path):
            print(f"Error: metadata.json not found in {self.session_dir}")
            return False
            
        with open(metadata_path, 'r') as f:
            self.metadata = json.load(f)
        
        self.version = self.metadata.get('version', 1)
        self.depth_scale = self.metadata.get('depth_scale', 0.001)
        
        print(f"✓ Loaded metadata (version {self.version})")
        print(f"  RGB frames: {self.metadata['rgb_frames']}")
        print(f"  Event chunks: {self.metadata['event_chunks']}")
        print(f"  Total events: {self.metadata['total_events']}")
        
        return True
    
    def load_file_lists(self) -> bool:
        """Load file lists"""
        rgb_dir = os.path.join(self.session_dir, "rgb")
        depth_dir = os.path.join(self.session_dir, "depth")
        events_dir = os.path.join(self.session_dir, "events")
        
        self.rgb_files = sorted(glob.glob(os.path.join(rgb_dir, "*.png")))
        self.depth_files = sorted(glob.glob(os.path.join(depth_dir, "*.png")))
        self.event_files = sorted(glob.glob(os.path.join(events_dir, "*.npy")))
        
        print(f"  Files: {len(self.rgb_files)} RGB, {len(self.depth_files)} depth, {len(self.event_files)} events")
        return len(self.rgb_files) > 0
    
    def build_timeline(self) -> bool:
        """Build unified timeline from sensor timestamps"""
        print("\nBuilding timeline...")
        
        # Get the first event timestamp from metadata
        # This tells us when (in event camera time) the capture actually started
        first_event_us = self.metadata.get('first_event_time_us')
        event_sensor_ts = self.metadata.get('event_timestamps_sensor_us', [])
        
        if first_event_us is None and event_sensor_ts:
            first_event_us = event_sensor_ts[0][0]
            print(f"  first_event_time_us was null, calculated from chunks: {first_event_us} µs")
        
        if first_event_us is None:
            print("  WARNING: No first_event_time_us, will load from events...")
        
        # Load events to get actual timeline
        self._load_all_events()
        
        if self.all_events is not None and len(self.all_events) > 0:
            raw_start_us = int(self.all_events['t'].min())
            raw_end_us = int(self.all_events['t'].max())
            
            # Use first_event_us as the baseline if available
            if first_event_us is None:
                first_event_us = raw_start_us
            
            print(f"  Raw event range: {raw_start_us} to {raw_end_us} µs")
            print(f"  First event timestamp (baseline): {first_event_us} µs")
            
            # IMPORTANT: Normalize the event timeline so it starts at 0
            # The event camera's 't' values are microseconds since camera power-on
            # We want to make them relative to capture start
            self.event_time_offset = first_event_us
            
            # Timeline now represents time since capture started
            self.timeline_start_us = 0
            self.timeline_end_us = raw_end_us - first_event_us
            
            event_duration_us = self.timeline_end_us - self.timeline_start_us
            print(f"  Normalized event timeline: {self.timeline_start_us} to {self.timeline_end_us} µs")
            print(f"  Event duration: {event_duration_us / 1e6:.3f}s")
        else:
            print("  ERROR: No events loaded!")
            return False
        
        # Get RGB timestamps from metadata
        rgb_sys_ts = self.metadata.get('rgb_timestamps_system', []) or self.metadata.get('rgb_timestamps', [])
        
        print(f"  RGB system timestamps: {len(rgb_sys_ts)}")
        
        if not rgb_sys_ts:
            print("  ERROR: No RGB timestamps found!")
            return False
        
        # Calculate RGB capture duration
        rgb_duration_sys = rgb_sys_ts[-1] - rgb_sys_ts[0]
        print(f"  RGB capture duration (system): {rgb_duration_sys:.3f}s")
        
        # The capture_start_time tells us when the capture session began
        capture_start = self.metadata.get('capture_start_time', rgb_sys_ts[0])
        
        # Calculate when RGB started relative to capture start
        rgb_start_offset = rgb_sys_ts[0] - capture_start
        print(f"  RGB start offset from capture start: {rgb_start_offset * 1000:.1f}ms")
        
        # Map RGB timestamps to the normalized timeline
        # RGB frame time = (system_time - capture_start) in microseconds
        print(f"\n  Alignment strategy: Using capture_start_time as sync reference")
        print(f"  capture_start_time: {capture_start}")
        
        for rgb_t in rgb_sys_ts:
            # Time since capture started, in microseconds
            t_since_capture_start_us = (rgb_t - capture_start) * 1e6
            self.rgb_times_us.append(int(t_since_capture_start_us))
        
        print(f"  Mapped {len(self.rgb_times_us)} RGB frames")
        
        # Calculate timeline duration
        self.timeline_duration_us = self.timeline_end_us - self.timeline_start_us
        
        # Final summary
        print(f"\n  === Timeline Summary ===")
        print(f"  Event timeline: {self.timeline_start_us} to {self.timeline_end_us} µs ({self.timeline_duration_us / 1e6:.3f}s)")
        print(f"  Event time offset: {self.event_time_offset} µs ({self.event_time_offset / 1e6:.3f}s from camera boot)")
        
        if self.rgb_times_us:
            rgb_min = min(self.rgb_times_us)
            rgb_max = max(self.rgb_times_us)
            rgb_span = rgb_max - rgb_min
            print(f"  RGB timeline: {rgb_min} to {rgb_max} µs ({rgb_span / 1e6:.3f}s)")
            
            # Check alignment
            overlap_start = max(rgb_min, self.timeline_start_us)
            overlap_end = min(rgb_max, self.timeline_end_us)
            if overlap_end > overlap_start:
                overlap = overlap_end - overlap_start
                print(f"  Overlap: {overlap / 1e6:.3f}s")
            else:
                print(f"  WARNING: No overlap between RGB and event timelines!")
        
        return self.timeline_end_us > 0 and len(self.rgb_times_us) > 0
    
    def _load_all_events(self):
        """Load all events into memory for efficient timeline access"""
        if self.events_loaded:
            return
            
        print("  Loading all events into memory...")
        all_chunks = []
        
        for i, event_file in enumerate(self.event_files):
            events = np.load(event_file)
            if len(events) > 0:
                all_chunks.append(events)
            
            # Progress
            if (i + 1) % 50 == 0:
                print(f"    Loaded {i + 1}/{len(self.event_files)} chunks...")
        
        if all_chunks:
            self.all_events = np.concatenate(all_chunks)
            # Sort by timestamp for efficient slicing
            self.all_events = self.all_events[np.argsort(self.all_events['t'])]
            print(f"  ✓ Loaded {len(self.all_events)} events")
        else:
            self.all_events = np.array([])
            print("  ⚠ No events found")
        
        self.events_loaded = True
    
    def get_events_in_window(self, center_time_us: int, window_us: int) -> np.ndarray:
        """Get all events within a time window
        
        center_time_us is in normalized time (0 = capture start)
        We need to convert to raw event camera time by adding the offset
        """
        if not self.events_loaded:
            self._load_all_events()
        
        if self.all_events is None or len(self.all_events) == 0:
            return np.array([])
        
        # Convert from normalized time to raw event camera time
        offset = getattr(self, 'event_time_offset', 0)
        
        t_start = center_time_us + offset - window_us // 2
        t_end = center_time_us + offset + window_us // 2
        
        # Binary search for efficiency
        idx_start = np.searchsorted(self.all_events['t'], t_start)
        idx_end = np.searchsorted(self.all_events['t'], t_end)
        
        return self.all_events[idx_start:idx_end]
    
    def get_closest_rgb_frame(self, time_us: int) -> Tuple[int, int]:
        """Get index of closest RGB frame and its timestamp"""
        if not self.rgb_times_us:
            return 0, 0
        
        # Find closest frame
        diffs = [abs(t - time_us) for t in self.rgb_times_us]
        idx = np.argmin(diffs)
        return idx, self.rgb_times_us[idx]
    
    def visualize_depth_realsense_style(self, depth_raw: np.ndarray) -> np.ndarray:
        """
        Visualize depth matching RealSense Viewer style:
        - Clip to useful range (0.3m to 3.0m default)
        - Histogram equalization for better contrast
        - TURBO colormap (default in RealSense Viewer)
        """
        if depth_raw is None or depth_raw.size == 0:
            return np.zeros((480, 640, 3), dtype=np.uint8)
        
        # Convert to meters
        depth_m = depth_raw.astype(np.float32) * self.depth_scale
        
        # Clip to useful range
        depth_clipped = np.clip(depth_m, self.config.depth_min_m, self.config.depth_max_m)
        
        # Create mask for valid depth
        valid_mask = (depth_m > 0) & (depth_m <= self.config.depth_max_m)
        
        # Normalize to 0-255 within the clipped range
        depth_normalized = np.zeros_like(depth_clipped, dtype=np.uint8)
        
        if valid_mask.any():
            # Get valid depth values
            valid_depths = depth_clipped[valid_mask]
            
            # Histogram equalization on valid values
            # This improves visibility like RealSense Viewer
            depth_normalized_valid = ((depth_clipped[valid_mask] - self.config.depth_min_m) / 
                                     (self.config.depth_max_m - self.config.depth_min_m) * 255)
            depth_normalized_valid = np.clip(depth_normalized_valid, 0, 255).astype(np.uint8)
            
            # Apply histogram equalization
            depth_flat = depth_normalized_valid.flatten()
            hist, bins = np.histogram(depth_flat, bins=256, range=(0, 256))
            cdf = hist.cumsum()
            cdf_normalized = (cdf - cdf.min()) * 255 / (cdf.max() - cdf.min())
            depth_equalized = cdf_normalized[depth_flat].reshape(depth_normalized_valid.shape)
            
            depth_normalized[valid_mask] = depth_equalized.astype(np.uint8)
        
        # Apply colormap (TURBO matches RealSense Viewer)
        depth_colored = cv2.applyColorMap(depth_normalized, self.config.depth_colormap)
        
        # Set invalid depth to black
        depth_colored[~valid_mask] = [0, 0, 0]
        
        return depth_colored
    
    def visualize_events_metavision_style(self, events: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
        """
        Visualize events matching Metavision Viewer style:
        - No blur - sharp pixels
        - White for ON events, gray for OFF events (default MV style)
        - Black background
        - Latest event wins (no accumulation dimming)
        """
        height, width = shape
        
        # Start with background
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:] = self.config.event_background
        
        if events is None or len(events) == 0:
            return frame
        
        # Filter valid coordinates
        valid_mask = ((events['x'] >= 0) & (events['x'] < width) & 
                     (events['y'] >= 0) & (events['y'] < height))
        events = events[valid_mask]
        
        if len(events) == 0:
            return frame
        
        # Sort by timestamp so latest events are drawn last (on top)
        sort_idx = np.argsort(events['t'])
        events = events[sort_idx]
        
        # Get coordinates and polarities
        x = events['x'].astype(np.int32)
        y = events['y'].astype(np.int32)
        p = events['p']
        
        # Draw ON events (polarity 1)
        on_mask = p == 1
        if on_mask.any():
            frame[y[on_mask], x[on_mask]] = self.config.event_on_color
        
        # Draw OFF events (polarity 0) - drawn second so they can overwrite
        off_mask = p == 0
        if off_mask.any():
            frame[y[off_mask], x[off_mask]] = self.config.event_off_color
        
        return frame
    
    def load_rgb_frame(self, frame_idx: int) -> np.ndarray:
        """Load RGB frame by index"""
        if 0 <= frame_idx < len(self.rgb_files):
            return cv2.imread(self.rgb_files[frame_idx])
        return np.zeros((480, 640, 3), dtype=np.uint8)
    
    def load_depth_frame(self, frame_idx: int) -> np.ndarray:
        """Load raw depth frame by index"""
        if 0 <= frame_idx < len(self.depth_files):
            return cv2.imread(self.depth_files[frame_idx], cv2.IMREAD_UNCHANGED)
        return np.zeros((480, 640), dtype=np.uint16)
    
    def create_visualization(self, time_us: int) -> np.ndarray:
        """Create combined visualization for a given time point"""
        target_h, target_w = 480, 640
        
        # Get closest RGB frame
        rgb_idx, rgb_time = self.get_closest_rgb_frame(time_us)
        rgb_frame = self.load_rgb_frame(rgb_idx)
        rgb_frame = cv2.resize(rgb_frame, (target_w, target_h))
        
        # Get depth for same frame
        depth_raw = self.load_depth_frame(rgb_idx)
        depth_viz = self.visualize_depth_realsense_style(depth_raw)
        depth_viz = cv2.resize(depth_viz, (target_w, target_h))
        
        # Get events in window around current time
        events = self.get_events_in_window(time_us, self.config.event_accumulation_us)
        event_viz = self.visualize_events_metavision_style(events, (target_h, target_w))
        
        # Add labels
        cv2.putText(rgb_frame, "RGB", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        cv2.putText(depth_viz, f"Depth ({self.config.depth_min_m}-{self.config.depth_max_m}m)", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        event_count = len(events)
        window_ms = self.config.event_accumulation_us / 1000
        cv2.putText(event_viz, f"Events: {event_count} ({window_ms:.0f}ms window)", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # Combine horizontally
        combined = np.hstack([rgb_frame, depth_viz, event_viz])
        
        # Add timeline info
        time_s = (time_us - self.timeline_start_us) / 1e6
        total_s = self.timeline_duration_us / 1e6
        progress = (time_us - self.timeline_start_us) / self.timeline_duration_us * 100
        
        info_line = f"Time: {time_s:.3f}s / {total_s:.3f}s ({progress:.1f}%) | RGB frame: {rgb_idx + 1}/{len(self.rgb_files)} | Events: {event_count}"
        cv2.putText(combined, info_line, (10, combined.shape[0] - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Draw timeline bar
        bar_y = combined.shape[0] - 40
        bar_width = combined.shape[1] - 20
        bar_x = 10
        
        # Background bar
        cv2.rectangle(combined, (bar_x, bar_y - 5), (bar_x + bar_width, bar_y + 5), (50, 50, 50), -1)
        
        # Progress bar
        progress_width = int(bar_width * progress / 100)
        cv2.rectangle(combined, (bar_x, bar_y - 5), (bar_x + progress_width, bar_y + 5), (0, 200, 0), -1)
        
        # RGB frame markers
        for rgb_t in self.rgb_times_us:
            x_pos = int(bar_x + (rgb_t - self.timeline_start_us) / self.timeline_duration_us * bar_width)
            cv2.line(combined, (x_pos, bar_y - 8), (x_pos, bar_y + 8), (100, 100, 255), 1)
        
        # Current position marker
        current_x = int(bar_x + (time_us - self.timeline_start_us) / self.timeline_duration_us * bar_width)
        cv2.circle(combined, (current_x, bar_y), 6, (0, 255, 255), -1)
        
        # Controls
        controls = "SPACE:Play | </>:Frame | A/D:±100ms | W/S:±1s | R:Reset | +/-:Window | Q:Quit"
        cv2.putText(combined, controls, (10, combined.shape[0] - 55),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
        
        return combined
    
    def run(self):
        """Run the visualizer"""
        print("\n" + "=" * 70)
        print("Timeline-Based Synchronized Viewer")
        print("=" * 70)
        print("\nControls:")
        print("  SPACE      - Play/Pause")
        print("  LEFT/RIGHT - Previous/Next RGB frame time")
        print("  A/D        - Jump -100ms/+100ms")
        print("  W/S        - Jump -1s/+1s")
        print("  R          - Reset to start")
        print("  +/-        - Increase/Decrease event window")
        print("  1-4        - Set depth max range (1-4m)")
        print("  Q          - Quit")
        print("=" * 70)
        
        cv2.namedWindow('Timeline Viewer', cv2.WINDOW_NORMAL)
        cv2.resizeWindow('Timeline Viewer', 1920, 540)
        
        self.current_time_us = self.timeline_start_us
        
        while True:
            # Create visualization
            combined = self.create_visualization(self.current_time_us)
            cv2.imshow('Timeline Viewer', combined)
            
            # Handle input
            wait_time = 33 if self.playing else 0
            key = cv2.waitKey(wait_time) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord(' '):
                self.playing = not self.playing
                print(f"{'Playing' if self.playing else 'Paused'}")
            elif key == 81 or key == 2:  # Left arrow
                # Go to previous RGB frame time
                idx, _ = self.get_closest_rgb_frame(self.current_time_us)
                if idx > 0:
                    self.current_time_us = self.rgb_times_us[idx - 1]
                self.playing = False
            elif key == 83 or key == 3:  # Right arrow
                # Go to next RGB frame time
                idx, _ = self.get_closest_rgb_frame(self.current_time_us)
                if idx < len(self.rgb_times_us) - 1:
                    self.current_time_us = self.rgb_times_us[idx + 1]
                self.playing = False
            elif key == ord('a'):
                self.current_time_us = max(self.timeline_start_us, 
                                          self.current_time_us - 100000)  # -100ms
                self.playing = False
            elif key == ord('d'):
                self.current_time_us = min(self.timeline_end_us,
                                          self.current_time_us + 100000)  # +100ms
                self.playing = False
            elif key == ord('w'):
                self.current_time_us = max(self.timeline_start_us,
                                          self.current_time_us - 1000000)  # -1s
                self.playing = False
            elif key == ord('s'):
                self.current_time_us = min(self.timeline_end_us,
                                          self.current_time_us + 1000000)  # +1s
                self.playing = False
            elif key == ord('r'):
                self.current_time_us = self.timeline_start_us
                self.playing = False
            elif key == ord('+') or key == ord('='):
                self.config.event_accumulation_us = min(100000, 
                    self.config.event_accumulation_us + 10000)
                print(f"Event window: {self.config.event_accumulation_us / 1000:.0f}ms")
            elif key == ord('-'):
                self.config.event_accumulation_us = max(5000,
                    self.config.event_accumulation_us - 10000)
                print(f"Event window: {self.config.event_accumulation_us / 1000:.0f}ms")
            elif key in [ord('1'), ord('2'), ord('3'), ord('4')]:
                self.config.depth_max_m = float(chr(key))
                print(f"Depth max range: {self.config.depth_max_m}m")
            
            # Auto-advance if playing
            if self.playing:
                self.current_time_us += self.time_step_us
                if self.current_time_us > self.timeline_end_us:
                    self.current_time_us = self.timeline_start_us
        
        cv2.destroyAllWindows()


def main():
    if len(sys.argv) < 2:
        # Find most recent session
        if os.path.exists("synchronized_capture"):
            sessions = sorted(glob.glob("synchronized_capture/session_*"))
            if sessions:
                session_dir = sessions[-1]
                print(f"Using most recent: {session_dir}")
            else:
                print("No sessions found in synchronized_capture/")
                return
        else:
            print("Usage: python3 visualize_timeline.py <session_directory>")
            print("\nOptions:")
            print("  --depth-min <meters>   Minimum depth for visualization (default: 0.3)")
            print("  --depth-max <meters>   Maximum depth for visualization (default: 3.0)")
            print("  --event-window <ms>    Event accumulation window in ms (default: 33)")
            return
    else:
        session_dir = sys.argv[1]
    
    if not os.path.exists(session_dir):
        print(f"Error: {session_dir} not found")
        return
    
    # Parse optional arguments
    config = TimelineConfig()
    i = 2
    while i < len(sys.argv):
        if sys.argv[i] == '--depth-min' and i + 1 < len(sys.argv):
            config.depth_min_m = float(sys.argv[i + 1])
            i += 2
        elif sys.argv[i] == '--depth-max' and i + 1 < len(sys.argv):
            config.depth_max_m = float(sys.argv[i + 1])
            i += 2
        elif sys.argv[i] == '--event-window' and i + 1 < len(sys.argv):
            config.event_accumulation_us = int(float(sys.argv[i + 1]) * 1000)
            i += 2
        else:
            i += 1
    
    viz = TimelineVisualizer(session_dir, config)
    
    if not viz.load_metadata():
        return
    
    if not viz.load_file_lists():
        return
    
    if not viz.build_timeline():
        print("Error: Could not build timeline")
        return
    
    try:
        viz.run()
    except KeyboardInterrupt:
        print("\n✓ Stopped by user")
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
