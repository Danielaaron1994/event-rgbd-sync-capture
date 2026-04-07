#!/usr/bin/env python3
"""
Synchronized RGB-D + Event Camera Capture V3
Properly synchronizes event camera start time with RGB camera

Key fix: The EventsIterator buffers events from the moment it's created.
We need to either:
1. Create the iterator right before capture starts, OR
2. Discard events that arrived before capture_start_time

This version uses approach #2 - we record the first event's timestamp
that arrives AFTER capture starts, and use that as our baseline.
"""

import numpy as np
import cv2
import os
import sys
import threading
import time
from datetime import datetime
import json

# Import RealSense
try:
    import pyrealsense2 as rs
    REALSENSE_AVAILABLE = True
except ImportError:
    REALSENSE_AVAILABLE = False
    print("Error: pyrealsense2 not installed")
    sys.exit(1)

# Import Metavision
try:
    from metavision_core.event_io import EventsIterator
    METAVISION_AVAILABLE = True
except ImportError:
    METAVISION_AVAILABLE = False
    print("Error: Metavision SDK not available")
    print("Run: source ~/openeb/build/utils/scripts/setup_env.sh")
    sys.exit(1)


class SynchronizedCaptureV3:
    def __init__(self, rgb_width=640, rgb_height=480, rgb_fps=30, event_delta_t=10000):
        self.rgb_width = rgb_width
        self.rgb_height = rgb_height
        self.rgb_fps = rgb_fps
        self.event_delta_t = event_delta_t  # microseconds
        
        # Storage for captured data
        self.rgb_frames = []
        self.depth_frames = []
        self.rgb_timestamps_system = []
        self.rgb_timestamps_sensor = []
        
        self.event_chunks = []
        self.event_timestamps_system = []
        self.event_timestamps_sensor = []  # (t_start, t_end) RELATIVE to first_event_time
        
        # Synchronization reference
        self.capture_start_time = None
        self.first_event_time = None  # First event timestamp AFTER capture starts
        self.first_rgb_time = None
        
        # Threading
        self.running = False
        self.capture_started = False  # Flag to indicate actual capture has started
        self.rgb_thread = None
        self.event_thread = None
        
        # RealSense
        self.rs_pipeline = None
        self.rs_align = None
        self.depth_scale = None
        
        # Metavision - will be created right before capture
        self.event_iterator = None
        
    def initialize_realsense(self):
        """Initialize RealSense D415"""
        print("Initializing RealSense D415...")
        
        self.rs_pipeline = rs.pipeline()
        config = rs.config()
        
        config.enable_stream(rs.stream.depth, self.rgb_width, self.rgb_height, 
                           rs.format.z16, self.rgb_fps)
        config.enable_stream(rs.stream.color, self.rgb_width, self.rgb_height, 
                           rs.format.bgr8, self.rgb_fps)
        
        profile = self.rs_pipeline.start(config)
        self.rs_align = rs.align(rs.stream.color)
        
        depth_sensor = profile.get_device().first_depth_sensor()
        self.depth_scale = depth_sensor.get_depth_scale()
        
        print(f"✓ RealSense initialized")
        print(f"  Resolution: {self.rgb_width}x{self.rgb_height}")
        print(f"  FPS: {self.rgb_fps}")
        print(f"  Depth scale: {self.depth_scale}")
        
        # Warmup
        print("  Warming up camera...")
        for _ in range(30):
            self.rs_pipeline.wait_for_frames()
        
        return True
    
    def initialize_event_camera(self):
        """Initialize Event Camera - just verify it's available"""
        print("\nEvent Camera will be initialized at capture start...")
        print("  (This ensures no buffered events from before capture)")
        return True
    
    def _create_event_iterator(self):
        """Create event iterator right before capture"""
        print("Creating event iterator...")
        try:
            self.event_iterator = EventsIterator(input_path="", delta_t=self.event_delta_t)
            print(f"✓ Event camera ready (slice duration: {self.event_delta_t / 1000:.1f}ms)")
            return True
        except Exception as e:
            print(f"✗ Error creating event iterator: {e}")
            return False
    
    def capture_rgb_thread(self):
        """Thread function for RGB-D capture"""
        print("RGB-D capture thread started")
        frame_count = 0
        
        while self.running:
            try:
                frames = self.rs_pipeline.wait_for_frames()
                system_time = time.time()
                
                # Only store frames after capture has officially started
                if not self.capture_started:
                    continue
                
                aligned_frames = self.rs_align.process(frames)
                depth_frame = aligned_frames.get_depth_frame()
                color_frame = aligned_frames.get_color_frame()
                
                if not depth_frame or not color_frame:
                    continue
                
                sensor_timestamp_ms = color_frame.get_timestamp()
                
                if self.first_rgb_time is None:
                    self.first_rgb_time = sensor_timestamp_ms
                
                depth_image = np.asanyarray(depth_frame.get_data())
                color_image = np.asanyarray(color_frame.get_data())
                
                self.rgb_frames.append(color_image.copy())
                self.depth_frames.append(depth_image.copy())
                self.rgb_timestamps_system.append(system_time)
                self.rgb_timestamps_sensor.append(sensor_timestamp_ms)
                
                frame_count += 1
                
            except Exception as e:
                print(f"RGB capture error: {e}")
                break
        
        print(f"RGB-D capture thread stopped ({frame_count} frames)")
    
    def capture_events_thread(self):
        """Thread function for Event capture"""
        print("Event capture thread started")
        total_events = 0
        chunks_before_start = 0
        
        try:
            for events in self.event_iterator:
                if not self.running:
                    break
                
                if len(events) == 0:
                    continue
                
                system_time = time.time()
                
                # Skip events that arrived before capture officially started
                if not self.capture_started:
                    chunks_before_start += 1
                    continue
                
                # Get event timestamps
                t_start = int(events['t'].min())
                t_end = int(events['t'].max())
                
                # Record the first event timestamp as our baseline
                if self.first_event_time is None:
                    self.first_event_time = t_start
                    print(f"  First event timestamp: {t_start} µs")
                
                # Store events with timestamps RELATIVE to first_event_time
                # This normalizes the timeline to start at 0
                events_normalized = events.copy()
                events_normalized['t'] = events_normalized['t'] - self.first_event_time
                
                self.event_chunks.append(events_normalized)
                self.event_timestamps_system.append(system_time)
                # Store normalized timestamps
                self.event_timestamps_sensor.append((
                    t_start - self.first_event_time,
                    t_end - self.first_event_time
                ))
                total_events += len(events)
                    
        except Exception as e:
            print(f"Event capture error: {e}")
        
        print(f"Event capture thread stopped ({total_events} events, skipped {chunks_before_start} pre-start chunks)")
    
    def start_capture(self, duration_seconds=5.0):
        """Start synchronized capture"""
        print("\n" + "=" * 60)
        print(f"Starting synchronized capture for {duration_seconds} seconds")
        print("=" * 60)
        
        # Clear previous data
        self.rgb_frames.clear()
        self.depth_frames.clear()
        self.rgb_timestamps_system.clear()
        self.rgb_timestamps_sensor.clear()
        self.event_chunks.clear()
        self.event_timestamps_system.clear()
        self.event_timestamps_sensor.clear()
        self.first_event_time = None
        self.first_rgb_time = None
        self.capture_started = False
        
        # Create event iterator NOW (not during init)
        if not self._create_event_iterator():
            return None
        
        # Start threads (but they won't record until capture_started is True)
        self.running = True
        
        self.rgb_thread = threading.Thread(target=self.capture_rgb_thread)
        self.event_thread = threading.Thread(target=self.capture_events_thread)
        
        self.rgb_thread.start()
        self.event_thread.start()
        
        # Small delay to let threads start
        time.sleep(0.1)
        
        # NOW start capture - this is the sync point
        self.capture_start_time = time.time()
        self.capture_started = True
        print(f"Capture started at system time: {self.capture_start_time}")
        
        # Progress display
        try:
            while True:
                elapsed = time.time() - self.capture_start_time
                if elapsed >= duration_seconds:
                    break
                
                progress = (elapsed / duration_seconds) * 100
                rgb_count = len(self.rgb_frames)
                event_count = sum(len(e) for e in self.event_chunks)
                
                print(f"\rProgress: {progress:5.1f}% | "
                      f"RGB frames: {rgb_count:4d} | "
                      f"Events: {event_count:8d}", 
                      end='', flush=True)
                
                time.sleep(0.1)
        
        except KeyboardInterrupt:
            print("\n\nCapture interrupted by user")
        
        # Stop capture
        print("\n\nStopping capture...")
        self.running = False
        
        self.rgb_thread.join(timeout=2.0)
        self.event_thread.join(timeout=2.0)
        
        print("✓ Capture complete")
        
        return self.get_capture_summary()
    
    def get_capture_summary(self):
        """Get summary of captured data"""
        total_events = sum(len(e) for e in self.event_chunks)
        
        summary = {
            'rgb_frames': len(self.rgb_frames),
            'depth_frames': len(self.depth_frames),
            'event_chunks': len(self.event_chunks),
            'total_events': total_events,
            'rgb_fps': 0,
            'event_rate': 0
        }
        
        if len(self.rgb_timestamps_system) > 1:
            duration = self.rgb_timestamps_system[-1] - self.rgb_timestamps_system[0]
            summary['rgb_duration'] = duration
            summary['rgb_fps'] = len(self.rgb_frames) / duration if duration > 0 else 0
        
        if len(self.event_timestamps_sensor) > 0:
            # Event timestamps are already normalized to start at 0
            first_t = self.event_timestamps_sensor[0][0]
            last_t = self.event_timestamps_sensor[-1][1]
            event_duration = (last_t - first_t) / 1e6
            summary['event_duration'] = event_duration
            summary['event_rate'] = total_events / event_duration if event_duration > 0 else 0
        
        return summary
    
    def save_capture(self, output_dir="synchronized_capture"):
        """Save all captured data"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_dir = os.path.join(output_dir, f"session_{timestamp}")
        
        rgb_dir = os.path.join(session_dir, "rgb")
        depth_dir = os.path.join(session_dir, "depth")
        events_dir = os.path.join(session_dir, "events")
        
        os.makedirs(rgb_dir, exist_ok=True)
        os.makedirs(depth_dir, exist_ok=True)
        os.makedirs(events_dir, exist_ok=True)
        
        print(f"\nSaving data to: {session_dir}")
        
        # Save RGB frames
        print(f"Saving {len(self.rgb_frames)} RGB frames...")
        for i, frame in enumerate(self.rgb_frames):
            cv2.imwrite(os.path.join(rgb_dir, f"frame_{i:06d}.png"), frame)
        
        # Save depth frames
        print(f"Saving {len(self.depth_frames)} depth frames...")
        for i, frame in enumerate(self.depth_frames):
            cv2.imwrite(os.path.join(depth_dir, f"depth_{i:06d}.png"), frame)
        
        # Save event chunks (already normalized)
        print(f"Saving {len(self.event_chunks)} event chunks...")
        for i, events in enumerate(self.event_chunks):
            np.save(os.path.join(events_dir, f"events_{i:06d}.npy"), events)
        
        # Metadata
        metadata = {
            'capture_timestamp': timestamp,
            'version': 3,  # New version with proper sync
            
            'rgb_frames': len(self.rgb_frames),
            'depth_frames': len(self.depth_frames),
            'event_chunks': len(self.event_chunks),
            'total_events': sum(len(e) for e in self.event_chunks),
            
            'rgb_resolution': [self.rgb_width, self.rgb_height],
            'rgb_fps': self.rgb_fps,
            'depth_scale': self.depth_scale,
            'event_delta_t_us': self.event_delta_t,
            
            'capture_start_time': self.capture_start_time,
            'rgb_timestamps_system': [float(t) for t in self.rgb_timestamps_system],
            'event_timestamps_system': [float(t) for t in self.event_timestamps_system],
            
            'rgb_timestamps_sensor_ms': [float(t) for t in self.rgb_timestamps_sensor],
            'event_timestamps_sensor_us': self.event_timestamps_sensor,  # Already normalized
            
            # These are now properly set
            'first_event_time_us': 0,  # Events are normalized to start at 0
            'first_event_time_raw_us': int(self.first_event_time) if self.first_event_time else None,
            'first_rgb_time_ms': float(self.first_rgb_time) if self.first_rgb_time else None,
        }
        
        with open(os.path.join(session_dir, "metadata.json"), 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"✓ All data saved to: {session_dir}")
        return session_dir
    
    def cleanup(self):
        """Clean up resources"""
        if self.rs_pipeline:
            self.rs_pipeline.stop()
            print("✓ RealSense stopped")


def main():
    print("=" * 60)
    print("Synchronized Multi-Camera Capture V3")
    print("RGB-D (RealSense D415) + Event Camera")
    print("=" * 60)
    print("\nV3 Features:")
    print("  - Event iterator created at capture start (no pre-buffering)")
    print("  - Events normalized to start at 0")
    print("  - Proper synchronization between RGB and events")
    print("=" * 60)
    
    if not REALSENSE_AVAILABLE or not METAVISION_AVAILABLE:
        print("\nError: Required libraries not available")
        return
    
    capture = SynchronizedCaptureV3(
        rgb_width=640, 
        rgb_height=480, 
        rgb_fps=30,
        event_delta_t=10000
    )
    
    try:
        if not capture.initialize_realsense():
            return
        
        if not capture.initialize_event_camera():
            return
        
        print("\n" + "=" * 60)
        duration_input = input("Enter capture duration in seconds (default 5): ").strip()
        duration = float(duration_input) if duration_input else 5.0
        
        print("\nGet ready! Capture will start in 3 seconds...")
        time.sleep(3)
        
        summary = capture.start_capture(duration_seconds=duration)
        
        if summary:
            print("\n" + "=" * 60)
            print("Capture Summary")
            print("=" * 60)
            print(f"RGB frames captured:   {summary['rgb_frames']}")
            print(f"Depth frames captured: {summary['depth_frames']}")
            print(f"Event chunks captured: {summary['event_chunks']}")
            print(f"Total events:          {summary['total_events']}")
            print(f"RGB duration:          {summary.get('rgb_duration', 0):.2f} seconds")
            print(f"Event duration:        {summary.get('event_duration', 0):.2f} seconds")
            print(f"RGB framerate:         {summary.get('rgb_fps', 0):.1f} fps")
            print(f"Event rate:            {summary.get('event_rate', 0):.0f} events/sec")
            print("=" * 60)
            
            save_choice = input("\nSave captured data? (y/n): ").strip().lower()
            if save_choice == 'y':
                session_dir = capture.save_capture()
                print(f"\n✓ Data saved successfully!")
                print(f"\nTo visualize: python3 visualize_timeline.py {session_dir}")
    
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        capture.cleanup()
        print("\n✓ Cleanup complete")


if __name__ == "__main__":
    main()
