#!/usr/bin/env python3
"""
System Verification Script for 3D Pose Estimation Project
Tests: SMPL-X, Intel RealSense D415, and Event Camera (Metavision)
"""

import sys
import subprocess
import os
from pathlib import Path

class Colors:
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    RESET = '\033[0m'

def print_section(title):
    print(f"\n{Colors.BLUE}{'='*60}{Colors.RESET}")
    print(f"{Colors.BLUE}{title:^60}{Colors.RESET}")
    print(f"{Colors.BLUE}{'='*60}{Colors.RESET}\n")

def check_command(command, description):
    """Check if a command exists and return version if possible"""
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=5)
        if result.returncode == 0:
            print(f"{Colors.GREEN}✓{Colors.RESET} {description}")
            if result.stdout.strip():
                print(f"  {result.stdout.strip()}")
            return True
        else:
            print(f"{Colors.RED}✗{Colors.RESET} {description}")
            return False
    except Exception as e:
        print(f"{Colors.RED}✗{Colors.RESET} {description} - Error: {str(e)}")
        return False

def check_python_package(package_name, import_name=None):
    """Check if a Python package is installed"""
    if import_name is None:
        import_name = package_name
    
    try:
        __import__(import_name)
        print(f"{Colors.GREEN}✓{Colors.RESET} {package_name} is installed")
        return True
    except ImportError:
        print(f"{Colors.RED}✗{Colors.RESET} {package_name} is NOT installed")
        return False

def check_file_exists(filepath, description):
    """Check if a file or directory exists"""
    if os.path.exists(filepath):
        print(f"{Colors.GREEN}✓{Colors.RESET} {description}: {filepath}")
        return True
    else:
        print(f"{Colors.RED}✗{Colors.RESET} {description} NOT FOUND: {filepath}")
        return False

def main():
    print(f"\n{Colors.YELLOW}{'='*60}")
    print("  3D POSE ESTIMATION PROJECT - SYSTEM VERIFICATION")
    print(f"{'='*60}{Colors.RESET}\n")
    
    # System Info
    print_section("SYSTEM INFORMATION")
    check_command("uname -a", "System")
    check_command("python3 --version", "Python Version")
    check_command("pip3 --version", "Pip Version")
    
    # Check CUDA/GPU
    print_section("GPU & CUDA")
    check_command("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader", "NVIDIA GPU")
    check_command("nvcc --version | grep release", "CUDA Compiler")
    
    # PyTorch Check
    print_section("PYTORCH")
    if check_python_package("torch"):
        try:
            import torch
            print(f"  PyTorch Version: {torch.__version__}")
            print(f"  CUDA Available: {torch.cuda.is_available()}")
            if torch.cuda.is_available():
                print(f"  CUDA Version: {torch.version.cuda}")
                print(f"  Device Count: {torch.cuda.device_count()}")
                print(f"  Current Device: {torch.cuda.get_device_name(0)}")
        except Exception as e:
            print(f"  {Colors.YELLOW}Warning: {str(e)}{Colors.RESET}")
    
    # SMPL-X Check
    print_section("SMPL-X")
    check_python_package("smplx")
    smplx_paths = [
        "~/smplx",
        "~/models_smplx_v1_1",
        "~/models_smplx_v1_1/models"
    ]
    for path in smplx_paths:
        expanded_path = os.path.expanduser(path)
        check_file_exists(expanded_path, f"SMPL-X path")
    
    # Intel RealSense Check
    print_section("INTEL REALSENSE D415")
    check_command("which realsense-viewer", "RealSense Viewer")
    check_command("rs-enumerate-devices 2>/dev/null | head -5", "RealSense Devices")
    check_python_package("pyrealsense2")
    
    # Event Camera (Metavision) Check
    print_section("EVENT CAMERA (METAVISION)")
    check_command("which metavision_viewer", "Metavision Viewer")
    check_command("which metavision_player", "Metavision Player")
    openeb_paths = [
        "~/openeb",
        "~/openeb/build",
        "~/openeb/build/utils/scripts/setup_env.sh"
    ]
    for path in openeb_paths:
        expanded_path = os.path.expanduser(path)
        check_file_exists(expanded_path, "OpenEB path")
    
    # Additional Python Dependencies
    print_section("PYTHON DEPENDENCIES")
    dependencies = [
        ("numpy", "numpy"),
        ("opencv-python", "cv2"),
        ("pyrender", "pyrender"),
        ("trimesh", "trimesh"),
        ("matplotlib", "matplotlib"),
    ]
    
    for package, import_name in dependencies:
        check_python_package(package, import_name)
    
    # Summary
    print_section("VERIFICATION COMPLETE")
    print(f"{Colors.YELLOW}Next Steps:{Colors.RESET}")
    print("1. Run sample captures from each camera")
    print("2. Test SMPL-X pose generation")
    print("3. Integrate all components for multimodal pose estimation")
    
    print(f"\n{Colors.GREEN}Run the capture scripts to test each component:{Colors.RESET}")
    print("  - RealSense: python3 test_realsense.py")
    print("  - Event Camera: python3 test_event_camera.py")
    print("  - SMPL-X: python3 test_smplx.py")
    print()

if __name__ == "__main__":
    main()
