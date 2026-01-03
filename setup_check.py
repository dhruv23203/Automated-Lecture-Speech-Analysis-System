"""
Setup verification script for Lecture Speech Analysis System
Checks if all dependencies are properly installed
"""

import sys

def check_imports():
    """Check if all required packages can be imported"""
    print("Checking dependencies...")
    print("-" * 60)
    
    required_packages = {
        'whisper': 'openai-whisper',
        'librosa': 'librosa',
        'numpy': 'numpy',
        'soundfile': 'soundfile',
        'ffmpeg': 'ffmpeg-python'
    }
    
    all_ok = True
    
    for module_name, package_name in required_packages.items():
        try:
            if module_name == 'ffmpeg':
                import ffmpeg
            else:
                __import__(module_name)
            print(f"[OK] {package_name:20s} - Installed")
        except ImportError as e:
            print(f"[X]  {package_name:20s} - MISSING")
            print(f"     Error: {e}")
            all_ok = False
    
    print("-" * 60)
    
    if all_ok:
        print("\n[SUCCESS] All dependencies are installed correctly!")
        print("\nYou can now use the system:")
        print("  python lecture_analyzer.py <audio_file> [model_size]")
        return True
    else:
        print("\n[ERROR] Some dependencies are missing.")
        print("Please run: pip install -r requirements.txt")
        return False

def check_ffmpeg_system():
    """Check if FFmpeg is available on the system"""
    import subprocess
    print("\nChecking FFmpeg installation...")
    print("-" * 60)
    
    try:
        result = subprocess.run(['ffmpeg', '-version'], 
                              capture_output=True, 
                              text=True, 
                              timeout=5)
        if result.returncode == 0:
            version_line = result.stdout.split('\n')[0]
            print(f"[OK] FFmpeg is installed: {version_line}")
            return True
        else:
            print("[X]  FFmpeg is not working properly")
            return False
    except FileNotFoundError:
        print("[X]  FFmpeg is not installed or not in PATH")
        print("\nPlease install FFmpeg:")
        print("  Windows: Download from https://ffmpeg.org/download.html")
        print("  Or use: choco install ffmpeg")
        return False
    except Exception as e:
        print(f"[X]  Error checking FFmpeg: {e}")
        return False

if __name__ == "__main__":
    print("=" * 60)
    print("Lecture Speech Analysis System - Setup Check")
    print("=" * 60)
    print()
    
    imports_ok = check_imports()
    ffmpeg_ok = check_ffmpeg_system()
    
    print("\n" + "=" * 60)
    if imports_ok and ffmpeg_ok:
        print("[SUCCESS] System is ready to use!")
        sys.exit(0)
    else:
        print("[WARNING] Please fix the issues above before using the system.")
        sys.exit(1)

