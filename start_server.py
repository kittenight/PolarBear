import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SERVER_ENTRY = PROJECT_ROOT / "backend" / "server.py"

def check_python_version():
    """检查Python版本"""
    if sys.version_info < (3, 8):
        print("[ERROR] Python 3.8+ is required.")
        return False
    print(f"[OK] Python {sys.version_info.major}.{sys.version_info.minor}")
    return True

def check_dependencies():
    """检查依赖是否安装"""
    required = ['flask', 'flask_cors', 'torch', 'transformers', 'peft', 'edge_tts']
    missing = []
    
    for package in required:
        try:
            __import__(package)
        except ImportError:
            missing.append(package)
    
    if missing:
        print(f"[ERROR] Missing dependencies: {', '.join(missing)}")
        print("        Run: pip install -r requirements.txt")
        return False
    
    print("[OK] Dependencies are installed.")
    return True

def check_gpu():
    """检查GPU"""
    try:
        import torch
        if torch.cuda.is_available():
            print(f"[OK] GPU: {torch.cuda.get_device_name(0)}")
            print(f"     VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        else:
            print("[WARN] GPU not detected; CPU mode will be slow.")
    except Exception:
        pass

def start_server():
    """启动Flask服务器"""
    print("\n[START] Coco service")
    print("        App:    http://localhost:5000")
    print("        Health: http://localhost:5000/api/health")
    print("        Press Ctrl+C to stop.\n")
    
    try:
        subprocess.run([sys.executable, str(SERVER_ENTRY)], cwd=str(PROJECT_ROOT))
    except KeyboardInterrupt:
        print("\n\nCoco stopped.")

if __name__ == "__main__":
    print("""
    ==============================================
       Coco companion app
    ==============================================
    """)
    
    if not check_python_version():
        sys.exit(1)
    
    if not check_dependencies():
        sys.exit(1)
    
    check_gpu()
    start_server()
