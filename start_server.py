"""
Coco 服务启动器
一键启动所有服务
"""

import subprocess
import sys
import os

def check_python_version():
    """检查Python版本"""
    if sys.version_info < (3, 8):
        print("❌ 需要 Python 3.8+")
        return False
    print(f"✅ Python {sys.version_info.major}.{sys.version_info.minor}")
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
        print(f"❌ 缺少依赖: {', '.join(missing)}")
        print("   请运行: pip install -r requirements.txt")
        return False
    
    print("✅ 所有依赖已安装")
    return True

def check_gpu():
    """检查GPU"""
    try:
        import torch
        if torch.cuda.is_available():
            print(f"✅ GPU: {torch.cuda.get_device_name(0)}")
            print(f"   显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        else:
            print("⚠️ 未检测到GPU，将使用CPU模式（较慢）")
    except:
        pass

def start_server():
    """启动Flask服务器"""
    print("\n🚀 启动Coco服务...")
    print("   服务器地址: http://localhost:5000")
    print("   按 Ctrl+C 停止服务\n")
    
    try:
        subprocess.run([sys.executable, "server.py"])
    except KeyboardInterrupt:
        print("\n\n👋 Coco已休息，下次见！")

if __name__ == "__main__":
    print("""
    ╔══════════════════════════════════════════════╗
    ║       🐻‍❄️ 欢迎来到 Coco 抗抑郁小屋 🐻‍❄️       ║
    ╚══════════════════════════════════════════════╝
    """)
    
    if not check_python_version():
        sys.exit(1)
    
    if not check_dependencies():
        sys.exit(1)
    
    check_gpu()
    start_server()
