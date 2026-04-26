"""
Qwen2.5-3B-Instruct 模型文件完整性检查脚本
(无需安装任何依赖，纯文件检查)
"""

import os
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "Qwen2.5-1.5B-Instruct"

def check_model():
    print("=" * 60)
    print("Qwen2.5-1.5B-Instruct 模型文件检查")
    print("=" * 60)

    # 必需文件列表
    required_files = {
        "config.json": "模型配置",
        "tokenizer.json": "Tokenizer",
        "tokenizer_config.json": "Tokenizer配置",
        "vocab.json": "词表",
        "merges.txt": "BPE合并规则",
        "model.safetensors": "模型文件",
        "generation_config.json": "生成配置",
        "configuration.json": "模型结构配置",
        "README.md": "模型说明",
        "LICENSE": "许可证",
    }

    print(f"\n检查目录: {MODEL_PATH}")
    print("-" * 60)

    if not MODEL_PATH.exists():
        print(f"ERROR: 模型目录不存在: {MODEL_PATH}")
        return False

    all_ok = True
    total_size = 0

    for filename, desc in required_files.items():
        filepath = MODEL_PATH / filename
        if filepath.exists():
            size_bytes = filepath.stat().st_size
            total_size += size_bytes
            if size_bytes > 1024 * 1024:
                size_str = f"{size_bytes / (1024*1024):.1f} MB"
            else:
                size_str = f"{size_bytes / 1024:.1f} KB"
            print(f"  [OK] {filename}")
            print(f"       {desc} - {size_str}")
        else:
            print(f"  [MISSING] {filename}")
            print(f"            {desc} - 文件缺失!")
            all_ok = False

    print("-" * 60)
    total_mb = total_size / (1024 * 1024)
    print(f"模型总大小: {total_mb:.1f} MB")

    # 检查关键文件大小
    print("\n" + "=" * 60)
    print("文件大小验证 (关键文件)")
    print("=" * 60)

    # 模型文件
    model_files = [
        "model.safetensors",
    ]

    for mf in model_files:
        filepath = MODEL_PATH / mf
        if filepath.exists():
            size_mb = filepath.stat().st_size / (1024 * 1024)
            status = "OK" if size_mb > 100 else "WARNING (文件可能不完整)"
            print(f"  {mf}: {size_mb:.1f} MB [{status}]")

    print("\n" + "=" * 60)
    if all_ok:
        print("RESULT: 所有文件检查通过!")
        print("=" * 60)
        print("\n下一步:")
        print("1. 安装依赖: pip install torch transformers accelerate")
        print("2. 运行完整测试: python test_model.py")
        print("\n或者直接开始微调训练!")
        return True
    else:
        print("RESULT: 有文件缺失，请检查下载!")
        print("=" * 60)
        return False


if __name__ == "__main__":
    check_model()
