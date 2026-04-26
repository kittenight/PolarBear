# QLoRA 微调准备指南

## ✅ 已完成的修改

### train_lora.py 修改内容

1. **模型路径**: `Qwen2.5-3B-Instruct` → `Qwen2.5-1.5B-Instruct`
2. **Batch Size**: 1 → 2（1.5B 模型可以用更大的 batch）
3. **梯度累积**: 8 → 4
4. **最大序列长度**: 1024 → 512（节省内存）
5. **学习率**: 1e-4 → 2e-4
6. **LoRA Rank**: 16 → 8（1.5B 模型不需要太高的 rank）
7. **LoRA Alpha**: 32 → 16
8. **Target Modules**: 简化只保留 `q_proj`, `v_proj`

## 📦 需要做的事情

### 1. 下载模型

```bash
# 使用 ModelScope 下载
modelscope download --model Qwen/Qwen2.5-1.5B-Instruct --local_dir ./models/Qwen2.5-1.5B-Instruct
```

或者使用 Python：

```python
from modelscope import snapshot_download
snapshot_download('Qwen/Qwen2.5-1.5B-Instruct', cache_dir='./models')
```

### 2. 安装依赖

确保已安装：

```bash
pip install transformers datasets peft trl bitsandbytes accelerate
```

### 3. 运行训练

```bash
python train_lora.py
```

### 4. 内存和显存需求

| 资源 | 需求 | 你的配置 |
|------|------|---------|
| **显存 (GPU)** | 4-6 GB | RTX 4060 ✅ 8GB |
| **内存 (RAM)** | 6-8 GB | 需要确认 |
| **磁盘空间** | ~3 GB | 应该够 |

## 🎯 下一步

训练完成后，需要修改 `chat_service.py` 加载 LoRA 适配器：

```python
# chat_service.py 中修改
lora_path = "./lora_adapter"  # 已有的配置，保持不变
```

然后重启服务器即可加载微调后的模型。
