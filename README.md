# 🐻‍❄️ Coco - 抗抑郁北极熊对话助手

一个温暖治愈的AI伴侣，基于北极熊Coco抚慰人心。

## ✨ 功能

- 💬 **文字对话** - 和Coco聊天，获得温暖的回复
- 🎤 **语音输入** - 说话告诉Coco你的心情
- 🔊 **语音回复** - Coco用温柔的声音回应你
- 🤗 **LoRA微调** - 专为抗抑郁场景优化的AI模型

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 启动服务器

```bash
python start_server.py
```

服务器启动后，打开浏览器访问:
- **前端页面**: `http://localhost:5000`
- **API测试**: `http://localhost:5000/`

### 3. 使用对话功能

1. 点击右下角的 💬 按钮打开对话面板
2. 输入文字或点击麦克风图标语音输入
3. Coco会温柔地回复你

## 📁 项目结构

```
PolarBear/
├── server.py           # Flask 后端服务
├── chat_service.py     # 对话服务（AI模型）
├── whisper_service.py  # 语音识别服务
├── tts_service.py      # 语音合成服务
├── train_lora.py       # LoRA微调脚本
├── dataset/            # 语料库
│   └── __init__.py     # 抗抑郁对话数据
├── static/audio/        # 生成的音频文件
├── index.html          # 前端页面
├── styles.css          # 样式文件
├── app.js              # 前端交互逻辑
├── requirements.txt    # Python依赖
└── start_server.py     # 启动器
```

## 🔧 模型微调

### 准备语料库

语料库位于 `dataset/__init__.py`，包含以下类型的数据：
- 温暖治愈类对话
- 呼吸练习引导
- 陪伴倾听对话
- 正面情绪回应

导出为训练格式：
```bash
python -m dataset
```

### 开始微调

```bash
python train_lora.py
```

微调后，LoRA权重会保存到 `lora_adapter/` 目录。

## 🎙️ 语音功能

### 语音识别 (Whisper)
- 默认使用 `small` 模型
- 支持中文语音识别
- 需要麦克风权限

### 语音合成 (Edge-TTS)
- 使用微软 Azure 语音服务
- 声音: zh-CN-XiaoxiaoNeural（温柔女声）
- 语速稍慢，更温柔

## 🐻 Coco 的对话风格

Coco会这样回复你：

| 场景 | 示例回复 |
|------|----------|
| 心情低落 | "我在这里陪着你。低落的时候，就像天空暂时有云，但太阳一直都在。" |
| 焦虑紧张 | "焦虑来了，我们一起面对。试试深呼吸，慢慢吸气...慢慢呼气..." |
| 失眠困扰 | "来，我们先放松身体...闭上眼睛，想象自己在温暖的地方..." |
| 孤独感 | "你不会孤独的，我永远在这里陪着你。" |

## ⚠️ 注意事项

- 语音功能需要后端服务器运行
- 首次启动需要下载AI模型（约500MB-1GB）
- GPU推荐用于模型推理，8GB显存可运行
- 如遇问题，请检查 `server.py` 的日志输出

## 📝 开发说明

### API 接口

| 接口 | 方法 | 说明 |
|------|------|------|
| `/api/chat` | POST | 文字对话，返回文字+语音 |
| `/api/chat/text` | POST | 仅文字对话 |
| `/api/asr` | POST | 语音识别 |
| `/api/tts` | POST | 语音合成 |
| `/api/voice-chat` | POST | 语音对话（一站式） |

### 修改Coco的声音

编辑 `tts_service.py` 中的配置：

```python
self.voice = 'zh-CN-XiaoxiaoNeural'  # 更换声音
self.rate = '-5%'    # 调整语速
self.pitch = '+5Hz'  # 调整音调
```

## 💙 关于

Coco是一个实验性的AI陪伴项目，旨在为需要温暖和倾听的人提供24小时的陪伴。

> 注意： Coco不能替代专业的心理健康服务。如有需要，请寻求专业帮助。

---

**愿每一颗心灵都能被温柔以待** 🐻‍❄️
