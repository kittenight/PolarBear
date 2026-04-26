# Coco 北极熊陪伴应用

Coco 是一个本地运行的北极熊情绪陪伴项目。当前版本使用 Flask 同时提供前端页面和后端 API：只需要启动一个后端服务，浏览器访问 `http://localhost:5000` 就能打开页面。

> Coco 只能提供陪伴、自助调节和现实支持建议，不能替代医生、心理咨询师或紧急救助。

## 当前能力

- 文字聊天：Qwen2.5-1.5B-Instruct + Coco 系统提示词。
- 安全拦截：自伤、自杀、吃药、流血、家暴、人身威胁等内容优先安全回应。
- 动作视频：抱抱、亲亲、摸摸、跳舞、吃汉堡等触发本地短视频。
- 语音输入：通过 Whisper 做 ASR。
- 语音回复：通过 edge-tts 生成语音；网络不可用时前端可使用浏览器语音兜底。
- LoRA 脚本：保留训练和测试脚本，但当前上线路径默认使用基础模型 + 提示词。

## 目录结构

```text
PolarBear/
├── backend/                  # Flask、LLM、ASR、TTS 服务
│   ├── server.py             # 后端入口，同时托管 frontend 页面
│   ├── chat_service.py       # Coco 对话、安全、动作规则
│   ├── whisper_service.py    # 语音识别
│   ├── tts_service.py        # 语音合成
│   └── static/audio/         # 运行时生成的音频
├── frontend/                 # 前端页面和静态资源
│   ├── index.html
│   ├── app.js
│   ├── styles.css
│   ├── assets/
│   └── video/
├── scripts/                  # 训练、测试、检查脚本
├── logs/                     # 运行日志
├── dataset/                  # 微调数据
├── models/                   # 本地模型，不提交 Git
├── lora_adapter/             # LoRA 输出，不提交 Git
├── docs/idea.txt             # 早期构思记录
├── requirements.txt
└── start_server.py           # 根目录启动入口
```

## 启动

在项目根目录运行：

```powershell
conda activate cocoenv
python start_server.py
```

启动后访问：

```text
应用页面：http://localhost:5000
健康检查：http://localhost:5000/api/health
```

手机和电脑在同一个 Wi-Fi 时，可以访问：

```text
http://你的电脑IP:5000
```

例如：

```text
http://192.168.1.3:5000
```

## API

| 路径 | 方法 | 说明 |
| --- | --- | --- |
| `/` | GET | 返回前端页面 |
| `/api/health` | GET | 健康检查 |
| `/api/chat` | POST | 文字聊天，返回文字、语音地址、动作信息 |
| `/api/chat/text` | POST | 仅文字聊天 |
| `/api/asr` | POST | 语音识别 |
| `/api/tts` | POST | 语音合成 |
| `/api/voice-chat` | POST | 语音输入到语音回复 |
| `/api/media-actions` | GET | 查看动作视频映射 |
| `/video/<filename>` | GET | 返回动作视频 |
| `/audio/<filename>` | GET | 返回生成音频 |

## 日志

项目日志统一放在：

```text
logs/coco.log
```

日志采用滚动文件策略：

- 单个日志文件最大约 5 MB
- 最多保留 5 个历史文件
- 控制台和文件使用同一套格式

日志格式：

```text
时间 | 级别 | 进程ID | 模块名 | 内容
```

运行时生成的日志文件不会提交到 Git，`logs/.gitkeep` 仅用于保留目录。

## 训练与测试

训练脚本现在集中在 `scripts/`：

```powershell
python scripts\train_lora.py
python scripts\test_lora_model.py
python scripts\test_model.py
python scripts\check_train_env.py
python scripts\check_model_files.py
```

训练数据在：

```text
dataset/coco_chatml.jsonl
```

如果要重新生成数据集，请根据 `dataset/__init__.py` 的导出逻辑运行。

## 依赖说明

不要直接从 `requirements.txt` 重装 PyTorch。当前 `requirements.txt` 已经避免固定安装 torch，防止覆盖你现有可用的 CUDA 版本。

推荐环境：

- Python 3.11
- conda 环境：`cocoenv`
- GPU：RTX 4060 或同等级显卡
- 本地模型：`models/Qwen2.5-1.5B-Instruct`

## 常见问题

如果 `edge-tts` 无法生成语音，通常是网络无法访问微软语音服务。聊天和动作视频不受影响，前端可以使用浏览器语音兜底。

如果页面可以打开但聊天失败，先检查：

```text
http://localhost:5000/api/health
```

如果模型加载很慢，第一次启动等待几分钟是正常的。
