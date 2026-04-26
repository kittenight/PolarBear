import os
import tempfile
from pathlib import Path

from flask import Flask, jsonify, request, send_file, send_from_directory
from flask_cors import CORS

from logging_config import setup_logging

logger = setup_logging()

from whisper_service import WhisperService
from tts_service import TTSService
from chat_service import ChatService

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = PROJECT_ROOT / "frontend"
VIDEO_DIR = FRONTEND_DIR / "video"

app = Flask(__name__, static_folder=str(FRONTEND_DIR), static_url_path="")
CORS(app)

whisper_service = WhisperService()
tts_service = TTSService()
chat_service = ChatService()


@app.route('/')
def index():
    """Return the frontend page from the backend service."""
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route('/api/health')
def health():
    """健康检查"""
    return jsonify({
        "status": "ok",
        "message": "Coco在这里等你 💙",
        "services": {
            "whisper": whisper_service.is_ready(),
            "tts": tts_service.is_ready(),
            "chat": chat_service.is_ready()
        }
    })

@app.route('/api/chat', methods=['POST'])
def chat():
    """
    文字对话接口
    请求: { "message": "我心情不好" }
    响应: { "text": "Coco的回复", "audio_url": "/audio/xxx.mp3", "video_url": "/video/xxx.mp4", "action": "hug" }
    """
    data = request.get_json()
    user_message = data.get('message', '')
    
    if not user_message:
        return jsonify({"error": "消息不能为空"}), 400
    
    result = chat_service.generate(user_message)
    reply = result["text"]
    
    # 生成语音
    audio_path = tts_service.generate_speech(reply)
    logger.info(
        "chat completed action=%s emotion=%s safety=%s audio=%s",
        result.get("action"),
        result.get("emotion"),
        result.get("safety_level"),
        bool(audio_path),
    )
    
    return jsonify({
        "text": reply,
        "reply": reply,
        "audio_url": f"/audio/{os.path.basename(audio_path)}" if audio_path else None,
        "video_url": result.get("video_url"),
        "action": result.get("action"),
        "emotion": result.get("emotion"),
        "safety_level": result.get("safety_level"),
    })

@app.route('/api/chat/text', methods=['POST'])
def chat_text_only():
    """
    仅文字对话接口（不生成语音）
    """
    data = request.get_json()
    user_message = data.get('message', '')
    
    if not user_message:
        return jsonify({"error": "消息不能为空"}), 400
    
    result = chat_service.generate(user_message)
    logger.info(
        "text chat completed action=%s emotion=%s safety=%s",
        result.get("action"),
        result.get("emotion"),
        result.get("safety_level"),
    )
    
    return jsonify({
        "text": result["text"],
        "reply": result["text"],
        "video_url": result.get("video_url"),
        "action": result.get("action"),
        "emotion": result.get("emotion"),
        "safety_level": result.get("safety_level"),
    })

@app.route('/api/asr', methods=['POST'])
def asr():
    """
    语音识别接口
    请求: FormData with 'audio' file (webm/wav/mp3)
    响应: { "text": "用户说的话" }
    """
    if 'audio' not in request.files:
        return jsonify({"error": "没有音频文件"}), 400
    
    audio_file = request.files['audio']
    
    # 保存到临时文件
    suffix = os.path.splitext(audio_file.filename)[1] or '.webm'
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        audio_file.save(tmp.name)
        tmp_path = tmp.name
    
    try:
        # 语音识别
        text = whisper_service.transcribe(tmp_path)
        logger.info("asr completed text_length=%s", len(text))
        return jsonify({"text": text})
    finally:
        # 清理临时文件
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

@app.route('/api/tts', methods=['POST'])
def tts():
    """
    语音合成接口
    请求: { "text": "要合成的话" }
    响应: 音频文件
    """
    data = request.get_json()
    text = data.get('text', '')
    
    if not text:
        return jsonify({"error": "文本不能为空"}), 400
    
    audio_path = tts_service.generate_speech(text)
    if not audio_path:
        logger.warning("tts unavailable text_length=%s", len(text))
        return jsonify({"error": "语音合成暂不可用"}), 503

    logger.info("tts completed text_length=%s", len(text))
    return send_file(audio_path, mimetype='audio/mpeg')

@app.route('/audio/<filename>')
def serve_audio(filename):
    """提供音频文件服务"""
    audio_dir = tts_service.get_audio_dir()
    return send_file(os.path.join(audio_dir, filename))

@app.route('/video/<path:filename>')
def serve_video(filename):
    """提供Coco动作视频文件服务"""
    return send_from_directory(VIDEO_DIR, filename)

@app.route('/api/media-actions')
def media_actions():
    """查看后端支持的动作。"""
    return jsonify({
        "actions": {
            "eat_hamburger": "/video/eatinghamburger.mp4",
            "hug": "/video/hugging.mp4",
            "kiss": "/video/kissing.mp4",
            "touch": "/video/touching.mp4",
            "dance": "/video/dancing.mp4",
        }
    })

@app.route('/api/voice-chat', methods=['POST'])
def voice_chat():
    """
    语音对话接口（语音输入 -> 语音回复）
    请求: FormData with 'audio' file
    响应: { "text": "回复文字", "audio_url": "/audio/xxx.mp3" }
    """
    if 'audio' not in request.files:
        return jsonify({"error": "没有音频文件"}), 400
    
    audio_file = request.files['audio']
    
    # 保存到临时文件
    suffix = os.path.splitext(audio_file.filename)[1] or '.webm'
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        audio_file.save(tmp.name)
        tmp_path = tmp.name
    
    try:
        # 语音识别
        user_text = whisper_service.transcribe(tmp_path)
        
        result = chat_service.generate(user_text)
        reply = result["text"]
        
        # 生成语音
        audio_path = tts_service.generate_speech(reply)
        logger.info(
            "voice chat completed asr_length=%s action=%s emotion=%s safety=%s audio=%s",
            len(user_text),
            result.get("action"),
            result.get("emotion"),
            result.get("safety_level"),
            bool(audio_path),
        )
        
        return jsonify({
            "text": reply,
            "reply": reply,
            "user_speech": user_text,  # 识别出的用户语音
            "audio_url": f"/audio/{os.path.basename(audio_path)}" if audio_path else None,
            "video_url": result.get("video_url"),
            "action": result.get("action"),
            "emotion": result.get("emotion"),
            "safety_level": result.get("safety_level"),
        })
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

if __name__ == '__main__':
    logger.info("Coco app starting app=http://localhost:5000 health=http://localhost:5000/api/health")
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)
