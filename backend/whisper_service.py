"""
Whisper 语音识别服务
将用户的语音转换为文字
"""

import whisper
import torch
import logging
import warnings
warnings.filterwarnings('ignore')

logger = logging.getLogger("coco.asr")

class WhisperService:
    def __init__(self, model_name='small', lazy=True):
        """
        初始化Whisper模型
        model_name: 'tiny', 'base', 'small', 'medium', 'large'
        - tiny/base: 速度快，英文为主
        - small: 中等速度，中英文效果较好 (~500MB)
        - medium/large: 效果好，显存要求高
        """
        self.model_name = model_name
        self.lazy = lazy
        self.model = None
        if not self.lazy:
            self._load_model()
    
    def _load_model(self):
        """加载Whisper模型"""
        if self.model is not None:
            return

        logger.info("loading whisper model=%s", self.model_name)
        
        # 选择设备
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("whisper device=%s", device)
        
        try:
            self.model = whisper.load_model(self.model_name, device=device)
            logger.info("whisper model ready")
        except Exception as e:
            logger.warning("whisper load failed error=%s", e)
            logger.warning("asr will use fallback text")
            self.model = None
    
    def transcribe(self, audio_path, language='zh'):
        """
        将音频文件转换为文字
        
        Args:
            audio_path: 音频文件路径
            language: 语言，'zh' 中文, 'en' 英文
        
        Returns:
            str: 识别出的文字
        """
        if self.model is None:
            self._load_model()

        if self.model is None:
            return "[语音识别服务暂不可用]"
        
        try:
            # 设置中文优先
            options = {
                "language": language if language == 'zh' else None,
                "task": "transcribe"
            }
            
            # 如果模型不支持的语言，使用默认检测
            if language != 'zh':
                del options["language"]
            
            result = self.model.transcribe(audio_path, **options)
            return result["text"].strip()
        
        except Exception as e:
            logger.warning("transcription failed error=%s", e)
            return "[抱歉，我没有听清楚，能再说一遍吗？]"
    
    def is_ready(self):
        """检查服务是否就绪"""
        return self.model is not None or self.lazy


# 简单的音频处理工具
def convert_audio_to_wav(input_path, output_path=None):
    """
    转换音频格式为WAV（Whisper效果更好）
    可选功能，需要 ffmpeg 支持
    """
    import subprocess
    import os
    
    if output_path is None:
        output_path = input_path.rsplit('.', 1)[0] + '.wav'
    
    try:
        subprocess.run([
            'ffmpeg', '-i', input_path,
            '-ar', '16000',  # 16kHz采样率
            '-ac', '1',       # 单声道
            '-c:a', 'pcm_s16le',
            output_path,
            '-y'
        ], check=True, capture_output=True)
        return output_path
    except subprocess.CalledProcessError:
        return input_path  # 转换失败返回原文件
