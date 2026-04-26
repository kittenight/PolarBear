"""
Edge-TTS 语音合成服务
将文字转换为温暖的语音
"""

import edge_tts
import asyncio
import logging
import os
import uuid


logger = logging.getLogger("coco.tts")

class TTSService:
    def __init__(self):
        """初始化TTS服务"""
        self.audio_dir = os.path.join(os.path.dirname(__file__), 'static', 'audio')
        os.makedirs(self.audio_dir, exist_ok=True)
        
        # Coco voice: use a young Mandarin male voice. edge-tts 6.1.6 does not
        # support pitch, so the "cute kid" effect is approximated with voice/rate.
        self.voice = 'zh-CN-YunxiNeural'
        self.rate = '+4%'
        self.volume = '+0%'
        
        self.ready = True
        logger.info("tts service ready voice=%s rate=%s", self.voice, self.rate)
    
    async def _synthesize_async(self, text, output_path):
        """
        异步合成语音
        
        Args:
            text: 要合成的文字
            output_path: 输出文件路径
        """
        communicate = edge_tts.Communicate(
            text,
            voice=self.voice,
            rate=self.rate,
            volume=self.volume,
        )
        await communicate.save(output_path)
    
    def generate_speech(self, text, filename=None):
        """
        同步生成语音文件
        
        Args:
            text: 要合成的文字
            filename: 可选，指定输出文件名
        
        Returns:
            str: 音频文件路径
        """
        if filename is None:
            filename = f"coco_{uuid.uuid4().hex}.mp3"
        
        output_path = os.path.join(self.audio_dir, filename)
        
        # 限制文本长度（过长会导致EdgeTTS不稳定）
        max_chars = 500
        if len(text) > max_chars:
            text = text[:max_chars] + "..."
        
        try:
            asyncio.run(self._synthesize_async(text, output_path))
            logger.info("speech generated file=%s chars=%s", os.path.basename(output_path), len(text))
            return output_path
        except Exception as e:
            logger.warning("speech generation failed error=%s", e)
            return None
    
    def _create_empty_audio(self, path):
        """创建空白音频占位"""
        return None
    
    def get_audio_dir(self):
        """获取音频目录"""
        return self.audio_dir
    
    def is_ready(self):
        """检查服务是否就绪"""
        return self.ready
    
    @staticmethod
    def list_available_voices():
        """
        列出所有可用的中文声音
        运行: asyncio.run(TTSService.list_available_voices())
        """
        voices = edge_tts.list_voices()
        chinese_voices = [v for v in voices if v['Locale'].startswith('zh-')]
        for v in chinese_voices:
            logger.info("%-30s | %-6s | %s", v['ShortName'], v['Gender'], v['FriendlyName'])
        return chinese_voices


# 预设的Coco回复模板（当TTS不可用时的备用）
COCO_BACKUP_RESPONSES = [
    "我在这里，我们一起深呼吸一下。",
    "慢慢来，我会一直陪着你。",
    "你已经很棒了，愿意说出来。",
    "不管怎样，我都相信你。",
]
