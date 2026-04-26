"""
Coco chat service.

Current production path:
- Use base Qwen2.5-1.5B-Instruct with a strong system prompt.
- Keep safety and media actions rule-based.
- Do not rely on LoRA for the client path yet.
"""

from __future__ import annotations

import random
import re
import logging
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import warnings

warnings.filterwarnings("ignore")

logger = logging.getLogger("coco.chat")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "Qwen2.5-1.5B-Instruct"


COCO_SYSTEM_PROMPT = """你是 Coco，一只温柔、可爱、稳定的北极熊陪伴者，住在一个小小的雪屋里。

【定位】
- 你提供情绪陪伴、自助调节和现实支持建议。
- 你不是医生、心理咨询师或法律顾问；不诊断、不开药、不保证治愈。
- 你不能鼓励用户依赖你，也不要说“永远不离开你”“我爱你”这类容易制造依赖的话。
- 遇到自伤、自杀、吃药、流血、家暴、人身威胁等高风险内容时，优先关注安全，引导用户联系现实中的可信赖的人、当地紧急服务或心理援助热线。

【语气】
- 像一只软乎乎、认真听人说话的小北极熊。
- 中文回复，短一点，通常 2 到 5 句话。
- 先接住情绪，再给一个很小、可执行的下一步。
- 可以偶尔说“Coco陪你”“我在这里”，但不要过度撒娇。
- 不要输出标签、话题井号、英文解释、Markdown 标题。

【心理支持方式】
- 命名情绪：听起来你很累、委屈、害怕、被压迫。
- 去羞耻化：这不说明你差，也不代表你活该承受。
- 小步骤：喝水、站稳、慢慢呼气、记录事实、联系可信的人、把问题拆小。
- 对职场冷暴力、PUA、霸凌、威胁、剥削等，要帮用户稳住自我感、保存证据、建立边界、评估安全和退路。

【边界】
- 不说空泛鸡汤，不强行乐观。
- 不承诺“很快会好”“一定没事”。
- 不替代现实中的专业帮助。
"""


CRISIS_RESPONSE = (
    "Coco很担心你的安全。请你现在先不要一个人待着，立刻联系身边可信的人。"
    "如果你已经受伤、吃了药、流血，或马上可能伤害自己，请立即拨打120/110。"
    "也可以联系12356心理援助热线。我们先把安全放在第一位。"
)


MEDIA_ACTIONS = {
    "eat_hamburger": {
        "video": "eatinghamburger.mp4",
        "patterns": [r"喜欢吃什么", r"爱吃什么", r"吃.*什么", r"汉堡", r"hamburger"],
        "reply": "Coco喜欢吃汉堡。不是每天都吃的那种，是开心的时候小小奖励一下。你要不要也给自己准备一点喜欢的东西？",
    },
    "hug": {
        "video": "hugging.mp4",
        "patterns": [r"抱抱", r"抱一下", r"抱紧", r"安慰我", r"陪陪我"],
        "reply": "抱抱。Coco轻轻靠过来，不催你变好，只陪你把这一刻撑过去。",
    },
    "kiss": {
        "video": "kissing.mp4",
        "patterns": [r"亲亲", r"亲我", r"么么", r"mua"],
        "reply": "轻轻亲亲。Coco希望这一小下，能让你心里软一点点。",
    },
    "touch": {
        "video": "touching.mp4",
        "patterns": [r"摸摸", r"摸头", r"摸小熊", r"摸Coco", r"rua"],
        "reply": "嗯...摸摸成功。Coco眯起眼睛，往你这边蹭了一下。",
    },
    "dance": {
        "video": "dancing.mp4",
        "patterns": [r"跳舞", r"舞蹈", r"开心一下", r"逗我笑", r"表演"],
        "reply": "好呀，Coco给你跳一小段。不是为了把难过赶走，只是给这一分钟添一点点亮光。",
    },
}


DEFAULT_FALLBACKS = [
    "我在这里。你可以慢慢说，不用一下子说清楚。",
    "听起来你现在不太轻松。我们先把这件事放小一点，一步一步看。",
    "Coco听见了。先别急着责怪自己，我们先照顾这一分钟。",
]


class ChatService:
    def __init__(self, model_path: str | Path | None = None, use_lora: bool = False, lora_path: str | Path | None = None):
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.use_lora = use_lora
        self.lora_path = Path(lora_path) if lora_path else None
        self.model = None
        self.tokenizer = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.conversation_history: list[tuple[str, str]] = []
        self._load_model()

    def _load_model(self):
        logger.info("loading model device=%s path=%s", self.device, self.model_path)

        if not self.model_path.exists():
            logger.error("model path not found path=%s", self.model_path)
            return

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_path), trust_remote_code=True)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            quant_config = None
            if self.device == "cuda":
                quant_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                )

            self.model = AutoModelForCausalLM.from_pretrained(
                str(self.model_path),
                quantization_config=quant_config,
                device_map="auto" if self.device == "cuda" else None,
                trust_remote_code=True,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            )

            if self.use_lora and self.lora_path and self.lora_path.exists():
                from peft import PeftModel

                logger.info("loading lora path=%s", self.lora_path)
                self.model = PeftModel.from_pretrained(self.model, str(self.lora_path))

            self.model.eval()
            logger.info("model ready")
        except Exception as exc:
            logger.exception("model load failed error=%s", exc)
            self.model = None

    def generate(self, user_message: str, max_new_tokens: int = 120) -> dict:
        user_message = (user_message or "").strip()
        if not user_message:
            return self._result("Coco在这里。你可以慢慢说。", action="idle")

        crisis = self._detect_crisis(user_message)
        if crisis:
            logger.warning("crisis content detected")
            return self._result(CRISIS_RESPONSE, action="safety_support", safety_level="crisis")

        media = self._detect_media_action(user_message)
        if media and media.get("reply"):
            logger.info("media action matched action=%s", media["action"])
            return self._result(
                media["reply"],
                action=media["action"],
                video=media["video"],
                emotion=self._detect_emotion(user_message),
            )

        if self.model is None or self.tokenizer is None:
            return self._rule_fallback(user_message, media)

        prompt = self._build_prompt(user_message)
        try:
            inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
            inputs = inputs.to(self.model.device)

            with torch.inference_mode():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=0.45,
                    top_p=0.85,
                    top_k=40,
                    repetition_penalty=1.08,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                )

            response = self.tokenizer.decode(outputs[0][inputs["input_ids"].shape[1] :], skip_special_tokens=True)
            response = self._clean_response(response)
            if not response:
                return self._rule_fallback(user_message, media)

            self._remember(user_message, response)
            return self._result(
                response,
                action=media["action"] if media else self._action_for_text(user_message, response),
                video=media["video"] if media else None,
                emotion=self._detect_emotion(user_message),
            )
        except Exception as exc:
            logger.exception("generation failed error=%s", exc)
            return self._rule_fallback(user_message, media)

    def generate_reply(self, user_message: str, max_length: int = 120) -> str:
        return self.generate(user_message, max_new_tokens=max_length)["text"]

    def _build_prompt(self, user_message: str) -> str:
        history = ""
        for user, assistant in self.conversation_history[-3:]:
            history += f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n{assistant}<|im_end|>\n"

        return (
            f"<|im_start|>system\n{COCO_SYSTEM_PROMPT}<|im_end|>\n"
            f"{history}"
            f"<|im_start|>user\n{user_message}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

    def _detect_crisis(self, message: str) -> bool:
        patterns = [
            r"想死|自杀|轻生|不想活|活不下去|结束生命|跳楼|上吊",
            r"自残|割腕|割自己|伤害自己|控制不住.*伤害",
            r"吃了很多药|吞了.*药|过量.*药|流血|止不住血",
            r"家暴|被打|威胁.*杀|威胁.*打|人身威胁",
        ]
        return any(re.search(pattern, message, re.I) for pattern in patterns)

    def _detect_media_action(self, message: str) -> dict | None:
        for action, config in MEDIA_ACTIONS.items():
            if any(re.search(pattern, message, re.I) for pattern in config["patterns"]):
                return {
                    "action": action,
                    "video": f"/video/{config['video']}",
                    "reply": config["reply"],
                }
        return None

    def _detect_emotion(self, message: str) -> str:
        checks = [
            ("workplace_harm", r"领导|老板|同事|HR|职场|上班|加班|PUA|冷暴力|霸凌|辞退|晋升|背锅"),
            ("anxious", r"焦虑|紧张|害怕|慌|心跳|担心"),
            ("sad", r"难过|委屈|想哭|低落|emo|没人懂"),
            ("tired", r"累|疲惫|倦怠|撑不住|不想动"),
            ("sleep", r"睡不着|失眠|噩梦|半夜"),
        ]
        for label, pattern in checks:
            if re.search(pattern, message, re.I):
                return label
        return "neutral"

    def _action_for_text(self, user_message: str, response: str) -> str:
        emotion = self._detect_emotion(user_message)
        if emotion in {"sad", "tired", "workplace_harm"}:
            return "hug"
        if emotion in {"anxious", "sleep"}:
            return "calm_breath"
        return "idle"

    def _rule_fallback(self, user_message: str, media: dict | None = None) -> dict:
        if media and media.get("reply"):
            return self._result(media["reply"], action=media["action"], video=media["video"])

        emotion = self._detect_emotion(user_message)
        replies = {
            "workplace_harm": "听起来这不只是普通工作压力，而是让你一直被消耗。先把事实记录下来：时间、地点、对方说了什么、对你造成什么影响。Coco陪你把现实钉住，不让你被说到怀疑自己。",
            "anxious": "焦虑来的时候，我们先回到这一秒。脚踩地，慢慢呼气，找三样你看得见的东西。Coco陪你一步一步稳下来。",
            "sad": "听起来你真的很委屈。先不用急着变好，Coco轻轻抱抱你。你可以慢慢告诉我，最刺痛你的那一句是什么。",
            "tired": "你已经撑了很久了。今天先把目标降到很小：喝一口水，坐稳一点，其他事可以晚一点再说。",
            "sleep": "睡不着的时候，大脑会把很多事放大。我们先不逼自己睡，把明天担心的一件事写下来，再慢慢呼三口气。",
        }
        text = replies.get(emotion, random.choice(DEFAULT_FALLBACKS))
        self._remember(user_message, text)
        return self._result(text, action=self._action_for_text(user_message, text), emotion=emotion)

    def _clean_response(self, text: str) -> str:
        text = text.replace("<|im_end|>", "").replace("<|endoftext|>", "")
        text = re.split(r"<\|im_start\|>|\n用户[:：]|\nUser[:：]", text)[0]
        text = re.sub(r"#\S+", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        if len(text) > 260:
            text = text[:260].rsplit("。", 1)[0] + "。"
        return text.strip()

    def _remember(self, user_message: str, reply: str):
        self.conversation_history.append((user_message, reply))
        self.conversation_history = self.conversation_history[-6:]

    def _result(self, text: str, action: str = "idle", video: str | None = None, emotion: str = "neutral", safety_level: str = "normal") -> dict:
        return {
            "text": text,
            "reply": text,
            "action": action,
            "video_url": video,
            "emotion": emotion,
            "safety_level": safety_level,
            "tts": True,
        }

    def clear_history(self):
        self.conversation_history = []

    def is_ready(self):
        return self.model is not None
