"""
LoRA 模型测试脚本
加载微调后的 Qwen2.5-1.5B-Instruct 模型进行对话测试
用法: python test_lora_model.py
"""

import os
import sys
from pathlib import Path
import time
import traceback

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from transformers import BitsAndBytesConfig
import warnings
warnings.filterwarnings('ignore')

# 预热模式（减少首次生成延迟）
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# ============ 配置 ============
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = PROJECT_ROOT / "models" / "Qwen2.5-1.5B-Instruct"  # 基础模型
LORA_PATH = PROJECT_ROOT / "lora_adapter"  # LoRA 适配器

# 生成参数（降低 max_new_tokens 加快首次响应）
MAX_NEW_TOKENS = 80  # 测试时先短一点，避免首次响应等待太久
TEMPERATURE = 0.45
TOP_P = 0.9
TOP_K = 50
REPETITION_PENALTY = 1.1


def safe_print(*args, **kwargs):
    """Print safely on Windows GBK consoles that cannot encode emoji."""
    text = " ".join(str(arg) for arg in args)
    try:
        print(text, **kwargs)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        text = text.encode(encoding, errors="replace").decode(encoding, errors="replace")
        print(text, **kwargs)


def load_model():
    """加载基础模型和LoRA适配器"""
    safe_print("[LOAD] 加载模型和LoRA适配器...")
    
    # 检查模型路径
    if not MODEL_NAME.exists():
        raise FileNotFoundError(f"未找到模型目录: {MODEL_NAME}")
    if not LORA_PATH.exists():
        raise FileNotFoundError(f"未找到LoRA适配器: {LORA_PATH}")
    
    # 加载tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        str(MODEL_NAME), 
        trust_remote_code=True
    )
    tokenizer.pad_token = tokenizer.eos_token
    
    # 4bit 量化配置
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    
    # 加载基础模型
    safe_print(f"   加载基础模型: {MODEL_NAME}")
    base_model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_NAME),
        quantization_config=quant_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16
    )
    
    # 加载LoRA适配器
    safe_print(f"   加载LoRA适配器: {LORA_PATH}")
    model = PeftModel.from_pretrained(base_model, str(LORA_PATH))
    model.eval()
    
    safe_print("[OK] 模型加载完成！\n")
    
    # 预热生成（大幅加快首次生成速度）
    safe_print("[WARMUP] 预热模型...")
    warmup_text = "<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n"
    warmup_inputs = tokenizer(warmup_text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        _ = model.generate(
            **warmup_inputs,
            max_new_tokens=10,
            pad_token_id=tokenizer.pad_token_id,
        )
    safe_print("[OK] 预热完成！\n")
    
    return model, tokenizer


def chat(model, tokenizer, prompt, system_prompt=None):
    """生成对话回复"""
    
    # 构建消息
    messages = []
    
    # 系统提示词
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    
    # 用户输入
    messages.append({"role": "user", "content": prompt})
    
    # 构建ChatML格式
    text = ""
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "system":
            text += f"<|im_start|>system\n{content}<|im_end|>\n"
        elif role == "user":
            text += f"<|im_start|>user\n{content}<|im_end|>\n"
        elif role == "assistant":
            text += f"<|im_start|>assistant\n{content}<|im_end|>\n"
    text += "<|im_start|>assistant\n"
    
    # Tokenize
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    
    # 生成
    start_time = time.time()
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            top_k=TOP_K,
            repetition_penalty=REPETITION_PENALTY,
            do_sample=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    gen_time = time.time() - start_time
    tokens_generated = outputs.shape[1] - inputs["input_ids"].shape[1]
    speed = tokens_generated / gen_time if gen_time > 0 else 0
    safe_print(f" [{tokens_generated} tokens, {gen_time:.2f}s, {speed:.1f} tok/s]", end="")
    
    # 解码输出
    full_response = tokenizer.decode(outputs[0], skip_special_tokens=False)
    
    # 提取助手回复
    assistant_response = full_response.split("<|im_start|>assistant\n")[-1]
    assistant_response = assistant_response.replace("<|im_end|>", "").strip()
    
    return assistant_response


def main():
    safe_print("""
    ==============================================
        Coco LoRA 模型测试
        模型: Qwen2.5-1.5B-Instruct + LoRA
    ==============================================
    """)
    
    # 检查GPU
    if not torch.cuda.is_available():
        safe_print("[ERROR] 需要GPU才能运行！")
        return
    
    safe_print(f"GPU: {torch.cuda.get_device_name(0)}")
    safe_print(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # 加载模型
    model, tokenizer = load_model()
    
    # 默认系统提示词：尽量和训练数据保持一致。
    try:
        from dataset import SYSTEM_PROMPT
        default_system = SYSTEM_PROMPT
    except Exception:
        default_system = (
            "你是Coco，一只温柔、可爱、稳定的北极熊陪伴者。"
            "你提供情绪陪伴和现实支持建议，不诊断、不开药、不保证治愈。"
            "先接住情绪，再给一个很小、可执行的下一步。"
        )
    
    safe_print("=" * 50)
    safe_print("开始对话（输入 'quit' 或 'exit' 退出）")
    safe_print("=" * 50)
    
    while True:
        try:
            user_input = input("\n你: ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q', '退出']:
                safe_print("\n再见！")
                break
            
            if not user_input:
                continue
            
            safe_print("\nCoco: ", end="", flush=True)
            response = chat(model, tokenizer, user_input, default_system)
            safe_print(response)
            
        except KeyboardInterrupt:
            safe_print("\n\n再见！")
            break
        except Exception as e:
            safe_print(f"\n[ERROR] {type(e).__name__}: {repr(e)}")
            traceback.print_exc()
        
        # 显示生成耗时（调试用）
        # print(f"   [耗时: {time.time() - start_time:.2f}秒]")


if __name__ == "__main__":
    main()
