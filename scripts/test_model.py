"""
简单的问答测试脚本
使用 Qwen2.5-1.5B-Instruct 模型
"""

import sys
import io

# Windows 终端编码修复
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# 模型路径（改成 1.5B）
MODEL_PATH = PROJECT_ROOT / "models" / "Qwen2.5-1.5B-Instruct"

# 系统提示
SYSTEM_PROMPT = "你是一只温暖可爱的北极熊Coco，性格温柔善良，善于倾听和安慰别人。"

# 生成参数
MAX_NEW_TOKENS = 256
TEMPERATURE = 0.7
TOP_P = 0.9


def chat(model, tokenizer, user_input: str, history: list = None) -> tuple:
    """单轮对话"""
    if history is None:
        history = []
    
    # 构建消息
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history)
    messages.append({"role": "user", "content": user_input})
    
    # 转成文本
    text = tokenizer.apply_chat_template(
        messages, 
        tokenize=False, 
        add_generation_prompt=True
    )
    
    # 编码
    inputs = tokenizer([text], return_tensors="pt").to(model.device)
    
    # 生成
    outputs = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=TEMPERATURE,
        do_sample=True,
        top_p=TOP_P,
        repetition_penalty=1.1,
    )
    
    # 解码
    response = tokenizer.decode(
        outputs[0][inputs.input_ids.shape[1]:], 
        skip_special_tokens=True
    )
    
    return response.strip()


def main():
    print("""
╔══════════════════════════════════════════════╗
║       🐻 简单的 Coco 问答测试                  ║
║       模型: Qwen2.5-1.5B-Instruct            ║
║       输入 'quit' 退出                        ║
╚══════════════════════════════════════════════╝
    """)
    
    # 检查GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"使用设备: {device}")
    
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # 加载模型
    print("\n🔄 加载模型中...")
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_PATH), trust_remote_code=True)
    
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_PATH),
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True,
    )
    
    print("✅ 模型加载完成！\n")
    
    # 测试问题
    test_questions = [
        "你好，你叫什么名字？",
        "我今天心情不好，怎么办？",
        "给我讲个故事吧！"
    ]
    
    print("=" * 50)
    print("📋 快速测试")
    print("=" * 50)
    
    for i, q in enumerate(test_questions, 1):
        print(f"\n[问题 {i}] {q}")
        print("Coco: ", end="", flush=True)
        response = chat(model, tokenizer, q)
        print(response)
    
    # 手动问答
    print("\n" + "=" * 50)
    print("💬 开始聊天（输入 'quit' 退出）")
    print("=" * 50)
    
    history = []
    
    while True:
        try:
            user_input = input("\n你: ").strip()
            
            if user_input.lower() in ['quit', 'exit', '退出', 'q']:
                print("\n👋 再见！")
                break
            
            if not user_input:
                continue
            
            response = chat(model, tokenizer, user_input, history)
            print(f"Coco: {response}")
            
            # 更新历史
            history.append({"role": "user", "content": user_input})
            history.append({"role": "assistant", "content": response})
            
            # 保持历史简洁
            if len(history) > 10:
                history = history[-6:]
                
        except KeyboardInterrupt:
            print("\n\n👋 再见！")
            break
        except Exception as e:
            print(f"❌ 错误: {e}")


if __name__ == "__main__":
    main()
