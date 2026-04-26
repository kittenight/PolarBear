"""
LoRA微调脚本 - 适配 Qwen2.5-1.5B-Instruct + QLoRA
对Coco进行温暖陪伴对话微调
内存需求：6-8GB（适合16GB内存电脑）
"""

import os
import sys
from pathlib import Path

# Do not force PYTHONUTF8/PYTHONIOENCODING here. Some Windows utilities used by
# CUDA/bitsandbytes emit GBK text; forcing UTF-8 can make background subprocess
# readers fail while the model is loading.

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import BitsAndBytesConfig
from trl import SFTTrainer
import warnings
warnings.filterwarnings('ignore')

# ============ 配置 ============
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_NAME = PROJECT_ROOT / "models" / "Qwen2.5-1.5B-Instruct"  # 本地模型路径（从 ModelScope 下载）
OUTPUT_DIR = PROJECT_ROOT / "lora_adapter"
DATASET_PATH = PROJECT_ROOT / "dataset" / "coco_chatml.jsonl"

# 训练参数（适配 1.5B 模型 + 8GB 显存 + 低内存）
BATCH_SIZE = 2              # 1.5B 模型可以用更大的 batch
GRADIENT_ACCUMULATION = 4  # 梯度累积
EPOCHS = 3
LEARNING_RATE = 2e-4       # 1.5B 模型可以用稍大的学习率
MAX_SEQ_LENGTH = 512       # 降低序列长度，节省内存
WARMUP_RATIO = 0.03

# LoRA 配置（针对 1.5B 模型优化）
LORA_RANK = 8              # 1.5B 模型用较小的 rank 就够了
LORA_ALPHA = 16
LORA_DROPOUT = 0.05


def print_trainable_parameters(model):
    """打印可训练参数"""
    trainable_params = 0
    all_params = 0
    for _, param in model.named_parameters():
        all_params += param.numel()
        if param.requires_grad:
            trainable_params += param.numel()
    print(f"可训练参数: {trainable_params:,} / {all_params:,} ({100*trainable_params/all_params:.2f}%)")


def format_dataset(example):
    """格式化数据集"""
    messages = example["messages"]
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
    return {"text": text}


def main():
    print("""
    ╔══════════════════════════════════════════════╗
    ║       🐻‍❄️ Coco LoRA 微调训练开始             ║
    ║       模型: Qwen2.5-1.5B-Instruct (QLoRA)   ║
    ║       显存需求: ~4-6GB | 内存需求: ~6-8GB    ║
    ╚══════════════════════════════════════════════╝
    """)

    print(f"Python环境: {os.sys.executable}")
    print(f"项目目录: {PROJECT_ROOT}")
    
    # 检查GPU
    if not torch.cuda.is_available():
        print("❌ 需要GPU才能运行训练！")
        return
    
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"显存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    
    # 加载数据集
    print(f"\n📚 加载数据集: {DATASET_PATH}")
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"未找到训练数据: {DATASET_PATH}")
    dataset = load_dataset("json", data_files=str(DATASET_PATH), split="train")
    dataset = dataset.map(format_dataset)
    print(f"   数据量: {len(dataset)} 条")
    
    # 加载tokenizer
    print(f"\n🔄 加载模型: {MODEL_NAME}")
    if not MODEL_NAME.exists():
        raise FileNotFoundError(f"未找到模型目录: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_NAME), trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    
    # 4bit 量化配置
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    
    # 加载模型
    model = AutoModelForCausalLM.from_pretrained(
        str(MODEL_NAME),
        quantization_config=quant_config,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16
    )
    model.config.use_cache = False
    
    # 准备kbit训练
    model = prepare_model_for_kbit_training(model)
    
    # LoRA 配置（针对 1.5B 模型优化）
    lora_config = LoraConfig(
        r=LORA_RANK,
        lora_alpha=LORA_ALPHA,
        target_modules=[
            "q_proj", "v_proj"  # 1.5B 模型主要微调注意力层
        ],
        lora_dropout=LORA_DROPOUT,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    model = get_peft_model(model, lora_config)
    print("\n🔧 LoRA配置:")
    print_trainable_parameters(model)
    
    # 训练参数
    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,
        learning_rate=LEARNING_RATE,
        warmup_ratio=WARMUP_RATIO,
        logging_steps=10,
        save_steps=100,
        save_total_limit=2,
        fp16=True,
        optim="paged_adamw_8bit",
        report_to="none",
        max_grad_norm=0.3,
        load_best_model_at_end=False,
    )
    
    # 训练器
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset,
        tokenizer=tokenizer,
        args=training_args,
        max_seq_length=MAX_SEQ_LENGTH,
        dataset_text_field="text",
    )
    
    # 开始训练
    print(f"\n🚀 开始训练 ({EPOCHS} epochs)...")
    print(f"   有效 batch size: {BATCH_SIZE * GRADIENT_ACCUMULATION}")
    trainer.train()
    
    # 保存
    print(f"\n💾 保存LoRA适配器到: {OUTPUT_DIR}")
    trainer.save_model(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))
    
    print("""
    ╔══════════════════════════════════════════════╗
    ║       ✅ 训练完成！                           ║
    ║                                               ║
    ║  下一步：                                      ║
    ║  1. 更新 chat_service.py 中的 lora_path       ║
    ║  2. 重启服务器加载微调后的模型                 ║
    ╚══════════════════════════════════════════════╝
    """)


if __name__ == "__main__":
    main()
