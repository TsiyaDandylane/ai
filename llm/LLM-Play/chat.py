from transformers import AutoModelForVision2Seq, AutoProcessor
import torch
import os  # 系统自带，不用装

# 轻量模型，无GPU也能跑
model_id = "../model/qwen"

# 加载处理器和模型
processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForVision2Seq.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True
        ).eval()

print("=== Qwen2.5-VL 终端看图对话（输入 exit 退出）===")
print("支持：直接输入问题 + 输入图片路径（无图回车）\n")

while True:
    # 输入问题
    question = input("你: ").strip()
    if question.lower() in ["exit", "quit", "q"]:
        print("结束对话")
        break

    # 输入图片路径（无图直接回车）
    img_path = input("图片路径（无图回车）: ").strip()
    print("思考中...\n")

    # 构造消息
    if img_path and os.path.exists(img_path):
        # ✅ 关键：不用PIL，用 processor 直接加载图片
        messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": question}
                        ]
                    }
                ]
        # 内置加载，完全不依赖PIL
        inputs = processor(
                images=[img_path],  # 直接传路径！
                text=processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True),
                return_tensors="pt"
                ).to("cuda")
    else:
        # 纯文字对话
        messages = [{"role": "user", "content": question}]
        inputs = processor(
                text=processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True),
                return_tensors="pt"
                ).to("cuda")

    # 生成回答
    with torch.no_grad():
        outputs = model.generate(
                **inputs,
                max_new_tokens=1024,
                temperature=0.6,
                do_sample=True
                )

    response = processor.decode(outputs[0], skip_special_tokens=True)
    print(f"模型: {response}\n")
