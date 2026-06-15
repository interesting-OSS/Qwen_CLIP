import os
import torch
import clip
from torchvision import transforms
from PIL import Image
from sklearn.metrics import classification_report
from tqdm import tqdm

from qwen_utils import init_qwen_client, qwen_generate_prompt
from model import BLIPCLIPEmotionModel


def evaluate_model(trues, preds, config, save_name="classification_report"):
    print("\n" + "=" * 60)
    print(f"Qwen+CLIP模型评估报告（EmotionROI_6）- {save_name}")
    print("=" * 60)
    report = classification_report(
        trues, preds,
        target_names=config.emotion_classes,
        digits=4
    )
    print(report)

    report_path = os.path.join(config.result_dir, f"{save_name}.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\n{save_name}已保存至：{report_path}")


def predict_single_img(img_path, config):
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"测试图像不存在：{img_path}")

    print(f"\n步骤1：调用千问API生成Prompt（无情感关键词）")
    qwen_client = init_qwen_client(config)
    cls_dir = os.path.basename(os.path.dirname(img_path))
    label_idx = config.class_to_idx.get(cls_dir, 0)
    prompt = qwen_generate_prompt(
        image_path=img_path,
        emotion_label=label_idx,
        qwen_client=qwen_client,
        config=config,
        is_training=False
    )
    print(f"千问生成Prompt：{prompt}")

    print(f"\n步骤2：加载CLIP情感分类模型")
    model = BLIPCLIPEmotionModel(config).to(config.device)
    if not os.path.exists(config.model_save_path):
        raise FileNotFoundError("未找到训练好的模型，请先运行训练模式！")
    model.load_state_dict(torch.load(config.model_save_path))
    if config.lora_enabled:
        model.merge_lora()
    model.eval()

    img_transform = transforms.Compose([
        transforms.Resize((config.clip_img_size, config.clip_img_size), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(config.clip_img_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.48145466, 0.4578275, 0.40821073],
            std=[0.26862954, 0.26130258, 0.27577711]
        )
    ])
    image = Image.open(img_path).convert("RGB")
    image = img_transform(image).unsqueeze(0).to(config.device, dtype=config.dtype)
    text = clip.tokenize(prompt, truncate=True).to(config.device)

    print(f"\n步骤3：模型预测")
    with tqdm(total=1, desc="预测中", unit="步") as pbar:
        with torch.no_grad():
            logits = model(image, text)
            pred_idx = torch.argmax(logits, dim=1).item()
            pred_emotion = config.emotion_classes[pred_idx]
            pred_prob = torch.softmax(logits, dim=1)[0, pred_idx].item() * 100
        pbar.update(1)

    print("\n" + "=" * 50)
    print(f"图像路径：{img_path}")
    print(f"预测情感：{pred_emotion}")
    print(f"置信度：{pred_prob:.2f}%")
    print("=" * 50)
    return pred_emotion, pred_prob
