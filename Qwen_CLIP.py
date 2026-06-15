import os
import csv
import time
import base64
import traceback
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image
import clip
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report
from openai import OpenAI
import matplotlib.pyplot as plt
from tqdm import tqdm


# -------------------------- 1. 全局配置 --------------------------
class Config:
    # 数据与路径
    data_root = "EmotionROI_6"  # 与参考代码一致的根路径
    train_split = os.path.join(data_root, "training_testing_split", "training.txt")  # 训练集划分文件
    test_split = os.path.join(data_root, "training_testing_split", "testing.txt")    # 测试集划分文件
    image_dir = os.path.join(data_root, "images")  
    # prompt_cache_path = "./qwen_prompt_cache.csv"                                    # 图像文件夹路径
    prompt_cache_path = "./qwen_prompt_cache_2.csv"
    model_save_path = "./qwen_clip_emotion_model.pth"
    result_dir = "./qwen_results"
    os.makedirs(result_dir, exist_ok=True)

    # 情感类别
    emotion_classes = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
    num_classes = len(emotion_classes)
    class_to_idx = {cls: idx for idx, cls in enumerate(emotion_classes)}  # 类别到索引映射

    # 千问API核心配置
    dashscope_api_key_env = "DASHSCOPE_API_KEY"
    qwen_base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    qwen_model_name = "qwen3-vl-plus"
    qwen_temperature = 0.1
    qwen_max_tokens = 60
    
    # 其他配置
    clip_img_size = 224
    val_split = 0.05  # 验证集占训练集的比例（5%）
    batch_size = 16
    num_workers = 4
    clip_model_name = 'ViT-L/14'
    hidden_dim = 512
    dropout_rate = 0.1
    lr = 1e-4
    epochs = 50
    patience = 12
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32


# -------------------------- 2. 千问API专用工具函数 --------------------------
def image_to_base64(image_path):
    with open(image_path, "rb") as f:
        base64_data = base64.b64encode(f.read()).decode("utf-8")
    return f"data:image/jpeg;base64,{base64_data}"

def init_qwen_client(config):
    api_key = "sk-2ba9791cf017415787adaf413c53e12f"
    if not api_key:
        raise ValueError(f"请设置环境变量 {config.dashscope_api_key_env} 或直接在代码中替换为API Key")
    
    client = OpenAI(
        api_key=api_key,
        base_url=config.qwen_base_url,
    )
    return client

def qwen_generate_prompt(image_path, emotion_label, qwen_client, config, is_training=True):
    target_emotion = config.emotion_classes[emotion_label]
    if is_training:
        prompt_text = f"已知图像表达{target_emotion}情感，请仅描述与该情感相关的2-3个客观视觉细节，格式为：\"a photo of [具体视觉细节]\"，描述不超过25个单词，不允许包含{target_emotion}等任何情感类别词汇，细节需可验证（如面部特征、肢体动作）。"
    else:
        emotion_options = ", ".join(config.emotion_classes)
        prompt_text = f"请分析图像可能表达的情感（仅从{emotion_options}中选择，但不写入输出），仅描述与该情感相关的2-3个客观视觉细节，格式为：\"a photo of [具体视觉细节]\"，描述不超过25个单词，不允许包含任何情感类别词汇，细节需可验证（如面部特征、肢体动作）。"

    base64_img_url = image_to_base64(image_path)
    completion = qwen_client.chat.completions.create(
        model=config.qwen_model_name,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": base64_img_url}},
                    {"type": "text", "text": prompt_text},
                ],
            },
        ],
        temperature=config.qwen_temperature,
        max_tokens=config.qwen_max_tokens,
    )
    
    output = completion.choices[0].message.content.strip()
    emotion_words = set(config.emotion_classes + [word.lower() for word in config.emotion_classes])
    for word in emotion_words:
        if word in output:
            print(f"⚠️  提示词包含情感词{word}，已自动过滤")
            output = output.replace(word, "").strip()
    return output

def check_qwen_cache(config):
    if not os.path.exists(config.prompt_cache_path):
        return False, "千问Prompt缓存不存在，将自动生成"
    
    try:
        df = pd.read_csv(config.prompt_cache_path)
        required_cols = ["image_path", "emotion_label", "generated_prompt"]
        if not all(col in df.columns for col in required_cols):
            return False, "缓存字段缺失，需重新生成"
        
        df["img_exists"] = df["image_path"].apply(os.path.exists)
        valid_path_ratio = df["img_exists"].sum() / len(df)
        if valid_path_ratio < 0.9:
            return False, f"缓存中仅{valid_path_ratio:.1%}图像路径有效（低于90%），需重新生成"
        
        all_dataset_imgs = set()
        for split_file in [config.train_split, config.test_split]:
            with open(split_file, 'r', encoding='utf-8') as f:
                lines = f.read().splitlines()
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    cls_dir, img_name = os.path.split(line)
                    img_path = os.path.join(config.image_dir, cls_dir, img_name)
                    all_dataset_imgs.add(img_path)
        
        cached_imgs = set(df["image_path"].dropna().tolist())
        missing_imgs = all_dataset_imgs - cached_imgs
        
        if len(missing_imgs) > 0:
            return False, f"缓存不完整，缺失{len(missing_imgs)}张图像的Prompt，将续传生成"
        
        return True, f"缓存完整有效（共{len(cached_imgs)}张图像），直接加载"
    
    except Exception as e:
        return False, f"缓存损坏：{str(e)}，需重新生成"

def pregenerate_qwen_prompts(config):
    qwen_client = init_qwen_client(config)
    image_info = []
    
    print(f"\n[步骤1/4] 从划分文件读取所有图像路径")
    for split_file in [config.train_split, config.test_split]:
        with open(split_file, 'r', encoding='utf-8') as f:
            lines = f.read().splitlines()
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                cls_dir, img_name = os.path.split(line)
                img_path = os.path.join(config.image_dir, cls_dir, img_name)
                if os.path.exists(img_path):
                    label_idx = config.class_to_idx[cls_dir]
                    image_info.append((img_path, label_idx))
    
    if len(image_info) == 0:
        raise ValueError("未找到任何图像，请检查数据集路径和划分文件！")
    total_img_count = len(image_info)
    print(f"共发现 {total_img_count} 张图像，准备生成千问Prompt（支持断点续传）...")
    
    processed_imgs = set()
    cache_file_exists = os.path.exists(config.prompt_cache_path)
    if cache_file_exists:
        try:
            df_exist = pd.read_csv(config.prompt_cache_path)
            if "image_path" in df_exist.columns:
                processed_imgs = set(df_exist["image_path"].dropna().tolist())
                processed_count = len(processed_imgs)
                print(f"[步骤2/4] 发现已有缓存，已处理 {processed_count}/{total_img_count} 张图像")
            else:
                print(f"[步骤2/4] 缓存文件字段不完整，将重新生成所有Prompt")
                cache_file_exists = False
        except Exception as e:
            print(f"[步骤2/4] 读取缓存文件失败：{str(e)}，将重新生成所有Prompt")
            cache_file_exists = False
    
    remaining_imgs = [item for item in image_info if item[0] not in processed_imgs]
    remaining_count = len(remaining_imgs)
    print(f"[步骤3/4] 剩余 {remaining_count} 张图像待处理，开始生成Prompt...")
    
    with open(config.prompt_cache_path, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if not cache_file_exists:
            writer.writerow(["image_path", "emotion_label", "generated_prompt"])
        
        success_count = 0
        failed_count = 0
        failed_imgs = []
        
        for idx, (img_path, label_idx) in enumerate(remaining_imgs, 1):
            try:
                prompt = qwen_generate_prompt(img_path, label_idx, qwen_client, config, is_training=True)
                writer.writerow([img_path, label_idx, prompt])
                success_count += 1
                if idx % 15 == 0:
                    tqdm.write(f"✅ 成功：{success_count} | ❌ 失败：{failed_count} | 示例：{prompt[:40]}...")
            except Exception as e:
                failed_count += 1
                failed_imgs.append(os.path.basename(img_path))
                tqdm.write(f"\n❌ 处理图像【{os.path.basename(img_path)}】时出错：{str(e)}...")
                tqdm.write(f"⚠️  已跳过该图像，继续处理下一张...\n")
                continue
    
    print(f"\n[步骤4/4] Prompt生成任务全部完成！")
    print(f"统计汇总：")
    print(f"- 总图像数：{total_img_count}")
    print(f"- 已处理数：{len(processed_imgs) + success_count + failed_count}")
    print(f"- 成功生成：{success_count} 张")
    print(f"- 跳过失败：{failed_count} 张")
    if failed_imgs:
        print(f"- 失败图像列表（前10个）：{failed_imgs[:10]}...")
    
    df_final = pd.read_csv(config.prompt_cache_path)
    print(f"\n缓存文件最终包含 {len(df_final)} 条有效记录，已保存至：{config.prompt_cache_path}")
    
    print("\n抽样验证5个生成结果（无情感关键词）：")
    sample = df_final.sample(min(5, len(df_final)))
    for _, row in sample.iterrows():
        emotion = config.emotion_classes[int(row["emotion_label"])]
        print(f"- 目标情感{emotion}：{row['generated_prompt']}")


# -------------------------- 3. 数据集、模型、训练、评估函数 --------------------------
def clip_text_transform(text):
    return clip.tokenize(text, truncate=True)

class BLIPCLIPDataset(Dataset):
    """修改后：从划分文件读取图像，匹配千问Prompt缓存"""
    def __init__(self, split_file, config, transform=None, prompt_cache=None):
        self.image_paths = []
        self.prompts = []
        self.labels = []
        self.transform = transform
        self.prompt_cache = prompt_cache  # 图像路径到(prompt, label)的映射
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        prompt = self.prompts[idx]
        label = self.labels[idx]
        
        image = Image.open(image_path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        
        text = self.transform_text(prompt).squeeze(0)
        label = torch.tensor(label, dtype=torch.long)
        return image, text, label
    
    @staticmethod
    def transform_text(text):
        return clip.tokenize(text, truncate=True)

def load_blip_clip_data(config):
    # 读取Prompt缓存，建立路径映射
    df_cache = pd.read_csv(config.prompt_cache_path)
    prompt_cache = {}
    for _, row in df_cache.iterrows():
        img_path = row["image_path"]
        if os.path.exists(img_path):
            prompt_cache[img_path] = (row["generated_prompt"], row["emotion_label"])
    
    # 数据预处理
    train_transform = transforms.Compose([
        transforms.Resize(config.clip_img_size),
        transforms.RandomRotation(degree=15),
        transforms.GaussianBlur(kernel_size=3),
        transforms.RandomErasing(p=0.5, scale=(0.02, 0.33), ratio=(0.3, 3.3), value='random'),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                             std=[0.26862954, 0.26130258, 0.27577711])
    ])
    
    val_test_transform = transforms.Compose([
        transforms.Resize(config.clip_img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.48145466, 0.4578275, 0.40821073],
                             std=[0.26862954, 0.26130258, 0.27577711])
    ])
    
    # 1. 创建训练集（从training.txt读取）
    train_dataset = BLIPCLIPDataset(config.train_split, config, transform=train_transform, prompt_cache=prompt_cache)
    with open(config.train_split, 'r', encoding='utf-8') as f:
        lines = f.read().splitlines()
        for line in lines:
            line = line.strip()
            if not line:
                continue
            cls_dir, img_name = os.path.split(line)
            img_path = os.path.join(config.image_dir, cls_dir, img_name)
            if img_path in prompt_cache:
                train_dataset.image_paths.append(img_path)
                train_dataset.prompts.append(prompt_cache[img_path][0])
                train_dataset.labels.append(prompt_cache[img_path][1])
    
    # 2. 创建测试集（从testing.txt读取）
    test_dataset = BLIPCLIPDataset(config.test_split, config, transform=val_test_transform, prompt_cache=prompt_cache)
    with open(config.test_split, 'r', encoding='utf-8') as f:
        lines = f.read().splitlines()
        for line in lines:
            line = line.strip()
            if not line:
                continue
            cls_dir, img_name = os.path.split(line)
            img_path = os.path.join(config.image_dir, cls_dir, img_name)
            if img_path in prompt_cache:
                test_dataset.image_paths.append(img_path)
                test_dataset.prompts.append(prompt_cache[img_path][0])
                test_dataset.labels.append(prompt_cache[img_path][1])
    
    # 3. 从训练集拆分验证集（stratify保持类别分布）
    train_indices, val_indices = train_test_split(
        range(len(train_dataset)),
        test_size=config.val_split,
        random_state=42,
        stratify=train_dataset.labels
    )
    val_dataset = Subset(train_dataset, val_indices)
    # 重新创建训练集（应用训练集transform）
    train_dataset = Subset(BLIPCLIPDataset(config.train_split, config, transform=train_transform, prompt_cache=prompt_cache), train_indices)
    # 验证集应用测试集transform
    val_dataset = Subset(BLIPCLIPDataset(config.train_split, config, transform=val_test_transform, prompt_cache=prompt_cache), val_indices)
    
    # 补充验证集的图像路径、prompt、label（Subset需要重新赋值）
    for dataset in [train_dataset, val_dataset]:
        base_dataset = dataset.dataset
        indices = dataset.indices
        base_dataset.image_paths = []
        base_dataset.prompts = []
        base_dataset.labels = []
        with open(config.train_split, 'r', encoding='utf-8') as f:
            lines = f.read().splitlines()
            valid_lines = [lines[i] for i in indices if i < len(lines)]
            for line in valid_lines:
                line = line.strip()
                if not line:
                    continue
                cls_dir, img_name = os.path.split(line)
                img_path = os.path.join(config.image_dir, cls_dir, img_name)
                if img_path in prompt_cache:
                    base_dataset.image_paths.append(img_path)
                    base_dataset.prompts.append(prompt_cache[img_path][0])
                    base_dataset.labels.append(prompt_cache[img_path][1])
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset.dataset,
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=True,
        multiprocessing_context="spawn"
    )
    
    val_loader = DataLoader(
        val_dataset.dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True,
        multiprocessing_context="spawn"
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=True,
        multiprocessing_context="spawn"
    )
    
    print(f"\n数据加载完成：")
    print(f"- 训练集：{len(train_dataset.dataset)} 张 | 验证集：{len(val_dataset.dataset)} 张 | 测试集：{len(test_dataset)} 张")
    return train_loader, val_loader, test_loader


class BLIPCLIPEmotionModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.clip_model, _ = clip.load(
            config.clip_model_name,
            device=config.device
        )
        self.clip_model = self.clip_model.to(dtype=config.dtype)
        for param in self.clip_model.parameters():
            param.requires_grad = False

        clip_feat_dim = self.clip_model.visual.output_dim
        self.fusion_head = nn.Sequential(
            nn.Linear(clip_feat_dim * 2, config.hidden_dim, dtype=config.dtype),
            nn.ReLU(),
            nn.Dropout(config.dropout_rate),
            nn.Linear(config.hidden_dim, config.num_classes, dtype=config.dtype)
        )

    def forward(self, images, texts):
        with torch.no_grad():
            img_feats = self.clip_model.encode_image(images)
            text_feats = self.clip_model.encode_text(texts)

        img_feats = img_feats / img_feats.norm(dim=-1, keepdim=True)
        text_feats = text_feats / text_feats.norm(dim=-1, keepdim=True)

        combined_feats = torch.cat([img_feats, text_feats], dim=1)
        logits = self.fusion_head(combined_feats)
        return logits


def train_one_epoch(model, loader, criterion, optimizer, config, epoch):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    loop = tqdm(loader, desc=f"Epoch {epoch+1}/Train", unit="batch", leave=False)
    for batch_idx, (images, texts, labels) in enumerate(loop):
        images = images.to(config.device, dtype=config.dtype)
        texts = texts.to(config.device)
        labels = labels.to(config.device, dtype=torch.long)
        batch_size = images.shape[0]

        logits = model(images, texts)
        loss = criterion(logits, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * batch_size
        preds = torch.argmax(logits, dim=1)
        total_correct += (preds == labels).sum().item()
        total_samples += batch_size

        avg_loss = total_loss / total_samples
        avg_acc = total_correct / total_samples
        loop.set_postfix({"loss": f"{avg_loss:.4f}", "acc": f"{avg_acc:.4f}"})

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    return avg_loss, avg_acc


def validate_one_epoch(model, loader, criterion, config, epoch, desc="Val"):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    all_trues = []
    all_preds = []

    loop = tqdm(loader, desc=f"Epoch {epoch+1}/{desc}", unit="batch", leave=False)
    with torch.no_grad():
        for images, texts, labels in loop:
            images = images.to(config.device, dtype=config.dtype)
            texts = texts.to(config.device)
            labels = labels.to(config.device, dtype=torch.long)
            batch_size = images.shape[0]

            logits = model(images, texts)
            loss = criterion(logits, labels)

            total_loss += loss.item() * batch_size
            preds = torch.argmax(logits, dim=1)
            total_correct += (preds == labels).sum().item()
            total_samples += batch_size

            all_trues.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())

            avg_loss = total_loss / total_samples
            avg_acc = total_correct / total_samples
            loop.set_postfix({"loss": f"{avg_loss:.4f}", "acc": f"{avg_acc:.4f}"})

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    return avg_loss, avg_acc, all_trues, all_preds


def plot_confusion_matrix(trues, preds, config, save_name="confusion_matrix"):
    cm = confusion_matrix(trues, preds)
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(f"EmotionROI_6 Confusion Matrix (Qwen+CLIP) - {save_name}", fontsize=12)
    plt.colorbar(label="Sample Count")

    tick_marks = np.arange(config.num_classes)
    plt.xticks(tick_marks, config.emotion_classes, rotation=45, ha="right")
    plt.yticks(tick_marks, config.emotion_classes)

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black"
            )

    plt.ylabel("True Emotion", fontsize=10)
    plt.xlabel("Predicted Emotion", fontsize=10)
    plt.tight_layout()
    save_path = os.path.join(config.result_dir, f"{save_name}.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"\n{save_name}混淆矩阵已保存至：{save_path}")


def plot_train_curve(train_losses, val_losses, train_accs, val_accs, config):
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.plot(train_losses, label="Train Loss", color="#2E86AB")
    plt.plot(val_losses, label="Val Loss", color="#A23B72")
    plt.title("Training & Validation Loss", fontsize=12)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(train_accs, label="Train Accuracy", color="#2E86AB")
    plt.plot(val_accs, label="Val Accuracy", color="#A23B72")
    plt.title("Training & Validation Accuracy", fontsize=12)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(config.result_dir, "train_curve.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"训练曲线已保存至：{save_path}")


def evaluate_model(trues, preds, config, save_name="classification_report"):
    print("\n" + "="*60)
    print(f"Qwen+CLIP模型评估报告（EmotionROI_6）- {save_name}")
    print("="*60)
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
    # 自动识别图像类别（从路径中提取）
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

    print("\n" + "="*50)
    print(f"图像路径：{img_path}")
    print(f"预测情感：{pred_emotion}")
    print(f"置信度：{pred_prob:.2f}%")
    print("="*50)
    return pred_emotion, pred_prob


# -------------------------- 主流程 --------------------------
def main():
    config = Config()
    print("="*70)
    print("Qwen+CLIP 情感分类全流程（EmotionROI_6）- 遵循数据集原始划分")
    print("="*70)

    # 阶段1：生成/加载千问Prompt
    cache_valid, cache_msg = check_qwen_cache(config)
    print(f"\n[阶段1：千问Prompt缓存检查] {cache_msg}")
    if not cache_valid:
        try:
            pregenerate_qwen_prompts(config)
        except (ValueError, Exception) as e:
            print(f"\n❌ Prompt生成初始化失败：{str(e)}")
            print("终止程序，请修复问题后重新运行")
            return

    # 阶段2：加载数据（训练集+验证集+测试集）
    print(f"\n[阶段2：数据加载]")
    try:
        train_loader, val_loader, test_loader = load_blip_clip_data(config)
    except Exception as e:
        print(f"❌ 数据加载失败：{str(e)}")
        return

    # 阶段3：初始化模型
    print(f"\n[阶段3：模型初始化]")
    model = BLIPCLIPEmotionModel(config).to(config.device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        model.fusion_head.parameters(),
        lr=config.lr,
        weight_decay=1e-4
    )
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    # 阶段4：训练
    print(f"\n[阶段4：模型训练]")
    best_val_acc = 0.0
    early_stop_count = 0
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    for epoch in range(config.epochs):
        print(f"\n=== Epoch {epoch+1}/{config.epochs} ===")
        try:
            train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, config, epoch)
            val_loss, val_acc, val_trues, val_preds = validate_one_epoch(model, val_loader, criterion, config, epoch, desc="Val")
            scheduler.step()
        except Exception as e:
            print(f"❌ Epoch {epoch+1} 训练失败：{str(e)}")
            return

        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        print()
        print(f"- 训练：损失 {train_loss:.4f} | 准确率 {train_acc:.4f}")
        print(f"- 验证：损失 {val_loss:.4f} | 准确率 {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), config.model_save_path)
            print(f"→ 验证准确率提升至 {best_val_acc:.4f}，保存模型")
            early_stop_count = 0
        else:
            early_stop_count += 1
            print(f"→ 验证准确率未提升（计数：{early_stop_count}/{config.patience}）")
            if early_stop_count >= config.patience:
                print(f"→ 早停触发！最佳验证准确率：{best_val_acc:.4f}")
                break

    # 阶段5：评估（验证集+测试集）
    print(f"\n[阶段5：结果评估]")
    try:
        model.load_state_dict(torch.load(config.model_save_path))
        # 验证集评估
        _, _, val_final_trues, val_final_preds = validate_one_epoch(model, val_loader, criterion, config, epoch=-1, desc="Val_Final")
        # 测试集评估
        test_loss, test_acc, test_final_trues, test_final_preds = validate_one_epoch(model, test_loader, criterion, config, epoch=-1, desc="Test")
    except Exception as e:
        print(f"❌ 模型评估失败：{str(e)}")
        return

    # 验证集结果
    print(f"\n[验证集最终性能] 准确率：{best_val_acc:.4f}")
    evaluate_model(val_final_trues, val_final_preds, config, save_name="val_classification_report")
    plot_confusion_matrix(val_final_trues, val_final_preds, config, save_name="val_confusion_matrix")

    # 测试集结果
    print(f"\n[测试集最终性能] 准确率：{test_acc:.4f} | 损失：{test_loss:.4f}")
    evaluate_model(test_final_trues, test_final_preds, config, save_name="test_classification_report")
    plot_confusion_matrix(test_final_trues, test_final_preds, config, save_name="test_confusion_matrix")

    # 训练曲线
    plot_train_curve(train_losses, val_losses, train_accs, val_accs, config)

    print("\n" + "="*70)
    print("Qwen+CLIP全流程执行完成！结果已保存至：", config.result_dir)
    print("="*70)

if __name__ == "__main__":
    run_mode = 1  # 1=训练，2=预测

    if run_mode == 1:
        main()
    elif run_mode == 2:
        test_img_path = "./EmotionROI_6/images/joy/1.jpg"
        config = Config()
        print(f"当前设备：{config.device} | 千问模型：{config.qwen_model_name}")
        try:
            predict_single_img(test_img_path, config)
        except Exception as e:
            print(f"❌ 单图预测失败：{str(e)}")
    else:
        print("请设置正确运行模式：1=训练，2=预测")