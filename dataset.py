import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
import clip
from PIL import Image
from sklearn.model_selection import train_test_split


class BLIPCLIPDataset(Dataset):
    def __init__(self, split_file, config, transform=None, prompt_cache=None):
        self.image_paths = []
        self.prompts = []
        self.labels = []
        self.transform = transform
        self.prompt_cache = prompt_cache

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
    df_cache = pd.read_csv(config.prompt_cache_path)
    prompt_cache = {}
    for _, row in df_cache.iterrows():
        img_path = row["image_path"]
        if os.path.exists(img_path):
            prompt_cache[img_path] = (row["generated_prompt"], row["emotion_label"])

    train_transform = transforms.Compose([
        transforms.Resize(config.clip_img_size),
        transforms.RandomRotation(degrees=15),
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

    # 1. 创建训练集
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

    # 2. 创建测试集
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

    # 3. 从训练集拆分验证集
    train_indices, val_indices = train_test_split(
        range(len(train_dataset)),
        test_size=config.val_split,
        random_state=42,
        stratify=train_dataset.labels
    )
    val_dataset = Subset(train_dataset, val_indices)
    train_dataset = Subset(BLIPCLIPDataset(config.train_split, config, transform=train_transform, prompt_cache=prompt_cache), train_indices)
    val_dataset = Subset(BLIPCLIPDataset(config.train_split, config, transform=val_test_transform, prompt_cache=prompt_cache), val_indices)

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
