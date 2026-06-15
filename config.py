import os
import torch


class Config:
    # 数据与路径
    data_root = "EmotionROI_6"
    train_split = os.path.join(data_root, "training_testing_split", "training.txt")
    test_split = os.path.join(data_root, "training_testing_split", "testing.txt")
    image_dir = os.path.join(data_root, "images")
    prompt_cache_path = "./qwen_prompt_cache_2.csv"
    model_save_path = "./qwen_clip_emotion_model.pth"
    result_dir = "./qwen_results"
    os.makedirs(result_dir, exist_ok=True)

    # 情感类别
    emotion_classes = ["anger", "disgust", "fear", "joy", "sadness", "surprise"]
    num_classes = len(emotion_classes)
    class_to_idx = {cls: idx for idx, cls in enumerate(emotion_classes)}

    # 千问API核心配置
    dashscope_api_key_env = "DASHSCOPE_API_KEY"
    qwen_base_url = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    qwen_model_name = "qwen3-vl-plus"
    qwen_temperature = 0.1
    qwen_max_tokens = 60

    # LoRA 配置
    lora_enabled = True        # 是否启用 LoRA 微调 CLIP 编码器
    lora_rank = 4              # 低秩维度
    lora_alpha = 1.0           # 缩放因子 (scale = alpha / rank)
    lora_dropout = 0.05        # LoRA dropout

    # 其他配置
    clip_img_size = 224
    val_split = 0.05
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
