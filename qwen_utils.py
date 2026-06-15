import os
import csv
import base64
import pandas as pd
from openai import OpenAI
from tqdm import tqdm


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
