import torch
import torch.nn as nn
import torch.optim as optim

from config import Config
from qwen_utils import check_qwen_cache, pregenerate_qwen_prompts
from dataset import load_blip_clip_data
from model import BLIPCLIPEmotionModel
from train_utils import train_one_epoch, validate_one_epoch
from visualization import plot_confusion_matrix, plot_train_curve
from evaluate import evaluate_model, predict_single_img


def main():
    config = Config()
    print("=" * 70)
    print("Qwen+CLIP 情感分类全流程（EmotionROI_6）- 遵循数据集原始划分")
    print("=" * 70)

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

    # 阶段2：加载数据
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
    trainable_params = list(filter(lambda p: p.requires_grad, model.parameters()))
    total_trainable = sum(p.numel() for p in trainable_params)
    print(f"[优化器] 可训练参数总量: {total_trainable:,}")
    optimizer = optim.AdamW(
        trainable_params,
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

    # 阶段5：评估
    print(f"\n[阶段5：结果评估]")
    try:
        model.load_state_dict(torch.load(config.model_save_path))
        # 合并 LoRA 权重加速推理（可选）
        if config.lora_enabled:
            model.merge_lora()
        _, _, val_final_trues, val_final_preds = validate_one_epoch(model, val_loader, criterion, config, epoch=-1, desc="Val_Final")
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

    print("\n" + "=" * 70)
    print("Qwen+CLIP全流程执行完成！结果已保存至：", config.result_dir)
    print("=" * 70)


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
