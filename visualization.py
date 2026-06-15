import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix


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
