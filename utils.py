import os
import torch
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import numpy as np


def save_checkpoint(model, optimizer, epoch, metrics, filename):
    """
    保存模型Checkpoint
    """
    checkpoint_dir = "checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)
    filepath = os.path.join(checkpoint_dir, filename)

    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'metrics': metrics
    }
    torch.save(checkpoint, filepath)
    print(f"Checkpoint successfully saved to {filepath} with metrics: {metrics}")


def plot_training_curves(train_losses, val_losses, train_accs, val_accs, model_name):
    """
    绘制并保存训练过程的Loss和Accuracy曲线
    """
    vis_dir = "visualizations"
    os.makedirs(vis_dir, exist_ok=True)

    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(12, 5))

    # 绘制Loss曲线
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, 'b-', label='Train Loss')
    plt.plot(epochs, val_losses, 'r-', label='Val Loss')
    plt.title(f'{model_name} - Loss Curve')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    # 绘制Accuracy曲线
    plt.subplot(1, 2, 2)
    plt.plot(epochs, train_accs, 'b-', label='Train Accuracy')
    plt.plot(epochs, val_accs, 'r-', label='Val Accuracy')
    plt.title(f'{model_name} - Accuracy Curve')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    save_path = os.path.join(vis_dir, f"{model_name}_training_curves.png")
    plt.savefig(save_path)
    plt.close()
    print(f"Training curves saved to {save_path}")


def plot_tsne(features, labels, num_classes, model_name):
    """
    使用t-SNE进行特征可视化并保存 (主要用于GAN生成的样本质量评估)
    """
    vis_dir = "visualizations"
    os.makedirs(vis_dir, exist_ok=True)

    tsne = TSNE(n_components=2, random_state=42)
    features_2d = tsne.fit_transform(features)

    plt.figure(figsize=(8, 8))
    scatter = plt.scatter(features_2d[:, 0], features_2d[:, 1], c=labels, cmap='tab10', alpha=0.6)
    plt.legend(handles=scatter.legend_elements()[0], labels=[f"Class {i}" for i in range(num_classes)])
    plt.title(f'{model_name} - t-SNE Visualization')

    save_path = os.path.join(vis_dir, f"{model_name}_tsne.png")
    plt.savefig(save_path)
    plt.close()
    print(f"t-SNE visualization saved to {save_path}")