import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import numpy as np
from collections import Counter
from sklearn.metrics import accuracy_score, f1_score
from train_baseline import Word2VecVocab, MVSADataset, ImageOnlyModel, MultimodalFusion
from utils import save_checkpoint, plot_training_curves, plot_tsne

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# 1. 定义条件生成对抗网络 (CGAN)
class Generator(nn.Module):
    def __init__(self, noise_dim=64, num_classes=3, feature_dim=128):
        super().__init__()
        self.label_emb = nn.Embedding(num_classes, 16)
        self.model = nn.Sequential(
            nn.Linear(noise_dim + 16, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(True),
            nn.Linear(128, feature_dim)
        )

    def forward(self, noise, labels):
        c = self.label_emb(labels)
        x = torch.cat([noise, c], dim=1)
        return self.model(x)


class Discriminator(nn.Module):
    def __init__(self, num_classes=3, feature_dim=128):
        super().__init__()
        self.label_emb = nn.Embedding(num_classes, 16)
        self.model = nn.Sequential(
            nn.Linear(feature_dim + 16, 128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )

    def forward(self, features, labels):
        c = self.label_emb(labels)
        x = torch.cat([features, c], dim=1)
        return self.model(x)


# 2. 定义增强数据集包装器
class AugmentedMVSADataset(Dataset):
    def __init__(self, original_dataset, fake_features, fake_labels, fake_texts):
        self.original = original_dataset
        self.fake_features = fake_features
        self.fake_labels = fake_labels
        self.fake_texts = fake_texts
        self.num_real = len(self.original)
        self.num_fake = len(self.fake_features)

    def __len__(self):
        return self.num_real + self.num_fake

    def __getitem__(self, idx):
        if idx < self.num_real:
            image, text, label = self.original[idx]
            return image, text, label, torch.tensor(0), torch.zeros(128)
        else:
            fake_idx = idx - self.num_real
            dummy_image = torch.zeros(3, 224, 224)
            text = self.fake_texts[fake_idx]
            label = torch.tensor(self.fake_labels[fake_idx], dtype=torch.long)
            fake_feat = self.fake_features[fake_idx]
            return dummy_image, text, label, torch.tensor(1), fake_feat


def main():
    print(f"使用设备: {device}")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    vocab = Word2VecVocab("data/word2vec.model")
    train_dataset = MVSADataset("data/train.json", vocab=vocab, transform=transform)
    val_dataset = MVSADataset("data/val.json", vocab=vocab, transform=transform)
    test_dataset = MVSADataset("data/test.json", vocab=vocab, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)

    print("\n[阶段 1/4] 提取真实图像特征用于训练GAN...")
    base_image_model = ImageOnlyModel(num_classes=3).to(device)
    base_image_model.load_state_dict(torch.load("checkpoints/Image_Only_CNN_best.pth")['model_state_dict'])
    cnn_extractor = base_image_model.image_model
    cnn_extractor.eval()

    real_features_list = []
    real_labels_list = []
    class_texts_dict = {0: [], 1: [], 2: []}

    with torch.no_grad():
        for images, texts, labels in train_loader:
            images = images.to(device)
            # 【修复点 1】：直接使用完整的 cnn_extractor 跑出 128 维特征
            feats = cnn_extractor(images)
            real_features_list.append(feats.cpu())
            real_labels_list.append(labels)

            for i in range(len(labels)):
                class_texts_dict[labels[i].item()].append(texts[i])

    real_features = torch.cat(real_features_list, dim=0)
    real_labels = torch.cat(real_labels_list, dim=0)

    class_counts = Counter(real_labels.numpy())
    max_count = max(class_counts.values())
    print(f"当前训练集类别分布: {class_counts}")

    print("\n[阶段 2/4] 训练条件对抗网络(CGAN)...")
    noise_dim = 64
    netG = Generator(noise_dim=noise_dim).to(device)
    netD = Discriminator().to(device)

    criterion = nn.BCELoss()
    optD = optim.Adam(netD.parameters(), lr=0.0002, betas=(0.5, 0.999))
    optG = optim.Adam(netG.parameters(), lr=0.0002, betas=(0.5, 0.999))

    gan_epochs = 300
    batch_size = 64
    num_samples = len(real_features)

    for epoch in range(gan_epochs):
        permutation = torch.randperm(num_samples)
        for i in range(0, num_samples, batch_size):
            indices = permutation[i:i + batch_size]
            b_features = real_features[indices].to(device)
            b_labels = real_labels[indices].to(device)
            b_size = b_features.size(0)

            netD.zero_grad()
            real_out = netD(b_features, b_labels).squeeze()
            errD_real = criterion(real_out, torch.ones(b_size, device=device))

            noise = torch.randn(b_size, noise_dim, device=device)
            fake_features = netG(noise, b_labels)
            fake_out = netD(fake_features.detach(), b_labels).squeeze()
            errD_fake = criterion(fake_out, torch.zeros(b_size, device=device))

            errD = errD_real + errD_fake
            errD.backward()
            optD.step()

            netG.zero_grad()
            out = netD(fake_features, b_labels).squeeze()
            errG = criterion(out, torch.ones(b_size, device=device))
            errG.backward()
            optG.step()

        if (epoch + 1) % 100 == 0:
            print(f"CGAN Epoch [{epoch + 1}/{gan_epochs}] Loss_D: {errD.item():.4f} Loss_G: {errG.item():.4f}")

    print("\n[阶段 3/4] 数据增强与t-SNE可视化评估...")
    netG.eval()
    fake_features_all = []
    fake_labels_all = []
    fake_texts_all = []

    with torch.no_grad():
        for cls in [0, 1, 2]:
            deficit = max_count - class_counts[cls]
            if deficit > 0:
                noise = torch.randn(deficit, noise_dim, device=device)
                labels = torch.full((deficit,), cls, dtype=torch.long, device=device)
                generated = netG(noise, labels).cpu()

                fake_features_all.append(generated)
                fake_labels_all.extend([cls] * deficit)

                for _ in range(deficit):
                    idx = torch.randint(0, len(class_texts_dict[cls]), (1,)).item()
                    fake_texts_all.append(class_texts_dict[cls][idx])

    if fake_features_all:
        fake_features_tensor = torch.cat(fake_features_all, dim=0)

        real_cls0_mask = real_labels == 0
        real_cls0_feats = real_features[real_cls0_mask][:200]
        fake_cls0_feats = fake_features_tensor[torch.tensor(fake_labels_all) == 0][:200]

        tsne_features = torch.cat([real_cls0_feats, fake_cls0_feats], dim=0).numpy()
        tsne_labels = [0] * len(real_cls0_feats) + [1] * len(fake_cls0_feats)

        plot_tsne(tsne_features, tsne_labels, num_classes=2, model_name="CGAN_Quality_Class0")
        print("已完成t-SNE可视化绘制并保存。")

        aug_dataset = AugmentedMVSADataset(train_dataset, fake_features_tensor, fake_labels_all, fake_texts_all)
        aug_train_loader = DataLoader(aug_dataset, batch_size=32, shuffle=True, num_workers=0)
        print(f"数据增强完毕。原始样本量: {len(train_dataset)}, 增强后样本量: {len(aug_dataset)}")
    else:
        print("无需增强，数据已平衡。")
        aug_train_loader = train_loader

    print("\n[阶段 4/4] 使用增强数据重训多模态融合模型...")
    fusion_model = MultimodalFusion(len(vocab.word2idx), vocab.embedding_matrix).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(fusion_model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler('cuda')

    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    best_f1 = 0.0
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    num_epochs = 10

    for epoch in range(num_epochs):
        fusion_model.train()
        running_loss = 0.0
        all_preds, all_labels = [], []

        for images, texts, labels, is_fake, fake_feats in aug_train_loader:
            images, texts, labels = images.to(device), texts.to(device), labels.to(device)
            is_fake = is_fake.to(device).bool()
            fake_feats = fake_feats.to(device)
            optimizer.zero_grad()

            with torch.amp.autocast('cuda'):
                text_feat = fusion_model.text_model(texts)
                # 【修复点 2】：同样使用完整的 image_model 拿到真实的 128 维特征
                real_img_feat = fusion_model.image_model(images)

                final_img_feat = torch.where(is_fake.unsqueeze(1), fake_feats, real_img_feat)
                fused = torch.cat((text_feat, final_img_feat), dim=1)
                outputs = fusion_model.fusion_mlp(fused)

                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        train_loss = running_loss / len(aug_train_loader)
        train_acc = accuracy_score(all_labels, all_preds)

        fusion_model.eval()
        val_loss, val_preds, val_labels = 0.0, [], []
        with torch.no_grad():
            for images, texts, labels in val_loader:
                images, texts, labels = images.to(device), texts.to(device), labels.to(device)
                outputs = fusion_model(images, texts)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                preds = torch.argmax(outputs, dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())

        val_loss = val_loss / len(val_loader)
        val_acc = accuracy_score(val_labels, val_preds)
        val_f1 = f1_score(val_labels, val_preds, average='weighted')

        print(
            f"Epoch [{epoch + 1}/{num_epochs}] Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}")

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)

        if val_f1 > best_f1:
            best_f1 = val_f1
            metrics = {'val_acc': val_acc, 'val_f1': val_f1}
            save_checkpoint(fusion_model, optimizer, epoch, metrics, "GAN_Augmented_Fusion_best.pth")

    plot_training_curves(history['train_loss'], history['val_loss'], history['train_acc'], history['val_acc'],
                         "GAN_Augmented_Fusion")

    print("\n[最终评估] 在测试集上评估GAN增强后的模型...")
    fusion_model.load_state_dict(torch.load("checkpoints/GAN_Augmented_Fusion_best.pth")['model_state_dict'])
    fusion_model.eval()
    test_preds, test_labels = [], []
    with torch.no_grad():
        for images, texts, labels in test_loader:
            images, texts, labels = images.to(device), texts.to(device), labels.to(device)
            outputs = fusion_model(images, texts)
            preds = torch.argmax(outputs, dim=1)
            test_preds.extend(preds.cpu().numpy())
            test_labels.extend(labels.cpu().numpy())

    test_acc = accuracy_score(test_labels, test_preds)
    test_f1 = f1_score(test_labels, test_preds, average='weighted')
    print(f"最终增强后测试集成绩 -> 准确率: {test_acc:.4f}, F1分数: {test_f1:.4f}")


if __name__ == "__main__":
    main()