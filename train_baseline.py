import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from gensim.models import Word2Vec
import numpy as np
from utils import save_checkpoint, plot_training_curves

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ================= 词表与Word2Vec加载 =================
class Word2VecVocab:
    def __init__(self, w2v_model_path, max_size=10000):
        self.w2v = Word2Vec.load(w2v_model_path)
        self.vector_size = self.w2v.vector_size

        self.word2idx = {'<PAD>': 0, '<UNK>': 1}
        self.embedding_matrix = [np.zeros(self.vector_size), np.random.randn(self.vector_size)]

        for word in self.w2v.wv.index_to_key[:max_size - 2]:
            self.word2idx[word] = len(self.word2idx)
            self.embedding_matrix.append(self.w2v.wv[word])

        self.embedding_matrix = np.array(self.embedding_matrix)

    def encode(self, text, max_len=30):
        tokens = text.lower().split()
        idx_seq = [self.word2idx.get(w, 1) for w in tokens[:max_len]]
        if len(idx_seq) < max_len:
            idx_seq += [0] * (max_len - len(idx_seq))
        return torch.tensor(idx_seq, dtype=torch.long)


# ================= 数据集定义 =================
class MVSADataset(Dataset):
    def __init__(self, json_path, vocab, transform=None):
        with open(json_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        self.transform = transform
        self.vocab = vocab

        self.texts = []
        for item in self.data:
            with open(item['text_path'], 'r', encoding='utf-8', errors='ignore') as tf:
                self.texts.append(tf.read().strip())

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        img_path = item['image_path']
        try:
            image = Image.open(img_path).convert('RGB')
        except:
            image = Image.new('RGB', (224, 224), (0, 0, 0))

        if self.transform:
            image = self.transform(image)

        text_tensor = self.vocab.encode(self.texts[idx])
        label = torch.tensor(item['label'], dtype=torch.long)

        return image, text_tensor, label


# ================= 基础特征提取模块 =================
class TextRNN(nn.Module):
    def __init__(self, vocab_size, embedding_matrix, hidden_dim=128):
        super().__init__()
        embed_dim = embedding_matrix.shape[1]
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embedding.weight.data.copy_(torch.from_numpy(embedding_matrix))
        self.embedding.weight.requires_grad = True
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)

    def forward(self, x):
        embedded = self.embedding(x)
        output, (hn, cn) = self.lstm(embedded)
        return hn[-1]


class ImageCNN(nn.Module):
    def __init__(self, output_dim=128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4))
        )
        self.classifier = nn.Sequential(
            nn.Linear(64 * 4 * 4, output_dim),
            nn.ReLU()
        )

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


# ================= 三种任务模型封装 =================
class TextOnlyModel(nn.Module):
    def __init__(self, vocab_size, embedding_matrix, num_classes=3):
        super().__init__()
        self.text_model = TextRNN(vocab_size, embedding_matrix)
        self.classifier = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, num_classes))

    def forward(self, image, text):
        feat = self.text_model(text)
        return self.classifier(feat)


class ImageOnlyModel(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        self.image_model = ImageCNN()
        self.classifier = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, num_classes))

    def forward(self, image, text):
        feat = self.image_model(image)
        return self.classifier(feat)


class MultimodalFusion(nn.Module):
    def __init__(self, vocab_size, embedding_matrix, num_classes=3):
        super().__init__()
        self.text_model = TextRNN(vocab_size, embedding_matrix)
        self.image_model = ImageCNN()
        self.fusion_mlp = nn.Sequential(
            nn.Linear(128 + 128, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, image, text):
        text_feat = self.text_model(text)
        image_feat = self.image_model(image)
        fused = torch.cat((text_feat, image_feat), dim=1)
        return self.fusion_mlp(fused)


# ================= 通用训练与测试引擎 =================
def train_and_eval_single_model(model, model_name, train_loader, val_loader, test_loader, num_epochs=10):
    print(f"\n[{model_name}] 开始训练...")
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler('cuda')

    best_f1 = 0.0
    checkpoint_name = f"{model_name}_best.pth"
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        all_preds, all_labels = [], []

        for images, texts, labels in train_loader:
            images, texts, labels = images.to(device), texts.to(device), labels.to(device)
            optimizer.zero_grad()

            with torch.amp.autocast('cuda'):
                outputs = model(images, texts)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        train_loss = running_loss / len(train_loader)
        train_acc = accuracy_score(all_labels, all_preds)

        # 验证阶段
        model.eval()
        val_loss = 0.0
        val_preds, val_labels = [], []

        with torch.no_grad():
            for images, texts, labels in val_loader:
                images, texts, labels = images.to(device), texts.to(device), labels.to(device)
                outputs = model(images, texts)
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
            save_checkpoint(model, optimizer, epoch, metrics, checkpoint_name)

    plot_training_curves(history['train_loss'], history['val_loss'], history['train_acc'], history['val_acc'],
                         model_name)

    print(f"[{model_name}] 在测试集上评估最佳模型...")
    checkpoint = torch.load(f"checkpoints/{checkpoint_name}")
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    test_preds, test_labels = [], []
    with torch.no_grad():
        for images, texts, labels in test_loader:
            images, texts, labels = images.to(device), texts.to(device), labels.to(device)
            outputs = model(images, texts)
            preds = torch.argmax(outputs, dim=1)
            test_preds.extend(preds.cpu().numpy())
            test_labels.extend(labels.cpu().numpy())

    test_acc = accuracy_score(test_labels, test_preds)
    test_f1 = f1_score(test_labels, test_preds, average='weighted')
    print(f"[{model_name}] 最终测试集成绩 -> 准确率: {test_acc:.4f}, F1分数: {test_f1:.4f}\n")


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
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=0)

    vocab_size = len(vocab.word2idx)
    emb_matrix = vocab.embedding_matrix

    # 任务1: 单模态文本模型
    text_model = TextOnlyModel(vocab_size, emb_matrix).to(device)
    train_and_eval_single_model(text_model, "Text_Only_RNN", train_loader, val_loader, test_loader)

    # 任务2: 单模态图像模型
    image_model = ImageOnlyModel().to(device)
    train_and_eval_single_model(image_model, "Image_Only_CNN", train_loader, val_loader, test_loader)

    # 任务3: 多模态融合模型
    fusion_model = MultimodalFusion(vocab_size, emb_matrix).to(device)
    train_and_eval_single_model(fusion_model, "Multimodal_Fusion", train_loader, val_loader, test_loader)


if __name__ == "__main__":
    main()