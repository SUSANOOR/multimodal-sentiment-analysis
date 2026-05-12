import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from transformers import DistilBertTokenizer, DistilBertModel
import os
# 强行更改 PyTorch 的默认下载路径，让它下载到当前项目里的 models_cache 文件夹
os.environ['TORCH_HOME'] = './models_cache'
# 导入我们自己写的工具包
from utils import save_checkpoint, plot_training_curves

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ================= 1. 适配大模型的数据集 =================
class MVSABertDataset(Dataset):
    def __init__(self, json_path, tokenizer, transform=None, max_len=64):
        with open(json_path, 'r', encoding='utf-8') as f:
            self.data = json.load(f)
        self.transform = transform
        self.tokenizer = tokenizer
        self.max_len = max_len

        self.texts = []
        for item in self.data:
            with open(item['text_path'], 'r', encoding='utf-8', errors='ignore') as tf:
                self.texts.append(tf.read().strip())

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]

        # 图像处理
        img_path = item['image_path']
        try:
            image = Image.open(img_path).convert('RGB')
        except:
            image = Image.new('RGB', (224, 224), (0, 0, 0))

        if self.transform:
            image = self.transform(image)

        # 文本处理 (使用 BERT Tokenizer)
        text = self.texts[idx]
        encoding = self.tokenizer.encode_plus(
            text,
            add_special_tokens=True,
            max_length=self.max_len,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )

        label = torch.tensor(item['label'], dtype=torch.long)

        return {
            'image': image,
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': label
        }


# ================= 2. BERT + ResNet 融合大模型 =================
class BertResNetFusion(nn.Module):
    def __init__(self, num_classes=3):
        super().__init__()
        # 载入预训练的 DistilBERT (输出维度 768)
        self.bert = DistilBertModel.from_pretrained('distilbert-base-uncased')

        # 载入预训练的 ResNet18 (输出维度 512)
        # 使用 weights=models.ResNet18_Weights.DEFAULT 替代已弃用的 pretrained=True
        resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        # 去掉 ResNet 最后的分类层，只作为特征提取器
        self.resnet_features = nn.Sequential(*list(resnet.children())[:-1])

        # 融合层 (768 + 512 = 1280)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(1280, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )

    def forward(self, input_ids, attention_mask, image):
        # 提取文本特征 (取 [CLS] token 的输出)
        bert_output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        text_feat = bert_output[0][:, 0, :]  # Shape: [batch_size, 768]

        # 提取图像特征
        img_feat = self.resnet_features(image)
        img_feat = img_feat.view(img_feat.size(0), -1)  # Shape: [batch_size, 512]

        # 模态拼接
        fused = torch.cat((text_feat, img_feat), dim=1)
        output = self.fusion_mlp(fused)
        return output


# ================= 3. 训练与微调引擎 =================
def train_and_evaluate():
    print(f"使用设备: {device}")

    # ImageNet 标准预处理
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    print("\n正在下载/加载 DistilBERT Tokenizer 和 模型权重...")
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')

    train_dataset = MVSABertDataset("data/train.json", tokenizer, transform=transform)
    val_dataset = MVSABertDataset("data/val.json", tokenizer, transform=transform)
    test_dataset = MVSABertDataset("data/test.json", tokenizer, transform=transform)

    # 针对 4GB 显存，大模型训练 Batch Size 设为 16
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    model = BertResNetFusion(num_classes=3).to(device)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler('cuda')

    # ---------------- 阶段一：微调前 (Linear Probing) ----------------
    print("\n[阶段一] 微调前：冻结大模型骨干，仅训练融合层 (Linear Probing)...")
    # 冻结 BERT 和 ResNet 的全部参数
    for param in model.bert.parameters():
        param.requires_grad = False
    for param in model.resnet_features.parameters():
        param.requires_grad = False

    # 只优化融合层，学习率可以稍大
    optimizer_probe = optim.Adam(model.fusion_mlp.parameters(), lr=1e-3)

    best_f1_probe = 0.0
    history_probe = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    epochs_probe = 5  # 冻结训练跑 5 个 epoch 即可

    for epoch in range(epochs_probe):
        model.train()
        running_loss, all_preds, all_labels = 0.0, [], []

        for batch in train_loader:
            images = batch['image'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            optimizer_probe.zero_grad()
            with torch.amp.autocast('cuda'):
                outputs = model(input_ids, attention_mask, images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer_probe)
            scaler.update()

            running_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        train_loss = running_loss / len(train_loader)
        train_acc = accuracy_score(all_labels, all_preds)

        model.eval()
        val_loss, val_preds, val_labels = 0.0, [], []
        with torch.no_grad():
            for batch in val_loader:
                images = batch['image'].to(device)
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                labels = batch['label'].to(device)
                outputs = model(input_ids, attention_mask, images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                preds = torch.argmax(outputs, dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())

        val_loss = val_loss / len(val_loader)
        val_acc = accuracy_score(val_labels, val_preds)
        val_f1 = f1_score(val_labels, val_preds, average='weighted')

        print(
            f"Probe Epoch [{epoch + 1}/{epochs_probe}] Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}")
        history_probe['train_loss'].append(train_loss);
        history_probe['val_loss'].append(val_loss)
        history_probe['train_acc'].append(train_acc);
        history_probe['val_acc'].append(val_acc)

        if val_f1 > best_f1_probe:
            best_f1_probe = val_f1
            save_checkpoint(model, optimizer_probe, epoch, {'val_acc': val_acc, 'val_f1': val_f1},
                            "Pretrained_Frozen_best.pth")

    plot_training_curves(history_probe['train_loss'], history_probe['val_loss'], history_probe['train_acc'],
                         history_probe['val_acc'], "Pretrained_Frozen")

    # 测试阶段一模型
    print("\n测试阶段一 (微调前) 模型性能...")
    model.load_state_dict(torch.load("checkpoints/Pretrained_Frozen_best.pth")['model_state_dict'])
    model.eval()
    test_preds, test_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            images = batch['image'].to(device);
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device);
            labels = batch['label'].to(device)
            outputs = model(input_ids, attention_mask, images)
            preds = torch.argmax(outputs, dim=1)
            test_preds.extend(preds.cpu().numpy())
            test_labels.extend(labels.cpu().numpy())
    test_acc_probe = accuracy_score(test_labels, test_preds)
    test_f1_probe = f1_score(test_labels, test_preds, average='weighted')
    print(f"-> 【微调前】测试集成绩 - 准确率: {test_acc_probe:.4f}, F1分数: {test_f1_probe:.4f}")

    # ---------------- 阶段二：大模型微调 (Fine-tuning) ----------------
    print("\n[阶段二] 开始大模型微调 (Fine-tuning)：解冻高层网络...")

    # 为了保护显存，我们不解冻全部参数，只解冻 BERT 的最后两层和 ResNet 的最后一层 (Layer 4)
    for name, param in model.bert.named_parameters():
        if "transformer.layer.4" in name or "transformer.layer.5" in name:
            param.requires_grad = True

    for name, param in model.resnet_features.named_parameters():
        if "layer4" in name:
            param.requires_grad = True

    # 微调必须使用极小的学习率 (如 2e-5) 以防止破坏预训练权重
    optimizer_ft = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=2e-5)

    best_f1_ft = 0.0
    history_ft = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
    epochs_ft = 8

    for epoch in range(epochs_ft):
        model.train()
        running_loss, all_preds, all_labels = 0.0, [], []

        for batch in train_loader:
            images = batch['image'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            optimizer_ft.zero_grad()
            with torch.amp.autocast('cuda'):
                outputs = model(input_ids, attention_mask, images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer_ft)
            scaler.update()

            running_loss += loss.item()
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        train_loss = running_loss / len(train_loader)
        train_acc = accuracy_score(all_labels, all_preds)

        model.eval()
        val_loss, val_preds, val_labels = 0.0, [], []
        with torch.no_grad():
            for batch in val_loader:
                images = batch['image'].to(device);
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device);
                labels = batch['label'].to(device)
                outputs = model(input_ids, attention_mask, images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                preds = torch.argmax(outputs, dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())

        val_loss = val_loss / len(val_loader)
        val_acc = accuracy_score(val_labels, val_preds)
        val_f1 = f1_score(val_labels, val_preds, average='weighted')

        print(
            f"Fine-tune Epoch [{epoch + 1}/{epochs_ft}] Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}")
        history_ft['train_loss'].append(train_loss);
        history_ft['val_loss'].append(val_loss)
        history_ft['train_acc'].append(train_acc);
        history_ft['val_acc'].append(val_acc)

        if val_f1 > best_f1_ft:
            best_f1_ft = val_f1
            save_checkpoint(model, optimizer_ft, epoch, {'val_acc': val_acc, 'val_f1': val_f1},
                            "LargeModel_Finetuned_best.pth")

    plot_training_curves(history_ft['train_loss'], history_ft['val_loss'], history_ft['train_acc'],
                         history_ft['val_acc'], "LargeModel_Finetuned")

    # 测试阶段二模型
    print("\n测试阶段二 (微调后) 模型性能...")
    model.load_state_dict(torch.load("checkpoints/LargeModel_Finetuned_best.pth")['model_state_dict'])
    model.eval()
    test_preds, test_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            images = batch['image'].to(device);
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device);
            labels = batch['label'].to(device)
            outputs = model(input_ids, attention_mask, images)
            preds = torch.argmax(outputs, dim=1)
            test_preds.extend(preds.cpu().numpy())
            test_labels.extend(labels.cpu().numpy())

    test_acc_ft = accuracy_score(test_labels, test_preds)
    test_f1_ft = f1_score(test_labels, test_preds, average='weighted')

    print("\n" + "=" * 50)
    print("模块四最终总结对比：")
    print(f"传统融合模型 (模块二) F1分数: 0.5446 (参考前序记录)")
    print(f"大模型提取特征 (微调前) F1分数: {test_f1_probe:.4f}")
    print(f"大模型参数微调 (微调后) F1分数: {test_f1_ft:.4f}")
    print("=" * 50)


if __name__ == "__main__":
    train_and_evaluate()