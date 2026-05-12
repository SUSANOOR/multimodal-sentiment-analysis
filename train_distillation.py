import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import accuracy_score, f1_score
from transformers import DistilBertTokenizer, DistilBertConfig, DistilBertModel

from train_finetune import MVSABertDataset, BertResNetFusion
from utils import save_checkpoint, plot_training_curves

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ================= 1. 定义轻量级学生模型 (Student) =================
# 策略：使用 2层 Transformer (继承Teacher权重) + 浅层 CNN
class StudentFusion(nn.Module):
    def __init__(self, teacher_bert, num_classes=3):
        super().__init__()

        # 1. 构建 2 层的轻量级 DistilBERT
        config = DistilBertConfig.from_pretrained('distilbert-base-uncased', n_layers=2)
        self.bert = DistilBertModel(config)

        # 权重继承：将 Teacher 微调好的底层知识直接物理注入 Student
        self.bert.embeddings.load_state_dict(teacher_bert.embeddings.state_dict())
        for i in range(2):
            self.bert.transformer.layer[i].load_state_dict(teacher_bert.transformer.layer[i].state_dict())

        # 2. 图像分支使用浅层 CNN (替代庞大的 ResNet18)
        self.cnn = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((4, 4))
        )

        # 3. 融合层 (文本 768 + 图像 1024 = 1792)
        self.fusion_mlp = nn.Sequential(
            nn.Linear(768 + 64 * 4 * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, input_ids, attention_mask, image):
        bert_output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        text_feat = bert_output[0][:, 0, :]

        img_feat = self.cnn(image)
        img_feat = img_feat.view(img_feat.size(0), -1)

        fused = torch.cat([text_feat, img_feat], dim=1)
        return self.fusion_mlp(fused)


# ================= 2. 定义知识蒸馏损失函数 =================
def distillation_loss(student_logits, teacher_logits, labels, T=4.0, alpha=0.3):
    soft_loss = F.kl_div(
        F.log_softmax(student_logits / T, dim=1),
        F.softmax(teacher_logits / T, dim=1),
        reduction='batchmean'
    ) * (T * T)
    hard_loss = F.cross_entropy(student_logits, labels)
    return alpha * hard_loss + (1. - alpha) * soft_loss


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main():
    print(f"使用设备: {device}")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')

    train_dataset = MVSABertDataset("data/train.json", tokenizer, transform=transform)
    val_dataset = MVSABertDataset("data/val.json", tokenizer, transform=transform)
    test_dataset = MVSABertDataset("data/test.json", tokenizer, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    print("\n加载微调后的大模型作为 Teacher...")
    teacher_model = BertResNetFusion(num_classes=3).to(device)
    teacher_model.load_state_dict(torch.load("checkpoints/LargeModel_Finetuned_best.pth")['model_state_dict'])
    teacher_model.eval()
    for param in teacher_model.parameters():
        param.requires_grad = False

    print("\n初始化 2层 Transformer 学生模型 (权重继承自 Teacher)...")
    student_model = StudentFusion(teacher_bert=teacher_model.bert).to(device)

    optimizer = optim.Adam(student_model.parameters(), lr=5e-5)  # 使用较小学习率微调继承的权重
    scaler = torch.amp.GradScaler('cuda')

    teacher_params = sum(p.numel() for p in teacher_model.parameters())
    student_params = count_parameters(student_model)
    print(f"\n[模型压缩率报告]")
    print(f"Teacher 参数量 (大模型): {teacher_params:,}")
    print(f"Student 参数量 (轻量级): {student_params:,}")
    print(f"压缩比: 约 {teacher_params / student_params:.1f} 倍")

    print("\n[开始知识蒸馏训练]...")
    num_epochs = 10
    best_f1 = 0.0
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    for epoch in range(num_epochs):
        student_model.train()
        running_loss, all_preds, all_labels = 0.0, [], []

        for batch in train_loader:
            images = batch['image'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            optimizer.zero_grad()

            with torch.no_grad():
                with torch.amp.autocast('cuda'):
                    teacher_logits = teacher_model(input_ids, attention_mask, images)

            with torch.amp.autocast('cuda'):
                student_logits = student_model(input_ids, attention_mask, images)
                loss = distillation_loss(student_logits, teacher_logits, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            preds = torch.argmax(student_logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        train_loss = running_loss / len(train_loader)
        train_acc = accuracy_score(all_labels, all_preds)

        student_model.eval()
        val_loss, val_preds, val_labels = 0.0, [], []
        with torch.no_grad():
            for batch in val_loader:
                images = batch['image'].to(device);
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device);
                labels = batch['label'].to(device)
                outputs = student_model(input_ids, attention_mask, images)
                loss = F.cross_entropy(outputs, labels)
                val_loss += loss.item()
                preds = torch.argmax(outputs, dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_labels.extend(labels.cpu().numpy())

        val_loss = val_loss / len(val_loader)
        val_acc = accuracy_score(val_labels, val_preds)
        val_f1 = f1_score(val_labels, val_preds, average='weighted')

        print(
            f"Epoch [{epoch + 1}/{num_epochs}] Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}")

        history['train_loss'].append(train_loss);
        history['val_loss'].append(val_loss)
        history['train_acc'].append(train_acc);
        history['val_acc'].append(val_acc)

        if val_f1 > best_f1:
            best_f1 = val_f1
            save_checkpoint(student_model, optimizer, epoch, {'val_acc': val_acc, 'val_f1': val_f1},
                            "Student_Distilled_best.pth")

    plot_training_curves(history['train_loss'], history['val_loss'], history['train_acc'], history['val_acc'],
                         "Knowledge_Distillation_Student")

    print("\n[阶段 5: 最终评估与推理时间测试]")
    teacher_start_time = time.time()
    with torch.no_grad():
        for batch in test_loader:
            _ = teacher_model(batch['input_ids'].to(device), batch['attention_mask'].to(device),
                              batch['image'].to(device))
    teacher_time = time.time() - teacher_start_time

    student_model.load_state_dict(torch.load("checkpoints/Student_Distilled_best.pth")['model_state_dict'])
    student_model.eval()
    test_preds, test_labels = [], []
    student_start_time = time.time()
    with torch.no_grad():
        for batch in test_loader:
            outputs = student_model(batch['input_ids'].to(device), batch['attention_mask'].to(device),
                                    batch['image'].to(device))
            preds = torch.argmax(outputs, dim=1)
            test_preds.extend(preds.cpu().numpy())
            test_labels.extend(batch['label'].cpu().numpy())
    student_time = time.time() - student_start_time

    test_f1_student = f1_score(test_labels, test_preds, average='weighted')
    teacher_f1_record = 0.7061

    print("\n" + "=" * 50)
    print("模块五：知识蒸馏最终报告")
    print(
        f"[参数量] Teacher: {teacher_params:,} | Student: {student_params:,} (缩小 {teacher_params / student_params:.1f} 倍)")
    print(
        f"[推理时间] Teacher: {teacher_time:.4f} 秒 | Student: {student_time:.4f} 秒 (提速 {teacher_time / student_time:.2f} 倍)")
    print(f"[性能表现] Teacher F1: {teacher_f1_record:.4f} | Student F1: {test_f1_student:.4f}")

    drop_margin = teacher_f1_record - test_f1_student
    print(f"[下降幅度] F1 分数下降: {drop_margin:.4f} ", end="")
    if drop_margin <= 0.05:
        print("(符合考核要求：性能下降未超过 5%)")
    else:
        print("(警告：性能下降超过 5%)")
    print("=" * 50)


if __name__ == "__main__":
    main()