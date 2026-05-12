import os
import time
import torch
import torch.nn as nn
import numpy as np
import onnx
import onnxruntime as ort
import matplotlib.pyplot as plt
from transformers import DistilBertTokenizer
from torchvision import transforms
from PIL import Image

# 导入之前的模型结构
from train_finetune import BertResNetFusion
from train_distillation import StudentFusion

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_file_size(path):
    size = os.path.getsize(path) / (1024 * 1024)  # MB
    return size


def deploy_and_compare():
    print(f"使用设备: {device}")
    deploy_dir = "deployment"
    os.makedirs(deploy_dir, exist_ok=True)

    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')

    # ================= 1. 模型加载 =================
    print("\n[1/4] 加载模型权重...")
    # 加载教师模型用于对比
    teacher = BertResNetFusion(num_classes=3).to(device)
    teacher.load_state_dict(torch.load("checkpoints/LargeModel_Finetuned_best.pth")['model_state_dict'])
    teacher.eval()

    # 加载学生模型准备转换
    student = StudentFusion(teacher_bert=teacher.bert).to(device)
    student.load_state_dict(torch.load("checkpoints/Student_Distilled_best.pth")['model_state_dict'])
    student.eval()

    # ================= 2. 转换为 ONNX 格式 =================
    print("[2/4] 正在将学生模型转换为 ONNX 格式...")
    onnx_path = os.path.join(deploy_dir, "student_model.onnx")

    # 构造虚拟输入用于追踪计算图
    dummy_input_ids = torch.ones(1, 64, dtype=torch.long).to(device)
    dummy_mask = torch.ones(1, 64, dtype=torch.long).to(device)
    dummy_img = torch.randn(1, 3, 224, 224).to(device)

    torch.onnx.export(
        student,
        (dummy_input_ids, dummy_mask, dummy_img),
        onnx_path,
        input_names=['input_ids', 'attention_mask', 'image'],
        output_names=['output'],
        dynamic_axes={'input_ids': {0: 'batch_size'}, 'attention_mask': {0: 'batch_size'}, 'image': {0: 'batch_size'}},
        opset_version=14
    )
    print(f"ONNX 模型已保存至: {onnx_path}")

    # ================= 3. 推理速度与大小对比 =================
    print("[3/4] 开始性能对标测试...")

    # 计算大小
    teacher_pth = "checkpoints/LargeModel_Finetuned_best.pth"
    size_teacher = get_file_size(teacher_pth)
    size_student_onnx = get_file_size(onnx_path)

    # 测试 Teacher 推理延迟 (平均 50 次)
    with torch.no_grad():
        for _ in range(10): teacher(dummy_input_ids, dummy_mask, dummy_img)  # 预热
        start = time.time()
        for _ in range(50):
            _ = teacher(dummy_input_ids, dummy_mask, dummy_img)
        latency_teacher = (time.time() - start) / 50 * 1000  # ms

    # 测试 ONNX 推理延迟
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    ort_session = ort.InferenceSession(onnx_path, providers=providers)

    ort_inputs = {
        'input_ids': dummy_input_ids.cpu().numpy(),
        'attention_mask': dummy_mask.cpu().numpy(),
        'image': dummy_img.cpu().numpy()
    }

    for _ in range(10): ort_session.run(None, ort_inputs)  # 预热
    start = time.time()
    for _ in range(50):
        _ = ort_session.run(None, ort_inputs)
    latency_onnx = (time.time() - start) / 50 * 1000  # ms

    # ================= 4. 可视化结果 =================
    print("[4/4] 绘制对比图表...")
    labels = ['Teacher (PTH)', 'Student (ONNX)']
    sizes = [size_teacher, size_student_onnx]
    latencies = [latency_teacher, latency_onnx]

    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.bar(labels, sizes, color=['#4F81BD', '#C0504D'])
    plt.title('Model Size (MB)')
    plt.ylabel('Size (MB)')

    plt.subplot(1, 2, 2)
    plt.bar(labels, latencies, color=['#4F81BD', '#C0504D'])
    plt.title('Inference Latency (ms)')
    plt.ylabel('Time (ms)')

    plt.tight_layout()
    vis_path = "visualizations/deployment_comparison.png"
    plt.savefig(vis_path)
    plt.show()
    print(f"对比图表已保存至: {vis_path}")

    print("\n" + "=" * 40)
    print("部署报告摘要：")
    print(f"原始大模型大小: {size_teacher:.2f} MB")
    print(f"部署模型大小: {size_student_onnx:.2f} MB (压缩至 {size_student_onnx / size_teacher * 100:.1f}%)")
    print(f"原始大模型延迟: {latency_teacher:.2f} ms")
    print(f"部署模型延迟: {latency_onnx:.2f} ms (提速 {latency_teacher / latency_onnx:.2f} 倍)")
    print("=" * 40)

    # ---------------- 真实单条数据推理脚本示例 ----------------
    print("\n[实时推理演示]")
    # 模拟输入
    sample_text = "The scenery is so beautiful and the weather is great!"
    # 假设我们随机找一张图
    sample_img_path = "data/MVSA_Single/data/1.jpg"

    if os.path.exists(sample_img_path):
        # 预处理
        encoding = tokenizer.encode_plus(sample_text, max_length=64, padding='max_length', truncation=True,
                                         return_tensors='np')
        img = Image.open(sample_img_path).convert('RGB')
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        # 转换图像格式
        img_tensor = transform(img).unsqueeze(0).numpy()

        # ONNX 执行 (强制将文本索引转为 int64 匹配模型输入)
        t_start = time.time()
        ort_outs = ort_session.run(None, {
            'input_ids': encoding['input_ids'].astype(np.int64),
            'attention_mask': encoding['attention_mask'].astype(np.int64),
            'image': img_tensor.astype(np.float32)
        })
        t_end = time.time()

        pred = np.argmax(ort_outs[0], axis=1)[0]
        label_map = {0: "Negative", 1: "Neutral", 2: "Positive"}

        print(f"输入文本: {sample_text}")
        print(f"预测情感: {label_map[pred]}")
        print(f"推理耗时: {(t_end - t_start) * 1000:.2f} ms")


if __name__ == "__main__":
    deploy_and_compare()