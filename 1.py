import os

# 1. 定义需要创建的文件夹
dirs_to_create = [
    "data",
    "models",
    "checkpoints",
    "visualizations"
]

# 2. 定义需要创建的空白Python文件
files_to_create = [
    "utils.py",
    "preprocess_data.py",
    "train_baseline.py",
    "train_gan.py",
    "train_finetune.py",
    "train_distillation.py",
    "deploy_inference.py"
]

# 3. 执行创建操作
for d in dirs_to_create:
    os.makedirs(d, exist_ok=True)
    print(f"文件夹已准备: {d}")

for f in files_to_create:
    if not os.path.exists(f):
        with open(f, 'w', encoding='utf-8') as file:
            pass
        print(f"文件已创建: {f}")
    else:
        print(f"文件已存在: {f}")

print("工程目录初始化完成！")