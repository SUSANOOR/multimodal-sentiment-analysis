import os

base_dir = "data/MVSA_Single"
label_file = os.path.join(base_dir, 'labelResultAll.txt')
data_dir = os.path.join(base_dir, 'data')

print("1. 路径检查结果：")
print(f"标签文件是否存在: {os.path.exists(label_file)}")
print(f"数据文件夹是否存在: {os.path.exists(data_dir)}")

if os.path.exists(label_file):
    print("\n2. 标签文件前5行内容:")
    with open(label_file, 'r', encoding='utf-8') as f:
        for i in range(5):
            print(repr(f.readline()))

if os.path.exists(data_dir):
    try:
        files = os.listdir(data_dir)[:10]
        print(f"\n3. 数据文件夹前10个文件样本:\n{files}")
    except Exception as e:
        print(f"无法读取文件夹内容: {e}")