import os
import random
import json
from PIL import Image
from collections import Counter
from gensim.models import Word2Vec  # 新增：用于训练词向量


def load_and_analyze_mvsa(data_dir):
    """
    加载MVSA_Single数据集并进行探索性分析
    """
    label_file = os.path.join(data_dir, 'labelResultAll.txt')
    image_text_dir = os.path.join(data_dir, 'data')

    dataset = []
    text_lengths = []
    image_sizes = []
    labels = []
    all_sentences = []  # 新增：收集所有句子用于训练 Word2Vec

    with open(label_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()[1:]

    for line in lines:
        try:
            parts = line.strip().split('\t')
            if len(parts) != 2: continue

            pair_id = parts[0]
            text_label, image_label = parts[1].split(',')

            label_map = {'positive': 2, 'neutral': 1, 'negative': 0}
            if text_label in label_map and image_label in label_map:
                final_label = label_map[text_label]
            else:
                continue

            img_path = os.path.join(image_text_dir, f"{pair_id}.jpg")
            txt_path = os.path.join(image_text_dir, f"{pair_id}.txt")

            if os.path.exists(img_path) and os.path.exists(txt_path):
                with open(txt_path, 'r', encoding='utf-8', errors='ignore') as tf:
                    text_content = tf.read().strip().lower()  # 转小写
                    words = text_content.split()  # 简单的分词
                    text_lengths.append(len(words))
                    all_sentences.append(words)  # 收集分词结果

                with Image.open(img_path) as img:
                    image_sizes.append(img.size)

                dataset.append({
                    'id': pair_id,
                    'text_path': txt_path,
                    'image_path': img_path,
                    'label': final_label
                })
                labels.append(final_label)

        except Exception as e:
            continue

    print("====== 数据探索性分析 (EDA) ======")
    print(f"总有效样本数: {len(dataset)}")
    class_counts = Counter(labels)
    print(f"类别分布: 负面(0): {class_counts[0]}, 中性(1): {class_counts[1]}, 正面(2): {class_counts[2]}")
    if text_lengths:
        avg_len = sum(text_lengths) / len(text_lengths)
        print(f"文本平均长度: {avg_len:.2f} 个单词 (Max: {max(text_lengths)}, Min: {min(text_lengths)})")
    if image_sizes:
        widths, heights = zip(*image_sizes)
        avg_w, avg_h = sum(widths) / len(widths), sum(heights) / len(heights)
        print(f"图像平均尺寸: 宽 {avg_w:.1f} x 高 {avg_h:.1f}")

    return dataset, all_sentences


def train_and_save_word2vec(sentences, output_dir, vector_size=128):
    """
    新增模块：训练Word2Vec并保存
    """
    print("\n====== 开始构建 Word2Vec 词向量 ======")
    # 训练 Word2Vec 模型，设置维度为 128 (与RNN隐藏层匹配)
    w2v_model = Word2Vec(sentences, vector_size=vector_size, window=5, min_count=1, workers=4)
    os.makedirs(output_dir, exist_ok=True)
    model_path = os.path.join(output_dir, 'word2vec.model')
    w2v_model.save(model_path)
    print(f"Word2Vec 构建成功！已保存至 {model_path}，当前词表大小: {len(w2v_model.wv.index_to_key)}")


def split_and_save_dataset(dataset, output_dir, train_ratio=0.7, val_ratio=0.1):
    random.seed(42)
    random.shuffle(dataset)
    total_size = len(dataset)
    train_end = int(total_size * train_ratio)
    val_end = train_end + int(total_size * val_ratio)

    train_data = dataset[:train_end]
    val_data = dataset[train_end:val_end]
    test_data = dataset[val_end:]

    os.makedirs(output_dir, exist_ok=True)
    with open(os.path.join(output_dir, 'train.json'), 'w', encoding='utf-8') as f: json.dump(train_data, f,
                                                                                             ensure_ascii=False,
                                                                                             indent=4)
    with open(os.path.join(output_dir, 'val.json'), 'w', encoding='utf-8') as f: json.dump(val_data, f,
                                                                                           ensure_ascii=False, indent=4)
    with open(os.path.join(output_dir, 'test.json'), 'w', encoding='utf-8') as f: json.dump(test_data, f,
                                                                                            ensure_ascii=False,
                                                                                            indent=4)

    print("\n====== 数据集划分完成 ======")
    print(f"比例 7:1:2 划分结果已保存至 {output_dir} 目录下。")


if __name__ == "__main__":
    mvsa_data_path = "data/MVSA_Single"
    if os.path.exists(mvsa_data_path):
        processed_dataset, all_sentences = load_and_analyze_mvsa(mvsa_data_path)
        # 1. 构建并保存 Word2Vec
        train_and_save_word2vec(all_sentences, "data")
        # 2. 划分并保存数据集
        split_and_save_dataset(processed_dataset, "data")
    else:
        print(f"错误：找不到路径 {mvsa_data_path}")