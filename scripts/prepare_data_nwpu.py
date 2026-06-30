"""
NWPU-RESISC45 场景分类数据准备
将文件夹结构 + 已有划分文件 → 分类管线所需的 data/*.txt 格式
"""
import os
from collections import Counter

# ========== 路径配置 ==========
NWPU_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
IMG_DIR = os.path.join(NWPU_ROOT, "NWPU-RESISC45")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "classification")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ========== NWPU-RESISC45 45 个类别 ==========
CLASS_NAMES = [
    "airplane", "airport", "baseball_diamond", "basketball_court", "beach",
    "bridge", "chaparral", "church", "circular_farmland", "cloud",
    "commercial_area", "dense_residential", "desert", "forest", "freeway",
    "golf_course", "ground_track_field", "harbor", "industrial_area", "intersection",
    "island", "lake", "meadow", "medium_residential", "mobile_home_park",
    "mountain", "overpass", "palace", "parking_lot", "railway",
    "railway_station", "rectangular_farmland", "river", "roundabout", "runway",
    "sea_ice", "ship", "snowberg", "sparse_residential", "stadium",
    "storage_tank", "tennis_court", "terrace", "thermal_power_station", "wetland",
]

NAME_TO_ID = {name: i for i, name in enumerate(CLASS_NAMES)}


def process_split(split_name):
    """读取划分文件，为每个图片找到对应的类别ID"""
    txt_path = os.path.join(NWPU_ROOT, "data", f"resisc45-{split_name}.txt")
    with open(txt_path, "r") as f:
        filenames = [line.strip() for line in f if line.strip()]

    results = []
    label_counter = Counter()
    missing = 0

    for fname in filenames:
        # 从文件名提取类别名：tennis_court_414.jpg → tennis_court
        # class names may contain underscores, so we need to be careful
        # Remove extension, then remove trailing number
        base = os.path.splitext(fname)[0]  # tennis_court_414
        # The class name is the prefix before the last underscore + number
        # e.g., tennis_court_414 → tennis_court
        parts = base.rsplit("_", 1)
        cls_name = parts[0]

        if cls_name not in NAME_TO_ID:
            print(f"  警告: 未知类别 '{cls_name}' (文件: {fname})")
            continue

        cls_id = NAME_TO_ID[cls_name]
        img_path = os.path.join(IMG_DIR, cls_name, fname)

        if not os.path.exists(img_path):
            missing += 1
            continue

        results.append((img_path, cls_id))
        label_counter[cls_id] += 1

    if missing:
        print(f"  [{split_name}] 缺失 {missing} 张图片")

    return results, label_counter


def main():
    print("=" * 60)
    print("  NWPU-RESISC45 场景分类数据准备")
    print("  (45 类, 单标签)")
    print("=" * 60)

    splits = ["train", "val", "test"]
    all_data = {}

    for split in splits:
        print(f"\n[{splits.index(split)+1}/3] 处理 {split} 集...")
        data, counter = process_split(split)
        all_data[split] = data
        print(f"  {split} 样本数: {len(data)}")

    # 保存为分类管线格式: img_path\tcls_id
    def save_list(data, filename):
        path = os.path.join(OUTPUT_DIR, filename)
        with open(path, "w") as f:
            for img_path, cls_id in data:
                f.write(f"{img_path}\t{cls_id}\n")
        print(f"\n  保存: {path} ({len(data)} 张图)")

    save_list(all_data["train"], "train.txt")
    save_list(all_data["val"], "val.txt")
    save_list(all_data["test"], "test.txt")

    # 保存类别名称映射
    classes_path = os.path.join(OUTPUT_DIR, "classes.txt")
    with open(classes_path, "w") as f:
        for i, name in enumerate(CLASS_NAMES):
            f.write(f"{i}\t{name}\n")
    print(f"  保存: {classes_path}")

    # 打印各类别分布
    print("\n" + "=" * 60)
    print("  类别分布")
    print("=" * 60)
    print(f"{'ID':>3s} {'类别名':<30s} {'训练':>6s} {'验证':>6s} {'测试':>6s} {'合计':>6s}")
    print("-" * 57)
    for i, name in enumerate(CLASS_NAMES):
        train_c = all_data["train"].count(i) if hasattr(all_data["train"], "count") else sum(1 for _, c in all_data["train"] if c == i)
        val_c = sum(1 for _, c in all_data["val"] if c == i)
        test_c = sum(1 for _, c in all_data["test"] if c == i)
        total = train_c + val_c + test_c
        print(f"{i:3d} {name:<30s} {train_c:>6d} {val_c:>6d} {test_c:>6d} {total:>6d}")

    print("\n" + "=" * 60)
    print("  准备完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
