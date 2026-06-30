import os
from PIL import Image
from torch.utils.data import Dataset

DATA_ROOT = os.path.join(os.path.dirname(__file__), '..', 'NWPU-RESISC45')
TRAIN_TXT      = os.path.join(os.path.dirname(__file__), '..', 'data', 'resisc45-train.txt')
VAL_TXT        = os.path.join(os.path.dirname(__file__), '..', 'data', 'resisc45-val.txt')
TEST_TXT       = os.path.join(os.path.dirname(__file__), '..', 'data', 'resisc45-test.txt')
IMBALANCED_TXT = os.path.join(os.path.dirname(__file__), '..', 'data', 'resisc45-train-imbalanced.txt')
NOISY_TXT      = os.path.join(os.path.dirname(__file__), '..', 'data', 'resisc45-train-noisy.txt')
CHALLENGING_TXT = os.path.join(os.path.dirname(__file__), '..', 'data', 'resisc45-train-challenging.txt')

CLASS_NAMES = sorted([d for d in os.listdir(DATA_ROOT) if os.path.isdir(os.path.join(DATA_ROOT, d))])
NUM_CLASSES = len(CLASS_NAMES)
CLASS_TO_IDX = {cls: i for i, cls in enumerate(CLASS_NAMES)}

_FNAME_MAP = {}
def _build_fname_map():
    global _FNAME_MAP
    if _FNAME_MAP:
        return
    print("构建文件名索引...")
    for cls_name in CLASS_NAMES:
        cls_dir = os.path.join(DATA_ROOT, cls_name)
        for fname in os.listdir(cls_dir):
            if fname.lower().endswith(('.jpg','.jpeg','.png')):
                _FNAME_MAP[fname] = (os.path.join(cls_dir, fname), CLASS_TO_IDX[cls_name])
    print(f"索引构建完成，共 {len(_FNAME_MAP)} 张图片")


def _load_challenge_txt(txt_path):
    """
    加载挑战版本的 txt 文件（格式: class_name/filename.jpg）
    返回相对于 data_root 的路径
    """
    entries = []
    with open(txt_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split('/')
            cls_name = parts[0]
            fname = parts[-1]
            cls_idx = CLASS_TO_IDX.get(cls_name, 0)
            entries.append((fname, cls_idx))
    return entries


class RESISC45Dataset(Dataset):
    def __init__(self, split='train', transform=None, challenge=None):
        """
        split: 'train' / 'val' / 'test'
        challenge: None / 'imbalanced' / 'noisy' / 'challenging'
        """
        _build_fname_map()
        self.transform = transform
        self.samples = []

        # 选择 txt 文件
        if challenge == 'imbalanced':
            list_file = IMBALANCED_TXT
        elif challenge == 'noisy':
            list_file = NOISY_TXT
        elif challenge == 'challenging':
            list_file = CHALLENGING_TXT
        elif split == 'train':
            list_file = TRAIN_TXT
        elif split == 'val':
            list_file = VAL_TXT
        elif split == 'test':
            list_file = TEST_TXT
        else:
            raise ValueError("split must be train/val/test")

        # 加载挑战 txt（需要特殊解析）
        if challenge:
            entries = _load_challenge_txt(list_file)
            for fname, label in entries:
                if fname in _FNAME_MAP:
                    orig_path, _ = _FNAME_MAP[fname]
                    # 使用 challenge txt 中的 label（可能已被翻转）
                    self.samples.append((orig_path, label))
                else:
                    # 尝试用 basename 匹配
                    basename = os.path.basename(fname)
                    if basename in _FNAME_MAP:
                        orig_path, _ = _FNAME_MAP[basename]
                        self.samples.append((orig_path, label))
        else:
            # 原始加载逻辑
            with open(list_file) as f:
                for line in f:
                    fname = line.strip()
                    if not fname:
                        continue
                    if fname in _FNAME_MAP:
                        self.samples.append(_FNAME_MAP[fname])
                    else:
                        basename = os.path.basename(fname)
                        if basename in _FNAME_MAP:
                            self.samples.append(_FNAME_MAP[basename])

        challenge_tag = f"[{challenge}]" if challenge else ""
        print(f"[NWPU {split}] {challenge_tag} 样本数: {len(self.samples)}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, label
