"""PathMNIST 数据集支持模块

提供与 covid.py 中 ClassSpecificCOVID19 / CombinedCOVID19Dataset 完全对齐的接口：
  ClassSpecificPathMNIST      — 单类过滤 + LRT 修复接口
  CombinedPathMNISTDataset    — 9 类合并数据集

PathMNIST 来自 medmnist 库（NCT-CRC-HE-100K 病理切片，9 类，RGB）。
与 COVID 的主要差异：图像以 numpy uint8 数组存储而非文件路径；
"original_paths" 改为整数形式的全局样本 ID，其余接口完全一致。
"""

import copy
import numpy as np
import torch
import torch.utils.data as data
import torchvision.transforms as transforms


# ──────────────────────────────────────────────
# PathMNIST 9 类标签名称
# ──────────────────────────────────────────────
PATHMNIST_CLASSES = [
    "adipose",
    "background",
    "debris",
    "lymphocytes",
    "mucus",
    "smooth_muscle",
    "normal_colon_mucosa",
    "cancer-associated_stroma",
    "colorectal_adenocarcinoma_epithelium",
]
PATHMNIST_CLASS_TO_IDX = {cls: i for i, cls in enumerate(PATHMNIST_CLASSES)}


def _load_medmnist_split(split: str, size: int, download: bool, data_root: str = None):
    """加载 medmnist PathMNIST 的指定 split，返回 (imgs, labels)。

    imgs:   np.ndarray  (N, H, W, C)  uint8
    labels: np.ndarray  (N,)          int64
    """
    try:
        import medmnist
        from medmnist import INFO
    except ImportError:
        raise ImportError(
            "medmnist 未安装。请执行 `pip install medmnist` 后重试。"
        )

    kwargs = dict(split=split, download=download, size=size)
    if data_root is not None:
        kwargs["root"] = data_root

    dataset = medmnist.PathMNIST(**kwargs)
    imgs = dataset.imgs           # (N, H, W, C) uint8
    labels = dataset.labels.squeeze().astype(np.int64)   # (N,)
    return imgs, labels


# ──────────────────────────────────────────────
# ClassSpecificPathMNIST
# ──────────────────────────────────────────────

class ClassSpecificPathMNIST(data.Dataset):
    """单类 PathMNIST 数据集，接口与 ClassSpecificCOVID19 完全对齐。

    样本 ID（original_paths）：整数，指向合并数据集中的全局索引位置，
    用于在 CombinedPathMNISTDataset ↔ 子集之间双向同步标签。
    """

    classes = PATHMNIST_CLASSES
    class_to_idx = PATHMNIST_CLASS_TO_IDX
    num_class = len(PATHMNIST_CLASSES)   # 9

    def __init__(
        self,
        class_idx: int,
        split: str = "train",
        train_ratio: float = 0.8,
        transform=None,
        size: int = 28,
        download: bool = True,
        data_root: str = None,
    ):
        """
        Args:
            class_idx:   目标类别 (0~8)
            split:       'train' 或 'val'（从 medmnist train split 内部划分）
            train_ratio: 内部 train/val 比，默认 0.8
            transform:   图像变换（None 时自动套 ToTensor + Normalize）
            size:        图像尺寸，28 或 224
            download:    是否自动下载
            data_root:   medmnist 数据缓存目录（None 使用默认）
        """
        self.class_idx = class_idx
        self.class_name = self.classes[class_idx]
        self.split = split
        self.train_ratio = train_ratio
        self.transform = transform
        self.size = size

        # 从 medmnist 加载训练 split（内部再做 train/val 分割）
        all_imgs, all_labels = _load_medmnist_split(
            "train", size=size, download=download, data_root=data_root
        )

        # 过滤目标类别
        mask = all_labels == class_idx
        cls_imgs = all_imgs[mask]            # (M, H, W, C)
        cls_labels = all_labels[mask]        # (M,)
        # 记录原始全局 ID：medmnist 全 train 集的位置（用于跨数据集映射）
        global_ids = np.where(mask)[0]       # (M,)

        # 随机打乱并按比例切分
        rng = np.random.RandomState(42)
        perm = rng.permutation(len(cls_imgs))
        cls_imgs, cls_labels, global_ids = (
            cls_imgs[perm], cls_labels[perm], global_ids[perm]
        )
        n_train = int(len(cls_imgs) * train_ratio)
        if split == "train":
            self.data = cls_imgs[:n_train]        # (n, H, W, C) uint8
            self.targets = cls_labels[:n_train].copy()
            self._global_ids = global_ids[:n_train]
        else:
            self.data = cls_imgs[n_train:]
            self.targets = cls_labels[n_train:].copy()
            self._global_ids = global_ids[n_train:]

        # 软标签初始化（与 COVID 版本完全一致）
        eps = 0.001
        n = len(self.data)
        self.softlabel = (
            np.ones((n, self.num_class), dtype=np.float32) * eps / (self.num_class - 1)
        )
        for i in range(n):
            self.softlabel[i, self.targets[i]] = 1 - eps

        # "original_paths" 兼容接口 — 这里存整数 ID（numpy array）
        self.original_paths = self._global_ids.copy()

    # ── 兼容 COVID 的工厂方法 ──────────────────
    @classmethod
    def from_existing(cls, dataset, class_idx: int, indices=None):
        """从 CombinedPathMNISTDataset 按索引切片，无需重新读取 medmnist。

        Args:
            dataset:    CombinedPathMNISTDataset 实例
            class_idx:  目标类别
            indices:    数组索引（None 则取全部）
        """
        instance = cls.__new__(cls)
        instance.class_idx = class_idx
        instance.class_name = cls.classes[class_idx]
        instance.split = "train"
        instance.train_ratio = 1.0
        instance.transform = dataset.transform
        instance.size = getattr(dataset, "size", 28)

        if indices is not None:
            instance.data = dataset.data[indices]           # (k, H, W, C)
            instance.targets = dataset.targets[indices].copy()
            instance.softlabel = dataset.softlabel[indices].copy()
            instance.original_paths = dataset.original_paths[indices].copy()
        else:
            instance.data = dataset.data.copy()
            instance.targets = dataset.targets.copy()
            instance.softlabel = dataset.softlabel.copy()
            instance.original_paths = dataset.original_paths.copy()

        instance._global_ids = instance.original_paths
        return instance

    # ── Dataset 基础接口 ────────────────────────
    def __getitem__(self, index):
        img_np = self.data[index]      # (H, W, C) uint8
        target = int(self.targets[index])
        softlabel = self.softlabel[index]

        from PIL import Image
        img = Image.fromarray(img_np)

        if self.transform is not None:
            img = self.transform(img)
        else:
            img = transforms.Compose([
                transforms.ToTensor(),
            ])(img)

        return img, target, softlabel, index

    def __len__(self):
        return len(self.data)

    # ── 标签更新接口（与 COVID 版本完全一致）─────
    def update_corrupted_label(self, noise_label):
        self.targets[:] = noise_label[:]

    def update_corrupted_softlabel(self, noise_label):
        self.softlabel[:] = noise_label[:]

    def get_data_labels(self):
        return self.targets

    def get_data_softlabel(self):
        return self.softlabel

    def get_original_paths(self):
        """返回样本全局 ID 数组，用于 CombinedPathMNISTDataset 标签同步。"""
        return self.original_paths


# ──────────────────────────────────────────────
# CombinedPathMNISTDataset
# ──────────────────────────────────────────────

class CombinedPathMNISTDataset(data.Dataset):
    """将 9 个单类子集合并为完整 PathMNIST 训练集。

    接口与 CombinedCOVID19Dataset 完全对齐：
      - update_corrupted_label / update_corrupted_softlabel  双向同步
      - get_data_labels / get_data_softlabel
      - path_to_index（这里 key 是整数 sample_id）
    """

    classes = PATHMNIST_CLASSES
    class_to_idx = PATHMNIST_CLASS_TO_IDX
    num_class = len(PATHMNIST_CLASSES)   # 9

    def __init__(self, class_datasets, transform=None, size: int = 28):
        """
        Args:
            class_datasets: 长度为 9 的 ClassSpecificPathMNIST 列表
            transform:       合并集的图像变换
            size:            图像尺寸，保存供 from_existing 使用
        """
        self.transform = transform
        self.class_datasets = class_datasets
        self.size = size

        all_data, all_targets, all_softlabels, all_ids = [], [], [], []
        for ds in class_datasets:
            if len(ds.data) > 0:
                all_data.append(ds.data)
                all_targets.append(ds.targets)
                all_softlabels.append(ds.softlabel)
                all_ids.append(ds.get_original_paths())

        self.data = np.concatenate(all_data, axis=0)             # (N, H, W, C)
        self.targets = np.concatenate(all_targets, axis=0)       # (N,)
        self.softlabel = np.concatenate(all_softlabels, axis=0)  # (N, 9)
        self.original_paths = np.concatenate(all_ids, axis=0)    # (N,) int

        # sample_id → 全局索引映射（key 为整数，与 COVID 的 path_to_index 等效）
        self.path_to_index = {
            int(sid): idx for idx, sid in enumerate(self.original_paths)
        }

    # ── Dataset 基础接口 ────────────────────────
    def __getitem__(self, index):
        img_np = self.data[index]      # (H, W, C) uint8
        target = int(self.targets[index])
        softlabel = self.softlabel[index]

        from PIL import Image
        img = Image.fromarray(img_np)

        if self.transform is not None:
            img = self.transform(img)
        else:
            img = transforms.Compose([
                transforms.ToTensor(),
            ])(img)

        return img, target, softlabel, index

    def __len__(self):
        return len(self.data)

    # ── 标签更新接口 ─────────────────────────────
    def get_data_labels(self):
        return self.targets

    def get_data_softlabel(self):
        return self.softlabel

    def update_from_class_datasets(self):
        """从子类数据集同步标签到合并集（与 COVID 版本一致）。"""
        for ds in self.class_datasets:
            if len(ds.data) > 0:
                for i, sid in enumerate(ds.original_paths):
                    key = int(sid)
                    if key in self.path_to_index:
                        idx = self.path_to_index[key]
                        self.targets[idx] = ds.targets[i]
                        self.softlabel[idx] = ds.softlabel[i]

    def update_corrupted_label(self, noise_label):
        """更新全局噪声标签，并双向同步到各子类数据集。"""
        self.targets[:] = noise_label[:]
        for ds in self.class_datasets:
            if len(ds.data) > 0:
                for i, sid in enumerate(ds.original_paths):
                    key = int(sid)
                    if key in self.path_to_index:
                        idx = self.path_to_index[key]
                        ds.targets[i] = noise_label[idx]

    def update_corrupted_softlabel(self, noise_label):
        """更新全局噪声软标签，并双向同步到各子类数据集。"""
        self.softlabel[:] = noise_label[:]
        for ds in self.class_datasets:
            if len(ds.data) > 0:
                for i, sid in enumerate(ds.original_paths):
                    key = int(sid)
                    if key in self.path_to_index:
                        idx = self.path_to_index[key]
                        ds.softlabel[i] = noise_label[idx]
