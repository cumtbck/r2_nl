import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image
from data.dataset_statistics import MEANS, STDS


class SafeToTensor:
    """将 PIL 图像转换为 Tensor，避免 numpy C-API 兼容问题."""

    def __call__(self, pic):
        if torch.is_tensor(pic):
            return pic
        if isinstance(pic, Image.Image):
            return self._pil_to_tensor(pic)
        if isinstance(pic, np.ndarray):
            return self._ndarray_to_tensor(pic)
        return transforms.functional.to_tensor(pic)

    @staticmethod
    def _pil_to_tensor(pic: Image.Image) -> torch.Tensor:
        if pic.mode not in ("L", "RGB"):
            pic = pic.convert("RGB")
        nchannel = len(pic.getbands())
        data = bytearray(pic.tobytes())
        if hasattr(torch, "frombuffer"):
            img = torch.frombuffer(data, dtype=torch.uint8)
        else:
            img = torch.ByteTensor(torch.ByteStorage.from_buffer(data))
        img = img.view(pic.size[1], pic.size[0], nchannel)
        img = img.permute(2, 0, 1).contiguous()
        return img.float().div(255.0)

    @staticmethod
    def _ndarray_to_tensor(arr: np.ndarray) -> torch.Tensor:
        if arr.ndim == 2:
            arr = arr[:, :, None]
        if arr.dtype == np.uint8:
            data = bytearray(arr.tobytes())
            if hasattr(torch, "frombuffer"):
                img = torch.frombuffer(data, dtype=torch.uint8)
            else:
                img = torch.ByteTensor(torch.ByteStorage.from_buffer(data))
            img = img.view(arr.shape[0], arr.shape[1], arr.shape[2])
            img = img.permute(2, 0, 1).contiguous()
            return img.float().div(255.0)
        return torch.tensor(arr).permute(2, 0, 1).contiguous()


def transform_covid(augment=False, from_tensor=False, normalize=True):
    if not augment:
        aug = []
    else:
        aug = [transforms.RandomCrop(112, padding=4), transforms.RandomHorizontalFlip()]
        print("Dataset with basic COVID augmentation")

    if from_tensor:
        cast = []
    else:
        cast = [SafeToTensor()]

    if normalize:
        normal_fn = [transforms.Normalize(mean=MEANS["covid"], std=STDS["covid"])]
    else:
        normal_fn = []

    train_transform = transforms.Compose(cast + aug + normal_fn)
    test_transform = transforms.Compose(cast + normal_fn)

    return train_transform, test_transform


def transform_pathmnist(augment=False, from_tensor=False, normalize=True, size=28):
    """PathMNIST 数据变换，支持 28x28 和 224x224 两种尺寸。

    Args:
        augment:     是否使用随机增强（训练阶段打开）
        from_tensor: 输入已是 Tensor（跳过 ToTensor）
        normalize:   是否进行通道归一化
        size:        目标图像尺寸，28 或 224
    """
    stat_key = "pathmnist_224" if size == 224 else "pathmnist"

    resize_fn = [transforms.Resize((size, size))]

    if not augment:
        aug = []
    else:
        padding = max(2, size // 14)          # 28→2, 224→16
        aug = [
            transforms.RandomCrop(size, padding=padding),
            transforms.RandomHorizontalFlip(),
        ]
        if augment:
            print(f"PathMNIST augmentation: crop(padding={padding}) + hflip, size={size}")

    if from_tensor:
        cast = []
    else:
        cast = [SafeToTensor()]

    if normalize:
        normal_fn = [transforms.Normalize(mean=MEANS[stat_key], std=STDS[stat_key])]
    else:
        normal_fn = []

    train_transform = transforms.Compose(resize_fn + cast + aug + normal_fn)
    test_transform = transforms.Compose(resize_fn + cast + normal_fn)

    return train_transform, test_transform
