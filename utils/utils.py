import os
import csv
import torch
import torch.nn as nn
import random
import torch.distributed as dist
import torch.functional as F
import numpy as np
import contextlib
from utils.ddp import load_state_dict
from utils.experiment_tracker import LossPlotter
from data.dataloader import (
    ClassDataLoader,
    ClassMemDataLoader,
)
from torch.utils.data import DataLoader, DistributedSampler
import models.resnet as RN
import models.resnet_ap as RNAP
import models.convnet as CN
import models.densenet as DN
from torchvision import datasets, transforms
from data.transform import SafeToTensor
from data.covid import ClassSpecificCOVID19, CombinedCOVID19Dataset, CSVCOVIDDataset, ANL_CE_Loss
from data.pathmnist import ClassSpecificPathMNIST, CombinedPathMNISTDataset
from data.noise import noisify_with_P, noisify_pairflip, noisify_covid_asymmetric, noisify_pathmnist_asymmetric
from LR.ClassLRTcorrect import MultiClassLRTSystem
from LR.ClassLRTcorrect import check_folder
import datetime

class BlurPoolConv2d(torch.nn.Module):
    def __init__(self, conv):
        super().__init__()
        default_filter = torch.tensor([[[[1, 2, 1], [2, 4, 2], [1, 2, 1]]]]) / 16.0
        filt = default_filter.repeat(conv.in_channels, 1, 1, 1)
        self.conv = conv
        self.register_buffer("blur_filter", filt)

    def forward(self, x):
        blurred = F.conv2d(
            x,
            self.blur_filter,
            stride=1,
            padding=(1, 1),
            groups=self.conv.in_channels,
            bias=None,
        )
        return self.conv.forward(blurred)


def apply_blurpool(mod: torch.nn.Module):
    for name, child in mod.named_children():
        if isinstance(child, torch.nn.Conv2d) and (
            np.max(child.stride) > 1 and child.in_channels >= 16
        ):
            setattr(mod, name, BlurPoolConv2d(child))
        else:
            apply_blurpool(child)


def define_model(dataset, norm_type, net_type, nch, depth, width, nclass, logger, size):

    if net_type == "resnet":
        model = RN.ResNet(
            dataset, depth, nclass, norm_type=norm_type, size=size, nch=nch
        )
    elif net_type == "resnet_ap":
        model = RNAP.ResNetAP(
            dataset, depth, nclass, width=width, norm_type=norm_type, size=size, nch=nch
        )
        apply_blurpool(model)
    elif net_type == "efficient":
        try:
            from efficientnet_pytorch import EfficientNet
        except Exception as e:
            raise ImportError(
                "efficientnet_pytorch is required for net_type='efficient'. "
                "Install it or choose a different net_type."
            ) from e
        model = EfficientNet.from_name("efficientnet-b0", num_classes=nclass)
        # 如果输入通道数不是3，需要修改第一层
        if nch != 3:
            # 获取原始第一层卷积的参数
            orig_conv = model._conv_stem
            # 创建新的第一层卷积，输入通道数为nch
            new_conv = nn.Conv2d(
                nch, orig_conv.out_channels, 
                kernel_size=orig_conv.kernel_size,
                stride=orig_conv.stride, 
                padding=orig_conv.padding, 
                bias=orig_conv.bias is not None
            )
            # 如果是从3通道改为1通道，可以使用原权重的平均值作为初始化
            if nch == 1 and orig_conv.in_channels == 3:
                with torch.no_grad():
                    new_conv.weight[:, 0, :, :] = orig_conv.weight.mean(dim=1)
            # 替换第一层
            model._conv_stem = new_conv
    elif net_type == "densenet":
        model = DN.DenseNet121(nclass, in_channels=nch)
    elif net_type == "convnet":
        width = int(128 * width)
        model = CN.ConvNet(
            nclass,
            net_norm=norm_type,
            net_depth=depth,
            net_width=width,
            channel=nch,
            im_size=(size, size),
        )
    else:
        raise Exception("unknown network architecture: {}".format(net_type))

    if logger is not None:
        if dist.get_rank() == 0:
            logger(f"=> creating model {net_type}-{depth}, norm: {norm_type}")
            logger('# model parameters: {:.1f}M'.format(sum([p.data.nelement() for p in model.parameters()]) / 10**6))
    return model


_D2NL_LOCAL_ARCHS = frozenset({'convnet', 'resnet', 'resnet_ap', 'efficient', 'densenet'})


def resolve_expsys_arch_name(arch_name: str):
    """返回可被 exp-sys 直接加载的规范化架构名；不可映射时返回 None。"""
    from models.eval_networks import EXPSYS_ARCHS

    if arch_name in EXPSYS_ARCHS:
        return arch_name

    lower = str(arch_name).lower()
    if lower in _D2NL_LOCAL_ARCHS:
        return None

    for expsys_arch in EXPSYS_ARCHS:
        if expsys_arch.lower() == lower:
            return expsys_arch
    return None


def build_eval_model(arch_name: str, nch: int, nclass: int, size: int,
                     norm_type: str = 'instance', depth: int = 3,
                     width: float = 1.0, dataset: str = '',
                     logger=None) -> 'nn.Module':
    """
    评估阶段统一模型工厂。

    - 若 arch_name 属于 exp-sys 下游评估架构集合（ConvNet / ConvIN / SimpleCNN /
      AlexNet / VGG11 / ResNet18），则使用 models/eval_networks.py 中与 exp-sys
      完全一致的实现，以保证 .pth 权重可被 exp-sys Mode4 正确加载。
    - 否则视为 d2nl 本地架构名（convnet / resnet / resnet_ap / efficient / densenet），
      路由至 define_model()。

    Args:
        arch_name:  架构名（大小写敏感）
        nch:        输入通道数
        nclass:     类别数
        size:       图像边长（正方形），用于 im_size=(size, size)
        norm_type:  仅在路由至 define_model() 时使用
        depth:      仅在路由至 define_model() 时使用
        width:      仅在路由至 define_model() 时使用
        dataset:    仅在路由至 define_model() 时使用
        logger:     仅在路由至 define_model() 时使用

    Returns:
        nn.Module 实例（未 .to(device)）
    """
    from models.eval_networks import EXPSYS_ARCHS, get_network as _get_eval_network
    canonical_arch = resolve_expsys_arch_name(arch_name)
    if canonical_arch in EXPSYS_ARCHS:
        return _get_eval_network(canonical_arch, nch, nclass, im_size=(size, size))
    return define_model(dataset, norm_type, arch_name, nch, depth, width, nclass, logger, size)


def load_resized_data(
    dataset, data_dir, size=None, noise_csv=None, noise_csv_key_col='sample_key', noise_csv_label_col='label_noisy'
):
    with open(os.devnull, "w") as f, contextlib.redirect_stdout(f):
        if dataset == "covid":
            # 基本变换 - 适用于所有类别
            transform = transforms.Compose([
                transforms.Resize((112, 112)),
                transforms.RandomRotation(15),
                SafeToTensor(),
                transforms.Normalize((0.5095,), (0.2512,)),
            ])
            transform_test = transforms.Compose([
                transforms.Resize((112, 112)),
                SafeToTensor(),
                transforms.Normalize((0.5095,), (0.2512,)),
            ])

            if noise_csv:
                dataset_root = _resolve_covid_root(data_dir)
                rows = _read_noise_csv_rows(noise_csv, noise_csv_key_col, noise_csv_label_col)
                train_keys = [k for k, _ in rows]
                train_labels = [int(v) for _, v in rows]
                train_paths = _map_covid_csv_keys_to_local_paths(
                    train_keys, dataset_root, CombinedCOVID19Dataset.classes
                )
                train_dataset = CSVCOVIDDataset(train_paths, train_labels, transform=transform)

                all_paths, all_labels = _collect_covid_images(dataset_root, CombinedCOVID19Dataset.classes)
                train_set = set(os.path.normpath(p) for p in train_paths)
                val_paths, val_labels = [], []
                for p, y in zip(all_paths, all_labels):
                    if os.path.normpath(p) not in train_set:
                        val_paths.append(p)
                        val_labels.append(y)
                val_dataset = CSVCOVIDDataset(val_paths, val_labels, transform=transform_test)
                return train_dataset, val_dataset

            # 创建四个类别的数据集
            train_datasets = []
            for class_idx in range(4):
                class_dataset = ClassSpecificCOVID19(
                    root=data_dir,
                    class_idx=class_idx,
                    split='train',
                    train_ratio=0.8,
                    transform=None,
                )
                train_datasets.append(class_dataset)

            train_dataset = CombinedCOVID19Dataset(train_datasets, transform=transform)

            val_datasets = []
            for class_idx in range(4):
                val_class_dataset = ClassSpecificCOVID19(
                    root=data_dir,
                    class_idx=class_idx,
                    split='val',
                    train_ratio=0.8,
                    transform=None,
                )
                val_datasets.append(val_class_dataset)

            val_dataset = CombinedCOVID19Dataset(val_datasets, transform=transform_test)

        elif dataset == "pathmnist":
            # PathMNIST，默认 28×28，可通过 size 参数切换 224
            img_size = size if size in (28, 224) else 28
            padding = max(2, img_size // 14)
            transform = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.RandomCrop(img_size, padding=padding),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.7406, 0.5331, 0.7059],
                    std=[0.1282, 0.1686, 0.1391],
                ),
            ])

            train_datasets = []
            for class_idx in range(9):  # PathMNIST 9 类
                class_dataset = ClassSpecificPathMNIST(
                    class_idx=class_idx,
                    split='train',
                    train_ratio=0.8,
                    transform=None,
                    size=img_size,
                    download=True,
                    data_root=data_dir if data_dir and data_dir != '..' else None,
                )
                train_datasets.append(class_dataset)

            train_dataset = CombinedPathMNISTDataset(
                train_datasets, transform=transform, size=img_size
            )

            transform_test = transforms.Compose([
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.7406, 0.5331, 0.7059],
                    std=[0.1282, 0.1686, 0.1391],
                ),
            ])

            val_datasets = []
            for class_idx in range(9):
                val_class_dataset = ClassSpecificPathMNIST(
                    class_idx=class_idx,
                    split='val',
                    train_ratio=0.8,
                    transform=None,
                    size=img_size,
                    download=True,
                    data_root=data_dir if data_dir and data_dir != '..' else None,
                )
                val_datasets.append(val_class_dataset)

            val_dataset = CombinedPathMNISTDataset(
                val_datasets, transform=transform_test, size=img_size
            )

        else:
            raise ValueError(f"Unsupported dataset: {dataset}")

        # 确保训练集和验证集形状匹配
        if len(train_dataset) > 0 and len(val_dataset) > 0:
            assert (
                train_dataset[0][0].shape[-1] == val_dataset[0][0].shape[-1]
            ), "Train and Val dataset sizes do not match"

    return train_dataset, val_dataset


def _load_noise_csv_mapping(csv_path, key_col, label_col):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"noise_csv not found: {csv_path}")
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        if label_col not in fieldnames:
            raise ValueError(f"noise_csv missing label column '{label_col}' in {csv_path}")
        if key_col not in fieldnames:
            raise ValueError(
                f"noise_csv missing key column '{key_col}' in {csv_path}. "
                f"Available columns: {fieldnames}"
            )
        mapping = {}
        dup_conflicts = []
        for row in reader:
            key = os.path.normpath(str(row[key_col]))
            try:
                label = int(row[label_col])
            except Exception:
                raise ValueError(f"Invalid label value in {csv_path}: {row[label_col]}")
            if key in mapping and mapping[key] != label:
                dup_conflicts.append((key, mapping[key], label))
            else:
                mapping[key] = label
    if dup_conflicts:
        sample = dup_conflicts[:5]
        raise ValueError(f"noise_csv has duplicate keys with conflicting labels. Sample: {sample}")
    if not mapping:
        raise ValueError(f"noise_csv has no data rows: {csv_path}")
    return mapping


def _apply_noise_csv(train_set, csv_path, key_col, label_col, num_class, eps=1e-6):
    mapping = _load_noise_csv_mapping(csv_path, key_col, label_col)
    if hasattr(train_set, "original_paths"):
        raw_keys = train_set.original_paths
    elif hasattr(train_set, "data"):
        raw_keys = train_set.data
    else:
        raise ValueError("train_set has no 'original_paths' or 'data' for key alignment")

    dataset_keys = [os.path.normpath(str(k)) for k in raw_keys]
    missing = [k for k in dataset_keys if k not in mapping]
    if missing:
        sample = missing[:5]
        raise ValueError(
            f"noise_csv alignment failed: {len(missing)} samples missing in CSV. "
            f"Sample keys: {sample}. "
            "Check that d2_nl uses the same train split as exp-sys when generating the CSV."
        )

    if len(mapping) > len(dataset_keys):
        extras = set(mapping.keys()) - set(dataset_keys)
        if extras:
            sample = list(extras)[:5]
            print(f"[WARN] noise_csv has {len(extras)} extra keys not in dataset. Sample: {sample}")

    labels = np.array([mapping[k] for k in dataset_keys], dtype=np.int64)
    if num_class is None:
        num_class = getattr(train_set, "num_class", None)
    if num_class is None:
        num_class = int(labels.max()) + 1
    train_set.update_corrupted_label(labels)
    if hasattr(train_set, "update_corrupted_softlabel"):
        softlabel = np.ones((len(labels), num_class), dtype=np.float32) * eps / (num_class - 1)
        softlabel[np.arange(len(labels)), labels] = 1 - eps
        train_set.update_corrupted_softlabel(softlabel)
    print(f"[INFO] Applied noise_csv labels: {len(labels)} samples aligned by {key_col}.")
    return labels


def _read_noise_csv_rows(csv_path, key_col, label_col):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"noise_csv not found: {csv_path}")
    rows = []
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        if key_col not in fieldnames:
            raise ValueError(f"noise_csv missing key column '{key_col}' in {csv_path}")
        if label_col not in fieldnames:
            raise ValueError(f"noise_csv missing label column '{label_col}' in {csv_path}")
        for row in reader:
            key = os.path.normpath(str(row[key_col]))
            try:
                label = int(row[label_col])
            except Exception:
                raise ValueError(f"Invalid label value in {csv_path}: {row[label_col]}")
            rows.append((key, label))
    if not rows:
        raise ValueError(f"noise_csv has no data rows: {csv_path}")
    return rows


def _resolve_covid_root(data_dir):
    candidates = [data_dir, os.path.join(data_dir, "covid_dataset")]
    for cand in candidates:
        if all(os.path.isdir(os.path.join(cand, cls)) for cls in CombinedCOVID19Dataset.classes):
            return cand
    raise RuntimeError(f"Could not find covid_dataset under {data_dir}")


def _collect_covid_images(dataset_root, classes):
    paths, labels = [], []
    for class_idx, class_name in enumerate(classes):
        cls_dir = os.path.join(dataset_root, class_name)
        if not os.path.isdir(cls_dir):
            continue
        for fname in sorted(os.listdir(cls_dir)):
            if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                paths.append(os.path.join(cls_dir, fname))
                labels.append(class_idx)
    return paths, labels


def _map_covid_csv_keys_to_local_paths(keys, dataset_root, classes):
    mapped = []
    for key in keys:
        if os.path.exists(key):
            mapped.append(os.path.normpath(key))
            continue
        parts = os.path.normpath(key).split(os.sep)
        rel = None
        for cls in classes:
            if cls in parts:
                idx = parts.index(cls)
                rel = os.path.join(*parts[idx:])
                break
        if rel is None:
            raise ValueError(f"noise_csv key does not contain class name: {key}")
        local = os.path.normpath(os.path.join(dataset_root, rel))
        if not os.path.exists(local):
            raise ValueError(f"Mapped noise_csv path not found: {local} (from {key})")
        mapped.append(local)
    return mapped

def _expsys_noise_tag(noise_type, noise_rate):
    noise_type = noise_type or 'none'
    if noise_type in ('none', 'clean'):
        return 'clean'
    return f"{noise_type}_{noise_rate}"


def build_expsys_save_dir(base_dir, args):
    """构造 exp-sys 目录结构：{base}/{method}/{dataset}/{noise_tag}/{lr_tag}/ipc{ipc}"""
    method = getattr(args, 'method', 'D2NL')
    dataset = getattr(args, 'dataset', 'unknown')
    noise_type = getattr(args, 'noise_type', 'none')
    noise_rate = getattr(args, 'noise_rate', None)
    if noise_rate is None:
        noise_rate = getattr(args, 'noise_level', 0.0)
    ipc = getattr(args, 'ipc', 1)
    noise_tag = _expsys_noise_tag(noise_type, noise_rate)
    lr_tag = "LR" if bool(getattr(args, 'LR', False)) else "noLR"
    return os.path.join(base_dir, method, dataset, noise_tag, lr_tag, f"ipc{ipc}")


def get_expsys_save_dir(args):
    """构造与 exp-sys run_experiments.py 完全对齐的输出目录路径。

    路径格式（扩展 LR 层级）：
        {expsys_results_dir}/{method}/{dataset}/{noise_tag}/{lr_tag}/ipc{ipc}/

    返回 None 如果 args 中未设置 expsys_results_dir。
    """
    base = getattr(args, 'expsys_results_dir', None)
    if not base:
        return None
    return build_expsys_save_dir(base, args)


def compute_class_weights(labels, num_classes, method='balanced', epsilon=1e-8):
    """
    计算类别权重用于加权采样
    
    Args:
        labels: numpy数组，形状为(n_samples,)，包含类别标签
        num_classes: 总类别数
        method: 权重计算方法
            - 'balanced': 平衡权重，weight[class] = total_samples / (num_classes * count[class])
            - 'effective_num': 有效样本数权重，weight[class] = (1 - beta) / (1 - beta^count[class])
            - 'inverse_freq': 逆频率权重，weight[class] = 1.0 / count[class]
        epsilon: 数值稳定性参数
        
    Returns:
        weights: numpy数组，形状为(n_samples,)，每个样本的采样权重
    """
    labels = np.array(labels)
    labels = labels.astype(np.int64) 
    unique_classes, class_counts = np.unique(labels, return_counts=True)
    
    # 初始化权重数组
    class_weights = np.ones(num_classes, dtype=np.float64)
    
    for i, class_label in enumerate(unique_classes):
        count = class_counts[i]
        total_samples = len(labels)
        
        if method == 'balanced':
            # 平衡权重： minority classes get higher weights
            class_weights[class_label] = total_samples / (num_classes * count)
        elif method == 'effective_num':
            # 有效样本数权重（用于处理长尾分布）
            beta = 0.999  # 可调参数，控制权重曲线
            effective_num = (1.0 - beta) / (1.0 - beta ** count)
            class_weights[class_label] = effective_num / total_samples
        elif method == 'inverse_freq':
            # 逆频率权重
            class_weights[class_label] = 1.0 / (count + epsilon)
        else:
            raise ValueError(f"Unknown weight computation method: {method}")
    
    # 将类别权重转换为样本权重
    sample_weights = class_weights[labels]
    
    # 归一化权重（可选，避免权重过大）
    max_weight = np.max(sample_weights)
    if max_weight > 0:
        sample_weights = sample_weights / (max_weight + epsilon)
    
    return sample_weights.astype(np.float32)


class DistributedWeightedSampler(DistributedSampler):
    """
    分布式加权采样器，确保在分布式环境下的正确性和一致性。
    直接继承DistributedSampler并重写采样逻辑，保证完全可复现性。
    """
    
    def __init__(self, 
                 weights, 
                 dataset, 
                 num_replicas=None, 
                 rank=None, 
                 replacement=True,
                 shuffle=True,
                 seed=0,
                 drop_last=False):
        """
        初始化分布式加权采样器
        """
        super().__init__(dataset, num_replicas=num_replicas, rank=rank, shuffle=shuffle, seed=seed, drop_last=drop_last)
        
        self.weights = torch.as_tensor(weights, dtype=torch.double)
        self.replacement = replacement
        
        # 验证权重参数
        if len(self.weights) != len(dataset):
            raise ValueError(f"Weights length ({len(self.weights)}) must match dataset length ({len(dataset)})")
            
        if torch.any(self.weights < 0):
            raise ValueError("Weights must be non-negative")
            
        if torch.all(self.weights == 0):
            raise ValueError("All weights are zero")
            
        # 统计信息
        self._compute_stats()
    
    def _compute_stats(self):
        """计算采样统计信息"""
        if dist.is_initialized() and dist.get_rank() == 0:
            # 只在主进程打印统计信息
            total_samples = len(self.dataset)
            unique_weights = torch.unique(self.weights)
            
            print(f"DistributedWeightedSampler Stats (Fixed):")
            print(f"  Total samples: {total_samples}")
            print(f"  Num replicas: {self.num_replicas}")
            print(f"  Rank: {self.rank}")
            print(f"  Unique weight values: {len(unique_weights)}")
            print(f"  Weight range: [{torch.min(self.weights):.6f}, {torch.max(self.weights):.6f}]")
            print(f"  Replacement: {self.replacement}")
            print(f"  Shuffle: {self.shuffle}")
            print(f"  Seed: {self.seed}")
    
    def __iter__(self):
        """返回分布式采样器的迭代器"""
        # 确定性生成器，关键修复点
        g = torch.Generator()
        g.manual_seed(self.seed + self.epoch)
        
        n = len(self.dataset)
        
        # 1. 所有进程生成完全相同的加权采样索引序列
        # 使用 torch.multinomial 进行加权采样
        indices = torch.multinomial(self.weights, n, self.replacement, generator=g).tolist()
        
        # 2. 处理 padding 以适应分布式切分 (参考 DistributedSampler 逻辑)
        if not self.drop_last:
            # 补齐到可以被 num_replicas 整除
            padding_size = self.total_size - len(indices)
            if padding_size <= len(indices):
                indices += indices[:padding_size]
            else:
                indices += (indices * math.ceil(padding_size / len(indices)))[:padding_size]
        else:
            # 截断
            indices = indices[:self.total_size]
            
        assert len(indices) == self.total_size
        
        # 3. 按 rank 切分 (Subsampling)
        indices = indices[self.rank:self.total_size:self.num_replicas]
        assert len(indices) == self.num_samples
        
        return iter(indices)
    
    def __len__(self):
        """返回当前进程负责的样本数"""
        return self.num_samples


def get_plotter(args):
    base_filename = f"{args.dataset}_ipc{args.ipc}_factor{args.factor}_{args.optimizer}_alpha{args.alpha_for_loss}_beta{args.beta_for_loss}_dis{args.dis_metrics}_freqs{args.num_freqs}_calib{args.iter_calib}"
    optimizer_info = {
        "type": args.optimizer,
        "lr": (
            args.lr_img * args.lr_scale_adam
            if args.optimizer.lower() in ["adam", "adamw"]
            else args.lr_img
        ),
        "weight_decay": args.weight_decay if args.optimizer.lower() == "adamw" else 0.0,
    }

    plotter = LossPlotter(
        save_path=args.save_dir,
        filename_pattern=base_filename,
        dataset=args.dataset,
        ipc=args.ipc,
        dis_metrics=args.dis_metrics,
        optimizer_info=optimizer_info,
    )
    return plotter


def get_optimizer(optimizer: str= "sgd", parameters=None,lr=0.01, mom_img=0.5,weight_decay=5e-4,logger=None):
    if optimizer.lower() == "sgd":
        optim_img = torch.optim.SGD(parameters, lr=lr, momentum=mom_img)
        if logger and dist.get_rank() == 0:
            logger(f"Using SGD optimizer with learning rate: {lr}")
    elif optimizer.lower() == "adam":
        optim_img = torch.optim.Adam(parameters, lr=lr)
        if logger and dist.get_rank() == 0:
            logger(f"Using Adam optimizer with learning rate: {lr}")
    elif optimizer.lower() == "adamw":
        optim_img = torch.optim.AdamW(
            parameters, lr=lr, weight_decay=weight_decay
        )
        if logger and dist.get_rank() == 0:
            logger(f"Using AdamW optimizer with learning rate: {lr}")
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer.lower()}")
    return optim_img


def create_loss_function(args, device):
    """根据 args.loss_function 创建训练损失函数。

    支持的值（与 YAML loss_function 字段对应）：
        'crossentropy' — nn.CrossEntropyLoss，适用于标准监督预训练
        'anl_ce'       — ANL_CE_Loss，主动负学习交叉熵，对噪声标签更鲁棒

    ANL_CE_Loss 的超参可通过 args.anl_alpha / args.anl_beta / args.anl_delta 配置，
    不存在时回退到默认值（alpha=5.0, beta=5.0, delta=5e-5）。

    Args:
        args:   包含 loss_function 等字段的配置对象
        device: torch.device，损失函数将被移至该设备

    Returns:
        nn.Module 实例
    """
    loss_type = getattr(args, 'loss_function', 'crossentropy').lower().strip()

    if loss_type == 'crossentropy':
        criterion = torch.nn.CrossEntropyLoss()

    elif loss_type == 'anl_ce':
        alpha = getattr(args, 'anl_alpha', 5.0)
        beta  = getattr(args, 'anl_beta',  5.0)
        delta = getattr(args, 'anl_delta', 5e-5)
        criterion = ANL_CE_Loss(alpha=alpha, beta=beta, delta=delta)

    else:
        raise ValueError(
            f"Unsupported loss_function: '{loss_type}'. "
            "Supported values: 'crossentropy', 'anl_ce'."
        )

    return criterion.to(device)


def get_loader(args):
    train_set, val_dataset = load_resized_data(
        args.dataset,
        args.data_dir,
        size=getattr(args, 'size', None),
        noise_csv=getattr(args, 'noise_csv', None),
        noise_csv_key_col=getattr(args, 'noise_csv_key_col', 'sample_key'),
        noise_csv_label_col=getattr(args, 'noise_csv_label_col', 'label_noisy'),
    )
    # Clean labels for LR (if needed)
    if hasattr(train_set, "get_true_labels"):
        y_train_clean = np.array(train_set.get_true_labels())
    else:
        y_train_clean = np.array(train_set.get_data_labels())
    noise_csv = getattr(args, 'noise_csv', None)
    if noise_csv:
        if not getattr(train_set, 'from_noise_csv', False):
            key_col = getattr(args, 'noise_csv_key_col', 'sample_key')
            label_col = getattr(args, 'noise_csv_label_col', 'label_noisy')
            _apply_noise_csv(train_set, noise_csv, key_col, label_col, num_class=args.nclass)
    else:
        noise_level = args.noise_level
        noise_type = args.noise_type
        eps = 1e-6               # This is the epsilon used to soft the label (not the epsilon in the paper)
        ntrain = len(train_set)
        random_seed = 123
        # -- generate noise --
        # y_train is ground truth labels, we should not have any access to  this after the noisy labels are generated
        # algorithm after y_tilde is generated has nothing to do with y_train
        y_train = y_train_clean
        num_class = args.nclass
        noise_y_train = None
        keep_indices = None
        p = None

        if(noise_type == 'none'):
                pass
        else:
            if noise_type == "uniform":
                noise_y_train, p, keep_indices = noisify_with_P(y_train, nb_classes=num_class, noise=noise_level, random_state=random_seed)
                train_set.update_corrupted_label(noise_y_train)
                noise_softlabel = torch.ones(ntrain, num_class)*eps/(num_class-1)
                noise_softlabel.scatter_(1, torch.tensor(noise_y_train.reshape(-1, 1)), 1-eps)
                train_set.update_corrupted_softlabel(noise_softlabel)

                print("apply uniform noise")

            elif noise_type == "pairflip":
                noise_y_train, p, keep_indices = noisify_pairflip(y_train, nb_classes=num_class, noise=noise_level, random_state=random_seed)
                train_set.update_corrupted_label(noise_y_train)
                noise_softlabel = torch.ones(ntrain, num_class)*eps/(num_class-1)
                noise_softlabel.scatter_(1, torch.tensor(noise_y_train.reshape(-1, 1)), 1-eps)
                train_set.update_corrupted_softlabel(noise_softlabel)

                print("apply pairflip noise")
            
            else:  # asymmetric
                _dataset = getattr(args, 'dataset', 'covid').lower()
                if _dataset == 'pathmnist':
                    noise_y_train, p, keep_indices = noisify_pathmnist_asymmetric(
                        y_train, noise=noise_level, random_state=random_seed
                    )
                else:
                    noise_y_train, p, keep_indices = noisify_covid_asymmetric(
                        y_train, noise=noise_level, random_state=random_seed
                    )

                train_set.update_corrupted_label(noise_y_train)
                noise_softlabel = torch.ones(ntrain, num_class) * eps / (num_class - 1)
                noise_softlabel.scatter_(1, torch.tensor(noise_y_train.reshape(-1, 1)), 1 - eps)
                train_set.update_corrupted_softlabel(noise_softlabel)

                print("apply asymmetric noise")
            print("clean data num:", len(keep_indices))
            print("probability transition matrix:\n{}".format(p))
                # -- create log file
        file_name = 'type:' + noise_type + '_' + 'noise:' + str(noise_level) + '_' \
                    + 'time:' + str(datetime.datetime.now()) + '.txt'
        log_dir = check_folder('new_logs/logs_txt_' + str(random_seed))
        file_name = os.path.join(log_dir, file_name)
        saver = open(file_name, "w")
        saver.write('noise type: {}\nnoise level: {}\n'.format(
            noise_type, noise_level))
        if noise_type != 'none':
            saver.write('total clean data num: {}\n'.format(len(keep_indices) if keep_indices is not None else 0))
            saver.write('probability transition matrix:\n{}\n'.format(p))
        saver.flush()

        if args.LR and args.run_mode != "Evaluation":
            # 创建并运行多类标签修复系统
            lrt_system = MultiClassLRTSystem(args, train_set, y_train)
            overall_rate, class_rates, combined_dataset = lrt_system.run()
            train_set = combined_dataset  # 使用修复后的数据集
            print(f"标签修复完成。整体修复率: {overall_rate:.4f}")

    if args.LR and args.run_mode != "Evaluation" and noise_csv:
        if y_train_clean is None or len(y_train_clean) == 0:
            raise ValueError("LR requires clean labels; failed to infer from CSV paths.")
        lrt_system = MultiClassLRTSystem(args, train_set, y_train_clean)
        overall_rate, class_rates, combined_dataset = lrt_system.run()
        train_set = combined_dataset
        print(f"标签修复完成。整体修复率: {overall_rate:.4f}")

    if args.run_mode == "Condense":
        if args.load_memory:
            loader_real = ClassMemDataLoader(train_set, batch_size=args.batch_real)
        else:
            loader_real = ClassDataLoader(
                    train_set,
                    batch_size=args.batch_real,
                    num_workers=args.workers,
                    shuffle=True,
                    pin_memory=True,
                    drop_last=True,
                )

        return loader_real, None
    elif args.run_mode == "Evaluation":
        val_sampler = DistributedSampler(
            val_dataset, num_replicas=args.world_size, rank=args.rank
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=int(args.batch_size / args.world_size),
            sampler=val_sampler,
            num_workers=0,   # DDP fork 环境下 workers>0 与 spawn 冲突导致 SIGABRT
        )
        return None, val_loader

    elif args.run_mode == "Pretrain":
        
        # 检查是否启用加权采样
        weighted_sampling = getattr(args, 'weighted_sampling', False)
        
        if weighted_sampling:
            # 计算类别权重
            weight_method = getattr(args, 'weight_method', 'balanced')
            weights = compute_class_weights(
                train_set.get_data_labels(), 
                num_classes=args.nclass,
                method=weight_method
            )
            
            # 创建分布式加权采样器
            train_sampler = DistributedWeightedSampler(
                weights=weights,
                dataset=train_set,
                num_replicas=args.world_size,
                rank=args.rank,
                replacement=True,  # 允许替换采样
                shuffle=True,
                seed=args.sampler_seed,
                drop_last=False
            )
            
            if args.rank == 0:
                print(f"Using weighted sampling with method: {weight_method}")
        else:
            # 使用原有的DistributedSampler
            train_sampler = DistributedSampler(
                train_set, num_replicas=args.world_size, rank=args.rank
            )
            
        train_loader = DataLoader(
            train_set,
            batch_size=int(args.batch_size / args.world_size),
            sampler=train_sampler,
            num_workers=args.workers,
        )
        return train_loader, None, train_sampler


def get_feature_extractor(args):
    model_init = define_model(
        args.dataset,
        args.norm_type,
        args.net_type,
        args.nch,
        args.depth,
        args.width,
        args.nclass,
        args.logger,
        args.size,
    ).to(args.device)
    model_final = define_model(
        args.dataset,
        args.norm_type,
        args.net_type,
        args.nch,
        args.depth,
        args.width,
        args.nclass,
        args.logger,
        args.size,
    ).to(args.device)
    model_interval = define_model(
        args.dataset,
        args.norm_type,
        args.net_type,
        args.nch,
        args.depth,
        args.width,
        args.nclass,
        args.logger,
        args.size,
    ).to(args.device)
    return model_init, model_interval, model_final


def update_feature_extractor(args, model_init, model_final, model_interval, a=0, b=1):
    if args.num_premodel > 0:
        # Select pre-trained model ID
        slkt_model_id = random.randint(0, args.num_premodel - 1)

        # Construct the paths
        init_path = os.path.join(
            args.pretrain_dir, f"premodel{slkt_model_id}_init.pth.tar"
        )
        final_path = os.path.join(
            args.pretrain_dir, f"premodel{slkt_model_id}_trained.pth.tar"
        )
        # Load the pre-trained models
        load_state_dict(init_path, model_init)
        load_state_dict(final_path, model_final)
        l = (b - a) * torch.rand(1).to(args.device) + a
        # Interpolate to initialize `model_interval`
        for model_interval_param, model_init_param, model_final_param in zip(
            model_interval.parameters(),
            model_init.parameters(),
            model_final.parameters(),
        ):
            model_interval_param.data.copy_(
                l * model_init_param.data + (1 - l) * model_final_param.data
            )

    else:
        if args.iter_calib > 0:
            slkt_model_id = random.randint(0, 9)
            final_path = os.path.join(
                args.pretrain_dir, f"premodel{slkt_model_id}_trained.pth.tar"
            )
            load_state_dict(final_path, model_final)
        # model_interval = define_model(args.dataset, args.norm_type, args.net_type, args.nch, args.depth, args.width, args.nclass, args.logger, args.size).to(args.device)
        slkt_model_id = random.randint(0, 9)
        interval_path = os.path.join(
            args.pretrain_dir, f"premodel{slkt_model_id}_trained.pth.tar"
        )
        load_state_dict(interval_path, model_interval)

    return model_init, model_final, model_interval
