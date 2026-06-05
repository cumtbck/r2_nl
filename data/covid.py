import os
import torch.utils.data as data
from PIL import Image
import os
import numpy as np
import copy
import torch
import torchvision.transforms as transforms
from data.transform import SafeToTensor
import torch.nn as nn
import torch.nn.functional as F

class ClassSpecificCOVID19(data.Dataset):
    """COVID-19 Chest X-ray Dataset with specific class filter"""
    classes = ['COVID', 'Lung_Opacity', 'Normal', 'Viral Pneumonia']
    class_to_idx = {cls: i for i, cls in enumerate(classes)}

    def __init__(self, root, class_idx, split='train', train_ratio=0.8, transform=None):
        self.root = os.path.expanduser(root)
        self.transform = transform
        self.split = split
        self.train_ratio = train_ratio
        self.class_idx = class_idx  # 指定类别索引
        self.class_name = self.classes[class_idx]  # 类别名称

        # Accept both root styles:
        # 1) root=/path/to/project (contains covid_dataset/)
        # 2) root=/path/to/covid_dataset (already dataset dir)
        candidate_dir = os.path.join(self.root, 'covid_dataset')
        dataset_dir = candidate_dir if os.path.isdir(candidate_dir) else self.root
        # 只收集指定类别的数据
        class_data = []
        class_targets = []
        
        cls_dir = os.path.join(dataset_dir, self.class_name)
        if os.path.isdir(cls_dir):
            for img_name in os.listdir(cls_dir):
                if img_name.endswith('.png'):
                    class_data.append(os.path.join(cls_dir, img_name))
                    class_targets.append(self.class_idx)
        
        # 将类别数据转为numpy数组并随机打乱
        class_data = np.array(class_data)
        class_targets = np.array(class_targets)
        
        if len(class_data) > 0:
            indices = np.random.permutation(len(class_data))
            class_data = class_data[indices]
            class_targets = class_targets[indices]
            
            # 按比例划分训练集和测试集
            n_train = int(len(class_data) * self.train_ratio)
            
            # 根据split选择相应的数据集
            if self.split == 'train':
                self.data = class_data[:n_train]
                self.targets = class_targets[:n_train]
            else:
                self.data = class_data[n_train:]
                self.targets = class_targets[n_train:]
        else:
            self.data = np.array([])
            self.targets = np.array([], dtype=np.int64)
        
        self.num_class = 4  # 总类别数保持不变
        eps = 0.001

        # 创建软标签
        if len(self.data) > 0:
            if self.split == 'train':
                train_num = len(self.data)
                self.softlabel = np.ones([train_num, self.num_class], dtype=np.float32)*eps/(self.num_class-1)
                for i in range(train_num):
                    self.softlabel[i, self.targets[i]] = 1 - eps
            else:
                test_num = len(self.data)
                self.softlabel = np.ones([test_num, self.num_class], dtype=np.float32)*eps/(self.num_class-1)
                for i in range(test_num):
                    self.softlabel[i, self.targets[i]] = 1 - eps
        else:
            self.softlabel = np.zeros((0, self.num_class), dtype=np.float32)
        
        # 保存原始图片路径和原始索引的映射，用于合并数据集
        self.original_paths = copy.deepcopy(self.data)
    
    @classmethod
    def from_existing(cls, dataset, class_idx, indices=None):
        """从现有数据集创建特定类别的数据集
        
        Args:
            dataset: 源数据集，通常是CombinedCOVID19Dataset实例
            class_idx: 类别索引
            indices: 用于过滤的索引列表
            
        Returns:
            一个新的ClassSpecificCOVID19实例
        """
        instance = cls.__new__(cls)
        instance.transform = dataset.transform
        instance.split = 'train'  # 默认为训练集
        instance.train_ratio = 1.0
        instance.class_idx = class_idx
        instance.class_name = cls.classes[class_idx]
        instance.num_class = 4
        
        # 提取特定类别和索引的数据
        if indices is not None:
            instance.data = dataset.data[indices]
            instance.targets = dataset.targets[indices]
            instance.softlabel = dataset.softlabel[indices]
            instance.original_paths = dataset.original_paths[indices] if hasattr(dataset, 'original_paths') else copy.deepcopy(instance.data)
        else:
            # 如果没有提供索引，使用所有数据
            instance.data = dataset.data
            instance.targets = dataset.targets
            instance.softlabel = dataset.softlabel
            instance.original_paths = dataset.original_paths if hasattr(dataset, 'original_paths') else copy.deepcopy(instance.data)
        
        return instance
        
    def __getitem__(self, index):
        img_path = self.data[index]
        target = int(self.targets[index])
        softlabel = self.softlabel[index]

        img = Image.open(img_path).convert('L')
        if self.transform is not None:
            img = self.transform(img)
        else:
            # 确保即使没有transform也返回tensor而不是PIL Image
            transform = transforms.Compose([
                SafeToTensor(),
            ])
            img = transform(img)
        return img, target, softlabel, index

    def __len__(self):
        return len(self.data)

    def update_corrupted_label(self, noise_label):
        if torch.is_tensor(noise_label):
            noise_label = noise_label.detach().cpu().numpy()
        self.targets[:] = np.asarray(noise_label)

    def update_corrupted_softlabel(self, noise_label):
        if torch.is_tensor(noise_label):
            noise_label = noise_label.detach().cpu().numpy()
        noise_label = np.asarray(noise_label)
        if self.softlabel.shape != noise_label.shape:
            self.softlabel = noise_label.copy()
        else:
            self.softlabel[:] = noise_label
        
    def get_data_labels(self):
        return self.targets

    def get_data_softlabel(self):
        return self.softlabel
    
    def get_original_paths(self):
        """返回原始图片路径列表，用于数据集合并时的匹配"""
        return self.original_paths


class CombinedCOVID19Dataset(data.Dataset):
    """将四个子类数据集合并为一个完整的数据集"""
    classes = ['COVID', 'Lung_Opacity', 'Normal', 'Viral Pneumonia']
    class_to_idx = {cls: i for i, cls in enumerate(classes)}
    
    def __init__(self, class_datasets, transform=None):
        self.transform = transform
        self.class_datasets = class_datasets  # 四个子类数据集列表
        self.num_class = 4
        
        # 合并数据和标签
        all_data = []
        all_targets = []
        all_softlabels = []
        all_original_paths = []
        
        for dataset in class_datasets:
            if len(dataset.data) > 0:
                all_data.extend(dataset.data)
                all_targets.extend(dataset.targets)
                all_softlabels.extend(dataset.softlabel)
                all_original_paths.extend(dataset.get_original_paths())
        
        # 转换为numpy数组
        self.data = np.array(all_data)
        self.targets = np.array(all_targets, dtype=np.int64)
        if len(all_softlabels) == 0:
            self.softlabel = np.zeros((0, self.num_class), dtype=np.float32)
        else:
            self.softlabel = np.array(all_softlabels, dtype=np.float32)
        self.original_paths = np.array(all_original_paths)
        
        # 创建路径到索引的映射，用于标签更新
        self.path_to_index = {path: idx for idx, path in enumerate(self.original_paths)}
    
    def __getitem__(self, index):
        img_path = self.data[index]
        target = int(self.targets[index])
        softlabel = self.softlabel[index]

        img = Image.open(img_path).convert('L')
        # 确保返回tensor而不是PIL Image
        if self.transform is not None:
            img = self.transform(img)
        else:
            transform = transforms.Compose([
                SafeToTensor(),
            ])
            img = transform(img)
        return img, target, softlabel, index

    def __len__(self):
        return len(self.data)
    
    def update_from_class_datasets(self):
        """从各个子类数据集更新标签和软标签"""
        for dataset in self.class_datasets:
            if len(dataset.data) > 0:
                for i, path in enumerate(dataset.original_paths):
                    if path in self.path_to_index:
                        idx = self.path_to_index[path]
                        self.targets[idx] = dataset.targets[i]
                        self.softlabel[idx] = dataset.softlabel[i]
    
    def get_data_labels(self):
        return self.targets

    def get_data_softlabel(self):
        return self.softlabel
    
    def update_corrupted_label(self, noise_label):
        """更新噪声标签"""
        if torch.is_tensor(noise_label):
            noise_label = noise_label.detach().cpu().numpy()
        noise_label = np.asarray(noise_label)
        self.targets[:] = noise_label
        
        # 同时更新各个子类数据集的标签
        for dataset in self.class_datasets:
            if len(dataset.data) > 0:
                for i, path in enumerate(dataset.original_paths):
                    if path in self.path_to_index:
                        idx = self.path_to_index[path]
                        dataset.targets[i] = noise_label[idx]
    
    def update_corrupted_softlabel(self, noise_label):
        """更新噪声软标签"""
        if torch.is_tensor(noise_label):
            noise_label = noise_label.detach().cpu().numpy()
        noise_label = np.asarray(noise_label)
        if self.softlabel.shape != noise_label.shape:
            self.softlabel = noise_label.copy()
        else:
            self.softlabel[:] = noise_label
        
        # 同时更新各个子类数据集的软标签
        for dataset in self.class_datasets:
            if len(dataset.data) > 0:
                for i, path in enumerate(dataset.original_paths):
                    if path in self.path_to_index:
                        idx = self.path_to_index[path]
                        dataset.softlabel[i] = noise_label[idx]


class CSVCOVIDDataset(data.Dataset):
    """Dataset built directly from CSV sample_key + label_noisy (train or val)."""
    classes = ['COVID', 'Lung_Opacity', 'Normal', 'Viral Pneumonia']
    class_to_idx = {cls: i for i, cls in enumerate(classes)}

    def __init__(self, paths, labels, transform=None):
        self.transform = transform
        self.data = np.array(paths)
        self.targets = np.array(labels)
        self.num_class = 4
        self.from_noise_csv = True
        self.true_labels = self._infer_true_labels(self.data)
        eps = 0.001
        n = len(self.data)
        self.softlabel = np.ones([n, self.num_class], dtype=np.float32) * eps / (self.num_class - 1)
        for i in range(n):
            self.softlabel[i, int(self.targets[i])] = 1 - eps
        self.original_paths = self.data.copy()

    @classmethod
    def _infer_true_labels(cls, paths):
        labels = []
        for p in paths:
            parts = os.path.normpath(str(p)).split(os.sep)
            found = None
            for name in cls.classes:
                if name in parts:
                    found = name
                    break
            if found is None:
                raise ValueError(f"Cannot infer true label from path: {p}")
            labels.append(cls.class_to_idx[found])
        return np.array(labels, dtype=np.int64)

    def __getitem__(self, index):
        img_path = self.data[index]
        target = int(self.targets[index])
        softlabel = self.softlabel[index]

        img = Image.open(img_path).convert('L')
        if self.transform is not None:
            img = self.transform(img)
        else:
            transform = transforms.Compose([
                SafeToTensor(),
            ])
            img = transform(img)
        return img, target, softlabel, index

    def __len__(self):
        return len(self.data)

    def update_corrupted_label(self, noise_label):
        if torch.is_tensor(noise_label):
            noise_label = noise_label.detach().cpu().numpy()
        self.targets[:] = np.asarray(noise_label)

    def update_corrupted_softlabel(self, noise_label):
        if torch.is_tensor(noise_label):
            noise_label = noise_label.detach().cpu().numpy()
        self.softlabel[:] = np.asarray(noise_label)

    def get_data_labels(self):
        return self.targets

    def get_data_softlabel(self):
        return self.softlabel

    def get_true_labels(self):
        return self.true_labels

# 定义ANL-CE损失函数
class ANL_CE_Loss(nn.Module):
    def __init__(self, alpha=5.0, beta=5.0,
                 delta_feat=5e-5, delta_param=0.0, p_min=1e-7):
        """
        ANL-CE损失函数实现（对齐参考实现 Active-Negative-Loss/loss.py）

        参数:
            alpha      : NCE 主动损失的权重 (默认 5.0)
            beta       : NNCE 被动损失的权重 (默认 5.0)
            delta_feat : 特征激活 L1 正则化系数，作用于 forward 传入的 features 张量
                         (默认 5e-5，与原 delta 行为一致)
            delta_param: 模型参数 L1 正则化系数，作用于 forward 传入的 model 所有参数
                         (默认 0.0，对齐参考实现中的 ActiveNegativeLoss)
            p_min      : 概率裁剪下界，避免 log(0) 数值问题 (默认 1e-7)
        """
        super(ANL_CE_Loss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.delta_feat = delta_feat
        self.delta_param = delta_param
        self.p_min = p_min
        self.A = -torch.log(torch.tensor(p_min))  # 垂直翻转常数 A = -log(p_min)

    def forward(self, outputs, labels, features=None, model=None):
        """
        计算ANL-CE损失

        参数:
            outputs : 模型原始输出 (未归一化 logits)，shape [B, C]
            labels  : 标签，shape [B]
            features: (可选) 模型中间特征张量，用于特征激活 L1 正则化
            model   : (可选) 模型实例，用于模型参数 L1 正则化
        返回:
            total_loss: 标量损失值
        """
        # 1. NCE 主动损失 —— 对数域归一化交叉熵 (公式3)
        log_probs = F.log_softmax(outputs, dim=1)
        nce_numerator = -log_probs.gather(1, labels.view(-1, 1))
        nce_denominator = torch.sum(-log_probs, dim=1, keepdim=True)
        nce_loss = nce_numerator / nce_denominator

        # 2. NNCE 被动损失 —— 概率域归一化负交叉熵 (公式9)
        #    与参考实现 NormalizedNegativeCrossEntropy 对齐：
        #    先在概率域做 clamp，再做平移 A + log(p)，确保分子分母均非负
        probs = F.softmax(outputs, dim=1).clamp(min=self.p_min, max=1.0)
        shifted = self.A + probs.log()          # A - (-log p_k) ≥ 0
        nn_numerator = shifted.gather(1, labels.view(-1, 1))
        nn_denominator = shifted.sum(dim=1, keepdim=True)
        nn_loss = 1 - nn_numerator / nn_denominator

        # 3. 组合 ANL 损失 (公式11)
        anl_loss = (self.alpha * nce_loss + self.beta * nn_loss).mean()

        # 4. 特征激活 L1 正则化 (作用于 features 张量)
        feat_reg = torch.tensor(0.0, device=outputs.device)
        if features is not None and self.delta_feat > 0:
            feat_reg = torch.norm(features, p=1)

        # 5. 模型参数 L1 正则化 (对齐参考实现 ActiveNegativeLoss)
        param_reg = torch.tensor(0.0, device=outputs.device)
        if model is not None and self.delta_param > 0:
            param_reg = sum(p.abs().sum() for p in model.parameters())

        total_loss = anl_loss + self.delta_feat * feat_reg + self.delta_param * param_reg

        return total_loss
