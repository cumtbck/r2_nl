# Codes are borrowed from https://github.com/kuangliu/pytorch-cifar/blob/master/models/densenet.py
"""DenseNet in PyTorch."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Bottleneck(nn.Module):
    def __init__(self, in_planes, growth_rate):
        super(Bottleneck, self).__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_planes, 4 * growth_rate, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(4 * growth_rate)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            4 * growth_rate, growth_rate, kernel_size=3, padding=1, bias=False
        )

    def forward(self, x):
        out = self.conv1(self.relu1(self.bn1(x)))
        out = self.conv2(self.relu2(self.bn2(out)))
        out = torch.cat([out, x], 1)
        return out


class Transition(nn.Module):
    def __init__(self, in_planes, out_planes):
        super(Transition, self).__init__()
        self.bn = nn.BatchNorm2d(in_planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=1, bias=False)

    def forward(self, x):
        out = self.conv(self.relu(self.bn(x)))
        out = F.avg_pool2d(out, 2)
        return out


class DenseNet(nn.Module):
    def __init__(self, block, nblocks, growth_rate=12, reduction=0.5, num_classes=10, in_channels=3):
        super(DenseNet, self).__init__()
        self.growth_rate = growth_rate

        num_planes = 2 * growth_rate
        # 支持可配置的输入通道数，默认为3（RGB），可设为1（灰度图）
        self.conv1 = nn.Conv2d(in_channels, num_planes, kernel_size=3, padding=1, bias=False)

        self.dense1 = self._make_dense_layers(block, num_planes, nblocks[0])
        num_planes += nblocks[0] * growth_rate
        out_planes = int(math.floor(num_planes * reduction))
        self.trans1 = Transition(num_planes, out_planes)
        num_planes = out_planes

        self.dense2 = self._make_dense_layers(block, num_planes, nblocks[1])
        num_planes += nblocks[1] * growth_rate
        out_planes = int(math.floor(num_planes * reduction))
        self.trans2 = Transition(num_planes, out_planes)
        num_planes = out_planes

        self.dense3 = self._make_dense_layers(block, num_planes, nblocks[2])
        num_planes += nblocks[2] * growth_rate
        out_planes = int(math.floor(num_planes * reduction))
        self.trans3 = Transition(num_planes, out_planes)
        num_planes = out_planes

        self.dense4 = self._make_dense_layers(block, num_planes, nblocks[3])
        num_planes += nblocks[3] * growth_rate

        self.bn = nn.BatchNorm2d(num_planes)
        self.linear = nn.Linear(num_planes, num_classes)
        
        # Create features module for DataDAM Hook compatibility
        self.features = self._create_features_module()

    def _make_dense_layers(self, block, in_planes, nblock):
        layers = []
        for i in range(nblock):
            layers.append(block(in_planes, self.growth_rate))
            in_planes += self.growth_rate
        return nn.Sequential(*layers)
    
    def _create_features_module(self):
        """
        Create a Sequential container of all feature extraction layers.
        This enables DataDAM Loss to hook intermediate activations.
        
        The features module contains all layers from conv1 through dense4,
        allowing Hook-based activation collection for attention-based losses.
        """
        layers = [
            self.conv1,
            self.dense1,
            self.trans1,
            self.dense2,
            self.trans2,
            self.dense3,
            self.trans3,
            self.dense4,
        ]
        return nn.Sequential(*layers)

    def forward(self, x, return_features: bool = False):
        out = self.conv1(x)
        out = self.trans1(self.dense1(out))
        out = self.trans2(self.dense2(out))
        out = self.trans3(self.dense3(out))
        out = self.dense4(out)
        # 使用自适应平均池化替换固定大小的池化，确保输出为1x1
        feat = F.adaptive_avg_pool2d(F.relu(self.bn(out)), (1, 1))
        feat = feat.view(feat.size(0), -1)
        logit = self.linear(feat)
        if return_features:
            return logit, feat
        return logit
    
    def embed(self, x):
        """
        Extract feature embeddings from the input.
        
        Args:
            x: Input tensor [B, C, H, W]
        
        Returns:
            Feature embeddings [B, num_planes] after global average pooling
        """
        out = self.features(x)
        feat = F.adaptive_avg_pool2d(F.relu(self.bn(out)), (1, 1))
        feat = feat.view(feat.size(0), -1)
        return feat


def DenseNet121(nclass, in_channels=3):
    return DenseNet(Bottleneck, [6, 12, 24, 16], growth_rate=32, num_classes=nclass, in_channels=in_channels)


def DenseNet169(nclass, in_channels=3):
    return DenseNet(Bottleneck, [6, 12, 32, 32], growth_rate=32, num_classes=nclass, in_channels=in_channels)


def DenseNet201(nclass, in_channels=3):
    return DenseNet(Bottleneck, [6, 12, 48, 32], growth_rate=32, num_classes=nclass, in_channels=in_channels)


def DenseNet161(nclass, in_channels=3):
    return DenseNet(Bottleneck, [6, 12, 36, 24], growth_rate=48, num_classes=nclass, in_channels=in_channels)



