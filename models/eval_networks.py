"""
eval_networks.py — exp-sys 兼容的下游评估网络架构集合

本模块内联 exp-sys/core/networks.py 中 get_network() 所支持的全部六种架构，
使 d2_nl 评估阶段可直接实例化与 exp-sys 下游评估完全一致的网络结构，
无需跨 repo 导入。

支持的架构（与 exp-sys get_network() 精确对应）：
    ConvNet / ConvIN / SimpleCNN / AlexNet / VGG11 / ResNet18
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Swish 激活
# ---------------------------------------------------------------------------
class Swish(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x * torch.sigmoid(x)


# ---------------------------------------------------------------------------
# ConvNet
# ---------------------------------------------------------------------------
class ConvNet(nn.Module):
    """
    与 exp-sys core/networks.py ConvNet 完全一致：
    - conv 块结束后接 AdaptiveAvgPool2d((1,1))（全局平均池化）
    - classifier 输入固定为 net_width（与 im_size 无关）
    - 支持 COVID(1×112×112)、PathMNIST(3×28×28)、exp-sys 32×32 等任意输入尺寸
    """

    def __init__(self, channel, num_classes, net_width, net_depth,
                 net_act, net_norm, net_pooling, im_size=(32, 32)):
        super().__init__()
        self.features, shape_feat = self._make_layers(
            channel, net_width, net_depth, net_norm, net_act, net_pooling, im_size
        )
        # 全局平均池化后特征维度 = net_width，与 d2_nl/models/convnet.py 一致
        self.net_width = net_width
        self.classifier = nn.Linear(net_width, num_classes)

    def forward(self, x):
        out = self.features(x)
        out = F.adaptive_avg_pool2d(out, (1, 1))
        out = out.view(out.size(0), -1)
        return self.classifier(out)

    def embed(self, x):
        out = self.features(x)
        out = F.adaptive_avg_pool2d(out, (1, 1))
        return out.view(out.size(0), -1)

    # ------------------------------------------------------------------
    def _get_activation(self, net_act):
        if net_act == 'sigmoid':    return nn.Sigmoid()
        if net_act == 'relu':       return nn.ReLU(inplace=True)
        if net_act == 'leakyrelu':  return nn.LeakyReLU(negative_slope=0.01)
        if net_act == 'swish':      return Swish()
        raise ValueError(f'Unknown activation: {net_act}')

    def _get_pooling(self, net_pooling):
        if net_pooling == 'maxpooling': return nn.MaxPool2d(kernel_size=2, stride=2)
        if net_pooling == 'avgpooling': return nn.AvgPool2d(kernel_size=2, stride=2)
        if net_pooling == 'none':       return None
        raise ValueError(f'Unknown pooling: {net_pooling}')

    def _get_normlayer(self, net_norm, shape_feat):
        if net_norm == 'batchnorm':    return nn.BatchNorm2d(shape_feat[0], affine=True)
        if net_norm == 'layernorm':    return nn.LayerNorm(shape_feat, elementwise_affine=True)
        if net_norm == 'instancenorm': return nn.GroupNorm(shape_feat[0], shape_feat[0], affine=True)
        if net_norm == 'groupnorm':    return nn.GroupNorm(4, shape_feat[0], affine=True)
        if net_norm == 'none':         return None
        raise ValueError(f'Unknown norm: {net_norm}')

    def _make_layers(self, channel, net_width, net_depth, net_norm,
                     net_act, net_pooling, im_size):
        layers = []
        in_channels = channel
        # 注意：不对 im_size 做任何预处理（原 im_size==28→32 的 hack 在
        # COVID(1×112×112) 和 PathMNIST(3×28×28) 两种输入下均会产生
        # shape_feat 与实际输出尺寸不一致的问题，此处移除）。
        for d in range(net_depth):
            layers.append(nn.Conv2d(
                in_channels, net_width, kernel_size=3,
                padding=3 if channel == 1 and d == 0 else 1,
            ))
            # norm layer：传入固定通道数 net_width，不依赖空间尺寸
            if net_norm != 'none':
                layers.append(self._get_normlayer(net_norm, [net_width, 1, 1]))
            layers.append(self._get_activation(net_act))
            in_channels = net_width
            pool = self._get_pooling(net_pooling)
            if pool is not None:
                layers.append(pool)
        # 全局平均池化：与 exp-sys core/networks.py 保持一致，
        # classifier in_features = net_width = 128。
        # 对于 exp-sys 32×32 标准输入（经 3 次 AvgPool2d →4×4），
        # AdaptiveAvgPool2d((1,1)) 仅进一步将 4×4 压缩为 1×1。
        layers.append(nn.AdaptiveAvgPool2d((1, 1)))
        shape_feat = [net_width, 1, 1]
        return nn.Sequential(*layers), shape_feat


# ---------------------------------------------------------------------------
# ConvIN — 强制 InstanceNorm 变体（Hop-TM 使用）
# ---------------------------------------------------------------------------
class ConvIN(nn.Module):
    """与 ConvNet 结构相同，但强制使用 InstanceNorm (GroupNorm(C,C))，不暴露 norm 参数。"""

    def __init__(self, channel, num_classes, net_width=128, net_depth=3, im_size=(32, 32)):
        super().__init__()
        self.features, shape_feat = self._make_layers(channel, net_width, net_depth, im_size)
        self.net_width = net_width
        self.classifier = nn.Linear(net_width, num_classes)

    def forward(self, x):
        out = self.features(x)
        out = F.adaptive_avg_pool2d(out, (1, 1))
        return self.classifier(out.view(out.size(0), -1))

    def embed(self, x):
        out = self.features(x)
        out = F.adaptive_avg_pool2d(out, (1, 1))
        return out.view(out.size(0), -1)

    def _make_layers(self, channel, net_width, net_depth, im_size):
        layers = []
        in_channels = channel
        for d in range(net_depth):
            layers.append(nn.Conv2d(
                in_channels, net_width, kernel_size=3,
                padding=3 if channel == 1 and d == 0 else 1,
            ))
            layers.append(nn.GroupNorm(net_width, net_width, affine=True))  # InstanceNorm
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.AvgPool2d(kernel_size=2, stride=2))
            in_channels = net_width
        # 全局平均池化，与 ConvNet 保持一致
        layers.append(nn.AdaptiveAvgPool2d((1, 1)))
        shape_feat = [net_width, 1, 1]
        return nn.Sequential(*layers), shape_feat


# ---------------------------------------------------------------------------
# AlexNet — 小 AlexNet 变体
# ---------------------------------------------------------------------------
class AlexNet(nn.Module):
    def __init__(self, channel, num_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(channel, 128, kernel_size=5, stride=1,
                      padding=4 if channel == 1 else 2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(128, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(192, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 192, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(192, 192, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((4, 4))
        self.fc = nn.Linear(192 * 4 * 4, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        return self.fc(x.reshape(x.size(0), -1))

    def embed(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        return x.reshape(x.size(0), -1)


# ---------------------------------------------------------------------------
# VGG
# ---------------------------------------------------------------------------
_VGG_CFG = {
    'VGG11': [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
    'VGG13': [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
    'VGG16': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512, 'M'],
    'VGG19': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M', 512, 512, 512, 512, 'M',
              512, 512, 512, 512, 'M'],
}


class VGG(nn.Module):
    def __init__(self, vgg_name, channel, num_classes, norm='instancenorm'):
        super().__init__()
        self.channel = channel
        self.features = self._make_layers(_VGG_CFG[vgg_name], norm)
        self.classifier = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x.view(x.size(0), -1))

    def embed(self, x):
        x = self.features(x)
        return x.view(x.size(0), -1)

    def _make_layers(self, cfg, norm):
        layers = []
        in_channels = self.channel
        for ic, v in enumerate(cfg):
            if v == 'M':
                layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            else:
                layers.extend([
                    nn.Conv2d(in_channels, v, kernel_size=3,
                              padding=3 if self.channel == 1 and ic == 0 else 1),
                    (nn.GroupNorm(v, v, affine=True)
                     if norm == 'instancenorm' else nn.BatchNorm2d(v)),
                    nn.ReLU(inplace=True),
                ])
                in_channels = v
        # 自适应全局平均池化，兼容 112×112 等非 32×32 输入
        layers.append(nn.AdaptiveAvgPool2d((1, 1)))
        return nn.Sequential(*layers)


def VGG11(channel, num_classes):
    """工厂函数，与 exp-sys get_network('VGG11', ...) 实例化的结构一致。"""
    return VGG('VGG11', channel, num_classes)


# ---------------------------------------------------------------------------
# ResNet — exp-sys 版（BasicBlock 内联 shortcut，默认 InstanceNorm）
# 注意：与 d2_nl/models/resnet.py 中基于 IntroBlock 的 ResNet 完全不同
# ---------------------------------------------------------------------------
class _BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, norm='instancenorm'):
        super().__init__()
        self.norm = norm
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = (nn.GroupNorm(planes, planes, affine=True)
                    if norm == 'instancenorm' else nn.BatchNorm2d(planes))
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = (nn.GroupNorm(planes, planes, affine=True)
                    if norm == 'instancenorm' else nn.BatchNorm2d(planes))
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, 1, stride=stride, bias=False),
                (nn.GroupNorm(self.expansion * planes, self.expansion * planes, affine=True)
                 if norm == 'instancenorm' else nn.BatchNorm2d(self.expansion * planes)),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out)


class _ResNet(nn.Module):
    def __init__(self, block, num_blocks, channel=3, num_classes=10, norm='instancenorm'):
        super().__init__()
        self.in_planes = 64
        self.norm = norm
        self.conv1 = nn.Conv2d(channel, 64, 3, stride=1, padding=1, bias=False)
        self.bn1 = (nn.GroupNorm(64, 64, affine=True)
                    if norm == 'instancenorm' else nn.BatchNorm2d(64))
        self.layer1 = self._make_layer(block, 64,  num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.classifier = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s, self.norm))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, (1, 1))
        out = out.view(out.size(0), -1)
        return self.classifier(out)

    def embed(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, (1, 1))
        return out.view(out.size(0), -1)


def ResNet18(channel, num_classes):
    """工厂函数，与 exp-sys get_network('ResNet18', ...) 实例化的结构一致。"""
    return _ResNet(_BasicBlock, [2, 2, 2, 2], channel=channel, num_classes=num_classes)


# ---------------------------------------------------------------------------
# SimpleCNN — 轻量三层 CNN（AdaptiveAvgPool，输出 128*4*4 = 2048 维）
# ---------------------------------------------------------------------------
class SimpleCNN(nn.Module):
    def __init__(self, in_channels=3, num_classes=4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Linear(128 * 4 * 4, num_classes)

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x.view(x.size(0), -1))

    def embed(self, x):
        x = self.features(x)
        return x.view(x.size(0), -1)


# ---------------------------------------------------------------------------
# get_network — 统一工厂，接口与 exp-sys get_network() 完全一致
# ---------------------------------------------------------------------------
#: exp-sys 下游评估支持的全部架构名（大小写敏感，精确匹配）
EXPSYS_ARCHS = frozenset({'ConvNet', 'ConvIN', 'SimpleCNN', 'AlexNet', 'VGG11', 'ResNet18'})


def get_network(model: str, input_channel: int, num_classes: int,
                im_size: tuple = (32, 32)) -> nn.Module:
    """
    统一网络工厂函数，接口与 exp-sys/core/networks.py::get_network() 完全一致。

    Args:
        model:         架构名，须为 EXPSYS_ARCHS 中之一（大小写敏感）
        input_channel: 输入通道数
        num_classes:   类别数
        im_size:       输入图像空间尺寸 (H, W)，影响 ConvNet/ConvIN 分类头维度

    Returns:
        nn.Module 实例（未 .to(device)）
    """
    if model == 'ConvNet':
        return ConvNet(input_channel, num_classes,
                       net_width=128, net_depth=3,
                       net_act='relu', net_norm='instancenorm',
                       net_pooling='avgpooling', im_size=im_size)
    elif model == 'ConvIN':
        return ConvIN(input_channel, num_classes,
                      net_width=128, net_depth=3, im_size=im_size)
    elif model == 'SimpleCNN':
        return SimpleCNN(in_channels=input_channel, num_classes=num_classes)
    elif model == 'AlexNet':
        return AlexNet(input_channel, num_classes)
    elif model == 'VGG11':
        return VGG11(input_channel, num_classes)
    elif model == 'ResNet18':
        return ResNet18(input_channel, num_classes)
    else:
        raise ValueError(
            f"Unknown eval arch: '{model}'. "
            f"Supported: {sorted(EXPSYS_ARCHS)}"
        )
