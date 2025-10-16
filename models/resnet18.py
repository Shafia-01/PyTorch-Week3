# code/resnet18.py
"""
ResNet-18 implementation (from scratch) adapted for CIFAR-10 (32x32 images).
Uses only torch.nn primitives (Conv2d, BatchNorm2d, Linear, etc.).
Reference: He et al., "Deep Residual Learning for Image Recognition" (2015).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Type, Callable, Optional


class BasicBlock(nn.Module):
    """
    Basic residual block used in ResNet-18/34.
    Structure:
        conv3x3 -> BN -> ReLU -> conv3x3 -> BN
    Shortcut:
        - identity when in_channels == out_channels and stride == 1
        - projection 1x1 conv otherwise
    """
    expansion = 1  # for BasicBlock expansion factor is 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1, downsample: Optional[nn.Module] = None):
        super().__init__()
        # first conv (3x3)
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        # second conv (3x3)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1,
                               padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        # downsample/projection if needed
        self.downsample = downsample
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class ResNet(nn.Module):
    """
    ResNet model class that can create ResNet-18 configuration.
    Adapted for CIFAR: uses a 3x3 conv with stride=1 as the first layer and no maxpool.
    """

    def __init__(self, block: Type[BasicBlock], layers: list[int], num_classes: int = 10, zero_init_residual: bool = False):
        """
        Args:
            block: block class (BasicBlock)
            layers: list with number of blocks in each of 4 layers, e.g., [2,2,2,2] for ResNet-18
            num_classes: number of final classes
            zero_init_residual: if True, zero-initialize the last BN in each residual branch (improves training stability)
        """
        super().__init__()
        self.in_planes = 64

        # CIFAR first conv: 3x3, stride=1, padding=1 (no maxpool)
        self.conv1 = nn.Conv2d(3, self.in_planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(self.in_planes)
        self.relu = nn.ReLU(inplace=True)

        # layers: each _make_layer creates a sequence of residual blocks
        self.layer1 = self._make_layer(block, 64, layers[0], stride=1)   # 32x32
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)  # 16x16
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)  # 8x8
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)  # 4x4

        # global average pooling and linear head
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        # weight initialization
        self._initialize_weights(zero_init_residual)

    def _make_layer(self, block: Type[BasicBlock], planes: int, blocks: int, stride: int = 1):
        """
        Build one stage (stack) with `blocks` basic blocks.
        If stride != 1 or in_planes != planes * expansion, create a projection downsample.
        """
        downsample = None
        if stride != 1 or self.in_planes != planes * block.expansion:
            # 1x1 conv projection to match dimensions
            downsample = nn.Sequential(
                nn.Conv2d(self.in_planes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        # first block may downsample
        layers.append(block(self.in_planes, planes, stride=stride, downsample=downsample))
        self.in_planes = planes * block.expansion
        # remaining blocks
        for _ in range(1, blocks):
            layers.append(block(self.in_planes, planes))

        return nn.Sequential(*layers)

    def _initialize_weights(self, zero_init_residual: bool):
        # Kaiming normal for convs, ones for BN weight, zeros for BN bias
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # Optionally zero-initialize the last BN in each residual branch
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    def forward(self, x):
        # input x shape: (B,3,32,32)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)

        x = self.layer1(x)  # -> (B,64,32,32)
        x = self.layer2(x)  # -> (B,128,16,16)
        x = self.layer3(x)  # -> (B,256,8,8)
        x = self.layer4(x)  # -> (B,512,4,4)

        x = self.avgpool(x)  # -> (B,512,1,1)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


def resnet18(num_classes: int = 10, zero_init_residual: bool = False) -> ResNet:
    """Helper to create ResNet-18"""
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes, zero_init_residual=zero_init_residual)


if __name__ == "__main__":
    # quick smoke test
    model = resnet18(num_classes=10)
    print(model)
    x = torch.randn(4, 3, 32, 32)
    y = model(x)
    print("Output shape:", y.shape)  # expect (4, 10)
    # parameter count
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Total params: {n_params:,}")
