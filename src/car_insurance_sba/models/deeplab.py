import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights

class ASPPConv(nn.Sequential):
    def __init__(self, in_channels, out_channels, dilation):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True),
        )

class ASPP(nn.Module):
    def __init__(self, in_channels, out_channels=256, rates=(6, 12, 18)):
        super().__init__()
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)),
            *[ASPPConv(in_channels, out_channels, rate) for rate in rates],
            nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(in_channels, out_channels, 1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)),
        ])
        self.project = nn.Sequential(nn.Conv2d(out_channels * len(self.branches), out_channels, 1, bias=False), nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True), nn.Dropout(0.1))
    def forward(self, x):
        size = x.shape[-2:]
        outputs=[]
        for branch in self.branches:
            y=branch(x)
            if y.shape[-2:] != size: y=F.interpolate(y, size=size, mode="bilinear", align_corners=False)
            outputs.append(y)
        return self.project(torch.cat(outputs, dim=1))

class DeepLabV3Plus(nn.Module):
    """DeepLabV3+ style decoder using a ResNet-50 backbone and low-level skip features."""
    def __init__(self, num_classes=7, pretrained_backbone=False):
        super().__init__()
        weights = ResNet50_Weights.DEFAULT if pretrained_backbone else None
        backbone = resnet50(weights=weights)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.low_level = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.aspp = ASPP(2048, 256)
        self.low_project = nn.Sequential(nn.Conv2d(256, 48, 1, bias=False), nn.BatchNorm2d(48), nn.ReLU(inplace=True))
        self.decoder = nn.Sequential(
            nn.Conv2d(304, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1, bias=False), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Dropout(0.1), nn.Conv2d(256, num_classes, 1),
        )
    def forward(self, x):
        input_size=x.shape[-2:]
        x=self.stem(x)
        low=self.low_level(x)
        x=self.layer2(low); x=self.layer3(x); x=self.layer4(x)
        x=self.aspp(x)
        x=F.interpolate(x, size=low.shape[-2:], mode="bilinear", align_corners=False)
        x=torch.cat([x, self.low_project(low)], dim=1)
        x=self.decoder(x)
        return F.interpolate(x, size=input_size, mode="bilinear", align_corners=False)

def build_deeplabv3plus(num_classes: int = 7, pretrained_backbone: bool = False):
    return DeepLabV3Plus(num_classes=num_classes, pretrained_backbone=pretrained_backbone)
