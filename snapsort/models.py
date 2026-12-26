"""Step 4: the three model families taught in the course.

Every model takes a float tensor of shape (N, 3, 32, 32) with values in [0, 1].
Normalisation and resizing live inside the model, so training, testing and the
browser demo cannot drift apart.
"""
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import resnet18

CIFAR_MEAN, CIFAR_STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


class Normalize(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


class ANN(nn.Module):
    """The course's 'Complete Program': Flatten, Dense(128), Dense(10)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            Normalize(CIFAR_MEAN, CIFAR_STD), nn.Flatten(),
            nn.Linear(3 * 32 * 32, 128), nn.ReLU(), nn.Linear(128, 10))

    def forward(self, x):
        return self.net(x)


class CamModel(nn.Module):
    """Conv features -> global average pool -> one linear layer.

    That shape gives an exact class activation map (Zhou et al., 2016): the class
    score is the average of the map plus a bias, so the heatmap is the model's
    real evidence rather than an approximation.
    """

    def features(self, x):
        raise NotImplementedError

    def forward(self, x):
        return self.fc(self.dropout(self.features(x).mean(dim=(2, 3))))

    def forward_with_cam(self, x):
        f = self.features(x)
        cam = F.conv2d(f, self.fc.weight[:, :, None, None])
        return self.fc(f.mean(dim=(2, 3))), cam


class CNN(CamModel):
    """The course's Conv/Pool stack, with batch norm, dropout and a third block."""

    def __init__(self, widths=(32, 64, 128), dropout=0.2):
        super().__init__()
        layers, c_in = [Normalize(CIFAR_MEAN, CIFAR_STD)], 3
        for i, c in enumerate(widths):
            for a in (c_in, c):
                layers += [nn.Conv2d(a, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU()]
            if i < len(widths) - 1:
                layers.append(nn.MaxPool2d(2))
            c_in = c
        self.body = nn.Sequential(*layers)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(c_in, 10)

    def features(self, x):
        return self.body(x)


class TransferResNet(CamModel):
    """ResNet-18 pretrained on ImageNet, fine-tuned end to end on CIFAR-10."""

    def __init__(self, size=128, weights_path=None):
        super().__init__()
        net = resnet18()
        if weights_path:
            net.load_state_dict(torch.load(weights_path, weights_only=True))
        self.size = size
        self.norm = Normalize(IMAGENET_MEAN, IMAGENET_STD)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool)
        self.stages = nn.Sequential(net.layer1, net.layer2, net.layer3, net.layer4)
        self.dropout = nn.Dropout(0.2)
        self.fc = nn.Linear(512, 10)

    def features(self, x):
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        return self.stages(self.stem(self.norm(x)))


def build(name: str, size: int = 128, weights_path=None) -> nn.Module:
    if name == "ann":
        return ANN()
    if name == "cnn":
        return CNN()
    if name == "resnet18":
        return TransferResNet(size, weights_path)
    raise ValueError(f"unknown model {name!r}")
