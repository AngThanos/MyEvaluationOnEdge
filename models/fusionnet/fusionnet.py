import torch.nn as nn
from einops.layers.torch import Reduce

from src.models.fusionnet.proposed_module import (
    Proposed_FusionBlock,
    Serial_FusionBlock,
)
from src.models.fusionnet.vanilla_module import (
    Vanilla_FusionBlock,
    Vanilla_FusionBlock_Proposed_MetaFormer,
    Vanilla_FusionBlock_Proposed_ShuffleBlock,
    Vanilla_ShuffleBlock_Downsampling,
)


class Proposed_FusionNet(nn.Module):
    def __init__(self, dim_image, num_class, dim_init, window_size, num_head, depth):
        super(Proposed_FusionNet, self).__init__()

        hidden_dim = (dim_image + dim_init) // 2
        self.ConvBnReLU1 = nn.Sequential(
            nn.Conv2d(dim_image, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(),
        )

        self.MaxPool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.ConvBnReLU2 = nn.Sequential(
            nn.Conv2d(hidden_dim, dim_init, kernel_size=3, padding=1),
            nn.BatchNorm2d(dim_init),
            nn.ReLU(),
        )

        module_list = []
        dim = dim_init
        ws = window_size
        nh = num_head
        for _ in range(depth):
            module_list.append(Vanilla_ShuffleBlock_Downsampling(dim))
            dim *= 2

            module_list.append(Proposed_FusionBlock(dim, ws, nh))
            ws //= 2

        self.fusion_stage = nn.Sequential(*module_list)

        last_dim = dim_init * 2**depth
        self.classifier = nn.Sequential(
            nn.Flatten(-2),
            Reduce("B C N -> B C", "mean"),
            nn.Linear(last_dim, num_class),
        )

    def forward(self, x):
        x = self.ConvBnReLU1(x)
        x = self.MaxPool(x)
        x = self.ConvBnReLU2(x)

        x = self.fusion_stage(x)
        x = self.classifier(x)

        return x


class Vanilla_FusionNet_ShfBlk(nn.Module):
    def __init__(self, dim_image, num_class, dim_init, window_size, num_head, depth):
        super(Vanilla_FusionNet_ShfBlk, self).__init__()

        hidden_dim = (dim_image + dim_init) // 2
        self.ConvBnReLU1 = nn.Sequential(
            nn.Conv2d(dim_image, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(),
        )

        self.MaxPool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.ConvBnReLU2 = nn.Sequential(
            nn.Conv2d(hidden_dim, dim_init, kernel_size=3, padding=1),
            nn.BatchNorm2d(dim_init),
            nn.ReLU(),
        )

        module_list = []
        dim = dim_init
        ws = window_size
        nh = num_head
        for _ in range(depth):
            module_list.append(Vanilla_ShuffleBlock_Downsampling(dim))
            dim *= 2

            module_list.append(Vanilla_FusionBlock_Proposed_ShuffleBlock(dim, ws, nh))
            ws //= 2

        self.fusion_stage = nn.Sequential(*module_list)

        last_dim = dim_init * 2**depth
        self.classifier = nn.Sequential(
            nn.Flatten(-2),
            Reduce("B C N -> B C", "mean"),
            nn.Linear(last_dim, num_class),
        )

    def forward(self, x):
        x = self.ConvBnReLU1(x)
        x = self.MaxPool(x)
        x = self.ConvBnReLU2(x)

        x = self.fusion_stage(x)
        x = self.classifier(x)

        return x


class Vanilla_FusionNet_MetFor(nn.Module):
    def __init__(self, dim_image, num_class, dim_init, window_size, num_head, depth):
        super(Vanilla_FusionNet_MetFor, self).__init__()

        hidden_dim = (dim_image + dim_init) // 2
        self.ConvBnReLU1 = nn.Sequential(
            nn.Conv2d(dim_image, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(),
        )

        self.MaxPool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.ConvBnReLU2 = nn.Sequential(
            nn.Conv2d(hidden_dim, dim_init, kernel_size=3, padding=1),
            nn.BatchNorm2d(dim_init),
            nn.ReLU(),
        )

        module_list = []
        dim = dim_init
        ws = window_size
        nh = num_head
        for _ in range(depth):
            module_list.append(Vanilla_ShuffleBlock_Downsampling(dim))
            dim *= 2

            module_list.append(Vanilla_FusionBlock_Proposed_MetaFormer(dim, ws, nh))
            ws //= 2

        self.fusion_stage = nn.Sequential(*module_list)

        last_dim = dim_init * 2**depth
        self.classifier = nn.Sequential(
            nn.Flatten(-2),
            Reduce("B C N -> B C", "mean"),
            nn.Linear(last_dim, num_class),
        )

    def forward(self, x):
        x = self.ConvBnReLU1(x)
        x = self.MaxPool(x)
        x = self.ConvBnReLU2(x)

        x = self.fusion_stage(x)
        x = self.classifier(x)

        return x


class Vanilla_FusionNet(nn.Module):
    def __init__(self, dim_image, num_class, dim_init, window_size, num_head, depth):
        super(Vanilla_FusionNet, self).__init__()

        hidden_dim = (dim_image + dim_init) // 2
        self.ConvBnReLU1 = nn.Sequential(
            nn.Conv2d(dim_image, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(),
        )

        self.MaxPool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.ConvBnReLU2 = nn.Sequential(
            nn.Conv2d(hidden_dim, dim_init, kernel_size=3, padding=1),
            nn.BatchNorm2d(dim_init),
            nn.ReLU(),
        )

        module_list = []
        dim = dim_init
        ws = window_size
        nh = num_head
        for _ in range(depth):
            module_list.append(Vanilla_ShuffleBlock_Downsampling(dim))
            dim *= 2

            module_list.append(Vanilla_FusionBlock(dim, ws, nh))
            ws //= 2

        self.fusion_stage = nn.Sequential(*module_list)

        last_dim = dim_init * 2**depth
        self.classifier = nn.Sequential(
            nn.Flatten(-2),
            Reduce("B C N -> B C", "mean"),
            nn.Linear(last_dim, num_class),
        )

    def forward(self, x):
        x = self.ConvBnReLU1(x)
        x = self.MaxPool(x)
        x = self.ConvBnReLU2(x)

        x = self.fusion_stage(x)
        x = self.classifier(x)

        return x


class Serial_FusionNet(nn.Module):
    def __init__(self, dim_image, num_class, dim_init, window_size, num_head, depth):
        super(Serial_FusionNet, self).__init__()

        hidden_dim = (dim_image + dim_init) // 2
        self.ConvBnReLU1 = nn.Sequential(
            nn.Conv2d(dim_image, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(),
        )

        self.MaxPool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.ConvBnReLU2 = nn.Sequential(
            nn.Conv2d(hidden_dim, dim_init, kernel_size=3, padding=1),
            nn.BatchNorm2d(dim_init),
            nn.ReLU(),
        )

        module_list = []
        dim = dim_init
        ws = window_size
        nh = num_head
        for _ in range(depth):
            module_list.append(Vanilla_ShuffleBlock_Downsampling(dim))
            dim *= 2

            module_list.append(Serial_FusionBlock(dim, ws, nh))
            ws //= 2

        self.fusion_stage = nn.Sequential(*module_list)

        last_dim = dim_init * 2**depth
        self.classifier = nn.Sequential(
            nn.Flatten(-2),
            Reduce("B C N -> B C", "mean"),
            nn.Linear(last_dim, num_class),
        )

    def forward(self, x):
        x = self.ConvBnReLU1(x)
        x = self.MaxPool(x)
        x = self.ConvBnReLU2(x)

        x = self.fusion_stage(x)
        x = self.classifier(x)

        return x
