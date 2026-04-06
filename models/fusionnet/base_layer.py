import torch.nn as nn


class DwConvBn(nn.Module):
    def __init__(self, dim_in, kernel_size, stride=1, padding=1, dilation=1):
        super(DwConvBn, self).__init__()

        self.Conv = nn.Conv2d(
            in_channels=dim_in,
            out_channels=dim_in,
            kernel_size=kernel_size,
            groups=dim_in,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=False,
        )
        self.Bn = nn.BatchNorm2d(dim_in)

    def forward(self, x):
        x = self.Conv(x)
        x = self.Bn(x)

        return x


class PwConvBnReLU(nn.Module):
    def __init__(self, dim_in, dim_out, groups=1, stride=1, padding=0, dilation=1):
        super(PwConvBnReLU, self).__init__()

        self.Conv = nn.Conv2d(
            in_channels=dim_in,
            out_channels=dim_out,
            kernel_size=1,
            groups=groups,
            stride=stride,
            padding=padding,
            dilation=dilation,
            bias=False,
        )
        self.Bn = nn.BatchNorm2d(dim_out)
        self.ReLU = nn.ReLU()

    def forward(self, x):
        x = self.Conv(x)
        x = self.Bn(x)
        x = self.ReLU(x)

        return x


class MLP(nn.Module):
    def __init__(self, dim):
        super(MLP, self).__init__()

        hidden_dim = dim * 2

        self.dense1 = nn.Conv2d(dim, hidden_dim, 1)
        self.BnReLU = nn.Sequential(nn.BatchNorm2d(hidden_dim), nn.ReLU())
        self.dense2 = nn.Conv2d(hidden_dim, dim, 1)

    def forward(self, x):
        x = self.dense1(x)
        x = self.BnReLU(x)
        x = self.dense2(x)

        return x
