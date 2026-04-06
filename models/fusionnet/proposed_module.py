import torch
import torch.nn as nn
from einops import rearrange, repeat
from torchvision.ops import SqueezeExcitation

from src.models.fusionnet.base_layer import MLP, DwConvBn, PwConvBnReLU
from src.models.fusionnet.helper import shuffle_channel


class Proposed_ShuffleBlock(nn.Module):
    def __init__(self, dim):
        super(Proposed_ShuffleBlock, self).__init__()

        branchDim = dim // 2

        self.left_branch = nn.MaxPool2d(3, 1, 1)
        self.rightBranch = nn.Sequential(
            DwConvBn(branchDim, 3),
            PwConvBnReLU(branchDim, branchDim),
        )

    def forward(self, x):
        left, right = torch.chunk(x, 2, dim=1)

        out = torch.cat((self.left_branch(left), self.rightBranch(right)), dim=1)
        out = shuffle_channel(out)

        return out


class Proposed_SepAttBlock(nn.Module):
    def __init__(self, window_size, window_dim, num_head):
        super(Proposed_SepAttBlock, self).__init__()

        dim_head = window_dim // num_head
        self.num_head = num_head
        self.window_size = window_size
        self.scale = dim_head**-0.5
        self.softmax = nn.Softmax(dim=-1)

        self.input_bn = nn.BatchNorm2d(window_dim)
        self.window_tokens = nn.Parameter(torch.randn(window_dim))

        self.SE = SqueezeExcitation(window_dim, window_dim * 2, nn.ReLU)

        self.qk_PSA = nn.Sequential(
            nn.BatchNorm1d(window_dim),
            nn.ReLU(),
            nn.Conv1d(window_dim, window_dim * 2, kernel_size=1, bias=False, groups=window_dim),
        )

    def forward(self, x) -> None:
        H = x.shape[2]

        x = rearrange(
            x,
            "B C (H WsH) (W WsW) -> B C (H W) (WsH WsW)",
            WsH=self.window_size,
            WsW=self.window_size,
        )
        x = self.input_bn(x)

        window_token = repeat(self.window_tokens, "C -> B C Wn 1", B=x.shape[0], Wn=x.shape[2])
        x = torch.cat((window_token, x), dim=-1)

        channel_attention = self.SE(x)

        window_token_map, windowed_feature_map = channel_attention[:, :, :, 0], channel_attention[:, :, :, 1:]

        if windowed_feature_map.shape[-1] == 1:
            out = rearrange(
                windowed_feature_map,
                "B C (H W) (WsH WsW) -> B C (H WsH) (W WsW)",
                H=H // self.window_size,
                WsH=self.window_size,
            )
            return out

        q, k = self.qk_PSA(window_token_map).chunk(2, dim=1)
        q, k = map(
            lambda i: rearrange(i, "B (Hn Hd) Wn -> B Hn Wn Hd", Hn=self.num_head),
            (q, k),
        )
        v = rearrange(
            windowed_feature_map,
            "B (Hn Hd) Wn Ws  -> B Hn Wn (Ws Hd)",
            Hn=self.num_head,
        )

        attention_map = (q @ k.transpose(-2, -1)) * self.scale
        attention = self.softmax(attention_map) @ v

        attention = windowed_feature_map + rearrange(
            attention,
            "B Hn Wn (Ws Hd) -> B (Hn Hd) Wn Ws",
            Ws=self.window_size**2,
        )

        out = rearrange(
            attention,
            "B C (H W) (WsH WsW) -> B C (H WsH) (W WsW)",
            H=H // self.window_size,
            WsH=self.window_size,
        )

        return out


class Proposed_MetaFormer(nn.Module):
    def __init__(self, img_dim, window_size, num_head):
        super(Proposed_MetaFormer, self).__init__()

        self.Attention = Proposed_SepAttBlock(
            window_size,
            img_dim,
            num_head,
        )
        self.MLP = MLP(img_dim)

    def forward(self, x):
        x = x + self.Attention(x)
        x = x + self.MLP(x)

        return x


class Proposed_FusionBlock(nn.Module):
    def __init__(self, dim, window_size, num_head):
        super(Proposed_FusionBlock, self).__init__()

        self.shuffle_stage = nn.Sequential(
            Proposed_ShuffleBlock(dim // 2),
            Proposed_ShuffleBlock(dim // 2),
        )
        self.sep_stage = Proposed_MetaFormer(dim // 2, window_size, num_head)

        self.PwConvBnReLU = PwConvBnReLU(dim // 2, dim)

        self.DwConvBn1 = DwConvBn(dim // 2, 3)
        self.DwConvBn2 = DwConvBn(dim // 2, 3)

        self.maxPool = nn.MaxPool2d(kernel_size=3, padding=1, stride=1)

    def forward(self, x):
        identity = x
        x_shuffle, x_sep = torch.chunk(x, 2, dim=1)

        shuffle_stage = self.shuffle_stage(x_shuffle)
        shuffle1, shuffle2 = torch.chunk(shuffle_stage, 2, dim=1)

        sep_stage = self.sep_stage(x_sep)
        sep1, sep2 = torch.chunk(sep_stage, 2, dim=1)

        fusion1 = torch.cat((shuffle1, sep2), dim=1)
        fusion1 = self.DwConvBn1(fusion1)

        fusion2 = torch.cat((sep1, shuffle2), dim=1)
        fusion2 = self.DwConvBn2(fusion2)

        out = self.PwConvBnReLU(fusion1 + fusion2)
        out = self.maxPool(out) + identity

        return out


class Serial_FusionBlock(nn.Module):
    def __init__(self, dim, window_size, num_head):
        super(Serial_FusionBlock, self).__init__()

        self.PwConvBnReLU1 = PwConvBnReLU(dim, dim // 2)

        self.serial_stage = nn.Sequential(
            Proposed_ShuffleBlock(dim // 2),
            Proposed_MetaFormer(dim // 2, window_size, num_head),
            Proposed_ShuffleBlock(dim // 2),
        )

        self.DwConvBn = DwConvBn(dim // 2, 3)
        self.PwConvBnReLU2 = PwConvBnReLU(dim // 2, dim)

        self.MaxPool = nn.MaxPool2d(kernel_size=3, padding=1, stride=1)

    def forward(self, x):
        identity = x

        x = self.PwConvBnReLU1(x)

        x = self.serial_stage(x)

        x = self.DwConvBn(x)
        x = self.PwConvBnReLU2(x)

        x = self.MaxPool(x) + identity

        return x
