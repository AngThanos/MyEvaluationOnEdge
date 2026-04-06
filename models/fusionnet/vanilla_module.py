import torch
import torch.nn as nn
from einops import rearrange, repeat

from src.models.fusionnet.base_layer import MLP, DwConvBn, PwConvBnReLU
from src.models.fusionnet.helper import shuffle_channel
from src.models.fusionnet.proposed_module import Proposed_MetaFormer, Proposed_ShuffleBlock


class Vanilla_ShuffleBlock(nn.Module):
    def __init__(self, dim_in):
        super(Vanilla_ShuffleBlock, self).__init__()

        branch_dim = dim_in // 2
        self.right_branch = nn.Sequential(
            PwConvBnReLU(branch_dim, branch_dim),
            DwConvBn(branch_dim, 3),
            PwConvBnReLU(branch_dim, branch_dim),
        )

    def forward(self, x):
        left, right = torch.chunk(x, 2, dim=1)

        out = torch.cat((left, self.right_branch(right)), dim=1)
        out = shuffle_channel(out)

        return out


class Vanilla_ShuffleBlock_Downsampling(nn.Module):
    def __init__(self, dim_in):
        super(Vanilla_ShuffleBlock_Downsampling, self).__init__()

        self.left_branch = nn.Sequential(
            DwConvBn(dim_in, 3, 2),
            PwConvBnReLU(dim_in, dim_in),
        )
        self.right_branch = nn.Sequential(
            PwConvBnReLU(dim_in, dim_in),
            DwConvBn(dim_in, 3, 2),
            PwConvBnReLU(dim_in, dim_in),
        )

    def forward(self, x):
        out = torch.cat((self.left_branch(x), self.right_branch(x)), dim=1)
        out = shuffle_channel(out)

        return out


class Vanilla_SepAttBlock(nn.Module):
    def __init__(self, window_size, window_dim, num_head):
        super(Vanilla_SepAttBlock, self).__init__()

        dim_head = window_dim // num_head
        self.num_head = num_head
        self.window_size = window_size
        self.scale = dim_head**-0.5
        self.softmax = nn.Softmax(dim=-1)

        self.input_bn = nn.BatchNorm2d(window_dim)
        self.window_tokens = nn.Parameter(torch.randn(window_dim))

        self.qkv_DSA = nn.Conv2d(window_dim, window_dim * 3, kernel_size=1, bias=False, groups=window_dim)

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

        q_DSA, k_DSA, v_DSA = self.qkv_DSA(x).chunk(3, dim=1)
        q_DSA, k_DSA, v_DSA = map(
            lambda i: rearrange(i, "B (Hn Hd) Wn Ws -> B Wn Hn Ws Hd", Hn=self.num_head),
            (q_DSA, k_DSA, v_DSA),
        )
        attention_map_DSA = (q_DSA @ k_DSA.transpose(-2, -1)) * self.scale
        attention_DSA = self.softmax(attention_map_DSA) @ v_DSA

        attention_DSA = x + rearrange(attention_DSA, "B Wn Hn Ws Hd -> B (Hn Hd) Wn Ws")

        window_token_map, windowed_feature_map = attention_DSA[:, :, :, 0], attention_DSA[:, :, :, 1:]

        if windowed_feature_map.shape[-1] == 1:
            out = rearrange(
                windowed_feature_map,
                "B C (H W) (WsH WsW) -> B C (H WsH) (W WsW)",
                H=H // self.window_size,
                WsH=self.window_size,
            )
            return out

        q_PSA, k_PSA = self.qk_PSA(window_token_map).chunk(2, dim=1)
        q_PSA, k_PSA = map(
            lambda i: rearrange(i, "B (Hn Hd) Wn -> B Hn Wn Hd", Hn=self.num_head),
            (q_PSA, k_PSA),
        )
        vPSA = rearrange(windowed_feature_map, "B (Hn Hd) Wn Ws  -> B Hn Wn (Ws Hd)", Hn=self.num_head)

        attentionMapPSA = (q_PSA @ k_PSA.transpose(-2, -1)) * self.scale
        attentionPSA = self.softmax(attentionMapPSA) @ vPSA

        attentionPSA = windowed_feature_map + rearrange(
            attentionPSA,
            "B Hn Wn (Ws Hd) -> B (Hn Hd) Wn Ws",
            Ws=self.window_size**2,
        )

        out = rearrange(
            attentionPSA,
            "B C (H W) (WsH WsW) -> B C (H WsH) (W WsW)",
            H=H // self.window_size,
            WsH=self.window_size,
        )

        return out


class Vannila_MetaFormer(nn.Module):
    def __init__(self, img_dim, window_size, num_head):
        super(Vannila_MetaFormer, self).__init__()

        self.Attention = Vanilla_SepAttBlock(
            window_size,
            img_dim,
            num_head,
        )
        self.MLP = MLP(img_dim)

    def forward(self, x):
        x = x + self.Attention(x)
        x = x + self.MLP(x)

        return x


class Vanilla_FusionBlock(nn.Module):
    def __init__(self, dim, window_size, num_head):
        super(Vanilla_FusionBlock, self).__init__()

        self.shuffle_stage = nn.Sequential(
            Vanilla_ShuffleBlock(dim // 2),
            Vanilla_ShuffleBlock(dim // 2),
        )
        self.sep_stage = Vannila_MetaFormer(dim // 2, window_size, num_head)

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


class Vanilla_FusionBlock_Proposed_ShuffleBlock(nn.Module):
    def __init__(self, dim, window_size, num_head):
        super(Vanilla_FusionBlock_Proposed_ShuffleBlock, self).__init__()

        self.shuffle_stage = nn.Sequential(
            Proposed_ShuffleBlock(dim // 2),
            Proposed_ShuffleBlock(dim // 2),
        )
        self.sep_stage = Vannila_MetaFormer(dim // 2, window_size, num_head)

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


class Vanilla_FusionBlock_Proposed_MetaFormer(nn.Module):
    def __init__(self, dim, window_size, num_head):
        super(Vanilla_FusionBlock_Proposed_MetaFormer, self).__init__()

        self.shuffle_stage = nn.Sequential(
            Vanilla_ShuffleBlock(dim // 2),
            Vanilla_ShuffleBlock(dim // 2),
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
