# ====Proposed design====
from src.models.fusionnet.fusionnet import (
    Proposed_FusionNet,
    Serial_FusionNet,
    Vanilla_FusionNet,
    Vanilla_FusionNet_MetFor,
    Vanilla_FusionNet_ShfBlk,
)


def fusionnet_ti(dim_img, num_class):
    model = Proposed_FusionNet(
        dim_img,
        num_class,
        44,
        4,
        4,
        3,
    )

    return model


def fusionnet_b(dim_img, num_class):
    model = Proposed_FusionNet(
        dim_img,
        num_class,
        88,
        4,
        4,
        3,
    )

    return model


# ====Vanilla design====
def vanilla_fusionnet_b(dim_img, num_class):
    model = Vanilla_FusionNet(
        dim_img,
        num_class,
        88,
        4,
        4,
        3,
    )

    return model


# ====Serial design====
def serial_fusionnet_b(dim_img, num_class):
    model = Serial_FusionNet(
        dim_img,
        num_class,
        88,
        4,
        4,
        3,
    )

    return model


# Ablation study
def vanilla_fusionnet_shfblk(dim_img, num_class):
    model = Vanilla_FusionNet_ShfBlk(
        dim_img,
        num_class,
        88,
        4,
        4,
        3,
    )

    return model


def vanilla_fusionnet_metfor(dim_img, num_class):
    model = Vanilla_FusionNet_MetFor(
        dim_img,
        num_class,
        88,
        4,
        4,
        3,
    )

    return model
