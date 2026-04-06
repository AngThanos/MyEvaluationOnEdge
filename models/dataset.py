import random

import numpy as np
import pandas as pd
from albumentations import (
    CenterCrop,
    CoarseDropout,
    ColorJitter,
    Compose,
    Normalize,
    RandomResizedCrop,
    Resize,
    Sharpen,
    Transpose,
)
from albumentations.pytorch import ToTensorV2
import torch
from PIL import Image, ImageFile
from torch.utils.data import DataLoader, Dataset

from src.configs.config import IMG_SIZE, NUM_WORKER, PIN_MEMORY, TRAIN_BATCHSIZE, VALID_BATCHSIZE


ImageFile.LOAD_TRUNCATED_IMAGES = True


class CustomDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, transforms=None):
        super().__init__()
        self.dataframe = dataframe
        self.transforms = transforms

        self.images = self.dataframe["Image"].values
        self.labels = self.dataframe["ID"].values

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index: int):
        target = int(self.labels[index])
        img_path = self.images[index]

        with Image.open(img_path) as image:
            img = np.asarray(image.convert("RGB"))

        if self.transforms is not None:
            img = self.transforms(image=img)["image"]

        return img, target


def get_train_transforms():
    interpolation = [Image.NEAREST, Image.BILINEAR, Image.BICUBIC][1]
    augmentation_range = (0.0, 0.2)
    return Compose(
        [
            Resize(height=IMG_SIZE * 2, width=IMG_SIZE * 2, interpolation=interpolation),
            RandomResizedCrop(size=(IMG_SIZE, IMG_SIZE)),
            Sharpen(alpha=(1.0, 1.0), p=1.0),
            Transpose(p=0.01),
            ColorJitter(
                brightness=augmentation_range,
                contrast=augmentation_range,
                saturation=augmentation_range,
                hue=augmentation_range,
                p=0.01,
            ),
            Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
                max_pixel_value=255.0,
                p=1.0,
            ),
            CoarseDropout(p=0.01),
            ToTensorV2(p=1.0),
        ],
        p=1.0,
    )


def get_valid_transforms():
    interpolation = [Image.NEAREST, Image.BILINEAR, Image.BICUBIC][1]
    return Compose(
        [
            Resize(height=IMG_SIZE * 2, width=IMG_SIZE * 2, interpolation=interpolation),
            CenterCrop(IMG_SIZE, IMG_SIZE, p=1.0),
            Sharpen(alpha=(1.0, 1.0), p=1.0),
            Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
                max_pixel_value=255.0,
                p=1.0,
            ),
            ToTensorV2(p=1.0),
        ],
        p=1.0,
    )


def seed_worker(worker_id: int):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def data_loader_initialize(
    dataframe: pd.DataFrame,
    train_idx,
    valid_idx,
    seed: int,
    train_batch_size: int = TRAIN_BATCHSIZE,
    valid_batch_size: int = VALID_BATCHSIZE,
    num_workers: int = NUM_WORKER,
):
    train_dataframe = dataframe.iloc[train_idx].reset_index(drop=True)
    valid_dataframe = dataframe.iloc[valid_idx].reset_index(drop=True)

    train_dataset = CustomDataset(train_dataframe, transforms=get_train_transforms())
    valid_ds = CustomDataset(valid_dataframe, transforms=get_valid_transforms())

    train_generator = torch.Generator()
    train_generator.manual_seed(seed)
    valid_generator = torch.Generator()
    valid_generator.manual_seed(seed + 1)

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_batch_size,
        num_workers=num_workers,
        pin_memory=PIN_MEMORY,
        drop_last=len(train_dataset) >= train_batch_size,
        shuffle=True,
        worker_init_fn=seed_worker,
        generator=train_generator,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        valid_ds,
        batch_size=valid_batch_size,
        num_workers=num_workers,
        pin_memory=PIN_MEMORY,
        drop_last=False,
        shuffle=False,
        worker_init_fn=seed_worker,
        generator=valid_generator,
        persistent_workers=num_workers > 0,
    )
    return train_loader, val_loader
