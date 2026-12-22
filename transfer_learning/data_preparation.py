import os

import torch.utils.data
from torchvision import transforms, datasets

from transfer_learning.constants import (
    IMAGE_SIZE,
    ROTATION_SIZE,
    MEAN,
    STD,
    DATA_DIRECTORY,
    DATASET_SUBDIRECTORIES,
    COUNT_WORKERS,
    MAX_BATCH_SIZE,
)

data_transforms = {
    "train": transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(ROTATION_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    ),
    "val": transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    ),
    "test": transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    ),
}

datasets = {
    x: datasets.ImageFolder(os.path.join(DATA_DIRECTORY, x), data_transforms[x])
    for x in DATASET_SUBDIRECTORIES
}

dataloaders = {
    x: torch.utils.data.DataLoader(
        dataset=datasets[x],
        batch_size=MAX_BATCH_SIZE,
        shuffle=True,
        num_workers=COUNT_WORKERS,
    )
    for x in DATASET_SUBDIRECTORIES
}

dataset_sizes = {x: len(datasets[x]) for x in DATASET_SUBDIRECTORIES}

classes_labels = datasets["train"].classes

device = (
    getattr(torch.accelerator.current_accelerator(), "type", None)
    if torch.accelerator.is_available()
    else "cpu"
)
