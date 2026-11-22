import os

import torch.utils.data
from torchvision import transforms, datasets

DATA_DIRECTORY = "dataset"


data_transforms = {
    "train": transforms.Compose(
        [
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.1, hue=0.05
            ),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    ),
    "val": transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    ),
}

datasets = {
    x: datasets.ImageFolder(os.path.join(DATA_DIRECTORY, x), data_transforms[x])
    for x in ["train", "val"]
}

dataloaders = {
    x: torch.utils.data.DataLoader(
        dataset=datasets[x],
        batch_size=32,
        shuffle=True,
        num_workers=4,
    )
    for x in ["train", "val"]
}

dataset_sizes = {x: len(datasets[x]) for x in ["train", "val"]}

classes_labels = datasets["train"].classes

device = (
    torch.accelerator.current_accelerator().type
    if torch.accelerator.is_available()
    else "cpu"
)
