import os

import torch.utils.data
from torchvision import transforms, datasets

DATA_DIRECTORY = "dataset"

# TODO: change
data_transforms = {
    "train": transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    ),
    "val": transforms.Compose(
        [
            transforms.Resize((224, 224)),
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
        batch_size=16,
        shuffle=True,
        num_workers=2,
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
