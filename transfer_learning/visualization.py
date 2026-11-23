import os.path

import numpy as np
import torch
import torchvision.utils
from PIL import Image
from matplotlib import pyplot as plt

from transfer_learning.constants import (
    VISUALISATION_DIRECTORY,
    MEAN,
    STD,
    DPI,
    MIN_BATCH_SIZE,
)
from transfer_learning.data_preparation import (
    dataloaders,
    classes_labels,
    data_transforms,
    device,
)


def show_tensor(tensor, title, filepath):
    image = tensor.numpy().transpose((1, 2, 0))
    mean = np.array(MEAN)
    std = np.array(STD)
    image = image * std + mean
    image = np.clip(image, 0, 1)
    plt.title(title)
    plt.imshow(image)
    plt.savefig(filepath, dpi=DPI, bbox_inches="tight")


def show_batch(minimum_batchsize=MIN_BATCH_SIZE):
    images, classes = next(iter(dataloaders["train"]))
    images = images[:minimum_batchsize]
    classes = classes[:minimum_batchsize]
    out = torchvision.utils.make_grid(images)
    show_tensor(
        out,
        title=[classes_labels[label] for label in classes],
        filepath=os.path.join(VISUALISATION_DIRECTORY, "batch_plot"),
    )


def show_prediction(model, image_path, save_path):
    image = Image.open(image_path)
    image = data_transforms["test"](image)
    image = image.unsqueeze(0)
    image = image.to(device)

    model.eval()

    with torch.no_grad():
        outputs = model(image)
        _, predictions = torch.max(outputs, 1)

    show_tensor(
        title=f"Predicted: {classes_labels[predictions[0]]}",
        tensor=image.cpu().data[0],
        filepath=make_prediction_save_path(save_path, image_path),
    )


def make_prediction_save_path(save_path, image_path):
    image_filename = image_path.rsplit("/", 1)[-1]
    return save_path + "_" + image_filename
