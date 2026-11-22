import os.path

import numpy as np
import torchvision.utils
from matplotlib import pyplot as plt

from transfer_learning.constants import (
    VISUALISATION_DIRECTORY,
    MEAN,
    STD,
    DPI,
    MIN_BATCH_SIZE,
)
from transfer_learning.data_preparation import dataloaders, classes_labels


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
