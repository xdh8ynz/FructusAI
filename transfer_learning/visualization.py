import os.path

import numpy as np
import torchvision.utils
from matplotlib import pyplot as plt

from transfer_learning.data_preparation import dataloaders, classes_labels

VISUALISATION_DIRECTORY = "visualisations"


def show_tensor(tensor, title, filepath):
    image = tensor.numpy().transpose((1, 2, 0))
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    image = image * std + mean
    image = np.clip(image, 0, 1)
    plt.title(title)
    plt.imshow(image)
    plt.savefig(filepath, dpi=300, bbox_inches="tight")


def show_batch(batchsize_size=4):
    images, classes = next(iter(dataloaders["train"]))
    images = images[:batchsize_size]
    classes = classes[:batchsize_size]
    out = torchvision.utils.make_grid(images)
    show_tensor(
        out,
        title=[classes_labels[label] for label in classes],
        filepath=os.path.join(VISUALISATION_DIRECTORY, "batch_plot"),
    )
