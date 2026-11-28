import os

import torch
from matplotlib import pyplot as plt

from transfer_learning.constants import VISUALISATION_DIRECTORY, DPI
from transfer_learning.data_preparation import (
    dataloaders,
    device,
    dataset_sizes,
    classes_labels,
)
from torchmetrics import Accuracy
from torchmetrics.classification import (
    MulticlassPrecision,
    MulticlassRecall,
    MulticlassF1Score,
    ConfusionMatrix,
)

accuracy = Accuracy(task="multiclass", num_classes=len(classes_labels))
f1_score = MulticlassF1Score(num_classes=len(classes_labels), average="macro")
precision = MulticlassPrecision(num_classes=len(classes_labels), average="none")
recall = MulticlassRecall(num_classes=len(classes_labels), average="none")
confusion_matrix = ConfusionMatrix(task="multiclass", num_classes=len(classes_labels))

accuracy.to(device)
f1_score.to(device)
precision.to(device)
recall.to(device)
confusion_matrix.to(device)


def test_model(model, criterion):
    sum_loss = 0

    accuracy.reset()
    f1_score.reset()
    precision.reset()
    recall.reset()
    confusion_matrix.reset()

    model.eval()

    with torch.no_grad():
        for inputs, labels in dataloaders["test"]:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)

            loss = criterion(outputs, labels)
            sum_loss += loss.item() * inputs.size(0)

            accuracy.update(outputs, labels)
            f1_score.update(outputs, labels)
            precision.update(outputs, labels)
            recall.update(outputs, labels)
            confusion_matrix.update(outputs, labels)

    total_loss = sum_loss / dataset_sizes["test"]
    total_accuracy = accuracy.compute()
    total_f1_score = f1_score.compute()
    precision_multiclass = precision.compute()
    recall_multiclass = recall.compute()

    print_title()
    output_average_metrics(total_loss, total_accuracy, total_f1_score)
    output_metrics_per_classes(precision_multiclass, recall_multiclass)

    paint_confusion_matrix()


def paint_confusion_matrix():
    confusion_matrix.plot(labels=classes_labels)
    plt.savefig(
        os.path.join(VISUALISATION_DIRECTORY, "confusion_matrix"),
        dpi=DPI,
        bbox_inches="tight",
    )


def print_title():
    print("===TEST===")


def output_average_metrics(total_loss, total_accuracy, total_f1_score):
    print(
        f"Loss: {total_loss}\t"
        f"Accuracy: {total_accuracy}\t"
        f"F1-score: {total_f1_score}\t"
    )


def output_metrics_per_classes(precision_multiclass, recall_multiclass):
    for i, label in enumerate(classes_labels):
        print(
            f"Class: {label}\t"
            f"Precision: {precision_multiclass[i]}\t"
            f"Recall: {recall_multiclass[i]}\t"
        )
