import math
import os
import time

import torch
from torch import nn, optim
from torch.optim import lr_scheduler
from torch.optim.lr_scheduler import LambdaLR
from torchvision import models

from transfer_learning.data_preparation import (
    dataloaders,
    device,
    dataset_sizes,
    classes_labels,
)

NUM_EPOCHS = 15
WARMUP_EPOCHS = 3

MODEL_DIRECTORY = "transfer_learning"


# TODO: убрать dev print
def implemented_finetuning(
    model,
    criterion,
    optimizer,
    scheduler,
    num_epochs,
    model_path=os.path.join(MODEL_DIRECTORY, "model.pt"),
):
    since = time.time()
    print(f"НАЧАЛО РАБОТЫ МОДЕЛИ: {since}")

    if os.path.exists(model_path):
        print(f"МОДЕЛЬ УЖЕ РБЫЛА СОХРАНЕНА")
        model.load_state_dict(torch.load(model_path, weights_only=True))
        return model

    torch.save(model.state_dict(), model_path)
    best_accuracy = 0.0

    for epoch in range(num_epochs):
        print(f"Epoch {epoch}/{num_epochs - 1}")
        print("-" * 10)

        for phase in ["train", "val"]:
            if phase == "train":
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    _, predictions = torch.max(outputs, 1)

                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(predictions[predictions == labels.data])

            if phase == "train":
                scheduler.step()

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_accuracy = running_corrects / dataset_sizes[phase]

            print(f"{phase} Loss: {epoch_loss:.4f} Accuracy: {epoch_accuracy:.4f}")

            if phase == "val" and epoch_accuracy > best_accuracy:
                best_accuracy = epoch_accuracy
                torch.save(model.state_dict(), model_path)

        print()

    time_elapsed = time.time() - since
    print(f"Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s")
    print(f"Best val Acc: {best_accuracy:4f}")

    model.load_state_dict(torch.load(model_path, weights_only=True))
    return model


def learning_rate_lambda(epoch):
    if epoch < WARMUP_EPOCHS:
        return float(epoch) / float(max(1, WARMUP_EPOCHS))
    progress = float(epoch - WARMUP_EPOCHS) / float(max(1, NUM_EPOCHS - WARMUP_EPOCHS))
    return 0.5 * (1 + math.cos(math.pi * progress))


def train_model():
    model_convnet = models.resnet18(weights="IMAGENET1K_V1")

    num_features = model_convnet.fc.in_features
    model_convnet.fc = nn.Linear(num_features, len(classes_labels))
    model_convnet = model_convnet.to(device)

    criterion = nn.CrossEntropyLoss()

    backbone_params = [
        p for n, p in model_convnet.named_parameters() if not n.startswith("fc.")
    ]

    optimizer_convnet = optim.AdamW(
        [
            {"params": backbone_params, "lr": 1e-5},
            {"params": model_convnet.fc.parameters(), "lr": 5e-4},
        ],
        weight_decay=1e-4,
    )

    scheduler = LambdaLR(optimizer_convnet, learning_rate_lambda)

    model_convnet = implemented_finetuning(
        model_convnet, criterion, optimizer_convnet, scheduler, num_epochs=NUM_EPOCHS
    )

    return model_convnet
