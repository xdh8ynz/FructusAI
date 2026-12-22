import os
import time

import torch
import torchvision
from torch import nn, optim
from torch.optim import lr_scheduler

from transfer_learning.constants import (
    MODEL_DIRECTORY,
    NUM_EPOCHS,
    LEARNING_RATE,
    MOMENTUM,
    LEARNING_RATE_STEP_SIZE,
    LEARNING_RATE_GAMMA,
)
from transfer_learning.data_preparation import (
    dataloaders,
    device,
    dataset_sizes,
    classes_labels,
)

loss_function = nn.CrossEntropyLoss()


def implemented_feature_extraction(
    model,
    criterion,
    optimizer,
    scheduler,
    num_epochs,
    model_path=os.path.join(MODEL_DIRECTORY, "model.pt"),
):
    since = time.time()

    if os.path.exists(model_path):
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
                running_corrects += torch.eq(predictions, labels.data).sum()

            if phase == "train":
                scheduler.step()

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_accuracy = running_corrects / dataset_sizes[phase]

            print(
                f"{phase} Loss: {float(epoch_loss):.4f} Accuracy: {float(epoch_accuracy):.4f}"
            )

            if phase == "val" and epoch_accuracy > best_accuracy:
                best_accuracy = epoch_accuracy
                torch.save(model.state_dict(), model_path)

        print()

    time_elapsed = time.time() - since
    print(f"Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s")
    print(f"Best val Acc: {float(best_accuracy):4f}")

    model.load_state_dict(torch.load(model_path, weights_only=True))
    return model


def train_model():
    model_convnet = torchvision.models.resnet18(weights="IMAGENET1K_V1")

    for parameter in model_convnet.parameters():
        parameter.requires_grad = False

    num_features = model_convnet.fc.in_features
    model_convnet.fc = nn.Linear(num_features, len(classes_labels))
    model_convnet = model_convnet.to(device)

    optimizer_convnet = optim.SGD(
        model_convnet.fc.parameters(), lr=LEARNING_RATE, momentum=MOMENTUM
    )
    scheduler = lr_scheduler.StepLR(
        optimizer_convnet, step_size=LEARNING_RATE_STEP_SIZE, gamma=LEARNING_RATE_GAMMA
    )

    model_convnet = implemented_feature_extraction(
        model_convnet,
        loss_function,
        optimizer_convnet,
        scheduler,
        num_epochs=NUM_EPOCHS,
    )

    return model_convnet
