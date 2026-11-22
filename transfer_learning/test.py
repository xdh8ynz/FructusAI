import torch

from transfer_learning.data_preparation import dataloaders, device, dataset_sizes


def test_model(model, criterion):
    sum_correct = 0
    sum_loss = 0

    model.eval()

    with torch.no_grad():
        for inputs, labels in dataloaders["test"]:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)
            _, predictions = torch.max(outputs, 1)

            sum_loss += loss.item() * inputs.size(0)
            sum_correct += torch.eq(predictions, labels.data).sum()

    total_accuracy = sum_correct / dataset_sizes["test"]
    total_loss = sum_loss / dataset_sizes["test"]

    print(f"Test. Accuracy: {total_accuracy}. Loss: {total_loss}")
