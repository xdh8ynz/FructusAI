import torch
from PIL import Image
from torch import Tensor
from torchvision.models import ResNet
import torch.nn.functional as f

from transfer_learning.data_preparation import data_transforms, device, classes_labels


class AITools:
    @staticmethod
    def perform_image_to_tensor(image_path: str) -> Tensor:
        image = Image.open(image_path)
        image = data_transforms["test"](image)
        image = image.unsqueeze(0)
        image = image.to(device)
        return image

    @staticmethod
    def get_probabilities_prediction(image_path: str, model: ResNet) -> Tensor:
        image_tensor = AITools.perform_image_to_tensor(image_path)

        model.eval()

        with torch.no_grad():
            logits = model(image_tensor)

        probabilities = f.softmax(logits, dim=-1)
        return probabilities

    @staticmethod
    def get_most_probable_class(image_path: str, model: ResNet) -> str:
        probabilities = AITools.get_probabilities_prediction(image_path, model)
        class_most_probable = probabilities.argmax(dim=-1)
        return classes_labels[class_most_probable[0]]
