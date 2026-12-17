import os.path

from transfer_learning.constants import VISUALISATION_DIRECTORY
from transfer_learning.train import train_model
from transfer_learning.visualization import show_prediction

if __name__ == "__main__":
    model_convnet = train_model()

    show_prediction(
        model_convnet,
        "demonstration_dataset/my_apple.jpg",
        os.path.join(VISUALISATION_DIRECTORY, "model_prediction_image"),
    )
