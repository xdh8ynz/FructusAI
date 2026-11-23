import os.path

from transfer_learning.constants import VISUALISATION_DIRECTORY
from transfer_learning.test import test_model
from transfer_learning.train import train_model, loss_function
from transfer_learning.visualization import show_batch, show_prediction

if __name__ == "__main__":
    # show_batch()
    model_convnet = train_model()
    # test_model(model_convnet, loss_function)
    show_prediction(
        model_convnet,
        "demonstration_dataset/rotten_apple.jpeg",
        os.path.join(VISUALISATION_DIRECTORY, "model_prediction_image"),
    )
