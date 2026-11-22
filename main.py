from transfer_learning.test import test_model
from transfer_learning.train import train_model, loss_function
from transfer_learning.visualization import show_batch

# TODO: добавить тестирование модели
if __name__ == "__main__":
    # show_batch()
    model_convnet = train_model()
    test_model(model_convnet, loss_function)
