import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
import torch.backends.cudnn as cudnn
import torchvision
from torchvision import datasets, models, transforms

import numpy as np
import matplotlib.pyplot as plt
import time
import os
from PIL import Image
from tempfile import TemporaryDirectory

from transfer_learning.train import train_model
from transfer_learning.visualization import show_batch

# TODO: добавить тестирование модели
if __name__ == "__main__":
    print("1")
    # show_batch()
    # train_model()
