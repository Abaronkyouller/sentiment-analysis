import os

import numpy as np
import torch
from configs.model1 import config as cfg

import matplotlib.pyplot as plt


loss_path = os.path.join(cfg.model_path, "loss.pt")


data = torch.load(loss_path)

accuracy = data["accuracy"]

epochs = np.arange(len(accuracy))

plt.plot(accuracy, label="Accuracy")

plt.xticks(epochs) 
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Accuracy")
plt.legend()

plt.savefig(os.path.join(cfg.model_path, "loss.png"))
plt.show()