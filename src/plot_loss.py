import os

import numpy as np
import torch
from configs.model1 import config as cfg

import matplotlib.pyplot as plt


loss_path = os.path.join(cfg.model_path, "loss.pt")


data = torch.load(loss_path)

train_losses = data["train_loss"]
val_losses = data["val_loss"]
accuracy = data["accuracy"]

epochs = np.arange(len(train_losses))

plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Validation Loss")

plt.xticks(epochs) 
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()

plt.savefig(os.path.join(cfg.model_path, "loss.png"))
plt.show()