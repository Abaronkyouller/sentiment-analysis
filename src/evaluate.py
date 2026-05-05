import os
from sklearn.datasets import load_files
import torch
from configs.model1 import config as cfg

import torch
from torch.utils.data import DataLoader

from backbone.simple_NN import SimpleClassifier
from src.dataloader import TextDataset
from preprocessing.process_text import preprocess_text
from utils.embedding import build_vocab


save_path = os.path.join(cfg.model_path, "best_model.pt")

vocab = torch.load(os.path.join(cfg.model_path, "vocab.pt"))


eval_data = load_files(cfg.eval_rec, categories=['pos', 'neg'])

X_eval = [preprocess_text(text.decode('utf-8')) for text in eval_data.data]
y_eval = eval_data.target

eval_dataset = TextDataset(X_eval, y_eval, vocab)
eval_loader = DataLoader(eval_dataset, batch_size=cfg.batch_size)


model = SimpleClassifier(vocab_size=len(vocab) + 1)
model.load_state_dict(torch.load(save_path))
model.eval()

correct = 0
total = 0

with torch.no_grad():
    for X_batch, y_batch in eval_loader:
        outputs = model(X_batch).squeeze()
        preds = (torch.sigmoid(outputs) > 0.5).int()

        correct += (preds == y_batch.int()).sum().item()
        total += y_batch.size(0)

accuracy = correct / total

print(f"\n Test Accuracy: {accuracy:.4f}")