from sklearn.datasets import load_files

from backbone.simple_NN import SimpleClassifier
from configs.model1 import config as cfg
from src.dataloader import TextDataset
from preprocessing.process_text import preprocess_text
from torch.utils.data import DataLoader
from backbone.helper import get_model

import torch

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

from utils.embedding import build_vocab
import os

os.makedirs(cfg.model_path, exist_ok=True)
save_path = os.path.join(cfg.model_path, "best_model.pt")
vocab_path = os.path.join(cfg.model_path, "vocab.pt")



train_data = load_files(cfg.train_rec, categories=['pos', 'neg'])

X = [preprocess_text(text.decode('utf-8')) for text in train_data.data]

y = train_data.target

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)



vocab = build_vocab(X_train, cfg.max_vocab_size)
torch.save(vocab, vocab_path)
val_dataset = TextDataset(X_val, y_val, vocab)
val_loader = DataLoader(val_dataset, batch_size=cfg.batch_size)


train_dataset = TextDataset(X_train, y_train, vocab)
train_loader = DataLoader(train_dataset, batch_size=cfg.batch_size, shuffle=True)


model = get_model("simple_nn",vocab_size=len(vocab) + 1, embed_dim=cfg.embed_dim)
criterion = torch.nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

epochs_num = cfg.epochs_num
best_acc = 0
train_losses = []
val_losses = []
acc = []
for epoch in range(epochs_num):
    model.train()
    train_loss = 0
    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()

        outputs = model(X_batch).squeeze()
        loss = criterion(outputs, y_batch)

        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    model.eval()
    val_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for X_batch, y_batch in val_loader:
            outputs = model(X_batch).squeeze()
            loss = criterion(outputs, y_batch)

            val_loss += loss.item()

            preds = (torch.sigmoid(outputs) > 0.5).int()
            correct += (preds == y_batch.int()).sum().item()
            total += y_batch.size(0)

    val_loss /= len(val_loader)
    train_loss /= len(train_loader)

    val_accuracy = correct / total
    if val_accuracy > best_acc:
        best_acc = val_accuracy
        torch.save(model.state_dict(), save_path)
        print("Saved new best model!")

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    acc.append(val_accuracy)
    print(f"""
    Epoch {epoch}
    Train Loss: {train_loss:.4f}
    Val Loss: {val_loss:.4f}
    Val Accuracy: {val_accuracy:.4f}
    """)

loss_path = os.path.join(cfg.model_path, "loss.pt")
torch.save({
    "train_loss": train_losses,
    "val_loss": val_losses,
    "accuracy": acc
}, loss_path)

