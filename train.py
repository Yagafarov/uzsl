"""ST-GCN modelini o'qitish (80% train / 20% test)."""
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from config import *
from dataset import load_all, UzSLDataset
from model import STGCN


def evaluate(model, loader, dev):
    model.eval(); correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            correct += (model(x).argmax(1) == y).sum().item()
            total += len(y)
    return correct / total


def main():
    torch.manual_seed(SEED); np.random.seed(SEED)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, y = load_all()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=TEST_SPLIT, stratify=y, random_state=SEED)
    tr = DataLoader(UzSLDataset(Xtr, ytr, train=True), BATCH_SIZE, shuffle=True)
    te = DataLoader(UzSLDataset(Xte, yte), BATCH_SIZE)
    print(f"train={len(Xtr)}  test={len(Xte)}  qurilma={dev}")

    model = STGCN().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    loss_fn = nn.CrossEntropyLoss()          # Softmax + NLL
    best = 0.0
    for ep in range(1, EPOCHS + 1):
        model.train(); tot = 0.0
        for x, yb in tr:
            x, yb = x.to(dev), yb.to(dev)
            opt.zero_grad()
            loss = loss_fn(model(x), yb)
            loss.backward(); opt.step()
            tot += loss.item() * len(yb)
        sched.step()
        acc = evaluate(model, te, dev)
        print(f"epoch {ep:3d}  loss={tot/len(Xtr):.4f}  test Top-1={acc*100:.2f}%")
        if acc >= best:
            best = acc
            torch.save({"model": model.state_dict(), "classes": CLASSES}, MODEL_PATH)
    print(f"Eng yaxshi Top-1 aniqlik: {best*100:.2f}%  -> {MODEL_PATH}")


if __name__ == "__main__":
    main()
