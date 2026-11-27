import numpy as np
import torch
from torch.utils.data import Dataset
from config import CLASSES, DATA_DIR


def load_all():
    X, y = [], []
    for ci, name in enumerate(CLASSES):
        for f in sorted((DATA_DIR / name).glob("*.npy")):
            X.append(np.load(f)); y.append(ci)
    if not X:
        raise SystemExit("data/ papkasida namunalar yo'q. Avval collect_data.py ni ishga tushiring.")
    return np.stack(X), np.array(y)          # (N, T, V, 3)


def augment(x, rng):
    """x: (T, V, 3). Tasodifiy masshtab, kichik burilish (XY), shovqin, vaqt siljishi."""
    x = x.copy()
    x *= rng.uniform(0.9, 1.1)
    a = np.deg2rad(rng.uniform(-10, 10))
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    x[..., :2] = x[..., :2] @ R.T
    x += rng.normal(0, 0.01, x.shape).astype(np.float32)
    s = rng.integers(-3, 4)
    if s:
        x = np.roll(x, s, axis=0)
    return x


class UzSLDataset(Dataset):
    def __init__(self, X, y, train=False):
        self.X, self.y, self.train = X, y, train
        self.rng = np.random.default_rng()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = augment(self.X[i], self.rng) if self.train else self.X[i]
        x = torch.from_numpy(x).permute(2, 0, 1).float()   # (3, T, V)
        return x, int(self.y[i])
