"""ST-GCN modeli (6 blok) - Yan va boshq., AAAI 2018 asosida."""
import torch
import torch.nn as nn
from graph import get_adjacency
from config import NUM_CLASSES, IN_CHANNELS, NUM_NODES


class STGCNBlock(nn.Module):
    def __init__(self, cin, cout, A, stride=1, dropout=0.2, residual=True, t_kernel=9):
        super().__init__()
        K = A.shape[0]
        self.register_buffer("A", torch.tensor(A))
        self.edge_importance = nn.Parameter(torch.ones_like(self.A))  # o'rganiladigan qirra vazni
        # Fazoviy graf konvolyutsiyasi
        self.spatial = nn.Conv2d(cin, cout * K, kernel_size=1)
        self.K = K
        # Vaqtinchalik konvolyutsiya
        pad = (t_kernel - 1) // 2
        self.temporal = nn.Sequential(
            nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, (t_kernel, 1), (stride, 1), (pad, 0)),
            nn.BatchNorm2d(cout), nn.Dropout(dropout, inplace=True),
        )
        if not residual:
            self.res = lambda x: 0
        elif cin == cout and stride == 1:
            self.res = lambda x: x
        else:
            self.res = nn.Sequential(
                nn.Conv2d(cin, cout, 1, (stride, 1)), nn.BatchNorm2d(cout))
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):                      # x: (B, C, T, V)
        res = self.res(x)
        B, _, T, V = x.shape
        x = self.spatial(x).view(B, self.K, -1, T, V)
        x = torch.einsum("bkctv,kvw->bctw", x, self.A * self.edge_importance)
        x = self.temporal(x) + res
        return self.relu(x)


class STGCN(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES, in_channels=IN_CHANNELS, num_nodes=NUM_NODES):
        super().__init__()
        A = get_adjacency()
        self.data_bn = nn.BatchNorm1d(in_channels * num_nodes)
        cfg = [(in_channels, 64, 1), (64, 64, 1), (64, 128, 2),
               (128, 128, 1), (128, 256, 2), (256, 256, 1)]          # 6 ta blok
        self.blocks = nn.ModuleList(
            [STGCNBlock(ci, co, A, s, residual=(i != 0)) for i, (ci, co, s) in enumerate(cfg)])
        self.fc = nn.Conv2d(256, num_classes, kernel_size=1)

    def forward(self, x):                      # x: (B, C, T, V)
        B, C, T, V = x.shape
        x = x.permute(0, 3, 1, 2).reshape(B, V * C, T)
        x = self.data_bn(x).view(B, V, C, T).permute(0, 2, 3, 1)
        for blk in self.blocks:
            x = blk(x)
        x = x.mean(dim=(2, 3), keepdim=True)   # Global Average Pooling
        return self.fc(x).flatten(1)           # logitlar (Softmax inferensda/loss ichida)
