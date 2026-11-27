"""Skelet grafi va ST-GCN uchun fazoviy bo'lish (spatial partitioning)."""
import numpy as np
from config import NUM_NODES, NUM_HAND

# MediaPipe Hands ichki bog'lanishlari (21 nuqta)
HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),            # bosh barmoq
    (0, 5), (5, 6), (6, 7), (7, 8),            # ko'rsatkich
    (5, 9), (9, 10), (10, 11), (11, 12),       # o'rta
    (9, 13), (13, 14), (14, 15), (15, 16),     # nomsiz
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),  # kichik barmoq
]

# Tugun indekslari: 0..20 chap qo'l, 21..41 o'ng qo'l, 42..47 tana
L0, R0, P0 = 0, NUM_HAND, 2 * NUM_HAND
# Tana: P0+0 chap yelka(11), +1 o'ng yelka(12), +2 chap tirsak(13),
#       +3 o'ng tirsak(14), +4 chap bilak(15), +5 o'ng bilak(16)
POSE_EDGES = [(0, 1), (0, 2), (2, 4), (1, 3), (3, 5)]


def build_edges():
    edges = []
    for off in (L0, R0):
        edges += [(a + off, b + off) for a, b in HAND_EDGES]
    edges += [(a + P0, b + P0) for a, b in POSE_EDGES]
    # tana bilagi <-> qo'l bilagi (0-nuqta)
    edges += [(P0 + 4, L0 + 0), (P0 + 5, R0 + 0)]
    return edges


def _normalize(A):
    d = A.sum(0)
    Dn = np.zeros_like(A)
    for i, v in enumerate(d):
        if v > 0:
            Dn[i, i] = v ** -1
    return A @ Dn


def get_adjacency(center=P0 + 0):
    """(3, N, N) adjacency: [o'zi, markazga yaqinlashuvchi, markazdan uzoqlashuvchi]."""
    N = NUM_NODES
    edges = build_edges()
    A = np.zeros((N, N))
    for i, j in edges:
        A[i, j] = A[j, i] = 1
    # BFS orqali markazgacha masofa (markaz: yelka)
    hop = np.full(N, np.inf)
    hop[center] = 0
    frontier = [center]
    while frontier:
        nxt = []
        for u in frontier:
            for v in np.nonzero(A[u])[0]:
                if hop[v] == np.inf:
                    hop[v] = hop[u] + 1
                    nxt.append(v)
        frontier = nxt
    hop[np.isinf(hop)] = hop[np.isfinite(hop)].max() + 1  # ulanmaganlar uchun (xavfsizlik)

    A_self = np.eye(N)
    A_in = np.zeros((N, N))
    A_out = np.zeros((N, N))
    for i, j in edges:
        for a, b in ((i, j), (j, i)):
            if hop[a] == hop[b]:
                A_self[a, b] = 1
            elif hop[b] < hop[a]:
                A_in[a, b] = 1
            else:
                A_out[a, b] = 1
    return np.stack([_normalize(A_self), _normalize(A_in), _normalize(A_out)]).astype(np.float32)
