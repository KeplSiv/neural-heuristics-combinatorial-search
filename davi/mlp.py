"""Minimal float32 MLP with ReLU activations and hand-written Adam.

The implementation intentionally depends only on NumPy and keeps target-network
snapshots, optimizer updates, and output-head behavior explicit.
"""
import numpy as np


def init(sizes, seed=0):
    rng = np.random.default_rng(seed)
    p = {"n_layers": np.array(len(sizes) - 1)}
    for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])):
        p[f"W{i}"] = (rng.standard_normal((a, b)) * np.sqrt(2.0 / a)).astype(np.float32)
        p[f"b{i}"] = np.zeros(b, dtype=np.float32)
    return p


_CHUNK = 50_000   # cap activation memory (rows x width x 4B); laptop-safe


def forward(p, X):
    """Scalar h.  Auto-detects head type: width-1 = regression output;
    width-K = distributional head (softmax over distance bins, expectation).
    Large batches are processed in row-chunks to bound peak memory."""
    if len(X) > _CHUNK:
        return np.concatenate([forward(p, X[i:i + _CHUNK])
                               for i in range(0, len(X), _CHUNK)])
    L = int(p["n_layers"])
    H = X
    for i in range(L):
        H = H @ p[f"W{i}"] + p[f"b{i}"]
        if i < L - 1:
            np.maximum(H, 0.0, out=H)
    if H.shape[1] == 1:
        return H[:, 0]
    Z = H - H.max(axis=1, keepdims=True)
    P = np.exp(Z)
    P /= P.sum(axis=1, keepdims=True)
    return P @ np.arange(H.shape[1], dtype=np.float32)


def loss_and_grads(p, X, y):
    """MSE loss + grads.  Returns (loss, grads dict)."""
    L = int(p["n_layers"])
    acts = [X]
    H = X
    for i in range(L):
        H = H @ p[f"W{i}"] + p[f"b{i}"]
        if i < L - 1:
            np.maximum(H, 0.0, out=H)
        acts.append(H)
    err = (acts[-1][:, 0] - y).astype(np.float32)
    loss = float(np.mean(err * err))
    g = {}
    delta = (2.0 * err / len(y))[:, None]
    for i in range(L - 1, -1, -1):
        g[f"W{i}"] = acts[i].T @ delta
        g[f"b{i}"] = delta.sum(axis=0)
        if i > 0:
            delta = delta @ p[f"W{i}"].T
            delta *= (acts[i] > 0)
    return loss, g


def two_hot(y, nbins):
    """Continuous target -> soft two-hot categorical (floor/ceil split)."""
    y = np.clip(y, 0, nbins - 1)
    f = np.floor(y).astype(int)
    w = (y - f).astype(np.float32)
    c = np.minimum(f + 1, nbins - 1)
    T = np.zeros((len(y), nbins), np.float32)
    T[np.arange(len(y)), f] += 1 - w
    T[np.arange(len(y)), c] += w
    return T


def loss_and_grads_dist(p, X, y):
    """Cross-entropy loss for the distributional head (targets two-hot)."""
    L = int(p["n_layers"])
    acts = [X]
    H = X
    for i in range(L):
        H = H @ p[f"W{i}"] + p[f"b{i}"]
        if i < L - 1:
            np.maximum(H, 0.0, out=H)
        acts.append(H)
    Z = acts[-1]
    Zs = Z - Z.max(axis=1, keepdims=True)
    P = np.exp(Zs)
    P /= P.sum(axis=1, keepdims=True)
    T = two_hot(y, Z.shape[1])
    loss = float(-(T * np.log(P + 1e-9)).sum(axis=1).mean())
    g = {}
    delta = (P - T) / len(y)          # softmax+CE gradient
    for i in range(L - 1, -1, -1):
        g[f"W{i}"] = acts[i].T @ delta
        g[f"b{i}"] = delta.sum(axis=0)
        if i > 0:
            delta = delta @ p[f"W{i}"].T
            delta *= (acts[i] > 0)
    return loss, g


def adam_init(p):
    st = {k: (np.zeros_like(v), np.zeros_like(v))
          for k, v in p.items() if k[0] in "Wb"}
    return st, [0]


def adam_step(p, g, opt, lr, b1=0.9, b2=0.999, eps=1e-8, clip=5.0):
    st, t = opt
    gn = np.sqrt(sum(float((gv * gv).sum()) for gv in g.values()))
    if gn > clip:
        sc = clip / gn
        for gv in g.values():
            gv *= sc
    t[0] += 1
    for k, gv in g.items():
        m, v = st[k]
        m *= b1; m += (1 - b1) * gv
        v *= b2; v += (1 - b2) * gv * gv
        mh = m / (1 - b1 ** t[0])
        vh = v / (1 - b2 ** t[0])
        p[k] -= (lr * mh / (np.sqrt(vh) + eps)).astype(np.float32)
