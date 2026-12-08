def agirlikli_ce(lg, y, w):
    """sum(w_y * -log p_y) / sum(w_y): F.cross_entropy(weight=w) ile aynı; gather geri geçişi belirlenimcidir."""
    nll = -F.log_softmax(lg, 1).gather(1, y.unsqueeze(1))[:, 0]
    wy = w[y]
    return (wy * nll).sum() / wy.sum()


def yumusak_dice(p, g, eps=1.0):
    """p, g: (N, K, H, W); p olasılık, g one-hot. Sınıf başına toplam (N, H, W üzerinden), sonra sınıf ortalaması."""
    s = (p * g).sum(dim=(0, 2, 3))
    a = p.sum(dim=(0, 2, 3))
    b = g.sum(dim=(0, 2, 3))
    return (1 - (2 * s + eps) / (a + b + eps)).mean()
