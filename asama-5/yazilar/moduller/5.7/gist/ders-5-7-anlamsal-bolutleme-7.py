def sinir(l):
    """Etiket haritasında komşusundan (sağ, alt) farklı piksel ve komşusu: sınır bandı (N, H, W) bool."""
    s = torch.zeros_like(l, dtype=torch.bool)
    d1 = l[:, :, 1:] != l[:, :, :-1]
    d2 = l[:, 1:, :] != l[:, :-1, :]
    s[:, :, 1:] |= d1; s[:, :, :-1] |= d1
    s[:, 1:, :] |= d2; s[:, :-1, :] |= d2
    return s


def sinir_f1(tahmin, gercek, tol=2):
    bp, bg = sinir(tahmin), sinir(gercek)
    gen = lambda b: F.max_pool2d(b.float().unsqueeze(1), 2 * tol + 1, 1, tol)[:, 0] > 0
    tp_p = (bp & gen(bg)).sum().item(); tp_r = (bg & gen(bp)).sum().item()
    P = tp_p / max(bp.sum().item(), 1); R = tp_r / max(bg.sum().item(), 1)
    return 2 * P * R / max(P + R, 1e-12), P, R
