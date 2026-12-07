G_EV = torch.Generator().manual_seed(123)
Z_EV = torch.randn(20000, 2, generator=G_EV)
X_EV, _ = veri(20000, G_EV)
YON = torch.randn(128, 2, generator=G_EV)
YON = YON / YON.norm(dim=1, keepdim=True)


def sw1(a, b):
    """Dilimli Wasserstein-1: 128 sabit yönde izdüşümlerin sıralı farkı."""
    pa, pb = (a @ YON.T).sort(0).values, (b @ YON.T).sort(0).values
    return (pa - pb).abs().mean().item()


def mod_olcut(x):
    """(kaliteli oran: en yakın merkeze <= 3 SD, mod TV: en yakın merkez histogramı ile düzgün arasında)."""
    d = torch.cdist(x, MERKEZ)
    k = d.argmin(1)
    kal = (d.min(1).values <= 3 * SD).float().mean().item()
    p = torch.bincount(k, minlength=K).float() / len(x)
    return kal, 0.5 * (p - 1.0 / K).abs().sum().item(), int((p > 0.02).sum())


def rapor(ad, x):
    kal, tv, nm = mod_olcut(x)
    return f"{ad:<34} SW1 = {sw1(x, X_EV):.4f}  kaliteli = {kal:.4f}  mod TV = {tv:.4f}  mod sayısı = {nm}"
