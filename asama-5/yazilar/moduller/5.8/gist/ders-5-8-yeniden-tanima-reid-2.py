def ce_yumusak(logit, y, eps):
    """Kimlik kaybı, etiket yumuşatmalı (1903.07071 denklem 3): q_y = 1 - (N-1) eps / N, diğerleri eps / N."""
    N = logit.shape[1]
    q = torch.full_like(logit, eps / N)
    q.scatter_(1, y[:, None], 1.0 - (N - 1) * eps / N)
    return -(q * F.log_softmax(logit, dim=1)).sum(1).mean()


def rastgele_silme(x, gen, p=0.5, se=(0.02, 0.4), r1=0.3):
    """Rastgele silme (1903.07071 §3.2). x: (B,3,H,W). p olasılıkla, alanı S*U(se) ve en-boy oranı U(r1, 1/r1) olan
    bir dikdörtgen seçilir; sığmazsa yeniden çekilir (en çok 100 deneme). Bölge görüntünün kanal ortalamasıyla doldurulur."""
    B, _, H, W = x.shape
    silinen = torch.zeros(B)
    for b in range(B):
        if torch.rand(1, generator=gen).item() > p:
            continue
        for _ in range(100):
            alan = H * W * (se[0] + (se[1] - se[0]) * torch.rand(1, generator=gen).item())
            oran = r1 + (1 / r1 - r1) * torch.rand(1, generator=gen).item()
            h, w = int(round(math.sqrt(alan * oran))), int(round(math.sqrt(alan / oran)))
            if h < H and w < W:
                y0_ = int(torch.randint(0, H - h + 1, (1,), generator=gen))
                x0_ = int(torch.randint(0, W - w + 1, (1,), generator=gen))
                x[b, :, y0_:y0_ + h, x0_:x0_ + w] = x[b].mean(dim=(1, 2), keepdim=True)
                silinen[b] = h * w / (H * W)
                break
    return x, silinen


def lr_cizelge(t, T, lr0=3.5e-4, isinma=True):
    """1903.07071 §3.1: toplam T adımın T/12'sinde ısınma (0,1*lr0 -> lr0 doğrusal), T/3'te lr0/10, 7T/12'de lr0/100.
    Isınmasız standart temel çizgide ısınma yok, lr0 sabit başlar (düşürme noktaları aynı)."""
    w = T / 12
    if isinma and t < w:
        return lr0 * (0.1 + 0.9 * t / w)
    if t < T / 3:
        return lr0
    return lr0 / 10 if t < 7 * T / 12 else lr0 / 100
