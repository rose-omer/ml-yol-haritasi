def uzaklik(e, kok):
    """kok=False: karesel uzaklık (FaceNet). kok=True: Öklid uzaklığı; sıfıra yakında gradyan sönmez (birim büyüklük)."""
    d2 = uzaklik2(e)
    return torch.sqrt(d2 + 1e-12) if kok else d2


def batch_hard(e, y, marj, kok=False):
    """Batch-hard: çapa başına en zor pozitif ve en zor negatif.
    L = ortalama_a [ max_p d(a,p) - min_n d(a,n) + marj ]_+. Dönüş: kayıp, etkin çapa oranı."""
    d2 = uzaklik(e, kok)
    ayni = y[:, None] == y[None, :]
    kendi = torch.eye(len(y), dtype=torch.bool, device=e.device)
    d_ap = d2.masked_fill(~(ayni & ~kendi), float("-inf")).amax(1)
    d_an = d2.masked_fill(ayni, float("inf")).amin(1)
    l = F.relu(d_ap - d_an + marj)
    return l.mean(), (l > 0).float().mean()
