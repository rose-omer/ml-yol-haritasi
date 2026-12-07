def yari_zor(e, y, marj, kok=False):
    """Yarı zor (FaceNet §3.2, denklem 4): her (çapa, pozitif) çifti için d_ap < d_an olan en yakın negatif.
    Böyle negatif yoksa en uzak negatif alınır. Bütün çapa-pozitif çiftlerinin ortalaması."""
    B = len(y)
    d2 = uzaklik(e, kok)
    ayni = y[:, None] == y[None, :]
    kendi = torch.eye(B, dtype=torch.bool, device=e.device)
    poz = ayni & ~kendi
    neg = ~ayni
    d_ap = d2[:, :, None]
    d_an = d2[:, None, :].expand(B, B, B)
    gecerli = neg[:, None, :] & (d_an > d_ap)
    en_kucuk = d_an.masked_fill(~gecerli, float("inf")).amin(2)
    en_buyuk = d2.masked_fill(~neg, float("-inf")).amax(1)[:, None].expand(B, B)
    d_n = torch.where(gecerli.any(2), en_kucuk, en_buyuk)
    l = F.relu(d2 - d_n + marj)[poz]
    return l.mean(), (l > 0).float().mean()
