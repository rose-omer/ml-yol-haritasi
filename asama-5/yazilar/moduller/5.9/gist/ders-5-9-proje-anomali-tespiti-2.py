def f1_skor(y, tahmin):
    tp = int(((tahmin == 1) & (y == 1)).sum()); fp = int(((tahmin == 1) & (y == 0)).sum()); fn = int(((tahmin == 0) & (y == 1)).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1), tp, fp, fn

def esik_f1(skor, y):
    """Görüntü eşiği (doğrulamada): ardışık farklı skorların orta noktaları aday; F1 en büyük aday kümesinin ortancası.
    Tahmin: skor >= eşik -> anomali. Dönüş: (eşik, doğrulama F1)."""
    u = np.unique(skor)
    aday = np.r_[u[0] - 1e-6, (u[:-1] + u[1:]) / 2, u[-1] + 1e-6]
    f = np.array([f1_skor(y, (skor >= a).astype(int))[0] for a in aday])
    en = np.flatnonzero(f >= f.max() - 1e-12)
    return float(aday[en[len(en) // 2]]), float(f.max())

def piksel_esik(H, Mk, kutu=4096):
    """Piksel eşiği: 4096 kutulu histogramla her adayda TP, FP, FN; F1 = 2TP/(2TP+FP+FN). Dönüş (eşik, F1)."""
    hi = float(H.max())
    poz = torch.histc(H[Mk].float(), bins=kutu, min=0, max=hi)
    neg = torch.histc(H[~Mk].float(), bins=kutu, min=0, max=hi)
    tp = poz.flip(0).cumsum(0).flip(0).double(); fp = neg.flip(0).cumsum(0).flip(0).double()
    fn = poz.sum().double() - tp
    f1 = 2 * tp / (2 * tp + fp + fn).clamp_min(1)
    i = int(f1.argmax())
    return hi * i / kutu, float(f1[i])
