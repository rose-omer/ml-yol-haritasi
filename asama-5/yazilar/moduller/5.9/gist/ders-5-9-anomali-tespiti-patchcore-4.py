def harita_olustur(s_yama, h, w, boy, sigma=4.0):
    """(N,hw) -> (N,boy,boy): çift doğrusal büyütme + Gauss yumuşatma (sigma=4)."""
    m = s_yama.reshape(-1, 1, h, w)
    m = F.interpolate(m, size=(boy, boy), mode="bilinear", align_corners=False)
    ks = int(8 * sigma + 1) | 1
    ax = torch.arange(ks, device=m.device, dtype=torch.float32) - ks // 2
    g = torch.exp(-ax ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    m = F.pad(m, (ks // 2,) * 4, mode="reflect")
    m = F.conv2d(m, g.view(1, 1, 1, ks))
    m = F.conv2d(m, g.view(1, 1, ks, 1))
    return m[:, 0]

def auroc_gpu(skor, poz):
    """Sıralama toplamı (Mann-Whitney) ile AUROC; bağsız varsayım (kayan nokta skorlarında)."""
    skor = skor.reshape(-1).double(); poz = poz.reshape(-1)
    sira = torch.empty(len(skor), dtype=torch.float64, device=skor.device)
    o = torch.argsort(skor)
    sira[o] = torch.arange(1, len(skor) + 1, dtype=torch.float64, device=skor.device)
    P = int(poz.sum()); Nn = len(skor) - P
    return float((sira[poz].sum() - P * (P + 1) / 2) / (P * Nn))

def pro_skoru(harita, maske, fpr_max=0.3, n=1000):
    """PRO (Bergmann ve ark.): bölge başına örtüşme oranının, YP oranı 0..fpr_max aralığında eğri altı alanı (fpr_max'a bölünmüş).
    Bağlantılı bileşenler: 8 komşuluk. Eşikler: normal piksel skorlarının kuantilleri (YP oranı tam ızgarada)."""
    H = harita.cpu().numpy(); Mk = maske.cpu().numpy()
    neg = np.sort(H[~Mk]); M = len(neg)
    fprs = np.linspace(0, fpr_max, n + 1)
    t = neg[np.clip(np.ceil((1 - fprs) * M).astype(int) - 1, 0, M - 1)]
    oran = []
    for i in range(len(H)):
        if not Mk[i].any():
            continue
        lab, k = ndimage.label(Mk[i], structure=np.ones((3, 3)))
        for r in range(1, k + 1):
            v = np.sort(H[i][lab == r])
            oran.append(1 - np.searchsorted(v, t, side="right") / len(v))
    pro = np.mean(oran, 0)
    return float(np.trapezoid(pro, fprs) / fpr_max), len(oran)

def f1_en_iyi(skor, y):
    """Görüntü düzeyi: F1 en büyük eşik; o eşikteki yanlış sınıflama sayısı (YP+YN). y: 1 = anomali."""
    p, r, t = precision_recall_curve(y, skor)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-12, None)
    i = int(np.argmax(f1))
    tahmin = skor >= t[i]
    return float(f1[i]), float(t[i]), int((tahmin != y.astype(bool)).sum())
