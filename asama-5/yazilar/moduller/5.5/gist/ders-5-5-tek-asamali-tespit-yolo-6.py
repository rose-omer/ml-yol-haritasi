def dilim_baslangic(n, T, adim):
    if n <= T:
        return [0]
    s = list(range(0, n - T + 1, adim))
    if s[-1] != n - T:
        s.append(n - T)
    return s


def birlestir_ios(kutu, skor, sinif, esik=0.5):
    """Sınıf bazlı açgözlü bastırma, ölçü IOS = kesişim / küçük kutunun alanı.
    Büyük nesnenin karoda kesilmiş parçası, tam kutunun içinde kaldığı için IOS'u yüksektir ve silinir."""
    sira = torch.argsort(skor, descending=True, stable=True)
    k, c = kutu[sira], sinif[sira]
    alan = (k[:, 2] - k[:, 0]) * (k[:, 3] - k[:, 1])
    lt = torch.maximum(k[:, None, :2], k[None, :, :2])
    rb = torch.minimum(k[:, None, 2:], k[None, :, 2:])
    ic = (rb - lt).clamp(min=0).prod(-1)
    ios = ic / torch.minimum(alan[:, None], alan[None]).clamp(min=1e-9)
    bastir = ((ios > esik) & (c[:, None] == c[None])).numpy()
    silindi = np.zeros(len(k), dtype=bool)
    tut = []
    for i in range(len(k)):
        if silindi[i]:
            continue
        tut.append(i)
        silindi |= bastir[i]
    return sira[torch.tensor(tut, dtype=torch.long)][:300]
