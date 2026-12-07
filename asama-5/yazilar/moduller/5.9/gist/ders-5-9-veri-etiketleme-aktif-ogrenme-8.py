def gurultu(y, oran, seed):
    r = np.random.default_rng(seed)
    y2 = y.copy(); k = r.random(len(y)) < oran
    y2[k] = (y[k] + r.integers(1, 10, k.sum())) % 10
    return y2, k


def auroc(skor, pozitif):
    return float(stats.mannwhitneyu(skor[pozitif], skor[~pozitif]).statistic / (pozitif.sum() * (~pozitif).sum()))


print("gürültü oranı | kayıp türü | AUROC | en yüksek kayıplı 1000'de gerçek hata oranı | ilk %10'da yakalanan hata oranı")
for oran_ in (0.05, 0.10, 0.20):
    yn, kirli = gurultu(Yhav, oran_, 7)
    yn_t = torch.from_numpy(yn).to(cihaz)
    # içeride: tüm havuzla eğit, aynı havuzda kayıp
    Wb = egit_bas(Fhav, yn_t)
    kay_ic = F.cross_entropy(Fhav @ Wb[0] + Wb[1], yn_t, reduction="none").cpu().numpy()
    # katlama dışı: 5 katlama
    kay_dis = np.zeros(len(yn))
    kat = np.random.default_rng(8).permutation(len(yn)) % 5
    for f in range(5):
        tr = torch.from_numpy(np.where(kat != f)[0]).to(cihaz); va = torch.from_numpy(np.where(kat == f)[0]).to(cihaz)
        Wb = egit_bas(Fhav[tr], yn_t[tr])
        kay_dis[va.cpu().numpy()] = F.cross_entropy(Fhav[va] @ Wb[0] + Wb[1], yn_t[va], reduction="none").cpu().numpy()
    for ad_, kay in (("içeride", kay_ic), ("katlama dışı", kay_dis)):
        sira = np.argsort(-kay)
        ust = sira[:1000]; yuz = sira[:1000]
        print(f"  {oran_:.2f} | {ad_:12s} | {auroc(kay, kirli):.4f} | {kirli[ust].mean():.4f} | {kirli[sira[:1000]].sum()/kirli.sum():.4f}")
