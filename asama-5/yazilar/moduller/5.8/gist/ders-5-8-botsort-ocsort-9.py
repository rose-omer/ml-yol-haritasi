def dans_sahnesi(tohum_, T=400, N=12, en=640, boy=360, kw=50, kh=120, sigma=2.0):
    rr = np.random.default_rng(tohum_)
    konum = rr.uniform([80, 80], [en - 80, boy - 80], (N, 2))
    aci = rr.uniform(0, 2 * np.pi, N); hiz = rr.uniform(1.0, 4.0, N)
    sonraki = rr.integers(15, 45, N)
    ortulu = np.zeros(N, int)
    gt, det_k, det_s = [], [], []
    for t in range(T):
        for i in range(N):
            if t == sonraki[i]:                                            # ani yön ve hız değişimi
                aci[i] += rr.normal(0, np.pi / 2); hiz[i] = rr.uniform(1.0, 4.5); sonraki[i] = t + rr.integers(15, 45)
        konum += np.c_[hiz * np.cos(aci), hiz * np.sin(aci)]
        for i in range(N):
            if konum[i, 0] < 60 or konum[i, 0] > en - 60:
                aci[i] = np.pi - aci[i]; konum[i, 0] = np.clip(konum[i, 0], 60, en - 60)
            if konum[i, 1] < 70 or konum[i, 1] > boy - 70:
                aci[i] = -aci[i]; konum[i, 1] = np.clip(konum[i, 1], 70, boy - 70)
        kutu = np.c_[konum[:, 0] - kw / 2, konum[:, 1] - kh / 2, konum[:, 0] + kw / 2, konum[:, 1] + kh / 2]
        gt.append((np.arange(1, N + 1), kutu.copy(), np.ones(N, int), np.ones(N, int)))
        for i in range(N):
            if ortulu[i] == 0 and rr.random() < 0.02:
                ortulu[i] = rr.integers(6, 16)                             # tespit yok: örtülme
        gorunur = ortulu == 0
        ortulu = np.maximum(ortulu - 1, 0)
        det_k.append(kutu[gorunur] + rr.normal(0, sigma, (gorunur.sum(), 4)))
        det_s.append(np.full(gorunur.sum(), 0.9))
    return gt, det_k, det_s

def dans_calistir(fabrika, tohumlar=(0, 1, 2, 3, 4), sigma=2.0):
    sonuc = []
    for sd in tohumlar:
        gt, dk, ds = dans_sahnesi(sd, sigma=sigma)
        tr = fabrika()
        cik = [tr.adim(dk[t], ds[t], I23) for t in range(len(gt))]
        sonuc.append(degerlendir(gt, [(c[:, 4].astype(int), c[:, :4]) for c in cik]))
    return birlestir(sonuc), sonuc
