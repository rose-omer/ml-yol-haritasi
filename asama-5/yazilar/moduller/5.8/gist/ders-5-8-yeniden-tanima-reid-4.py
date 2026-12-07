def yeniden_sirala(qf, gf, k1=20, k2=6, lam=0.3):
    """qf, gf: L2 normalli öznitelikler. d = karesel Öklid, satır en büyüğüne bölünmüş. Dönüş: (nq, ng) son uzaklık."""
    nq = len(qf)
    f = np.concatenate([qf, gf]).astype(np.float64)
    n = len(f)
    d = np.maximum(2.0 - 2.0 * f @ f.T, 0.0)
    d = d / d.max(1, keepdims=True)
    sira = np.argsort(d, axis=1, kind="stable")
    V = np.zeros((n, n))
    for i in range(n):
        ileri = sira[i, :k1 + 1]
        geri = sira[ileri, :k1 + 1]
        kr = ileri[np.where(geri == i)[0]]                                  # k-karşılıklı komşular R(i, k1)
        kre = kr
        for c in kr:
            c_ileri = sira[c, :int(round(k1 / 2)) + 1]
            c_geri = sira[c_ileri, :int(round(k1 / 2)) + 1]
            c_kr = c_ileri[np.where(c_geri == c)[0]]                        # R(c, k1/2)
            if len(np.intersect1d(c_kr, kr)) > 2.0 / 3.0 * len(c_kr):        # genişletme kuralı
                kre = np.append(kre, c_kr)
        kre = np.unique(kre)
        w = np.exp(-d[i, kre])
        V[i, kre] = w / w.sum()
    if k2 != 1:                                                              # yerel sorgu genişletme
        V = np.stack([V[sira[i, :k2]].mean(0) for i in range(n)])
    Vt = torch.from_numpy(V).to(cihaz)
    jac = torch.empty(nq, n - nq, dtype=torch.float64, device=cihaz)
    for i in range(nq):
        mn = torch.minimum(Vt[i][None, :], Vt[nq:]).sum(1)
        mx = torch.maximum(Vt[i][None, :], Vt[nq:]).sum(1)
        jac[i] = 1 - mn / mx
    return (jac.cpu().numpy() * (1 - lam) + d[:nq, nq:] * lam)
