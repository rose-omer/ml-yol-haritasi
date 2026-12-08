def kalibrasyon_kumeleri(V):
    """Üç küme (her biri N_KAL görüntü): rastgele; yalnız parlak; karma = %50 gündüz + %25 gece + %25 yağmur.
    Duyarlılık sınaması için havuzdan 16 görüntü ayrılır; hiçbir kümede yer almaz."""
    rng = np.random.default_rng(TOHUM)
    n = len(V["Xh"])
    sira = rng.permutation(n)
    tut, havuz = sira[:16], sira[16:]
    lh = V["lh"]
    havuz_s = havuz[np.argsort(lh[havuz])]                  # parlaklığa göre artan
    rast = rng.choice(havuz, N_KAL, replace=False)
    parlak = havuz_s[-N_KAL:]
    gunduz = rng.choice(havuz_s[len(havuz_s) // 2:], N_KAL // 2, replace=False)
    gece = havuz_s[: N_KAL // 4]
    ygm = rng.choice(havuz_s[len(havuz_s) // 2:], N_KAL // 4, replace=False)
    Xk = np.concatenate([V["Xh"][gunduz], V["Xh"][gece],
                         np.stack([yagmur(V["Xh"][i], np.random.default_rng(TOHUM + 500 + int(i))) for i in ygm])])
    return dict(rastgele=V["Xh"][rast], parlak=V["Xh"][parlak], karma=Xk), V["Xh"][tut], dict(
        lum_rast=float(lh[rast].mean()), lum_parlak=float(lh[parlak].mean()),
        lum_karma=float(np.mean(list(lh[gunduz]) + list(lh[gece]) + [lh[i] * 0.85 for i in ygm])))
