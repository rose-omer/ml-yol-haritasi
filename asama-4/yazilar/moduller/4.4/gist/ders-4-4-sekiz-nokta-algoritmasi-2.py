def ransac_F7(x1, x2, esik, p=0.99, maks=10000):
    n = len(x1)
    en_iyi = np.zeros(n, bool)
    gerek, i = maks, 0
    while i < min(gerek, maks):
        i += 1
        o = rng.choice(n, 7, replace=False)
        for F in yedi_nokta(x1[o], x2[o]):          # 1 ya da 3 aday
            ic = sampson(F, x1, x2) < esik
            if ic.sum() > en_iyi.sum():
                en_iyi = ic
                w = ic.mean()
                gerek = int(np.ceil(np.log(1 - p) / np.log(1 - w**7))) if w < 1 else 1
    F = sekiz_nokta(x1[en_iyi], x2[en_iyi])
    return F, sampson(F, x1, x2) < esik, i
