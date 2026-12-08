def fp_yuvarla(x, bicim, doygun=True):
    """x'i verilen küçük kayan nokta biçimine en yakın-çift kuralıyla yuvarlar.

    Normal sayı: |x| = (1 + m/2^p) 2^E, adım 2^(E-p).
    Altnormal: üs E_min = 1 - yanlılık'ta sabit kalır, adım 2^(E_min - p).
    doygun=True: en büyük değeri aşan sonuç en büyük değere kırpılır (FP8 makalesi §2).
    doygun=False: aşan sonuç sonsuz olur (IEEE taşması).
    """
    e_bit, p, yanlilik, enbuyuk = bicim
    x = np.asarray(x, dtype=np.float64)
    isaret = np.sign(x)
    a = np.abs(x)
    _, us = np.frexp(a)                     # a = f * 2^us, f in [0.5, 1)
    E = (us - 1).astype(np.float64)         # a in [2^E, 2^(E+1))
    E = np.maximum(E, 1 - yanlilik)         # altnormal bölgede üs sabit
    adim = np.exp2(E - p)
    y = np.rint(a / adim) * adim            # np.rint: en yakına, eşitlikte çifte
    if doygun:
        y = np.minimum(y, enbuyuk)
    else:
        y = np.where(y > enbuyuk, np.inf, y)
    return isaret * y
