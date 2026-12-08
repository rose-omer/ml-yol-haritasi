def goruntule(durdur=True, esik=True, siralama=None):
    """Önden arkaya birleştirme. durdur: T < 1e-4 olunca piksel durur (kalan Gauss'lar atlanır); esik: α < 1/255 atlanır,
    α <= 0.99 kırpılır."""
    C = np.zeros((GENIS, GENIS, 3))
    T = np.ones((GENIS, GENIS))
    sayac = np.zeros((GENIS, GENIS), int)                       # pikselin işlediği Gauss sayısı
    for i in (sira if siralama is None else siralama):
        a_, b_, c_, _ = konik(S2_hepsi[i])
        dx, dy = px - uv_mu_hepsi[i, 0], py - uv_mu_hepsi[i, 1]
        G = np.exp(-0.5 * (a_ * dx * dx + 2 * b_ * dx * dy + c_ * dy * dy))
        alfa = opak[i] * G
        if esik:
            alfa = np.minimum(alfa, 0.99)
            gecerli = alfa >= 1.0 / 255.0
        else:
            gecerli = np.ones_like(alfa, bool)
        if durdur:
            gecerli &= T > 1e-4
        alfa = np.where(gecerli, alfa, 0.0)
        C += (T * alfa)[..., None] * renk[i][None, None, :]
        T = T * (1 - alfa)
        sayac += gecerli
    return C, T, sayac
