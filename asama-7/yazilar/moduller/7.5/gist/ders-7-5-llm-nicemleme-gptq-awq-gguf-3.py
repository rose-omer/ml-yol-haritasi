def obq_saf(W, H, bit, oran=0.0):
    """Aynı sütun sırasında OBQ: denk. (2) ile güncelle, denk. (3) ile ters Hessian'dan satır/sütun at (Cholesky yok).
    Izgara satır başına, başta sabit. gptq(grup=-1, blok=d_in) ile aynı sonucu vermeli."""
    W = W.astype(np.float64).copy()
    d_out, d_in = W.shape
    Hd, olu = sogutma(H, oran)
    W[:, olu] = 0.0
    s, z = afin_param(W, bit)
    Hi = np.linalg.inv(Hd)
    Q = np.zeros_like(W)
    for j in range(d_in):
        # kalan indeksler j..d_in-1; Hi şu an yalnız onların tersi (j. satır/sütun başta)
        w = W[:, j]
        q = afin_nicemle(w[:, None], s, z, bit)[1][:, 0]
        Q[:, j] = q
        delta = -((w - q) / Hi[0, 0])[:, None] * Hi[0:1, :]          # denk. (2): tüm kalan ağırlıklar
        W[:, j:] += delta
        Hi = (Hi - np.outer(Hi[:, 0], Hi[0, :]) / Hi[0, 0])[1:, 1:]  # denk. (3)
    return Q
