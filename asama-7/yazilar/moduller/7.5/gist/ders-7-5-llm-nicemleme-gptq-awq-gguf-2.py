def hessian(A):
    """H = 2 X X^T = 2 A^T A (girdi x girdi)."""
    return 2.0 * A.T @ A

def sogutma(H, oran=0.01):
    """Ölü sütunlar ve sönümleme (damping): H_jj = 0 ise 1; köşegene ortalama köşegenin %1'i eklenir."""
    H = H.copy()
    olu = np.diag(H) == 0
    H[olu, olu] = 1.0
    H += oran * np.mean(np.diag(H)) * np.eye(H.shape[0])
    return H, olu

def gptq(W, H, bit, grup=-1, blok=128, oran=0.01, sira=None, ayrinti=None):
    """GPTQ Algoritma 1 (2210.17323): Cholesky(H^-1)^T, blok blok sütun sütun nicemle, hatayı sağdakilere yay.
    Izgara: grup <= 0 ise başta satır başına tek (min-maks); grup > 0 ise her grubun ilk sütununda,
    o ana dek güncellenmiş ağırlıklardan bulunur (referans uygulama davranışı)."""
    W = W.astype(np.float64).copy()
    d_out, d_in = W.shape
    if sira is not None:
        W, H = W[:, sira], H[np.ix_(sira, sira)]
    Hd, olu = sogutma(H, oran)
    W[:, olu] = 0.0
    Hinv = np.linalg.inv(Hd)
    U = np.linalg.cholesky(Hinv).T                      # üst üçgen; U^T U = H^-1
    Q = np.zeros_like(W)
    if grup <= 0:
        s, z = afin_param(W, bit)
    else:
        assert blok % grup == 0 and d_in % blok == 0
    for i1 in range(0, d_in, blok):
        i2 = min(i1 + blok, d_in)
        W1 = W[:, i1:i2].copy()
        E1 = np.zeros_like(W1)
        U1 = U[i1:i2, i1:i2]
        for i in range(i2 - i1):
            if grup > 0 and i % grup == 0:
                s, z = afin_param(W1[:, i:i + grup], bit)
            w = W1[:, i]
            q = afin_nicemle(w[:, None], s, z, bit)[1][:, 0]
            Q[:, i1 + i] = q
            hata = (w - q) / U1[i, i]
            W1[:, i:] -= hata[:, None] * U1[i, i:][None, :]
            E1[:, i] = hata
        W[:, i2:] -= E1 @ U[i1:i2, i2:]
        if ayrinti is not None:
            ayrinti.append(float((E1 ** 2).sum()))
    if sira is not None:
        Qgeri = np.zeros_like(Q)
        Qgeri[:, sira] = Q
        Q = Qgeri
    return Q
