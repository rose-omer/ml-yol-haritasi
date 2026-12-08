def int8_vektorel(X, W):
    """Satır başına (X) ve sütun başına (W) absmax; C = X_i8 W_i8 * (Cx ⊗ Cw) / 127^2 (2208.07339 Bölüm 2.1)."""
    Cx = np.abs(X).max(1, keepdims=True)
    Cw = np.abs(W).max(0, keepdims=True)
    Xi = np.round(127 * X / Cx)
    Wi = np.round(127 * W / Cw)
    return (Xi @ Wi) * (Cx * Cw) / 127 ** 2

def int8_ayristirma(X, W, esik=6.0):
    """Denk. (8): |x| > esik içeren özellik boyutları O fp'de, kalan 8-bit. Döner (C, |O|)."""
    O = np.abs(X).max(0) > esik
    C = X[:, O] @ W[O, :]
    if (~O).any():
        C = C + int8_vektorel(X[:, ~O], W[~O, :])
    return C, int(O.sum())
