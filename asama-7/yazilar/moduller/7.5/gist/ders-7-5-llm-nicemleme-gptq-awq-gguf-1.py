def afin_param(w, bit):
    """Son eksen boyunca min-maks afin parametreleri: s = (max-min)/(2^N-1), z = round(-min/s). r = s (q - z)."""
    lo, hi = w.min(-1, keepdims=True), w.max(-1, keepdims=True)
    s = (hi - lo) / (2 ** bit - 1)
    s = np.where(s == 0, 1.0, s)
    z = np.round(-lo / s)
    return s, z

def afin_nicemle(w, s, z, bit):
    """q = clip(round(w/s) + z, 0, 2^N-1); geri açılmış deger s (q - z). Döner: (q, w_hat)."""
    q = np.clip(np.round(w / s) + z, 0, 2 ** bit - 1)
    return q, s * (q - z)

def rtn(W, bit, grup=-1, simetrik=False):
    """Yuvarlamaya en yakın nicemleme. W (çıkış, girdi); grup girdi ekseninde; grup <= 0: satır başına tek ölçek."""
    d_out, d_in = W.shape
    g = d_in if grup <= 0 else grup
    assert d_in % g == 0
    Wg = W.reshape(d_out, d_in // g, g)
    if simetrik:
        _, Wh = simetrik_nicemle(Wg, bit)
    else:
        s, z = afin_param(Wg, bit)
        _, Wh = afin_nicemle(Wg, s, z, bit)
    return Wh.reshape(d_out, d_in)
