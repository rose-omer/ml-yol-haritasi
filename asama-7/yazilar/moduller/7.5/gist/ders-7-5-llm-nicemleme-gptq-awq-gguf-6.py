def q4_k(w):
    """Süper blok 256 = 8 alt blok x 32. Alt blok: w ~ d sc_j q - dmin m_j; sc_j ve m_j 6-bit; d, dmin fp16.
    Bayt: 128 (4-bit q) + 12 (8 sc + 8 m, 6'şar bit) + 2 + 2 = 144 / 256 = 4,5 bit/ağırlık. Bit düzeni birebir değil, matematik aynı."""
    b = w.reshape(-1, 8, 32)
    lo = np.minimum(b.min(2), 0.0)                       # alt blok minimumu, en çok 0 (m_j >= 0)
    hi = b.max(2)
    sc = (hi - lo) / 15.0                                 # alt blok ölçeği
    m = -lo                                               # alt blok kayması (>= 0)
    d = fp16(sc.max(1, keepdims=True) / 63)
    dmin = fp16(m.max(1, keepdims=True) / 63)
    dd = np.where(d == 0, 1.0, d)
    dmm = np.where(dmin == 0, 1.0, dmin)
    scq = np.clip(np.round(sc / dd), 0, 63)
    mq = np.clip(np.round(m / dmm), 0, 63)
    olcek = d * scq
    olcek_g = np.where(olcek == 0, 1.0, olcek)[..., None]
    q = np.clip(np.round((b + (dmin * mq)[..., None]) / olcek_g), 0, 15)
    return (olcek[..., None] * q - (dmin * mq)[..., None]).reshape(w.shape)
