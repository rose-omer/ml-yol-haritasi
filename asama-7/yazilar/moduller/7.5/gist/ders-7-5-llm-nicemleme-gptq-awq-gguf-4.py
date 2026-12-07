def awq_ara(W, A, bit, grup, n_izgara=21, n_tok=2048):
    """Denk. (5): s = sX^alpha, alpha in [0,1] ızgara araması; L(s) = ||Q(W diag(s)) diag(s)^-1 X - W X||.
    sX: kanal başına ortalama |aktivasyon|. s, referans uygulamadaki gibi sqrt(max*min) ile normlanır."""
    A = A[:n_tok]
    sx = np.maximum(np.abs(A).mean(0), 1e-8)
    ref = A @ W.T
    en_iyi = (1e300, 0.0, np.ones(W.shape[1]))
    egri = []
    for a in np.linspace(0.0, 1.0, n_izgara):
        s = sx ** a
        s = s / math.sqrt(s.max() * s.min())
        Wh = rtn(W * s[None, :], bit, grup) / s[None, :]
        hata = float(((A @ Wh.T - ref) ** 2).mean())
        egri.append((a, hata))
        if hata < en_iyi[0]:
            en_iyi = (hata, a, s)
    return en_iyi[1], en_iyi[2], rtn(W * en_iyi[2][None, :], bit, grup) / en_iyi[2][None, :], egri
