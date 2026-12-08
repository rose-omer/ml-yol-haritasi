def uzat(etiket):
    """l -> l' : boş, l1, boş, l2, ..., boş (boş = 0)."""
    out = [0]
    for c in etiket:
        out += [int(c), 0]
    return out

def lse(a, axis=None):
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)
    return (m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))).squeeze() if axis is not None \
        else float(m.squeeze() + np.log(np.sum(np.exp(a - m))))

def ctc_ileri(logp, etiket):
    """alpha_t(s) log uzayında; logp (T, C) log-olasılık; blank = 0. Dönüş: logalpha (T, S), log p(l|y)."""
    T = logp.shape[0]
    lp = uzat(etiket)
    S = len(lp)
    la = np.full((T, S), NEG)
    la[0, 0] = logp[0, lp[0]]
    if S > 1:
        la[0, 1] = logp[0, lp[1]]
    for t in range(1, T):
        for s in range(S):
            a = la[t - 1, s]
            if s >= 1:
                a = np.logaddexp(a, la[t - 1, s - 1])
            if s >= 2 and lp[s] != 0 and lp[s] != lp[s - 2]:
                a = np.logaddexp(a, la[t - 1, s - 2])
            la[t, s] = a + logp[t, lp[s]]
    toplam = la[T - 1, S - 1] if S == 1 else np.logaddexp(la[T - 1, S - 1], la[T - 1, S - 2])
    return la, float(toplam)

def ctc_geri(logp, etiket):
    """beta_t(s): t anındaki yayımı içeren geri değişken (Graves 2006 gösterimi)."""
    T = logp.shape[0]
    lp = uzat(etiket)
    S = len(lp)
    lb = np.full((T, S), NEG)
    lb[T - 1, S - 1] = logp[T - 1, lp[S - 1]]
    if S > 1:
        lb[T - 1, S - 2] = logp[T - 1, lp[S - 2]]
    for t in range(T - 2, -1, -1):
        for s in range(S):
            b = lb[t + 1, s]
            if s + 1 < S:
                b = np.logaddexp(b, lb[t + 1, s + 1])
            if s + 2 < S and lp[s] != 0 and lp[s] != lp[s + 2]:
                b = np.logaddexp(b, lb[t + 1, s + 2])
            lb[t, s] = b + logp[t, lp[s]]
    return lb

def ctc_kayip_grad(logits, etiket):
    """-log p(l|x) ve logits üzerinden gradyan: y - (1 / (p y)) sum_{s: l'_s = k} alpha beta."""
    logits = np.asarray(logits, dtype=np.float64)
    logp = logits - np.array([lse(r) for r in logits])[:, None]
    la, lpl = ctc_ileri(logp, etiket)
    lb = ctc_geri(logp, etiket)
    lp = uzat(etiket)
    T, C = logp.shape
    g = np.exp(logp).copy()
    for k in range(C):
        idx = [s for s, c in enumerate(lp) if c == k]
        if idx:
            sl = np.array([lse(la[t, idx] + lb[t, idx]) for t in range(T)])
            g[:, k] -= np.exp(sl - lpl - logp[:, k])
    return -lpl, g

def yol_birlestir(yol):
    """B: önce tekrarları sil, sonra boşları sil."""
    cikti, onceki = [], None
    for c in yol:
        if c != onceki and c != 0:
            cikti.append(c)
        onceki = c
    return tuple(cikti)

def kaba_kuvvet(logp, etiket):
    """Denklem (1): B(pi) = l olan bütün yolların olasılık toplamı; C^T yol."""
    T, C = logp.shape
    top, sayi = 0.0, 0
    for yol in itertools.product(range(C), repeat=T):
        if yol_birlestir(yol) == tuple(etiket):
            sayi += 1
            top += math.exp(sum(logp[t, c] for t, c in enumerate(yol)))
    return math.log(top), sayi
