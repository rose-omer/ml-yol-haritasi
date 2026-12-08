lse = np.zeros(T)
for i in range(Tr):
    ri = slice(i * Br, min((i + 1) * Br, T))
    n = ri.stop - ri.start
    ist["okunan"] += n * d                                         # Q_i bir kez
    Ot = np.zeros((n, d))
    li = np.zeros(n)
    mi = np.full(n, -np.inf)
    for j in range(Tc):
        if engelle(i, j):
            ist["atlanan"] += 1
            continue
        ist["hesaplanan"] += 1
        _, ci, S = blok_skor(i, j)
        ist["okunan"] += 2 * (ci.stop - ci.start) * d              # K_j, V_j
        mt = S.max(axis=1)
        m_yeni = np.maximum(mi, mt)
        m_k = np.where(np.isfinite(m_yeni), m_yeni, 0.0) if guvenli else m_yeni
        a = np.exp(mi - m_k)
        Pt = np.exp(S - m_k[:, None])
        li = a * li + Pt.sum(axis=1)
        Ot = a[:, None] * Ot + Pt @ V[ci]
        mi = m_yeni
    O[ri] = Ot / np.where(li == 0, 1, li)[:, None]                 # son bölme
    with np.errstate(divide="ignore"):
        lse[ri] = mi + np.log(li)                                  # yalnız logsumexp saklanır
    ist["yazilan"] += n * d + n
