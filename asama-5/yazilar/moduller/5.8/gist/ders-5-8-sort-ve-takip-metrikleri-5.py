def hota(v):
    """HOTA (makale (13)-(21)); eşleme küresel hizalama skoru x benzerlik ile (TrackEval uygulaması)."""
    G, Z, A = v["G"], v["Z"], len(ALFA)
    pot = np.zeros((G, Z)); gs = np.zeros((G, 1)); zs = np.zeros((1, Z))
    for gi, ti, S in zip(v["gt"], v["iz"], v["S"]):
        den = S.sum(0)[None, :] + S.sum(1)[:, None] - S
        sj = np.zeros_like(S); mk = den > EPS
        sj[mk] = S[mk] / den[mk]
        pot[gi[:, None], ti[None, :]] += sj
        gs[gi] += 1; zs[0, ti] += 1
    glob = pot / (gs + zs - pot)
    esl = [np.zeros((G, Z)) for _ in ALFA]
    TP = np.zeros(A); FN = np.zeros(A); FP = np.zeros(A); loc = np.zeros(A)
    for gi, ti, S in zip(v["gt"], v["iz"], v["S"]):
        if len(gi) == 0:
            FP += len(ti); continue
        if len(ti) == 0:
            FN += len(gi); continue
        a, b = linear_sum_assignment(-(glob[gi[:, None], ti[None, :]] * S))
        for k, al in enumerate(ALFA):
            ok = S[a, b] >= al - EPS
            aa, bb = a[ok], b[ok]
            TP[k] += len(aa); FN[k] += len(gi) - len(aa); FP[k] += len(ti) - len(aa)
            if len(aa):
                loc[k] += S[aa, bb].sum()
                esl[k][gi[aa], ti[bb]] += 1
    assa = np.zeros(A)
    for k in range(A):
        ass = esl[k] / np.maximum(1, gs + zs - esl[k])
        assa[k] = (esl[k] * ass).sum() / max(1.0, TP[k])
    loca = np.maximum(1e-10, loc) / np.maximum(1e-10, TP)
    return hota_son(dict(TP=TP, FN=FN, FP=FP, AssA=assa, LocA=loca))
