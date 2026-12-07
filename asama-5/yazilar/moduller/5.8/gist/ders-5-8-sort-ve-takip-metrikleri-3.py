def clear(v, esik=0.5):
    """CLEAR MOT (HOTA makalesi §4.1): kare başına Macar eşlemesi; bir önceki karedeki eşleşme +1000 ile korunur."""
    G = v["G"]
    son_iz = np.full(G, np.nan)          # her GT kimliğinin son eşleştiği iz (IDSW için)
    onceki = np.full(G, np.nan)          # bir önceki karedeki eşleşme (süreklilik ödülü)
    sayi = np.zeros(G); esl = np.zeros(G); parca = np.zeros(G)
    r = dict(TP=0, FP=0, FN=0, IDSW=0, motp=0.0)
    for gi, ti, S in zip(v["gt"], v["iz"], v["S"]):
        if len(gi) == 0:
            r["FP"] += len(ti); continue
        if len(ti) == 0:
            r["FN"] += len(gi); sayi[gi] += 1; continue
        M = 1000.0 * (ti[None, :] == onceki[gi[:, None]]) + S
        M[S < esik - EPS] = 0
        a, b = linear_sum_assignment(-M)
        ok = M[a, b] > EPS
        a, b = a[ok], b[ok]
        mg, mt = gi[a], ti[b]
        r["IDSW"] += int(np.sum(~np.isnan(son_iz[mg]) & (son_iz[mg] != mt)))
        sayi[gi] += 1; esl[mg] += 1
        yeni = np.isnan(onceki)
        son_iz[mg] = mt
        onceki[:] = np.nan; onceki[mg] = mt
        parca += yeni & ~np.isnan(onceki)
        r["TP"] += len(mg); r["FN"] += len(gi) - len(mg); r["FP"] += len(ti) - len(mg)
        r["motp"] += S[a, b].sum()
    r["Frag"] = int(np.sum(parca[parca > 0] - 1))
    r["gt"] = r["TP"] + r["FN"]
    return clear_son(r)


def clear_son(r):
    gt = max(1, r["TP"] + r["FN"])
    r["MOTA"] = (r["TP"] - r["FP"] - r["IDSW"]) / gt
    r["MOTP"] = r["motp"] / max(1, r["TP"])
    return r
