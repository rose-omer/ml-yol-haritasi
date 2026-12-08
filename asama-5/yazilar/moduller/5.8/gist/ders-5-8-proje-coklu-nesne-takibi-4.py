def olaylar(gt, iz):
    """CLEAR eşlemesinin IDSW olayları (HOTA §4.1 ve denklem 44): bir GT kimliğinin önceki TP'sindeki iz kimliğinden
    farklı bir izle eşleşmesi. Ders 0029 clear() ile aynı kural; kimlikler özgün kalır. Dönüş: olay listesi."""
    son_iz, son_t, onceki, iz_son, ev = {}, {}, {}, {}, []
    for t, ((gid, gk, gs, gb), (tid, tk)) in enumerate(zip(gt, iz)):
        S = iou_matris(gk, tk) if len(gid) and len(tid) else np.zeros((len(gid), len(tid)))
        sil = np.zeros(0, int)
        if len(gid) and len(tid):
            M = S.copy(); M[M < 0.5 - EPS] = 0
            r, c = linear_sum_assignment(-M)
            ok = M[r, c] > EPS
            r, c = r[ok], c[ok]
            sil = c[np.isin(gs[r], DISTRAKTOR)]
        kt = np.setdiff1d(np.arange(len(tid)), sil)
        kg = np.where((gb != 0) & (gs == 1))[0]
        gi, ti, S = gid[kg], tid[kt], S[np.ix_(kg, kt)]
        if len(gi) == 0 or len(ti) == 0:
            continue
        onc = np.array([onceki.get(int(g), -1) for g in gi])
        M = 1000.0 * (ti[None, :] == onc[:, None]) + S
        M[S < 0.5 - EPS] = 0
        a, b = linear_sum_assignment(-M)
        ok = M[a, b] > EPS
        a, b = a[ok], b[ok]
        yeni_onceki = {}
        for i, j in zip(a, b):
            g, z = int(gi[i]), int(ti[j])
            if g in son_iz and son_iz[g] != z:
                ev.append(dict(t=t, g=g, eski=son_iz[g], yeni=z, son_t=son_t[g], gk=gk[kg[i]].copy(), zk=tk[kt[j]].copy(),
                               yeni_onceki=iz_son.get(z)))
            yeni_onceki[g] = z
        for g, z in yeni_onceki.items():
            son_iz[g] = z; son_t[g] = t; iz_son[z] = (t, g)
        onceki = yeni_onceki
    return ev
