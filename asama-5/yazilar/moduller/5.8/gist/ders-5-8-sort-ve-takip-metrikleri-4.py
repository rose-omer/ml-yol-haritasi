def kimlik(v, esik=0.5):
    """IDF1 (HOTA makalesi §4.2): küresel iz-iz Macar eşlemesi; maliyet = IDFN + IDFP."""
    G, Z = v["G"], v["Z"]
    ortak = np.zeros((G, Z)); gs = np.zeros(G); zs = np.zeros(Z)
    for gi, ti, S in zip(v["gt"], v["iz"], v["S"]):
        a, b = np.nonzero(S >= esik)
        ortak[gi[a], ti[b]] += 1
        gs[gi] += 1; zs[ti] += 1
    fp = np.zeros((G + Z, G + Z)); fn = np.zeros((G + Z, G + Z))
    fp[G:, :Z] = 1e10; fn[:G, Z:] = 1e10
    for g in range(G):
        fn[g, :Z] = gs[g]; fn[g, Z + g] = gs[g]
    for z in range(Z):
        fp[:G, z] = zs[z]; fp[z + G, z] = zs[z]
    fn[:G, :Z] -= ortak; fp[:G, :Z] -= ortak
    r_, c_ = linear_sum_assignment(fn + fp)
    IDFN = int(fn[r_, c_].sum()); IDFP = int(fp[r_, c_].sum()); IDTP = int(gs.sum()) - IDFN
    return kimlik_son(dict(IDTP=IDTP, IDFP=IDFP, IDFN=IDFN))
