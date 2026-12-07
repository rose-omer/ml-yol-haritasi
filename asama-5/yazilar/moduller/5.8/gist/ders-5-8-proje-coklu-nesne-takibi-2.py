def kos(ad, tau, seqler):
    for s in seqler:
        if (ad, tau, s) in CIKIS:
            continue
        tr = TAKIPCI[ad](tau)
        cik = []
        t0 = time.perf_counter()
        for bx, cf in DET[s]:
            cik.append(tr.adim(bx, cf))
        SURE[(ad, tau, s)] = (time.perf_counter() - t0, len(cik))
        CIKIS[(ad, tau, s)] = cik
        SONUC[(ad, tau, s)] = degerlendir(GT[s], [(c[:, 4].astype(int), c[:, :4]) for c in cik])
    return birlestir([SONUC[(ad, tau, s)] for s in seqler])
