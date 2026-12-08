def bayraklar(ol, gt, A, gorunum, esik_b):
    """Bir olayın üç bayrağı: kamera, örtülme, benzer. Pencere [alt, t]: alt = min(son_t + 1, t - 4), en çok PENCERE kare."""
    t = ol["t"]
    alt = max(1, min(ol["son_t"] + 1, t - 4), t - PENCERE + 1)
    kam = float(np.linalg.norm(A[alt:t + 1, :, 2], axis=1).max())
    ort = 0.0
    for s in range(alt, t + 1):
        bg, ids, bx = gt_kutu(gt, s, ol["g"])
        if bg is None:
            continue
        alan = (bg[2] - bg[0]) * (bg[3] - bg[1])
        for i, b in zip(ids, bx):
            if i == ol["g"]:
                continue
            kes = max(0.0, min(bg[2], b[2]) - max(bg[0], b[0])) * max(0.0, min(bg[3], b[3]) - max(bg[1], b[1]))
            ort = max(ort, kes / alan)
    dist, h = None, None
    yo = ol["yeni_onceki"]
    if yo is not None and yo[1] != ol["g"] and t - yo[0] <= PENCERE:          # yeni iz yakın zamanda başka bir GT'yi izliyordu
        h = yo[1]
        bh, _, _ = gt_kutu(gt, t, h)
        if bh is not None:
            dist = gorunum(t, ol["gk"], bh)
    return dict(kamera=kam >= KAMERA_ESIK, ortulme=ort >= ORTULME_ESIK, benzer=dist is not None and dist <= esik_b,
                kam=kam, ort=ort, dist=dist, takas=h is not None)
