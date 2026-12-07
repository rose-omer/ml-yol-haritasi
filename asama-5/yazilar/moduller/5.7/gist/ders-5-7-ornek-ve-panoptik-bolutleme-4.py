def pq_istat(gt, gt_kat, pr, pr_kat, st):
    """gt, pr: (H,W) segment kimliği haritaları; 0 = boş (GT'de void). gt_kat, pr_kat: {kimlik: sınıf}.
    st: {sınıf: [iou_toplam, TP, FP, FN]} biriktirilir. Eşleşme: aynı sınıf ve IoU > 0,5.
    IoU paydası: |p| + |g| - |p ∩ g| - |p ∩ void| (makale §4.2 void kuralı)."""
    G, P = gt.astype(np.int64), pr.astype(np.int64)
    nP = int(P.max()) + 1
    u, c = np.unique(G * nP + P, return_counts=True)
    ort = {(int(a // nP), int(a % nP)): int(n) for a, n in zip(u, c)}
    ga, pa = defaultdict(int), defaultdict(int)
    for (g, p), n in ort.items():
        ga[g] += n
        pa[p] += n
    gm, pm = set(), set()
    for (g, p), n in ort.items():
        if g == 0 or p == 0 or gt_kat[g] != pr_kat[p]:
            continue
        iou = n / (pa[p] + ga[g] - n - ort.get((0, p), 0))
        if iou > 0.5:
            assert g not in gm and p not in pm, "teklik bozuldu"
            gm.add(g)
            pm.add(p)
            s = st.setdefault(gt_kat[g], [0.0, 0, 0, 0])
            s[0] += iou
            s[1] += 1
    for g, k in gt_kat.items():
        if g not in gm and ga[g] > 0:
            st.setdefault(k, [0.0, 0, 0, 0])[3] += 1
    for p, k in pr_kat.items():
        if p not in pm and pa[p] > 0:
            if ort.get((0, p), 0) / pa[p] > 0.5:       # çoğu void üstünde: yok say
                continue
            st.setdefault(k, [0.0, 0, 0, 0])[2] += 1

def pq_ozet(st, kat_sema, filtre=None):
    """kat_sema: {sınıf: isthing}. filtre: None (hepsi), 1 (şeyler), 0 (dokular). Döner (PQ, SQ, RQ, n)."""
    pq = sq = rq = 0.0
    n = 0
    for k, th in kat_sema.items():
        if filtre is not None and th != filtre:
            continue
        iou, tp, fp, fn = st.get(k, [0.0, 0, 0, 0])
        if tp + fp + fn == 0:
            continue
        n += 1
        d = tp + 0.5 * fp + 0.5 * fn
        pq += iou / d
        sq += iou / tp if tp else 0.0
        rq += tp / d
    return (pq / n, sq / n, rq / n, n) if n else (0.0, 0.0, 0.0, 0)
