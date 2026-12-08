def cmc_map(D, qid, gid, qcam, gcam, kmax=20):
    """D: (nq, ng) uzaklık, küçük = benzer. Aynı kimlik VE aynı kamera olan galeri öğeleri sorgu için çöptür (junk) ve
    sıralamadan çıkarılır. Geçerli eşleşmesi olmayan sorgu atlanır. Dönüş: CMC (kmax,), mAP, sayılan sorgu sayısı."""
    cmc = np.zeros(kmax)
    ap_listesi = []
    for i in range(len(qid)):
        gecerli = ~((gid == qid[i]) & (gcam == qcam[i]))
        sira = np.argsort(D[i][gecerli], kind="stable")
        esles = (gid[gecerli][sira] == qid[i]).astype(np.float64)
        R = esles.sum()
        if R == 0:
            continue
        ilk = int(np.argmax(esles))                       # ilk doğru eşleşmenin 0 tabanlı sırası
        cmc[ilk:] += 1.0                                  # k >= ilk+1 için rank-k = 1
        kum = np.cumsum(esles)
        ap_listesi.append(float((kum / np.arange(1, len(esles) + 1) * esles).sum() / R))   # AP = (1/R) sum_k P@k rel_k
    n = len(ap_listesi)
    return cmc[:kmax] / n, float(np.mean(ap_listesi)), n


def cmc_map_kaba(D, qid, gid, qcam, gcam):
    """Saf Python doğrulaması: tanımı sözcük sözcük uygular, sklearn average_precision_score ile karşılaştırır."""
    r1, aps, aps_sk = 0, [], []
    for i in range(len(qid)):
        liste = [(D[i][j], gid[j] == qid[i]) for j in range(len(gid)) if not (gid[j] == qid[i] and gcam[j] == qcam[i])]
        liste.sort(key=lambda t: t[0])
        if not any(h for _, h in liste):
            continue
        r1 += liste[0][1]
        hit, toplam, ap = 0, sum(h for _, h in liste), 0.0
        for k, (_, h) in enumerate(liste, 1):
            if h:
                hit += 1
                ap += hit / k
        aps.append(ap / toplam)
        aps_sk.append(average_precision_score([h for _, h in liste], [-d for d, _ in liste]))
    return r1 / len(aps), float(np.mean(aps)), float(np.mean(aps_sk))
