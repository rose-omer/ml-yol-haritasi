def satir_k(ad, r, g=32):
    return "%-*s MOTA %6.2f IDF1 %6.2f HOTA %6.2f DetA %6.2f AssA %6.2f IDSW %5d FP %6d FN %6d" % (
        g, ad, 100 * r["c"]["MOTA"], 100 * r["i"]["IDF1"], 100 * r["h"]["HOTA"], 100 * r["h"]["DetA"].mean(),
        100 * r["h"]["AssA"].mean(), r["c"]["IDSW"], r["c"]["FP"], r["c"]["FN"])

def calistir(fabrika, seqler, kamera=None):
    sonuc, sure_, kare = {}, 0.0, 0
    for s in seqler:
        tr = fabrika()
        t0 = time.perf_counter()
        cik = []
        for t, (bx, cf) in enumerate(DET[s]):
            cik.append(tr.adim(bx, cf, (kamera or CMC)[s][t]))
        sure_ += time.perf_counter() - t0; kare += len(cik)
        sonuc[s] = degerlendir(GT[s], [(c[:, 4].astype(int), c[:, :4]) for c in cik])
    return sonuc, sure_, kare

def yaz(ad, fabrika, gruplar=("statik", "hareketli", "hepsi"), kamera=None, seqler=SEQ):
    r, sure_, kare = calistir(fabrika, seqler, kamera)
    SONUC[ad] = r
    for g in gruplar:
        ss = {"statik": STATIK, "hareketli": HAREKETLI, "hepsi": SEQ}[g]
        ss = [s for s in ss if s in r]
        if not ss:
            continue
        print(satir_k("%s [%s]" % (ad, g), birlestir([r[s] for s in ss]), 46) + ("  kare/sn %5.0f" % (kare / sure_) if g == gruplar[-1] else ""))
    return r

def grup(ad, g):
    ss = {"statik": STATIK, "hareketli": HAREKETLI, "hepsi": SEQ}[g]
    return birlestir([SONUC[ad][s] for s in ss])
