print("\nTrackEval karşılaştırması (aynı izler):")
print("%-10s %-8s %12s %12s %12s" % ("takipçi", "alan", "bizim", "TrackEval", "fark"))
enb = 0.0
for ad in TAKIPCI:
    kl = CALISMA / "izciler" / ad / "data"
    kl.mkdir(parents=True, exist_ok=True)
    for s in TEST:
        yaz_iz(kl / (s + ".txt"), CIKIS[(ad, SECILEN[ad], s)])
    te = trackeval_calistir(ad, TEST)["COMBINED_SEQ"]["pedestrian"]
    b = TESTR[ad]
    for ad2, x, y in [("IDF1", b["i"]["IDF1"], te["Identity"]["IDF1"]), ("HOTA", b["h"]["HOTA"], np.mean(te["HOTA"]["HOTA"])),
                      ("MOTA", b["c"]["MOTA"], te["CLEAR"]["MOTA"]), ("IDSW", b["c"]["IDSW"], te["CLEAR"]["IDSW"])]:
        enb = max(enb, abs(x - y))
        k_ = 100 if ad2 != "IDSW" else 1
        print("%-10s %-8s %12.6f %12.6f %12.2e" % (ad, ad2, k_ * x, k_ * y, abs(x - y)))
print("en büyük mutlak fark (oran birimi) = %.2e" % enb)
