    sure = {"hazirla": 40, "egit": 12, "degerlendir": 2}                     # dakika, varsayım
    alt = {"hazirla": ["egit", "degerlendir"], "egit": ["degerlendir"], "degerlendir": []}
    # senaryo: (doğrudan kirlenen aşamalar, çıktısı değişen aşamalar)
    senaryolar = {
        "değişiklik yok": (set(), set()),
        "egit.lr değişti": ({"egit"}, {"egit", "degerlendir"}),
        "hazirla.kare_adim değişti": ({"hazirla"}, {"hazirla", "egit", "degerlendir"}),
        "hazirla.py'ye yorum (çıktı aynı)": ({"hazirla"}, set()),
    }
    for ad, (dogrudan, cikti_degisen) in senaryolar.items():
        kirli, kuyruk = set(), list(dogrudan)
        while kuyruk:
            a = kuyruk.pop()
            if a in kirli:
                continue
            kirli.add(a)
            if a in cikti_degisen:                                           # çıktı değiştiyse alt aşamalar kirlenir
                kuyruk.extend(alt[a])
        t = sum(sure[a] for a in kirli)
        yaz(f"{ad:34s}: koşan {sorted(kirli)!s:42s} {t:3d} dk  (hep baştan: {sum(sure.values())} dk)")
    yaz(f"hızlanma, egit.lr durumu: {sum(sure.values()) / (sure['egit'] + sure['degerlendir']):.2f}x")
