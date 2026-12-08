def soru_seti():
    """100 soru: 34 tek belge + 24 çok belge + 27 hesap gerektiren + 15 yanıtı olmayan."""
    S = []
    for n, (soru, _, _, kabul) in enumerate(SORULAR):
        S.append({"id": f"T{n + 1:02d}", "tur": "tek", "soru": soru, "olgular": [n], "gold": None,
                  "altin": kabul[0]})
    rng = np.random.default_rng(27)
    havuz = [int(x) for x in np.concatenate([rng.permutation(34), rng.permutation(34), rng.permutation(34)])]
    gorulen, ciftler = set(), []
    while len(ciftler) < 24:
        a = havuz.pop(0)
        for t, b in enumerate(havuz):
            if SORULAR[a][1] != SORULAR[b][1] and frozenset((a, b)) not in gorulen:
                havuz.pop(t)
                gorulen.add(frozenset((a, b)))
                ciftler.append((a, b))
                break
    for n, (a, b) in enumerate(ciftler):
        S.append({"id": f"C{n + 1:02d}", "tur": "cok", "olgular": [a, b], "gold": None,
                  "soru": f"Ders notlarından iki bilgiyi bul ve ikisini de yaz: (1) {OLGU[a][0]}; (2) {OLGU[b][0]}.",
                  "altin": f"{SORULAR[a][3][0]} ; {SORULAR[b][3][0]}"})
    for n, (o, soru, ifade) in enumerate(HESAP):
        g = hesap_gold(o, ifade)
        S.append({"id": f"H{n + 1:02d}", "tur": "hesap", "soru": soru, "olgular": [o], "gold": g,
                  "altin": f"{g:.10g}", "ifade": ifade})
    for n, (soru, _) in enumerate(YOK):
        S.append({"id": f"Y{n + 1:02d}", "tur": "yok", "soru": soru, "olgular": [], "gold": None,
                  "altin": "Bilmiyorum"})
    return S
