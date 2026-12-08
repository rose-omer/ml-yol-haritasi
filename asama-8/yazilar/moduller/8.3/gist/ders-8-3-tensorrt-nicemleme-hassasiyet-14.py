def blok_adi_sirasi():
    """blok çıkışı sırası (1..16) -> 'layerX.Y' adı."""
    ad = []
    for k, n in zip((3, 4, 6, 3), (1, 2, 3, 4)):
        ad += [f"layer{n}.{j}" for j in range(k)]
    return ad


def karma():
    import torch
    trt_yukle()
    d = oku()
    dus = sorted(d["dusus"], reverse=True)
    secilen = [blok_adi_sirasi()[i - 1] for _, _, i in dus[:2]]
    baslik(1, "Hassas blokları seç: SQNR düşüşü en büyük iki bloğun evrişimleri FP16'da kalsın")
    print(f"seçilen bloklar: {secilen}")
    bd = blok_dugumleri(onnx_fp32())
    haric = [f"^{n}$" for b in secilen for n in bd[b]]
    print(f"FP16'da bırakılan evrişim düğümü sayısı: {len(haric)} / 53")
    yol, sn = nicemle("int8_hassas", "int8", "entropy", 256, haric)
    print(f"nicemleme {sn:.1f} sn  Q/DQ {dict(qdq_say(yol))}")
    derle(["int8_hassas"], no=2)
    kaydet("hassas_bloklar", secilen)
    baslik(3, "Hassas model: blok çıkışlarında SQNR (dB), FP32'ye göre (aynı 8 görüntü)")
    from polygraphy.comparator import RunResults
    cik = blok_cikislari(onnx_fp32())
    rc, sn, log = pg_calistir(onnx_yolu("int8_hassas"), cik, g("pg_int8_hassas.json"), True)
    assert rc == 0, log[-600:]
    ref = sessiz(RunResults.load, g("pg_ref.json"))[0][1][0]
    r = sessiz(RunResults.load, g("pg_int8_hassas.json"))[0][1][0]
    s = [sqnr_db(ref[c], np.asarray(r[c], np.float32)) for c in cik]
    print(f"int8_hassas derleme+koşu {sn:5.1f} sn  SQNR: " + " ".join(f"{v:5.1f}" for v in s))
    k = d["katman"]
    print(f"int8_ent    (karşılaştırma)           SQNR: " + " ".join(f"{v:5.1f}" for v in k["sqnr"]["int8_ent"]))
    k["sqnr"]["int8_hassas"] = s
    kaydet("katman", k)
