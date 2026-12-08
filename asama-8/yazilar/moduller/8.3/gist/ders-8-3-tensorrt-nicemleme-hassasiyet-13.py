def katman():
    def _rr():
        from polygraphy.comparator import RunResults
        return RunResults
    RunResults = sessiz(_rr)
    vx, vy, _ = veri_yukle()
    rng = np.random.default_rng(1)
    idx = np.sort(rng.choice(len(vx), 8, replace=False))
    np.save(GECICI / "0015_pg_girdi.npy", normla(vx[idx]))
    PG_VERI.write_text("import numpy as np\n\n\ndef load_data():\n    yield {'%s': np.load(r'%s')}\n"
                       % (GIRDI, GECICI / "0015_pg_girdi.npy"), encoding="utf-8")
    cik = blok_cikislari(onnx_fp32())
    baslik(1, "Polygraphy ile FP32 başvuru: ONNX Runtime, 17 blok çıkışı işaretli, 8 gerçek görüntü")
    rc, sn, log = pg_calistir(onnx_fp32(), cik, g("pg_ref.json"), False)
    print(f"çıkış kodu {rc}  süre {sn:.1f} sn  işaretlenen tensör {len(cik)}: {cik[:4]} ... {cik[-1]}")
    assert rc == 0, log[-600:]
    ref = sessiz(RunResults.load, g("pg_ref.json"))[0][1][0]
    baslik(2, "TensorRT motorları: aynı tensörler motor çıktısı olarak işaretli; blok başına SQNR (dB)")
    sonuc = {}
    for ad in ("fp16", "int8_ent", "int8_max", "fp8_max"):
        rc, sn, log = pg_calistir(onnx_yolu(ad), cik, g(f"pg_{ad}.json"), True)
        Path(g(f"pg_{ad}.log")).write_text(log, encoding="utf-8")
        if rc != 0 or not Path(g(f"pg_{ad}.json")).exists():
            print(f"{ad}: HATA kod {rc}: {log[-700:]}")
            continue
        r = sessiz(RunResults.load, g(f"pg_{ad}.json"))[0][1][0]
        s = [sqnr_db(ref[c], np.asarray(r[c], np.float32)) for c in cik]
        sonuc[ad] = s
        print(f"{ad:10s} derleme+koşu {sn:5.1f} sn  SQNR: " + " ".join(f"{v:5.1f}" for v in s))
    kaydet("katman", dict(cikislar=cik, sqnr=sonuc))
    baslik(3, "Hata kaynağı: bloktan bloğa SQNR düşüşü (INT8 entropi); en büyük iki düşüş")
    s = sonuc["int8_ent"]
    dus = [(s[i - 1] - s[i], cik[i], i) for i in range(1, len(s))]
    for d, c, i in sorted(dus, reverse=True)[:5]:
        print(f"blok çıkışı {c:9s} (sıra {i:2d}): SQNR {s[i - 1]:.2f} -> {s[i]:.2f} dB  düşüş {d:.2f} dB")
    kaydet("dusus", [(float(d), c, int(i)) for d, c, i in dus])
