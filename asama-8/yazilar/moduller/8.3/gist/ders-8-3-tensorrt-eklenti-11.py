    baslik("G5", "gecikme (tek çağrı, eşzamanlı; 9 tur serpiştirilmiş, her turun medyanı, en küçüğü)")
    sonuc = {}
    for bt in (1, 8):
        dd, cc = girdiler(bt)
        for mt in motorlar.values():
            mt.hazirla(dd, cc)

        def torch_fn():
            ref_coz(dd, cc, tab)
            torch.cuda.synchronize()

        def motor_fn(mt):
            def f():
                with torch.cuda.stream(mt.akis):
                    mt.kos()
                mt.akis.synchronize()
            return f

        def cekirdek_fn():
            kutu = torch.empty((bt, N, 4), device="cuda")
            skor = torch.empty((bt, N), device="cuda")
            kimlik = torch.empty((bt, N), device="cuda", dtype=torch.int32)
            meta = meta_dizisi(IMG, STRIDES)
            tb = torch.empty((N, 3), device="cuda")
            def f():
                cekirdekleri_calistir(dd.data_ptr(), cc.data_ptr(), kutu.data_ptr(), skor.data_ptr(), kimlik.data_ptr(),
                                      tb.data_ptr(), bt, N, NC, meta, 3)
                cp.cuda.Stream.null.synchronize()
            return f

        yarislar = {"torch": torch_fn, "std": motor_fn(motorlar["std"]), "v3": motor_fn(motorlar["v3"]),
                    "qdp": motor_fn(motorlar["qdp"]), "cekirdek": cekirdek_fn()}
        tur = {k: [] for k in yarislar}
        for _ in range(9):
            for k, f in yarislar.items():
                tur[k].append(sure_olc(f, tekrar=100, isinma=10))
        sonuc[bt] = {k: min(v) for k, v in tur.items()}
        print(f"batch {bt}: " + "  ".join(f"{k}={min(v):.3f}" for k, v in tur.items()) + " ms (tur medyanlarının en küçüğü)")
        print(f"         " + "  ".join(f"{k}={max(v):.3f}" for k, v in tur.items()) + " ms (tur medyanlarının en büyüğü)")
