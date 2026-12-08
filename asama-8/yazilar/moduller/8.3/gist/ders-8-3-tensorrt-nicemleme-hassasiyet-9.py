def derle_motor(onnx_yolu, plan_yolu):
    L = gunluk()
    b = trt.Builder(L)
    net = b.create_network(0)
    pr = trt.OnnxParser(net, L)
    if not pr.parse_from_file(str(onnx_yolu)):
        raise RuntimeError([pr.get_error(i).desc() for i in range(pr.num_errors)])
    cfg = b.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    p = b.create_optimization_profile()
    p.set_shape(GIRDI, (PROFIL[0], 3, 224, 224), (PROFIL[1], 3, 224, 224), (PROFIL[2], 3, 224, 224))
    cfg.add_optimization_profile(p)
    tc = cfg.create_timing_cache(ZAMANLAMA.read_bytes() if ZAMANLAMA.exists() else b"")
    cfg.set_timing_cache(tc, False)
    t = time.perf_counter()
    plan = b.build_serialized_network(net, cfg)
    sn = time.perf_counter() - t
    if plan is None:
        raise RuntimeError("derleme başarısız: " + " | ".join(m for s, m in L.kayit if s <= 1)[:300])
    ZAMANLAMA.write_bytes(bytes(tc.serialize()))
    Path(plan_yolu).write_bytes(bytes(plan))
    return sn, plan.nbytes, net.num_layers


def derle(adlar=None, no=1):
    trt_yukle()
    baslik(no, "Derleme: her model güçlü tipli ağ olarak, aynı profil (1, 8, 32), 2 GiB çalışma alanı")
    sonuc = {}
    for ad in (adlar or MODELLER):
        if not Path(onnx_yolu(ad)).exists():
            print(f"{ad:13s} ONNX yok, atlandı")
            continue
        eski = oku().get("derle", {}).get(ad)
        if eski and Path(g(ad + ".plan")).exists():
            sn, boyut, kat = eski["sure"], eski["plan"], eski["katman"]       # plan önbellekte: ilk derleme değerleri
        else:
            sn, boyut, kat = derle_motor(onnx_yolu(ad), g(ad + ".plan"))
        sonuc[ad] = dict(sure=sn, plan=boyut, katman=kat)
        print(f"{ad:13s} ağ {kat:3d} katman  derleme {sn:6.1f} sn  plan {boyut / 2 ** 20:6.1f} MiB   ({ACIKLAMA[ad]})")
    d = oku().get("derle", {})
    d.update(sonuc)
    kaydet("derle", d)
    print("\n(plan zaten diskteyse derleme atlanır ve ilk derlemenin süresi yazılır)")
