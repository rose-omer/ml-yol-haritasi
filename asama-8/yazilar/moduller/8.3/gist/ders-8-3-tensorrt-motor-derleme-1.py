def derle(yol, onbellek=b"", calisma=2 << 30, profil=PROFIL, tf32=True, girdi=GIRDI, bicim=(3, 224, 224)):
    """ONNX -> serileştirilmiş plan. Döner: (plan baytı, saniye, zamanlama önbelleği baytı, günlük, ayrıştırma düğüm sayısı)."""
    L = Gunluk.olustur()
    b = trt.Builder(L)
    net = b.create_network(0)
    pr = trt.OnnxParser(net, L)
    if not pr.parse_from_file(yol):
        raise RuntimeError([pr.get_error(i).desc() for i in range(pr.num_errors)])
    cfg = b.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, calisma)
    cfg.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
    if not tf32:
        cfg.clear_flag(trt.BuilderFlag.TF32)
    p = b.create_optimization_profile()
    p.set_shape(girdi, (profil[0], *bicim), (profil[1], *bicim), (profil[2], *bicim))
    cfg.add_optimization_profile(p)
    tc = cfg.create_timing_cache(onbellek)
    cfg.set_timing_cache(tc, False)
    t = time.perf_counter()
    plan = b.build_serialized_network(net, cfg)
    sure = time.perf_counter() - t
    if plan is None:
        raise RuntimeError("derleme başarısız: " + " | ".join(m for s, m in L.kayit if s <= 1)[:300])
    return bytes(plan), sure, bytes(tc.serialize()), L, net.num_layers
