def derle_motor(yol, plan, B):
    """trtexec --onnx=... --shapes=girdi:BxHxW eşdeğeri: min=opt=max=B, güçlü tipli ağ, 2 GiB çalışma alanı."""
    L = gunluk()
    b = trt.Builder(L)
    net = b.create_network(0)
    pr = trt.OnnxParser(net, L)
    if not pr.parse_from_file(str(yol)):
        raise RuntimeError([pr.get_error(i).desc() for i in range(pr.num_errors)])
    cfg = b.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    p = b.create_optimization_profile()
    sh = (B, 3, BOY, BOY)
    p.set_shape(GIRDI, sh, sh, sh)
    cfg.add_optimization_profile(p)
    tc = cfg.create_timing_cache(ZAMANLAMA.read_bytes() if ZAMANLAMA.exists() else b"")
    cfg.set_timing_cache(tc, False)
    t = time.perf_counter()
    pl = b.build_serialized_network(net, cfg)
    sn = time.perf_counter() - t
    if pl is None:
        raise RuntimeError("derleme başarısız: " + " | ".join(m for s, m in L.kayit if s <= 1)[:300])
    ZAMANLAMA.write_bytes(bytes(tc.serialize()))
    Path(plan).write_bytes(bytes(pl))
    return sn, pl.nbytes, net.num_layers
