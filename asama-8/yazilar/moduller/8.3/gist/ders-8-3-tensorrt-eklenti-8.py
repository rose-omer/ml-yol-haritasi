def derle(onnx_yolu):
    """ONNX -> plan. Döner: (plan baytı, ağ katman sayısı, derleme süresi sn, günlük)."""
    L = Gunluk()
    b = trt.Builder(L)
    net = b.create_network(0)
    pr = trt.OnnxParser(net, L)
    if not pr.parse_from_file(str(onnx_yolu)):
        raise RuntimeError([pr.get_error(i).desc() for i in range(pr.num_errors)])
    cfg = b.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)
    p = b.create_optimization_profile()
    p.set_shape("dist", (PROFIL[0], N, 4), (PROFIL[1], N, 4), (PROFIL[2], N, 4))
    p.set_shape("cls", (PROFIL[0], N, NC), (PROFIL[1], N, NC), (PROFIL[2], N, NC))
    cfg.add_optimization_profile(p)
    t = time.perf_counter()
    plan = b.build_serialized_network(net, cfg)
    sure = time.perf_counter() - t
    if plan is None:
        raise RuntimeError("derleme başarısız: " + " | ".join(m for s, m in L.kayit if s <= 1)[:400])
    return bytes(plan), net.num_layers, sure, L


class Motor:
    def __init__(self, plan, ad):
        self.ad = ad
        self.L = Gunluk()
        self.rt = trt.Runtime(self.L)
        self.eng = self.rt.deserialize_cuda_engine(plan)
        assert self.eng is not None, [m for s, m in self.L.kayit if s <= 1]
        self.ctx = self.eng.create_execution_context()
        self.akis = torch.cuda.Stream()

    def hazirla(self, dist, cls):
        b = dist.shape[0]
        ok = self.ctx.set_input_shape("dist", tuple(dist.shape)) and self.ctx.set_input_shape("cls", tuple(cls.shape))
        assert ok, f"set_input_shape batch {b} reddedildi"
        self.dist, self.cls = dist, cls
        self.kutu = torch.empty((b, N, 4), device="cuda", dtype=torch.float32)
        self.skor = torch.empty((b, N), device="cuda", dtype=torch.float32)
        self.kimlik = torch.empty((b, N), device="cuda", dtype=torch.int32)
        for ad, t in (("dist", dist), ("cls", cls), ("kutu", self.kutu), ("skor", self.skor), ("kimlik", self.kimlik)):
            self.ctx.set_tensor_address(ad, t.data_ptr())

    def kos(self):
        assert self.ctx.execute_async_v3(self.akis.cuda_stream), "execute_async_v3 başarısız"
