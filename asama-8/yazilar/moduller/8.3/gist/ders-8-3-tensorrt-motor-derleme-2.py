class Motor:
    """Planı yükler; tek profil, tek akış; girdi/çıktı tamponları torch CUDA tensörüdür."""

    def __init__(self, plan, girdi=GIRDI, cikti=CIKTI_AD):
        self.L = Gunluk.olustur()
        self.rt = trt.Runtime(self.L)
        t = time.perf_counter()
        self.eng = self.rt.deserialize_cuda_engine(plan)
        self.yukleme_sn = time.perf_counter() - t
        self.ctx = self.eng.create_execution_context()
        self.girdi, self.cikti = girdi, cikti
        self.akis = torch.cuda.Stream()
        self.tip = {trt.float32: torch.float32, trt.float16: torch.float16}[self.eng.get_tensor_dtype(girdi)]

    def hazirla(self, batch, bicim=(3, 224, 224)):
        self.ctx.set_input_shape(self.girdi, (batch, *bicim))
        cs = tuple(self.ctx.get_tensor_shape(self.cikti))
        self.x = torch.empty((batch, *bicim), device="cuda", dtype=self.tip)
        self.y = torch.empty(cs, device="cuda", dtype=self.tip)
        self.ctx.set_tensor_address(self.girdi, self.x.data_ptr())
        self.ctx.set_tensor_address(self.cikti, self.y.data_ptr())

    def kos(self):
        """Yalnız kuyruğa atar (girdi self.x içinde, GPU'da)."""
        ok = self.ctx.execute_async_v3(self.akis.cuda_stream)
        assert ok, "execute_async_v3 başarısız"

    def cikarim(self, x_gpu):
        self.x.copy_(x_gpu)
        self.akis.wait_stream(torch.cuda.current_stream())
        self.kos()
        self.akis.synchronize()
        return self.y.float().clone()
