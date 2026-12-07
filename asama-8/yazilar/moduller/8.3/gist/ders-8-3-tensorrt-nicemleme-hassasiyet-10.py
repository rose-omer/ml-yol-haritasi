class Motor:
    def __init__(self, plan_yolu):
        import torch
        self.torch = torch
        self.L = gunluk()
        self.rt = trt.Runtime(self.L)
        bos0 = torch.cuda.mem_get_info()[0]
        self.eng = self.rt.deserialize_cuda_engine(Path(plan_yolu).read_bytes())
        self.ctx = self.eng.create_execution_context()
        self.bellek_mib = (bos0 - torch.cuda.mem_get_info()[0]) / 2 ** 20
        self.akis = torch.cuda.Stream()
        tip = {trt.float32: torch.float32, trt.float16: torch.float16}
        self.tip_girdi = tip[self.eng.get_tensor_dtype(GIRDI)]
        self.tip_cikti = tip[self.eng.get_tensor_dtype(CIKTI_AD)]

    def hazirla(self, batch):
        torch = self.torch
        assert self.ctx.set_input_shape(GIRDI, (batch, 3, 224, 224))
        self.x = torch.empty((batch, 3, 224, 224), device="cuda", dtype=self.tip_girdi)
        self.y = torch.empty(tuple(self.ctx.get_tensor_shape(CIKTI_AD)), device="cuda", dtype=self.tip_cikti)
        self.ctx.set_tensor_address(GIRDI, self.x.data_ptr())
        self.ctx.set_tensor_address(CIKTI_AD, self.y.data_ptr())

    def kos(self):
        assert self.ctx.execute_async_v3(self.akis.cuda_stream)

    def cikarim(self, x_gpu):
        self.x.copy_(x_gpu)
        self.akis.wait_stream(self.torch.cuda.current_stream())
        self.kos()
        self.akis.synchronize()
        return self.y.float().clone()

    def gpu_suresi(self, tekrar=40, isinma=20, tur=5):
        """Paylaşılan GPU'da gürültüye karşı: 5 turun medyanlarının en küçüğü."""
        return min(self._tur(tekrar, isinma) for _ in range(tur))

    def _tur(self, tekrar, isinma):
        torch = self.torch
        sure = []
        for i in range(isinma + tekrar):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(self.akis)
            self.kos()
            e1.record(self.akis)
            self.akis.synchronize()
            if i >= isinma:
                sure.append(e0.elapsed_time(e1))
        return statistics.median(sure)
