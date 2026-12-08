def sureler(self, tekrar=150, isinma=30, tur=3):
    torch = self.torch
    out = []
    for _ in range(tur):
        for i in range(isinma + tekrar):
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(self.akis)
            self.kos()
            e1.record(self.akis)
            self.akis.synchronize()
            if i >= isinma:
                out.append(e0.elapsed_time(e1))
    return np.array(out)
