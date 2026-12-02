class Dropout:
    """q = tutma olasılığı. Düşme olasılığı p = 1 - q (PyTorch'ta nn.Dropout(p) bu p'dir)."""
    def __init__(self, p=0.5, rng=None):
        self.q = 1.0 - p                              # bir birimin tutulma olasılığı
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.egitim = True                            # True: eğitim kipi, False: çıkarım kipi
        self.maske = None                             # geri geçiş için sakla
    def ileri(self, x):
        if not self.egitim:                           # çıkarımda hiçbir şey yapma
            return x
        tut = self.rng.random(x.shape) < self.q       # her eleman için bağımsız Bernoulli(q)
        self.maske = tut / self.q                     # tutulanlar 1/q, düşenler 0 (ters ölçekleme)
        return x * self.maske
    def geri(self, dy):
        return dy * self.maske                        # y = x * maske  =>  dL/dx = dL/dy * maske
