class CifarOkuyucu(CalibrationDataReader):
    """get_next: {girdi_adı: dizi} sözlüğü, veri bitince None; rewind: başa sar."""

    def __init__(self, n=200, bs=10):
        idx = np.random.default_rng(0).choice(len(Xtr), n, replace=False)
        self.kumeler = [norm(Xtr[idx[i:i + bs]]) for i in range(0, n, bs)]
        self.it = iter(self.kumeler)

    def get_next(self):
        k = next(self.it, None)
        return None if k is None else {"girdi": k}

    def rewind(self):
