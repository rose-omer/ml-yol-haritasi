class IzDS:
    def __init__(self, kutu, kimlik, oz=None, galeri_n=100):
        z = z_ds(kutu)
        self.x = np.r_[z, np.zeros(4)]
        self.P = P0_ds(z[3])
        self.id = kimlik
        self.a = 0                 # son güncellemeden beri kare (a_k)
        self.hits = 1
        self.onayli = False
        self.galeri = deque(maxlen=galeri_n)
        if oz is not None:
            self.galeri.append(oz)

    def tahmin_et(self):
        self.x, self.P = tahmin(self.x, self.P, F8, Q_ds(self.x[3]))
        self.x[3] = max(self.x[3], 1.0)
        self.a += 1

    def proje(self):
        return H8 @ self.x, H8 @ self.P @ H8.T + R_ds(self.x[3])

    def guncelle(self, kutu, oz=None):
        self.x, self.P = guncelle(self.x, self.P, z_ds(kutu), H8, R_ds(self.x[3]))[:2]
        self.a = 0
        self.hits += 1
        if oz is not None:
            self.galeri.append(oz)

    def kutu(self):
        return kutu_ds(self.x)
