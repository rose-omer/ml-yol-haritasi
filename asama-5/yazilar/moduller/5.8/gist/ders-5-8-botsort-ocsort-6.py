def aci_fark(a, b):
    """İki yönün (radyan) en küçük mutlak farkı, [0, pi]."""
    return np.abs((a - b + np.pi) % (2 * np.pi) - np.pi)

def merkez(k):
    k = np.asarray(k, float)
    return np.array([(k[..., 0] + k[..., 2]) / 2, (k[..., 1] + k[..., 3]) / 2])

def tahmin_sort(x, P):
    x = x.copy()
    if x[6] + x[2] <= 0:                  # alan negatife gitmesin (Ders 0028, Hata 4)
        x[6] = 0.0
    return tahmin(x, P, F7, Q7)

class IzOC:
    def __init__(self, kutu, kimlik, t):
        self.x = np.r_[kutu_to_z(kutu), 0.0, 0.0, 0.0]
        self.P = P7.copy()
        self.id = kimlik
        self.gecen = 0                       # son güncellemeden beri kare
        self.isabet = 1
        self.son_t = t                       # son gözlemin kare numarası
        self.son_kutu = np.asarray(kutu, float).copy()
        self.x_son, self.P_son = self.x.copy(), self.P.copy()     # son gözlemdeki sonsal durum (ORU geri sarma noktası)
        self.gozlem = {t: np.asarray(kutu, float).copy()}

    def tahmin_et(self):
        self.x, self.P = tahmin_sort(self.x, self.P)
        self.gecen += 1
        return x_to_kutu(self.x)

    def yon(self, delta_t):
        """Son gözlemden delta_t kare önceki gözlem (yoksa daha yakın olan) ve yön teta_iz; yoksa (None, None)."""
        for k in range(delta_t, 0, -1):
            if self.son_t - k in self.gozlem:
                onceki = self.gozlem[self.son_t - k]
                d = merkez(self.son_kutu) - merkez(onceki)
                return onceki, math.atan2(d[1], d[0])
        return None, None

    def guncelle(self, kutu, t, oru=True):
        kutu = np.asarray(kutu, float)
        if oru and self.gecen > 1:           # ORU: son gözleme dön, sanal yörünge boyunca yeniden güncelle
            z1, z2 = kutu_to_z(self.son_kutu), kutu_to_z(kutu)
            n = t - self.son_t
            x, P = self.x_son.copy(), self.P_son.copy()
            for k in range(1, n):
                x, P = tahmin_sort(x, P)
                x, P = guncelle(x, P, z1 + (z2 - z1) * k / n, H7, R7)[:2]
            self.x, self.P = tahmin_sort(x, P)
        self.x, self.P = guncelle(self.x, self.P, kutu_to_z(kutu), H7, R7)[:2]
        self.gecen = 0
        self.isabet += 1
        self.son_t, self.son_kutu = t, kutu.copy()
        self.x_son, self.P_son = self.x.copy(), self.P.copy()
        self.gozlem[t] = kutu.copy()
        for eski in [k for k in self.gozlem if k < t - 12]:
            del self.gozlem[eski]
