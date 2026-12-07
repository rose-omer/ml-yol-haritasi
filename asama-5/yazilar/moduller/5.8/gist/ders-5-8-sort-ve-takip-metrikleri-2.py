class Iz:
    def __init__(self, kutu, kimlik):
        self.x = np.r_[kutu_to_z(kutu), 0.0, 0.0, 0.0]
        self.P = P7.copy()
        self.id = kimlik
        self.gecen = 0      # son güncellemeden beri kare (time_since_update)
        self.isabet = 0     # toplam eşleşme
        self.seri = 0       # ardışık eşleşme (hit_streak)

    def tahmin_et(self):
        if self.x[6] + self.x[2] <= 0:      # alan negatife gitmesin (Ders 0028, Hata 4)
            self.x[6] = 0.0
        self.x, self.P = tahmin(self.x, self.P, F7, Q7)
        if self.gecen > 0:
            self.seri = 0
        self.gecen += 1
        return x_to_kutu(self.x)

    def guncelle(self, kutu):
        self.x, self.P = guncelle(self.x, self.P, kutu_to_z(kutu), H7, R7)[:2]
        self.gecen = 0
        self.isabet += 1
        self.seri += 1


class Sort:
    def __init__(self, max_age=1, min_hits=3, iou_esik=0.3):
        self.max_age, self.min_hits, self.iou_esik = max_age, min_hits, iou_esik
        self.izler, self.kare, self.sayac = [], 0, 0

    def adim(self, tespit):
        """tespit (n,4) xyxy -> satırlar (x1,y1,x2,y2,id)."""
        self.kare += 1
        tespit = np.asarray(tespit, float).reshape(-1, 4)
        tah = np.array([iz.tahmin_et() for iz in self.izler]).reshape(-1, 4)
        gecerli = np.isfinite(tah).all(1)
        self.izler = [iz for iz, g in zip(self.izler, gecerli) if g]; tah = tah[gecerli]
        cift, _, bos_t = iliskilendir(tah, tespit, self.iou_esik)
        for i, j in cift:
            self.izler[i].guncelle(tespit[j])
        for j in bos_t:
            self.sayac += 1
            iz = Iz(tespit[j], self.sayac)
            iz.isabet = iz.seri = 1             # ilk tespit de bir isabettir
            self.izler.append(iz)
        cikis = []
        for iz in self.izler:
            if iz.gecen < 1 and (iz.seri >= self.min_hits or self.kare <= self.min_hits):
                cikis.append([*x_to_kutu(iz.x), iz.id])
        self.izler = [iz for iz in self.izler if iz.gecen <= self.max_age]
        return np.array(cikis).reshape(-1, 5)
