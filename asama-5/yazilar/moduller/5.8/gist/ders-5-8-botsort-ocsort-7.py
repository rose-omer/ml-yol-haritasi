class OCSort:
    """Makale §4, Algoritma 1. oru/ocm/ocr bayrakları kapalıyken SORT'tur (aynı yaşam döngüsüyle).
    lam: denklem (8) ağırlığı; delta_t: OCM yönü için gözlemler arası kare; tau: tespit eşiği; min_hits: çıktı için toplam isabet."""

    def __init__(self, oru=True, ocm=True, ocr=True, tau=0.5, iou_esik=0.3, lam=0.2, delta_t=3, max_age=30, min_hits=3,
                 ocm_min_piksel=0.0):
        self.oru, self.ocm, self.ocr, self.tau, self.iou_esik = oru, ocm, ocr, tau, iou_esik
        self.lam, self.delta_t, self.max_age, self.min_hits = lam, delta_t, max_age, min_hits
        self.ocm_min = ocm_min_piksel
        self.izler, self.sayac, self.t = [], 0, 0

    def maliyet(self, tah, kutu):
        """Denklem (8): C = -IoU + lambda * C_v, C_v: iz yönü ile niyet yönü arasındaki açı farkı (radyan)."""
        C = -iou_matris(tah, kutu)
        if self.ocm and len(self.izler) and len(kutu):
            cm = merkez(kutu).T                                          # (m, 2)
            for i, iz in enumerate(self.izler):
                onceki, teta_iz = iz.yon(self.delta_t)
                if onceki is None:
                    continue
                if np.hypot(*(merkez(iz.son_kutu) - merkez(onceki))) < self.ocm_min:
                    continue
                d = cm - merkez(onceki)
                teta_niyet = np.arctan2(d[:, 1], d[:, 0])
                C[i] += self.lam * aci_fark(teta_iz, teta_niyet)
        return C

    def adim(self, kutu, skor, A=None):
        self.t += 1
        kutu = np.asarray(kutu, float).reshape(-1, 4); skor = np.asarray(skor, float)
        kutu = kutu[skor >= self.tau]
        tah = np.array([iz.tahmin_et() for iz in self.izler]).reshape(-1, 4)
        gecerli = np.isfinite(tah).all(1)
        self.izler = [iz for iz, g in zip(self.izler, gecerli) if g]; tah = tah[gecerli]
        n, m = len(self.izler), len(kutu)
        eslesen, bos_i, bos_j = [], list(range(n)), list(range(m))
        if n and m:
            C = self.maliyet(tah, kutu)
            es = macar_n3(C + 1.0)[0]
            iou = iou_matris(tah, kutu)
            eslesen = [(i, int(es[i])) for i in range(n) if es[i] >= 0 and iou[i, es[i]] >= self.iou_esik]
            ki = {i for i, _ in eslesen}; kj = {j for _, j in eslesen}
            bos_i = [i for i in range(n) if i not in ki]; bos_j = [j for j in range(m) if j not in kj]
        if self.ocr and len(bos_i) and len(bos_j):               # OCR: son gözlem kutusu x kalan tespitler
            son = np.array([self.izler[i].son_kutu for i in bos_i])
            cift, _, _ = iliskilendir(son, kutu[bos_j], self.iou_esik)
            yeni = [(bos_i[a], bos_j[b]) for a, b in cift]
            eslesen += yeni
            ki = {i for i, _ in yeni}; kj = {j for _, j in yeni}
            bos_i = [i for i in bos_i if i not in ki]; bos_j = [j for j in bos_j if j not in kj]
        for i, j in eslesen:
            self.izler[i].guncelle(kutu[j], self.t, self.oru)
        for j in bos_j:
            self.sayac += 1
            self.izler.append(IzOC(kutu[j], self.sayac, self.t))
        cikis = [[*x_to_kutu(iz.x), iz.id] for iz in self.izler if iz.gecen == 0 and iz.isabet >= self.min_hits]
        self.izler = [iz for iz in self.izler if iz.gecen <= self.max_age]
        return np.array(cikis).reshape(-1, 5)
