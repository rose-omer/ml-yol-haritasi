class BoTSort:
    """ByteTrack iskeleti (iki aşamalı eşleme) + (x, y, w, h) Kalman durumu + isteğe bağlı kamera hareketi telafisi.
    ReID kullanılmaz (Ultralytics varsayılanı gibi); IoU-ReID birleşimi ayrıca gösterilir (birlesik_maliyet)."""

    def __init__(self, cmc=True, yuksek=0.6, dusuk=0.1, iou1=0.2, iou2=0.2, A_max=30, n_init=2):
        self.cmc, self.yuksek, self.dusuk = cmc, yuksek, dusuk
        self.iou1, self.iou2, self.A_max, self.n_init = iou1, iou2, A_max, n_init
        self.izler, self.sayac = [], 0

    def adim(self, kutu, skor, A):
        kutu = np.asarray(kutu, float).reshape(-1, 4); skor = np.asarray(skor, float)
        for iz in self.izler:
            iz.tahmin_et()
            if self.cmc:
                iz.kamera(A)
        yuk = np.where(skor >= self.yuksek)[0]
        dus = np.where((skor >= self.dusuk) & (skor < self.yuksek))[0]
        onayli = [i for i, iz in enumerate(self.izler) if iz.onayli]
        gecici = [i for i, iz in enumerate(self.izler) if not iz.onayli]
        esles = []
        bos_iz, bos_y = list(onayli), list(yuk)
        if len(onayli) and len(yuk):                                       # 1. aşama
            tah = np.array([self.izler[i].kutu() for i in onayli])
            cift, _, _ = iliskilendir(tah, kutu[yuk], self.iou1)
            esles += [(onayli[i], yuk[j]) for i, j in cift]
            ki = {onayli[i] for i, _ in cift}; kj = {yuk[j] for _, j in cift}
            bos_iz = [i for i in onayli if i not in ki]; bos_y = [j for j in yuk if j not in kj]
        if len(gecici) and len(bos_y):                                     # onaysız izler x kalan yüksek
            tah = np.array([self.izler[i].kutu() for i in gecici])
            cift, _, _ = iliskilendir(tah, kutu[bos_y], self.iou1)
            esles += [(gecici[i], bos_y[j]) for i, j in cift]
            kj = {bos_y[j] for _, j in cift}
            bos_y = [j for j in bos_y if j not in kj]
        if len(bos_iz) and len(dus):                                       # 2. aşama
            tah = np.array([self.izler[i].kutu() for i in bos_iz])
            cift, _, _ = iliskilendir(tah, kutu[dus], self.iou2)
            esles += [(bos_iz[i], dus[j]) for i, j in cift]
        eslenen = set()
        for i, j in esles:
            iz = self.izler[i]
            iz.guncelle(kutu[j])
            if not iz.onayli and iz.hits >= self.n_init:
                iz.onayli = True
            eslenen.add(i)
        self.izler = [iz for k, iz in enumerate(self.izler) if (k in eslenen) or (iz.onayli and iz.a <= self.A_max)]
        for j in bos_y:
            self.sayac += 1
            self.izler.append(IzBot(kutu[j], self.sayac))
        return np.array([[*iz.kutu(), iz.id] for iz in self.izler if iz.onayli and iz.a == 0]).reshape(-1, 5)
