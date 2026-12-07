class ByteTrack:
    """Makale §3, Algoritma 1. yuksek: tau; dusuk: alt sınır; yeni: yeni iz için en az skor; iou1/iou2: eşleme IoU eşikleri;
    A_max: kayıp izin tutulma süresi; gorunum1: birinci aşamada IoU + kosinüs (bizim ek deneyimiz)."""

    def __init__(self, yuksek=0.6, dusuk=0.1, yeni=None, iou1=0.2, iou2=0.2, A_max=30, n_init=2, ikinci=True,
                 gorunum1=False, t2=0.3):
        self.yuksek, self.dusuk = yuksek, dusuk
        self.yeni = yuksek if yeni is None else yeni
        self.iou1, self.iou2, self.A_max, self.n_init, self.ikinci = iou1, iou2, A_max, n_init, ikinci
        self.gorunum1, self.t2 = gorunum1, t2
        self.izler, self.sayac = [], 0

    def birinci(self, izler, kutu, oz):
        tah = np.array([iz.kutu() for iz in izler]).reshape(-1, 4)
        iou = iou_matris(tah, kutu)
        if not self.gorunum1:
            return iliskilendir(tah, kutu, self.iou1)
        d2 = np.array([kosinus_uzaklik(np.array(iz.galeri), oz) for iz in izler]).reshape(len(izler), len(kutu))
        C = 0.5 * (1 - iou) + 0.5 * d2
        cift = ata(C, (iou >= self.iou1) & (d2 <= self.t2))
        ki = {i for i, _ in cift}; kj = {j for _, j in cift}
        return cift, [i for i in range(len(izler)) if i not in ki], [j for j in range(len(kutu)) if j not in kj]

    def adim(self, kutu, skor, oz):
        kutu = np.asarray(kutu, float).reshape(-1, 4); skor = np.asarray(skor, float)
        for iz in self.izler:
            iz.tahmin_et()
        yuk = np.where(skor >= self.yuksek)[0]
        dus = np.where((skor >= self.dusuk) & (skor < self.yuksek))[0] if self.ikinci else np.zeros(0, int)
        onayli = [i for i, iz in enumerate(self.izler) if iz.onayli]
        gecici = [i for i, iz in enumerate(self.izler) if not iz.onayli]
        esles = []
        self.dusuk_es = []                      # ikinci aşamada eşleşen düşük skorlu tespit indeksleri (ölçüm için)
        # 1. aşama: onaylı (kayıp dahil) izler x yüksek skorlu kutular
        bos_iz = list(onayli); bos_y = list(yuk)
        if len(onayli) and len(yuk):
            cift, _, _ = self.birinci([self.izler[i] for i in onayli], kutu[yuk], oz[yuk])
            esles += [(onayli[i], yuk[j]) for i, j in cift]
            ki = {onayli[i] for i, _ in cift}; kj = {yuk[j] for _, j in cift}
            bos_iz = [i for i in onayli if i not in ki]; bos_y = [j for j in yuk if j not in kj]
        # onaysız izler x kalan yüksek skorlu kutular
        if len(gecici) and len(bos_y):
            tah = np.array([self.izler[i].kutu() for i in gecici])
            cift, _, _ = iliskilendir(tah, kutu[bos_y], self.iou1)
            esles += [(gecici[i], bos_y[j]) for i, j in cift]
            kj = {bos_y[j] for _, j in cift}
            bos_y = [j for j in bos_y if j not in kj]
        # 2. aşama: kalan onaylı izler x düşük skorlu kutular; yalnız IoU
        if len(bos_iz) and len(dus):
            tah = np.array([self.izler[i].kutu() for i in bos_iz])
            cift, _, _ = iliskilendir(tah, kutu[dus], self.iou2)
            esles += [(bos_iz[i], dus[j]) for i, j in cift]
            self.dusuk_es = [int(dus[j]) for _, j in cift]
        eslenen = set()
        for i, j in esles:
            iz = self.izler[i]
            iz.guncelle(kutu[j], oz[j])
            if not iz.onayli and iz.hits >= self.n_init:
                iz.onayli = True
            eslenen.add(i)
        self.izler = [iz for k, iz in enumerate(self.izler) if (k in eslenen) or (iz.onayli and iz.a <= self.A_max)]
        for j in bos_y:
            if skor[j] >= self.yeni:
                self.sayac += 1
                self.izler.append(IzDS(kutu[j], self.sayac, oz[j], 30))
        return np.array([[*iz.kutu(), iz.id] for iz in self.izler if iz.onayli and iz.a == 0]).reshape(-1, 5)
