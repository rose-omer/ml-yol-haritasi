class DeepSort:
    """Makale §2: tentative -> confirmed; (lambda, kapılar) maliyeti; eşleme kademesi; IoU son aşaması."""

    def __init__(self, lam=0.0, t2=0.2, kademe=True, A_max=30, n_init=3, galeri_n=100, iou_esik=0.3, gorunum_kapisi=True):
        self.lam, self.t2, self.kademe, self.A_max, self.n_init = lam, t2, kademe, A_max, n_init
        self.galeri_n, self.iou_esik, self.gk = galeri_n, iou_esik, gorunum_kapisi
        self.izler, self.sayac = [], 0

    def maliyet(self, izler, kutu, oz):
        n, m = len(izler), len(kutu)
        d1 = np.zeros((n, m)); d2 = np.zeros((n, m))
        Z = np.array([z_ds(k) for k in kutu]).reshape(m, 4)
        for i, iz in enumerate(izler):
            y, S = iz.proje()
            d1[i] = mahalanobis_kare(y, S, Z)
            d2[i] = kosinus_uzaklik(np.array(iz.galeri), oz)
        izinli = d1 <= KAPI
        if self.gk:
            izinli &= d2 <= self.t2
        return self.lam * d1 + (1 - self.lam) * d2, izinli

    def adim(self, kutu, skor, oz):
        kutu = np.asarray(kutu, float).reshape(-1, 4)
        for iz in self.izler:
            iz.tahmin_et()
        onayli = [i for i, iz in enumerate(self.izler) if iz.onayli]
        gecici = [i for i, iz in enumerate(self.izler) if not iz.onayli]
        bos_t = list(range(len(kutu)))
        esles = []
        if len(onayli) and len(kutu):
            C, B = self.maliyet([self.izler[i] for i in onayli], kutu, oz)
            bos_iz = list(range(len(onayli)))
            kademeler = range(1, self.A_max + 1) if self.kademe else [None]
            for n in kademeler:
                satirlar = [r for r in bos_iz if n is None or self.izler[onayli[r]].a == n]
                if not satirlar or not bos_t:
                    continue
                alt = ata(C[np.ix_(satirlar, bos_t)], B[np.ix_(satirlar, bos_t)])
                for a_, b_ in alt:
                    esles.append((onayli[satirlar[a_]], bos_t[b_]))
                kul_r = {satirlar[a_] for a_, _ in alt}; kul_t = {bos_t[b_] for _, b_ in alt}
                bos_iz = [r for r in bos_iz if r not in kul_r]
                bos_t = [j for j in bos_t if j not in kul_t]
            kalan_onayli = [onayli[r] for r in bos_iz]
        else:
            kalan_onayli = list(onayli)
        # son aşama: IoU; onaysız izler ve a = 1 olan eşleşmemiş onaylı izler (makale §2.3)
        aday = gecici + [i for i in kalan_onayli if self.izler[i].a == 1]
        if len(aday) and len(bos_t):
            tah = np.array([self.izler[i].kutu() for i in aday])
            cift, _, _ = iliskilendir(tah, kutu[bos_t], self.iou_esik)
            for i, j in cift:
                esles.append((aday[i], bos_t[j]))
            kul_t = {bos_t[j] for _, j in cift}
            bos_t = [j for j in bos_t if j not in kul_t]
        eslenen = set()
        for i, j in esles:
            iz = self.izler[i]
            iz.guncelle(kutu[j], oz[j])
            if not iz.onayli and iz.hits >= self.n_init:
                iz.onayli = True
            eslenen.add(i)
        # silme: onaysız ve eşleşmeyen; onaylı ve a > A_max
        self.izler = [iz for k, iz in enumerate(self.izler) if (k in eslenen) or (iz.onayli and iz.a <= self.A_max)]
        for j in bos_t:
            self.sayac += 1
            self.izler.append(IzDS(kutu[j], self.sayac, oz[j], self.galeri_n))
        return np.array([[*iz.kutu(), iz.id] for iz in self.izler if iz.onayli and iz.a == 0]).reshape(-1, 5)
