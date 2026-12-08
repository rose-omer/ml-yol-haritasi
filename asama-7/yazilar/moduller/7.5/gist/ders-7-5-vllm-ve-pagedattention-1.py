class BlokYoneticisi:
    """Fiziksel blokların ayırıcısı. Serbest liste KARIŞTIRILIR: bloklar bitişik olmak zorunda değildir (Şekil 6)."""

    def __init__(self, n_blok, B, tohum=0):
        self.n, self.B = n_blok, B
        sira = list(range(n_blok))
        random.Random(tohum).shuffle(sira)
        self.serbest = OrderedDict((b, None) for b in sira)
        self.ref = [0] * n_blok
        self.hash_blok, self.blok_hash = {}, {}      # ön ek önbelleği: zincir özeti <-> blok
        self.kopyalar = []                           # bekleyen yazınca-kopyala işleri (kaynak, hedef)
        self.stat = dict(cow=0, onek_blok=0)

    def bos(self):
        return len(self.serbest)

    def _al(self):
        if not self.serbest:
            raise BellekDoldu
        b, _ = self.serbest.popitem(last=False)
        h = self.blok_hash.pop(b, None)              # blok yeniden kullanılıyor: eski özetini sil
        if h is not None:
            self.hash_blok.pop(h, None)
        self.ref[b] = 1
        return b

    def _birak(self, b):
        self.ref[b] -= 1
        if self.ref[b] == 0:
            self.serbest[b] = None                   # listenin sonuna; özeti (varsa) kalır: ön ek önbelleği

    def gerekli_blok(self, dizi, hedef):
        """Dizi n_onb -> hedef token'a ilerlerken gereken YENİ fiziksel blok sayısı (yazınca kopyala dahil)."""
        B = self.B
        yeni = max(0, -(-hedef // B) - len(dizi.tablo))
        bi = dizi.n_onb // B
        if dizi.n_onb % B != 0 and bi < len(dizi.tablo) and self.ref[dizi.tablo[bi]] > 1 and dizi.n_onb < hedef:
            yeni += 1
        return yeni

    def ayir(self, dizi, hedef):
        if self.gerekli_blok(dizi, hedef) > self.bos():
            raise BellekDoldu
        B = self.B
        bi = dizi.n_onb // B
        if dizi.n_onb % B != 0 and bi < len(dizi.tablo) and self.ref[dizi.tablo[bi]] > 1 and dizi.n_onb < hedef:
            eski = dizi.tablo[bi]                    # paylaşılan, yarı dolu blok: yazmadan önce kopyala
            yeni = self._al()
            self.kopyalar.append((eski, yeni))
            self._birak(eski)
            dizi.tablo[bi] = yeni
            self.stat["cow"] += 1
        while len(dizi.tablo) < -(-hedef // B):
            dizi.tablo.append(self._al())

    def catalla(self, dizi):
        """Paralel örnekleme / ışın: tabloyu kopyala, her fiziksel blokun referans sayacını artır (veri kopyalanmaz)."""
        c = Dizi(dizi.tok)
        c.tablo, c.n_onb, c.istem, c.hedef = list(dizi.tablo), dizi.n_onb, dizi.istem, dizi.hedef
        for b in c.tablo:
            self.ref[b] += 1
        return c

    def birak(self, dizi):
        for b in dizi.tablo:
            self._birak(b)
        dizi.tablo = []

    # ---- ön ek önbelleği: tam bloğun özeti = hash(önceki blokların özeti, bu bloğun token'ları)
    def _zincir(self, onceki, tokenlar):
        return hash((onceki, tuple(tokenlar)))

    def onek_esle(self, dizi):
        B, h, n = self.B, 0, 0
        while (n + 1) * B <= len(dizi.tok) - 1:      # son token'ın logit'i gerekir: en az 1 token hesaplanmalı
            h2 = self._zincir(h, dizi.tok[n * B:(n + 1) * B])
            b = self.hash_blok.get(h2)
            if b is None:
                break
            if self.ref[b] == 0:
                del self.serbest[b]                  # serbest listedeki bloğu diriltir
            self.ref[b] += 1
            dizi.tablo.append(b)
            h, n = h2, n + 1
        dizi.n_onb = n * B
        self.stat["onek_blok"] += n
        return n * B

    def kaydet(self, dizi):
        B, h = self.B, 0
        for n in range(dizi.n_onb // B):
            h = self._zincir(h, dizi.tok[n * B:(n + 1) * B])
            b = dizi.tablo[n]
            if h not in self.hash_blok:
                self.hash_blok[h] = b
                self.blok_hash[b] = h
