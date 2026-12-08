class Bus:
    def __init__(self):
        self.iletiler = collections.deque()

    def post(self, tur, kaynak, **veri):
        self.iletiler.append((tur, kaynak, veri))

    def pop_filtered(self, turler):
        while self.iletiler:
            m = self.iletiler.popleft()
            if m[0] in turler:
                return m
        return None

class Hat:
    """Pipeline: durum her seferinde BİR basamak ilerler; her basamakta STATE_CHANGED iletisi."""

    def __init__(self, ad, ogeler, canli=True, hatali=False):
        self.ad, self.ogeler, self.canli, self.hatali = ad, ogeler, canli, hatali
        self.durum, self.bus = "NULL", Bus()

    def set_state(self, hedef):
        i, j = DURUMLAR.index(self.durum), DURUMLAR.index(hedef)
        adim = 1 if j > i else -1
        sonuc = "SUCCESS"
        while i != j:
            yeni = DURUMLAR[i + adim]
            if adim == 1 and yeni == "PAUSED" and self.hatali:
                self.bus.post("ERROR", self.ogeler[-1], mesaj="not-negotiated (streaming stopped, reason not-negotiated)")
                return "FAILURE"
            if adim == 1 and yeni == "PAUSED" and self.canli:
                sonuc = "NO_PREROLL"  # canlı kaynak PAUSED'da veri üretmez: ön yükleme olmaz
            self.bus.post("STATE_CHANGED", self.ad, eski=self.durum, yeni=yeni,
                          bekleyen=DURUMLAR[j] if yeni != hedef else "VOID_PENDING")
            self.durum, i = yeni, i + adim
        return sonuc
