class Bellek:
    """Kısa süreli bellek: son k ileti (bağlam penceresi). Uzun süreli bellek: notlar + BM25 geri getirme."""

    def __init__(self, k=6):
        self.k, self.ileti, self.notlar = k, [], []

    def ekle(self, metin):
        self.ileti.append(metin)

    def kisa(self):
        return self.ileti[-self.k:]

    def yaz(self, metin):
        self.notlar.append(metin)

    def oku(self, sorgu, n=1):
        bm = BM25([jetonla(t, 5) for t in self.notlar])
        return [self.notlar[i] for i in bm.ara(jetonla(sorgu, 5), n)]
