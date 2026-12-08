    def yogun(self, qv, k=100):
        return [int(i) for i in self.faiss.search(qv[None], k)[1][0]]

    def seyrek(self, soru, k=100):
        return self.bm.ara(jetonla(soru, 5), k)

    def karma(self, soru, qv, k=100):
        return r25.rrf([self.seyrek(soru), self.yogun(qv)], n=k)

def metrikler(sira, kumeler):
    """Kaynak recall@k: altın olguların kaçında en az bir altın parça ilk k'de. tümü@k: bütün olgular."""
    ilk = [next((r for r, i in enumerate(sira, 1) if i in k), None) for k in kumeler]
    s = {"rr": 1.0 / min(r for r in ilk if r) if any(ilk) else 0.0}
    for k in (1, 3, 5, 10, 20):
        s[f"recall@{k}"] = float(np.mean([r is not None and r <= k for r in ilk]))
        s[f"tumu@{k}"] = float(all(r is not None and r <= k for r in ilk))
    return s
