def acgozlu(logp):
    """Her t için argmax, sonra B."""
    return yol_birlestir(np.argmax(logp, axis=1).tolist())

def isin_arama(logp, genislik=10):
    """Önek ışın araması (log uzayı): her önek için (boşla biten, boşsuz biten) log olasılıkları."""
    T, C = logp.shape
    huzme = {(): (0.0, NEG)}
    for t in range(T):
        yeni = {}

        def ekle(pre, pb, pnb):
            ob, onb = yeni.get(pre, (NEG, NEG))
            yeni[pre] = (np.logaddexp(ob, pb), np.logaddexp(onb, pnb))

        for pre, (pb, pnb) in huzme.items():
            top = np.logaddexp(pb, pnb)
            ekle(pre, top + logp[t, 0], NEG)                      # boş: önek değişmez
            if pre:
                ekle(pre, NEG, pnb + logp[t, pre[-1]])            # son harf tekrarı: önek değişmez
            for c in range(1, C):
                p = logp[t, c]
                if pre and pre[-1] == c:
                    ekle(pre + (c,), NEG, pb + p)                 # tekrar ancak boştan sonra yeni harf
                else:
                    ekle(pre + (c,), NEG, top + p)
        huzme = dict(sorted(yeni.items(), key=lambda kv: -np.logaddexp(*kv[1]))[:genislik])
    en = max(huzme.items(), key=lambda kv: np.logaddexp(*kv[1]))
    return en[0], float(np.logaddexp(*en[1]))

def en_iyi_etiket_kaba(logp):
    """Her etiket dizisinin toplam olasılığı (C^T yol); gerçek en iyi etiket."""
    T, C = logp.shape
    d = {}
    for yol in itertools.product(range(C), repeat=T):
        l = yol_birlestir(yol)
        d[l] = d.get(l, 0.0) + math.exp(sum(logp[t, c] for t, c in enumerate(yol)))
    return max(d.items(), key=lambda kv: kv[1])
