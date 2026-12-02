# ======== PARÇA 3: kayıp kesitleri (1B ve 2B) ========
def filtre_normlu_yon(theta, rng):
    """Her ağırlık matrisi için rastgele yönü, o matrisin normuna ölçekle; sapma yönünü sıfırla."""
    d = rng.normal(size=theta.size)
    p, dd = ac(theta), ac(d)
    for i, (pi, di) in enumerate(zip(p, dd)):
        if len(pi.shape) == 2: di *= np.linalg.norm(pi) / (np.linalg.norm(di) + 1e-12)
        else: di *= 0.0
    return np.concatenate([x.ravel() for x in dd])

def kesit_1b(theta, X, y, d, alfalar):
    return np.array([kayip_gradyan(theta + a * d, X, y)[0] for a in alfalar])

def kesit_ortalama(theta, X, y, alfalar, yon_sayisi=20):
    """Tek bir rastgele yön en dik yönü kaçırabilir; birçok yönün ortalamasını al."""
    toplam = np.zeros(len(alfalar))
    for s in range(yon_sayisi):
        toplam += kesit_1b(theta, X, y, filtre_normlu_yon(theta, np.random.default_rng(1000 + s)), alfalar)
    return toplam / yon_sayisi

def kesit_2b(theta, X, y, d1, d2, alfalar):
    return np.array([[kayip_gradyan(theta + a * d1 + b * d2, X, y)[0] for a in alfalar] for b in alfalar])

def ascii_harita(Z, esikler, karakterler=" .:-=+*#%@"):
    """2B kesiti terminalde göster: kayıp büyüdükçe karakter 'koyulaşır'."""
    satirlar = []
    for satir in Z[::-1]:
        satirlar.append("".join(karakterler[min(int(np.searchsorted(esikler, v)), len(karakterler) - 1)] * 2 for v in satir))
    return "\n".join(satirlar)
