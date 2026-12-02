# ======== PARÇA 4: yinelemeli büyüklük budaması (lottery ticket deneyi) ========
def budanabilir():
    """Yalnız ağırlık matrisleri budanır; sapmalar budanmaz."""
    return np.concatenate([np.ones(n) if len(s) == 2 else np.zeros(n) for s, n in zip(SEKILLER, BOYUTLAR)]).astype(bool)

def adam_egit(theta0, maske, X, y, adim, lr=0.01):
    th = theta0 * maske; m = np.zeros_like(th); v = np.zeros_like(th)
    for t in range(1, adim + 1):
        _, g = kayip_gradyan(th, X, y)
        g = g * maske                                         # budanan ağırlığın gradyanı yok sayılır
        m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g * g
        th = th - lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        th = th * maske                                       # budanan ağırlık sıfırda kalır
    return th

def yinelemeli_buda(tohum, mod, X, y, Xt, yt, tur=18, oran=0.2, adim=600):
    """mod = 'bilet': kalan ağırlıkları ilk ilklendirmeye sıfırla. mod = 'rastgele': yeni rastgele ilklendirme."""
    th_ilk = ilklendir(np.random.default_rng(100 + tohum))
    can = budanabilir(); maske = np.ones(th_ilk.size, bool); sonuc = []
    for r in range(tur + 1):
        baslangic = th_ilk if mod == "bilet" else ilklendir(np.random.default_rng(5000 + tohum * 100 + r))
        th = adam_egit(baslangic, maske, X, y, adim)
        sonuc.append((maske[can].mean(), dogruluk(th, Xt, yt)))
        yasayan = np.where(maske & can)[0]                    # hâlâ canlı ağırlıklar
        k = int(round(oran * len(yasayan)))                   # %20'sini at
        maske = maske.copy(); maske[yasayan[np.argsort(np.abs(th[yasayan]))[:k]]] = False
    return np.array(sonuc)

def deney_bilet(tohum_sayisi=5):
    rng = np.random.default_rng(0)
    X, y = aylar(200, 0.2, rng); Xt, yt = aylar(4000, 0.2, rng)
    return {mod: np.array([yinelemeli_buda(s, mod, X, y, Xt, yt) for s in range(tohum_sayisi)]) for mod in ("bilet", "rastgele")}
