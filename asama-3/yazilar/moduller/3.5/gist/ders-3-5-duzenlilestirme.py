import itertools
import numpy as np

# ====================== 1. Dropout katmanı (ters ölçekli) ======================
class Dropout:
    """q = tutma olasılığı. Düşme olasılığı p = 1 - q (PyTorch'ta nn.Dropout(p) bu p'dir)."""
    def __init__(self, p=0.5, rng=None):
        self.q = 1.0 - p                              # bir birimin tutulma olasılığı
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.egitim = True                            # True: eğitim kipi, False: çıkarım kipi
        self.maske = None                             # geri geçiş için sakla

    def ileri(self, x):
        if not self.egitim:                           # çıkarımda hiçbir şey yapma
            return x
        tut = self.rng.random(x.shape) < self.q       # her eleman için bağımsız Bernoulli(q)
        self.maske = tut / self.q                     # tutulanlar 1/q, düşenler 0 (ters ölçekleme)
        return x * self.maske

    def geri(self, dy):
        return dy * self.maske                        # y = x * maske  =>  dL/dx = dL/dy * maske


def beklenen_deger_olc(x, p, tekrar, seed=0):
    """Aynı x'e çok sayıda maske uygula; çıktıların ortalaması x'e yaklaşmalı."""
    katman = Dropout(p, np.random.default_rng(seed))
    toplam = np.zeros_like(x)
    for _ in range(tekrar):
        toplam += katman.ileri(x)
    return toplam / tekrar


def varyans_kaymasi(mu, sigma, p, n=1_000_000, seed=0):
    """x ~ N(mu, sigma^2). Eğitimde dropout çıktısının varyansı çıkarımdakinden büyüktür."""
    rng = np.random.default_rng(seed)
    x = rng.normal(mu, sigma, n)
    q = 1.0 - p
    y = x * (rng.random(n) < q) / q
    olculen = y.var()
    kuram = sigma**2 / q + mu**2 * (1 / q - 1)        # türetilen formül
    return olculen, kuram


def sayisal_gradyan_denetimi():
    """L(x) = sum(c * dropout(x)) ve maske sabitken geri() sayısal türevle uyuşmalı."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=6)
    c = rng.normal(size=6)
    katman = Dropout(0.5, np.random.default_rng(2))
    katman.ileri(x)                                   # maskeyi üret ve sakla
    analitik = katman.geri(c)                         # dL/dx = c * maske
    sayisal = np.zeros_like(x)
    h = 1e-6
    for i in range(6):
        xa, xb = x.copy(), x.copy()
        xa[i] += h
        xb[i] -= h
        sayisal[i] = (np.sum(c * xa * katman.maske) - np.sum(c * xb * katman.maske)) / (2 * h)
    return np.max(np.abs(analitik - sayisal))


def topluluk_yorumu():
    """Girdiye dropout + tek softmax katmanı. 2^6 = 64 maskenin hepsini say."""
    rng = np.random.default_rng(3)
    d, C, q = 6, 3, 0.5
    W = rng.normal(size=(C, d))
    x = rng.normal(size=d)
    olasiliklar = []
    for m in itertools.product([0, 1], repeat=d):     # bütün alt ağlar
        m = np.array(m)
        agirlik = np.prod(np.where(m == 1, q, 1 - q))  # bu maskenin olasılığı
        z = W @ (x * m / q)                           # bu alt ağın logit'i
        p = np.exp(z - z.max())
        p /= p.sum()
        olasiliklar.append((agirlik, p))
    aritmetik = sum(a * p for a, p in olasiliklar)    # olasılıkların ağırlıklı ortalaması
    log_ort = sum(a * np.log(p) for a, p in olasiliklar)
    geometrik = np.exp(log_ort)
    geometrik /= geometrik.sum()                      # normalleştirilmiş geometrik ortalama
    z = W @ x                                         # çıkarım: maske yok, ölçek yok
    cikarim = np.exp(z - z.max())
    cikarim /= cikarim.sum()
    return aritmetik, geometrik, cikarim


# ====================== 2. L2 ve L1: tek boyutlu kapalı çözümler ======================
def ridge_cozum(a, lam):
    """min  0.5 (w - a)^2 + 0.5 * lam * w^2   ->  w = a / (1 + lam)"""
    return a / (1.0 + lam)

def lasso_cozum(a, lam):
    """min  0.5 (w - a)^2 + lam * |w|          ->  yumuşak eşikleme"""
    return np.sign(a) * np.maximum(np.abs(a) - lam, 0.0)

def kaba_kuvvet(a, lam, tur):
    """Kapalı çözümü ızgara araması ile doğrula."""
    w = np.linspace(-5, 5, 200001)
    if tur == "l2":
        J = 0.5 * (w - a) ** 2 + 0.5 * lam * w**2
    else:
        J = 0.5 * (w - a) ** 2 + lam * np.abs(w)
    return w[np.argmin(J)]


# ====================== 3. Label smoothing ======================
def etiket_yumusat(y_tek_sicak, eps):
    C = y_tek_sicak.shape[-1]
    return (1 - eps) * y_tek_sicak + eps / C          # (1-eps)*one-hot + eps*uniform

def capraz_entropi(p, hedef):
    return -np.sum(hedef * np.log(p), axis=-1)

def optimal_logit_farki(eps, C):
    """Yumuşatılmış hedefin en iyi çözümünde doğru sınıf ile yanlış sınıf logit farkı."""
    p_dogru = 1 - eps + eps / C
    p_yanlis = eps / C
    return np.log(p_dogru / p_yanlis)


# ====================== 4. Early stopping ======================
def legendre_ozellik(x, derece):
    return np.polynomial.legendre.legvander(2 * x - 1, derece)   # x in [0,1] -> [-1,1]

def erken_durdurma_deneyi(derece=12, epoch=20000, sabir=200, seed=0):
    rng = np.random.default_rng(seed)
    f = lambda x: np.sin(2 * np.pi * x)
    xe, xv = rng.random(20), rng.random(400)
    ye = f(xe) + rng.normal(0, 0.3, 20)
    yv = f(xv) + rng.normal(0, 0.3, 400)
    Pe, Pv = legendre_ozellik(xe, derece), legendre_ozellik(xv, derece)
    H = Pe.T @ Pe / len(xe)                           # MSE'nin Hessian'ı
    lr = 1.0 / np.linalg.eigvalsh(H).max()            # kararlı oran (eta < 2/lambda_max)
    w = np.zeros(derece + 1)
    egitim, dogrulama = [], []
    en_iyi, en_iyi_w, en_iyi_epoch, bekle = np.inf, w.copy(), 0, 0
    durdu = None
    for e in range(epoch):
        w -= lr * (Pe.T @ (Pe @ w - ye) / len(xe))    # tam batch gradyan inişi
        egitim.append(np.mean((Pe @ w - ye) ** 2))
        dogrulama.append(np.mean((Pv @ w - yv) ** 2))
        if dogrulama[-1] < en_iyi - 1e-9:             # iyileşme var mı?
            en_iyi, en_iyi_w, en_iyi_epoch, bekle = dogrulama[-1], w.copy(), e, 0
        else:
            bekle += 1                                # iyileşme yok: sabır sayacı artar
            if bekle >= sabir and durdu is None:
                durdu = e                             # burada dururduk
    return dict(egitim=egitim, dogrulama=dogrulama, en_iyi=en_iyi,
                en_iyi_epoch=en_iyi_epoch, durdu=durdu)


def main():
    np.set_printoptions(precision=4, suppress=True)
    print("== Dropout beklenen değer ==")
    x = np.array([1.0, -2.0, 0.5, 3.0, 0.0])
    ort = beklenen_deger_olc(x, p=0.5, tekrar=200_000)
    print("x           :", x)
    print("E[çıktı]    :", ort)
    print("en büyük fark:", float(np.max(np.abs(ort - x))) < 0.02)

    print("== Varyans kayması (q = 0.5, mu = 1, sigma = 1) ==")
    ol, ku = varyans_kaymasi(1.0, 1.0, 0.5)
    print(f"eğitim varyansı ölçülen {ol:.3f}  kuram {ku:.3f}  çıkarım varyansı 1.000")

    print("== Dropout geri geçiş sayısal denetim ==")
    print("en büyük mutlak fark:", f"{sayisal_gradyan_denetimi():.2e}")

    print("== Topluluk yorumu (64 alt ağ) ==")
    ar, ge, ci = topluluk_yorumu()
    print("aritmetik ortalama  :", ar)
    print("geometrik ortalama  :", ge)
    print("çıkarım (ölçek yok) :", ci)

    print("== L2 ve L1 tek boyutlu çözüm (a = 1.5, lam = 0.5) ==")
    a, lam = 1.5, 0.5
    print("ridge kapalı", ridge_cozum(a, lam), "ızgara", round(kaba_kuvvet(a, lam, "l2"), 3))
    print("lasso kapalı", lasso_cozum(a, lam), "ızgara", round(kaba_kuvvet(a, lam, "l1"), 3))
    a = 0.3
    print("a = 0.3  ridge", round(ridge_cozum(a, lam), 4), " lasso", lasso_cozum(a, lam), "(tam sıfır)")

    print("== Label smoothing (C = 5, eps = 0.1) ==")
    y = np.eye(5)[2]
    ys = etiket_yumusat(y, 0.1)
    print("yumuşatılmış hedef:", ys, "toplam", ys.sum())
    p = np.array([0.1, 0.1, 0.5, 0.2, 0.1])
    sol = capraz_entropi(p, ys)
    sag = 0.9 * capraz_entropi(p, y) + 0.1 * capraz_entropi(p, np.full(5, 0.2))
    print("CE(yumuşak) =", round(float(sol), 6), " 0.9*CE(y)+0.1*CE(u) =", round(float(sag), 6))
    print("gradyan p - hedef:", p - ys)
    for C, eps in [(10, 0.1), (1000, 0.1), (10, 0.2)]:
        print(f"C={C:4d} eps={eps}: en iyi logit farkı = {optimal_logit_farki(eps, C):.4f}")

    print("== Early stopping (derece 12, 20 eğitim noktası) ==")
    s = erken_durdurma_deneyi()
    print("en iyi doğrulama kaybı :", round(s["en_iyi"], 4), "epoch", s["en_iyi_epoch"])
    print("durma epoch'u (sabır 200):", s["durdu"])
    print("son epoch eğitim kaybı :", round(s["egitim"][-1], 4))
    print("son epoch doğrulama    :", round(s["dogrulama"][-1], 4))


if __name__ == "__main__":
    main()
