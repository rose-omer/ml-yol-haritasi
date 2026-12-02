import numpy as np
rng = np.random.default_rng(0)

# ============ 1) Veri sızıntısı: etiketler rastgele, öznitelik seçimi nerede yapılıyor? ============
def sizinti_deneyi(n=100, p=2000, k=10, tekrar=200):
    sizintili, temiz = [], []
    for _ in range(tekrar):
        X = rng.normal(size=(n, p)); y = rng.choice([-1.0, 1.0], n)     # etiket rastgele: öğrenilecek bilgi YOK
        e, t = slice(0, n // 2), slice(n // 2, n)                         # ilk yarı eğitim, ikinci yarı test
        for hepsi, kayit in ((True, sizintili), (False, temiz)):
            # k özniteliği, etiketle |korelasyonuna| göre seç
            kor = np.abs(X.T @ y) if hepsi else np.abs(X[e].T @ y[e])     # hepsi=True: TEST etiketleri de görülür
            sec = np.argsort(kor)[-k:]
            w = np.linalg.lstsq(X[e][:, sec], y[e], rcond=None)[0]        # yalnız eğitimle öğren
            kayit.append(np.mean(np.sign(X[t][:, sec] @ w) == y[t]))
    return np.mean(sizintili), np.mean(temiz)
a_siz, a_tem = sizinti_deneyi()
print("Rastgele etiket, 2000 öznitelik, 50 eğitim + 50 test; şans = 0,50")
print("  seçim tüm veriyle (SIZINTI): test doğruluğu %.3f" % a_siz)
print("  seçim yalnız eğitimle (DOĞRU): test doğruluğu %.3f" % a_tem)

# ============ 2) Polinom regresyonu: sabit tasarım, tam bias-variance ============
f = lambda x: np.sin(2 * np.pi * x)                  # gerçek fonksiyon
n, sig = 20, 0.3                                     # 20 eğitim noktası, gürültü std 0,3
xe = np.linspace(0.02, 0.98, n)                      # eğitim noktaları (sabit)
xt = np.linspace(0, 1, 200)                          # test ızgarası
tasarim = lambda x, d: np.polynomial.chebyshev.chebvander(2 * x - 1, d)   # Chebyshev tabanı: sayısal kararlılık

def analiz(d):
    A = tasarim(xe, d); P = np.linalg.pinv(A)        # En küçük kareler: theta = P y
    S = tasarim(xt, d) @ P                           # tahmin: fhat(xt) = S y  (y'nin doğrusal fonksiyonu)
    fbar = S @ f(xe)                                 # E[fhat]: gürültünün ortalaması sıfır olduğundan kesin
    bias2 = np.mean((f(xt) - fbar) ** 2)             # bias^2 (test ızgarası üzerinde ortalama)
    var = sig ** 2 * np.mean((S ** 2).sum(axis=1))   # Var[fhat(x)] = sigma^2 * ||S_x||^2
    H = A @ P                                        # şapka matrisi: yhat = H y; iz(H) = p
    egitim = (np.sum(((np.eye(n) - H) @ f(xe)) ** 2) + sig ** 2 * (n - np.trace(H))) / n   # beklenen eğitim MSE
    return bias2, var, egitim, np.trace(H)

print("\nPolinom derecesi taraması (n=20, sigma=0,3, sigma^2=%.2f)" % sig ** 2)
print("derece   p   eğitim MSE   bias^2     varyans     test = bias^2+var+sigma^2")
tablo = {}
for d in (0, 1, 2, 3, 4, 5, 7, 9, 11, 13, 15, 17, 19):
    b2, v, eg, p = analiz(d); tablo[d] = (b2, v, eg, b2 + v + sig ** 2)
    print("%5d  %3d  %10.4f  %8.4f  %10.4f  %12.4f" % (d, round(p), eg, b2, v, b2 + v + sig ** 2))

# Monte Carlo ile ayrıştırmayı doğrula: taze etiketlerle ölçülen hata = bias^2 + var + sigma^2 ?
print("\nMonte Carlo doğrulaması (3000 veri kümesi): ölçülen test MSE  vs  bias^2+var+sigma^2")
for d in (1, 3, 9):
    A = tasarim(xe, d); S = tasarim(xt, d) @ np.linalg.pinv(A); hatalar = []
    for _ in range(3000):
        y = f(xe) + sig * rng.normal(size=n)                          # yeni eğitim kümesi
        ynew = f(xt) + sig * rng.normal(size=len(xt))                 # test noktalarında taze gürültülü etiketler
        hatalar.append(np.mean((ynew - S @ y) ** 2))
    print("  derece %d: ölçülen %.4f  | formül %.4f" % (d, np.mean(hatalar), tablo[d][3]))

# ============ 3) Genelleme açığı: beklenen (test - eğitim) = 2 sigma^2 p / n ============
print("\nGenelleme açığı (aynı x'lerde taze etiket): ölçülen vs 2*sigma^2*p/n")
acik = {}
for d in (0, 1, 2, 4, 6, 8, 10, 12):
    A = tasarim(xe, d); H = A @ np.linalg.pinv(A); p = d + 1; farklar = []
    for _ in range(4000):
        y = f(xe) + sig * rng.normal(size=n); yh = H @ y
        yt = f(xe) + sig * rng.normal(size=n)
        farklar.append(np.mean((yt - yh) ** 2) - np.mean((y - yh) ** 2))
    acik[p] = np.mean(farklar)
    print("  p=%2d: ölçülen %.4f | 2*sigma^2*p/n = %.4f" % (p, acik[p], 2 * sig ** 2 * p / n))

# ============ 4) Elle örneğin Monte Carlo doğrulaması: küçültülmüş ortalama ============
fx, s2, m = 2.0, 1.0, 4                                               # gerçek değer 2, gürültü varyansı 1, 4 örnek
print("\nKüçültülmüş ortalama c*ybar (n=4, f=2, sigma^2=1): beklenen kare hata")
for c in (1.0, 0.9, 0.8, 4 / 4.25):
    ybar = (fx + rng.normal(size=(400000, m))).mean(axis=1)           # ortalamalar
    ynew = fx + rng.normal(size=400000)                               # taze etiket
    kuram = (c * fx - fx) ** 2 + c ** 2 * s2 / m + s2
    print("  c=%.4f  ölçülen %.4f | bias^2 %.4f + var %.4f + sigma^2 1 = %.4f" % (
        c, np.mean((ynew - c * ybar) ** 2), (c * fx - fx) ** 2, c ** 2 * s2 / m, kuram))

# ============ 5) Örtük düzenlileştirme: sıfırdan başlayan GD en küçük normlu çözüme gider ============
Xa = rng.normal(size=(5, 20)); ya = rng.normal(size=5)                # 5 denklem, 20 bilinmeyen
th = np.zeros(20)
for _ in range(20000): th -= 0.01 * Xa.T @ (Xa @ th - ya) / 5          # düz gradyan inişi, theta0 = 0
th_mn = np.linalg.pinv(Xa) @ ya                                       # en küçük normlu çözüm
v = np.linalg.svd(Xa)[2][5:].T @ rng.normal(size=15)                  # sıfır uzayından rastgele yön (X v = 0)
print("\nGD (sıfırdan) ile pinv çözümü farkı: %.1e ; ikisi de interpole ediyor: %s" % (
    np.abs(th - th_mn).max(), np.allclose(Xa @ th, ya, atol=1e-8)))
print("başka bir interpolasyon th_mn + v: Xθ=y sağlanıyor: %s ; ||th_mn||^2=%.3f, ||th_mn+v||^2=%.3f = ||th_mn||^2 + ||v||^2 (%.3f)" % (
    np.allclose(Xa @ (th_mn + v), ya), th_mn @ th_mn, (th_mn + v) @ (th_mn + v), th_mn @ th_mn + v @ v))

# ============ 6) Double descent: rastgele öznitelikler, model boyutu p ============
din, sig2 = 8, 0.3
a_ = rng.normal(size=din); a_ /= np.linalg.norm(a_); b_ = rng.normal(size=din); b_ /= np.linalg.norm(b_)
hedef = lambda X: 2 * (X @ a_) + 0.5 * np.sin(2 * (X @ b_))          # gerçek fonksiyon (gürültüsüz)

def rf_hata(n_, p, lam=0.0, tekrar=40):
    """n_ eğitim örneği, p rastgele ReLU özniteliği. lam=0: en küçük normlu (ridgeless). Ortanca test MSE ve norm."""
    hata, nrm = [], []
    for _ in range(tekrar):
        Xe = rng.normal(size=(n_, din)); ye = hedef(Xe) + sig2 * rng.normal(size=n_)
        Wr = rng.normal(size=(din, p)) / np.sqrt(din); br = 0.5 * rng.normal(size=p)
        Fe = np.maximum(Xe @ Wr + br, 0)                              # eğitim öznitelikleri (n_ x p)
        Xs = rng.normal(size=(1000, din)); Fs = np.maximum(Xs @ Wr + br, 0)
        if lam == 0: th_ = np.linalg.pinv(Fe) @ ye                    # en küçük normlu en küçük kareler
        elif p > n_: th_ = Fe.T @ np.linalg.solve(Fe @ Fe.T + lam * np.eye(n_), ye)       # ridge (ikil biçim)
        else: th_ = np.linalg.solve(Fe.T @ Fe + lam * np.eye(p), Fe.T @ ye)               # ridge (birincil biçim)
        hata.append(np.mean((Fs @ th_ - hedef(Xs)) ** 2) + sig2 ** 2)                       # test MSE (gürültü dahil)
        nrm.append(np.linalg.norm(th_))
    return np.median(hata), np.median(nrm)

NTR = 40
ps = [2, 5, 10, 15, 20, 25, 30, 35, 38, 40, 42, 45, 50, 60, 80, 120, 200, 400, 800, 1600]
dd = []
print("\nDouble descent (model boyutuna göre): n=40 eğitim örneği; 40 tekrarın ortancası")
print("    p   test MSE (ridgeless)   ||theta||   test MSE (ridge, lam=1)")
for p in ps:
    h0, nr = rf_hata(NTR, p); h1, _ = rf_hata(NTR, p, lam=1.0)
    dd.append((p, h0, nr, h1))
    print("%5d   %18.3f   %9.2f   %14.3f" % (p, h0, nr, h1))

# ============ 7) Varyans: sigma^2 p/(n-p-1)  ve  sigma^2 n/(p-n-1) ============
def varyans_olc(n_, p, tekrar=2000):
    """gerçek katsayı 0: y yalnız gürültü; test riski = sigma^2 ||theta_hat||^2  (izotropik Gaussian öznitelik)."""
    r = []
    for _ in range(tekrar):
        X = rng.normal(size=(n_, p)); y = rng.normal(size=n_)         # sigma = 1
        if p < n_:                                                     # tam sütun rankı: theta = (X'X)^-1 X'y
            th_ = np.linalg.solve(X.T @ X, X.T @ y)
        else:                                                          # en küçük normlu: theta = X'(XX')^-1 y
            th_ = X.T @ np.linalg.solve(X @ X.T, y)
        r.append(th_ @ th_)
    return np.mean(r)
print("\nYalnız-gürültü riski (sigma=1, n=40): ölçülen | formül")
vp = [5, 10, 20, 30, 34, 46, 50, 60, 80, 120, 200, 400]
var_olc = []
for p in vp:
    formul = p / (NTR - p - 1) if p < NTR else NTR / (p - NTR - 1)
    var_olc.append(varyans_olc(NTR, p))
    print("  p=%3d  ölçülen %.3f | formül %.3f" % (p, var_olc[-1], formul))

# ============ 8) Veri boyutuna göre: p=40 sabit, n değişir ============
print("\nÖrnek sayısına göre (p=40 öznitelik sabit, ridgeless): n ve ortanca test MSE")
nler = [10, 20, 30, 35, 40, 45, 50, 60, 80, 120, 200, 400]
sw = []
for n_ in nler:
    h, _ = rf_hata(n_, 40); sw.append((n_, h)); print("  n=%3d  test MSE %.3f" % (n_, h))
