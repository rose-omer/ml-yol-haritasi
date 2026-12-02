import numpy as np, warnings
warnings.filterwarnings("ignore")                  # taşma uyarıları beklenen (uçurum deneyi)

# ============ 1) Kırpma işlevleri ============
def global_norm(gradlar):
    """Bütün parametre gradyanları tek bir uzun vektör gibi: sqrt(toplam ||g_k||^2)."""
    return float(np.sqrt(sum((g ** 2).sum() for g in gradlar)))

def deger_kirp(gradlar, c):
    """Her elemanı [-c, c] aralığına sıkıştırır (yön değişebilir)."""
    return [np.clip(g, -c, c) for g in gradlar]

def norm_kirp(gradlar, tau, eps=1e-6):
    """Küresel norm tau'dan büyükse bütün gradyanları aynı katsayıyla küçültür (yön korunur)."""
    n = global_norm(gradlar)                       # kırpmadan ÖNCEKİ norm (izlemek için döndürülür)
    katsayi = np.minimum(1.0, tau / (n + eps))     # PyTorch ile aynı: max_norm / (toplam_norm + 1e-6), en çok 1
    return [g * katsayi for g in gradlar], n

def kosinus(a, b):
    a, b = np.concatenate([x.ravel() for x in a]), np.concatenate([x.ravel() for x in b])
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

# Elle örnek 1: tek vektör g = (3, 4), ||g|| = 5
g = [np.array([3.0, 4.0])]
gn, n = norm_kirp(g, 1.0, eps=0.0)
gd = deger_kirp(g, 1.0)
print("norm kırpma (tau=1)  :", gn[0], " norm", global_norm(gn), " kosinüs", round(kosinus(g, gn), 4))
print("değer kırpma (c=1)   :", gd[0], " norm", round(global_norm(gd), 4), " kosinüs", round(kosinus(g, gd), 4))

# Elle örnek 2: iki tensör (W ve b), küresel norm
gW, gb = np.array([[3.0, 0.0], [0.0, 4.0]]), np.array([12.0])
gl, n = norm_kirp([gW, gb], 1.3, eps=0.0)
print("küresel norm (önce)  :", n, " katsayı", 1.3 / n, " sonra", round(global_norm(gl), 4))
print("kırpılmış W, b       :", gl[0].round(4).tolist(), gl[1].round(4).tolist())
ayri = [norm_kirp([t], 1.3, eps=0.0)[0][0] for t in (gW, gb)]       # her tensörü ayrı kırpmak
print("oran ||gb||/||gW||   : önce %.2f | küresel kırpma sonrası %.2f | tensör başına kırpma sonrası %.2f" % (
    12 / 5, global_norm([gl[1]]) / global_norm([gl[0]]), global_norm([ayri[1]]) / global_norm([ayri[0]])))

# ============ 2) Uçurum: skaler özyinelemeli ağ h_T = w^T, kayıp (w^T - y)^2 ============
T, y = 30, 0.5
kayip = lambda w: (w ** T - y) ** 2
grad = lambda w: 2 * (w ** T - y) * T * w ** (T - 1)
print("\nw* = y^(1/T) = %.4f ; w=1,12 noktasında gradyan = %.0f" % (y ** (1 / T), grad(1.12)))
eta, tau_u = 1e-3, 1.0
yol_k, yol_u = [np.float64(1.12)], [np.float64(1.12)]
for adim in range(300):
    yol_u.append(yol_u[-1] - eta * grad(yol_u[-1]))                              # kırpmasız
    gk = grad(yol_k[-1]); gk = gk if abs(gk) <= tau_u else tau_u * np.sign(gk)    # |g| <= tau (tek boyutta norm = |g|)
    yol_k.append(yol_k[-1] - eta * gk)                                            # kırpmalı
print("kırpmasız  w:", [float(np.round(w, 3)) for w in yol_u[:4]], "...", float(yol_u[-1]))
print("kırpmalı   w:", [round(float(w), 3) for w in (yol_k[0], yol_k[1], yol_k[10], yol_k[50], yol_k[100], yol_k[150], yol_k[300])])
print("kırpmalı son kayıp: %.2e" % kayip(yol_k[-1]))

# ============ 3) Adam ve ani sıçrama (spike) ============
rng = np.random.default_rng(0)
D = 100                                            # parametre sayısı
def adam_sicrama(tau, sicrama=1000.0, N=6000, b1=0.9, b2=0.999, eps=1e-8):
    m, v, U = np.zeros(D), np.zeros(D), []
    for t in range(1, N + 1):
        g = rng.normal(size=D)                     # normal gradyan: norm ~ 10
        if t == 3000: g = g * sicrama              # 3000. adımda 1000 kat sıçrama
        n = np.linalg.norm(g)
        if tau is not None and n > tau: g = g * tau / n
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        u = (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)    # Adam güncellemesi (lr'siz)
        U.append(np.linalg.norm(u) / np.sqrt(D))   # eleman başına ortalama büyüklük
    return np.array(U)
print("\nAdam güncelleme büyüklüğü (eleman başına, lr'siz):")
adam_sonuc = {}
for ad, tau in [("kırpmasız", None), ("norm kırpma tau=15", 15.0)]:
    U = adam_sicrama(tau); adam_sonuc[ad] = U
    print("%-20s normal %.3f | sıçrama adımı %.3f | sonraki 100 adım %.3f | 500. adımdan sonra %.3f | 2000. adımdan sonra %.3f" % (
        ad, U[2000:2900].mean(), U[2999], U[3000:3100].mean(), U[3500:3600].mean(), U[5000:5100].mean()))
print("tek sıçrama sınırı (1-b1)/sqrt(1-b2) = %.2f" % (0.1 / np.sqrt(0.001)))

# ============ 4) Gerçek bir eğitimde gradyan normu dağılımı ve eşik seçimi ============
def iki_ay(n, r):
    t = r.uniform(0, np.pi, n // 2)
    a = np.c_[np.cos(t), np.sin(t)]; b_ = np.c_[1 - np.cos(t), 0.5 - np.sin(t)]
    return np.vstack([a, b_]) + r.normal(0, 0.12, (n, 2)), np.r_[np.zeros(n // 2), np.ones(n // 2)]
X, Y = iki_ay(400, np.random.default_rng(0))
H = 16
def kur(n, seed):                                  # düz ReLU ağı: 1 giriş + n gizli + 1 çıkış = 14 doğrusal katman
    r = np.random.default_rng(seed)
    return [r.normal(0, 1.0, (H, 2))] + [r.normal(0, np.sqrt(2 / H), (H, H)) for _ in range(n)] + [r.normal(0, H ** -0.5, (1, H))]

def egitim_adimi(Ws, lr, tau, r, bs=32):
    idx = r.choice(len(Y), bs, replace=False); xb, yb = X[idx], Y[idx]
    hs, ms = [xb], []
    for W in Ws[:-1]:
        z = hs[-1] @ W.T; ms.append(z > 0); hs.append(np.maximum(z, 0))
    p = 1 / (1 + np.exp(-np.clip((hs[-1] @ Ws[-1].T)[:, 0], -30, 30)))
    kayip_ = -np.mean(yb * np.log(p + 1e-12) + (1 - yb) * np.log(1 - p + 1e-12))
    gd = ((p - yb) / bs)[:, None]; gr = [None] * len(Ws)
    gr[-1] = gd.T @ hs[-1]; gd = gd @ Ws[-1]
    for i in range(len(Ws) - 2, -1, -1):           # geri geçiş (Ders 6, 8)
        gd = gd * ms[i]; gr[i] = gd.T @ hs[i]; gd = gd @ Ws[i]
    if tau is None: n = global_norm(gr)
    else: gr, n = norm_kirp(gr, tau)               # kırpma: geri geçişten sonra, güncellemeden önce
    for W, q in zip(Ws, gr): W -= lr * q
    return kayip_, n

LR, ADIM = 0.6, 1500
havuz, norm_seri = [], None
for tohum in (1, 2, 3):                            # kırpmasız koşular: normları kaydet
    Ws, r = kur(12, tohum), np.random.default_rng(5 + tohum)
    N = [egitim_adimi(Ws, LR, None, r)[1] for _ in range(ADIM)]
    havuz += N
    if tohum == 2: norm_seri = N                   # sıçrayan tohum: şekil için sakla
yuzdelik = np.percentile(havuz, [50, 75, 90, 99])
print("\nkırpmasız gradyan normu yüzdelikleri (50/75/90/99): %s ; en büyük %.1f" % (yuzdelik.round(3), max(havuz)))
print("%-12s %-8s  %s" % ("eşik", "değer", "tohum başına (son kayıp, en yüksek kayıp, kırpılan adım oranı)"))
for ad, tau in [("yok", None), ("p99", yuzdelik[3]), ("p90", yuzdelik[2]), ("p75", yuzdelik[1]), ("p50", yuzdelik[0])]:
    satir = []
    for tohum in (1, 2, 3):
        Ws, r = kur(12, tohum), np.random.default_rng(5 + tohum)
        K, Ns = zip(*[egitim_adimi(Ws, LR, tau, r) for _ in range(ADIM)])
        satir.append("(%.3f, %.2f, %.2f)" % (np.mean(K[-100:]), max(K), np.mean(np.array(Ns) > (tau or 1e18))))
    print("%-12s %-8s  %s" % (ad, "-" if tau is None else "%.2f" % tau, "  ".join(satir)))

# ============ 5) NaN koruması: sonlu olmayan gradyanda adımı atla ============
bozuk = [np.array([1.0, np.nan]), np.array([2.0])]
ham, n = norm_kirp(bozuk, 1.0)
print("\nNaN içeren gradyan: norm =", n, "| kırpmış gradyan:", ham[0], "(kırpma NaN'ı düzeltmez)")
print("adımı atla (np.isfinite(norm) == %s): güncelleme yapılmaz, bu batch kaydedilir" % bool(np.isfinite(n)))
