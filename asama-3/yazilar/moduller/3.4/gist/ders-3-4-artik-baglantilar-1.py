import numpy as np, math, warnings
warnings.filterwarnings("ignore")          # taşan koşular (NaN) beklenen sonuçtur
rng = np.random.default_rng(0)

# ============ 1) Başlangıçta gradyan normu: düz ağ ve artık ağ, 50 blok ============
D, M, B = 64, 50, 32
h0 = rng.normal(size=(B, D))               # 32 örnek
v = rng.normal(size=D); v /= np.linalg.norm(v)    # L = v . h_son  ->  dL/dh_son = v (birim norm)

def duz_ag(c):                             # h' = ReLU(W h), W ~ N(0, c^2 * 2/D)  (c=1: He ilklendirmesi)
    return [rng.normal(0, c * np.sqrt(2 / D), (D, D)) for _ in range(M)]

def duz_gecis(Ws):
    h, maskeler = h0, []
    for W in Ws:                           # ileri
        z = h @ W.T; maskeler.append(z > 0); h = np.maximum(z, 0)
    g = np.tile(v, (B, 1)); normlar = [np.linalg.norm(g, axis=1).mean()]
    for W, m in zip(Ws[::-1], maskeler[::-1]):     # geri: g <- (g * mask) W
        g = (g * m) @ W; normlar.append(np.linalg.norm(g, axis=1).mean())
    return np.array(normlar[::-1]), h.std()        # normlar[l] = ||dL/dh_l||

def artik_ag(c2):                          # h' = h + W2 ReLU(W1 h);  W1 He, W2 ~ N(0, c2^2 / D)
    return [(rng.normal(0, np.sqrt(2 / D), (D, D)), rng.normal(0, c2 * np.sqrt(1 / D), (D, D))) for _ in range(M)]

def artik_gecis(blok):
    h, maskeler = h0, []
    for W1, W2 in blok:
        z = h @ W1.T; maskeler.append(z > 0); h = h + np.maximum(z, 0) @ W2.T
    g = np.tile(v, (B, 1)); normlar = [np.linalg.norm(g, axis=1).mean()]
    for (W1, W2), m in zip(blok[::-1], maskeler[::-1]):
        g = g + ((g @ W2) * m) @ W1        # geri: g <- g + J^T g   (kimlik terimi + dal terimi)
        normlar.append(np.linalg.norm(g, axis=1).mean())
    return np.array(normlar[::-1]), h.std()

egriler = {}
satirlar = [("düz,   c=0,9 (He'den %10 küçük)", lambda: duz_gecis(duz_ag(0.9))),
            ("düz,   c=1,0 (He)", lambda: duz_gecis(duz_ag(1.0))),
            ("düz,   c=1,1 (He'den %10 büyük)", lambda: duz_gecis(duz_ag(1.1))),
            ("artık, dal ölçeksiz (c2=1)", lambda: artik_gecis(artik_ag(1.0))),
            ("artık, dal 1/sqrt(M) ölçekli", lambda: artik_gecis(artik_ag(1 / np.sqrt(M)))),
            ("artık, 0,9/sqrt(M)", lambda: artik_gecis(artik_ag(0.9 / np.sqrt(M)))),
            ("artık, 1,1/sqrt(M)", lambda: artik_gecis(artik_ag(1.1 / np.sqrt(M)))),
            ("artık, son katman sıfır", lambda: artik_gecis(artik_ag(0.0)))]
# Beklenen oran: düz ağda c^M; artık ağda (1 + c2^2)^(M/2)   (bölüm 3'te türetilir)
beklenen = [0.9 ** M, 1.0, 1.1 ** M, 2 ** (M / 2), (1 + 1 / M) ** (M / 2),
            (1 + 0.81 / M) ** (M / 2), (1 + 1.21 / M) ** (M / 2), 1.0]
print("%-34s %12s %12s %12s" % ("ağ (50 blok, D=64)", "ölçülen", "beklenen", "std(h_M)"))
for (ad, fn), bek in zip(satirlar, beklenen):
    n, s = fn(); egriler[ad] = n
    print("%-34s %12.3e %12.3e %12.3e" % (ad, n[0] / n[-1], bek, s))

# ============ 2) Yol açılımı: Prod(I + J_k) = alt kümeler toplamı ============
Js = [rng.normal(0, 0.5, (4, 4)) for _ in range(3)]            # J_0, J_1, J_2
carpim = (np.eye(4) + Js[2]) @ (np.eye(4) + Js[1]) @ (np.eye(4) + Js[0])
toplam = np.zeros((4, 4))
for maske in range(8):                                          # 2^3 = 8 yol
    Yol = np.eye(4)
    for k in range(3):                                          # k büyükten küçüğe soldan sağa çarpılır
        if maske >> (2 - k) & 1: Yol = Yol @ Js[2 - k]
    toplam += Yol
print("\n(I+J2)(I+J1)(I+J0) == 8 yolun toplamı :", np.allclose(carpim, toplam))
Lyol = 20
p = [math.comb(Lyol, j) / 2 ** Lyol for j in range(Lyol + 1)]
print("M=20: yol sayısı 2^20 =", 2 ** Lyol, "; ortalama yol uzunluğu = %.1f ; std = %.3f" % (
    sum(j * q for j, q in enumerate(p)), math.sqrt(sum((j - 10) ** 2 * q for j, q in enumerate(p)))))
print("M=20: P(uzunluk <= 5) = %.4f ; P(uzunluk = 20, tam derin yol) = %.2e" % (sum(p[:6]), p[20]))

# ============ 3) Sıfır ilklendirme: ilk adımda hangi gradyan sıfır? ============
W1 = rng.normal(0, np.sqrt(2 / D), (D, D)); W2 = np.zeros((D, D))      # dalın son katmanı = 0
x = h0; z = x @ W1.T; a = np.maximum(z, 0); g = np.tile(v, (B, 1))     # blok çıkışı = x + a W2^T
dW2 = g.T @ a                                                           # dL/dW2
dW1 = (((g @ W2) * (z > 0)).T) @ x                                      # dL/dW1 (W2 = 0 olduğundan 0)
print("\nsıfır ilk. blok: |dW2| = %.3f  |dW1| = %.3f   blok çıkışı == girdi: %s" % (
    np.linalg.norm(dW2), np.linalg.norm(dW1), np.allclose(x + a @ W2.T, x)))
W2 = W2 - 0.1 * dW2                                                     # tek SGD adımı
dW1 = (((g @ W2) * (z > 0)).T) @ x
print("bir adım sonra:  |dW1| = %.3f  (artık sıfır değil)" % np.linalg.norm(dW1))

# ============ 4) Stokastik derinlik ============
L_blok, p_son = 10, 0.5
hayatta = [1 - (l / L_blok) * (1 - p_son) for l in range(1, L_blok + 1)]   # doğrusal azalan hayatta kalma olasılığı
print("\nM=10, p_M=0,5: hayatta kalma olasılıkları:", np.round(hayatta, 2))
print("beklenen blok sayısı = %.2f (en çok 10)" % sum(hayatta))
pl = hayatta[5]; xb = rng.normal(size=50); Fx = np.tanh(xb)               # tek blok, F(x) = tanh(x)
b = (rng.random((20000, 1)) < pl).astype(float)                             # Bernoulli(p_l) maskeleri
print("p_l = %.2f | E[x + b F(x)] - (x + p_l F(x))        = %.4f" % (pl, abs((xb + b * Fx).mean(0) - (xb + pl * Fx)).max()))
print("         | E[x + (b/p_l) F(x)] - (x + F(x)) (ters ölçekli) = %.4f" % abs((xb + b / pl * Fx).mean(0) - (xb + Fx)).max())

# ============ 5) Eğitim: düz ağ derinleşince zorlanır, artık ağ zorlanmaz ============
def iki_ay(n, r):
    t = r.uniform(0, np.pi, n // 2)
    a = np.c_[np.cos(t), np.sin(t)]; b_ = np.c_[1 - np.cos(t), 0.5 - np.sin(t)]
    return np.vstack([a, b_]) + r.normal(0, 0.12, (n, 2)), np.r_[np.zeros(n // 2), np.ones(n // 2)]
X, y = iki_ay(400, np.random.default_rng(0))
W_ = 16                                                                     # genişlik

def kur(derinlik, artik, seed):            # derinlik = 1 (giriş) + gizli katmanlar; artıkta blok başına 2 katman
    r = np.random.default_rng(seed)
    n = (derinlik - 1) // 2 if artik else derinlik - 1
    dal = lambda: [r.normal(0, np.sqrt(2 / W_), (W_, W_)), np.zeros(W_)]
    bloklar = [dal() + ([np.zeros((W_, W_)), np.zeros(W_)] if artik else []) for _ in range(n)]   # artık: son katman sıfır
    return {"Wg": r.normal(0, 1.0, (W_, 2)), "bg": np.zeros(W_), "wc": r.normal(0, W_ ** -0.5, W_), "bc": 0.0, "B": bloklar, "artik": artik}

def ileri(m, atla=-1):
    z0 = X @ m["Wg"].T + m["bg"]; h = np.maximum(z0, 0); onb = []
    for i, p in enumerate(m["B"]):
        if i == atla: onb.append(None); continue                           # bu bloğu/katmanı kaldır (kimlik)
        z = h @ p[0].T + p[1]
        if m["artik"]:
            a = np.maximum(z, 0); onb.append((h, z, a)); h = h + a @ p[2].T + p[3]
        else:
            onb.append((h, z)); h = np.maximum(z, 0)
    s = np.clip(h @ m["wc"] + m["bc"], -30, 30); P = 1 / (1 + np.exp(-s))
    kayip = -np.mean(y * np.log(P + 1e-12) + (1 - y) * np.log(1 - P + 1e-12))
    return kayip, P, (z0, h, onb)

def adim_at(m, lr):
    kayip, P, (z0, h, onb) = ileri(m)
    ds = (P - y) / len(y); gwc = h.T @ ds; gbc = ds.sum(); g = np.outer(ds, m["wc"]); gr = []
    for p, o in zip(m["B"][::-1], onb[::-1]):
        if m["artik"]:
            h_, z, a = o; g2 = (g @ p[2]) * (z > 0)
            gr.append((g2.T @ h_, g2.sum(0), g.T @ a, g.sum(0))); g = g + g2 @ p[0]   # kimlik + dal
        else:
            h_, z = o; g2 = g * (z > 0); gr.append((g2.T @ h_, g2.sum(0))); g = g2 @ p[0]
    g0 = g * (z0 > 0)
    for p, q in zip(m["B"], gr[::-1]):
        for k in range(len(p)): p[k] -= lr * q[k]
    m["Wg"] -= lr * g0.T @ X; m["bg"] -= lr * g0.sum(0); m["wc"] -= lr * gwc; m["bc"] -= lr * gbc
    return kayip

ADIM, LR = 400, 0.05
gecmis, modeller = {}, {}
print("\nderinlik  tür     tohum1   tohum2   tohum3   (son eğitim kaybı)")
for derinlik, artik in [(5, False), (31, False), (31, True)]:
    sonlar = []
    for tohum in (1, 2, 3):
        m = kur(derinlik, artik, tohum); egri = []
        for it in range(ADIM):
            k = adim_at(m, LR)
            if it % 10 == 0: egri.append(k)
        gecmis[(derinlik, artik, tohum)] = egri; modeller[(derinlik, artik, tohum)] = m
        sonlar.append(ileri(m)[0])
    print("%8d  %-6s  %s   ortalama %.3f" % (derinlik, "artık" if artik else "düz", "  ".join("%.3f" % s for s in sonlar), np.mean(sonlar)))

# Tek blok kaldırma deneyi (tohum 1): artık ağ bir topluluk gibi davranıyorsa kayıp az değişir
print("\nBir katmanı/bloğu kaldırınca kayıp (tohum 1; kaldırmadan önceki kayıp parantezde):")
for ad, anahtar in [("düz   31 katman", (31, False, 1)), ("artık 31 katman", (31, True, 1))]:
    m = modeller[anahtar]; n = len(m["B"])
    sonuc = [ileri(m, atla=i)[0] for i in range(n)]
    print("%-16s (%.3f)  tek tek kaldırılınca kayıp: ortalama %.3f, en kötü %.3f" % (
        ad, ileri(m)[0], np.mean(sonuc), np.max(sonuc)))
