"""Ders 04 — GAN: min-max amaç ve optimal ayırıcı.

Bölümler:
 1. Elle örnek: ayrık dağılımlarda D*, V(D*, G) ve 2 JS - ln 4.
 2. Doymuş ve doymayan kaybın logit gradyanı.
 3. Örtüşmeyen dağılımlarda JS sabit, W1 doğrusal.
 4. Kantorovich-Rubinstein: ayrık W1'in birincil ve ikincil LP çözümü.
 5. WGAN-GP ve R1 cezalarının autograd ile hesabı.
 6. 2B halka (8 Gauss) üzerinde GAN: doymuş/doymayan, mod çöküşü, R1.

Çalıştırma (CPU yeterli, GPU kullanılmaz):
    asama-5/.venv-gpu/Scripts/python.exe asama-6/kod/0004_gan_halka.py
"""
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linprog
from scipy.stats import wasserstein_distance

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

torch.set_num_threads(4)
CIKTI = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cikti")
os.makedirs(CIKTI, exist_ok=True)


# ---------------------------------------------------------------- 1. Elle örnek
def js(p, q):
    """Jensen-Shannon sapması (nat). 0 * ln 0 = 0 kuralı uygulanır."""
    m = (p + q) / 2
    def kl(a, b):
        k = a > 0
        return float(np.sum(a[k] * np.log(a[k] / b[k])))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def bolum1():
    print("=== 1. Elle örnek: D*, V(D*, G) ve 2 JS - ln 4 ===")
    p = np.array([0.5, 0.3, 0.2, 0.0])   # p_veri, x = 0, 1, 2, 3
    q = np.array([0.1, 0.2, 0.3, 0.4])   # p_G
    d_yildiz = p / (p + q)               # Önerme 1: D*(x) = p_veri / (p_veri + p_G)
    print("D*        :", np.round(d_yildiz, 6))
    # V(D, G) = sum_x [ p ln D + q ln(1 - D) ]; p = 0 olan terim 0 sayılır
    def V(d):
        a = np.where(p > 0, p * np.log(np.where(p > 0, d, 1.0)), 0.0)
        b = np.where(q > 0, q * np.log(np.where(q > 0, 1 - d, 1.0)), 0.0)
        return float(a.sum() + b.sum()), a, b
    v, a, b = V(d_yildiz)
    print("p ln D*   :", np.round(a, 6), " toplam", round(float(a.sum()), 6))
    print("q ln(1-D*):", np.round(b, 6), " toplam", round(float(b.sum()), 6))
    j = js(p, q)
    print(f"V(D*, G) = {v:.6f}   JS = {j:.6f}   2 JS - ln 4 = {2 * j - math.log(4):.6f}")
    print(f"fark |V - (2 JS - ln 4)| = {abs(v - (2 * j - math.log(4))):.2e}  (eşik 1e-12)")
    # noktasal maksimizasyon: her x için d -> p ln d + q ln(1 - d) ızgarada en büyük nerede?
    d_izgara = np.linspace(1e-6, 1 - 1e-6, 1_000_001)
    for i in range(3):   # x = 3'te p = 0: en iyi D = 0 (sınırda), ızgara dışı
        f = p[i] * np.log(d_izgara) + q[i] * np.log(1 - d_izgara)
        print(f"x={i}: ızgara argmax = {d_izgara[f.argmax()]:.6f}   u/(u+v) = {d_yildiz[i]:.6f}")
    # rastgele D'ler V(D*)'yi geçemez
    rng = np.random.default_rng(0)
    rastgele = max(V(np.clip(rng.uniform(size=4), 1e-9, 1 - 1e-9))[0] for _ in range(100_000))
    print(f"100000 rastgele D içinde en büyük V = {rastgele:.6f}  <=  V(D*) = {v:.6f}")
    print(f"p_G = p_veri iken: D* = 0.5, V = {2 * math.log(0.5):.6f}  (-ln 4 = {-math.log(4):.6f})")


# ---------------------------------------------------------------- 2. Gradyan analizi
def bolum2():
    print("\n=== 2. Logit a'ya göre üreteç kaybının türevi (D = sigmoid(a)) ===")
    print("   D(G(z))      a     doymuş dL/da   doymayan dL/da   oran")
    for d in [0.001, 0.01, 0.1, 0.5, 0.9]:
        a = torch.tensor(math.log(d / (1 - d)), dtype=torch.float64, requires_grad=True)
        L_doy = torch.log(1 - torch.sigmoid(a))     # en küçüklenir: ln(1 - D)
        g1, = torch.autograd.grad(L_doy, a)
        L_dym = -F.logsigmoid(a)                     # en küçüklenir: -ln D
        g2, = torch.autograd.grad(L_dym, a)
        print(f"   {d:7.3f}  {a.item():8.4f}   {g1.item():12.6f}   {g2.item():14.6f}   {g1.item() / g2.item():.6f}")


# ---------------------------------------------------------------- 3. JS ve W1
def bolum3():
    print("\n=== 3. U[0, w] ile U[theta, theta + w]: JS ve W1 (w = 0.2) ===")
    w, n = 0.2, 200_000
    x = np.linspace(-1, 2, 300_001)
    dx = x[1] - x[0]
    rng = np.random.default_rng(1)
    s0 = rng.uniform(0, w, n)
    print("  theta   JS (ızgara)  JS formül   W1 (örnek)  W1 formül")
    for th in [0.0, 0.05, 0.1, 0.2, 0.5, 1.0]:
        p = ((x >= 0) & (x < w)).astype(float) / w * dx
        q = ((x >= th) & (x < th + w)).astype(float) / w * dx
        p, q = p / p.sum(), q / q.sum()
        w1 = wasserstein_distance(s0, rng.uniform(th, th + w, n))
        print(f"  {th:5.2f}   {js(p, q):10.6f}  {min(th / w, 1) * math.log(2):9.6f}   {w1:10.6f}  {th:9.6f}")
    print(f"  ln 2 = {math.log(2):.6f}: theta >= w iken JS sabit, türevi 0")


# ---------------------------------------------------------------- 4. KR ikiliği
def bolum4():
    print("\n=== 4. Kantorovich-Rubinstein: ayrık W1, birincil ve ikincil LP ===")
    p = np.array([0.5, 0.3, 0.2, 0.0])
    q = np.array([0.1, 0.2, 0.3, 0.4])
    K = len(p)
    c = np.abs(np.arange(K)[:, None] - np.arange(K)[None, :]).astype(float).ravel()
    A = np.zeros((2 * K, K * K))
    for i in range(K):
        A[i, i * K:(i + 1) * K] = 1          # sum_j P_ij = p_i
        A[K + i, i::K] = 1                   # sum_i P_ij = q_j
    birincil = linprog(c, A_eq=A, b_eq=np.concatenate([p, q]), bounds=(0, None), method="highs")
    P = birincil.x.reshape(K, K)
    # ikincil: en büyükle sum_i (p_i - q_i) f_i, |f_{i+1} - f_i| <= 1 ; linprog en küçükler
    Aub = np.zeros((2 * (K - 1), K))
    for i in range(K - 1):
        Aub[2 * i, i + 1], Aub[2 * i, i] = 1, -1
        Aub[2 * i + 1, i + 1], Aub[2 * i + 1, i] = -1, 1
    ikincil = linprog(-(p - q), A_ub=Aub, b_ub=np.ones(2 * (K - 1)), bounds=(None, None), method="highs")
    f = ikincil.x - ikincil.x[-1]           # f sabit kayma dışında belirli; son eleman 0
    cdf = np.abs(np.cumsum(p) - np.cumsum(q)).sum()
    print("ulaştırma planı P:\n", np.round(P, 4) + 0.0)        # + 0.0: "-0." yazımını siler
    print(f"birincil min <P, C> = {birincil.fun:.6f}")
    print(f"ikincil max sum (p - q) f = {-ikincil.fun:.6f}   f = {np.round(f, 4)}")
    print(f"1B formül sum |F_p - F_q| = {cdf:.6f}")
    print(f"fark |birincil - ikincil| = {abs(birincil.fun + ikincil.fun):.2e}  (eşik 1e-9)")


# ---------------------------------------------------------------- 5. GP ve R1
def bolum5():
    print("\n=== 5. WGAN-GP ve R1 cezası: f(x) = 3 x1 + 4 x2 (||grad f|| = 5) ===")
    torch.manual_seed(0)
    f = lambda x: 3 * x[:, 0] + 4 * x[:, 1]
    x_veri = torch.randn(64, 2)
    x_sahte = torch.randn(64, 2) + 3
    eps = torch.rand(64, 1)
    x_ara = (eps * x_veri + (1 - eps) * x_sahte).requires_grad_(True)   # ara nokta
    g, = torch.autograd.grad(f(x_ara).sum(), x_ara, create_graph=True)
    lam = 10.0
    gp = lam * ((g.norm(dim=1) - 1) ** 2).mean()
    x_v = x_veri.clone().requires_grad_(True)
    g2, = torch.autograd.grad(f(x_v).sum(), x_v, create_graph=True)
    gamma = 0.1
    r1 = gamma / 2 * (g2.pow(2).sum(1)).mean()
    print(f"GP  = lambda * (5 - 1)^2 = {gp.item():.4f}   (beklenen {lam * 16:.4f})")
    print(f"R1  = gamma/2 * 5^2      = {r1.item():.4f}   (beklenen {gamma / 2 * 25:.4f})")


# ---------------------------------------------------------------- 6. Halka GAN
R_HALKA, SIG, K_MOD = 2.0, 0.05, 8
MERKEZ = torch.tensor([[R_HALKA * math.cos(2 * math.pi * k / K_MOD),
                        R_HALKA * math.sin(2 * math.pi * k / K_MOD)] for k in range(K_MOD)])


def veri_ornekle(n, gen):
    k = torch.randint(0, K_MOD, (n,), generator=gen)            # mod seç (eşit olasılık)
    return MERKEZ[k] + SIG * torch.randn(n, 2, generator=gen)    # merkeze küçük Gauss gürültüsü


def mlp(giris, cikis, gizli=128, derinlik=3):
    katmanlar, d = [], giris
    for _ in range(derinlik):
        katmanlar += [nn.Linear(d, gizli), nn.ReLU()]
        d = gizli
    katmanlar.append(nn.Linear(d, cikis))
    return nn.Sequential(*katmanlar)


def olc(x):
    """kapsanan mod sayısı, kalite oranı, mod başına örnek sayısı, en yakın moda ortalama uzaklık."""
    uz = torch.cdist(x, MERKEZ)
    en_yakin, k = uz.min(1)
    iyi = en_yakin < 3 * SIG                                   # 3 sigma içinde: "kaliteli" örnek
    sayi = torch.bincount(k[iyi], minlength=K_MOD)
    kapsanan = int((sayi >= 0.2 * len(x) / K_MOD).sum())       # payının en az %20'si gelen mod
    return kapsanan, float(iyi.float().mean()), sayi, float(en_yakin.mean())


def egit(kayip, lr_g, lr_d, gamma, adim, tohum, g_opt="adam", kayit=0):
    torch.manual_seed(tohum)
    gen = torch.Generator().manual_seed(1000 + tohum)
    G, D = mlp(2, 2), mlp(2, 1)                                # z boyutu 2; D logit verir
    if g_opt == "sgd":
        oG = torch.optim.SGD(G.parameters(), lr=lr_g)
    else:
        oG = torch.optim.Adam(G.parameters(), lr=lr_g, betas=(0.5, 0.999))
    oD = torch.optim.Adam(D.parameters(), lr=lr_d, betas=(0.5, 0.999))
    z_sabit = torch.randn(2000, 2, generator=gen)              # ölçüm için hep aynı z
    B, gecmis, gnorm = 256, [], []
    for t in range(1, adim + 1):
        # --- ayırıcı adımı: en küçükle -ln D(x) - ln(1 - D(G(z))) [+ R1]
        x = veri_ornekle(B, gen).requires_grad_(gamma > 0)
        x_sahte = G(torch.randn(B, 2, generator=gen)).detach()
        a_veri, a_sahte = D(x), D(x_sahte)
        L_D = F.softplus(-a_veri).mean() + F.softplus(a_sahte).mean()   # softplus(-a) = -ln sigmoid(a)
        if gamma > 0:
            g, = torch.autograd.grad(a_veri.sum(), x, create_graph=True)
            L_D = L_D + gamma / 2 * g.pow(2).sum(1).mean()      # R1: yalnız gerçek veride
        oD.zero_grad()
        L_D.backward()
        oD.step()
        # --- üreteç adımı
        a = D(G(torch.randn(B, 2, generator=gen)))
        if kayip == "doymus":
            L_G = -F.softplus(a).mean()          # ln(1 - sigmoid(a)) = -softplus(a)
        else:
            L_G = F.softplus(-a).mean()          # -ln sigmoid(a)
        oG.zero_grad()
        L_G.backward()
        gnorm.append(float(torch.sqrt(sum(p.grad.pow(2).sum() for p in G.parameters()))))
        oG.step()
        if kayit and t % kayit == 0:
            with torch.no_grad():
                _, _, sayi, _ = olc(G(z_sabit))
            gecmis.append(sayi.numpy() / len(z_sabit))
    with torch.no_grad():
        ornek = G(z_sabit)
    return ornek, np.array(gecmis), np.array(gnorm)


def is_calistir(ad_ve_ayar):
    """Paralel işçi: tek bir eğitim koşusu. Her süreç tek iş parçacığı kullanır."""
    torch.set_num_threads(1)
    ad, ayar = ad_ve_ayar
    return ad, egit(**ayar)


def bolum6():
    isler = {
        "doymus_sgd": dict(kayip="doymus", lr_g=0.05, lr_d=1e-3, gamma=0.0, adim=2000, tohum=0, g_opt="sgd"),
        "doymayan_sgd": dict(kayip="doymayan", lr_g=0.05, lr_d=1e-3, gamma=0.0, adim=2000, tohum=0, g_opt="sgd"),
        "doymus_adam": dict(kayip="doymus", lr_g=1e-4, lr_d=1e-3, gamma=0.0, adim=2000, tohum=0),
        "g_hizli": dict(kayip="doymayan", lr_g=1e-3, lr_d=1e-4, gamma=0.0, adim=6000, tohum=0, kayit=100),
    }
    for gamma in [0.0, 0.1, 10.0]:                             # G hızlı ayarı: R1 var/yok, üç tohum
        for tohum in [0, 1, 2]:
            if gamma > 0 or tohum > 0:                         # (0.0, 0) yukarıdaki "g_hizli" koşusudur
                isler[f"ghizli_{gamma}_{tohum}"] = dict(kayip="doymayan", lr_g=1e-3, lr_d=1e-4, gamma=gamma,
                                                       adim=6000, tohum=tohum, kayit=100)
    isler["ghizli_0.0_0"] = isler["g_hizli"]
    for gamma in [0.0, 0.1]:
        for tohum in [0, 1, 2]:
            isler[f"ttur_{gamma}_{tohum}"] = dict(kayip="doymayan", lr_g=1e-4, lr_d=1e-3, gamma=gamma,
                                                 adim=6000, tohum=tohum, kayit=100)
    sira = sorted(isler.items(), key=lambda kv: -kv[1]["adim"] * (2 if kv[1]["gamma"] > 0 else 1))
    with ProcessPoolExecutor(max_workers=8) as havuz:          # 17 farklı koşu, en uzunlar önce
        S = dict(havuz.map(is_calistir, [kv for kv in sira if kv[0] != "ghizli_0.0_0"]))
    S["ghizli_0.0_0"] = S["g_hizli"]

    print("\n=== 6a. Doymuş ve doymayan kayıp, üreteç SGD (lr 0.05), 2000 adım ===")
    print("            grad normu: adım 1      adım 10     adım 100    adım 1000   | en yakın moda uzaklık")
    for ad in ["doymus_sgd", "doymayan_sgd"]:
        ornek, _, gn = S[ad]
        m, kal, _, uz = olc(ornek)
        print(f"{ad:12s}  {gn[0]:.2e}   {gn[9]:.2e}   {gn[99]:.2e}   {gn[999]:.2e}   | {uz:.3f} (mod = {m})")
    oran = S["doymus_sgd"][2][100:300].mean() / S["doymayan_sgd"][2][100:300].mean()
    print(f"adım 101-300 ort. grad normu oranı doymuş/doymayan = {oran:.2e}  (eşik < 1e-2)")
    ornek, _, gn = S["doymus_adam"]
    m, kal, _, uz = olc(ornek)
    print(f"doymuş + Adam (lr_G 1e-4): grad normu adım 100 = {gn[99]:.2e} | uzaklık = {uz:.3f} | mod = {m}")
    sonuc = {"doymus": S["doymus_sgd"][0], "doymayan": S["doymayan_sgd"][0]}

    print("\n=== 6b. Üreteç hızlı (lr_G = 1e-3, lr_D = 1e-4), doymayan, 6000 adım ===")
    ornek_a, gecmis_a, _ = S["g_hizli"]
    baskin = [int(h.argmax()) if h.max() > 0.05 else -1 for h in gecmis_a]
    print("her 500 adımda baskın mod (-1: hiçbir mod %5 almıyor):", baskin[4::5])
    print("ziyaret edilen farklı baskın mod sayısı:", len(set(b for b in baskin if b >= 0)))
    print("en çok iki mod kapsanan kayıt oranı (60 kayıt):",
          round(float(np.mean([(h > 0.025).sum() <= 2 for h in gecmis_a])), 3))
    m, kal, _, _ = olc(ornek_a)
    print(f"son durum: mod = {m}, kalite = {kal:.3f}")

    print("\n=== 6c. TTUR (lr_G = 1e-4, lr_D = 1e-3), doymayan, 6000 adım, R1 var/yok ===")
    tablo, kayitlar = {}, {}
    for gamma in [0.0, 0.1]:
        modlar = []
        for tohum in [0, 1, 2]:
            ornek, gecmis, _ = S[f"ttur_{gamma}_{tohum}"]
            m, kal, sayi, _ = olc(ornek)
            modlar.append(m)
            if tohum == 0:
                kayitlar[gamma] = (ornek, gecmis)
            print(f"gamma={gamma:3.1f} tohum={tohum}: mod = {m}, kalite = {kal:.3f}, mod başına = {sayi.tolist()}")
        tablo[gamma] = np.mean(modlar)
    print(f"ortalama mod: R1 yok = {tablo[0.0]:.2f}, R1 (gamma = 0.1) = {tablo[0.1]:.2f}")
    print("doğrulama: R1 ortalaması >= 7 ve R1'siz ortalamadan büyük ->",
          "GEÇTİ" if tablo[0.1] >= 7 and tablo[0.1] > tablo[0.0] else "KALDI")

    print("\n=== 6d. Aynı G hızlı ayar (lr_G = 1e-3, lr_D = 1e-4), R1 var/yok, üç tohum ===")
    tablo_h, kayitlar_h = {}, {}
    for gamma in [0.0, 0.1, 10.0]:
        modlar = []
        for tohum in [0, 1, 2]:
            ornek, gecmis, _ = S[f"ghizli_{gamma}_{tohum}"]
            m, kal, sayi, _ = olc(ornek)
            modlar.append(m)
            if tohum == 0:
                kayitlar_h[gamma] = (ornek, gecmis)
            print(f"gamma={gamma:4.1f} tohum={tohum}: mod = {m}, kalite = {kal:.3f}, mod başına = {sayi.tolist()}")
        tablo_h[gamma] = np.mean(modlar)
    print(f"ortalama mod: R1 yok = {tablo_h[0.0]:.2f}, gamma = 0.1: {tablo_h[0.1]:.2f}, "
          f"gamma = 10: {tablo_h[10.0]:.2f}")
    print("doğrulama: gamma = 10 ortalaması >= 6 ve R1'siz ortalamadan büyük ->",
          "GEÇTİ" if tablo_h[10.0] >= 6 and tablo_h[10.0] > tablo_h[0.0] else "KALDI")

    # --- Şekil: örnekler
    gen = torch.Generator().manual_seed(5)
    veri = veri_ornekle(2000, gen)
    paneller = [("gerçek veri", veri), ("doymuş, SGD", sonuc["doymus"]), ("doymayan, SGD", sonuc["doymayan"]),
                ("G hızlı (lr_G > lr_D)", ornek_a), ("G hızlı + R1 (γ = 0,1)", kayitlar_h[0.1][0]),
                ("G hızlı + R1 (γ = 10)", kayitlar_h[10.0][0]), ("TTUR, R1 yok", kayitlar[0.0][0]),
                ("TTUR + R1 (γ = 0,1)", kayitlar[0.1][0])]
    fig, eks = plt.subplots(2, 4, figsize=(14, 7))
    for ax, (ad, x) in zip(eks.ravel(), paneller):
        ax.scatter(MERKEZ[:, 0], MERKEZ[:, 1], s=120, facecolors="none", edgecolors="0.6")
        ax.scatter(x[:, 0], x[:, 1], s=2, alpha=0.4, color="C0")
        m, kal, _, _ = olc(x)
        ax.set_title(f"{ad}\nmod = {m}, kalite = {kal:.2f}".replace(".", ","), fontsize=10)
        ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(os.path.join(CIKTI, "0004_ornekler.png"), dpi=110)
    plt.close(fig)

    # --- Şekil: mod payı - zaman ısı haritası
    fig, eks = plt.subplots(4, 1, figsize=(10, 8.5), sharex=True)
    for ax, (ad, h) in zip(eks, [("G hızlı (lr_G = 1e-3, lr_D = 1e-4)", gecmis_a),
                                 ("G hızlı + R1 (γ = 10)", kayitlar_h[10.0][1]),
                                 ("TTUR, R1 yok", kayitlar[0.0][1]), ("TTUR + R1 (γ = 0,1)", kayitlar[0.1][1])]):
        im = ax.imshow(h.T, aspect="auto", cmap="viridis", vmin=0, vmax=0.25,
                       extent=[0, len(h) * 100, K_MOD - 0.5, -0.5])
        ax.set_ylabel("mod"); ax.set_title(ad, fontsize=10)
    eks[-1].set_xlabel("adım")
    fig.colorbar(im, ax=eks, label="örnek payı (3σ içinde)")
    fig.savefig(os.path.join(CIKTI, "0004_mod_zaman.png"), dpi=110)
    plt.close(fig)
    print("şekiller: 0004_ornekler.png, 0004_mod_zaman.png")


if __name__ == "__main__":
    t0 = time.time()
    bolum1()
    bolum2()
    bolum3()
    bolum4()
    bolum5()
    bolum6()
    print(f"\nsüre: {time.time() - t0:.0f} s")
