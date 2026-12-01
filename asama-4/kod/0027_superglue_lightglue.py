"""Ders 0027 — Öğrenilmiş eşleme: SuperGlue ve LightGlue.

Bölümler:
  1. Elle örnek: kısmi atama, dustbin ve log uzayında Sinkhorn (NumPy)
  2. Sinkhorn denetimleri: kenar toplamları, KKT biçimi, ikili amaç artışı,
     eps -> 0 iken kaba kuvvet en iyi kısmi atamayla aynı sonuç
  3. LightGlue ataması: eşleşebilirlik x çift softmax; resmî işlevle karşılaştırma
  4. Hız: Sinkhorn (T = 100) ve çift softmax (GPU, M = N = 2048)
  5. Dönen (rotary) konum kodlaması: göreli olma denetimi (eğitilmiş ağırlıkla)
  6. Uyarlamalı derinlik ve genişlik eşikleri (lambda_l, alpha, beta)
  7. SuperPoint + LightGlue ve SuperPoint + NN-karşılıklı: bilinen homografide doğruluk
  8. Poz hattı: TUM fr1_xyz iki kare, LightGlue + RANSAC + recoverPose, yer gerçeğiyle açı farkı
  9. ms ölçümü: uyarlamalı derinlik açık / kapalı, genişlik açık / kapalı, nokta sayısı; CPU ve GPU

Bu derste kamera karesi yerine OpenCV örnek görüntüleri (building.jpg, graf1.png, graf3.png)
ve TUM RGB-D fr1_xyz kareleri kullanılır. GPU betiği: araclar/gpu_calistir.py ile çalıştırılır.
Süreler bu makineye özgüdür. Isınma + tekrar + medyan.
"""
import itertools
import math
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import torch

from lightglue import LightGlue, SuperPoint
from lightglue.lightglue import apply_cached_rotary_emb, sigmoid_log_double_softmax
from lightglue.utils import numpy_image_to_torch

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri"
OPENCV = VERI / "opencv"
TUM = VERI / "tum" / "rgbd_dataset_freiburg1_xyz"
ADRES = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"
TUM_ADRES = "https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download (fr1/xyz)"

np.set_printoptions(precision=6, suppress=True, linewidth=110)
torch.manual_seed(0)
RNG = np.random.default_rng(0)
CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"


def gecti(kosul):
    return "GEÇTİ" if kosul else "KALDI"


def dosya_var_mi():
    eksik = [n for n in ("building.jpg", "graf1.png", "graf3.png") if not (OPENCV / n).exists()]
    for n in eksik:
        print(f"Eksik: {OPENCV / n}  ->  {ADRES}{n}")
    if not (TUM / "rgb.txt").exists():
        print(f"Eksik: {TUM}  ->  {TUM_ADRES}")
        eksik.append("tum")
    if eksik:
        sys.exit(1)


# ---------------------------------------------------------------------------
# 1-2. Sinkhorn (NumPy, log uzayı)
# ---------------------------------------------------------------------------
def logsumexp(x, eksen):
    m = x.max(axis=eksen, keepdims=True)
    return (m + np.log(np.exp(x - m).sum(axis=eksen, keepdims=True))).squeeze(eksen)


def dustbin_ekle(S, z):
    """S (M x N) -> S_bar ((M+1) x (N+1)); son satır ve sütun z (SG (8))."""
    M, N = S.shape
    Sb = np.full((M + 1, N + 1), float(z))
    Sb[:M, :N] = S
    return Sb


def kenarlar(M, N):
    """a = (1_M, N), b = (1_N, M) (SG (9))."""
    a = np.concatenate([np.ones(M), [N]])
    b = np.concatenate([np.ones(N), [M]])
    return a, b


def sinkhorn_log(Sb, a, b, T, eps=1.0, kayit=False):
    """log P = Sb/eps + f + g; f ve g sırayla satır ve sütun kenarını tutturur."""
    C = Sb / eps
    loga, logb = np.log(a), np.log(b)
    f = np.zeros(len(a))
    g = np.zeros(len(b))
    gecmis = []
    for _ in range(T):
        f = loga - logsumexp(C + g[None, :], 1)      # satır normalleştirme
        g = logb - logsumexp(C + f[:, None], 0)      # sütun normalleştirme
        if kayit:
            P = np.exp(C + f[:, None] + g[None, :])
            gecmis.append((np.abs(P.sum(1) - a).max(), ikili_amac(Sb, a, b, f, g, eps)))
    P = np.exp(C + f[:, None] + g[None, :])
    return P, f, g, gecmis


def sinkhorn_esik(Sb, a, b, eps, tol=1e-12, T_en_cok=200_000):
    """Satır kenar hatası tol altına inene kadar (en çok T_en_cok) Sinkhorn; (P, T, hata)."""
    C = Sb / eps
    loga, logb = np.log(a), np.log(b)
    f = np.zeros(len(a))
    g = np.zeros(len(b))
    for t in range(1, T_en_cok + 1):
        f = loga - logsumexp(C + g[None, :], 1)
        g = logb - logsumexp(C + f[:, None], 0)
        if t % 10 == 0 or t == T_en_cok:
            P = np.exp(C + f[:, None] + g[None, :])
            hata = np.abs(P.sum(1) - a).max()
            if hata < tol:
                break
    return P, t, hata


def ikili_amac(Sb, a, b, f, g, eps):
    """D(f, g) = <f,a> + <g,b> - sum exp(C + f + g), log ölçeğinde (eps ile çarpılmış)."""
    C = Sb / eps
    return eps * (f @ a + g @ b - np.exp(C + f[:, None] + g[None, :]).sum())


def en_iyi_kismi_atama(S, z):
    """Kaba kuvvet: bütün kısmi eşlemeler; puan = sum S_ij + z (M + N - k)."""
    M, N = S.shape
    en_iyi, secim = -np.inf, None
    for k in range(0, min(M, N) + 1):
        for satirlar in itertools.combinations(range(M), k):
            for sutunlar in itertools.permutations(range(N), k):
                puan = sum(S[i, j] for i, j in zip(satirlar, sutunlar)) + z * (M + N - k)
                if puan > en_iyi:
                    en_iyi, secim = puan, list(zip(satirlar, sutunlar))
    return en_iyi, secim


def atamadan_eslesme(P, M, N, esik):
    """Dustbin atılır (P = P_bar[:M,:N]); satırda ve sütunda en büyük (karşılıklı) ve P > esik."""
    P = P[:M, :N]
    es = []
    for i in range(M):
        j = int(np.argmax(P[i]))
        if int(np.argmax(P[:, j])) == i and P[i, j] > esik:
            es.append((i, j))
    return es


def bolum_1_2():
    print("=== 1. Elle örnek: dustbin ve Sinkhorn (M = 3, N = 2, z = 1) ===")
    S = np.array([[3.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    z = 1.0
    M, N = S.shape
    Sb = dustbin_ekle(S, z)
    a, b = kenarlar(M, N)
    print("S_bar =\n", Sb)
    print("a =", a, " b =", b, " toplam kütle:", a.sum(), b.sum())
    K = np.exp(Sb)
    print("K = exp(S_bar) =\n", K)
    # Çarpımsal biçimle ilk iki yineleme (elle örneğin ara sonuçları)
    v = np.ones(N + 1)
    for t in (1, 2):
        Kv = K @ v
        u = a / Kv
        KTu = K.T @ u
        v = b / KTu
        P = u[:, None] * K * v[None, :]
        print(f"-- yineleme {t}: K v =", Kv)
        print(f"   u = a / (K v) =", u)
        print(f"   K^T u =", KTu)
        print(f"   v = b / (K^T u) =", v)
        print(f"   satır toplamı =", P.sum(1), " sütun toplamı =", P.sum(0))
    P100, f, g, gecmis = sinkhorn_log(Sb, a, b, 100, kayit=True)
    print("-- T = 100 (log uzayı) P_bar =\n", P100)
    print("   satır toplamı =", P100.sum(1), " sütun toplamı =", P100.sum(0))
    hata_r = np.abs(P100.sum(1) - a).max()
    hata_c = np.abs(P100.sum(0) - b).max()
    print(f"   kenar hatası: satır {hata_r:.2e}, sütun {hata_c:.2e}  (eşik 1e-9): {gecti(max(hata_r, hata_c) < 1e-9)}")
    print("   P (dustbin atılmış, P = P_bar[:M,:N]) =\n", P100[:M, :N])
    print("   eşleşmeme olasılığı P_bar[i, N+1] =", P100[:M, N])
    es = atamadan_eslesme(P100, M, N, 0.2)
    print("   karşılıklı en büyük (resmî kod) ve P > 0.2 (SG §4) eşleşmeler (A, B; 0'dan sayılır):", es)

    print("\n=== 2. Sinkhorn denetimleri ===")
    # (a) KKT biçimi: log P - S_bar = f_i + g_j  ->  rütbe-1 yapı (çift farklar sıfır)
    R = np.log(P100) - Sb
    kkt = np.abs(R - R[:, :1] - R[:1, :] + R[0, 0]).max()
    print(f"(a) log P - S_bar = f_i + g_j biçimi, en büyük sapma {kkt:.2e} (eşik 1e-12): {gecti(kkt < 1e-12)}")
    # (b) ikili amaç her yinelemede artar
    D = np.array([d for _, d in gecmis])
    artis = np.diff(D)
    print(f"(b) ikili amaç D: 1. yineleme {D[0]:.6f}, 2. {D[1]:.6f}, 100. {D[-1]:.6f}; en küçük artış {artis.min():.2e} (>= -1e-12): {gecti(artis.min() >= -1e-12)}")
    # (c) eps -> 0: kaba kuvvet en iyi kısmi atama
    puan, secim = en_iyi_kismi_atama(S, z)
    print(f"(c) kaba kuvvet en iyi kısmi atama: {secim}, puan {puan:.1f}")
    #     küçük eps'te Sinkhorn yavaş yakınsar: T, kenar hatası 1e-12 altına inene kadar (en çok 200000)
    tam = np.zeros((M, N))
    for i, j in secim:
        tam[i, j] = 1
    for eps in (1.0, 0.1, 0.02):
        Pe, T_e, hata_e = sinkhorn_esik(Sb, a, b, eps)
        es_e = atamadan_eslesme(Pe, M, N, 0.2)
        fark = np.abs(Pe[:M, :N] - tam).max()
        print(f"    eps = {eps:<4}: T = {T_e}, satır kenar hatası {hata_e:.1e}, tam atamaya uzaklık {fark:.2e}")
        print("               P[:M,:N] =", np.round(Pe[:M, :N], 5).tolist(), " eşleşme:", es_e)
    print(f"    eps = 0.02 ile tam atamaya en büyük uzaklık {fark:.2e} (eşik 1e-3): {gecti(fark < 1e-3)}")
    # (d) rastgele büyük örnek: yakınsama eğrisi
    Mr, Nr = 512, 400
    Sr = RNG.normal(0, 2, (Mr, Nr))
    perm = RNG.permutation(Nr)[:300]
    Sr[np.arange(300), perm] += 8.0             # 300 gerçek eşleşme
    Sbr = dustbin_ekle(Sr, 4.0)
    ar, br = kenarlar(Mr, Nr)
    _, _, _, gecmis_r = sinkhorn_log(Sbr, ar, br, 100, kayit=True)
    hr = [h for h, _ in gecmis_r]
    print(f"(d) M = 512, N = 400, 300 gerçek eşleşme: satır kenar hatası T=1: {hr[0]:.2e}, T=10: {hr[9]:.2e}, T=100: {hr[99]:.2e}")
    return S, z, gecmis, hr


# ---------------------------------------------------------------------------
# 3. LightGlue ataması
# ---------------------------------------------------------------------------
def softmax(x, eksen):
    e = np.exp(x - x.max(axis=eksen, keepdims=True))
    return e / e.sum(axis=eksen, keepdims=True)


def lightglue_atama(S, sA, sB):
    """P_ij = sA_i sB_j softmax_j(S_i.) softmax_i(S_.j)  (LG (8))."""
    return sA[:, None] * sB[None, :] * softmax(S, 1) * softmax(S, 0)


def bolum_3(S):
    print("\n=== 3. LightGlue ataması: eşleşebilirlik ve çift softmax ===")
    sA = np.array([0.95, 0.90, 0.20])
    sB = np.array([0.95, 0.90])
    print("satır softmax =\n", softmax(S, 1))
    print("sütun softmax =\n", softmax(S, 0))
    P = lightglue_atama(S, sA, sB)
    print("P = sigma_A sigma_B x satır x sütun =\n", P)
    # resmî işlev: log atama; z = logit(sigma)
    zA = torch.tensor(np.log(sA / (1 - sA)), dtype=torch.float64)[None, :, None]
    zB = torch.tensor(np.log(sB / (1 - sB)), dtype=torch.float64)[None, :, None]
    logP = sigmoid_log_double_softmax(torch.tensor(S)[None], zA, zB)[0].numpy()
    fark = np.abs(np.exp(logP[:3, :2]) - P).max()
    print("resmî sigmoid_log_double_softmax, exp(log P) =\n", np.exp(logP))
    print(f"NumPy ile fark {fark:.2e} (eşik 1e-12): {gecti(fark < 1e-12)}")
    print("son sütun = 1 - sigma_A:", np.exp(logP[:3, 2]), " son satır = 1 - sigma_B:", np.exp(logP[3, :2]))
    tau = 0.1
    es = atamadan_eslesme(P, 3, 2, tau)
    print(f"tau = {tau}: karşılıklı en büyük ve P > tau olan eşleşmeler:", es)


# ---------------------------------------------------------------------------
# 4. Hız: Sinkhorn ve çift softmax
# ---------------------------------------------------------------------------
def olc(fn, isinma=10, tekrar=50, cuda=True):
    for _ in range(isinma):
        fn()
    if cuda:
        torch.cuda.synchronize()
    sureler = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize()
        sureler.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(sureler))


def sinkhorn_torch(Sb, loga, logb, T):
    f = torch.zeros_like(loga)
    g = torch.zeros_like(logb)
    for _ in range(T):
        f = loga - torch.logsumexp(Sb + g[None, :], 1)
        g = logb - torch.logsumexp(Sb + f[:, None], 0)
    return Sb + f[:, None] + g[None, :]


def bolum_4():
    print("\n=== 4. Hız: Sinkhorn (T = 100) ve çift softmax, M = N = 2048, GPU float32 ===")
    M = N = 2048
    S = torch.randn(M, N, device=CIHAZ)
    Sb = torch.full((M + 1, N + 1), 1.0, device=CIHAZ)
    Sb[:M, :N] = S
    loga = torch.cat([torch.zeros(M, device=CIHAZ), torch.tensor([math.log(N)], device=CIHAZ)])
    logb = torch.cat([torch.zeros(N, device=CIHAZ), torch.tensor([math.log(M)], device=CIHAZ)])
    z0 = torch.randn(1, M, 1, device=CIHAZ)
    z1 = torch.randn(1, N, 1, device=CIHAZ)
    with torch.inference_mode():
        t_sk = olc(lambda: sinkhorn_torch(Sb, loga, logb, 100), isinma=3, tekrar=20)
        t_sk1 = olc(lambda: sinkhorn_torch(Sb, loga, logb, 1), isinma=5, tekrar=50)
        t_ds = olc(lambda: sigmoid_log_double_softmax(S[None], z0, z1), isinma=10, tekrar=50)
    print(f"Sinkhorn T=100: {t_sk:.3f} ms | T=1: {t_sk1:.3f} ms | çift softmax: {t_ds:.3f} ms | oran {t_sk / t_ds:.1f}x")
    print(f"Sinkhorn, çift softmaxtan yavaş mı (oran > 10): {gecti(t_sk / t_ds > 10)}")
    # NumPy, CPU, küçük boyut
    Mn = 512
    Sn = RNG.normal(0, 1, (Mn, Mn))
    Sbn = dustbin_ekle(Sn, 1.0)
    an, bn = kenarlar(Mn, Mn)
    t0 = time.perf_counter()
    for _ in range(3):
        sinkhorn_log(Sbn, an, bn, 100)
    t_np = (time.perf_counter() - t0) / 3 * 1e3
    sA = np.full(Mn, 0.5)
    t0 = time.perf_counter()
    for _ in range(20):
        lightglue_atama(Sn, sA, sA)
    t_np2 = (time.perf_counter() - t0) / 20 * 1e3
    print(f"NumPy CPU, M = N = 512: Sinkhorn T=100 {t_np:.1f} ms, çift softmax {t_np2:.2f} ms (ortalama)")


# ---------------------------------------------------------------------------
# 5. Dönen konum kodlaması
# ---------------------------------------------------------------------------
def bolum_5(eslestirici):
    print("\n=== 5. Dönen (rotary) konum kodlaması ===")
    # (a) 2B bir alt uzayda özdeşlik: (R(ti) q)^T (R(tj) k) = q^T R(tj - ti) k
    def R2(t):
        return np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    q = np.array([1.0, 2.0])
    k = np.array([0.5, -1.0])
    ti, tj = 0.3, 1.1
    sol = (R2(ti) @ q) @ (R2(tj) @ k)
    sag = q @ R2(tj - ti) @ k
    print(f"(a) (R(0.3) q)^T (R(1.1) k) = {sol:.6f}; q^T R(0.8) k = {sag:.6f}")
    # (b) eğitilmiş LightGlue ağırlığıyla: bütün noktaları aynı t kadar kaydır, puanlar değişmez
    pe = eslestirici.posenc
    n = 6
    p = torch.rand(1, n, 2, device=CIHAZ) * 2 - 1              # normalleştirilmiş [-1, 1]
    t = torch.tensor([0.25, -0.4], device=CIHAZ)
    qv = torch.randn(1, 4, n, 64, device=CIHAZ)
    kv = torch.randn(1, 4, n, 64, device=CIHAZ)
    with torch.inference_mode():
        def puan(pp):
            enc = pe(pp)                                        # [2, 1, 1, n, 64]
            qr = apply_cached_rotary_emb(enc, qv)
            kr = apply_cached_rotary_emb(enc, kv)
            return torch.einsum("bhid,bhjd->bhij", qr, kr)
        A0, A1 = puan(p), puan(p + t)
        fark = (A0 - A1).abs().max().item()
        olcek = A0.abs().max().item()
        # karşılaştırma: mutlak kodlama (q + e(p), k + e(p))
        enc0, enc1 = pe(p), pe(p + t)
        e0 = enc0[0, :, 0]                                      # cos bileşenleri [1, n, 64]
        e1 = enc1[0, :, 0]
        Am0 = torch.einsum("bhid,bhjd->bhij", qv + e0[:, None], kv + e0[:, None])
        Am1 = torch.einsum("bhid,bhjd->bhij", qv + e1[:, None], kv + e1[:, None])
        fark_m = (Am0 - Am1).abs().max().item()
    print(f"(b) eğitilmiş Wr ({tuple(pe.Wr.weight.shape)}), öteleme t = (0.25, -0.4): dönen kodlamada en büyük puan farkı {fark:.2e} "
          f"(puan ölçeği {olcek:.1f}; eşik 1e-3): {gecti(fark < 1e-3)}")
    print(f"    aynı frekanslarla toplamsal mutlak kodlamada fark {fark_m:.2f}  (göreli değil)")


# ---------------------------------------------------------------------------
# 6. Uyarlamalı eşikler
# ---------------------------------------------------------------------------
def bolum_6(eslestirici):
    print("\n=== 6. Uyarlamalı derinlik ve genişlik eşikleri ===")
    L = eslestirici.conf.n_layers
    lam = [0.8 + 0.1 * math.exp(-4 * l / L) for l in range(L)]
    print("lambda_l = 0.8 + 0.1 exp(-4 l / L), l = 0..8:", np.round(lam, 4).tolist())
    print("paketteki confidence_thresholds:     ", np.round(eslestirici.confidence_thresholds.cpu().numpy(), 4).tolist())
    print(f"alpha = depth_confidence = {eslestirici.conf.depth_confidence}; beta = 1 - width_confidence = {1 - eslestirici.conf.width_confidence:.2f}")
    print(f"katman sayısı L = {L}, baş sayısı = {eslestirici.conf.num_heads}, d = {eslestirici.conf.descriptor_dim}")
    sayi = sum(p.numel() for p in eslestirici.parameters())
    print(f"LightGlue parametre sayısı: {sayi:,} ({sayi / 1e6:.2f} M)")
    print("budama alt sınırı (nokta sayısı):", eslestirici.pruning_keypoint_thresholds, "-> bu makinede", eslestirici.pruning_min_kpts(torch.device(CIHAZ)))


# ---------------------------------------------------------------------------
# 7. SuperPoint + LightGlue: bilinen homografi
# ---------------------------------------------------------------------------
def tensore(img_bgr):
    return numpy_image_to_torch(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)).to(CIHAZ)


def cikar(cikarici, img_bgr):
    with torch.inference_mode():
        return cikarici.extract(tensore(img_bgr), resize=None)


def esle(eslestirici, f0, f1):
    with torch.inference_mode():
        out = eslestirici({"image0": f0, "image1": f1})
    return out


def nn_karsilikli(f0, f1):
    d0 = f0["descriptors"][0]
    d1 = f1["descriptors"][0]
    with torch.inference_mode():
        sim = d0 @ d1.T
        i01 = sim.argmax(1)
        i10 = sim.argmax(0)
        ok = i10[i01] == torch.arange(len(d0), device=d0.device)
    idx0 = torch.nonzero(ok)[:, 0]
    return torch.stack([idx0, i01[idx0]], 1).cpu().numpy()


def rastgele_homografi(w, h, rng):
    oran = 0.18
    kose = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    oynat = rng.uniform(-oran, oran, (4, 2)) * np.array([w, h])
    return cv2.getPerspectiveTransform(kose, np.float32(kose + oynat))


def bolum_7(cikarici, eslestirici):
    print("\n=== 7. SuperPoint + LightGlue: building.jpg ve bilinen homografi ===")
    img0 = cv2.imread(str(OPENCV / "building.jpg"))
    h, w = img0.shape[:2]
    H = rastgele_homografi(w, h, RNG)
    img1 = cv2.warpPerspective(img0, H, (w, h), borderMode=cv2.BORDER_CONSTANT)
    # ışık değişimi: kazanç, gama ve gürültü
    img1 = np.clip(255 * ((img1 / 255.0) ** 1.4) * 0.8 + RNG.normal(0, 4, img1.shape), 0, 255).astype(np.uint8)
    print("gerçek H =\n", H / H[2, 2])
    f0, f1 = cikar(cikarici, img0), cikar(cikarici, img1)
    k0 = f0["keypoints"][0].cpu().numpy()
    k1 = f1["keypoints"][0].cpu().numpy()
    print(f"SuperPoint nokta sayısı: {len(k0)}, {len(k1)} (max_num_keypoints = 2048)")
    proj = cv2.perspectiveTransform(k0[None].astype(np.float64), H)[0]
    # "eşleşebilir" nokta: izdüşümü öteki görüntüde 3 piksel içinde bir nokta olan
    dmat = np.linalg.norm(proj[:, None] - k1[None], axis=2)
    eslesebilir = (dmat.min(1) < 3).sum()
    sonuc = {}
    for ad, es in (("NN+karşılıklı", nn_karsilikli(f0, f1)),
                   ("LightGlue", esle(eslestirici, f0, f1)["matches"][0].cpu().numpy())):
        hata = np.linalg.norm(proj[es[:, 0]] - k1[es[:, 1]], axis=1)
        dogru = hata < 3
        sonuc[ad] = (es, dogru)
        print(f"{ad:<14}: {len(es):4d} eşleşme, {dogru.sum():4d} doğru (< 3 px), kesinlik {dogru.mean():.3f}, "
              f"geri çağırma {dogru.sum() / eslesebilir:.3f} (eşleşebilir {eslesebilir})")
    p_nn = sonuc["NN+karşılıklı"][1].mean()
    p_lg = sonuc["LightGlue"][1].mean()
    print(f"LightGlue kesinliği > NN+karşılıklı ve >= 0.90: {gecti(p_lg > p_nn and p_lg >= 0.90)}")
    # RANSAC'sız DLT ile homografi: köşe hatası
    for ad in ("NN+karşılıklı", "LightGlue"):
        es, _ = sonuc[ad]
        Hd, _ = cv2.findHomography(k0[es[:, 0]], k1[es[:, 1]], 0)
        Hr, _ = cv2.findHomography(k0[es[:, 0]], k1[es[:, 1]], cv2.USAC_MAGSAC, 3.0)
        kose = np.float64([[[0, 0], [w, 0], [w, h], [0, h]]])
        g = cv2.perspectiveTransform(kose, H)[0]
        ed = np.linalg.norm(cv2.perspectiveTransform(kose, Hd)[0] - g, axis=1).mean()
        er = np.linalg.norm(cv2.perspectiveTransform(kose, Hr)[0] - g, axis=1).mean()
        print(f"{ad:<14}: ortalama köşe hatası, DLT (RANSAC'sız) {ed:9.2f} px | MAGSAC {er:6.2f} px")
    ciz_eslesme(img0, img1, k0, k1, sonuc)
    return img0, img1


def ciz_eslesme(img0, img1, k0, k1, sonuc):
    fig, eks = plt.subplots(2, 1, figsize=(10, 7.6))
    h, w = img0.shape[:2]
    birlesik = np.concatenate([img0, img1], 1)[:, :, ::-1]
    for ax, ad in zip(eks, ("NN+karşılıklı", "LightGlue")):
        es, dogru = sonuc[ad]
        ax.imshow(birlesik)
        for (i, j), d in zip(es, dogru):
            ax.plot([k0[i, 0], k1[j, 0] + w], [k0[i, 1], k1[j, 1]],
                    color="#2e9d4f" if d else "#d13b2f", lw=0.5, alpha=0.8 if not d else 0.5)
        ax.set_title(f"SuperPoint + {ad}: {len(es)} eşleşme, {dogru.sum()} doğru, "
                     f"{len(es) - dogru.sum()} yanlış (kesinlik {dogru.mean():.3f})", fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(CIKTI / "0027_eslesmeler.png", dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 8. Poz hattı: TUM fr1_xyz
# ---------------------------------------------------------------------------
K_TUM = np.array([[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1]])
D_TUM = np.array([0.2624, -0.9531, -0.0054, 0.0026, 1.1633])


def tum_kareleri():
    rgb = [s.split() for s in (TUM / "rgb.txt").read_text().splitlines() if not s.startswith("#")]
    gt = np.array([[float(x) for x in s.split()] for s in (TUM / "groundtruth.txt").read_text().splitlines()
                   if not s.startswith("#")])
    return rgb, gt


def quat_R(qx, qy, qz, qw):
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])


def poz_gt(gt, ts):
    s = gt[np.argmin(np.abs(gt[:, 0] - ts))]
    return quat_R(*s[4:8]), s[1:4], abs(s[0] - ts)


def aci(R):
    return math.degrees(math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def bolum_8(cikarici, eslestirici):
    print("\n=== 8. Poz hattı: TUM fr1_xyz, kare 0 ve kare 30 ===")
    rgb, gt = tum_kareleri()
    i0, i1 = 0, 30
    img0 = cv2.imread(str(TUM / rgb[i0][1]))
    img1 = cv2.imread(str(TUM / rgb[i1][1]))
    R1, t1, d1 = poz_gt(gt, float(rgb[i0][0]))
    R2, t2, d2 = poz_gt(gt, float(rgb[i1][0]))
    R_gt = R2.T @ R1                        # kamera 1 -> kamera 2
    t_gt = R2.T @ (t1 - t2)
    print(f"zaman farkı (kare - yer gerçeği): {d1 * 1e3:.1f} ms, {d2 * 1e3:.1f} ms")
    print(f"yer gerçeği: dönme açısı {aci(R_gt):.3f}°, öteleme {np.linalg.norm(t_gt) * 100:.2f} cm")
    f0, f1 = cikar(cikarici, img0), cikar(cikarici, img1)
    k0 = f0["keypoints"][0].cpu().numpy().astype(np.float64)
    k1 = f1["keypoints"][0].cpu().numpy().astype(np.float64)
    u0 = cv2.undistortPoints(k0[:, None], K_TUM, D_TUM, P=K_TUM)[:, 0]
    u1 = cv2.undistortPoints(k1[:, None], K_TUM, D_TUM, P=K_TUM)[:, 0]
    cv2.setRNGSeed(0)
    sonuc = {}
    for ad, es in (("NN+karşılıklı", nn_karsilikli(f0, f1)),
                   ("LightGlue", esle(eslestirici, f0, f1)["matches"][0].cpu().numpy())):
        p0, p1 = u0[es[:, 0]], u1[es[:, 1]]
        E, maske = cv2.findEssentialMat(p0, p1, K_TUM, cv2.RANSAC, 0.999, 1.0)
        _, R, t, maske2 = cv2.recoverPose(E, p0, p1, K_TUM, mask=maske.copy())
        e_R = aci(R.T @ R_gt)
        e_t = math.degrees(math.acos(np.clip(float(t.ravel() @ t_gt / np.linalg.norm(t_gt)), -1, 1)))
        sonuc[ad] = max(e_R, e_t)
        print(f"{ad:<14}: {len(es):4d} eşleşme, RANSAC iç {int(maske.sum()):4d} ({maske.mean():.3f}), "
              f"dönme hatası {e_R:.3f}°, öteleme yönü hatası {e_t:.2f}°, poz hatası (büyüğü) {max(e_R, e_t):.2f}°")
    print(f"LightGlue poz hatası < 5° (LG §5.2'deki en sıkı AUC eşiği): {gecti(sonuc['LightGlue'] < 5)}")
    return img0, img1


# ---------------------------------------------------------------------------
# 9. ms ölçümü
# ---------------------------------------------------------------------------
def bolum_9(cikarici_2048):
    print("\n=== 9. ms ölçümü (yalnız eşleyici; ısınma 10, tekrar 50, medyan) ===")
    rgb, _ = tum_kareleri()
    kolay = (cv2.imread(str(TUM / rgb[0][1])), cv2.imread(str(TUM / rgb[1][1])))
    zor = (cv2.imread(str(OPENCV / "graf1.png")), cv2.imread(str(OPENCV / "graf3.png")))
    ayarlar = [("derinlik kapalı, genişlik kapalı", -1, -1),
               ("derinlik açık (0.95), genişlik kapalı", 0.95, -1),
               ("derinlik açık, genişlik açık (0.99)", 0.95, 0.99)]
    tablo = {}
    for cift_ad, (a0, a1) in (("kolay: TUM kare 0-1", kolay), ("zor: graf1-graf3", zor)):
        f0, f1 = cikar(cikarici_2048, a0), cikar(cikarici_2048, a1)
        n0, n1 = f0["keypoints"].shape[1], f1["keypoints"].shape[1]
        print(f"-- {cift_ad}: {n0} ve {n1} nokta")
        for ad, dc, wc in ayarlar:
            es = LightGlue(features="superpoint", depth_confidence=dc, width_confidence=wc).eval().to(CIHAZ)
            out = esle(es, f0, f1)
            ms = olc(lambda: esle(es, f0, f1))
            pr = out["prune0"][0]
            budanan = (pr < pr.max()).float().mean().item() if wc > 0 else 0.0
            tablo[(cift_ad, ad)] = (ms, out["stop"], len(out["matches"][0]))
            print(f"   {ad:<40}: {ms:7.2f} ms, durduğu katman {out['stop']}, eşleşme {len(out['matches'][0])}, "
                  f"A'da budanan nokta oranı {budanan:.3f}")
    for cift_ad in ("kolay: TUM kare 0-1", "zor: graf1-graf3"):
        kapali = tablo[(cift_ad, ayarlar[0][0])][0]
        acik = tablo[(cift_ad, ayarlar[1][0])][0]
        print(f"{cift_ad}: derinlik açıkken hızlanma {kapali / acik:.2f}x")
    k_kapali = tablo[("kolay: TUM kare 0-1", ayarlar[0][0])][0]
    k_acik = tablo[("kolay: TUM kare 0-1", ayarlar[1][0])][0]
    print(f"kolay çiftte uyarlamalı derinlik daha hızlı (oran > 1.2): {gecti(k_kapali / k_acik > 1.2)}")

    print("-- depth_confidence taraması (zor çift, genişlik kapalı)")
    f0, f1 = cikar(cikarici_2048, zor[0]), cikar(cikarici_2048, zor[1])
    for dc in (0.8, 0.9, 0.95, 0.99, -1):
        es = LightGlue(features="superpoint", depth_confidence=dc, width_confidence=-1).eval().to(CIHAZ)
        out = esle(es, f0, f1)
        ms = olc(lambda: esle(es, f0, f1))
        print(f"   depth_confidence = {dc:>5}: {ms:6.2f} ms, katman {out['stop']}, eşleşme {len(out['matches'][0])}")

    print("-- nokta sayısı taraması (zor çift; SuperPoint max_num_keypoints)")
    nokta_sonuc = []
    for nk in (512, 1024, 2048, 4096):
        cik = SuperPoint(max_num_keypoints=nk).eval().to(CIHAZ)
        f0, f1 = cikar(cik, zor[0]), cikar(cik, zor[1])
        satir = [nk, f0["keypoints"].shape[1]]
        for dc, wc in ((-1, -1), (0.95, 0.99)):
            es = LightGlue(features="superpoint", depth_confidence=dc, width_confidence=wc).eval().to(CIHAZ)
            out = esle(es, f0, f1)
            ms = olc(lambda: esle(es, f0, f1), isinma=5, tekrar=30)
            satir += [ms, len(out["matches"][0])]
        sp_ms = olc(lambda: cikar(cik, zor[0]), isinma=5, tekrar=30)
        satir.append(sp_ms)
        nokta_sonuc.append(satir)
        print(f"   max {nk:4d} (gerçek {satir[1]:4d}): tam {satir[2]:6.2f} ms / {satir[3]} eşleşme | "
              f"uyarlamalı {satir[4]:6.2f} ms / {satir[5]} eşleşme | SuperPoint çıkarma {sp_ms:5.2f} ms")

    print("-- CPU (aynı ortam, torch.set_num_threads varsayılan), 1024 nokta, zor çift, tekrar 10")
    cik_cpu = SuperPoint(max_num_keypoints=1024).eval()
    with torch.inference_mode():
        g0 = numpy_image_to_torch(cv2.cvtColor(zor[0], cv2.COLOR_BGR2RGB))
        g1 = numpy_image_to_torch(cv2.cvtColor(zor[1], cv2.COLOR_BGR2RGB))
        f0 = cik_cpu.extract(g0, resize=None)
        f1 = cik_cpu.extract(g1, resize=None)
    cpu_sonuc = []
    for ad, dc, wc in ((ayarlar[0][0], -1, -1), (ayarlar[1][0], 0.95, -1)):
        es = LightGlue(features="superpoint", depth_confidence=dc, width_confidence=wc).eval()
        out = esle(es, f0, f1)
        ms = olc(lambda: esle(es, f0, f1), isinma=2, tekrar=10, cuda=False)
        cpu_sonuc.append(ms)
        print(f"   {ad:<40}: {ms:7.1f} ms, katman {out['stop']}")
    with torch.inference_mode():
        sp_cpu = olc(lambda: cik_cpu.extract(g0, resize=None), isinma=2, tekrar=10, cuda=False)
    print(f"   SuperPoint çıkarma (CPU): {sp_cpu:.1f} ms")
    ciz_sure(tablo, ayarlar, nokta_sonuc)


def ciz_sure(tablo, ayarlar, nokta_sonuc):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ciftler = ("kolay: TUM kare 0-1", "zor: graf1-graf3")
    renk = ["#888888", "#2f6db5", "#2e9d4f"]
    x = np.arange(len(ciftler))
    for k, (ad, _, _) in enumerate(ayarlar):
        ms = [tablo[(c, ad)][0] for c in ciftler]
        st = [tablo[(c, ad)][1] for c in ciftler]
        cubuk = a1.bar(x + (k - 1) * 0.27, ms, 0.27, color=renk[k], label=ad)
        for r, s in zip(cubuk, st):
            a1.text(r.get_x() + r.get_width() / 2, r.get_height(), f"{s}", ha="center", va="bottom", fontsize=8)
    a1.set_xticks(x, ciftler)
    a1.set_ylabel("eşleyici süresi (ms, medyan)")
    a1.set_title("Uyarlamalı derinlik ve genişlik (çubuk üstü: durduğu katman)", fontsize=9)
    a1.set_ylim(0, max(v[0] for v in tablo.values()) * 1.45)   # açıklamaya yer aç
    a1.legend(fontsize=7, loc="upper left")
    ns = np.array([r[1] for r in nokta_sonuc])
    a2.plot(ns, [r[2] for r in nokta_sonuc], "o-", color=renk[0], label="tam (9 katman)")
    a2.plot(ns, [r[4] for r in nokta_sonuc], "o-", color=renk[2], label="uyarlamalı (0.95 / 0.99)")
    a2.plot(ns, [r[6] for r in nokta_sonuc], "s--", color="#b5832f", label="SuperPoint çıkarma (1 görüntü)")
    a2.set_xscale("log", base=2)
    a2.set_xlabel("görüntü başına nokta (graf1)")
    a2.set_ylabel("ms (medyan)")
    a2.set_title("Nokta sayısına göre süre (GPU)", fontsize=9)
    a2.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(CIKTI / "0027_sure.png", dpi=110)
    plt.close(fig)


def ciz_sinkhorn(gecmis_el, hr):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    h_el = [h for h, _ in gecmis_el]
    a1.semilogy(np.arange(1, len(h_el) + 1), np.maximum(h_el, 1e-17), "o-", ms=3, label="elle örnek (3 x 2)")
    a1.semilogy(np.arange(1, len(hr) + 1), np.maximum(hr, 1e-17), "-", label="rastgele (512 x 400)")
    a1.set_xlabel("yineleme T")
    a1.set_ylabel("satır kenarı hatası max |P 1 - a|")
    a1.set_title("Sinkhorn yakınsaması", fontsize=9)
    a1.legend(fontsize=8)
    D = np.array([d for _, d in gecmis_el])
    a2.plot(np.arange(1, len(D) + 1)[:15], D[:15], "o-", ms=3)
    a2.set_xlabel("yineleme T")
    a2.set_ylabel("ikili amaç D(f, g)")
    a2.set_title("İkili amaç her yinelemede artar (elle örnek)", fontsize=9)
    fig.tight_layout()
    fig.savefig(CIKTI / "0027_sinkhorn.png", dpi=110)
    plt.close(fig)


def main():
    dosya_var_mi()
    print(f"torch {torch.__version__}, cihaz {CIHAZ}"
          + (f" ({torch.cuda.get_device_name(0)})" if CIHAZ == "cuda" else "")
          + f", OpenCV {cv2.__version__}, NumPy {np.__version__}")
    S, z, gecmis, hr = bolum_1_2()
    bolum_3(S)
    ciz_sinkhorn(gecmis, hr)
    bolum_4()
    cikarici = SuperPoint(max_num_keypoints=2048).eval().to(CIHAZ)
    eslestirici = LightGlue(features="superpoint").eval().to(CIHAZ)
    bolum_5(eslestirici)
    bolum_6(eslestirici)
    bolum_7(cikarici, eslestirici)
    bolum_8(cikarici, eslestirici)
    bolum_9(cikarici)
    if CIHAZ == "cuda":
        print(f"\nGPU tepe bellek: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")


if __name__ == "__main__":
    t0 = time.perf_counter()
    main()
    print(f"toplam süre: {time.perf_counter() - t0:.1f} s")
