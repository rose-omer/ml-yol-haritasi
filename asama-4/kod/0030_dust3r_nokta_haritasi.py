"""Ders 0030 — DUSt3R: kalibrasyonsuz nokta haritası.

Bölümler:
  1. Elle örnek: ölçek normalleştirmesi, regresyon kaybı, güven kaybı, odak (Weiszfeld), Procrustes
  2. Procrustes (benzerlik hizalaması) sentetik veride: gürültüsüz, gürültülü, ağırlıklı, yansıma; roma ile
  3. Güven ağırlıklı kayıp: en iyi güven C* = max(1, alpha / l) sayısal doğrulama
  4. Nokta haritasından odak: sentetik nokta haritası; kendi Weiszfeld'imiz ve resmî işlev
  5. Resmî DUSt3R: TUM fr1_xyz kare 0 ve 30; nokta haritası, güven, odak, derinlik, göreli poz
     (Procrustes ve PnP)
  6. Ders 16 hattı: SIFT + oran testi + findEssentialMat + recoverPose; DUSt3R ile açı farkı
  7. Küresel hizalama: kare sayısıyla çift sayısı, çıkarım ve hizalama süresi; 8 karede yörünge

Bu derste kamera karesi yerine TUM RGB-D fr1_xyz kareleri kullanılır.
GPU betiği: araclar/gpu_calistir.py ile çalıştırılır. Süreler bu makineye özgüdür.
"""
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
from scipy.optimize import minimize_scalar

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)  # Türkçe harf, satır satır yaz

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri"
TUM = VERI / "tum" / "rgbd_dataset_freiburg1_xyz"
TUM_ADRES = "https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download (fr1/xyz)"
DEPO = VERI / "repolar" / "mast3r" / "dust3r"        # resmî DUSt3R deposu (mast3r alt modülü)
MODEL_ADI = "naver/DUSt3R_ViTLarge_BaseDecoder_512_dpt"

np.set_printoptions(precision=6, suppress=True, linewidth=110)
torch.manual_seed(0)
cv2.setRNGSeed(0)
RNG = np.random.default_rng(0)
CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"

# TUM fr1 iç parametreleri ve bozulma katsayıları (640 x 480)
K_TUM = np.array([[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1]])
D_TUM = np.array([0.2624, -0.9531, -0.0054, 0.0026, 1.1633])


def gecti(kosul):
    return "GEÇTİ" if kosul else "KALDI"


def baslik(metin):
    print(f"\n=== {metin} ===")


# ---------------------------------------------------------------------------
# Ortak işlevler
# ---------------------------------------------------------------------------
def procrustes(A, B, w=None, olcek=True):
    """min_{s,R,t} sum_i w_i ||s R a_i + t - b_i||^2 (kapalı biçim, SVD).

    A, B: (n, 3) karşılıklı noktalar. w: (n,) negatif olmayan ağırlık.
    Döner: s (ölçek), R (3x3, det = +1), t (3,).
    """
    w = np.ones(len(A)) if w is None else np.asarray(w, float)
    mu_a = w @ A / w.sum()                          # ağırlıklı ağırlık merkezleri
    mu_b = w @ B / w.sum()
    Ac, Bc = A - mu_a, B - mu_b
    H = (Bc * w[:, None]).T @ Ac                    # sum_i w_i b~_i a~_i^T
    U, S, Vt = np.linalg.svd(H)
    d = 1.0 if np.linalg.det(U @ Vt) > 0 else -1.0  # yansıma düzeltmesi
    D = np.diag([1.0, 1.0, d])
    R = U @ D @ Vt
    s = float((S * np.diag(D)).sum() / (w @ (Ac ** 2).sum(1))) if olcek else 1.0
    t = mu_b - s * R @ mu_a
    return s, R, t


def odak_weiszfeld(p, q, w=None, yineleme=10):
    """f* = argmin_f sum_i w_i ||p_i - f q_i||. p: merkezlenmiş piksel (n,2), q = (x/z, y/z) (n,2).

    Önce L2 kapalı biçim; sonra yeniden ağırlıklı en küçük kareler (Weiszfeld).
    """
    w = np.ones(len(p)) if w is None else np.asarray(w, float)
    pq = (p * q).sum(1)
    qq = (q * q).sum(1)
    f = (w @ pq) / (w @ qq)
    gecmis = [f]
    for _ in range(yineleme):
        r = np.linalg.norm(p - f * q, axis=1)
        a = w / np.maximum(r, 1e-8)
        f = (a @ pq) / (a @ qq)
        gecmis.append(f)
    return f, gecmis


def aci_R(R):
    """Dönme matrisinin açısı (derece): arccos((tr R - 1) / 2)."""
    return math.degrees(math.acos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def aci_v(a, b):
    a = np.ravel(a) / np.linalg.norm(a)
    b = np.ravel(b) / np.linalg.norm(b)
    return math.degrees(math.acos(np.clip(a @ b, -1, 1)))


def rodrigues(eksen, aci_der):
    n = np.asarray(eksen, float)
    n = n / np.linalg.norm(n)
    th = math.radians(aci_der)
    nx = np.array([[0, -n[2], n[1]], [n[2], 0, -n[0]], [-n[1], n[0], 0]])
    return np.eye(3) + math.sin(th) * nx + (1 - math.cos(th)) * nx @ nx    # SZ (2.34)


# ---------------------------------------------------------------------------
# 1. Elle örnek
# ---------------------------------------------------------------------------
def bolum_1():
    baslik("1. Elle örnek")
    # (a) ölçek normalleştirmesi ve regresyon kaybı, DUST3R (2)-(3)
    gt = np.array([[0, 0, 2], [0, 3, 4], [3, 0, 4], [0, 0, 4]], float)   # ilk iki: görüntü 1, son iki: görüntü 2
    tah = np.array([[0, 0, 4], [0, 6, 8], [6, 0, 8], [0, 0, 10]], float)
    z_gt = np.linalg.norm(gt, axis=1).mean()
    z = np.linalg.norm(tah, axis=1).mean()
    print(f"(a) |X_gt| = {np.linalg.norm(gt, axis=1)}, z_gt = {z_gt:.6f}")
    print(f"    |X|    = {np.linalg.norm(tah, axis=1)}, z    = {z:.6f}")
    l = np.linalg.norm(tah / z - gt / z_gt, axis=1)
    print(f"    X / z  =\n{tah / z}")
    print(f"    l_regr = {l}")
    # (b) güven: C* = max(1, alpha / l), kayıp C l - alpha ln C, DUST3R (4)
    alfa = 0.2
    C = np.maximum(1.0, alfa / l)
    print(f"(b) alpha = {alfa}: C* = {C}")
    print(f"    C* l - alpha ln C* = {C * l - alfa * np.log(C)}")
    print(f"    düz toplam sum l = {l.sum():.6f}; güvenli toplam = {(C * l - alfa * np.log(C)).sum():.6f}")
    # (c) odak: L2 kapalı biçim ve Weiszfeld
    p = np.array([[2, 1], [-2, 2], [4, 0]], float)          # merkezlenmiş piksel (i', j')
    q = np.array([[1, 0.5], [-1, 1], [1, 0]], float)        # (x/z, y/z)
    f, gecmis = odak_weiszfeld(p, q, yineleme=30)
    print(f"(c) L2 kapalı biçim f0 = {gecmis[0]:.6f}")
    r0 = np.linalg.norm(p - gecmis[0] * q, axis=1)
    print(f"    artıklar r = {r0}, ağırlık 1/r = {1 / r0}")
    print(f"    Weiszfeld: f1 = {gecmis[1]:.6f}, f2 = {gecmis[2]:.6f}, f3 = {gecmis[3]:.6f}, f30 = {gecmis[30]:.6f}")
    for fk in (gecmis[0], gecmis[1], gecmis[3], gecmis[30]):
        print(f"    amaç sum ||p - f q|| (f = {fk:.6f}) = {np.linalg.norm(p - fk * q, axis=1).sum():.6f}")
    # (d) Procrustes: z çevresinde 90 derece, ölçek 2, öteleme (1, 0, 0)
    A = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, -1, -1]], float)
    Rz = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)
    B = 2 * A @ Rz.T + np.array([1, 0, 0])
    print(f"(d) B =\n{B}")
    H = (B - B.mean(0)).T @ (A - A.mean(0))
    print(f"    H = sum b~ a~^T =\n{H}")
    print(f"    tekil değerler {np.linalg.svd(H)[1]}, sum |a~|^2 = {((A - A.mean(0)) ** 2).sum():.1f}")
    s, R, t = procrustes(A, B)
    print(f"    s = {s:.6f}, t = {t}, R =\n{R}")


# ---------------------------------------------------------------------------
# 2. Procrustes sentetik doğrulama
# ---------------------------------------------------------------------------
def bolum_2():
    import roma
    baslik("2. Procrustes: sentetik doğrulama (n = 500)")
    R_g = rodrigues([0.3, -0.5, 0.8], 37.0)
    s_g, t_g = 0.42, np.array([0.3, -1.2, 2.5])
    A = RNG.normal(0, 1, (500, 3)) * [2, 1, 3] + [0, 0, 5]
    B = s_g * A @ R_g.T + t_g
    s, R, t = procrustes(A, B)
    print(f"gürültüsüz: dönme hatası {aci_R(R.T @ R_g):.2e} der, |s - s_g| = {abs(s - s_g):.2e}, "
          f"|t - t_g| = {np.linalg.norm(t - t_g):.2e}  (eşik 1e-6: "
          f"{gecti(aci_R(R.T @ R_g) < 1e-6 and abs(s - s_g) < 1e-6)})")
    Bn = B + RNG.normal(0, 0.01, B.shape)
    s, R, t = procrustes(A, Bn)
    print(f"gürültü sigma = 0,01: dönme hatası {aci_R(R.T @ R_g):.4f} der, s = {s:.5f} (gerçek {s_g})")
    # aykırı değer: %20 nokta rastgele
    Bo = Bn.copy()
    ay = RNG.random(500) < 0.2
    Bo[ay] = RNG.normal(0, 3, (ay.sum(), 3))
    s_o, R_o, _ = procrustes(A, Bo)
    w = np.where(ay, 0.01, 1.0)                       # güven ağırlığı: aykırıya düşük
    s_w, R_w, _ = procrustes(A, Bo, w)
    print(f"%20 aykırı, ağırlıksız: dönme hatası {aci_R(R_o.T @ R_g):.3f} der, s = {s_o:.4f}")
    print(f"%20 aykırı, ağırlıklı (aykırıya 0,01): dönme hatası {aci_R(R_w.T @ R_g):.3f} der, s = {s_w:.4f}")
    # roma ile karşılaştırma (DUSt3R'ın kendi hizalaması bu işlevi kullanır)
    Rr, tr, sr = roma.rigid_points_registration(torch.tensor(A), torch.tensor(Bo),
                                                weights=torch.tensor(w), compute_scaling=True)
    print(f"roma.rigid_points_registration ile fark: R {np.abs(Rr.numpy() - R_w).max():.2e}, "
          f"s {abs(float(sr) - s_w):.2e}  (eşik 1e-9: {gecti(np.abs(Rr.numpy() - R_w).max() < 1e-9)})")
    # yansıma: düzlemsel ve aynalanmış durumda det düzeltmesi
    A2 = A.copy()
    A2[:, 2] = 5.0                                    # bütün noktalar z = 5 düzleminde
    B2 = A2 @ R_g.T
    Ub, Sb, Vtb = np.linalg.svd((B2 - B2.mean(0)).T @ (A2 - A2.mean(0)))
    print(f"düzlemsel nokta: tekil değerler {Sb}, det(U V^T) = {np.linalg.det(Ub @ Vtb):+.0f}")
    s2, R2, _ = procrustes(A2, B2)
    print(f"  düzeltmeli: det R = {np.linalg.det(R2):+.6f}, dönme hatası {aci_R(R2.T @ R_g):.2e} der")
    Ay = A * [1, 1, -1]                                # ayna görüntüsü: hiçbir dönme tam oturtamaz
    s3, R3, t3 = procrustes(Ay, B)
    Rn = np.linalg.svd((B - B.mean(0)).T @ (Ay - Ay.mean(0)))
    Rn = Rn[0] @ Rn[2]
    print(f"ayna: düzeltmesiz U V^T'nin det'i {np.linalg.det(Rn):+.3f} (yansıma); düzeltmeli det R = "
          f"{np.linalg.det(R3):+.3f}")


# ---------------------------------------------------------------------------
# 3. Güven kaybı
# ---------------------------------------------------------------------------
def bolum_3():
    baslik("3. Güven ağırlıklı kayıp: en iyi C")
    alfa = 0.2
    en_buyuk = 0.0
    for l in (0.01, 0.05, 0.1, 0.2, 0.5, 2.0):
        sonuc = minimize_scalar(lambda c: c * l - alfa * math.log(c), bounds=(1.0, 1e4),
                                method="bounded", options={"xatol": 1e-10})
        kapali = max(1.0, alfa / l)
        etkin = alfa * (1 + math.log(l / alfa)) if l < alfa else l
        en_buyuk = max(en_buyuk, abs(sonuc.x - kapali) / kapali)
        print(f"l = {l:5.2f}: sayısal C = {sonuc.x:9.4f}, kapalı C* = {kapali:9.4f}, "
              f"en küçük kayıp {sonuc.fun:+.6f}, formül {etkin:+.6f}")
    print(f"en büyük göreli fark {en_buyuk:.1e} (eşik 1e-4: {gecti(en_buyuk < 1e-4)})")


# ---------------------------------------------------------------------------
# 4. Odak kestirimi (sentetik)
# ---------------------------------------------------------------------------
def bolum_4():
    from dust3r.post_process import estimate_focal_knowing_depth
    baslik("4. Nokta haritasından odak: sentetik (W = 64, H = 48, f = 50)")
    W, H, f_g = 64, 48, 50.0
    x, y = np.meshgrid(np.arange(W), np.arange(H))
    u, v = x - W / 2, y - H / 2                         # merkezlenmiş piksel (resmî kural: pp = (W/2, H/2))
    D = 3.0 + 0.02 * x + 0.5 * np.sin(y / 7.0)          # düz olmayan derinlik
    X = np.stack([u * D / f_g, v * D / f_g, D], -1)     # X = K^{-1} [u D, v D, D]
    Xn = X * (1 + RNG.normal(0, 0.01, X.shape))         # %1 gürültü
    ay = RNG.random((H, W)) < 0.1
    Xn[ay] *= RNG.uniform(0.5, 1.5, (ay.sum(), 3))      # %10 aykırı
    p = np.stack([u, v], -1).reshape(-1, 2)
    q = (Xn[..., :2] / Xn[..., 2:]).reshape(-1, 2)
    f_l2 = (p * q).sum() / (q * q).sum()
    f_w, _ = odak_weiszfeld(p, q, yineleme=10)
    f_off = float(estimate_focal_knowing_depth(torch.tensor(Xn[None], dtype=torch.float64),
                                               torch.tensor([[W / 2, H / 2]], dtype=torch.float64),
                                               focal_mode="weiszfeld"))
    print(f"L2 kapalı biçim f = {f_l2:.4f}; Weiszfeld (10 yineleme) f = {f_w:.4f}; resmî işlev f = {f_off:.4f}")
    print(f"Weiszfeld göreli hata {abs(f_w - f_g) / f_g:.4f}; resmî işlevle fark {abs(f_w - f_off):.2e} "
          f"(eşik 1e-6: {gecti(abs(f_w - f_off) < 1e-6)})")


# ---------------------------------------------------------------------------
# TUM yardımcıları
# ---------------------------------------------------------------------------
def tum_listesi(ad):
    return [s.split() for s in (TUM / ad).read_text().splitlines() if not s.startswith("#")]


def quat_R(qx, qy, qz, qw):
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])


def poz_gt(gt, ts):
    """En yakın zaman damgalı yer gerçeği: kamera -> dünya (R_wc, c)."""
    s = gt[np.argmin(np.abs(gt[:, 0] - ts))]
    return quat_R(*s[4:8]), s[1:4]


def goreli_gt(gt, ts1, ts2):
    """Kamera 1 çerçevesinden kamera 2 çerçevesine: X2 = R X1 + t."""
    R1, c1 = poz_gt(gt, ts1)
    R2, c2 = poz_gt(gt, ts2)
    return R2.T @ R1, R2.T @ (c1 - c2)


def tum_derinlik(ts, boyut):
    dl = tum_listesi("depth.txt")
    d = min(dl, key=lambda s: abs(float(s[0]) - ts))
    D = cv2.imread(str(TUM / d[1]), cv2.IMREAD_UNCHANGED).astype(np.float64) / 5000.0   # metre
    return cv2.resize(D, boyut, interpolation=cv2.INTER_NEAREST), abs(float(d[0]) - ts)


# ---------------------------------------------------------------------------
# 5. Resmî DUSt3R: iki kare
# ---------------------------------------------------------------------------
def model_yukle():
    from dust3r.model import AsymmetricCroCo3DStereo
    t0 = time.perf_counter()
    model = AsymmetricCroCo3DStereo.from_pretrained(MODEL_ADI).to(CIHAZ).eval()
    print(f"model yüklendi: {MODEL_ADI} ({time.perf_counter() - t0:.1f} s)")
    say = lambda m: sum(p.numel() for p in m.parameters()) / 1e6
    kod = say(model.patch_embed) + say(model.enc_blocks) + say(model.enc_norm)
    coz = say(model.decoder_embed) + say(model.dec_blocks) + say(model.dec_blocks2) + say(model.dec_norm)
    bas = say(model.downstream_head1) + say(model.downstream_head2)
    print(f"parametre (milyon): kodlayıcı {kod:.1f}, iki çözücü {coz:.1f}, iki başlık {bas:.1f}, "
          f"toplam {say(model):.1f}; kodlayıcı blok {len(model.enc_blocks)}, çözücü blok {len(model.dec_blocks)}, "
          f"yama {model.patch_embed.patch_size}")
    print(f"boyut: kodlayıcı {model.enc_norm.normalized_shape[0]} ({model.enc_blocks[0].attn.num_heads} baş), "
          f"çözücü {model.dec_norm.normalized_shape[0]} ({model.dec_blocks[0].attn.num_heads} baş); "
          f"konum kodlaması {model.pos_embed}; başlık {model.head_type}")
    return model


def cikarim(model, yollar, ciftler):
    from dust3r.utils.image import load_images
    from dust3r.inference import inference
    imgs = load_images([str(y) for y in yollar], size=512, verbose=False)
    pairs = [(imgs[i], imgs[j]) for i, j in ciftler]
    return imgs, inference(pairs, model, CIHAZ, batch_size=1, verbose=False)


def bolum_5(model):
    from dust3r.post_process import estimate_focal_knowing_depth
    baslik("5. Resmî DUSt3R: TUM fr1_xyz kare 0 ve kare 30 (512 x 384)")
    rgb = tum_listesi("rgb.txt")
    gt = np.array([[float(x) for x in s] for s in tum_listesi("groundtruth.txt")])
    i0, i1 = 0, 30
    yollar = [TUM / rgb[i0][1], TUM / rgb[i1][1]]
    ts0, ts1 = float(rgb[i0][0]), float(rgb[i1][0])
    _, cikti = cikarim(model, yollar, [(0, 1), (1, 0)])     # simetrik: (I1, I2) ve (I2, I1)
    torch.cuda.synchronize()
    sure = []
    for _ in range(5):                                       # ısınma sonrası çift başına süre
        t0 = time.perf_counter()
        cikarim(model, yollar, [(0, 1)])
        torch.cuda.synchronize()
        sure.append(time.perf_counter() - t0)
    print(f"bir çift çıkarım süresi (5 tekrar, medyan, yükleme dahil): {np.median(sure) * 1e3:.0f} ms")
    p1, p2 = cikti["pred1"], cikti["pred2"]
    X11 = p1["pts3d"][0].numpy().astype(np.float64)          # görüntü 1, kamera 1 çerçevesinde
    X21 = p2["pts3d_in_other_view"][0].numpy().astype(np.float64)   # görüntü 2, kamera 1 çerçevesinde
    X22 = p1["pts3d"][1].numpy().astype(np.float64)          # görüntü 2, kamera 2 çerçevesinde
    X12 = p2["pts3d_in_other_view"][1].numpy().astype(np.float64)   # görüntü 1, kamera 2 çerçevesinde
    C11, C21 = p1["conf"][0].numpy(), p2["conf"][0].numpy()
    C22, C12 = p1["conf"][1].numpy(), p2["conf"][1].numpy()
    H, W = X11.shape[:2]
    print(f"nokta haritası X11 {X11.shape}, güven C11 {C11.shape}; güven en küçük {C11.min():.4f} (> 1 olmalı)")
    print(f"güven C11: medyan {np.median(C11):.2f}, %5 {np.percentile(C11, 5):.2f}, %95 {np.percentile(C11, 95):.2f}; "
          f"C > 3 oranı {np.mean(C11 > 3):.3f}")
    print(f"ölçek: X11 ortalama uzaklık {np.linalg.norm(X11, axis=-1).mean():.4f}, "
          f"X12 ortalama uzaklık {np.linalg.norm(X12, axis=-1).mean():.4f} (iki çağrı ayrı ölçekte)")

    # odak: resmî işlev (Weiszfeld) ve kendi işlevimiz, güven ağırlıklı
    pp = torch.tensor([[W / 2, H / 2]], dtype=torch.float64)
    f1 = float(estimate_focal_knowing_depth(torch.tensor(X11[None]), pp, focal_mode="weiszfeld"))
    f2 = float(estimate_focal_knowing_depth(torch.tensor(X22[None]), pp, focal_mode="weiszfeld"))
    x, y = np.meshgrid(np.arange(W), np.arange(H))
    pmer = np.stack([x - W / 2, y - H / 2], -1).reshape(-1, 2)
    q = (X11[..., :2] / X11[..., 2:]).reshape(-1, 2)
    f1w, _ = odak_weiszfeld(pmer, q, w=C11.ravel(), yineleme=10)
    f_gercek = 0.8 * K_TUM[0, 0]                              # 640 -> 512: ölçek 0,8
    print(f"odak (512 px'te): gerçek fx = 0,8 x 517,3 = {f_gercek:.2f}; f1 = {f1:.2f}, f2 = {f2:.2f}, "
          f"güven ağırlıklı f1 = {f1w:.2f}")
    print(f"odak göreli hata f1 {abs(f1 - f_gercek) / f_gercek:.3f}, f2 {abs(f2 - f_gercek) / f_gercek:.3f} "
          f"(eşik 0,10: {gecti(max(abs(f1 - f_gercek), abs(f2 - f_gercek)) / f_gercek < 0.10)})")
    fov = 2 * math.degrees(math.atan(W / 2 / f1))
    print(f"kestirilen yatay görüş alanı {fov:.1f} der (gerçek {2 * math.degrees(math.atan(256 / f_gercek)):.1f} der)")

    # derinlik haritası: nokta haritasının z bileşeni; TUM derinliğiyle medyan ölçekli karşılaştırma
    D1 = X11[..., 2]
    Dg, dt = tum_derinlik(ts0, (W, H))
    gecerli = Dg > 0
    olc = np.median(Dg[gecerli]) / np.median(D1[gecerli])
    Dh = olc * D1
    absrel = np.mean(np.abs(Dh[gecerli] - Dg[gecerli]) / Dg[gecerli])
    delta = np.mean(np.maximum(Dh[gecerli] / Dg[gecerli], Dg[gecerli] / Dh[gecerli]) < 1.25)
    print(f"derinlik: TUM derinlik karesi zaman farkı {dt * 1e3:.1f} ms; geçerli piksel oranı {gecerli.mean():.3f}; "
          f"medyan ölçek {olc:.4f}")
    print(f"AbsRel {absrel:.4f}, delta<1,25 {delta:.4f}  (makale TUM tek görüntü: 0,1417 / 0,7989; "
          f"eşik AbsRel < 0,1417: {gecti(absrel < 0.1417)})")
    yuksek = gecerli & (C11 > np.median(C11))
    absrel_y = np.mean(np.abs(Dh[yuksek] - Dg[yuksek]) / Dg[yuksek])
    dusuk = gecerli & (C11 <= np.median(C11))
    absrel_d = np.mean(np.abs(Dh[dusuk] - Dg[dusuk]) / Dg[dusuk])
    print(f"AbsRel güven medyanın üstünde {absrel_y:.4f}, altında {absrel_d:.4f}")

    # göreli poz: yer gerçeği
    R_gt, t_gt = goreli_gt(gt, ts0, ts1)
    print(f"yer gerçeği: dönme {aci_R(R_gt):.3f} der, öteleme {np.linalg.norm(t_gt) * 100:.2f} cm")
    # (a) Procrustes: X11 -> X12, ağırlık C11 * C12 (DUST3R §3.3)
    s, R_p, t_p = procrustes(X11.reshape(-1, 3), X12.reshape(-1, 3), (C11 * C12).ravel())
    eR_p, et_p = aci_R(R_p.T @ R_gt), aci_v(t_p, t_gt)
    print(f"(a) Procrustes: s = {s:.4f}, dönme {aci_R(R_p):.3f} der; dönme hatası {eR_p:.3f} der, "
          f"öteleme yönü hatası {et_p:.2f} der")
    # (b) PnP-RANSAC: X21 (kamera 1 çerçevesinde) ile görüntü 2'nin pikselleri, odak f2
    K2 = np.array([[f2, 0, W / 2], [0, f2, H / 2], [0, 0, 1]])
    maske = C21 > 3
    piks = np.stack([x, y], -1).astype(np.float64)
    tamam, rvec, tvec, ic = cv2.solvePnPRansac(X21[maske], piks[maske], K2, None, iterationsCount=100,
                                               reprojectionError=5.0, flags=cv2.SOLVEPNP_SQPNP)
    R_n = cv2.Rodrigues(rvec)[0]
    eR_n, et_n = aci_R(R_n.T @ R_gt), aci_v(tvec, t_gt)
    print(f"(b) PnP-RANSAC: {maske.sum()} nokta (C21 > 3), iç değer {len(ic)} ({len(ic) / maske.sum():.3f}); "
          f"dönme hatası {eR_n:.3f} der, öteleme yönü hatası {et_n:.2f} der")
    return dict(R_p=R_p, t_p=t_p, R_n=R_n, t_n=tvec.ravel(), R_gt=R_gt, t_gt=t_gt, yollar=yollar,
                D1=D1 * olc, Dg=Dg, C11=C11, X11=X11, X21=X21, C21=C21)


# ---------------------------------------------------------------------------
# 6. Ders 16 hattı: recoverPose
# ---------------------------------------------------------------------------
def bolum_6(s5):
    baslik("6. Ders 16 hattı: SIFT + oran testi + findEssentialMat + recoverPose (640 x 480, bozulma giderilmiş)")
    g0 = cv2.imread(str(s5["yollar"][0]), cv2.IMREAD_GRAYSCALE)
    g1 = cv2.imread(str(s5["yollar"][1]), cv2.IMREAD_GRAYSCALE)
    sift = cv2.SIFT_create(4000)
    k0, d0 = sift.detectAndCompute(g0, None)
    k1, d1 = sift.detectAndCompute(g1, None)
    es = [m for m, n in cv2.BFMatcher(cv2.NORM_L2).knnMatch(d0, d1, k=2) if m.distance < 0.8 * n.distance]
    a0 = np.float64([k0[m.queryIdx].pt for m in es])
    a1 = np.float64([k1[m.trainIdx].pt for m in es])
    u0 = cv2.undistortPoints(a0[:, None], K_TUM, D_TUM, P=K_TUM)[:, 0]
    u1 = cv2.undistortPoints(a1[:, None], K_TUM, D_TUM, P=K_TUM)[:, 0]
    E, mk = cv2.findEssentialMat(u0, u1, K_TUM, cv2.RANSAC, 0.999, 1.0)
    n, R_e, t_e, _ = cv2.recoverPose(E, u0, u1, K_TUM, mask=mk.copy())
    R_gt, t_gt = s5["R_gt"], s5["t_gt"]
    eR_e, et_e = aci_R(R_e.T @ R_gt), aci_v(t_e, t_gt)
    print(f"SIFT {len(k0)}/{len(k1)} nokta, oran testinden {len(es)} eşleşme, RANSAC iç {int(mk.sum())}, "
          f"kiralite {n}")
    print(f"recoverPose: dönme hatası {eR_e:.3f} der, öteleme yönü hatası {et_e:.2f} der")
    print("açı farkı (DUSt3R - recoverPose):")
    for ad, R, t in (("Procrustes", s5["R_p"], s5["t_p"]), ("PnP", s5["R_n"], s5["t_n"])):
        fR, ft = aci_R(R.T @ R_e), aci_v(t, t_e)
        print(f"  {ad:<10}: dönme farkı {fR:.3f} der, öteleme yönü farkı {ft:.2f} der")
    eR_n, et_n = aci_R(s5["R_n"].T @ R_gt), aci_v(s5["t_n"], t_gt)
    print(f"DUSt3R+PnP poz hatası (büyüğü) {max(eR_n, et_n):.2f} der; recoverPose {max(eR_e, et_e):.2f} der "
          f"(eşik 15 der, DUST3R §4.2 RRA/RTA@15: {gecti(max(eR_n, et_n) < 15)})")


# ---------------------------------------------------------------------------
# 7. Küresel hizalama
# ---------------------------------------------------------------------------
def bolum_7(model):
    from dust3r.image_pairs import make_pairs
    from dust3r.utils.image import load_images
    from dust3r.inference import inference
    from dust3r.cloud_opt import global_aligner, GlobalAlignerMode
    baslik("7. Küresel hizalama: tam çizge, kare 0, 10, ..., 70")
    rgb = tum_listesi("rgb.txt")
    gt = np.array([[float(x) for x in s] for s in tum_listesi("groundtruth.txt")])
    secim = list(range(0, 80, 10))
    yollar = [str(TUM / rgb[i][1]) for i in secim]
    imgs_hepsi = load_images(yollar, size=512, verbose=False)
    satir = []
    son = None
    for N in (2, 4, 8):
        imgs = imgs_hepsi[:N]
        for k, im in enumerate(imgs):
            im["idx"] = k
        pairs = make_pairs(imgs, scene_graph="complete", prefilter=None, symmetrize=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        cikti = inference(pairs, model, CIHAZ, batch_size=1, verbose=False)
        torch.cuda.synchronize()
        t_inf = time.perf_counter() - t0
        torch.manual_seed(0)
        t0 = time.perf_counter()
        mod = GlobalAlignerMode.PairViewer if N == 2 else GlobalAlignerMode.PointCloudOptimizer
        sahne = global_aligner(cikti, device=CIHAZ, mode=mod, verbose=False)
        kayip = float("nan")
        if N > 2:
            kayip = float(sahne.compute_global_alignment(init="mst", niter=300, schedule="cosine", lr=0.01))
        torch.cuda.synchronize()
        t_ga = time.perf_counter() - t0
        satir.append((N, len(pairs), t_inf, t_ga))
        print(f"N = {N}: çift (simetrik) {len(pairs):3d}, çıkarım {t_inf:6.2f} s, hizalama {t_ga:6.2f} s, "
              f"son kayıp {kayip:.5f}")
        son = (sahne, secim[:N])
    sahne, sec = son
    poz = sahne.get_im_poses().detach().cpu().numpy()        # kamera -> dünya, 4x4
    odak = sahne.get_focals().detach().cpu().numpy().ravel()
    print(f"hizalama odakları (512 px): {np.round(odak, 1)}; gerçek {0.8 * K_TUM[0, 0]:.1f}")
    c_tah = poz[:, :3, 3]
    c_gt = np.array([poz_gt(gt, float(rgb[i][0]))[1] for i in sec])
    s, R, t = procrustes(c_tah, c_gt)                           # Sim(3): tahmini yer gerçeğine oturt
    c_hiz = s * c_tah @ R.T + t
    ate = np.sqrt(np.mean(np.sum((c_hiz - c_gt) ** 2, 1)))
    yol = np.sum(np.linalg.norm(np.diff(c_gt, axis=0), axis=1))
    print(f"yer gerçeği yol uzunluğu {yol * 100:.1f} cm; Sim(3) hizalama sonrası ATE (RMSE) {ate * 100:.2f} cm "
          f"(eşik yol uzunluğunun %10'u: {gecti(ate < 0.1 * yol)})")
    eR = []
    for k in range(1, len(sec)):
        Rg, _ = goreli_gt(gt, float(rgb[sec[0]][0]), float(rgb[sec[k]][0]))
        Rt = np.linalg.inv(poz[k])[:3, :3] @ poz[0][:3, :3]
        eR.append(aci_R(Rt.T @ Rg))
    print(f"kare 0'a göre dönme hatası (der): {np.round(eR, 2)}")
    return satir, c_hiz, c_gt


# ---------------------------------------------------------------------------
# Şekiller
# ---------------------------------------------------------------------------
def sekil_nokta_haritasi(s5):
    sek, eks = plt.subplots(2, 3, figsize=(13, 7))
    for k in range(2):
        img = cv2.cvtColor(cv2.imread(str(s5["yollar"][k])), cv2.COLOR_BGR2RGB)
        eks[0, k].imshow(img)
        eks[0, k].set_title(f"TUM fr1_xyz kare {0 if k == 0 else 30}")
    Dg, D1 = s5["Dg"], s5["D1"]
    vmax = np.percentile(Dg[Dg > 0], 98)
    eks[1, 0].imshow(D1, cmap="viridis", vmin=0.4, vmax=vmax)
    eks[1, 0].set_title("DUSt3R derinlik: X11 z (medyan ölçekli, m)")
    im = eks[1, 1].imshow(np.where(Dg > 0, Dg, np.nan), cmap="viridis", vmin=0.4, vmax=vmax)
    eks[1, 1].set_title("TUM derinlik (m); beyaz: ölçüm yok")
    sek.colorbar(im, ax=eks[1, :2], fraction=0.025)
    im = eks[0, 2].imshow(np.log(s5["C11"]), cmap="magma")
    eks[0, 2].set_title("güven ln C11")
    sek.colorbar(im, ax=eks[0, 2], fraction=0.046)
    X, C = s5["X11"].reshape(-1, 3), s5["C11"].ravel()
    X2, C2 = s5["X21"].reshape(-1, 3), s5["C21"].ravel()
    m1, m2 = C > 3, C2 > 3
    eks[1, 2].scatter(X[m1, 0][::7], X[m1, 2][::7], s=0.3, c="C0", label="X11 (görüntü 1)")
    eks[1, 2].scatter(X2[m2, 0][::7], X2[m2, 2][::7], s=0.3, c="C1", label="X21 (görüntü 2)")
    eks[1, 2].set_xlabel("x (kamera 1)")
    eks[1, 2].set_ylabel("z (kamera 1, ileri)")
    eks[1, 2].set_title("kuşbakışı: iki nokta haritası, C > 3")
    eks[1, 2].legend(markerscale=15, fontsize=8)
    for e in list(eks[0, :2]) + list(eks[1, :2]) + [eks[0, 2]]:
        e.axis("off")
    sek.savefig(CIKTI / "0030_nokta_haritasi.png", dpi=100, bbox_inches="tight")
    plt.close(sek)


def sekil_kuresel(satir, c_hiz, c_gt):
    sek, eks = plt.subplots(1, 2, figsize=(11, 4.2))
    N = [r[0] for r in satir]
    eks[0].plot(N, [r[2] for r in satir], "o-", label="çıkarım (bütün çiftler)")
    eks[0].plot(N, [r[3] for r in satir], "s-", label="küresel hizalama (300 adım)")
    for r in satir:
        eks[0].annotate(f"{r[1]} çift", (r[0], r[2]), textcoords="offset points", xytext=(4, 6), fontsize=8)
    eks[0].set_xlabel("kare sayısı N")
    eks[0].set_ylabel("süre (s)")
    eks[0].set_title("Tam çizge: çift sayısı N(N-1)")
    eks[0].legend(fontsize=8)
    eks[0].grid(True, alpha=0.3)
    eks[1].plot(c_gt[:, 0] * 100, c_gt[:, 1] * 100, "k-o", ms=4, label="yer gerçeği")
    eks[1].plot(c_hiz[:, 0] * 100, c_hiz[:, 1] * 100, "C1--s", ms=4, label="DUSt3R + hizalama (Sim(3))")
    eks[1].set_xlabel("x (cm, dünya)")
    eks[1].set_ylabel("y (cm, dünya)")
    eks[1].set_title("8 karelik yörünge")
    eks[1].axis("equal")
    eks[1].legend(fontsize=8)
    eks[1].grid(True, alpha=0.3)
    sek.tight_layout()
    sek.savefig(CIKTI / "0030_kuresel_hizalama.png", dpi=110)
    plt.close(sek)


def main():
    if not (TUM / "rgb.txt").exists():
        print(f"Eksik: {TUM}  ->  {TUM_ADRES}")
        return
    if not (DEPO / "dust3r").exists():
        print(f"Eksik: {DEPO}  ->  https://github.com/naver/mast3r (git clone --recursive)")
        return
    sys.path.insert(0, str(DEPO))
    print(f"torch {torch.__version__}, cihaz {CIHAZ} ({torch.cuda.get_device_name(0) if CIHAZ == 'cuda' else '-'}), "
          f"OpenCV {cv2.__version__}, NumPy {np.__version__}")
    bolum_1()
    bolum_2()
    bolum_3()
    bolum_4()
    model = model_yukle()
    s5 = bolum_5(model)
    bolum_6(s5)
    sekil_nokta_haritasi(s5)
    satir, c_hiz, c_gt = bolum_7(model)
    sekil_kuresel(satir, c_hiz, c_gt)
    if CIHAZ == "cuda":
        print(f"\nGPU tepe bellek: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")


if __name__ == "__main__":
    t0 = time.perf_counter()
    main()
    print(f"toplam süre: {time.perf_counter() - t0:.1f} s")
