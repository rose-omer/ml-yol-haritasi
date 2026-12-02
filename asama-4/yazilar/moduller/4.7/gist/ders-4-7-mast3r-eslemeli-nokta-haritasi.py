"""Ders 0031 — MASt3R: eşlemeli nokta haritası ve SfM'e yerleşim.

Bölümler:
  1. Elle örnek (CPU, model yok): InfoNCE (MAST3R (10)-(11)) ve resmî InfoNCE sınıfı;
     1B hızlı karşılıklı eşleme (FRM) ve resmî fast_reciprocal_NNs; maliyet ve pencere sayısı
  2. Model: resmî depo, naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric
  3. İki TUM karesi: tanımlayıcı eşleme ve 3B nokta eşlemesi; derinlik + yer gerçeği pozuyla
     eşleşme hatası; FRM özellikleri (alt küme, |M_k| <= k, aktif nokta sayısı); metrik ölçek
  4. Ders 0028 değerlendirme kümesi (53 çift): MMA@1/3/5 ve MAGSAC sonrası köşe hatası;
     MASt3R (tanımlayıcı), MASt3R (3B nokta), SuperPoint + LightGlue
  5. Kaba-ince eşleme: graf1-graf3 tam çözünürlükte (800x640), kaba ve kaba-ince
  6. Süre: çift başına ms (ısınma 5, tekrar 20, medyan); MASt3R ve SuperPoint + LightGlue
  7. MASt3R-SfM'in seyrek küresel hizalaması (resmî sparse_global_alignment), 8 TUM karesi;
     yer gerçeğine göre ATE ve Umeyama ölçeği
  8. Şekiller

Bu derste kamera karesi yerine TUM RGB-D fr1_xyz kareleri ve OpenCV örnekleri kullanılır.
GPU betiği: araclar/gpu_calistir.py ile çalıştırılır. Süreler bu makineye özgüdür.
Lisans: MASt3R kodu ve ağırlıkları CC BY-NC-SA 4.0 (ticari olmayan kullanım).
"""
import contextlib
import importlib.util
import io
import platform
import shutil
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import torch

KOD = Path(__file__).resolve().parent
A4 = KOD.parent
CIKTI = KOD / "cikti"
CIKTI.mkdir(exist_ok=True)
REPO = A4 / "veri" / "repolar" / "mast3r"
TUM = A4 / "veri" / "tum" / "rgbd_dataset_freiburg1_xyz"
VERI = A4 / "veri" / "opencv"
ONBELLEK = A4 / ".denetim" / "0031_sfm_onbellek"
MODEL_ADI = "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"
# TUM fr1 iç parametreleri ve bozulması (Ders 0024, 0027 ile aynı); derinlik PNG / 5000 = metre
K_TUM = np.array([[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1]])
D_TUM = np.array([0.2624, -0.9531, -0.0054, 0.0026, 1.1633])
DERINLIK_OLCEK = 5000.0
ESIKLER = (1, 3, 5)
ALT_ORNEK = 8                              # FRM tohum ızgarası adımı (README örneği)
KENAR = 3                                  # README: kenardaki 3 piksellik şeridi at
sys.path.insert(0, str(REPO))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)  # Türkçe harf, satır satır yaz
np.set_printoptions(precision=4, suppress=True)
torch.manual_seed(0)
cv2.setRNGSeed(0)
rng = np.random.default_rng(0)             # tohum sabit
torch.set_float32_matmul_precision("highest")  # float32 çarpımda TF32 yok: iç çarpım sıralaması kesin
CIHAZ = "cuda" if torch.cuda.is_available() else "cpu"


def senk():
    """CUDA çekirdekleri eşzamansızdır: süre ölçümünde ve bellek okumada bitmelerini bekle."""
    if CIHAZ == "cuda":
        torch.cuda.synchronize()

import mast3r.utils.path_to_dust3r  # noqa: E402,F401  (dust3r alt modülünü yola ekler)
from mast3r.fast_nn import fast_reciprocal_NNs, bruteforce_reciprocal_nns  # noqa: E402
from mast3r.losses import InfoNCE  # noqa: E402
from mast3r.utils.coarse_to_fine import _make_overlapping_grid, select_pairs_of_crops  # noqa: E402
from dust3r.inference import loss_of_one_batch  # noqa: E402
from dust3r.utils.device import collate_with_cat  # noqa: E402


def modul_yukle(ad, yol):
    """Adı rakamla başlayan ders betiğini modül olarak yükle (Ders 0028'in işlevleri)."""
    spec = importlib.util.spec_from_file_location(ad, yol)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


e28 = modul_yukle("e0028", KOD / "0028_eslesme_karsilastirma.py")


def baslik(s):
    print()
    print(f"== {s} ==")


# ---------------------------------------------------------------- 1. elle örnek
def infonce_makale(D1, D2, tau):
    """MAST3R (10)-(11). D1[i] ile D2[i] eşleşir (i = 0..n-1). Benzerlik D1 D2^T / tau.
    Dönüş: toplam kayıp ve iki terim (sütun yönü: sum_k s(k,j); satır yönü: sum_k s(i,k))."""
    S = D1 @ D2.T / tau
    log_sutun = np.diag(S) - np.log(np.exp(S).sum(0))      # ln s(i,i) / sum_k s(k,i)
    log_satir = np.diag(S) - np.log(np.exp(S).sum(1))      # ln s(i,i) / sum_k s(i,k)
    return float(-(log_sutun + log_satir).sum()), log_sutun, log_satir


def frm(nn12, nn21, U0, en_cok=10):
    """Hızlı karşılıklı eşleme (MAST3R §3.3, (15)); resmî koddaki gibi U ve V denetimi.
    nn12: I1 dizinlerinden I2'deki en yakın komşu dizinlerine; nn21 tersi.
    Dönüş: (i, j) çiftleri (sıralı, tekil) ve her yinelemedeki aktif tohum sayısı."""
    U = np.array(U0, dtype=np.int64)
    V = np.full_like(U, -1)
    eskiU, eskiV = U.copy(), V.copy()
    aktif = np.ones(len(U), bool)
    sayac = [int(aktif.sum())]
    for t in range(en_cok):
        V[aktif] = nn12(U[aktif])                  # U^t -> V^t
        aktif &= eskiV != V                        # V değişmediyse döngü kapandı
        U[aktif] = nn21(V[aktif])                  # V^t -> U^{t+1}
        aktif &= eskiU != U                        # U değişmediyse döngü kapandı
        sayac.append(int(aktif.sum()))
        if not aktif.any():
            break
        eskiU[:], eskiV[:] = U, V
    yakin = ~aktif
    ciftler = np.unique(np.stack([U[yakin], V[yakin]], 1), axis=0)
    return ciftler, sayac


def tam_karsilikli(nnA, nnB):
    """Bütün karşılıklı en yakın komşular M (MAST3R (13)): j = nnA[i] ve i = nnB[j]."""
    i = np.arange(len(nnA))
    tut = nnB[nnA] == i
    return np.stack([i[tut], nnA[tut]], 1)


def elle_ornek():
    baslik("1a. Elle örnek: InfoNCE (2 eşleşme, d = 2)")
    D1 = np.array([[1.0, 0.0], [0.0, 1.0]])
    D2 = np.array([[0.8, 0.6], [0.6, 0.8]])
    print("D1 D2^T =\n", D1 @ D2.T)
    for tau in (0.1, 1.0):
        L, ls, lr = infonce_makale(D1, D2, tau)
        p = np.exp(ls)
        resmi = InfoNCE(mode="proper", temperature=tau, reduction="none")(
            torch.tensor(D1[None]), torch.tensor(D2[None]))
        print(f"tau = {tau}: doğru eşin softmax payı (sütun) = {p}, (satır) = {np.exp(lr)}")
        print(f"   eşleşme başına kayıp = {-(ls + lr)}, toplam = {L:.6f}; "
              f"resmî InfoNCE(mode='proper') = {resmi.numpy()} -> fark {abs(resmi.sum().item() - L):.1e}")
    S = D1 @ D2.T
    yanlis = np.exp(-0.1 * S)                      # makaledeki (11)'in işaretiyle
    print("işaret denetimi: exp(-tau s) satır payı (tau = 0.1):", yanlis[0] / yanlis[0].sum(),
          "-> yanlış eşi ödüllendirir; resmî kod exp(s / tau) kullanır")
    D1r = rng.normal(size=(5, 24))
    D2r = D1r + 0.5 * rng.normal(size=(5, 24))
    D1r /= np.linalg.norm(D1r, axis=1, keepdims=True)
    D2r /= np.linalg.norm(D2r, axis=1, keepdims=True)
    L5, _, _ = infonce_makale(D1r, D2r, 0.07)
    r5 = InfoNCE(mode="proper", temperature=0.07, reduction="none")(
        torch.tensor(D1r[None]), torch.tensor(D2r[None])).sum().item()
    print(f"rastgele 5 x 24: bizim {L5:.6f}, resmî {r5:.6f}, fark {abs(L5 - r5):.1e} "
          f"(resmî sınıf float32 hesaplar; eşik 1e-5: {'geçti' if abs(L5 - r5) < 1e-5 else 'KALDI'})")

    baslik("1b. Elle örnek: 1B hızlı karşılıklı eşleme (4 + 4 piksel)")
    d1 = np.array([0.0, 0.40, 0.52, 1.0])
    d2 = np.array([0.1, 0.50, 0.90, 0.97])
    uz = np.abs(d1[:, None] - d2[None])
    nnA, nnB = uz.argmin(1), uz.argmin(0)
    print("uzaklık |d1_i - d2_j| =\n", uz)
    print("NN2(a_i) =", nnA, "| NN1(b_j) =", nnB)
    M = tam_karsilikli(nnA, nnB)
    print("tam karşılıklı küme M (a, b):", M.tolist())
    U0 = np.array([1, 3])                      # S = 2 ızgarası: x = S//2 = 1, 1 + S = 3 -> a1, a3
    Mk, sayac = frm(lambda u: nnA[u], lambda v: nnB[v], U0)
    print("tohumlar U0 =", U0.tolist(), "| FRM sonucu M_k:", Mk.tolist(), "| aktif:", sayac)
    # resmî işlev 2B ızgara ister ve tohumu y = S//2 = 1 satırından alır: değerler 1. satırda,
    # 0. satırda kendi aralarında eşleşen uzak değerler (10..40) var; onlar tohum olmaz
    uzak = np.array([10.0, 20.0, 30.0, 40.0])
    P1 = torch.tensor(np.stack([uzak, d1])).reshape(2, 4, 1)
    P2 = torch.tensor(np.stack([uzak, d2])).reshape(2, 4, 1)
    x1, x2 = fast_reciprocal_NNs(P1, P2, subsample_or_initxy1=2, device="cpu")
    print("resmî fast_reciprocal_NNs (S = 2, KD ağacı): a =", x1[:, 0].tolist(), "b =", x2[:, 0].tolist(),
          "satır", x1[:, 1].tolist(), "| aynı mı:",
          sorted(zip(x1[:, 0].tolist(), x2[:, 0].tolist())) == [tuple(c) for c in Mk.tolist()])
    print(f"M_k, M'nin alt kümesi: {set(map(tuple, Mk.tolist())) <= set(map(tuple, M.tolist()))}; "
          f"|M_k| = {len(Mk)} <= k = {len(U0)}")

    baslik("1c. Maliyet ve kaba-ince pencere sayısı")
    W, H, d = 512, 384, 24
    WH = W * H
    k = (W // ALT_ORNEK) * (H // ALT_ORNEK)
    print(f"W x H = {WH}; tam karşılıklı arama {WH}^2 x d = {WH * WH * d:.3e} çarpma-toplama")
    print(f"k = (512/8) x (384/8) = {k}; bir FRM yarım adımı k x WH x d = {k * WH * d:.3e}; "
          f"oran WH / k = {WH / k:.0f}")
    print(f"benzerlik matrisinin tamamı float32: {WH * WH * 4 / 2 ** 30:.0f} GiB")
    for (h, w) in [(1200, 1600), (640, 800)]:
        g = _make_overlapping_grid(h, w, 512, 0.5)
        print(f"{w}x{h} görüntü, 512'lik pencere, %50 örtüşme: pencere boyu "
              f"{g[0, 2] - g[0, 0]}x{g[0, 3] - g[0, 1]}, x başlangıçları {sorted(set(g[:, 0].tolist()))}, "
              f"y başlangıçları {sorted(set(g[:, 1].tolist()))} -> {len(g)} pencere; "
              f"bütün çiftler {len(g) ** 2}")


# ---------------------------------------------------------------- yardımcılar
def gorunum(img, W, H, idx):
    """MASt3R girdisi: RGB [0, 1] -> (x - 0.5) / 0.5 (dust3r ImgNorm). Gri görüntü 3 kanala çoğaltılır.
    Dönüş: görünüm sözlüğü ve özgün koordinata dönüş matrisi (piksel merkezi kuralı)."""
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    h0, w0 = img.shape[:2]
    r = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    t = torch.from_numpy((r - 0.5) / 0.5).permute(2, 0, 1)[None]
    sx, sy = W / w0, H / h0
    S = np.array([[sx, 0, 0.5 * sx - 0.5], [0, sy, 0.5 * sy - 0.5], [0, 0, 1.0]])
    return dict(img=t, true_shape=np.int32([[H, W]]), idx=idx, instance=str(idx)), np.linalg.inv(S)


@torch.inference_mode()
def ag(model, v1, v2):
    """Resmî loss_of_one_batch ile ileri geçiş; çıktılar GPU'da kalır."""
    sonuc = loss_of_one_batch(collate_with_cat([(dict(v1), dict(v2))]), model, None, CIHAZ)
    return sonuc["pred1"], sonuc["pred2"]


def kenar_suz(x1, x2, W1, H1, W2, H2):
    tut = ((x1[:, 0] >= KENAR) & (x1[:, 0] < W1 - KENAR) & (x1[:, 1] >= KENAR) & (x1[:, 1] < H1 - KENAR)
           & (x2[:, 0] >= KENAR) & (x2[:, 0] < W2 - KENAR) & (x2[:, 1] >= KENAR) & (x2[:, 1] < H2 - KENAR))
    return x1[tut], x2[tut]


def esle(p1, p2, kip="desc"):
    """Tanımlayıcı: README'deki çağrı (GPU, iç çarpım, 8192'lik bloklar). 3B nokta: makale §4.1 ve
    resmî extract_correspondences_nonsym gibi CPU'da K-d ağacı. Dönüş: (n, 2) x, y piksel."""
    if kip == "desc":
        A, B = p1["desc"][0], p2["desc"][0]
        x1, x2 = fast_reciprocal_NNs(A, B, subsample_or_initxy1=ALT_ORNEK, device=CIHAZ,
                                     dist="dot", block_size=2 ** 13)
    else:
        A, B = p1["pts3d"][0], p2["pts3d_in_other_view"][0]
        x1, x2 = fast_reciprocal_NNs(A, B, subsample_or_initxy1=ALT_ORNEK, device="cpu", workers=8)
    H1, W1 = A.shape[:2]
    H2, W2 = B.shape[:2]
    return kenar_suz(x1, x2, W1, H1, W2, H2)


def ozgune(T, x):
    """Ağ çözünürlüğündeki pikselleri özgün görüntüye taşı."""
    return e28.aktar(T, x.astype(np.float64))


def tum_listeleri():
    def oku(ad):
        satir = [s.split() for s in (TUM / ad).read_text().splitlines() if not s.startswith("#")]
        return satir
    rgb = [(float(a), b) for a, b in oku("rgb.txt")]
    der = [(float(a), b) for a, b in oku("depth.txt")]
    gt = np.array([[float(x) for x in s] for s in oku("groundtruth.txt")])
    return rgb, der, gt


def quat_R(qx, qy, qz, qw):
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])


def poz_gt(gt, ts):
    """En yakın zaman damgalı yer gerçeği: kameradan dünyaya R, t."""
    s = gt[np.argmin(np.abs(gt[:, 0] - ts))]
    return quat_R(*s[4:8]), s[1:4]


def umeyama(P, Q, olcek=True):
    """Q ~ s R P + t (Ders 0024'teki işlevin aynısı; o betik modül olarak yüklenemez)."""
    n = len(P)
    mp, mq = P.mean(0), Q.mean(0)
    Pc, Qc = P - mp, Q - mq
    sp2 = (Pc ** 2).sum() / n
    U, dd, Vt = np.linalg.svd(Qc.T @ Pc / n)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(dd) @ S) / sp2 if olcek else 1.0
    return s, R, mq - s * R @ mp


def epi_hata(x1, x2, R21, t21):
    """Yer gerçeği pozuna göre Sampson epipolar uzaklığı (px). Bozulma giderilir, normalleştirilmiş
    koordinatta E = [t]x R (Ders 16), sonuç fx ile piksele çevrilir. Epipolar doğru boyunca kayma
    görünmez: bu, gerçek eşleşme hatasının alt sınırıdır."""
    a = cv2.undistortPoints(x1[:, None].astype(np.float64), K_TUM, D_TUM)[:, 0]
    b = cv2.undistortPoints(x2[:, None].astype(np.float64), K_TUM, D_TUM)[:, 0]
    t = t21
    E = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]]) @ R21
    a = np.c_[a, np.ones(len(a))]
    b = np.c_[b, np.ones(len(b))]
    Ea, Etb = a @ E.T, b @ E
    pay = np.sum(b * Ea, 1) ** 2
    payda = Ea[:, 0] ** 2 + Ea[:, 1] ** 2 + Etb[:, 0] ** 2 + Etb[:, 1] ** 2
    return np.sqrt(pay / payda) * K_TUM[0, 0]


def kapsama(x, W=640, H=480, hucre=32):
    """Eşleşmelerin kapladığı 32x32 hücre oranı."""
    h = set(map(tuple, (x // hucre).astype(int).tolist()))
    return len(h) / ((W // hucre) * (H // hucre))


# ---------------------------------------------------------------- 3. iki TUM karesi
def tum_cifti(model, splg):
    baslik("3. İki TUM karesi: tanımlayıcı ve 3B nokta eşlemesi, epipolar hata, FRM, metrik ölçek")
    rgb, der, gt = tum_listeleri()
    iA, iB = 100, 110
    imA = cv2.cvtColor(cv2.imread(str(TUM / rgb[iA][1])), cv2.COLOR_BGR2RGB)
    imB = cv2.cvtColor(cv2.imread(str(TUM / rgb[iB][1])), cv2.COLOR_BGR2RGB)
    dts = np.array([d[0] for d in der])
    jd = int(np.argmin(np.abs(dts - rgb[iA][0])))
    zA = cv2.imread(str(TUM / der[jd][1]), cv2.IMREAD_UNCHANGED).astype(np.float64) / DERINLIK_OLCEK
    RA, tA = poz_gt(gt, rgb[iA][0])
    RB, tB = poz_gt(gt, rgb[iB][0])
    R21, t21 = RB.T @ RA, RB.T @ (tA - tB)
    aci = np.degrees(np.arccos(np.clip((np.trace(R21) - 1) / 2, -1, 1)))
    print(f"kare {iA} ve {iB}: yer gerçeği öteleme {np.linalg.norm(t21) * 100:.1f} cm, dönme {aci:.2f}°; "
          f"derinlik-renk zaman farkı {abs(dts[jd] - rgb[iA][0]) * 1e3:.1f} ms")
    v1, T1 = gorunum(imA, 512, 384, 0)
    v2, T2 = gorunum(imB, 512, 384, 1)
    p1, p2 = ag(model, v1, v2)
    D1, D2 = p1["desc"][0], p2["desc"][0]
    nrm = D1.norm(dim=-1)
    print(f"çıktı boyutları: pts3d {tuple(p1['pts3d'].shape)}, desc {tuple(p1['desc'].shape)}, "
          f"conf {tuple(p1['conf'].shape)}; tanımlayıcı normu min {nrm.min():.4f} max {nrm.max():.4f}")
    sonuc = {}
    for kip in ("desc", "3d"):
        x1, x2 = esle(p1, p2, kip)
        X1, X2 = ozgune(T1, x1), ozgune(T2, x2)
        e = epi_hata(X1, X2, R21, t21)
        sonuc[kip] = (X1, X2, e)
        print(f"MASt3R {'tanımlayıcı' if kip == 'desc' else '3B nokta   '}: {len(x1):5d} eşleşme | "
              f"epipolar hata medyanı {np.median(e):6.3f} px | "
              + " ".join(f"@{t} {np.mean(e <= t):.4f}" for t in ESIKLER))
    gA = cv2.cvtColor(imA, cv2.COLOR_RGB2GRAY)
    gB = cv2.cvtColor(imB, cv2.COLOR_RGB2GRAY)
    f1, f2 = splg.cikar(gA), splg.cikar(gB)
    m = splg.esle(f1, f2)
    q1, q2 = splg.noktalar(f1)[m[:, 0]], splg.noktalar(f2)[m[:, 1]]
    e = epi_hata(q1, q2, R21, t21)
    print(f"SuperPoint + LightGlue: {len(m):5d} eşleşme | epipolar hata medyanı {np.median(e):6.3f} px | "
          + " ".join(f"@{t} {np.mean(e <= t):.4f}" for t in ESIKLER))
    print("not: epipolar hata, epipolar doğru boyunca kaymayı görmez (alt sınır) ve yer gerçeği pozunun "
          "zaman eşleme hatasını içerir")

    # FRM özellikleri gerçek tanımlayıcılarda
    print("-- FRM özellikleri (512x384, d = 24) --")
    A, B = D1.reshape(-1, 24), D2.reshape(-1, 24)
    senk()
    b = time.perf_counter()
    nnA, nnB = bruteforce_reciprocal_nns(A, B, device=CIHAZ, block_size=2 ** 13, dist="dot")
    senk()
    t_tam = time.perf_counter() - b
    M = tam_karsilikli(nnA, nnB)
    W = 512
    y0, x0 = np.mgrid[ALT_ORNEK // 2:384:ALT_ORNEK, ALT_ORNEK // 2:512:ALT_ORNEK].reshape(2, -1)
    U0 = x0 + W * y0
    def nn(Q, DB):
        """Q'daki dizinler için DB'de en büyük iç çarpım (birim norm: en küçük L2); 512'lik parçalar."""
        def f(idx):
            q = torch.from_numpy(idx).to(CIHAZ)
            return torch.cat([(Q[q[i:i + 512]] @ DB.T).argmax(1) for i in range(0, len(q), 512)]).cpu().numpy()
        return f

    senk()
    b = time.perf_counter()
    Mk, sayac = frm(nn(A, B), nn(B, A), U0)
    senk()
    t_hizli = time.perf_counter() - b
    r1, r2 = fast_reciprocal_NNs(D1, D2, subsample_or_initxy1=ALT_ORNEK, device=CIHAZ, dist="dot",
                                 block_size=2 ** 13, ret_xy=False)
    resmi = set(zip(r1.tolist(), r2.tolist()))
    bizim = set(map(tuple, Mk.tolist()))
    print(f"tam karşılıklı küme |M| = {len(M)} ({t_tam * 1e3:.1f} ms, {CIHAZ}, bloklu); "
          f"tohum k = {len(U0)}; FRM |M_k| = {len(Mk)} ({t_hizli * 1e3:.1f} ms)")
    print(f"aktif tohum sayısı yinelemeye göre: {sayac}")
    print(f"|M_k| <= k: {len(Mk) <= len(U0)}; M_k, M'nin alt kümesi: {bizim <= set(map(tuple, M.tolist()))}; "
          f"resmî fast_reciprocal_NNs ile aynı küme: {bizim == resmi}")
    # tam küme ve FRM kümesinin doğruluğu ve kapsaması (özgün koordinatta)
    for ad, C in (("tam M", M), ("FRM M_k", Mk)):
        xa = np.c_[C[:, 0] % W, C[:, 0] // W]
        xb = np.c_[C[:, 1] % W, C[:, 1] // W]
        xa, xb = kenar_suz(xa, xb, 512, 384, 512, 384)
        Xa, Xb = ozgune(T1, xa), ozgune(T2, xb)
        e = epi_hata(Xa, Xb, R21, t21)
        print(f"{ad:8s}: {len(xa):6d} eşleşme | epipolar @3 {np.mean(e <= 3):.4f} | "
              f"32x32 hücre kapsaması {kapsama(Xa):.4f} | x std {Xa[:, 0].std():.1f}, y std {Xa[:, 1].std():.1f}")
        sonuc[ad] = Xa

    # metrik ölçek: tahmin edilen derinlik (z) ile TUM derinliği
    z_t = p1["pts3d"][0][..., 2].cpu().numpy()
    yy, xx = np.mgrid[0:384, 0:512]
    X = ozgune(T1, np.c_[xx.ravel(), yy.ravel()].astype(float))
    zg = zA[np.round(X[:, 1]).astype(int).clip(0, 479), np.round(X[:, 0]).astype(int).clip(0, 639)]
    ok = zg > 0
    oran = z_t.ravel()[ok] / zg[ok]
    print(f"metrik ölçek: z_tahmin / z_TUM medyanı {np.median(oran):.4f} "
          f"(%25-%75: {np.percentile(oran, 25):.4f}-{np.percentile(oran, 75):.4f}), {ok.sum()} piksel; "
          f"TUM derinliği medyanı {np.median(zg[ok]):.3f} m, tahmin medyanı {np.median(z_t.ravel()[ok]):.3f} m")
    sonuc["sayac"] = sayac
    sonuc["imA"], sonuc["imB"] = imA, imB
    return sonuc


# ---------------------------------------------------------------- 4. Ders 0028 kümesi
def mast3r_degerlendir(model, ciftler, kip):
    sonuc = []
    for ad, kat, g1, g2, Hm in ciftler:
        h1, w1 = g1.shape
        Hn = 384 if h1 == 480 else 400                 # 640x480 -> 512x384; 640x512 -> 512x400
        v1, T1 = gorunum(g1, 512, Hn, 0)
        v2, T2 = gorunum(g2, 512, Hn, 1)
        p1, p2 = ag(model, v1, v2)
        x1, x2 = esle(p1, p2, kip)
        q1, q2 = ozgune(T1, x1), ozgune(T2, x2)
        hata = np.linalg.norm(e28.aktar(Hm, q1) - q2, axis=1) if len(q1) else np.zeros(0)
        H_est = None
        if len(q1) >= 4:
            H_est, _ = cv2.findHomography(q1, q2, cv2.USAC_MAGSAC, e28.RANSAC_ESIK,
                                          confidence=0.999, maxIters=10000)
        sonuc.append(dict(ad=ad, kat=kat, m=len(q1), hata=hata,
                          ke=e28.kose_hatasi(Hm, H_est, w1, h1), q1=q1, q2=q2))
    return sonuc


def splg_degerlendir(splg, ciftler):
    sonuc = []
    for ad, kat, g1, g2, Hm in ciftler:
        f1, f2 = splg.cikar(g1), splg.cikar(g2)
        m = splg.esle(f1, f2)
        q1, q2 = splg.noktalar(f1)[m[:, 0]], splg.noktalar(f2)[m[:, 1]]
        hata = np.linalg.norm(e28.aktar(Hm, q1) - q2, axis=1) if len(m) else np.zeros(0)
        H_est = None
        if len(m) >= 4:
            H_est, _ = cv2.findHomography(q1, q2, cv2.USAC_MAGSAC, e28.RANSAC_ESIK,
                                          confidence=0.999, maxIters=10000)
        sonuc.append(dict(ad=ad, kat=kat, m=len(m), hata=hata,
                          ke=e28.kose_hatasi(Hm, H_est, g1.shape[1], g1.shape[0]), q1=q1, q2=q2))
    return sonuc


# ---------------------------------------------------------------- 5. kaba-ince
def kaba_ince(model):
    baslik("5. Kaba-ince eşleme: graf1 -> graf3, 800x640 tam çözünürlük")
    g1 = cv2.imread(str(VERI / "graf1.png"))[..., ::-1].copy()
    g3 = cv2.imread(str(VERI / "graf3.png"))[..., ::-1].copy()
    fs = cv2.FileStorage(str(VERI / "H1to3p.xml"), cv2.FILE_STORAGE_READ)
    H13 = fs.getNode("H13").mat()
    fs.release()
    h, w = g1.shape[:2]
    v1, T1 = gorunum(g1, 512, 400, 0)
    v2, T2 = gorunum(g3, 512, 400, 1)
    p1, p2 = ag(model, v1, v2)
    x1, x2 = esle(p1, p2, "desc")
    k1, k2 = ozgune(T1, x1), ozgune(T2, x2)

    def rapor(ad, q1, q2, ek=""):
        e = np.linalg.norm(e28.aktar(H13, q1) - q2, axis=1)
        H_est, _ = cv2.findHomography(q1, q2, cv2.USAC_MAGSAC, e28.RANSAC_ESIK, confidence=0.999,
                                      maxIters=10000)
        print(f"{ad:10s}: {len(q1):6d} eşleşme | medyan hata {np.median(e):.3f} px | "
              + " ".join(f"MMA@{t} {np.mean(e <= t):.4f}" for t in ESIKLER)
              + f" | köşe hatası {e28.kose_hatasi(H13, H_est, w, h):.3f} px{ek}")
        return e

    rapor("kaba", k1, k2, " (512x400'de eşle, 800x640'a ölçekle)")
    pencereler = list(select_pairs_of_crops(g1, g3, k1.astype(np.float32), k2.astype(np.float32),
                                            maxdim=512, overlap=0.5,
                                            forced_resolution=[(384, 512), (384, 512)]))
    print(f"seçilen pencere çifti sayısı (kaba eşleşmelerin %90'ı kapsanana dek, açgözlü): {len(pencereler)}")
    t1, t2 = [], []
    for c1, c2, _ in pencereler:
        a = g1[c1[1]:c1[3], c1[0]:c1[2]]
        b = g3[c2[1]:c2[3], c2[0]:c2[2]]
        va, Ta = gorunum(a, 512, 384, 0)               # pencere zaten 512x384: ölçek 1
        vb, Tb = gorunum(b, 512, 384, 1)
        pa, pb = ag(model, va, vb)
        ya, yb = esle(pa, pb, "desc")
        t1.append(ozgune(Ta, ya) + c1[:2])
        t2.append(ozgune(Tb, yb) + c2[:2])
        print(f"  pencere {tuple(int(v) for v in c1)} -> {tuple(int(v) for v in c2)}: {len(ya)} eşleşme")
    e = rapor("kaba-ince", np.concatenate(t1), np.concatenate(t2))
    return e


# ---------------------------------------------------------------- 6. süre
def olc(f, isinma=5, tekrar=20):
    for _ in range(isinma):
        f()
    senk()
    t = np.empty(tekrar)
    for i in range(tekrar):
        b = time.perf_counter_ns()
        f()
        senk()                             # CUDA çekirdekleri eşzamansız: bitmesini bekle
        t[i] = (time.perf_counter_ns() - b) / 1e6
    return float(np.median(t))


def sure(model, splg, ciftler):
    baslik("6. Süre: çift başına ms (GPU, ısınma 5, tekrar 20, medyan)")
    i = [c[1] for c in ciftler].index("isik")
    _, _, g1, g2, _ = ciftler[i]
    print("ölçüm çifti:", ciftler[i][0], "640x480")
    v1, _ = gorunum(g1, 512, 384, 0)
    v2, _ = gorunum(g2, 512, 384, 1)
    p1, p2 = ag(model, v1, v2)
    t_on = olc(lambda: (gorunum(g1, 512, 384, 0), gorunum(g2, 512, 384, 1)))
    t_ag = olc(lambda: ag(model, v1, v2))
    t_frm = olc(lambda: esle(p1, p2, "desc"))
    t_3b = olc(lambda: esle(p1, p2, "3d"))
    f1, f2 = splg.cikar(g1), splg.cikar(g2)
    t_sp = olc(lambda: splg.cikar(g1))
    t_lg = olc(lambda: splg.esle(f1, f2))
    m_top = t_on + t_ag + t_frm
    s_top = 2 * t_sp + t_lg
    print(f"MASt3R: ön işleme {t_on:.2f} + ağ (çift) {t_ag:.2f} + FRM {t_frm:.2f} = {m_top:.2f} ms "
          f"({1000 / m_top:.1f} çift/s); 3B nokta FRM {t_3b:.2f} ms")
    print(f"SuperPoint + LightGlue: 2 x çıkarma {t_sp:.2f} + eşleme {t_lg:.2f} = {s_top:.2f} ms "
          f"({1000 / s_top:.1f} çift/s)")
    print(f"oran MASt3R / SP+LG = {m_top / s_top:.1f}")
    print("Ders 0028 tanımıyla (kare = 1 çıkarma + 1 eşleme): SP+LG "
          f"{t_sp + t_lg:.2f} ms; MASt3R'da görüntü başına çıkarma yok, ağ çifti birlikte görür")
    return dict(on=t_on, ag=t_ag, frm=t_frm, sp=t_sp, lg=t_lg)


# ---------------------------------------------------------------- 7. seyrek küresel hizalama
def seyrek_hizalama(model, adim=100):
    baslik("7. MASt3R-SfM seyrek küresel hizalama: 8 TUM karesi (resmî sparse_global_alignment)")
    from mast3r.cloud_opt.sparse_ga import sparse_global_alignment
    from mast3r.image_pairs import make_pairs
    from dust3r.utils.image import load_images
    rgb, _, gt = tum_listeleri()
    secim = list(range(0, 800, adim))
    yollar = [str(TUM / rgb[i][1]) for i in secim]
    if ONBELLEK.exists():
        shutil.rmtree(ONBELLEK)                    # önbellek kalırsa ileri geçiş atlanır
    ONBELLEK.mkdir(parents=True)
    tampon = io.StringIO()
    b = time.perf_counter()
    with contextlib.redirect_stdout(tampon):
        imgs = load_images(yollar, size=512, verbose=False)
        ciftler = make_pairs(imgs, scene_graph="complete", prefilter=None, symmetrize=True)
        sahne = sparse_global_alignment(yollar, ciftler, str(ONBELLEK), model, lr1=0.07, niter1=300,
                                        lr2=0.01, niter2=300, device=CIHAZ, opt_depth=True,
                                        shared_intrinsics=False, matching_conf_thr=0.0, kinematic_mode="mst")
    sure_s = time.perf_counter() - b
    kayit = [s for s in tampon.getvalue().splitlines() if "final loss" in s or "Final focal" in s]
    print(f"kare dizinleri {secim}; çift sayısı {len(ciftler)} (simetrik); süre {sure_s:.1f} s")
    for s in kayit:
        print("  resmî kod:", s.strip())
    c2w = sahne.get_im_poses().detach().cpu().numpy()
    f = sahne.get_focals().detach().cpu().numpy().ravel()
    P = c2w[:, :3, 3]
    Q = np.array([poz_gt(gt, rgb[i][0])[1] for i in secim])
    print(f"kestirilen odak (512x384'te) {np.round(f, 1).tolist()}; TUM fx x 0.8 = {517.3 * 0.8:.1f}")
    s, R, t = umeyama(P, Q, olcek=True)
    art = Q - (s * P @ R.T + t)
    ate_s = np.sqrt((art ** 2).sum(1).mean())
    _, R1, t1 = umeyama(P, Q, olcek=False)
    art1 = Q - (P @ R1.T + t1)
    ate_1 = np.sqrt((art1 ** 2).sum(1).mean())
    yol = np.linalg.norm(np.diff(Q, axis=0), axis=1).sum()
    print(f"yer gerçeği kamera merkezleri arası toplam yol {yol * 100:.1f} cm")
    print(f"ATE (Sim(3), ölçek serbest): {ate_s * 100:.2f} cm, Umeyama ölçeği s = {s:.4f}")
    print(f"ATE (SE(3), ölçek = 1, metrik varsayım): {ate_1 * 100:.2f} cm")
    return P, Q, s, R, t


# ---------------------------------------------------------------- 8. şekiller
def sekil_frm(tum):
    fig, eks = plt.subplots(1, 3, figsize=(14, 3.8))
    eks[0].plot(range(len(tum["sayac"])), tum["sayac"], "o-", color="#1f5fbf")
    eks[0].set_xlabel("yineleme t")
    eks[0].set_ylabel("aktif tohum |U_t|")
    eks[0].set_title("FRM: aktif tohum sayısı")
    eks[0].grid(alpha=0.3)
    for ax, ad in zip(eks[1:], ("tam M", "FRM M_k")):
        x = tum[ad]
        ax.imshow(tum["imA"], alpha=0.55)
        ax.scatter(x[:, 0], x[:, 1], s=0.6 if len(x) > 5000 else 2, color="#c2571a")
        ax.set_title(f"{ad}: {len(x)} eşleşme")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(CIKTI / "0031_frm.png", dpi=90)
    plt.close(fig)


def sekil_eslesmeler(sonuclar, ciftler, ad="graf1-graf3"):
    """Bilinen homografili gerçek çiftte üç yöntemin eşleşmeleri: yeşil hata <= 3 px, kırmızı > 3 px."""
    i = [c[0] for c in ciftler].index(ad)
    g1, g2 = ciftler[i][2], ciftler[i][3]
    fig, eks = plt.subplots(len(sonuclar), 1, figsize=(10, 3.4 * len(sonuclar)))
    for ax, (yad, son) in zip(eks, sonuclar.items()):
        r = son[i]
        ax.imshow(np.hstack([g1, g2]), cmap="gray", vmin=0, vmax=255)
        sec = np.linspace(0, r["m"] - 1, min(150, r["m"])).astype(int) if r["m"] else []
        for j in sec:
            ax.plot([r["q1"][j, 0], r["q2"][j, 0] + g1.shape[1]], [r["q1"][j, 1], r["q2"][j, 1]], lw=0.6,
                    color="#2ca02c" if r["hata"][j] <= 3 else "#d62728")
        ax.set_title(f"{yad}: {r['m']} eşleşme, MMA@3 = {np.mean(r['hata'] <= 3):.3f}, "
                     f"köşe hatası {r['ke']:.2f} px (en çok 150 çizgi)", fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(CIKTI / "0031_eslesmeler.png", dpi=90)
    plt.close(fig)


def sekil_karsilastirma(sonuclar, sureler):
    renk = {"MASt3R tanımlayıcı": "#1f5fbf", "MASt3R 3B nokta": "#7a3fb5", "SuperPoint + LightGlue": "#1a7f37"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    esik = np.arange(1, 11)
    for ad, son in sonuclar.items():
        a1.plot(esik, [e28.mma(son, t) for t in esik], "o-", color=renk[ad], label=ad)
    a1.set_xlabel("eşik ε (px)")
    a1.set_ylabel("MMA")
    a1.set_ylim(0, 1)
    a1.grid(alpha=0.3)
    a1.legend(fontsize=8)
    a1.set_title("Ders 0028 kümesi (53 çift): ortalama eşleşme doğruluğu")
    x = np.arange(2)
    a2.bar(x[0], sureler["on"] + sureler["ag"], color="#1f5fbf", label="MASt3R ağ (+ ön işleme)")
    a2.bar(x[0], sureler["frm"], bottom=sureler["on"] + sureler["ag"], color="#9ec1f0", label="FRM")
    a2.bar(x[1], 2 * sureler["sp"], color="#1a7f37", label="SuperPoint x 2")
    a2.bar(x[1], sureler["lg"], bottom=2 * sureler["sp"], color="#9fd8a8", label="LightGlue")
    a2.set_xticks(x)
    a2.set_xticklabels(["MASt3R", "SP + LG"])
    a2.set_ylabel("ms / çift (medyan)")
    a2.set_title("Çift başına süre, GPU")
    a2.legend(fontsize=8)
    a2.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(CIKTI / "0031_karsilastirma.png", dpi=90)
    plt.close(fig)


def sekil_sfm(P, Q, s, R, t):
    Pa = s * P @ R.T + t
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for a, (i, j, ad) in zip(ax, ((0, 1, "x-y"), (0, 2, "x-z"))):
        a.plot(Q[:, i] * 100, Q[:, j] * 100, "o-", color="#1a7f37", label="yer gerçeği")
        a.plot(Pa[:, i] * 100, Pa[:, j] * 100, "s--", color="#c2571a", label="MASt3R-SfM (Sim(3) hizalı)")
        a.set_xlabel(f"{ad[0]} (cm)")
        a.set_ylabel(f"{ad[2]} (cm)")
        a.set_aspect("equal", adjustable="datalim")
        a.grid(alpha=0.3)
        a.set_title(f"Kamera merkezleri, {ad} düzlemi")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "0031_sfm.png", dpi=90)
    plt.close(fig)


# ---------------------------------------------------------------- ana akış
def main():
    from mast3r.model import AsymmetricMASt3R
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, OpenCV {cv2.__version__}, "
          f"torch {torch.__version__}, cihaz {CIHAZ}"
          + (f" ({torch.cuda.get_device_name(0)})" if CIHAZ == "cuda" else ""))
    elle_ornek()

    baslik("2. Model")
    b = time.perf_counter()
    model = AsymmetricMASt3R.from_pretrained(MODEL_ADI).to(CIHAZ).eval()
    n_par = sum(p.numel() for p in model.parameters())
    print(f"{MODEL_ADI}: {n_par / 1e6:.1f} M parametre, float32 {n_par * 4 / 2 ** 30:.2f} GiB, "
          f"yükleme {time.perf_counter() - b:.1f} s")
    n_enc = sum(p.numel() for n, p in model.named_parameters() if n.startswith(("enc_", "patch_embed")))
    n_bas = sum(p.numel() for n, p in model.named_parameters() if n.startswith("downstream_head"))
    print(f"kodlayıcı {n_enc / 1e6:.1f} M, iki başlık {n_bas / 1e6:.1f} M, kalan (çözücü vb.) "
          f"{(n_par - n_enc - n_bas) / 1e6:.1f} M")
    splg = e28.SpLg(CIHAZ)                        # Ders 0028'in sınıfı: N = 1024 nokta

    tum = tum_cifti(model, splg)

    baslik("4. Ders 0028 değerlendirme kümesi")
    with contextlib.redirect_stdout(io.StringIO()):
        _, ciftler = e28.kume_kur()                # 0028 ile aynı tohum, aynı 53 çift
    print("çift sayısı:", len(ciftler), "| ilk çift:", ciftler[0][0], "| son çift:", ciftler[-1][0])
    sonuclar = {}
    b = time.perf_counter()
    sonuclar["MASt3R tanımlayıcı"] = mast3r_degerlendir(model, ciftler, "desc")
    sonuclar["MASt3R 3B nokta"] = mast3r_degerlendir(model, ciftler, "3d")
    sonuclar["SuperPoint + LightGlue"] = splg_degerlendir(splg, ciftler)
    print(f"değerlendirme süresi {time.perf_counter() - b:.1f} s")
    print(f"{'yöntem':24s} {'eşleşme':>8s} {'MMA@1':>7s} {'MMA@3':>7s} {'MMA@5':>7s} "
          f"{'köşe med.':>9s} {'H@1':>6s} {'H@3':>6s} {'H@5':>6s}")
    for ad, son in sonuclar.items():
        ke = np.array([r["ke"] for r in son])
        print(f"{ad:24s} {np.mean([r['m'] for r in son]):8.1f} "
              + " ".join(f"{e28.mma(son, t):7.4f}" for t in ESIKLER)
              + f" {np.median(ke):9.3f} " + " ".join(f"{np.mean(ke <= t):6.3f}" for t in ESIKLER))
    kategoriler = ["geometri", "isik", "gece", "graf", "sabit", "sabit-gece"]
    print("kategoriye göre MMA@3:")
    print(f"{'yöntem':24s}" + "".join(f"{k:>11s}" for k in kategoriler))
    for ad, son in sonuclar.items():
        print(f"{ad:24s}" + "".join(f"{e28.mma([r for r in son if r['kat'] == k], 3):11.4f}"
                                    for k in kategoriler))
    d = sonuclar["MASt3R tanımlayıcı"]
    r = sonuclar["MASt3R 3B nokta"]
    print(f"tanımlayıcı > 3B nokta (MMA@3): {e28.mma(d, 3) > e28.mma(r, 3)}; "
          f"medyan eşleşme hatası: tanımlayıcı {np.median(np.concatenate([x['hata'] for x in d])):.3f} px, "
          f"3B nokta {np.median(np.concatenate([x['hata'] for x in r])):.3f} px")

    kaba_ince(model)
    sureler = sure(model, splg, ciftler)
    senk()
    if CIHAZ == "cuda":
        print(f"\nGPU tepe bellek (1-6. bölümler): {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB "
              f"tensör, {torch.cuda.max_memory_reserved() / 2 ** 30:.2f} GiB ayrılmış (eşik 6: "
              f"{'geçti' if torch.cuda.max_memory_reserved() < 6 * 2 ** 30 else 'KALDI'})")
        torch.cuda.reset_peak_memory_stats()
    P, Q, s, R, t = seyrek_hizalama(model)
    if CIHAZ == "cuda":
        print(f"GPU tepe bellek (7. bölüm): {torch.cuda.max_memory_reserved() / 2 ** 30:.2f} GiB ayrılmış "
              f"(eşik 6: {'geçti' if torch.cuda.max_memory_reserved() < 6 * 2 ** 30 else 'KALDI'})")

    baslik("8. Şekiller")
    sekil_frm(tum)
    sekil_eslesmeler(sonuclar, ciftler)
    sekil_karsilastirma(sonuclar, sureler)
    sekil_sfm(P, Q, s, R, t)
    print("şekiller: 0031_frm.png, 0031_eslesmeler.png, 0031_karsilastirma.png, 0031_sfm.png")


if __name__ == "__main__":
    t0 = time.perf_counter()
    main()
    print(f"toplam süre: {time.perf_counter() - t0:.1f} s")
