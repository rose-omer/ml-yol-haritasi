"""Ders 0032 — VGGT: tek geçişte çok görüntülü geometri.

Bölümler (çıktıdaki == başlıkları):
  1. Elle örnekler (NumPy + vggt yardımcıları, CPU): çift sayısı ve dikkat maliyeti,
     poz kodlaması (9 sayı), derinlik + kameradan nokta, ilk kamera ve ölçek
     normalleştirmesi, güven ağırlıklı kaybın en iyi güveni.
  2. Veri: TUM fr1_xyz'den 20 kare (Ders 25'te COLMAP'in kaydettiği kareler arasından).
  3. Model: facebook/VGGT-1B (resmî HF deposu), gövde bf16, başlıklar fp32.
  4. İleri geçiş: kamera, derinlik, nokta haritası, iz öznitelikleri; süre ve bellek.
  5. Çıktı denetimi: ilk kamera, iç parametre, ölçek.
  6. Fazla tahmin: derinlik + kameradan nokta haritası ile nokta başlığı (Chamfer).
  7. Yörünge: ATE (VGGT, kamera başlığının 4 yinelemesi, Ders 25 COLMAP).
  8. İz başlığı ve demet ayarı (scipy least_squares, seyrek Jacobian).
  9. COLMAP metin biçimine dönüştürme ve geri okuma (pycolmap ile de).
 10. Görüntü sayısıyla süre ve bellek.
 11. Şekiller.

Çalıştırma (GPU kilidi ve bellek kapısıyla):
  python araclar/gpu_calistir.py asama-4/.venv-gpu/Scripts/python.exe asama-4/kod/0032_vggt_yorunge.py
"""
import os
import platform
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import scipy
import torch
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOK = Path(__file__).resolve().parents[1]                       # asama-4
VERI = KOK / "veri" / "tum" / "rgbd_dataset_freiburg1_xyz"
CIKTI = KOK / "kod" / "cikti"
ARA = KOK / ".denetim" / "0032_ara"                             # yalnız bu dersin ara dosyaları
COLMAP_0025 = KOK / ".denetim" / "0025_ara" / "colmap" / "sparse" / "0"
CPU_PY = KOK / ".venv" / "Scripts" / "python.exe"               # pycolmap bu ortamda
sys.path.insert(0, str(KOK / "veri" / "repolar" / "vggt"))

from vggt.models.vggt import VGGT  # noqa: E402
from vggt.utils.geometry import unproject_depth_map_to_point_map  # noqa: E402
from vggt.utils.load_fn import load_and_preprocess_images  # noqa: E402
from vggt.utils.pose_enc import pose_encoding_to_extri_intri  # noqa: E402

# TUM fr1 RGB kamerası (Ders 25 ile aynı): fx fy cx cy, k1 k2 p1 p2 k3
K_TUM = np.array([[517.3, 0.0, 318.6], [0.0, 516.5, 255.3], [0.0, 0.0, 1.0]])
DIST = np.array([0.2624, -0.9531, -0.0054, 0.0026, 1.1633])
# TUM derinlik PNG'si: 16 bit, 5000 = 1 m; kayıtlı derinlik için fabrika iç parametresi
K_DERINLIK = (525.0, 525.0, 319.5, 239.5)
N_KARE = 20
N_OLCEK = (1, 2, 4, 8, 16, 20, 24, 32)
BELLEK_SINIR_GB = 6.0
np.set_printoptions(precision=6, suppress=True)
rng = np.random.default_rng(0)
torch.manual_seed(0)


# ------------------------------------------------------------------ yardımcılar
def umeyama(P, Q):
    """Q ≈ s R P + t için kapalı çözüm (Ders 25 ile aynı). P, Q: (n, 3)."""
    n = len(P)
    mp, mq = P.mean(0), Q.mean(0)
    Pc, Qc = P - mp, Q - mq
    sp2 = (Pc ** 2).sum() / n
    S = Qc.T @ Pc / n
    U, D, Vt = np.linalg.svd(S)
    W = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        W[2, 2] = -1.0
    R = U @ W @ Vt
    s = float((D * np.diag(W)).sum() / sp2)
    return s, R, mq - s * R @ mp


def ate_rmse(P, Q):
    """Sim(3) hizalı mutlak yörünge hatası: sqrt(mean ||q - (sRp+t)||^2)."""
    s, R, t = umeyama(P, Q)
    e = np.linalg.norm(Q - (s * (R @ P.T).T + t), axis=1)
    return float(np.sqrt((e ** 2).mean())), e, (s, R, t)


def tum_yorunge_oku(yol):
    """TUM biçimi: t tx ty tz qx qy qz qw -> zaman, R_wc, C."""
    a = np.loadtxt(yol, comments="#")
    return a[:, 0], Rotation.from_quat(a[:, 4:8]).as_matrix(), a[:, 1:4]


def en_yakin(t_ara, t_ref, en_cok=0.02):
    j = np.clip(np.searchsorted(t_ref, t_ara), 1, len(t_ref) - 1)
    j = np.where(np.abs(t_ref[j - 1] - t_ara) < np.abs(t_ref[j] - t_ara), j - 1, j)
    return j, np.abs(t_ref[j] - t_ara) <= en_cok


def merkez(E):
    """E: (S, 3, 4) kameradan-dünyaya değil, dünyadan-kameraya [R|t]. Merkez C = -R^T t."""
    return -np.einsum("sji,sj->si", E[:, :, :3], E[:, :, 3])


def colmap_images_bin(yol):
    """COLMAP images.bin: ad -> (qvec wxyz, tvec); poz dünyadan-kameraya."""
    out = {}
    with open(yol, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        for _ in range(n):
            f.read(4)                                          # image_id
            q = np.array(struct.unpack("<4d", f.read(32)))
            t = np.array(struct.unpack("<3d", f.read(24)))
            f.read(4)                                          # camera_id
            ad = b""
            while (c := f.read(1)) != b"\0":
                ad += c
            m = struct.unpack("<Q", f.read(8))[0]
            f.read(24 * m)                                     # x, y (double), point3D_id (int64)
            out[ad.decode()] = (q, t)
    return out


TEPE = [0.0]                                                    # bütün ölçümlerin en büyük tepe belleği


def gpu_olc(fn, tekrar=3):
    """Isınma + senkronize tekrar; medyan süre (s) ve tepe bellek (GB)."""
    fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    sureler = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        sureler.append(time.perf_counter() - t0)
    tepe = torch.cuda.max_memory_allocated() / 2**30
    TEPE[0] = max(TEPE[0], tepe)
    return float(np.median(sureler)), tepe


def float_liste(liste):
    """Gövdenin ara belirteç listesi (bf16) -> fp32; None girdileri korunur."""
    return [None if x is None else x.float() for x in liste]


def main():
    t_bas = time.perf_counter()
    CIKTI.mkdir(parents=True, exist_ok=True)
    ARA.mkdir(parents=True, exist_ok=True)
    cihaz = "cuda"
    print(f"Python {platform.python_version()}, torch {torch.__version__}, NumPy {np.__version__}, "
          f"SciPy {scipy.__version__}, OpenCV {cv2.__version__}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    # ============================================================ 1. Elle örnekler
    print("\n== 1. Elle örnekler ==")
    # (a) Çift sayısı ve dikkat maliyeti
    H, W, p = 392, 518, 14
    K_bel = (H // p) * (W // p) + 1 + 4                      # yama + kamera + 4 kayıt belirteci
    print(f"(a) {H}x{W} görüntü, yama {p}: {H // p}x{W // p} = {(H // p) * (W // p)} yama, "
          f"+1 kamera +4 kayıt = K = {K_bel} belirteç/kare")
    for N in (3, 20, 100):
        print(f"    N = {N:3d}: çift sayısı N(N-1)/2 = {N * (N - 1) // 2:5d}; çerçeve dikkati puan sayısı "
              f"N K^2 = {N * K_bel ** 2:.4e}; küresel (N K)^2 = {(N * K_bel) ** 2:.4e}; oran {N}")
    Kk = 4
    print(f"    küçük örnek N = 3, K = {Kk}: çerçeve 3*{Kk}^2 = {3 * Kk ** 2}, küresel (3*{Kk})^2 = {(3 * Kk) ** 2}")
    C = 1024
    N = 20
    f_dog = 24 * N * K_bel * C ** 2                            # QKV + çıkış + MLP (4C), çarpma-toplama x 2
    f_cer = 4 * N * K_bel ** 2 * C                             # QK^T ve AV, çerçeve dikkati
    f_kur = 4 * (N * K_bel) ** 2 * C                           # QK^T ve AV, küresel dikkat
    print(f"    N = 20, C = {C}: blok başına doğrusal kısım 24 N K C^2 = {f_dog:.3e} FLOP; çerçeve dikkati "
          f"4 N K^2 C = {f_cer:.3e}; küresel dikkat 4 (N K)^2 C = {f_kur:.3e}")
    print(f"    24 katman çifti toplamı {24 * (2 * f_dog + f_cer + f_kur):.3e} FLOP; küresel dikkat doğrusal kısmı "
          f"N K > 6 C = {6 * C} belirteçte geçer, yani N > {6 * C / K_bel:.2f} kare")

    # (b) Poz kodlaması: [t (3), q xyzw (4), fov_h, fov_w]
    aci = np.radians(10.0)
    enc = torch.tensor([[[0.10, -0.05, 0.20, 0.0, np.sin(aci / 2), 0.0, np.cos(aci / 2), 0.86, 1.06]]],
                       dtype=torch.float64)
    E_b, K_b = pose_encoding_to_extri_intri(enc, (H, W))
    E_b, K_b = E_b[0, 0].numpy(), K_b[0, 0].double().numpy()
    fy_el = (H / 2) / np.tan(0.86 / 2)
    fx_el = (W / 2) / np.tan(1.06 / 2)
    R_el = np.array([[np.cos(aci), 0, np.sin(aci)], [0, 1, 0], [-np.sin(aci), 0, np.cos(aci)]])
    print(f"(b) q = (0, {np.sin(aci / 2):.6f}, 0, {np.cos(aci / 2):.6f}) (xyzw, y ekseni etrafında 10 derece)")
    print(f"    tan(0.43) = {np.tan(0.43):.6f}, fy = 196 / tan(0.43) = {fy_el:.4f}; "
          f"tan(0.53) = {np.tan(0.53):.6f}, fx = 259 / tan(0.53) = {fx_el:.4f}")
    print(f"    vggt K: fx {K_b[0, 0]:.4f}, fy {K_b[1, 1]:.4f}, cx {K_b[0, 2]:.1f}, cy {K_b[1, 2]:.1f}")
    print(f"    vggt R =\n{E_b[:, :3]}\n    |R - R_elle| en çok {np.abs(E_b[:, :3] - R_el).max():.2e}; "
          f"|K fark| en çok {max(abs(K_b[0, 0] - fx_el), abs(K_b[1, 1] - fy_el)):.2e} (float32 iç hesap)")
    C_b = -R_el.T @ E_b[:, 3]
    print(f"    kamera merkezi C = -R^T t = {C_b}")

    # (c) Derinlik + kameradan nokta
    u, v, d = 300, 150, 2.0
    Kb = np.array([[fx_el, 0, W / 2], [0, fy_el, H / 2], [0, 0, 1]])
    x_kam = d * np.array([(u - W / 2) / fx_el, (v - H / 2) / fy_el, 1.0])
    X_el = R_el.T @ (x_kam - E_b[:, 3])
    dm = np.full((1, H, W, 1), d)
    X_vggt = unproject_depth_map_to_point_map(dm, E_b[None], Kb[None])[0, v, u]
    print(f"(c) piksel (u, v) = ({u}, {v}), d = {d}: x_kam = d K^-1 [u v 1] = {x_kam}")
    print(f"    X = R^T (x_kam - t) = {X_el}; vggt unproject {X_vggt}; fark {np.abs(X_el - X_vggt).max():.2e}")

    # (d) İlk kamera çerçevesi ve ölçek normalleştirmesi
    Pw = np.array([[1.0, 0, 4], [-1, 1, 5], [0, -1, 3]])
    E1 = np.hstack([np.eye(3), [[0], [0], [-1.0]]])
    E2 = np.hstack([np.eye(3), [[-1.0], [0], [-1.0]]])

    def normallestir(Pw, Es):
        R1, t1 = Es[0][:, :3], Es[0][:, 3]
        P1 = Pw @ R1.T + t1                                    # ilk kameranın çerçevesi
        olcek = np.linalg.norm(P1, axis=1).mean()
        yeni = []
        for E in Es:                                           # E_i' = E_i E_1^{-1}
            R = E[:, :3] @ R1.T
            t = E[:, 3] - R @ t1
            yeni.append(np.hstack([R, (t / olcek)[:, None]]))
        return P1 / olcek, yeni, olcek

    Pn, En, ol = normallestir(Pw, [E1, E2])
    print(f"(d) ilk kamera çerçevesinde noktalar:\n{Pw @ E1[:, :3].T + E1[:, 3]}")
    print(f"    uzaklıklar {np.linalg.norm(Pw @ E1[:, :3].T + E1[:, 3], axis=1)}; ortalama ölçek {ol:.6f}")
    print(f"    normalleştirilmiş noktalar:\n{Pn}\n    kamera 2: R = I, t' = {En[1][:, 3]}")
    Rs = Rotation.from_rotvec([0.4, -0.7, 0.2]).as_matrix()
    s_, t_ = 2.5, np.array([3.0, -1.0, 7.0])                 # sahneye Sim(3): x -> s Rs x + t_
    Pw2 = s_ * Pw @ Rs.T + t_
    Es2 = []
    for E in (E1, E2):                                         # aynı görüntüler: E'(x') = s E(x)
        R = E[:, :3] @ Rs.T
        Es2.append(np.hstack([R, (s_ * E[:, 3] - R @ t_)[:, None]]))
    Pn2, En2, ol2 = normallestir(Pw2, Es2)
    print(f"    sahneye Sim(3) (s = 2.5) uygulanınca: ölçek {ol2:.6f} (= 2.5 x {ol:.6f}); "
          f"normalleştirilmiş nokta farkı {np.abs(Pn2 - Pn).max():.2e}, kamera farkı "
          f"{max(np.abs(a - b).max() for a, b in zip(En, En2)):.2e} (eşik 1e-12)")

    # (e) Güven ağırlıklı kayıp: l(c) = c e - alpha ln c, c = 1 + exp(x) > 1
    alfa = 0.2
    c_izgara = 1 + np.exp(np.linspace(-12, 6, 200001))
    for e in (0.01, 0.1, 0.5):
        l = c_izgara * e - alfa * np.log(c_izgara)
        c_teori = max(alfa / e, 1.0)
        l_teori = c_teori * e - alfa * np.log(c_teori)
        print(f"(e) e = {e:4.2f}: c* = max(alpha/e, 1) = {c_teori:7.4f}, l* = {l_teori:+.6f}; ızgara "
              f"c = {c_izgara[l.argmin()]:7.4f}, l = {l.min():+.6f}")
    print(f"    çok görevli kayıp L = L_kam + L_der + L_nok + 0.05 L_iz; örnek (0.30, 0.12, 0.20, 4.0): "
          f"{0.30 + 0.12 + 0.20 + 0.05 * 4.0:.2f}")

    # ============================================================ 2. Veri
    print(f"\n== 2. Veri: TUM fr1_xyz, {N_KARE} kare ==")
    if not (VERI / "rgb.txt").exists():
        print(f"TUM verisi yok: {VERI}. İndir: https://cvg.cit.tum.de/rgbd/dataset/freiburg1/"
              f"rgbd_dataset_freiburg1_xyz.tgz")
        return
    rgb = [s.split() for s in open(VERI / "rgb.txt") if not s.startswith("#")]
    rgb_t = np.array([float(a) for a, _ in rgb])
    colmap = colmap_images_bin(COLMAP_0025 / "images.bin") if (COLMAP_0025 / "images.bin").exists() else {}
    if colmap:
        ad_t = sorted((float(ad.split("_")[1][:-4]), ad) for ad in colmap)
        aday_t = np.array([a for a, _ in ad_t])
        print(f"Ders 25 COLMAP modeli: {len(colmap)} kayıtlı kare ({COLMAP_0025.relative_to(KOK)})")
    else:
        aday_t = rgb_t
        print("Ders 25 COLMAP modeli yok: kareler rgb.txt'ten eşit aralıkla seçilir; COLMAP karşılaştırması atlanır")
    sec = np.round(np.linspace(0, len(aday_t) - 1, max(N_OLCEK))).astype(int)
    sec_t32 = aday_t[sec]                                      # ölçekleme için 32 kare
    sec_t = aday_t[np.round(np.linspace(0, len(aday_t) - 1, N_KARE)).astype(int)]
    kdir = ARA / "kareler"
    if kdir.exists():
        shutil.rmtree(kdir)
    kdir.mkdir(parents=True)

    def kare_yaz(ts):
        yollar = []
        for t in ts:
            k = int(np.argmin(np.abs(rgb_t - t)))
            bgr = cv2.undistort(cv2.imread(str(VERI / rgb[k][1])), K_TUM, DIST)   # yeni K = K_TUM
            yol = kdir / f"{t:.6f}.png"
            if not yol.exists():
                cv2.imwrite(str(yol), bgr)
            yollar.append(str(yol))
        return yollar

    yollar = kare_yaz(sec_t)
    yollar32 = kare_yaz(sec_t32)
    print(f"seçilen zamanlar: ilk {sec_t[0]:.3f}, son {sec_t[-1]:.3f}, süre {sec_t[-1] - sec_t[0]:.2f} s, "
          f"ortalama aralık {np.diff(sec_t).mean():.2f} s")
    gt_t, gt_R, gt_C = tum_yorunge_oku(VERI / "groundtruth.txt")
    j_gt, ok = en_yakin(sec_t, gt_t)
    print(f"yer gerçeği eşleşmesi {ok.sum()}/{N_KARE}; en büyük zaman farkı {np.abs(gt_t[j_gt] - sec_t).max() * 1e3:.2f} ms")
    G_C, G_R = gt_C[j_gt], gt_R[j_gt]                          # R_wc ve merkez
    yol_uz = np.linalg.norm(np.diff(G_C, axis=0), axis=1).sum()
    print(f"yer gerçeği: 20 kare arası yol {yol_uz:.3f} m; merkezlerin kapsadığı kutu "
          f"{np.ptp(G_C, axis=0).round(3)} m")
    images = load_and_preprocess_images(yollar)               # [S, 3, 392, 518], 0-1
    Hs, Ws = images.shape[-2:]
    print(f"ön işleme: 640x480 -> {Ws}x{Hs} (genişlik 518, yükseklik 14'ün katı); tensör {tuple(images.shape)}")

    # ============================================================ 3. Model
    print("\n== 3. Model ==")
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    yol_w = hf_hub_download("facebook/VGGT-1B", "model.safetensors")
    readme = Path(hf_hub_download("facebook/VGGT-1B", "README.md")).read_text(encoding="utf-8")
    lisans = [s for s in readme.splitlines() if s.startswith("license:")][0]
    model = VGGT()
    eksik = model.load_state_dict(load_file(yol_w), strict=True)
    n_par = sum(p.numel() for p in model.parameters())
    parca = {ad: sum(p.numel() for p in getattr(model, ad).parameters())
             for ad in ("aggregator", "camera_head", "depth_head", "point_head", "track_head")}
    print(f"ağırlık: facebook/VGGT-1B model.safetensors ({os.path.getsize(yol_w) / 1e9:.2f} GB); model kartı {lisans}")
    print(f"yükleme: {eksik}; parametre {n_par / 1e9:.3f} milyar")
    for ad, n in parca.items():
        print(f"   {ad:12s}: {n / 1e6:8.1f} milyon")
    agg = model.aggregator
    print(f"gövde: {len(agg.frame_blocks)} çerçeve + {len(agg.global_blocks)} küresel blok; boyut "
          f"{agg.camera_token.shape[-1]}; kamera belirteci {tuple(agg.camera_token.shape)}, kayıt belirteci "
          f"{tuple(agg.register_token.shape)} (2 = ilk kare / öteki kareler); DPT'ye giden katmanlar "
          f"{sorted(agg.cached_layer_indices)}")
    model.eval()
    model.aggregator.to(torch.bfloat16)                        # gövde bf16, başlıklar fp32
    model.to(cihaz)
    print(f"GPU'da model belleği {torch.cuda.memory_allocated() / 2**30:.2f} GB")

    # ============================================================ 4. İleri geçiş
    print(f"\n== 4. İleri geçiş: {N_KARE} kare ==")
    x = images.to(cihaz)[None]                                 # [1, S, 3, H, W]

    def govde(xx):
        with torch.no_grad():
            return model.aggregator(xx.to(torch.bfloat16))

    def basliklar(liste, ps, xx):
        with torch.no_grad():
            lf = float_liste(liste)
            pe = model.camera_head(lf)
            dep, dconf = model.depth_head(lf, images=xx, patch_start_idx=ps, frames_chunk_size=2)
            pts, pconf = model.point_head(lf, images=xx, patch_start_idx=ps, frames_chunk_size=2)
        return pe, dep, dconf, pts, pconf

    torch.cuda.reset_peak_memory_stats()
    t_g, m_g = gpu_olc(lambda: govde(x))
    liste, ps = govde(x)
    t_h, m_h = gpu_olc(lambda: basliklar(liste, ps, x))
    pe_list, dep, dconf, pts, pconf = basliklar(liste, ps, x)
    print(f"gövde: {t_g:.3f} s, tepe bellek {m_g:.2f} GB; başlıklar (kamera + derinlik + nokta): "
          f"{t_h:.3f} s, tepe {m_h:.2f} GB")
    dolu = [i for i, a in enumerate(liste) if a is not None]
    print(f"ara belirteç listesi: {len(liste)} girdi, dolu olanlar {dolu}; her biri {tuple(liste[dolu[0]].shape)} "
          f"(çerçeve ve küresel çıktı yan yana: 2 x 1024)")
    print(f"pose_enc: {len(pe_list)} yineleme, son {tuple(pe_list[-1].shape)}; derinlik {tuple(dep.shape)}, "
          f"güven {tuple(dconf.shape)}; nokta {tuple(pts.shape)}")
    E_list = [pose_encoding_to_extri_intri(pe, (Hs, Ws))[0][0].double().cpu().numpy() for pe in pe_list]
    E, Kp = (a[0].double().cpu().numpy() for a in pose_encoding_to_extri_intri(pe_list[-1], (Hs, Ws)))
    D = dep[0, ..., 0].double().cpu().numpy()                  # [S, H, W]
    Dc = dconf[0].double().cpu().numpy()
    P_bas = pts[0].double().cpu().numpy()                      # [S, H, W, 3]
    Pc = pconf[0].double().cpu().numpy()
    q = pe_list[-1][0, :, 3:7].double().cpu().numpy()
    print(f"dörtlü normu: en küçük {np.linalg.norm(q, axis=1).min():.4f}, en büyük "
          f"{np.linalg.norm(q, axis=1).max():.4f} (quat_to_mat normalleştirir)")
    print(f"derinlik güveni: en küçük {Dc.min():.3f} (> 1, çünkü 1 + exp), medyan {np.median(Dc):.2f}, "
          f"en büyük {Dc.max():.1f}")

    def donme_acisi(Ra, Rb):
        c = (np.einsum("sij,sij->s", Ra, Rb) - 1) / 2             # iz(Ra^T Rb) = toplam(Ra * Rb)
        return np.degrees(np.arccos(np.clip(c, -1, 1)))

    # Eşdeğişkenlik: kare 2..N karıştırılır, kare 1 yerinde kalır
    perm = np.r_[0, 1 + rng.permutation(N_KARE - 1)]
    ters = np.argsort(perm)
    liste_p, _ = govde(x[:, perm])
    pe_p, dep_p = basliklar(liste_p, ps, x[:, perm])[:2]
    E_p = pose_encoding_to_extri_intri(pe_p[-1], (Hs, Ws))[0][0].double().cpu().numpy()[ters]
    D_p = dep_p[0, ..., 0].double().cpu().numpy()[ters]
    olcek_C = np.linalg.norm(merkez(E) - merkez(E).mean(0), axis=1).mean()
    print(f"eşdeğişkenlik: sıra {perm[:8].tolist()}...; geri sıralanınca dönme farkı en çok "
          f"{donme_acisi(E[:, :, :3], E_p[:, :, :3]).max():.3f} derece, merkez farkı en çok "
          f"{np.abs(merkez(E) - merkez(E_p)).max() / olcek_C:.4f} (yörünge yarıçapına göre), derinlik göreli "
          f"farkı medyan {np.median(np.abs(D_p - D) / D):.4f}")
    perm2 = np.r_[N_KARE - 1, 1:N_KARE - 1, 0]                # ilk ve son kare yer değiştirir
    liste_p, _ = govde(x[:, perm2])
    E_2 = pose_encoding_to_extri_intri(basliklar(liste_p, ps, x[:, perm2])[0][-1], (Hs, Ws))[0][0]
    E_2 = E_2.double().cpu().numpy()[np.argsort(perm2)]
    print(f"ilk kare değişince: eski kare 1'in yeni dönmesi {donme_acisi(E[:1, :, :3], E_2[:1, :, :3])[0]:.3f} "
          f"derece, yeni başvuru (eski kare 20) |R - I| = {np.abs(E_2[-1, :, :3] - np.eye(3)).max():.2e}; "
          f"merkezler başka çerçevede: hizalamasız en büyük fark {np.abs(merkez(E) - merkez(E_2)).max() / olcek_C:.3f}")
    del liste_p, pe_p, dep_p

    # ============================================================ 5. Çıktı denetimi
    print("\n== 5. Çıktı denetimi: ilk kamera, iç parametre, ölçek ==")
    print(f"ilk kamera: |R_1 - I| en çok {np.abs(E[0, :, :3] - np.eye(3)).max():.2e}, |t_1| "
          f"{np.linalg.norm(E[0, :, 3]):.2e} (eşik 1e-2)")
    sx, sy = Ws / 640, Hs / 480
    fx_g, fy_g = K_TUM[0, 0] * sx, K_TUM[1, 1] * sy
    print(f"yeniden boyutlama: sx = {Ws}/640 = {sx:.6f}, sy = {Hs}/480 = {sy:.6f}")
    print(f"gerçek (TUM, ölçekli): fx {fx_g:.2f}, fy {fy_g:.2f}, cx {K_TUM[0, 2] * sx:.2f}, cy {K_TUM[1, 2] * sy:.2f}")
    print(f"VGGT: fx ortalama {Kp[:, 0, 0].mean():.2f} (std {Kp[:, 0, 0].std():.2f}), fy ortalama "
          f"{Kp[:, 1, 1].mean():.2f} (std {Kp[:, 1, 1].std():.2f}); cx = {Kp[0, 0, 2]:.1f}, cy = {Kp[0, 1, 2]:.1f} (sabit, merkez)")
    hata_f = 100 * abs(np.r_[Kp[:, 0, 0], Kp[:, 1, 1]].mean() / ((fx_g + fy_g) / 2) - 1)
    print(f"odak göreli hatası %{hata_f:.2f} (eşik %10); asal nokta varsayım hatası "
          f"({Ws / 2 - K_TUM[0, 2] * sx:+.2f}, {Hs / 2 - K_TUM[1, 2] * sy:+.2f}) piksel")
    P_dk = unproject_depth_map_to_point_map(D[..., None], E, Kp)   # derinlik + kamera
    print(f"ölçek: nokta başlığında ortalama ||P|| = {np.linalg.norm(P_bas, axis=-1).mean():.4f}; "
          f"derinlik + kamerada {np.linalg.norm(P_dk, axis=-1).mean():.4f} (eğitimde yer gerçeği 1'e normalleştirilir)")
    fark0 = np.linalg.norm(P_bas[0] - P_dk[0], axis=-1) / np.linalg.norm(P_dk[0], axis=-1)
    print(f"kare 1'de (kamera = dünya) iki yolun göreli farkı: medyan {np.median(fark0):.4f}, "
          f"%90 {np.percentile(fark0, 90):.4f}")

    # ============================================================ 7 (önce). Yörünge, ATE
    # Hizalama 6. bölümde de kullanılır; bu yüzden önce hesaplanır, 7. başlıkta yazdırılır.
    C_v = merkez(E)
    ate_v, e_v, (s_v, R_v, t_v) = ate_rmse(C_v, G_C)

    # ============================================================ 6. Fazla tahmin
    print("\n== 6. Fazla tahmin: derinlik + kamera ile nokta başlığı ==")
    dl, ok_d = en_yakin(sec_t, np.array([float(a) for a, _ in
                                         (s.split() for s in open(VERI / "depth.txt") if not s.startswith("#"))]))
    d_ad = [s.split()[1] for s in open(VERI / "depth.txt") if not s.startswith("#")]
    fxd, fyd, cxd, cyd = K_DERINLIK
    gt_bulut = []
    for i in range(N_KARE):
        z = cv2.imread(str(VERI / d_ad[dl[i]]), cv2.IMREAD_UNCHANGED).astype(np.float64) / 5000.0
        vv, uu = np.mgrid[0:480:4, 0:640:4]
        zz = z[::4, ::4]
        m = zz > 0
        Xc = np.stack([(uu[m] - cxd) / fxd * zz[m], (vv[m] - cyd) / fyd * zz[m], zz[m]], 1)
        gt_bulut.append(Xc @ G_R[i].T + G_C[i])               # kamera -> dünya (mocap)
    gt_bulut = np.concatenate(gt_bulut)
    gt_bulut = gt_bulut[rng.choice(len(gt_bulut), min(100000, len(gt_bulut)), replace=False)]
    agac_gt = cKDTree(gt_bulut)
    print(f"yer gerçeği bulutu: TUM derinliği (eşleşme {ok_d.sum()}/{N_KARE}), 4 pikselde bir, "
          f"{len(gt_bulut)} nokta; hizalama: yörüngeden Sim(3), s = {s_v:.4f}")
    sonuc6 = {}
    for ad, Pp in (("nokta başlığı", P_bas), ("derinlik + kamera", P_dk)):
        A = Pp.reshape(-1, 3)
        A = A[rng.choice(len(A), 100000, replace=False)]
        A = s_v * A @ R_v.T + t_v
        acc = agac_gt.query(A)[0]
        comp = cKDTree(A).query(gt_bulut)[0]
        sonuc6[ad] = (acc.mean(), comp.mean())
        print(f"   {ad:18s}: doğruluk (Acc) {100 * acc.mean():.2f} cm, tamlık (Comp) {100 * comp.mean():.2f} cm, "
              f"genel {50 * (acc.mean() + comp.mean()):.2f} cm; Acc medyanı {100 * np.median(acc):.2f} cm")
    g_n = sum(sonuc6["nokta başlığı"]) / 2
    g_d = sum(sonuc6["derinlik + kamera"]) / 2
    print(f"derinlik + kamera daha iyi mi (genel): {g_d < g_n} ({100 * g_d:.2f} < {100 * g_n:.2f} cm)")

    # ============================================================ 7. Yörünge
    print("\n== 7. Yörünge ve ATE ==")
    print(f"VGGT -> yer gerçeği: ATE RMSE {100 * ate_v:.2f} cm, en büyük {100 * e_v.max():.2f} cm, ölçek s = "
          f"{s_v:.4f} m/birim (eşik ATE < 5 cm)")
    for k, Ek in enumerate(E_list):
        print(f"   kamera başlığı yineleme {k + 1}: ATE {100 * ate_rmse(merkez(Ek), G_C)[0]:.2f} cm")
    sonuc7 = {"VGGT": (C_v, ate_v)}
    if colmap:
        ad_map = {round(float(a.split('_')[1][:-4]), 6): a for a in colmap}
        Ec = []
        for t in sec_t:
            qw, qx, qy, qz = colmap[ad_map[round(t, 6)]][0]
            Ec.append(np.hstack([Rotation.from_quat([qx, qy, qz, qw]).as_matrix(),
                                 colmap[ad_map[round(t, 6)]][1][:, None]]))
        C_c = merkez(np.array(Ec))
        ate_c = ate_rmse(C_c, G_C)[0]
        ate_vc, _, (s_vc, _, _) = ate_rmse(C_v, C_c)
        sonuc7["COLMAP (Ders 25)"] = (C_c, ate_c)
        print(f"COLMAP (Ders 25, aynı 20 kare) -> yer gerçeği: ATE RMSE {100 * ate_c:.2f} cm")
        print(f"VGGT -> COLMAP: ATE RMSE {ate_vc:.4f} COLMAP birimi (COLMAP yolu "
              f"{np.linalg.norm(np.diff(C_c, axis=0), axis=1).sum():.3f} birim); ölçek {s_vc:.3f}")

    # ============================================================ 8. İz başlığı ve demet ayarı
    print("\n== 8. İz başlığı ve demet ayarı ==")
    adim = 24
    vq, uq = np.mgrid[adim // 2:Hs:adim, adim // 2:Ws:adim]
    qp = np.stack([uq.ravel(), vq.ravel()], 1).astype(np.float32)     # kare 1'de sorgu (x, y)
    with torch.no_grad():
        lf = float_liste(liste)
        del liste                                              # gövde ve ara listesi bu bölümde gerekmez (6 GB sınırı)
        model.aggregator.to("cpu")
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        # TrackHead.forward = öznitelik DPT'si + izleyici; bellek için kare parçalı DPT, sonra izleyici
        fmap = model.track_head.feature_extractor(lf, x, ps, frames_chunk_size=2)
        del lf
        izl, vis, conf = model.track_head.tracker(query_points=torch.from_numpy(qp).to(cihaz)[None],
                                                  fmaps=fmap, iters=model.track_head.iters)
        torch.cuda.synchronize()
        t_iz = time.perf_counter() - t0
        m_iz = torch.cuda.max_memory_allocated() / 2**30
        TEPE[0] = max(TEPE[0], m_iz)
    iz = izl[-1][0].double().cpu().numpy()                    # [S, J, 2]
    np.savez_compressed(ARA / "0032_tahmin.npz", E=E, Kp=Kp, D=D, Dc=Dc, P_bas=P_bas, iz=iz,
                        vis=vis[0].double().cpu().numpy(), sec_t=sec_t)   # yalnız hata ayıklama için
    vis = vis[0].double().cpu().numpy()
    conf = conf[0].double().cpu().numpy()
    print(f"iz öznitelikleri T_i: {tuple(fmap.shape)} (B, S, C, H/2, W/2); sorgu {len(qp)} nokta "
          f"({adim} piksel ızgara, kare 1); süre {t_iz:.3f} s, tepe bellek {m_iz:.2f} GB; {len(izl)} yineleme")
    print(f"kare 1'de iz = sorgu mu: en büyük sapma {np.abs(iz[0] - qp).max():.3f} piksel")
    # başlangıç 3B noktalar: kare 1 derinliğinden (kamera 1 = dünya)
    ui, vi = qp[:, 0].astype(int), qp[:, 1].astype(int)
    X0 = P_dk[0, vi, ui]

    def izdus(Rv, tv, Kk, X):
        xc = X @ Rv.T + tv
        return (xc[:, :2] / xc[:, 2:3]) * np.diag(Kk)[:2] + Kk[:2, 2], xc[:, 2]

    gozlem = []                                               # (kare, nokta, u, v)
    for i in range(N_KARE):
        pr, z = izdus(E[i, :, :3], E[i, :, 3], Kp[i], X0)
        r = np.linalg.norm(pr - iz[i], axis=1)
        m = (vis[i] > 0.2) & (z > 0) & (r < 8.0)
        for jj in np.where(m)[0]:
            gozlem.append((i, jj, iz[i, jj, 0], iz[i, jj, 1]))
    gozlem = np.array(gozlem)
    say = np.bincount(gozlem[:, 1].astype(int), minlength=len(qp))
    iyi = np.where(say >= 3)[0]
    gozlem = gozlem[np.isin(gozlem[:, 1], iyi)]
    yeni_no = -np.ones(len(qp), int)
    yeni_no[iyi] = np.arange(len(iyi))
    gi, gj = gozlem[:, 0].astype(int), yeni_no[gozlem[:, 1].astype(int)]
    obs = gozlem[:, 2:4]
    print(f"gözlem: görünürlük > 0.2, önde, ilk yeniden izdüşüm < 8 piksel; {len(iyi)} nokta (>= 3 gözlem), "
          f"{len(obs)} gözlem; nokta başına ortalama {len(obs) / len(iyi):.1f} kare")
    n_kam = N_KARE - 1                                         # kare 1 VGGT'deki gibi sabit (ayar serbestliği)
    rv0 = Rotation.from_matrix(E[1:, :, :3]).as_rotvec()
    x0 = np.concatenate([np.hstack([rv0, E[1:, :, 3]]).ravel(), X0[iyi].ravel()])

    def artik(xx):
        kam = xx[:6 * n_kam].reshape(n_kam, 6)
        X = xx[6 * n_kam:].reshape(-1, 3)
        Rk = np.concatenate([E[:1, :, :3], Rotation.from_rotvec(kam[:, :3]).as_matrix()])
        tk = np.concatenate([E[:1, :, 3], kam[:, 3:]])
        xc = np.einsum("nij,nj->ni", Rk[gi], X[gj]) + tk[gi]
        f = np.stack([Kp[gi, 0, 0], Kp[gi, 1, 1]], 1)
        c = Kp[gi, :2, 2]
        return ((xc[:, :2] / xc[:, 2:3]) * f + c - obs).ravel()

    A = lil_matrix((2 * len(obs), len(x0)), dtype=int)
    for k in range(len(obs)):
        if gi[k] > 0:
            A[2 * k:2 * k + 2, 6 * (gi[k] - 1):6 * gi[k]] = 1
        A[2 * k:2 * k + 2, 6 * n_kam + 3 * gj[k]:6 * n_kam + 3 * gj[k] + 3] = 1
    r0 = np.linalg.norm(artik(x0).reshape(-1, 2), axis=1)
    t0 = time.perf_counter()
    cozum = least_squares(artik, x0, jac_sparsity=A, loss="huber", f_scale=1.0, x_scale="jac",
                          method="trf", max_nfev=200)
    t_ba = time.perf_counter() - t0
    r1 = np.linalg.norm(cozum.fun.reshape(-1, 2), axis=1)
    print(f"demet ayarı: parametre {len(x0)} ({n_kam} kamera x 6 + {len(iyi)} nokta x 3), artık {2 * len(obs)}; "
          f"Jacobian dolu oranı {A.nnz / (A.shape[0] * A.shape[1]):.5f}")
    print(f"   {cozum.nfev} değerlendirme, {t_ba:.2f} s, durum {cozum.status}")
    print(f"   yeniden izdüşüm hatası (piksel, {Ws}x{Hs}): önce ortalama {r0.mean():.3f}, medyan {np.median(r0):.3f}; "
          f"sonra ortalama {r1.mean():.3f}, medyan {np.median(r1):.3f}")
    kam = cozum.x[:6 * n_kam].reshape(n_kam, 6)
    E_ba = E.copy()
    E_ba[1:, :, :3] = Rotation.from_rotvec(kam[:, :3]).as_matrix()
    E_ba[1:, :, 3] = kam[:, 3:]
    X_ba = cozum.x[6 * n_kam:].reshape(-1, 3)
    C_ba = merkez(E_ba)
    ate_ba = ate_rmse(C_ba, G_C)[0]
    sonuc7["VGGT + demet ayarı"] = (C_ba, ate_ba)
    print(f"ATE: VGGT {100 * ate_v:.2f} cm -> VGGT + demet ayarı {100 * ate_ba:.2f} cm "
          f"(azaldı mı: {ate_ba < ate_v})")

    # ============================================================ 9. COLMAP biçimi
    print("\n== 9. COLMAP metin biçimi ==")
    cdir = ARA / "colmap_txt"
    if cdir.exists():
        shutil.rmtree(cdir)
    cdir.mkdir(parents=True)
    ox, oy = 640 / Ws, 480 / Hs                               # 518x392 -> 640x480
    with open(cdir / "cameras.txt", "w") as fh:
        fh.write("# CAMERA_ID MODEL WIDTH HEIGHT PARAMS[fx fy cx cy]\n")
        for i in range(N_KARE):
            fh.write(f"{i + 1} PINHOLE 640 480 {Kp[i, 0, 0] * ox:.9f} {Kp[i, 1, 1] * oy:.9f} "
                     f"{Kp[i, 0, 2] * ox:.9f} {Kp[i, 1, 2] * oy:.9f}\n")
    satir2 = {i: [] for i in range(N_KARE)}                   # kare -> [(x, y, nokta_id)]
    iz_el = {j: [] for j in range(len(iyi))}                  # nokta -> [(kare_id, 2B sıra)]
    for k in range(len(obs)):
        i, j = gi[k], gj[k]
        iz_el[j].append((i + 1, len(satir2[i])))
        satir2[i].append((obs[k, 0] * ox, obs[k, 1] * oy, j + 1))
    with open(cdir / "images.txt", "w") as fh:
        fh.write("# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME\n# POINTS2D[] as (X, Y, POINT3D_ID)\n")
        for i in range(N_KARE):
            qx_, qy_, qz_, qw_ = Rotation.from_matrix(E_ba[i, :, :3]).as_quat()      # SciPy: xyzw
            tx, ty, tz = E_ba[i, :, 3]
            fh.write(f"{i + 1} {qw_:.12f} {qx_:.12f} {qy_:.12f} {qz_:.12f} {tx:.12f} {ty:.12f} {tz:.12f} "
                     f"{i + 1} {sec_t[i]:.6f}.png\n")
            fh.write(" ".join(f"{a:.9f} {b:.9f} {c}" for a, b, c in satir2[i]) + "\n")
    beklenen = np.hypot(cozum.fun.reshape(-1, 2)[:, 0] * ox, cozum.fun.reshape(-1, 2)[:, 1] * oy)
    with open(cdir / "points3D.txt", "w") as fh:
        fh.write("# POINT3D_ID X Y Z R G B ERROR TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        renk = (images[0].permute(1, 2, 0).numpy() * 255).astype(int)
        for j in range(len(iyi)):
            r_, g_, b_ = renk[vi[iyi[j]], ui[iyi[j]]]
            hata = beklenen[gj == j].mean()
            fh.write(f"{j + 1} {X_ba[j, 0]:.12f} {X_ba[j, 1]:.12f} {X_ba[j, 2]:.12f} {r_} {g_} {b_} {hata:.6f} "
                     + " ".join(f"{a} {b}" for a, b in iz_el[j]) + "\n")
    # geri oku ve denetle
    kam_oku = {int(s.split()[0]): np.array(s.split()[4:], float)
               for s in open(cdir / "cameras.txt") if not s.startswith("#")}
    sat = [s for s in open(cdir / "images.txt") if not s.startswith("#")]
    nok_oku = {int(s.split()[0]): np.array(s.split()[1:4], float)
               for s in open(cdir / "points3D.txt") if not s.startswith("#")}
    e_oku, n_oku, r_fark = [], [], 0.0
    for k in range(0, len(sat), 2):
        a = sat[k].split()
        iid, qv, tv = int(a[0]), np.array(a[1:5], float), np.array(a[5:8], float)
        Rr = Rotation.from_quat([qv[1], qv[2], qv[3], qv[0]]).as_matrix()
        r_fark = max(r_fark, np.abs(Rr - E_ba[iid - 1, :, :3]).max())
        fx_, fy_, cx_, cy_ = kam_oku[int(a[8])]
        b = sat[k + 1].split()
        for m in range(0, len(b), 3):
            X = nok_oku[int(b[m + 2])]
            xc = Rr @ X + tv
            e_oku.append(np.hypot(fx_ * xc[0] / xc[2] + cx_ - float(b[m]), fy_ * xc[1] / xc[2] + cy_ - float(b[m + 1])))
            n_oku.append(int(b[m + 2]))
    e_oku, n_oku = np.array(e_oku), np.array(n_oku)
    nokta_ort = np.bincount(n_oku, e_oku)[1:] / np.bincount(n_oku)[1:]
    print(f"yazıldı: {cdir.relative_to(KOK)} (cameras.txt {N_KARE}, images.txt {N_KARE}, points3D.txt {len(iyi)})")
    print(f"geri okuma: dörtlüden R farkı en çok {r_fark:.2e}; 640x480'de gözlem başına ortalama yeniden "
          f"izdüşüm {e_oku.mean():.6f} piksel; BA artığından beklenen {beklenen.mean():.6f}; fark "
          f"{abs(e_oku.mean() - beklenen.mean()):.2e} (eşik 1e-6)")
    print(f"nokta başına ortalamaların ortalaması (COLMAP'in tanımı): {nokta_ort.mean():.6f} piksel")
    kod_pc = ("import pycolmap,sys;r=pycolmap.Reconstruction();r.read_text(sys.argv[1]);"
              "r.update_point_3d_errors();"
              "print(f'pycolmap {pycolmap.__version__}: {r.num_reg_images()} kayıtlı görüntü, '"
              "f'{r.num_points3D()} nokta, gözlem {r.compute_num_observations()}, '"
              "f'ortalama yeniden izdüşüm {r.compute_mean_reprojection_error():.6f} piksel')")
    if CPU_PY.exists():
        pc = subprocess.run([str(CPU_PY), "-c", kod_pc, str(cdir)], capture_output=True, text=True,
                            encoding="utf-8")
        print((pc.stdout or pc.stderr).strip().splitlines()[-1])
    else:
        print("pycolmap ortamı yok; denetim atlandı")

    # ============================================================ 10. Ölçeklenme
    print("\n== 10. Görüntü sayısıyla süre ve bellek (yalnız gövde, bf16) ==")
    del fmap, izl, pe_list, dep, dconf, pts, pconf
    model.aggregator.to(cihaz)                                 # gövde geri GPU'ya
    torch.cuda.empty_cache()
    img32 = load_and_preprocess_images(yollar32).to(cihaz)[None]
    olcek_tab = []
    for N in N_OLCEK:
        torch.cuda.empty_cache()
        t_n, m_n = gpu_olc(lambda: govde(img32[:, :N]))
        olcek_tab.append((N, t_n, m_n))
        print(f"   N = {N:2d}: {t_n:.3f} s, {t_n / N * 1e3:6.1f} ms/kare, tepe bellek {m_n:.2f} GB "
              f"(ağırlık dahil); belirteç N K = {N * K_bel}")
        if m_n > BELLEK_SINIR_GB - 0.5:
            print(f"   tepe bellek {BELLEK_SINIR_GB - 0.5:.1f} GB'ı aştı; daha büyük N denenmedi")
            break
    ot = np.array(olcek_tab)
    a2, a1, a0 = np.polyfit(ot[:, 0], ot[:, 1], 2)
    b1, b0 = np.polyfit(ot[:, 0], ot[:, 2], 1)
    print(f"süre uydurma t(N) = {a2:.2e} N^2 + {a1:.2e} N + {a0:.2e} s; bellek m(N) = {b1:.4f} N + {b0:.3f} GB")
    print(f"makale Tablo 9 (H100, 336x518, gövde): N = 20 -> 0.31 s, 5.58 GB; N = 1 -> 0.04 s, 1.88 GB")

    # ============================================================ 11. Şekiller
    print("\n== 11. Şekiller ==")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    for ad, (Cc, ate), renk_, isaret in zip(sonuc7, sonuc7.values(), ("tab:blue", "tab:orange", "tab:green"),
                                             ("o", "s", "^")):
        s, R, t = umeyama(Cc, G_C)
        Ch = s * Cc @ R.T + t
        for k_, (a_, b_) in enumerate(((0, 1), (0, 2))):
            ax[k_].plot(Ch[:, a_], Ch[:, b_], marker=isaret, ms=4, lw=1, color=renk_,
                        label=f"{ad}: ATE {100 * ate:.2f} cm")
    for k_, (a_, b_) in enumerate(((0, 1), (0, 2))):
        ax[k_].plot(G_C[:, a_], G_C[:, b_], "k--", lw=1.5, label="yer gerçeği")
        ax[k_].set_xlabel("xyz"[a_] + " (m)")
        ax[k_].set_ylabel("xyz"[b_] + " (m)")
        ax[k_].set_aspect("equal", adjustable="datalim")
        ax[k_].grid(alpha=0.3)
    ax[0].set_title("Üstten (x-y), Sim(3) hizalı")
    ax[1].set_title("Yandan (x-z)")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "0032_yorunge.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(1, 4, figsize=(14, 3.2))
    ax[0].imshow(images[0].permute(1, 2, 0).numpy())
    ax[0].set_title("kare 1 (518x392)")
    im1 = ax[1].imshow(D[0], cmap="viridis")
    ax[1].set_title("derinlik (birim: normalleştirilmiş)")
    fig.colorbar(im1, ax=ax[1], fraction=0.046)
    im2 = ax[2].imshow(np.log(Dc[0]), cmap="magma")
    ax[2].set_title("ln(derinlik güveni)")
    fig.colorbar(im2, ax=ax[2], fraction=0.046)
    im3 = ax[3].imshow(np.linalg.norm(P_bas[N_KARE - 1] - P_dk[N_KARE - 1], axis=-1), cmap="inferno", vmax=0.1)
    ax[3].set_title(f"kare {N_KARE}: |P_baş - P_der+kam|")
    fig.colorbar(im3, ax=ax[3], fraction=0.046)
    for a_ in ax:
        a_.axis("off")
    fig.tight_layout()
    fig.savefig(CIKTI / "0032_derinlik.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].imshow(images[0].permute(1, 2, 0).numpy())
    ax[0].scatter(qp[iyi, 0], qp[iyi, 1], s=6, c="yellow")
    ax[0].set_title(f"kare 1: {len(iyi)} sorgu noktası")
    son = N_KARE - 1
    ax[1].imshow(images[son].permute(1, 2, 0).numpy())
    g = vis[son, iyi] > 0.2
    ax[1].scatter(iz[son, iyi[g], 0], iz[son, iyi[g], 1], s=6, c="yellow")
    for jj in iyi[g][::3]:
        ax[1].plot(iz[:, jj, 0], iz[:, jj, 1], lw=0.6, color="cyan", alpha=0.7)
    ax[1].set_title(f"kare {N_KARE}: izler (görünür {g.sum()})")
    for a_ in ax:
        a_.axis("off")
    fig.tight_layout()
    fig.savefig(CIKTI / "0032_izler.png", dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    tab9 = np.array([[1, 0.04, 1.88], [2, 0.05, 2.07], [4, 0.07, 2.45], [8, 0.11, 3.23], [10, 0.14, 3.63],
                     [20, 0.31, 5.58], [50, 1.04, 11.41]])
    ax[0].plot(ot[:, 0], ot[:, 1], "o-", label="bu makine (RTX 5070 Ti, 518x392, bf16)")
    ax[0].plot(tab9[:, 0], tab9[:, 1], "s--", label="makale Tablo 9 (H100, 336x518)")
    ax[0].set_xlabel("kare sayısı N")
    ax[0].set_ylabel("gövde süresi (s)")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    ax[1].plot(ot[:, 0], ot[:, 2], "o-", label="bu makine")
    ax[1].plot(tab9[:, 0], tab9[:, 2], "s--", label="makale Tablo 9")
    ax[1].axhline(BELLEK_SINIR_GB, color="r", lw=0.8, ls=":")
    ax[1].set_xlabel("kare sayısı N")
    ax[1].set_ylabel("tepe GPU belleği (GB)")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CIKTI / "0032_olcekleme.png", dpi=110)
    plt.close(fig)
    print("şekiller: 0032_yorunge.png, 0032_derinlik.png, 0032_izler.png, 0032_olcekleme.png")
    print(f"GPU tepe bellek (bütün ölçümlerin en büyüğü): {TEPE[0]:.2f} GB")
    print(f"toplam süre {time.perf_counter() - t_bas:.1f} s")


if __name__ == "__main__":
    main()
