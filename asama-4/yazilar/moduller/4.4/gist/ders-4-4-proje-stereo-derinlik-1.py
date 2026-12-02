"""Ders 0020 — Proje: kendi kamera çiftinde stereo derinlik.

Bölümler:
  1. Elle örnek: Z = fB/d, derinlik hatası, taban çizgisi aralığı, montaj ve eş zaman hatası,
     RMS tanımı, Q matrisi, SGBM'in 16 katlı çıktısı, harita belleği, FPS
  2. Taban çizgisi seçimi tablosu (hedef derinlik aralığına göre)
  3. Eş zamanlı yakalama: zaman damgası kaydı ve en yakın eşleme benzetimi
  4. Tek tek kalibrasyon ve stereo kalibrasyon; RMS'nin elle yeniden hesabı
  5. Düzeltme: stereoRectify, haritaların bir kez hesaplanıp kaydedilmesi, satır hizası
  6. SGBM ile disparite ve derinlik; reprojectImageTo3D ile karşılaştırma
  7. Bilinen uzaklıkta derinlik doğrulaması (satranç tahtası, birim: kare)
  8. Uçtan uca FPS ve aşama süreleri (kayıtlı karelerle)
  9. Çözünürlük ve disparite aralığının FPS'e etkisi; README tablosu
 10. Canlı derinlik betiğinin kuru denemesi (kamera yerine görüntü dizisi)

Bu makinede kamera yok. Bu derste kamera karesi yerine OpenCV örnek görüntüleri kullanılır:
left01..14.jpg / right01..14.jpg (satranç tahtası, 9x6 iç köşe) ve aloeL/R.jpg.
canli_derinlik() gerçek kamera içindir; "--canli" bayrağıyla çalışır. Burada çalıştırılmadı.
Süreler bu makineye özgüdür. Yalnız CPU.
"""
import csv
import math
import platform
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri" / "opencv"
ADRES = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"
TAHTA = (9, 6)                             # iç köşe sayısı (sütun, satır)
CIFTLER = [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14]   # left10/right10 yok
HARITA_DOSYASI = CIKTI / "0020_duzeltme_haritalari.npz"
np.set_printoptions(precision=4, suppress=True)
sys.stdout.reconfigure(encoding="utf-8")     # Windows konsolunda Türkçe harf
rng = np.random.default_rng(0)             # tohum sabit


def baslik(s):
    print()
    print(f"== {s} ==")


def olc(f, isinma=3, tekrar=30):
    """Isınma, sonra tekrarlı ölçüm; ms dizisi döndürür."""
    for _ in range(isinma):
        f()
    t = np.empty(tekrar)
    for i in range(tekrar):
        b = time.perf_counter_ns()
        f()
        t[i] = (time.perf_counter_ns() - b) / 1e6
    return t


def ozet(t):
    return float(np.median(t)), float(np.percentile(t, 95))


def dosya_denetle(adlar):
    eksik = [a for a in adlar if not (VERI / a).exists()]
    if eksik:
        print("Eksik dosya. İndir ve", VERI, "altına koy:")
        for a in eksik:
            print("  ", ADRES + a)
        sys.exit(1)


def gri_oku(ad):
    return cv2.imread(str(VERI / ad), cv2.IMREAD_GRAYSCALE)


def tahta_noktalari():
    """Satranç tahtası köşelerinin 3B koordinatı; birim: bir kare."""
    p = np.zeros((TAHTA[0] * TAHTA[1], 3), np.float32)
    p[:, :2] = np.mgrid[0:TAHTA[0], 0:TAHTA[1]].T.reshape(-1, 2)
    return p


def kose_bul(gri):
    ok, k = cv2.findChessboardCorners(gri, TAHTA,
                                      cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None
    olcut = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    k = cv2.cornerSubPix(gri, k, (11, 11), (-1, -1), olcut)
    return k.reshape(-1, 1, 2).astype(np.float32)   # OpenCV 5 (N, 2) döndürür; (N, 1, 2) yap


def sgbm_kur(num_disp, blok=5, min_disp=0):
    """SGBM; P1, P2 OpenCV örneğindeki gibi 8·cn·blok² ve 32·cn·blok² (cn = 1, gri)."""
    return cv2.StereoSGBM_create(
        minDisparity=min_disp, numDisparities=num_disp, blockSize=blok,
        P1=8 * blok * blok, P2=32 * blok * blok,
        disp12MaxDiff=1, uniquenessRatio=10,
        speckleWindowSize=100, speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)


def derinlik(disp16, f, B):
    """SGBM çıktısı (int16, 16 kat) → derinlik. Geçersiz piksel NaN."""
    d = disp16.astype(np.float32) / 16.0
    Z = np.full(d.shape, np.nan, np.float32)
    gecerli = d > 0                           # geçersiz kod -1; d = 0 sonsuz derinlik
    Z[gecerli] = (f * B) / d[gecerli]
    return Z, gecerli


# ---------------------------------------------------------------------------
# Canlı derinlik betiği (gerçek kamera çifti için). Bu makinede kamera yok:
# 10. bölüm aynı fonksiyonu kamera yerine görüntü dizisiyle kuru dener.
# ---------------------------------------------------------------------------
def canli_derinlik(kaynak_sol, kaynak_sag, harita_yolu, kayit_yolu, en_cok_kare=None,
                   goster=True, num_disp=64, tolerans_ms=5.0):
    """İki VideoCapture'dan eş zamanlı kare al, düzelt, SGBM, derinlik; zaman damgası kaydet.

    kaynak_sol/kaynak_sag: kamera numarası (0, 1), RTSP adresi ya da görüntü dizisi deseni.
    tolerans_ms: |t_sol - t_sag| bundan büyükse çift kabul edilmez: derinlik yine hesaplanır
    (süreler karşılaştırılabilir kalsın), ama orta_Z alanına NaN yazılır; kabul bayrağı 0.
    yakalama_ms grab beklemesini, retrieve'i ve gri dönüşümü kapsar; toplam_ms döngü başından
    derinliğin sonuna kadardır.
    """
    h = np.load(harita_yolu)
    m1x, m1y, m2x, m2y = h["m1x"], h["m1y"], h["m2x"], h["m2y"]
    f, B = float(h["f"]), float(h["B"])
    boyut = tuple(int(v) for v in h["boyut"])          # (W, H)
    sol, sag = cv2.VideoCapture(kaynak_sol), cv2.VideoCapture(kaynak_sag)
    for cap in (sol, sag):
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)            # destekleyen arka uçta eski kare birikmez
    sgbm = sgbm_kur(num_disp)
    dL = np.empty((boyut[1], boyut[0]), np.uint8)     # tamponlar bir kez ayrılır
    dR = np.empty_like(dL)
    satirlar, n = [], 0
    try:
        while en_cok_kare is None or n < en_cok_kare:
            # 1) yakalama: önce ikisine de grab (yalnız kareyi kilitler, çözmez), sonra retrieve
            t0 = time.perf_counter_ns()                  # grab kameranın sonraki karesini bekler
            ok1 = sol.grab()
            t_sol = time.perf_counter_ns()
            ok2 = sag.grab()
            t_sag = time.perf_counter_ns()
            if not (ok1 and ok2):
                break
            _, kL = sol.retrieve()
            _, kR = sag.retrieve()
            gL = cv2.cvtColor(kL, cv2.COLOR_BGR2GRAY) if kL.ndim == 3 else kL
            gR = cv2.cvtColor(kR, cv2.COLOR_BGR2GRAY) if kR.ndim == 3 else kR
            t1 = time.perf_counter_ns()
            if gL.shape[::-1] != boyut or gR.shape[::-1] != boyut:
                raise ValueError(f"kare boyu {gL.shape[::-1]}, kalibrasyon boyu {boyut}")
            dt_ms = (t_sag - t_sol) / 1e6
            # 2) düzeltme: haritalar diskten geldi; her karede yalnız remap
            cv2.remap(gL, m1x, m1y, cv2.INTER_LINEAR, dst=dL)
            cv2.remap(gR, m2x, m2y, cv2.INTER_LINEAR, dst=dR)
            t2 = time.perf_counter_ns()
            # 3) eşleme
            disp16 = sgbm.compute(dL, dR)
            t3 = time.perf_counter_ns()
            # 4) derinlik
            Z, gecerli = derinlik(disp16, f, B)
            t4 = time.perf_counter_ns()
            kabul = abs(dt_ms) <= tolerans_ms
            orta = Z[boyut[1] // 2, boyut[0] // 2] if kabul else np.nan   # kabul yoksa derinlik kullanılmaz
            satirlar.append([n, t_sol, t_sag, f"{dt_ms:.3f}", int(kabul),
                             f"{(t1 - t0) / 1e6:.3f}", f"{(t2 - t1) / 1e6:.3f}",
                             f"{(t3 - t2) / 1e6:.3f}", f"{(t4 - t3) / 1e6:.3f}",
                             f"{1 - gecerli.mean():.4f}", f"{orta:.3f}", f"{(t4 - t0) / 1e6:.3f}"])
            if goster:
                g = cv2.normalize(disp16, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)
                cv2.imshow("disparite", cv2.applyColorMap(g, cv2.COLORMAP_TURBO))
                if cv2.waitKey(1) == 27:                     # Esc ile çık
                    break
            n += 1
    finally:
        sol.release()
        sag.release()
        if goster:
            cv2.destroyAllWindows()
    with open(kayit_yolu, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["kare", "t_sol_ns", "t_sag_ns", "dt_ms", "kabul", "yakalama_ms",
                    "duzeltme_ms", "esleme_ms", "derinlik_ms", "gecersiz_oran", "orta_Z", "toplam_ms"])
        w.writerows(satirlar)
    return satirlar


def main():
    dosya_denetle([f"left{i:02d}.jpg" for i in CIFTLER] + [f"right{i:02d}.jpg" for i in CIFTLER]
                  + ["aloeL.jpg", "aloeR.jpg", "left_intrinsics.yml"])
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, OpenCV {cv2.__version__}, "
          f"OpenCV iş parçacığı {cv2.getNumThreads()}")

    # ------------------------------------------------------------------
    baslik("1. Elle örnek")
    f, B, Z = 500.0, 0.10, 2.0
    d = f * B / Z
    print(f"d = fB/Z = {f}*{B}/{Z} = {d:.3f} px")
    dd = 0.25
    print(f"dZ ~ Z^2*dd/(fB) = {Z**2 * dd / (f * B):.4f} m ({100 * Z * dd / (f * B):.2f} %); "
          f"tam: fB/(d-0.25) = {f*B/(d-dd):.4f}, fB/(d+0.25) = {f*B/(d+dd):.4f}")
    Zmin, Zmax, e, W = 0.5, 3.0, 0.02, 640
    Bmin = Zmax * dd / (f * e)
    Bmax = 128 * Zmin / f
    print(f"B_min = Zmax*dd/(f*e) = {Bmin:.4f} m; B_max = 128*Zmin/f = {Bmax:.4f} m")
    dmin, dmax = f * 0.1 / Zmax, f * 0.1 / Zmin
    nd = int(math.ceil((dmax + 1) / 16) * 16)
    print(f"B = 0.10: d aralığı [{dmin:.3f}, {dmax:.3f}] px; numDisparities = {nd}; "
          f"Zmin'de ortak görüş (W-d)/W = {(W - dmax) / W:.4f}")
    delta = math.radians(0.1)
    fd = f * delta
    for Zt in (3.0, 0.5):
        dt = f * 0.1 / Zt
        Zp = f * 0.1 / (dt + fd)
        print(f"sapma 0.1 derece: f*delta = {fd:.4f} px; Z = {Zt}: d = {dt:.3f}, "
              f"Z' = {Zp:.4f} m, hata = {100 * (Zp - Zt) / Zt:.2f} %")
    v, dtt = 1.5, 0.010
    print(f"eş zaman: v*dt/B = {v * dtt / 0.1:.4f}; Z'/Z = 1/(1 - v*dt/B) = {1 / (1 - v * dtt / 0.1):.4f}")
    # Eş zaman formülünü sentetik izdüşümle doğrula
    X0, Zn = 0.3, 2.0
    xL = f * X0 / Zn
    xR = f * (X0 + v * dtt - 0.1) / Zn       # sağ kamera +B'de; nesne dt sonra v*dt ilerlemiş
    Zh = f * 0.1 / (xL - xR)
    print(f"  sentetik: xL = {xL:.3f}, xR = {xR:.3f}, d = {xL - xR:.3f}, Z' = {Zh:.4f} "
          f"(formül {Zn / (1 - v * dtt / 0.1):.4f})")
    tau = e * 0.1 / v
    print(f"tolerans tau = e*B/v = {1000 * tau:.4f} ms; serbest koşan kamerada kabul oranı 2*tau/T = "
          f"{2 * tau / 0.040:.4f}")
    r = np.array([[0.3, -0.4], [0.0, 0.5]])
    print(f"RMS (OpenCV, nokta başına) = {np.sqrt((r**2).sum() / 2):.4f}; "
          f"koordinat başına = {np.sqrt((r**2).sum() / 4):.4f}")
    Q = np.array([[1, 0, 0, -320], [0, 1, 0, -240], [0, 0, 0, 500], [0, 0, 1 / 0.1, 0]], float)
    h4 = Q @ np.array([420, 240, 25, 1.0])
    print(f"Q*[420,240,25,1] = {h4}; /w = {h4[:3] / h4[3]}")
    print(f"SGBM ham 400 -> {400 / 16} px")
    print(f"harita belleği 640x480: 32FC1 iki dizi {640*480*4*2} B; 16SC2+16UC1 {640*480*4 + 640*480*2} B")
    asama = [4.0, 1.0, 12.0, 0.5]
    print(f"aşamalar {asama} ms: toplam {sum(asama)} ms, sıralı FPS {1000 / sum(asama):.2f}, "
          f"hatlı FPS {1000 / max(asama):.2f}")

    # ------------------------------------------------------------------
    baslik("2. Taban çizgisi seçimi (f = 500 px, W = 640, dd = 0.25 px, e = %2)")
    print(" Zmin  Zmax   B_min(m)  B_max(m; D=128)  uygun")
    for zmin, zmax in [(0.5, 3.0), (1.0, 5.0), (2.0, 10.0), (0.3, 1.5)]:
        bmin = zmax * dd / (f * e)
        bmax = 128 * zmin / f
        print(f" {zmin:4.1f} {zmax:5.1f}   {bmin:7.4f}   {bmax:7.4f}          "
              f"{'evet' if bmin <= bmax else 'hayır: D büyüt ya da Zmax/Zmin oranını küçült'}")

    # ------------------------------------------------------------------
    baslik("3. Eş zamanlı yakalama: zaman damgası benzetimi")
    T = 40.0                                   # ms, 25 FPS
    sure_ms = 800_000.0                        # 13,3 dakika: kayma tam iki periyot (2 x 400 s)
    faz, kayma_ppm, titreme = 13.0, 100.0, 0.5
    tL = np.arange(0, sure_ms, T) + rng.normal(0, titreme, int(sure_ms / T))
    tR = faz + np.arange(0, sure_ms, T * (1 + kayma_ppm * 1e-6))
    tR = tR + rng.normal(0, titreme, tR.size)
    j = np.searchsorted(tR, tL)                # en yakın sağ kareyi bul
    j = np.clip(j, 1, tR.size - 1)
    sec = np.where(np.abs(tR[j] - tL) < np.abs(tR[j - 1] - tL), j, j - 1)
    dts = tR[sec] - tL
    print(f"çift sayısı {dts.size}; |dt| en büyük {np.abs(dts).max():.3f} ms "
          f"(sınır T/2 = {T/2} ms + titreme); medyan |dt| {np.median(np.abs(dts)):.3f} ms")
    print(f"denetim |dt| <= T/2 + 4*titreme: {np.abs(dts).max() <= T / 2 + 4 * titreme}")
    tau_ms = 1000 * tau
    kabul = np.abs(dts) <= tau_ms
    print(f"tau = {tau_ms:.3f} ms ile kabul oranı {kabul.mean():.4f} (kuram 2*tau/T = {2 * tau_ms / T:.4f})")
    with open(CIKTI / "0020_zaman_damgalari.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["kare", "t_sol_ms", "t_sag_ms", "dt_ms", "kabul"])
        for i in range(dts.size):
            w.writerow([i, f"{tL[i]:.3f}", f"{tR[sec[i]]:.3f}", f"{dts[i]:.3f}", int(kabul[i])])
    print("ilk 3 kayıt (kare, t_sol, t_sag, dt):")
    for i in range(3):
        print(f"  {i}, {tL[i]:.3f}, {tR[sec[i]]:.3f}, {dts[i]:.3f}")
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    dak = tL / 60000
    ax[0].plot(dak, dts, ".", ms=1, color="tab:blue")
    ax[0].axhspan(-tau_ms, tau_ms, color="tab:green", alpha=0.3, label=f"|Δt| ≤ τ = {tau_ms:.2f} ms")
    ax[0].set_xlabel("zaman (dakika)")
    ax[0].set_ylabel("Δt = t_sağ − t_sol (ms)")
    ax[0].set_title("Serbest koşan iki kamera: en yakın eşleme")
    ax[0].legend(loc="upper right", fontsize=8)
    dtg = np.linspace(0, 19, 200)
    for vv in (0.5, 1.5, 5.0):
        ax[1].plot(dtg, 100 * (1 / (1 - vv * dtg / 1000 / 0.1) - 1), label=f"v = {vv} m/s")
    ax[1].axhline(2, color="gray", ls="--", lw=1)
    ax[1].set_xlabel("Δt (ms)")
    ax[1].set_ylabel("derinlik hatası (%)")
    ax[1].set_ylim(0, 60)
    ax[1].set_title("B = 0,10 m: hata = vΔt/(B − vΔt)")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "0020_eszaman.png", dpi=110)
    plt.close(fig)

    # ------------------------------------------------------------------
    baslik("4. Kalibrasyon")
    objp = tahta_noktalari()
    nesne, kL, kR, ciftler = [], [], [], []
    for i in CIFTLER:
        gL, gR = gri_oku(f"left{i:02d}.jpg"), gri_oku(f"right{i:02d}.jpg")
        a, b = kose_bul(gL), kose_bul(gR)
        if a is None or b is None:
            print(f"  çift {i:02d}: köşe bulunamadı, atlandı")
            continue
        nesne.append(objp)
        kL.append(a)
        kR.append(b)
        ciftler.append(i)
    boyut = (gL.shape[1], gL.shape[0])
    N = len(nesne) * objp.shape[0]
    print(f"kullanılan çift: {len(ciftler)} {ciftler}; nokta sayısı kamera başına N = {N}; boyut {boyut}")
    rmsL, K1, D1, rL, tLv = cv2.calibrateCamera(nesne, kL, boyut, None, None)
    rmsR, K2, D2, rR, tRv = cv2.calibrateCamera(nesne, kR, boyut, None, None)

    def elle_rms(kose, rv, tv, K, D):
        top = 0.0
        for o, k, r_, t_ in zip(nesne, kose, rv, tv):
            p, _ = cv2.projectPoints(o, r_, t_, K, D)
            top += float(((p.reshape(-1, 2) - k.reshape(-1, 2)) ** 2).sum())
        return top

    eL, eR = elle_rms(kL, rL, tLv, K1, D1), elle_rms(kR, rR, tRv, K2, D2)
    print(f"RMS sol  = {rmsL:.4f} px; elle sqrt(toplam/N) = {math.sqrt(eL / N):.4f}; "
          f"sqrt(toplam/2N) = {math.sqrt(eL / (2 * N)):.4f}")
    print(f"RMS sağ  = {rmsR:.4f} px; elle sqrt(toplam/N) = {math.sqrt(eR / N):.4f}")
    print(f"denetim |RMS - elle| < 1e-6: {abs(rmsL - math.sqrt(eL / N)) < 1e-6 and abs(rmsR - math.sqrt(eR / N)) < 1e-6}")
    print(f"K_sol:\n{K1}\nD_sol: {D1.ravel()}")
    print(f"K_sağ:\n{K2}\nD_sağ: {D2.ravel()}")
    fs = cv2.FileStorage(str(VERI / "left_intrinsics.yml"), cv2.FILE_STORAGE_READ)
    Kref = fs.getNode("camera_matrix").mat()
    kare_m = fs.getNode("square_size").real()
    fs.release()
    print(f"left_intrinsics.yml fx = {Kref[0, 0]:.2f}, bizim fx = {K1[0, 0]:.2f}; dosyadaki kare boyu {kare_m} m")
    olcut = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-6)
    out = cv2.stereoCalibrateExtended(nesne, kL, kR, K1, D1, K2, D2, boyut, None, None,
                                      flags=cv2.CALIB_FIX_INTRINSIC, criteria=olcut)
    rmsS, _, _, _, _, R, Tv, E, F, rvS, tvS, pve = out
    top = 0.0
    for o, a, b, r_, t_ in zip(nesne, kL, kR, rvS, tvS):
        p1, _ = cv2.projectPoints(o, r_, t_, K1, D1)
        Ri = R @ cv2.Rodrigues(r_)[0]                     # sağ kamera pozu: R*R_i, R*t_i + T
        p2, _ = cv2.projectPoints(o, cv2.Rodrigues(Ri)[0], R @ t_.reshape(3, 1) + Tv, K2, D2)
        top += float(((p1.reshape(-1, 2) - a.reshape(-1, 2)) ** 2).sum()
                     + ((p2.reshape(-1, 2) - b.reshape(-1, 2)) ** 2).sum())
    print(f"RMS stereo (FIX_INTRINSIC) = {rmsS:.4f} px; elle sqrt(toplam/(2N)) = {math.sqrt(top / (2 * N)):.4f}")
    print(f"denetim |RMS - elle| < 1e-6: {abs(rmsS - math.sqrt(top / (2 * N))) < 1e-6}")
    rmsS2 = cv2.stereoCalibrate(nesne, kL, kR, K1.copy(), D1.copy(), K2.copy(), D2.copy(), boyut,
                                flags=cv2.CALIB_USE_INTRINSIC_GUESS, criteria=olcut)[0]
    print(f"RMS stereo (USE_INTRINSIC_GUESS, hepsi birlikte) = {rmsS2:.4f} px")
    print(f"görüntü başına stereo hata (sol, sağ):\n{pve.T}")
    Bk = float(np.linalg.norm(Tv))
    print(f"R (açı {np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0])):.3f} derece), T = {Tv.ravel()}")
    print(f"taban çizgisi |T| = {Bk:.4f} kare = {1000 * Bk * kare_m:.2f} mm (kare = {1000*kare_m:.1f} mm varsayımıyla)")
    esik_rms = 0.5
    print(f"eşik RMS < {esik_rms} px: sol {rmsL < esik_rms}, sağ {rmsR < esik_rms}, stereo {rmsS < esik_rms}")
    # E ve F tutarlılığı: x_R^T F x_L = 0 (düzeltmeden önce, bozulması giderilmiş noktada)
    uL = cv2.undistortPoints(np.vstack(kL), K1, D1, P=K1).reshape(-1, 2)
    uR = cv2.undistortPoints(np.vstack(kR), K2, D2, P=K2).reshape(-1, 2)
    lines = (F @ np.c_[uL, np.ones(len(uL))].T).T
    ep = np.abs((lines * np.c_[uR, np.ones(len(uR))]).sum(1)) / np.hypot(lines[:, 0], lines[:, 1])
    print(f"epipolar uzaklık (sağda, px): medyan {np.median(ep):.4f}, en büyük {ep.max():.4f}")

    # ------------------------------------------------------------------
    baslik("5. Düzeltme ve haritalar")
    R1, R2, P1, P2, Qm, roi1, roi2 = cv2.stereoRectify(K1, D1, K2, D2, boyut, R, Tv,
                                                       flags=cv2.CALIB_ZERO_DISPARITY, alpha=0)
    fr = float(P1[0, 0])
    Br = float(-P2[0, 3] / P2[0, 0])
    print(f"P1:\n{P1}\nP2:\n{P2}\nQ:\n{Qm}")
    print(f"f = {fr:.3f} px, B = -P2[0,3]/f = {Br:.4f} kare, roi1 = {roi1}, roi2 = {roi2}")
    print(f"denetim B = |T|: {abs(Br - Bk) < 1e-6}")
    t_hesap = olc(lambda: (cv2.initUndistortRectifyMap(K1, D1, R1, P1, boyut, cv2.CV_32FC1),
                           cv2.initUndistortRectifyMap(K2, D2, R2, P2, boyut, cv2.CV_32FC1)), 2, 20)
    m1x, m1y = cv2.initUndistortRectifyMap(K1, D1, R1, P1, boyut, cv2.CV_16SC2)
    m2x, m2y = cv2.initUndistortRectifyMap(K2, D2, R2, P2, boyut, cv2.CV_16SC2)
    f1x, f1y = cv2.initUndistortRectifyMap(K1, D1, R1, P1, boyut, cv2.CV_32FC1)
    np.savez(HARITA_DOSYASI, m1x=m1x, m1y=m1y, m2x=m2x, m2y=m2y, f=fr, B=Br,
             boyut=np.array(boyut), Q=Qm, P1=P1, P2=P2)

    def harita_yukle():                              # npz tembel okunur: dört diziyi de oku
        with np.load(HARITA_DOSYASI) as z:
            return [z[k] for k in ("m1x", "m1y", "m2x", "m2y")]

    t_yukle = olc(harita_yukle, 2, 20)
    h = np.load(HARITA_DOSYASI)
    print(f"dosya {HARITA_DOSYASI.name}: {HARITA_DOSYASI.stat().st_size} bayt")
    print(f"harita türleri: m1x {m1x.dtype}{m1x.shape}, m1y {m1y.dtype}{m1y.shape}; "
          f"bellek 16SC2+16UC1 = {m1x.nbytes + m1y.nbytes} B, 32FC1 = {f1x.nbytes + f1y.nbytes} B")
    print(f"iki kameranın haritasını hesaplama (32FC1) medyan {ozet(t_hesap)[0]:.3f} ms; "
          f"dört diziyi (16SC2+16UC1) diskten yükleme medyan {ozet(t_yukle)[0]:.3f} ms")
    gL1, gR1 = gri_oku("left01.jpg"), gri_oku("right01.jpg")
    a = cv2.remap(gL1, m1x, m1y, cv2.INTER_LINEAR)
    b = cv2.remap(gL1, h["m1x"], h["m1y"], cv2.INTER_LINEAR)
    c = cv2.remap(gL1, f1x, f1y, cv2.INTER_LINEAR)
    print(f"denetim kaydedilen ve yüklenen harita aynı sonuç: farklı piksel {int((a != b).sum())}")
    print(f"16SC2 ile 32FC1 remap farkı: en büyük {int(np.abs(a.astype(int) - c).max())} DN")
    t_r16 = olc(lambda: cv2.remap(gL1, m1x, m1y, cv2.INTER_LINEAR), 20, 300)
    t_r32 = olc(lambda: cv2.remap(gL1, f1x, f1y, cv2.INTER_LINEAR), 20, 300)
    print(f"remap tek görüntü: 16SC2 {ozet(t_r16)[0]:.3f} ms, 32FC1 {ozet(t_r32)[0]:.3f} ms (medyan)")
    # Satır hizası: noktalarla ve düzeltilmiş görüntüde yeniden köşe bularak
    dy_once, dy_nokta, dy_goruntu = [], [], []
    duz = {}
    for i, a_, b_ in zip(ciftler, kL, kR):
        dy_once.append((a_[:, 0, 1] - b_[:, 0, 1]))
        pa = cv2.undistortPoints(a_, K1, D1, R=R1, P=P1)
        pb = cv2.undistortPoints(b_, K2, D2, R=R2, P=P2)
        dy_nokta.append(pa[:, 0, 1] - pb[:, 0, 1])
        rl = cv2.remap(gri_oku(f"left{i:02d}.jpg"), m1x, m1y, cv2.INTER_LINEAR)
        rr = cv2.remap(gri_oku(f"right{i:02d}.jpg"), m2x, m2y, cv2.INTER_LINEAR)
        ka, kb = kose_bul(rl), kose_bul(rr)
        if ka is not None and kb is not None:
            dy_goruntu.append(ka[:, 0, 1] - kb[:, 0, 1])
            duz[i] = (rl, rr, ka, kb)
    for ad, v_ in [("düzeltmeden önce", dy_once), ("düzeltme (nokta)", dy_nokta),
                   ("düzeltme (görüntü)", dy_goruntu)]:
        v_ = np.abs(np.concatenate(v_))
        print(f"|dy| {ad:20s}: medyan {np.median(v_):.4f}, p95 {np.percentile(v_, 95):.4f}, "
              f"en büyük {v_.max():.4f} px")
    vg = np.abs(np.concatenate(dy_goruntu))
    print(f"düzeltilmiş görüntüde köşesi bulunan çift: {len(duz)}; "
          f"denetim medyan |dy| < 0.5 px: {np.median(vg) < 0.5}")
    fig, ax = plt.subplots(2, 1, figsize=(10, 7.2))
    for k_, (L_, R_, bas) in enumerate([(gL1, gR1, "Ham çift (left01 / right01)"),
                                        (duz[1][0], duz[1][1], "Düzeltilmiş çift: eş köşe aynı satırda")]):
        ax[k_].imshow(np.hstack([L_, R_]), cmap="gray")
        for yy in range(40, 480, 40):
            ax[k_].axhline(yy, color="lime", lw=0.6)
        ax[k_].set_title(bas)
        ax[k_].axis("off")
    fig.tight_layout()
    fig.savefig(CIKTI / "0020_duzeltme.png", dpi=100)
    plt.close(fig)

    # ------------------------------------------------------------------
    baslik("6. SGBM ile disparite ve derinlik")
    # En büyük disparite: tahtanın en yakın köşesi (düzeltilmiş görüntüdeki köşelerden)
    dmaks = max(float((ka[:, 0, 0] - kb[:, 0, 0]).max()) for (_, _, ka, kb) in duz.values())
    dminn = min(float((ka[:, 0, 0] - kb[:, 0, 0]).min()) for (_, _, ka, kb) in duz.values())
    ND = int(math.ceil((dmaks * 1.1 + 1) / 16) * 16)
    print(f"köşe disparitesi aralığı [{dminn:.2f}, {dmaks:.2f}] px; Z aralığı "
          f"[{fr*Br/dmaks:.2f}, {fr*Br/dminn:.2f}] kare; numDisparities = {ND} (%10 pay, 16'nın katı)")
    sgbm = sgbm_kur(ND)
    rl, rr = duz[1][0], duz[1][1]
    disp16 = sgbm.compute(rl, rr)
    print(f"çıktı türü {disp16.dtype}, en küçük {disp16.min()} (geçersiz = (minDisparity-1)*16 = -16), "
          f"en büyük {disp16.max()} -> {disp16.max() / 16:.3f} px")
    Zs, gec = derinlik(disp16, fr, Br)
    xyz = cv2.reprojectImageTo3D(disp16.astype(np.float32) / 16.0, Qm)
    fark = np.nanmax(np.abs(xyz[..., 2][gec] - Zs[gec]) / Zs[gec])
    print(f"reprojectImageTo3D Z ile fB/d en büyük göreli fark: {fark:.2e} (eşik 1e-5: {fark < 1e-5})")
    x0, y0, w0, h0 = roi1
    bolge = np.zeros_like(gec)
    bolge[y0:y0 + h0, max(x0, ND):x0 + w0] = True    # geçerli ROI ve arama bandının sağı
    print(f"geçersiz disparite oranı: bütün görüntü {1 - gec.mean():.4f}; "
          f"ROI ve x >= numDisparities bölgesi {1 - gec[bolge].mean():.4f}; "
          f"sol bant genişliği {ND} px = W'nin {ND / boyut[0]:.4f}'i")

    # ------------------------------------------------------------------
    baslik("7. Bilinen uzaklıkta derinlik doğrulaması (birim: kare)")
    Kr = P1[:3, :3]
    hata_sgbm, hata_kose, aralik, satir = [], [], [], []
    gecersiz_cift = []
    for i, (rl_, rr_, ka, kb) in duz.items():
        ok, rv, tv = cv2.solvePnP(objp, ka, Kr, None)
        Rb = cv2.Rodrigues(rv)[0]
        Zref = (objp @ Rb.T + tv.ravel())[:, 2]            # her köşenin bilinen derinliği
        dk = ka[:, 0, 0] - kb[:, 0, 0]                     # köşelerin alt piksel disparitesi
        Zk = fr * Br / dk
        d16 = sgbm.compute(rl_, rr_)
        Zg, gg = derinlik(d16, fr, Br)
        u = np.rint(ka[:, 0, 0]).astype(int)
        v = np.rint(ka[:, 0, 1]).astype(int)
        Zsg = Zg[v, u]
        gecerli = gg[v, u]
        gecersiz_cift.append(1 - gecerli.mean())
        hs = 100 * (Zsg[gecerli] - Zref[gecerli]) / Zref[gecerli]
        hk = 100 * (Zk - Zref) / Zref
        hata_sgbm.append(hs)
        hata_kose.append(hk)
        # köşeden 3B nokta, komşu köşe uzaklığı: 1 kare olmalı
        X = np.c_[(ka[:, 0, 0] - P1[0, 2]) * Zk / fr, (ka[:, 0, 1] - P1[1, 2]) * Zk / fr, Zk]
        G = X.reshape(TAHTA[1], TAHTA[0], 3)
        aralik.append(np.r_[np.linalg.norm(np.diff(G, axis=1), axis=2).ravel(),
                            np.linalg.norm(np.diff(G, axis=0), axis=2).ravel()])
        satir.append((i, float(np.median(Zref)), float(np.median(np.abs(hk))),
                      float(np.median(np.abs(hs))) if hs.size else float("nan"), 1 - gecerli.mean()))
    print(" çift  Z_ref medyan  |hata| köşe %  |hata| SGBM %  köşede geçersiz")
    for s in satir:
        print(f"  {s[0]:02d}    {s[1]:7.3f}      {s[2]:7.3f}        {s[3]:7.3f}        {s[4]:.3f}")
    HS, HK, AR = np.concatenate(hata_sgbm), np.concatenate(hata_kose), np.concatenate(aralik)
    print(f"SGBM derinliği: {HS.size} köşe; hata medyan {np.median(HS):.3f} %, |hata| medyan "
          f"{np.median(np.abs(HS)):.3f} %, |hata| p95 {np.percentile(np.abs(HS), 95):.3f} %")
    print(f"aykırı köşe (|hata| > 5 %): SGBM {int((np.abs(HS) > 5).sum())}, en büyük |hata| {np.abs(HS).max():.1f} %; "
          f"köşe disparitesi {int((np.abs(HK) > 5).sum())}")
    print(f"köşe disparitesi: |hata| medyan {np.median(np.abs(HK)):.3f} %, p95 {np.percentile(np.abs(HK), 95):.3f} %")
    print(f"köşede geçersiz SGBM oranı: {np.mean(gecersiz_cift):.4f}")
    print(f"komşu köşe uzaklığı (1 kare olmalı): ortalama {AR.mean():.4f}, std {AR.std():.4f}")
    esik_h = 2.0
    print(f"eşik |hata| medyan < {esik_h} %: SGBM {np.median(np.abs(HS)) < esik_h}, "
          f"köşe {np.median(np.abs(HK)) < esik_h}")
    print(f"mm ile (kare = {1000*kare_m:.0f} mm varsayımı): çift 01 Z_ref medyan "
          f"{satir[0][1] * kare_m * 1000:.0f} mm")
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    ax[0].imshow(rl, cmap="gray")
    ax[0].set_title("Düzeltilmiş sol (left01)")
    ax[0].axis("off")
    dg = np.where(gec, disp16 / 16.0, np.nan)
    im = ax[1].imshow(dg, cmap="turbo")
    ax[1].set_title(f"SGBM disparite (px), D = {ND}")
    ax[1].axis("off")
    fig.colorbar(im, ax=ax[1], fraction=0.035)
    kutu = np.linspace(-1.5, 1.5, 61)
    ax[2].hist(np.clip(HS, -1.5, 1.5), bins=kutu, color="tab:blue", alpha=0.6, label="SGBM, köşe pikselinde")
    ax[2].hist(np.clip(HK, -1.5, 1.5), bins=kutu, color="tab:orange", alpha=0.6, label="alt piksel köşe disparitesi")
    ax[2].text(0.98, 0.60, f"|hata| > 5 %:\n{int((np.abs(HS) > 5).sum())} SGBM köşesi\n(uçta toplandı)",
               transform=ax[2].transAxes, va="top", ha="right", fontsize=8)
    ax[2].set_xlabel("derinlik hatası (%), ±1,5 dışı uçta")
    ax[2].set_ylabel("köşe sayısı")
    ax[2].set_title("Bilinen derinliğe göre hata")
    ax[2].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(CIKTI / "0020_disparite_derinlik.png", dpi=105)
    plt.close(fig)

    # ------------------------------------------------------------------
    baslik("8. Uçtan uca FPS ve aşama süreleri (kayıtlı kareler, 640x480)")
    sgbm = sgbm_kur(ND)
    dL = np.empty((boyut[1], boyut[0]), np.uint8)
    dR = np.empty_like(dL)
    yol = [(str(VERI / f"left{i:02d}.jpg"), str(VERI / f"right{i:02d}.jpg")) for i in ciftler]
    kayit = {"yakalama": [], "düzeltme": [], "eşleme": [], "derinlik": [], "toplam": []}
    for n in range(5 + 130):                              # 5 ısınma + 130 kare (13 çift x 10 tur)
        a_, b_ = yol[n % len(yol)]
        t0 = time.perf_counter_ns()
        L_ = cv2.imread(a_, cv2.IMREAD_GRAYSCALE)          # yakalama yerine: diskten oku ve çöz
        R_ = cv2.imread(b_, cv2.IMREAD_GRAYSCALE)
        t1 = time.perf_counter_ns()
        cv2.remap(L_, m1x, m1y, cv2.INTER_LINEAR, dst=dL)
        cv2.remap(R_, m2x, m2y, cv2.INTER_LINEAR, dst=dR)
        t2 = time.perf_counter_ns()
        d16 = sgbm.compute(dL, dR)
        t3 = time.perf_counter_ns()
        Zz, _ = derinlik(d16, fr, Br)
        t4 = time.perf_counter_ns()
        if n >= 5:
            for k_, (u_, w_) in zip(kayit, [(t0, t1), (t1, t2), (t2, t3), (t3, t4), (t0, t4)]):
                kayit[k_].append((w_ - u_) / 1e6)
    print(" aşama       medyan ms   p95 ms")
    med = {}
    for k_, t_ in kayit.items():
        m_, p_ = ozet(np.array(t_))
        med[k_] = m_
        print(f" {k_:10s}  {m_:8.3f}   {p_:8.3f}")
    print(f"aşama medyanları toplamı {sum(med[k] for k in list(med)[:4]):.3f} ms; toplam medyanı {med['toplam']:.3f} ms")
    print(f"sıralı FPS = 1000/toplam = {1000 / med['toplam']:.1f}; hatlı (aşama başına iş parçacığı) "
          f"üst sınır = 1000/en uzun aşama = {1000 / max(med[k] for k in list(med)[:4]):.1f}")
    print(f"canlı kamera 25 FPS (40 ms) bütçesi: {'sığar' if med['toplam'] < 40 else 'sığmaz'}")

    # ------------------------------------------------------------------
    baslik("9. Çözünürlük ve disparite aralığının etkisi (aloe, SGBM 3WAY, blok 5)")
    aL, aR = gri_oku("aloeL.jpg"), gri_oku("aloeR.jpg")
    tablo = []
    for olcek in (1.0, 0.5, 0.25):
        if olcek == 1.0:
            L_, R_ = aL, aR
        else:
            L_ = cv2.resize(aL, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
            R_ = cv2.resize(aR, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_AREA)
        hh, ww = L_.shape
        for D in (64, 128, 256):
            s_ = sgbm_kur(D)
            t_ = olc(lambda: s_.compute(L_, R_), 1, 7 if olcek == 1.0 else 15)
            d16 = s_.compute(L_, R_)
            gec_ = d16 > 0
            gecersiz_tum = 1 - gec_.mean()
            gecersiz_sag = 1 - gec_[:, D:].mean() if D < ww else float("nan")
            m_, p_ = ozet(t_)
            tablo.append((ww, hh, D, m_, p_, 1000 / m_, gecersiz_tum, gecersiz_sag, ww * hh * D))
            if olcek == 0.5 and D == 128:
                aloe_gorsel = (L_, d16, D)
    print("   W x H      D   medyan ms   p95 ms    FPS   geçersiz(tüm)  geçersiz(x>=D)")
    for r_ in tablo:
        print(f" {r_[0]:4d}x{r_[1]:<4d}  {r_[2]:4d}  {r_[3]:9.2f}  {r_[4]:7.2f}  {r_[5]:6.1f}     "
              f"{r_[6]:.4f}         {r_[7]:.4f}")
    tt = np.array([r_[3] for r_ in tablo])
    for ad_, x_ in [("W*H*D", [r_[8] for r_ in tablo]),
                    ("H*(W-D)*D", [r_[1] * max(r_[0] - r_[2], 0) * r_[2] for r_ in tablo])]:
        x_ = np.array(x_, float)
        A = np.c_[np.ones_like(x_), x_]
        katsayi, *_ = np.linalg.lstsq(A, tt, rcond=None)
        tahmin = A @ katsayi
        R2 = 1 - ((tt - tahmin) ** 2).sum() / ((tt - tt.mean()) ** 2).sum()
        print(f"model t = a + b*{ad_}: a = {katsayi[0]:.3f} ms, b = {katsayi[1] * 1e9:.3f} ms/Gpx-disp; "
              f"R^2 = {R2:.4f} (eşik 0.9: {R2 > 0.9})")
    md = ["| Çözünürlük | D | medyan ms | p95 ms | FPS | geçersiz (x ≥ D) |",
          "|---|---|---|---|---|---|"]
    for r_ in tablo:
        md.append(f"| {r_[0]}×{r_[1]} | {r_[2]} | {r_[3]:.1f} | {r_[4]:.1f} | {r_[5]:.1f} | {100 * r_[7]:.1f} % |")
    md += ["", f"Kalibrasyon RMS: sol {rmsL:.3f} px, sağ {rmsR:.3f} px, stereo {rmsS:.3f} px "
           f"({len(ciftler)} çift, 9×6 tahta).",
           f"640×480 uçtan uca: {med['toplam']:.1f} ms ({1000 / med['toplam']:.1f} FPS); "
           f"yakalama {med['yakalama']:.1f}, düzeltme {med['düzeltme']:.2f}, eşleme {med['eşleme']:.1f}, "
           f"derinlik {med['derinlik']:.2f} ms.",
           f"Bilinen derinlikte SGBM |hata| medyan {np.median(np.abs(HS)):.2f} %, "
           f"p95 {np.percentile(np.abs(HS), 95):.2f} %."]
    (CIKTI / "0020_olcum_tablosu.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("README tablosu: 0020_olcum_tablosu.md")
    print("\n".join(md[:3]) + "\n...")
    fig, ax = plt.subplots(1, 3, figsize=(13.5, 3.9))
    ad = ["yakalama", "düzeltme", "eşleme", "derinlik"]
    ax[0].barh(ad[::-1], [med[k] for k in ad[::-1]], color=["tab:gray", "tab:green", "tab:orange", "tab:blue"])
    ax[0].set_xlabel("medyan ms / kare")
    ax[0].set_title(f"640×480 aşamalar: toplam {med['toplam']:.1f} ms")
    for D, renk in zip((64, 128, 256), ("tab:blue", "tab:orange", "tab:red")):
        sat = [r_ for r_ in tablo if r_[2] == D]
        ax[1].plot([r_[0] * r_[1] / 1e6 for r_ in sat], [r_[5] for r_ in sat], "o-", color=renk, label=f"D = {D}")
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("megapiksel")
    ax[1].set_ylabel("FPS (yalnız SGBM)")
    ax[1].set_title("Çözünürlük ve D'nin etkisi (aloe)")
    ax[1].legend(fontsize=8)
    L_, d16, D = aloe_gorsel
    im = ax[2].imshow(np.where(d16 > 0, d16 / 16.0, np.nan), cmap="turbo")
    ax[2].set_title(f"aloe {L_.shape[1]}×{L_.shape[0]}, D = {D}")
    ax[2].axis("off")
    fig.colorbar(im, ax=ax[2], fraction=0.04)
    fig.tight_layout()
    fig.savefig(CIKTI / "0020_fps_tablosu.png", dpi=105)
    plt.close(fig)

    # ------------------------------------------------------------------
    baslik("10. Canlı derinlik betiği: kuru deneme")
    print("bu makinede kamera yok; canli_derinlik() kamera yerine left%02d.jpg / right%02d.jpg "
          "görüntü dizisiyle (VideoCapture) çalıştırıldı")
    sat = canli_derinlik(str(VERI / "left%02d.jpg"), str(VERI / "right%02d.jpg"), HARITA_DOSYASI,
                         CIKTI / "0020_canli_kayit.csv", goster=False, num_disp=ND)
    print(f"okunan çift {len(sat)} (dizi left10'da kesilir); CSV: 0020_canli_kayit.csv")
    print("kare  dt_ms  kabul  yakalama  düzeltme  eşleme  derinlik  toplam  geçersiz")
    for s in sat[:3]:
        print(f"  {s[0]}   {s[3]}  {s[4]}     {s[5]}   {s[6]}    {s[7]}  {s[8]}   {s[11]}  {s[9]}")
    print("PNG: 0020_eszaman.png, 0020_duzeltme.png, 0020_disparite_derinlik.png, 0020_fps_tablosu.png")


if __name__ == "__main__":
    if "--canli" in sys.argv:                 # gerçek kamera çifti: python 0020_... --canli 0 1
        a = sys.argv[sys.argv.index("--canli") + 1:]
        kaynak = [int(x) if x.isdigit() else x for x in a[:2]] if len(a) >= 2 else [0, 1]
        canli_derinlik(kaynak[0], kaynak[1], HARITA_DOSYASI, CIKTI / "0020_canli_kayit.csv")
    else:
        main()
