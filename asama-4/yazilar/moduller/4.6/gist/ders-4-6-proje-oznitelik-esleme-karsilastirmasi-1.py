"""Ders 0028 — Proje: öznitelik eşleme karşılaştırması.

Bölümler:
  1. Elle örnek: homografi ile aktarım, doğru eşleşme, MMA, oran testi, Hamming,
     köşe hatası, RANSAC yineleme sayısı, tanımlayıcı belleği, yeniden boyutlama
  2. Değerlendirme kümesi: sentetik çiftler (rastgele homografi + ışık / gece benzetimi),
     gerçek çiftler (graf1-graf3, sabit kamera vtest.avi), yer gerçeği denetimi
  3. Yöntemler: SIFT + oran testi, ORB + Hamming, SuperPoint + LightGlue, XFeat (isteğe bağlı);
     aynı nokta bütçesi (N = 1024)
  4. Çıktı 1: eşleşme doğruluğu, MMA@1/3/5 ve eğri; kategori kırılımı; bootstrap aralığı
  5. Çıktı 2: MAGSAC sonrası köşe hatası ve doğru homografi oranı
  6. Çıktı 3: kare başına ms (CPU ve GPU ayrı; çıkarma ve eşleme ayrı; ısınma ve medyan)
  7. Bellek: tanımlayıcı, model ağırlığı, GPU tepe belleği, süreç tepe belleği
  8. Sonuç tablosu (Markdown, README için) ve şekiller

Bu makinede kamera yok. Kamera karesi yerine OpenCV örnekleri (vtest.avi: sabit güvenlik
kamerası videosu, graf1/graf3 + H1to3p.xml) ve TUM RGB-D kareleri (el kamerası) kullanılır.
GPU betiğidir: araclar/gpu_calistir.py ile çalıştır. Süreler bu makineye özgüdür.
"""
import ctypes
import ctypes.wintypes as wt
import platform
import sys
import time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
import torch

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri" / "opencv"
TUM = KOK.parent / "veri" / "tum" / "rgbd_dataset_freiburg1_xyz" / "rgb"
ADRES = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"
W, H = 640, 480                            # bütün çiftlerin boyutu
N_BUTCE = 1024                             # görüntü başına nokta bütçesi (LG §5.1)
ESIKLER = (1, 3, 5)                        # piksel eşikleri
RANSAC_ESIK = 3.0                          # bütün yöntemlerde aynı MAGSAC eşiği
sys.stdout.reconfigure(encoding="utf-8")   # Windows konsolunda Türkçe harf
np.set_printoptions(precision=4, suppress=True)
rng = np.random.default_rng(0)             # tohum sabit
torch.manual_seed(0)
cv2.setRNGSeed(0)


def baslik(s):
    print()
    print(f"== {s} ==")


# ---------------------------------------------------------------- ortak geometri
def aktar(Hm, p):
    """(n,2) noktaları homografiyle aktar: homojen koordinat, sonra w'ye böl (SZ (2.21))."""
    ph = np.hstack([p, np.ones((len(p), 1))]) @ Hm.T
    return ph[:, :2] / ph[:, 2:3]


def kose_hatasi(H_gt, H_est, w=W, h=H):
    """Dört köşenin ortalama aktarım farkı (SP Ek A, (15)). H_est yoksa sonsuz."""
    if H_est is None:
        return np.inf
    c = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], float)
    return float(np.mean(np.linalg.norm(aktar(H_gt, c) - aktar(H_est, c), axis=1)))


def ransac_yineleme(w, s=4, p=0.99):
    """SZ (6.30): S = ln(1-P) / ln(1-w^s)."""
    return int(np.ceil(np.log(1 - p) / np.log(1 - w ** s)))


def olcek_matrisi(s):
    """cv2.resize piksel merkezi kuralı: x' = s(x + 0.5) - 0.5."""
    return np.array([[s, 0, 0.5 * s - 0.5], [0, s, 0.5 * s - 0.5], [0, 0, 1.0]])


# ---------------------------------------------------------------- 1. elle örnek
def elle_ornek():
    baslik("1. Elle örnek")
    Hm = np.array([[1, 0.1, 5], [0, 1, -3], [0.001, 0, 1]])
    x1 = np.array([[100.0, 50.0]])
    ph = np.array([100, 50, 1.0]) @ Hm.T
    x2_gt = aktar(Hm, x1)[0]
    e = float(np.linalg.norm(x2_gt - np.array([101.0, 44.0])))
    print("H x1 (homojen):", ph, "-> aktarılan nokta:", x2_gt)
    print(f"eşleşen nokta (101, 44); hata e = {e:.4f} px; doğru mu @1/3/5:",
          [e <= t for t in ESIKLER])
    assert abs(x2_gt[1] - 47 / 1.1) < 1e-12

    hatalar = [np.array([0.4, e, 2.5, 4.0, 12.0]), np.array([0.8, 7.0])]
    for t in ESIKLER:
        makro = np.mean([np.mean(h <= t) for h in hatalar])
        mikro = np.mean(np.concatenate(hatalar) <= t)
        print(f"MMA@{t}: çift başına ortalama = {makro:.4f}; havuzlanmış = {mikro:.4f}")

    for d1, d2 in [(0.30, 0.45), (0.30, 0.33)]:
        print(f"oran testi d1={d1}, d2={d2}: d1/d2 = {d1 / d2:.4f} -> "
              f"{'kabul' if d1 / d2 < 0.8 else 'ret'}")
    a, b = 0b10110010, 0b10011011
    print(f"Hamming: {a:08b} XOR {b:08b} = {a ^ b:08b}; popcount = {bin(a ^ b).count('1')}")

    H_hat = np.diag([1.002, 1.002, 1.0])
    c = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], float)
    tek = np.linalg.norm(aktar(np.eye(3), c) - aktar(H_hat, c), axis=1)
    print("köşe farkları:", tek, "ortalama:", f"{tek.mean():.4f}",
          "| kose_hatasi():", f"{kose_hatasi(np.eye(3), H_hat):.4f}")

    for w in (0.2, 0.5, 0.9):
        print(f"RANSAC yineleme (s=4, P=0.99), w = {w}: "
              f"{np.log(0.01) / np.log(1 - w ** 4):.2f} -> {ransac_yineleme(w)}")

    for ad, d, bayt in [("SIFT", 128, 4), ("ORB", 32, 1), ("SuperPoint", 256, 4), ("XFeat", 64, 4)]:
        print(f"{ad:10s} tanımlayıcı belleği: {N_BUTCE} x {d} x {bayt} B = "
              f"{N_BUTCE * d * bayt} B = {N_BUTCE * d * bayt / 1024:.0f} KiB")
    print(f"kaba kuvvet L2 eşleme (1024 x 1024 x 128): {1024 * 1024 * 128:,} çarpma-toplama")
    print(f"kaba kuvvet Hamming (1024 x 1024 x 4 sözcük): {1024 * 1024 * 4:,} XOR + popcount")
    S = olcek_matrisi(0.8)
    print("ölçek matrisi s = 0.8:\n", S, "\n x = 100 ->", aktar(S, np.array([[100.0, 0]]))[0, 0])


# ---------------------------------------------------------------- 2. veri
def dosya_denetle():
    gerek = ["vtest.avi", "graf1.png", "graf3.png", "H1to3p.xml"]
    eksik = [a for a in gerek if not (VERI / a).exists()]
    if eksik or not TUM.exists():
        print("Eksik dosya. İndir ve", VERI, "altına koy:")
        for a in eksik:
            print("  ", ADRES + a)
        if not TUM.exists():
            print("   TUM fr1/xyz: https://cvg.cit.tum.de/data/datasets/rgbd-dataset/download")
        sys.exit(1)


def video_kareleri(indisler):
    cap = cv2.VideoCapture(str(VERI / "vtest.avi"))
    kareler = {}
    for i in indisler:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, k = cap.read()
        assert ok, f"vtest.avi kare {i} okunamadı"
        kareler[i] = cv2.resize(cv2.cvtColor(k, cv2.COLOR_BGR2GRAY), (W, H),
                                interpolation=cv2.INTER_AREA)
    cap.release()
    return kareler


def tum_kareleri(indisler):
    adlar = sorted(TUM.glob("*.png"))
    return {i: cv2.imread(str(adlar[i]), cv2.IMREAD_GRAYSCALE) for i in indisler}


def rastgele_homografi(rho=0.15, aci=15.0):
    """Köşeleri döndür, ölçekle, rastgele kaydır; 4 köşeden H (Ders 0012, DLT)."""
    c = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float64)
    m = c.mean(0)
    t = np.deg2rad(rng.uniform(-aci, aci))
    s = rng.uniform(0.85, 1.15)
    R = s * np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    d = (c - m) @ R.T + m + rng.uniform(-rho, rho, (4, 2)) * np.array([W, H])
    return cv2.getPerspectiveTransform(c.astype(np.float32), d.astype(np.float32)).astype(np.float64)


def isik_degisimi(g):
    a, gam, b = rng.uniform(0.6, 1.4), rng.uniform(0.6, 1.6), rng.uniform(-30, 30)
    y = a * 255.0 * (g / 255.0) ** gam + b + rng.normal(0, 3, g.shape)
    return np.clip(y, 0, 255).astype(np.uint8)


def gece_benzetimi(g):
    """Karanlık + gama + bulanıklık + algılayıcı gürültüsü. Gerçek gece karesi değildir."""
    y = 0.25 * 255.0 * (g / 255.0) ** 2.2
    y = cv2.GaussianBlur(y, (0, 0), 1.0) + rng.normal(0, 4, g.shape)
    return np.clip(y, 0, 255).astype(np.uint8)


def ncc(a, b, maske):
    a, b = a[maske].astype(float), b[maske].astype(float)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def kume_kur():
    baslik("2. Değerlendirme kümesi")
    dosya_denetle()
    taban = {}
    for i, k in video_kareleri([0, 200, 400, 600]).items():
        taban[f"vtest{i}"] = k
    for i, k in tum_kareleri([0, 200, 400, 600]).items():
        taban[f"tum{i}"] = k
    ciftler = []                           # (ad, kategori, g1, g2, H_gt)
    for ad, g in taban.items():
        for kat in ("geometri", "isik", "gece"):
            for j in range(2):
                Hm = rastgele_homografi()
                g2 = cv2.warpPerspective(g, Hm, (W, H), flags=cv2.INTER_LINEAR)
                if kat == "isik":
                    g2 = isik_degisimi(g2)
                elif kat == "gece":
                    g2 = gece_benzetimi(g2)
                ciftler.append((f"{ad}-{kat}{j}", kat, g, g2, Hm))
    # gerçek çift 1: graf1 -> graf3, yer gerçeği H1to3p.xml (800x640 -> 640x512)
    g1 = cv2.imread(str(VERI / "graf1.png"), cv2.IMREAD_GRAYSCALE)
    g3 = cv2.imread(str(VERI / "graf3.png"), cv2.IMREAD_GRAYSCALE)
    fs = cv2.FileStorage(str(VERI / "H1to3p.xml"), cv2.FILE_STORAGE_READ)
    H13 = fs.getNode("H13").mat()
    fs.release()
    s = W / g1.shape[1]
    S = olcek_matrisi(s)
    H13s = S @ H13 @ np.linalg.inv(S)
    H13s /= H13s[2, 2]
    hg = int(round(g1.shape[0] * s))
    g1s = cv2.resize(g1, (W, hg), interpolation=cv2.INTER_AREA)
    g3s = cv2.resize(g3, (W, hg), interpolation=cv2.INTER_AREA)
    # yer gerçeği denetimi: graf3'ü H ile graf1'e geri çarpıt, ortak bölgede NCC
    for ad, Hd in [("S H S^-1", H13s), ("ölçeksiz H (yanlış)", H13)]:
        geri = cv2.warpPerspective(g3s, Hd, (W, hg), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        maske = cv2.warpPerspective(np.full_like(g3s, 255), Hd, (W, hg),
                                    flags=cv2.WARP_INVERSE_MAP) > 0
        print(f"graf1 ile geri çarpıtılmış graf3 NCC, {ad}: {ncc(g1s, geri, maske):.4f}")
    # graf çifti 640x512; köşe hatası bu boyutla hesaplanır
    ciftler.append(("graf1-graf3", "graf", g1s, g3s, H13s))
    # gerçek çift 2: sabit kamera, farklı zaman (H = I); ikisinde gece benzetimi
    vk = video_kareleri([50, 350, 150, 650, 250, 550, 450, 750])
    for (a, b), gece in zip([(50, 350), (150, 650), (250, 550), (450, 750)],
                            [False, False, True, True]):
        g2 = gece_benzetimi(vk[b]) if gece else vk[b]
        kat = "sabit-gece" if gece else "sabit"
        ciftler.append((f"vtest{a}-{b}", kat, vk[a], g2, np.eye(3)))
    kat_say = {}
    for c in ciftler:
        kat_say[c[1]] = kat_say.get(c[1], 0) + 1
    print("çift sayısı:", len(ciftler), "| kategoriler:", kat_say)
    ort = {k: float(np.mean([c[3].mean() for c in ciftler if c[1] == k])) for k in kat_say}
    print("ikinci görüntünün ortalama parlaklığı:", {k: round(v, 1) for k, v in ort.items()})
    # sentetik H denetimi: H, dört köşeyi hedefe götürür
    Hm = ciftler[0][4]
    c = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], float)
    hedef = aktar(Hm, c)
    Hm2 = cv2.getPerspectiveTransform(c.astype(np.float32), hedef.astype(np.float32))
    print(f"sentetik H yeniden kestirim farkı (köşe hatası): {kose_hatasi(Hm, Hm2):.2e} px "
          f"(eşik 1e-3: {'geçti' if kose_hatasi(Hm, Hm2) < 1e-3 else 'KALDI'})")
    return taban, ciftler


# ---------------------------------------------------------------- 3. yöntemler
class SiftOran:
    ad = "SIFT + oran"

    def __init__(self):
        self.det = cv2.SIFT_create(nfeatures=N_BUTCE)
        self.bf = cv2.BFMatcher(cv2.NORM_L2)

    def cikar(self, g):
        kp, d = self.det.detectAndCompute(g, None)
        if len(kp) > N_BUTCE:              # çoklu yönelim bütçeyi aşabilir: yanıta göre kes
            sira = np.argsort([-k.response for k in kp])[:N_BUTCE]
            kp, d = [kp[i] for i in sira], d[sira]
        return np.array([k.pt for k in kp], np.float64).reshape(-1, 2), d

    def esle(self, f1, f2):
        if f1[1] is None or f2[1] is None or len(f2[1]) < 2:
            return np.zeros((0, 2), int)
        knn = self.bf.knnMatch(f1[1], f2[1], k=2)
        m = [(a.queryIdx, a.trainIdx) for a, b in knn if a.distance < 0.8 * b.distance]
        return np.array(m, int).reshape(-1, 2)


class OrbHamming:
    ad = "ORB + Hamming"

    def __init__(self):
        self.det = cv2.ORB_create(nfeatures=N_BUTCE)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def cikar(self, g):
        kp, d = self.det.detectAndCompute(g, None)
        return np.array([k.pt for k in kp], np.float64).reshape(-1, 2), d

    def esle(self, f1, f2):
        if f1[1] is None or f2[1] is None:
            return np.zeros((0, 2), int)
        m = self.bf.match(f1[1], f2[1])
        return np.array([(a.queryIdx, a.trainIdx) for a in m], int).reshape(-1, 2)


class SpLg:
    ad = "SuperPoint + LightGlue"

    def __init__(self, cihaz):
        from lightglue import LightGlue, SuperPoint
        self.cihaz = torch.device(cihaz)
        self.sp = SuperPoint(max_num_keypoints=N_BUTCE).eval().to(self.cihaz)
        self.lg = LightGlue(features="superpoint").eval().to(self.cihaz)

    @torch.inference_mode()
    def cikar(self, g):
        t = torch.from_numpy(g).to(self.cihaz).float()[None] / 255.0
        return self.sp.extract(t, resize=None)

    @torch.inference_mode()
    def esle(self, f1, f2):
        out = self.lg({"image0": f1, "image1": f2})
        return out["matches"][0].cpu().numpy().astype(int).reshape(-1, 2)

    @staticmethod
    def noktalar(f):
        return f["keypoints"][0].cpu().numpy().astype(np.float64)


class XFeatMNN:
    ad = "XFeat + karşılıklı NN"

    def __init__(self, cihaz):
        self.cihaz = torch.device(cihaz)
        self.xf = torch.hub.load("verlab/accelerated_features", "XFeat", pretrained=True,
                                 top_k=N_BUTCE, trust_repo=True, verbose=False)
        self.xf.dev = self.cihaz           # sınıf cihazı kurulumda seçer; elle taşı
        self.xf.net.to(self.cihaz)

    @torch.inference_mode()
    def cikar(self, g):
        t = torch.from_numpy(g).to(self.cihaz).float()[None, None] / 255.0
        return self.xf.detectAndCompute(t, top_k=N_BUTCE)[0]

    @torch.inference_mode()
    def esle(self, f1, f2):
        i0, i1 = self.xf.match(f1["descriptors"], f2["descriptors"], min_cossim=-1)
        return np.stack([i0.cpu().numpy(), i1.cpu().numpy()], 1).astype(int).reshape(-1, 2)

    @staticmethod
    def noktalar(f):
        return f["keypoints"].cpu().numpy().astype(np.float64)


def noktalar(yontem, f):
    return yontem.noktalar(f) if hasattr(yontem, "noktalar") else f[0]


# ---------------------------------------------------------------- 4-5. değerlendirme
def degerlendir(yontem, ciftler):
    sonuc = []
    for ad, kat, g1, g2, Hm in ciftler:
        f1, f2 = yontem.cikar(g1), yontem.cikar(g2)
        p1, p2 = noktalar(yontem, f1), noktalar(yontem, f2)
        m = yontem.esle(f1, f2)
        q1, q2 = p1[m[:, 0]], p2[m[:, 1]]
        hata = np.linalg.norm(aktar(Hm, q1) - q2, axis=1) if len(m) else np.zeros(0)
        H_est = None
        if len(m) >= 4:
            H_est, _ = cv2.findHomography(q1, q2, cv2.USAC_MAGSAC, RANSAC_ESIK,
                                          confidence=0.999, maxIters=10000)
        sonuc.append(dict(ad=ad, kat=kat, n1=len(p1), n2=len(p2), m=len(m), hata=hata,
                          ke=kose_hatasi(Hm, H_est, g1.shape[1], g1.shape[0]),
                          q1=q1, q2=q2))
    return sonuc


def mma(sonuc, t):
    """Çift başına doğru oranı, sonra çiftlerin ortalaması; eşleşmesiz çift 0 sayılır."""
    return float(np.mean([np.mean(r["hata"] <= t) if r["m"] else 0.0 for r in sonuc]))


def bootstrap_mma(sonuc, t, tekrar=2000):
    oran = np.array([np.mean(r["hata"] <= t) if r["m"] else 0.0 for r in sonuc])
    r2 = np.random.default_rng(1)
    ort = oran[r2.integers(0, len(oran), (tekrar, len(oran)))].mean(1)
    return np.percentile(ort, [2.5, 97.5])


# ---------------------------------------------------------------- 6-7. süre ve bellek
def olc(f, isinma=5, tekrar=30, senk=False):
    for _ in range(isinma):
        f()
    if senk:
        torch.cuda.synchronize()
    t = np.empty(tekrar)
    for i in range(tekrar):
        b = time.perf_counter_ns()
        f()
        if senk:
            torch.cuda.synchronize()       # CUDA çekirdekleri eşzamansız: bitmesini bekle
        t[i] = (time.perf_counter_ns() - b) / 1e6
    return t


def sure_olc(yontem, g1, g2, senk):
    f1, f2 = yontem.cikar(g1), yontem.cikar(g2)
    tc = olc(lambda: yontem.cikar(g1), senk=senk)
    te = olc(lambda: yontem.esle(f1, f2), senk=senk)
    return float(np.median(tc)), float(np.median(te)), float(np.percentile(tc + te, 95))


class _PMC(ctypes.Structure):
    _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]


def surec_bellegi_mib():
    """Windows: süreç çalışma kümesi ve tepe değeri (MiB)."""
    pmc = _PMC()
    pmc.cb = ctypes.sizeof(_PMC)
    k32 = ctypes.WinDLL("kernel32")
    psapi = ctypes.WinDLL("psapi")
    k32.GetCurrentProcess.restype = wt.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wt.HANDLE, ctypes.POINTER(_PMC), wt.DWORD]
    psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    return pmc.WorkingSetSize / 2 ** 20, pmc.PeakWorkingSetSize / 2 ** 20


def gpu_tepe_mib(yontem, g1, g2):
    torch.cuda.synchronize()
    taban = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    f1, f2 = yontem.cikar(g1), yontem.cikar(g2)
    yontem.esle(f1, f2)
    torch.cuda.synchronize()
    return taban / 2 ** 20, (torch.cuda.max_memory_allocated() - taban) / 2 ** 20


def parametre_mib(*moduller):
    return sum(p.numel() * p.element_size() for m in moduller for p in m.parameters()) / 2 ** 20


# ---------------------------------------------------------------- 8. şekiller
RENK = {"SIFT + oran": "#1f5fbf", "ORB + Hamming": "#c2571a",
        "SuperPoint + LightGlue": "#1a7f37", "XFeat + karşılıklı NN": "#7a3fb5"}


def sekil_eslesmeler(sonuclar, ciftler, ad):
    i = [c[0] for c in ciftler].index(ad)
    g1, g2 = ciftler[i][2], ciftler[i][3]
    n = len(sonuclar)
    fig, eks = plt.subplots(n, 1, figsize=(10, 3.3 * n))
    for ax, (yad, son) in zip(np.atleast_1d(eks), sonuclar.items()):
        r = son[i]
        tuval = np.hstack([g1, g2])
        ax.imshow(tuval, cmap="gray", vmin=0, vmax=255)
        dogru = r["hata"] <= 3
        for (a, b), d in zip(zip(r["q1"], r["q2"]), dogru):
            ax.plot([a[0], b[0] + g1.shape[1]], [a[1], b[1]], lw=0.6,
                    color="#2ca02c" if d else "#d62728", alpha=0.8)
        ax.set_title(f"{yad}: {r['m']} eşleşme, {int(dogru.sum())} doğru (3 px), "
                     f"köşe hatası {r['ke']:.2f} px", fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(CIKTI / "0028_ornek_eslesmeler.png", dpi=90)
    plt.close(fig)


def sekil_mma(sonuclar, kategoriler):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    esik = np.arange(1, 11)
    for yad, son in sonuclar.items():
        a1.plot(esik, [mma(son, t) for t in esik], "o-", color=RENK[yad], label=yad)
    a1.set_xlabel("eşik ε (px)")
    a1.set_ylabel("MMA")
    a1.set_ylim(0, 1)
    a1.grid(alpha=0.3)
    a1.legend(fontsize=8)
    a1.set_title("Ortalama eşleşme doğruluğu (bütün çiftler)")
    gen = 0.8 / len(sonuclar)
    for k, (yad, son) in enumerate(sonuclar.items()):
        deg = [mma([r for r in son if r["kat"] == kat], 3) for kat in kategoriler]
        a2.bar(np.arange(len(kategoriler)) + k * gen, deg, gen, color=RENK[yad], label=yad)
    a2.set_xticks(np.arange(len(kategoriler)) + 0.4 - gen / 2)
    a2.set_xticklabels(kategoriler)
    a2.set_ylabel("MMA@3")
    a2.set_ylim(0, 1)
    a2.set_title("Kategoriye göre MMA@3")
    a2.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(CIKTI / "0028_mma.png", dpi=90)
    plt.close(fig)


def sekil_homografi_sure(sonuclar, sureler):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    e = np.linspace(0, 10, 201)
    for yad, son in sonuclar.items():
        ke = np.array([r["ke"] for r in son])
        a1.plot(e, [(ke <= t).mean() for t in e], color=RENK[yad], label=yad)
    a1.set_xlabel("köşe hatası eşiği ε (px)")
    a1.set_ylabel("doğru homografi oranı")
    a1.set_ylim(0, 1)
    a1.grid(alpha=0.3)
    a1.legend(fontsize=8)
    a1.set_title("Köşe hatasının birikimli dağılımı")
    etiket, cik, esl = [], [], []
    for (yad, cih), (tc, te, _) in sureler.items():
        etiket.append(f"{yad.split(' ')[0]}\n{cih}")
        cik.append(tc)
        esl.append(te)
    x = np.arange(len(etiket))
    a2.bar(x, cik, color="#1f5fbf", label="çıkarma (1 görüntü)")
    a2.bar(x, esl, bottom=cik, color="#c2571a", label="eşleme (1 çift)")
    a2.set_xticks(x)
    a2.set_xticklabels(etiket, fontsize=8)
    a2.set_yscale("log")
    a2.set_ylabel("ms (medyan, log)")
    a2.set_title("Kare başına süre = çıkarma + eşleme")
    a2.legend(fontsize=8)
    a2.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(CIKTI / "0028_homografi_sure.png", dpi=90)
    plt.close(fig)


# ---------------------------------------------------------------- ana akış
def main():
    import lightglue
    print(f"Python {platform.python_version()}, NumPy {np.__version__}, OpenCV {cv2.__version__}, "
          f"torch {torch.__version__}, CUDA {torch.cuda.is_available()}, "
          f"GPU {torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-'}")
    print(f"torch CPU iş parçacığı {torch.get_num_threads()}, OpenCV iş parçacığı "
          f"{cv2.getNumThreads()}, cv2.cuda aygıt sayısı {cv2.cuda.getCudaEnabledDeviceCount()}")
    elle_ornek()
    taban, ciftler = kume_kur()
    kategoriler = ["geometri", "isik", "gece", "graf", "sabit", "sabit-gece"]

    baslik("3. Yöntemler ve nokta bütçesi")
    yontemler = {"SIFT + oran": SiftOran(), "ORB + Hamming": OrbHamming(),
                 "SuperPoint + LightGlue": SpLg("cuda")}
    try:
        yontemler["XFeat + karşılıklı NN"] = XFeatMNN("cuda")
        xfeat_var = True
    except Exception as hata:              # ağ yoksa ya da depo değiştiyse: XFeat atlanır
        print("XFeat yüklenemedi, çalıştırılmadı:", repr(hata)[:200])
        xfeat_var = False
    sonuclar = {}
    for yad, y in yontemler.items():
        bas = time.perf_counter()
        sonuclar[yad] = degerlendir(y, ciftler)
        son = sonuclar[yad]
        nmax = max(max(r["n1"], r["n2"]) for r in son)
        print(f"{yad:24s} ort. nokta {np.mean([r['n1'] for r in son] + [r['n2'] for r in son]):7.1f}"
              f" | en çok {nmax:4d} (bütçe {N_BUTCE}: {'geçti' if nmax <= N_BUTCE else 'KALDI'})"
              f" | ort. eşleşme {np.mean([r['m'] for r in son]):6.1f}"
              f" | {time.perf_counter() - bas:.1f} s")

    baslik("Akıl denetimi: kimlik çifti (aynı görüntü, H = I)")
    g = taban["tum0"]
    for yad, y in yontemler.items():
        r = degerlendir(y, [("kimlik", "kimlik", g, g.copy(), np.eye(3))])[0]
        print(f"{yad:24s} eşleşme {r['m']:4d}, MMA@1 = {np.mean(r['hata'] <= 1):.4f} "
              f"(eşik 0.95: {'geçti' if np.mean(r['hata'] <= 1) >= 0.95 else 'KALDI'})")

    baslik("4. Çıktı 1: eşleşme doğruluğu (MMA)")
    print(f"{'yöntem':24s} {'MMA@1':>7s} {'MMA@3':>7s} {'MMA@5':>7s}  MMA@3 %95 bootstrap  "
          f"doğru@3/çift  monoton")
    for yad, son in sonuclar.items():
        d = [mma(son, t) for t in range(1, 11)]
        alt, ust = bootstrap_mma(son, 3)
        dogru3 = np.mean([np.sum(r["hata"] <= 3) for r in son])
        mon = all(d[i] <= d[i + 1] for i in range(9))
        print(f"{yad:24s} {d[0]:7.4f} {d[2]:7.4f} {d[4]:7.4f}  [{alt:.4f}, {ust:.4f}]     "
              f"{dogru3:8.1f}     {'evet' if mon else 'HAYIR'}")
    print("kategoriye göre MMA@3:")
    print(f"{'yöntem':24s}" + "".join(f"{k:>11s}" for k in kategoriler))
    for yad, son in sonuclar.items():
        print(f"{yad:24s}" + "".join(
            f"{mma([r for r in son if r['kat'] == k], 3):11.4f}" for k in kategoriler))

    baslik("5. Çıktı 2: MAGSAC sonrası köşe hatası ve doğru homografi oranı")
    print(f"MAGSAC eşiği {RANSAC_ESIK} px (bütün yöntemlerde aynı), güven 0.999")
    print(f"{'yöntem':24s} {'medyan':>8s} {'@1':>7s} {'@3':>7s} {'@5':>7s} {'başarısız':>9s}")
    for yad, son in sonuclar.items():
        ke = np.array([r["ke"] for r in son])
        print(f"{yad:24s} {np.median(ke):8.3f} " + " ".join(f"{np.mean(ke <= t):7.4f}" for t in ESIKLER)
              + f" {int(np.sum(~np.isfinite(ke))):9d}")
    print("gerçek çiftlerde köşe hatası (px):")
    for yad, son in sonuclar.items():
        print(f"  {yad:24s}" + "  ".join(f"{r['ad']}: {r['ke']:.2f}" for r in son
                                         if r["kat"] in ("graf", "sabit", "sabit-gece")))

    baslik("6. Çıktı 3: kare başına ms (ısınma 5, tekrar 30, medyan)")
    i_olc = [c[1] for c in ciftler].index("isik")
    g1, g2 = ciftler[i_olc][2], ciftler[i_olc][3]
    print("ölçüm çifti:", ciftler[i_olc][0], f"{W}x{H}")
    sureler = {}
    sureler[("SIFT + oran", "CPU")] = sure_olc(yontemler["SIFT + oran"], g1, g2, False)
    sureler[("ORB + Hamming", "CPU")] = sure_olc(yontemler["ORB + Hamming"], g1, g2, False)
    splg_cpu = SpLg("cpu")
    sureler[("SuperPoint + LightGlue", "CPU")] = sure_olc(splg_cpu, g1, g2, False)
    sureler[("SuperPoint + LightGlue", "GPU")] = sure_olc(yontemler["SuperPoint + LightGlue"], g1, g2, True)
    if xfeat_var:
        xf_cpu = XFeatMNN("cpu")
        sureler[("XFeat + karşılıklı NN", "CPU")] = sure_olc(xf_cpu, g1, g2, False)
        sureler[("XFeat + karşılıklı NN", "GPU")] = sure_olc(yontemler["XFeat + karşılıklı NN"], g1, g2, True)
    print(f"{'yöntem':24s} {'cihaz':5s} {'çıkarma':>8s} {'eşleme':>8s} {'kare':>8s} {'p95':>8s} {'FPS':>7s}")
    for (yad, cih), (tc, te, p95) in sureler.items():
        print(f"{yad:24s} {cih:5s} {tc:8.2f} {te:8.2f} {tc + te:8.2f} {p95:8.2f} {1000 / (tc + te):7.1f}")
    print("SIFT ve ORB GPU: ölçülmedi (pip OpenCV'de CUDA yok; aygıt sayısı "
          f"{cv2.cuda.getCudaEnabledDeviceCount()})")
    # eşzamansızlık gösterimi: senkronsuz ölçüm yalnız çekirdek kuyruğa koyma süresidir
    a = torch.randn(4096, 4096, device="cuda")
    t_yok = olc(lambda: a @ a, senk=False)
    t_var = olc(lambda: a @ a, senk=True)
    print(f"4096x4096 matris çarpımı: senkronsuz medyan {np.median(t_yok):.3f} ms; "
          f"senkronlu {np.median(t_var):.3f} ms")
    y = yontemler["SuperPoint + LightGlue"]
    t_yok = olc(lambda: y.cikar(g1), senk=False)
    t_var = olc(lambda: y.cikar(g1), senk=True)
    print(f"SuperPoint çıkarma: senkronsuz medyan {np.median(t_yok):.2f} ms; "
          f"senkronlu {np.median(t_var):.2f} ms (içeride CPU'ya dönen adım var)")
    del a

    baslik("7. Bellek")
    for yad, d, bayt in [("SIFT + oran", 128, 4), ("ORB + Hamming", 32, 1),
                         ("SuperPoint + LightGlue", 256, 4), ("XFeat + karşılıklı NN", 64, 4)]:
        if yad in yontemler:
            print(f"{yad:24s} tanımlayıcı: {N_BUTCE * d * bayt / 1024:6.0f} KiB / görüntü")
    print(f"model ağırlığı: SuperPoint {parametre_mib(y.sp):.2f} MiB, "
          f"LightGlue {parametre_mib(y.lg):.2f} MiB"
          + (f", XFeat {parametre_mib(yontemler['XFeat + karşılıklı NN'].xf.net):.2f} MiB"
             if xfeat_var else ""))
    gpu_bellek = {}
    for yad in ("SuperPoint + LightGlue", "XFeat + karşılıklı NN"):
        if yad in yontemler:
            tb, tp = gpu_tepe_mib(yontemler[yad], g1, g2)
            gpu_bellek[yad] = tp
            print(f"{yad:24s} GPU: önceden ayrılmış {tb:.1f} MiB; bir çift için ek tepe {tp:.1f} MiB")
    print(f"toplam GPU tepe (süreç): {torch.cuda.max_memory_reserved() / 2 ** 20:.1f} MiB ayrılmış "
          f"(eşik 6144: {'geçti' if torch.cuda.max_memory_reserved() < 6 * 2 ** 30 else 'KALDI'})")
    ws, pk = surec_bellegi_mib()
    print(f"süreç çalışma kümesi {ws:.0f} MiB, tepe {pk:.0f} MiB (bütün betik; yöntem başına değil)")

    baslik("8. Sonuç tablosu ve şekiller")
    satirlar = ["| Yöntem | MMA@1 | MMA@3 | MMA@5 | Köşe hatası medyan (px) | H doğru @3 px "
                "| CPU ms (çık. + eşl.) | GPU ms (çık. + eşl.) | Tanımlayıcı KiB |",
                "|---|---|---|---|---|---|---|---|---|"]
    kib = {"SIFT + oran": 512, "ORB + Hamming": 32, "SuperPoint + LightGlue": 1024,
           "XFeat + karşılıklı NN": 256}
    for yad, son in sonuclar.items():
        ke = np.array([r["ke"] for r in son])
        cpu = sureler.get((yad, "CPU"))
        gpu = sureler.get((yad, "GPU"))
        fmt = (lambda s: f"{s[0]:.1f} + {s[1]:.1f}" if s else "—")
        satirlar.append(f"| {yad} | {mma(son, 1):.3f} | {mma(son, 3):.3f} | {mma(son, 5):.3f} | "
                        f"{np.median(ke):.2f} | {np.mean(ke <= 3):.3f} | {fmt(cpu)} | {fmt(gpu)} | "
                        f"{kib[yad]} |")
    kosul = (f"\n{len(ciftler)} çift, {W}x{H} (graf 640x512), N = {N_BUTCE} nokta/görüntü, "
             f"MAGSAC eşiği {RANSAC_ESIK} px; süre: ısınma 5, tekrar 30, medyan; "
             f"OpenCV {cv2.__version__}, torch {torch.__version__}, lightglue (resmî depo), "
             f"{torch.cuda.get_device_name(0)}.\n")
    tablo = "\n".join(satirlar) + "\n" + kosul
    (CIKTI / "0028_sonuc_tablosu.md").write_text(tablo, encoding="utf-8")
    print(tablo)
    print("tablo satır sayısı:", len(satirlar), "| dosya:", "cikti/0028_sonuc_tablosu.md")
    sekil_eslesmeler(sonuclar, ciftler, "graf1-graf3")
    sekil_mma(sonuclar, kategoriler)
    sekil_homografi_sure(sonuclar, sureler)
    print("şekiller: 0028_ornek_eslesmeler.png, 0028_mma.png, 0028_homografi_sure.png")
    print("lightglue paket yolu:", Path(lightglue.__file__).parent.name)


if __name__ == "__main__":
    main()
