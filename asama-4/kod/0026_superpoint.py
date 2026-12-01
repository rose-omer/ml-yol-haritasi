"""Ders 0026: SuperPoint — öz-denetimli öznitelik noktası.

Çalıştırma (GPU, tek süreç; kilit ve bellek kapısı):
  python araclar/gpu_calistir.py asama-4/.venv-gpu/Scripts/python.exe asama-4/kod/0026_superpoint.py

Bölümler:
  1. Elle örnek: hücre softmax'ı, derinlikten uzaya, çapraz entropi, eşleşme matrisi S,
     hinge kaybı, iki kübik ağırlıklar, NMS.
  2. Mimari: katman şekilleri ve parametre sayısı.
  3. Önceden eğitilmiş SuperPoint ile çıkarım (vtest.avi karesi), kendi çözümümüzle karşılaştırma, süre.
  4. Homografik uyarlamanın küçük sürümü (NumPy + warpPerspective) ve tekrarlanabilirlik.
  5. SIFT, ORB ve SuperPoint: tekrarlanabilirlik ve homografi doğruluğu (+ DISK, ALIKED, XFeat).
  6. Kayıp: dedektör çapraz entropisi ve tanımlayıcı hinge kaybı gerçek bir çiftte.
"""
import sys
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import maximum_filter

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KOK = Path(__file__).resolve().parents[1]
VERI = KOK / "veri" / "opencv"
CIKTI = KOK / "kod" / "cikti"
CIKTI.mkdir(exist_ok=True)
URL = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/"
DOSYALAR = ["vtest.avi", "building.jpg", "graf1.png", "box_in_scene.png", "fruits.jpg", "messi5.jpg"]
for ad in DOSYALAR:
    if not (VERI / ad).exists():
        print(f"eksik: {VERI / ad}\nindir: {URL}{ad}")
        sys.exit(1)

from lightglue import ALIKED, DISK, SuperPoint  # noqa: E402
from lightglue.superpoint import simple_nms  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
np.set_printoptions(precision=6, suppress=True, linewidth=110)
TOHUM = 26
rng = np.random.default_rng(TOHUM)
torch.manual_seed(TOHUM)
cv2.setRNGSeed(TOHUM)
cihaz = torch.device("cuda")
T0 = time.perf_counter()


def softmax(x, eksen=-1):
    e = np.exp(x - x.max(axis=eksen, keepdims=True))
    return e / e.sum(axis=eksen, keepdims=True)


def derinlikten_uzaya(p, s):
    """p: (Hc, Wc, s*s) -> (Hc*s, Wc*s). Kanal k = r*s + c, hücre içi (satır r, sütun c)."""
    Hc, Wc, _ = p.shape
    return p.reshape(Hc, Wc, s, s).transpose(0, 2, 1, 3).reshape(Hc * s, Wc * s)


def uygula(H, p):
    """x' ~ H x; p: (N, 2) satır vektörleri."""
    q = np.c_[p, np.ones(len(p))] @ H.T
    return q[:, :2] / q[:, 2:]


def kubik(x, a):
    """SZ (3.79): iki kübik ara değer çekirdeği."""
    x = abs(x)
    if x < 1:
        return 1 - (a + 3) * x**2 + (a + 2) * x**3
    if x < 2:
        return a * (x - 1) * (x - 2) ** 2
    return 0.0


def nms_np(s, r):
    """lightglue simple_nms'in NumPy karşılığı: (2r+1)x(2r+1) pencerede en büyük + 2 tur düzeltme."""
    def mp(a, cval):
        return maximum_filter(a, size=2 * r + 1, mode="constant", cval=cval)
    sifir = np.zeros_like(s)
    maks = s == mp(s, -np.inf)
    for _ in range(2):
        bas = mp(maks.astype(np.float32), 0.0) > 0
        bs = np.where(bas, sifir, s)
        yeni = bs == mp(bs, -np.inf)
        maks = maks | (yeni & ~bas)
    return np.where(maks, s, sifir)


# ---------------------------------------------------------------------------
print("=== 1. Elle örnek ===")
print("-- 1a. hücre softmax'ı ve derinlikten uzaya (hücre 2x2: 4 konum + 'nokta yok') --")
X = np.array([[[2.0, 0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0, 3.0]]])  # (Hc=1, Wc=2, 5)
P = softmax(X)
print("exp(A) =", np.exp(X[0, 0]), " toplam =", round(np.exp(X[0, 0]).sum(), 6))
print("olasılık A =", P[0, 0])
print("exp(B) =", np.exp(X[0, 1]), " toplam =", round(np.exp(X[0, 1]).sum(), 6))
print("olasılık B =", P[0, 1])
isi = derinlikten_uzaya(P[..., :-1], 2)
print("ısı haritası (2x4):\n", isi)
ps = F.pixel_shuffle(torch.tensor(P[..., :-1]).permute(2, 0, 1)[None], 2)[0, 0].numpy()
print("pixel_shuffle ile en büyük fark:", np.abs(ps - isi).max())

print("-- 1b. çapraz entropi, denklem (3) --")
y = np.array([0, 4])  # A: nokta hücre içi konum 0'da; B: nokta yok (kanal 4)
lp = -np.log(P[0, [0, 1], y])
print("l_p(A, y=0) =", round(lp[0], 6), " l_p(B, y=4) =", round(lp[1], 6), " L_p =", round(lp.mean(), 6))
lt = F.cross_entropy(torch.tensor(X[0]), torch.tensor(y)).item()
print("torch cross_entropy =", round(lt, 6), " fark =", abs(lt - lp.mean()))

print("-- 1c. eşleşme matrisi S, denklem (4): 2x2 hücre, H = öteleme (6, -2) --")
Hk = np.array([[1.0, 0, 6], [0, 1, -2], [0, 0, 1]])
merkez = np.array([[8 * w + 3.5, 8 * h + 3.5] for h in range(2) for w in range(2)])
Hp = uygula(Hk, merkez)
print("hücre merkezleri p_hw:", merkez.tolist())
print("H p_hw             :", Hp.tolist())
uz = np.linalg.norm(Hp[:, None] - merkez[None], axis=2)
S = (uz <= 8).astype(int)
print("uzaklıklar ||Hp_hw - p_h'w'||:\n", uz)
print("S:\n", S, "\nhücre başına pozitif sayısı:", S.sum(1))

print("-- 1d. tanımlayıcı hinge kaybı, denklem (6): lambda_d=250, m_p=1, m_n=0.2 --")
d = np.array([0.6, 0.8])
ciftler = [(np.array([0.8, 0.6]), 1), (np.array([0.0, 1.0]), 0), (np.array([0.8, -0.6]), 0)]
for dd, s in ciftler:
    ic = float(d @ dd) + 0.0
    ic = 0.0 if abs(ic) < 1e-12 else ic
    l = 250 * s * max(0, 1 - ic) + (1 - s) * max(0, ic - 0.2)
    print(f"d'={dd.tolist()}, s={s}: d.d'={ic:.6f}, l_d={l:.6f}")

print("-- 1e. iki kübik ağırlıklar ve örnekleme --")
for a in (-0.5, -0.75):
    w = [kubik(t, a) for t in (1.25, 0.25, 0.75, 1.75)]
    print(f"a={a}: t=0.25 ağırlıkları (komşu -1, 0, +1, +2) =", np.round(w, 6), " toplam =", round(sum(w), 6),
          " rampa (0,1,2,3) ->", round(float(np.dot(w, [0, 1, 2, 3])), 6))
wy = [kubik(t, -0.75) for t in (1.5, 0.5, 0.5, 1.5)]
print("a=-0.75: t=0.5 ağırlıkları =", np.round(wy, 6))
Dk = np.stack([np.tile(np.arange(4.0), (4, 1)), np.tile(np.arange(4.0)[:, None], (1, 4))])  # (2,4,4)
wx = np.array([kubik(t, -0.75) for t in (1.25, 0.25, 0.75, 1.75)])
elle = np.einsum("i,cij,j->c", np.array(wy), Dk, wx)
print("elle (u=1.25, v=1.5):", elle, " norm =", round(np.linalg.norm(elle), 6), " birim =", elle / np.linalg.norm(elle))
izgara = torch.tensor([[[[1.25 / 3 * 2 - 1, 1.5 / 3 * 2 - 1]]]], dtype=torch.float64)
gs = F.grid_sample(torch.tensor(Dk)[None], izgara, mode="bicubic", align_corners=True)[0, :, 0, 0].numpy()
print("grid_sample bicubic:", gs, " fark:", np.abs(gs - elle).max())

print("-- 1f. NMS (yarıçap 1, 3x3 pencere) --")
s5 = np.array([[0.1, 0.2, 0.1, 0, 0], [0.2, 0.9, 0.3, 0, 0], [0.1, 0.3, 0.8, 0, 0.4],
               [0, 0, 0, 0, 0.5], [0, 0, 0.6, 0, 0]], dtype=np.float32)
n_np = nms_np(s5, 1)
n_lg = simple_nms(torch.tensor(s5)[None], 1)[0].numpy()
print("kalan (satır, sütun, skor):", [(int(i), int(j), round(float(n_np[i, j]), 6)) for i, j in zip(*np.nonzero(n_np))])
print("lightglue simple_nms ile fark:", np.abs(n_np - n_lg).max())

# ---------------------------------------------------------------------------
print("\n=== 2. Mimari ===")
sp = SuperPoint().eval().to(cihaz)
nn = torch.nn
toplam = 0
for ad, m in sp.named_children():
    if isinstance(m, nn.Conv2d):
        k = m.kernel_size[0]
        elle_n = m.in_channels * m.out_channels * k * k + m.out_channels
        n = sum(p.numel() for p in m.parameters())
        toplam += n
        print(f"{ad:7s} ağırlık {tuple(m.weight.shape)!s:20s} parametre {n:7d} (elle {elle_n})")
print("toplam parametre:", toplam)
print("BatchNorm katmanı:", sum(isinstance(m, nn.BatchNorm2d) for m in sp.modules()))


def kodlayici(x):
    r = sp.relu
    x = sp.pool(r(sp.conv1b(r(sp.conv1a(x)))))
    x = sp.pool(r(sp.conv2b(r(sp.conv2a(x)))))
    x = sp.pool(r(sp.conv3b(r(sp.conv3a(x)))))
    return r(sp.conv4b(r(sp.conv4a(x))))


def basliklar(B):
    X = sp.convPb(sp.relu(sp.convPa(B)))  # (b, 65, Hc, Wc) logit
    D = sp.convDb(sp.relu(sp.convDa(B)))  # (b, 256, Hc, Wc)
    return X, D


def isi_haritasi(X):
    return F.pixel_shuffle(F.softmax(X, 1)[:, :-1], 8)[:, 0]


with torch.inference_mode():
    x0 = torch.zeros(1, 1, 240, 320, device=cihaz)
    B0 = kodlayici(x0)
    X0, D0 = basliklar(B0)
    print("girdi", tuple(x0.shape), "-> B", tuple(B0.shape), "-> X", tuple(X0.shape), "-> D", tuple(D0.shape),
          "-> ısı", tuple(isi_haritasi(X0).shape))
    r64 = torch.rand(1, 64, 30, 40, generator=torch.Generator().manual_seed(TOHUM))
    a1 = F.pixel_shuffle(r64, 8)[0, 0].numpy()
    a2 = r64.permute(0, 2, 3, 1).reshape(1, 30, 40, 8, 8).permute(0, 1, 3, 2, 4).reshape(1, 240, 320)[0].numpy()
    a3 = derinlikten_uzaya(r64[0].permute(1, 2, 0).numpy(), 8)
    print("derinlikten uzaya: pixel_shuffle - lightglue farkı", np.abs(a1 - a2).max(), "; - NumPy farkı", np.abs(a1 - a3).max())

# ---------------------------------------------------------------------------
print("\n=== 3. Çıkarım: vtest.avi karesi 100 ===")


def video_kare(i):
    cap = cv2.VideoCapture(str(VERI / "vtest.avi"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, kare = cap.read()
    cap.release()
    return cv2.cvtColor(kare, cv2.COLOR_BGR2GRAY)


def tensor(gri):
    return torch.from_numpy(gri).float().div(255)[None, None].to(cihaz)


kare = video_kare(100)
print("kare boyutu:", kare.shape)
t = tensor(kare)
with torch.inference_mode():
    paket = sp({"image": t})
    B = kodlayici(t)
    X, D = basliklar(B)
kp_p = paket["keypoints"][0].cpu().numpy()
print("paket: nokta sayısı", len(kp_p), " tanımlayıcı", tuple(paket["descriptors"].shape))
# kendi çözümümüz: NumPy softmax + derinlikten uzaya + NMS + kenar + eşik
Xn = X[0].permute(1, 2, 0).cpu().numpy().astype(np.float64)
isi_np = derinlikten_uzaya(softmax(Xn)[..., :-1], 8).astype(np.float32)
isi_t = isi_haritasi(X)[0].cpu().numpy()
print("ısı haritası NumPy - torch en büyük fark:", float(np.abs(isi_np - isi_t).max()))
n = nms_np(isi_t, 4)
n[:4], n[-4:], n[:, :4], n[:, -4:] = -1, -1, -1, -1
yy, xx = np.nonzero(n > 0.0005)
kp_k = np.c_[xx, yy].astype(np.float32)
a_set = {tuple(p) for p in kp_p.astype(int).tolist()}
b_set = {tuple(p) for p in kp_k.astype(int).tolist()}
print("kendi çözüm: nokta sayısı", len(kp_k), " ortak", len(a_set & b_set), " yalnız paket", len(a_set - b_set),
      " yalnız kendi", len(b_set - a_set))
# tanımlayıcı: makaledeki iki kübik (ham D, sonra L2) ve paketteki iki doğrusal (önce L2)
Dn = F.normalize(D, dim=1)
Hc, Wc = D.shape[-2:]
kp_t = torch.from_numpy(kp_p).to(cihaz)
u = (kp_t[:, 0] - 3.5) / 8
v = (kp_t[:, 1] - 3.5) / 8
izg = torch.stack([u / (Wc - 1) * 2 - 1, v / (Hc - 1) * 2 - 1], -1)[None, None]
with torch.inference_mode():
    d_kub = F.normalize(F.grid_sample(D, izg, mode="bicubic", align_corners=True)[0, :, 0], dim=0).T
    d_dog = F.normalize(F.grid_sample(Dn, izg, mode="bilinear", align_corners=True)[0, :, 0], dim=0).T
d_pak = paket["descriptors"][0]
cos_kub = (d_kub * d_pak).sum(1).cpu().numpy()
cos_dog = (d_dog * d_pak).sum(1).cpu().numpy()
print(f"kosinüs(iki kübik, paket): ortalama {cos_kub.mean():.6f}, en küçük {cos_kub.min():.6f}")
print(f"kosinüs(iki doğrusal + hücre merkezi, paket): ortalama {cos_dog.mean():.6f}, en küçük {cos_dog.min():.6f}")
# paketin kendi eşlemesi: (x - s/2 + 0.5) / (W_c*s - s/2 - 0.5) * 2 - 1
izg_p = torch.stack([(kp_t[:, 0] - 3.5) / (Wc * 8 - 4.5), (kp_t[:, 1] - 3.5) / (Hc * 8 - 4.5)], -1) * 2 - 1
with torch.inference_mode():
    d_pk = F.normalize(F.grid_sample(Dn, izg_p[None, None], mode="bilinear", align_corners=True)[0, :, 0], dim=0).T
print(f"paket eşlemesiyle iki doğrusal - paket: en büyük fark {(d_pk - d_pak).abs().max().item():.2e}")
dx = ((kp_t[:, 0] - 3.5) / (Wc * 8 - 4.5) * (Wc - 1) - u).abs()
print(f"iki eşlemenin hücre koordinatı farkı: ortalama {dx.mean().item():.4f}, en büyük {dx.max().item():.4f} hücre")
print("tanımlayıcı normu: en küçük", round(float(d_pak.norm(dim=1).min()), 6), "en büyük", round(float(d_pak.norm(dim=1).max()), 6))


def sure_olc(fn, isinma, tekrar, gpu=True):
    for _ in range(isinma):
        fn()
    if gpu:
        torch.cuda.synchronize()
    ss = []
    for _ in range(tekrar):
        a = time.perf_counter()
        fn()
        if gpu:
            torch.cuda.synchronize()
        ss.append((time.perf_counter() - a) * 1000)
    return float(np.median(ss))


k480 = cv2.resize(kare, (640, 480), interpolation=cv2.INTER_AREA)
t480 = tensor(k480)
with torch.inference_mode():
    ms_ag = sure_olc(lambda: basliklar(kodlayici(t480)), 10, 50)
    ms_tum = sure_olc(lambda: sp({"image": t480}), 10, 50)
print(f"480x640 GPU yalnız ağ: {ms_ag:.2f} ms; tam (NMS + örnekleme dahil): {ms_tum:.2f} ms (10 ısınma, 50 tekrar, medyan)")

# ---------------------------------------------------------------------------
print("\n=== 4. Homografik uyarlama (küçük sürüm) ===")


def kesik_normal(ort, std, sinir):
    while True:
        v = rng.normal(ort, std)
        if abs(v - ort) <= sinir:
            return v


def rastgele_homografi(W, H, kirp=0.85, olcek=0.1, persp=0.15, aci=25.0):
    """Şekil 6 (SP §5.2): merkez kırpma -> simetrik perspektif -> ölçek -> öteleme -> dönme.
    Kaynak görüntüde bir yama seçilir; H yamayı bütün kareye taşır: x_egik ~ H x."""
    sinir = np.array([W - 1, H - 1])

    def icinde(q):
        return q.min() >= 0 and (q <= sinir).all()

    cx, cy = W / 2, H / 2
    w2, h2 = kirp * W / 2, kirp * H / 2
    for _ in range(100):
        # 1) merkez kırpma: TL, TR, BR, BL
        yama = np.array([[cx - w2, cy - h2], [cx + w2, cy - h2], [cx + w2, cy + h2], [cx - w2, cy + h2]])
        # 2) simetrik perspektif: bir dikey kenar kısalır, öteki aynı miktar uzar; kenarlar yatayda kayar
        p = kesik_normal(0, persp / 2, persp) * h2
        yama += np.array([[0, p], [0, -p], [0, p], [0, -p]])
        hs, hd = kesik_normal(0, persp / 2, persp) * w2, kesik_normal(0, persp / 2, persp) * w2
        yama += np.array([[hs, 0], [hd, 0], [hd, 0], [hs, 0]])
        # 3) ölçek (yama merkezine göre)
        m = yama.mean(0)
        yama = m + (yama - m) * kesik_normal(1, olcek / 2, olcek)
        # 4) öteleme: yama görüntü içinde kalacak aralıktan düzgün
        alt, ust = -yama.min(0), sinir - yama.max(0)
        if (alt > ust).any():
            continue
        yama += rng.uniform(alt, ust)
        # 5) düzlem içi dönme: yama içeride kalan bir açı
        m = yama.mean(0)
        for _ in range(50):
            th = np.deg2rad(rng.uniform(-aci, aci))
            R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            aday = m + (yama - m) @ R.T
            if icinde(aday):
                yama = aday
                break
        if icinde(yama):
            break
    hedef = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], dtype=np.float32)
    return cv2.getPerspectiveTransform(yama.astype(np.float32), hedef).astype(np.float64)


TEST_AYAR = dict(kirp=0.85, olcek=0.1, persp=0.1, aci=10.0)
HA_AYAR = dict(kirp=0.85, olcek=0.2, persp=0.2, aci=25.0)


def isik_degistir(g):
    kazanc, gama = rng.uniform(0.7, 1.3), rng.uniform(0.7, 1.5)
    out = 255 * kazanc * (g / 255.0) ** gama + rng.normal(0, 4, g.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def sp_isi(goruntuler):
    """f_theta: SuperPoint'in yoğun ısı haritası (NMS öncesi). goruntuler: (N, H, W) uint8."""
    out = []
    with torch.inference_mode():
        for i in range(0, len(goruntuler), 25):
            tb = torch.from_numpy(np.stack(goruntuler[i:i + 25])).float().div(255)[:, None].to(cihaz)
            out.append(isi_haritasi(basliklar(kodlayici(tb))[0]).cpu().numpy())
    return np.concatenate(out)


def harris_isi(goruntuler):
    out = []
    for g in goruntuler:
        r = np.maximum(cv2.cornerHarris(g.astype(np.float32), 3, 3, 0.04), 0)
        out.append(r / max(r.max(), 1e-12))
    return np.stack(out).astype(np.float32)


def homografik_uyarlama(gri, dedektor, Nh_list):
    """Denklem (10): F(I) = 1/Nh sum H_i^-1 f(H_i(I)); geçerli piksel sayısına bölünür.
    Nh_list'teki her Nh için birikmiş ortalamayı döndürür (ilk H birim matristir)."""
    Hh, Ww = gri.shape
    Nmax = max(Nh_list)
    Hs = [np.eye(3)] + [rastgele_homografi(Ww, Hh, **HA_AYAR) for _ in range(Nmax - 1)]
    egik = [cv2.warpPerspective(gri, H, (Ww, Hh), flags=cv2.INTER_LINEAR) for H in Hs]
    isiler = dedektor(egik)
    bir = np.ones((Hh, Ww), np.float32)
    bir[:4], bir[-4:], bir[:, :4], bir[:, -4:] = 0, 0, 0, 0
    top = np.zeros((Hh, Ww), np.float64)
    say = np.zeros((Hh, Ww), np.float64)
    sonuc = {}
    for i, (H, m) in enumerate(zip(Hs, isiler), 1):
        Hi = np.linalg.inv(H)
        gecerli = cv2.warpPerspective(bir, Hi, (Ww, Hh), flags=cv2.INTER_NEAREST)
        top += cv2.warpPerspective(m * bir, Hi, (Ww, Hh), flags=cv2.INTER_LINEAR)
        say += gecerli
        if i in Nh_list:
            sonuc[i] = (top / np.maximum(say, 1)).astype(np.float32)
    return sonuc


def nokta_sec(isi, k=300, r=4, esik=0.0):
    n = nms_np(isi, r)
    n[:4], n[-4:], n[:, :4], n[:, -4:] = 0, 0, 0, 0
    yy, xx = np.nonzero(n > esik)
    sk = n[yy, xx]
    sira = np.argsort(-sk, kind="stable")[:k]
    return np.c_[xx[sira], yy[sira]].astype(np.float64)


def ortak_bolge(p, H, W, Hh):
    q = uygula(H, p)
    ic = (q[:, 0] >= 0) & (q[:, 0] <= W - 1) & (q[:, 1] >= 0) & (q[:, 1] <= Hh - 1)
    return p[ic], q[ic]


def tekrarlanabilirlik(p1, p2, H, W, Hh, eps=3.0):
    """Denklem (13)-(14), ortak görüş bölgesinde."""
    if len(p1) == 0 or len(p2) == 0:
        return 0.0
    p1i, q1 = ortak_bolge(p1, H, W, Hh)  # görüntü 1'in ortak bölgedeki noktaları ve 2'deki yerleri
    p2i, q2 = ortak_bolge(p2, np.linalg.inv(H), W, Hh)
    if len(q1) == 0 or len(q2) == 0:
        return 0.0
    d12 = np.linalg.norm(q1[:, None] - p2i[None], axis=2).min(1) <= eps
    d21 = np.linalg.norm(q2[:, None] - p1i[None], axis=2).min(1) <= eps
    return (d12.sum() + d21.sum()) / (len(q1) + len(q2))


def kirp_boyutla(g, W, Hh):
    h, w = g.shape
    if w / h > W / Hh:
        yeni = int(round(h * W / Hh))
        g = g[:, (w - yeni) // 2:(w - yeni) // 2 + yeni]
    else:
        yeni = int(round(w * Hh / W))
        g = g[(h - yeni) // 2:(h - yeni) // 2 + yeni]
    return cv2.resize(g, (W, Hh), interpolation=cv2.INTER_AREA)


temel = [(f"vtest#{i}", video_kare(i)) for i in (0, 160, 320, 480, 640)]
temel += [(ad, cv2.imread(str(VERI / ad), cv2.IMREAD_GRAYSCALE)) for ad in DOSYALAR[1:]]
gor480 = [(ad, kirp_boyutla(g, 640, 480)) for ad, g in temel]
ciftler = []
for ad, g in gor480:
    for _ in range(4):
        H = rastgele_homografi(640, 480, **TEST_AYAR)
        g2 = isik_degistir(cv2.warpPerspective(g, H, (640, 480), flags=cv2.INTER_LINEAR))
        ciftler.append((ad, g, g2, H))
print("test çifti:", len(ciftler), "(10 görüntü x 4 homografi, ikinci görüntüde ışık değişimi)")
Skuc = np.diag([0.5, 0.5, 1.0])
kucuk = [(cv2.resize(a, (320, 240), interpolation=cv2.INTER_AREA), cv2.resize(b, (320, 240), interpolation=cv2.INTER_AREA),
          Skuc @ H @ np.linalg.inv(Skuc)) for _, a, b, H in ciftler]
H_ornek = rastgele_homografi(320, 240, **HA_AYAR)
print("örnek HA homografisi (h33=1):\n", H_ornek / H_ornek[2, 2])

NH = [1, 10, 30, 100]
ha_sonuc = {}
ha_cift = kucuk[::4][:10] + kucuk[1::4][:10]  # 20 çift
a = time.perf_counter()
for ad_d, ded in (("SuperPoint", sp_isi), ("Harris", harris_isi)):
    reps = {n: [] for n in NH}
    sayi = {n: [] for n in NH}
    for g1, g2, H in ha_cift:
        r1 = homografik_uyarlama(g1, ded, NH)
        r2 = homografik_uyarlama(g2, ded, NH)
        for n in NH:
            p1, p2 = nokta_sec(r1[n]), nokta_sec(r2[n])
            reps[n].append(tekrarlanabilirlik(p1, p2, H, 320, 240))
            sayi[n].append((len(p1) + len(p2)) / 2)
    ha_sonuc[ad_d] = reps
    for n in NH:
        print(f"{ad_d:10s} Nh={n:3d}: tekrarlanabilirlik {np.mean(reps[n]):.3f} (20 çift, eps=3, en çok 300 nokta,"
              f" ort. nokta {np.mean(sayi[n]):.0f})")
print(f"HA süresi: {time.perf_counter() - a:.1f} s")
ha_ornek_sp = homografik_uyarlama(kucuk[0][0], sp_isi, [1, 100])
ha_ornek_h = homografik_uyarlama(kucuk[0][0], harris_isi, [1, 100])

# ---------------------------------------------------------------------------
print("\n=== 5. Karşılaştırma: tekrarlanabilirlik (240x320, 300 nokta) ===")


def acgozlu_nms(xy, skor, r, k):
    """Klasik dedektörler için kare pencereli açgözlü NMS (Chebyshev uzaklığı <= r bastırılır)."""
    sira = np.argsort(-skor, kind="stable")
    tut = []
    for i in sira:
        if all(max(abs(xy[i, 0] - xy[j, 0]), abs(xy[i, 1] - xy[j, 1])) > r for j in tut):
            tut.append(i)
            if len(tut) == k:
                break
    return xy[tut]


sift = cv2.SIFT_create()
orb = cv2.ORB_create(nfeatures=3000)


def klasik_nokta(det, g, r, k=300):
    kps = det.detect(g, None)
    if not kps:
        return np.zeros((0, 2))
    xy = np.array([kp.pt for kp in kps])
    sk = np.array([kp.response for kp in kps])
    return acgozlu_nms(xy, sk, r, k)


rep = {}
for r in (4, 8):
    sonuc = {"SuperPoint": [], "SIFT": [], "ORB": []}
    for g1, g2, H in kucuk:
        i1, i2 = sp_isi([g1, g2])
        sonuc["SuperPoint"].append(tekrarlanabilirlik(nokta_sec(i1, 300, r, 0.0005), nokta_sec(i2, 300, r, 0.0005),
                                                      H, 320, 240))
        sonuc["SIFT"].append(tekrarlanabilirlik(klasik_nokta(sift, g1, r), klasik_nokta(sift, g2, r), H, 320, 240))
        sonuc["ORB"].append(tekrarlanabilirlik(klasik_nokta(orb, g1, r), klasik_nokta(orb, g2, r), H, 320, 240))
    rep[r] = {k: float(np.mean(v)) for k, v in sonuc.items()}
    print(f"NMS={r}: " + ", ".join(f"{k} {v:.3f}" for k, v in rep[r].items()))

print("\n=== 5b. Homografi doğruluğu (480x640, en çok 1000 nokta, en yakın komşu + RANSAC 3 px) ===")


def kose_hatasi(Hk, H, W=640, Hh=480):
    c = np.array([[0, 0], [W - 1, 0], [W - 1, Hh - 1], [0, Hh - 1]], dtype=np.float64)
    return float(np.linalg.norm(uygula(H, c) - uygula(Hk, c), axis=1).mean())


def opencv_cikar(det, norm):
    bf = cv2.BFMatcher(norm)

    def f(g):
        kps, d = det.detectAndCompute(g, None)
        return np.array([k.pt for k in kps]).reshape(-1, 2), d
    return f, bf


def ag_cikar(model, rgb=False):
    def f(g):
        t = tensor(g)
        if rgb:
            t = t.expand(-1, 3, -1, -1)
        with torch.inference_mode():
            o = model({"image": t})
        return o["keypoints"][0].cpu().numpy(), o["descriptors"][0].cpu().numpy().astype(np.float32)
    return f, cv2.BFMatcher(cv2.NORM_L2)


yontemler = {
    "SIFT": opencv_cikar(cv2.SIFT_create(nfeatures=1000), cv2.NORM_L2),
    "ORB": opencv_cikar(cv2.ORB_create(nfeatures=1000), cv2.NORM_HAMMING),
    "SuperPoint": ag_cikar(SuperPoint(max_num_keypoints=1000).eval().to(cihaz)),
    "DISK": ag_cikar(DISK(max_num_keypoints=1000).eval().to(cihaz), rgb=True),
    "ALIKED": ag_cikar(ALIKED(max_num_keypoints=1000).eval().to(cihaz), rgb=True),
}
try:
    xfeat = torch.hub.load("verlab/accelerated_features", "XFeat", pretrained=True, top_k=1000,
                           trust_repo=True, verbose=False)

    def xfeat_f(g):
        with torch.inference_mode():
            o = xfeat.detectAndCompute(torch.from_numpy(g).float()[None, None].to(xfeat.dev), top_k=1000)[0]
        return o["keypoints"].cpu().numpy(), o["descriptors"].cpu().numpy().astype(np.float32)
    yontemler["XFeat"] = (xfeat_f, cv2.BFMatcher(cv2.NORM_L2))
except Exception as e:  # isteğe bağlı
    xfeat = None
    print("XFeat: çalıştırılmadı:", type(e).__name__, str(e)[:120])

hdog = {}
for ad, (f, bf) in yontemler.items():
    for g in (ciftler[0][1], ciftler[0][2], ciftler[0][1]):  # ısınma
        f(g)
    hatalar, sureler, sayilar = [], [], []
    for _, g1, g2, H in ciftler:
        a = time.perf_counter()
        k1, d1 = f(g1)
        torch.cuda.synchronize()
        sureler.append((time.perf_counter() - a) * 1000)
        k2, d2 = f(g2)
        sayilar.append((len(k1) + len(k2)) / 2)
        Hk = None
        if d1 is not None and d2 is not None and len(k1) >= 4 and len(k2) >= 4:
            es = bf.match(d1, d2)
            if len(es) >= 4:
                a1 = np.float32([k1[m.queryIdx] for m in es])
                a2 = np.float32([k2[m.trainIdx] for m in es])
                Hk, _ = cv2.findHomography(a1, a2, cv2.RANSAC, 3.0)
        hatalar.append(kose_hatasi(Hk, H) if Hk is not None else np.inf)
    h = np.array(hatalar)
    hdog[ad] = [float((h <= e).mean()) for e in (1, 3, 5)]
    print(f"{ad:10s} eps=1: {hdog[ad][0]:.3f}  eps=3: {hdog[ad][1]:.3f}  eps=5: {hdog[ad][2]:.3f}"
          f"  medyan köşe hatası {np.median(h):.2f} px  ort. nokta {np.mean(sayilar):.0f}"
          f"  çıkarma medyanı {np.median(sureler):.2f} ms")
sp_cpu = SuperPoint().eval()
tc = torch.from_numpy(k480).float().div(255)[None, None]
cpu_fn = {"SuperPoint": lambda: sp_cpu({"image": tc})}
if xfeat is not None:
    xfeat.dev = torch.device("cpu")
    xfeat.net = xfeat.net.cpu()
    cpu_fn["XFeat"] = lambda: xfeat_f(k480)
cpu_ms = {k: [] for k in cpu_fn}
with torch.inference_mode():
    for f_ in cpu_fn.values():  # ısınma
        f_(), f_()
    for _ in range(10):  # sırayla, aynı yük koşulunda
        for k, f_ in cpu_fn.items():
            a = time.perf_counter()
            f_()
            cpu_ms[k].append((time.perf_counter() - a) * 1000)
print(f"CPU 480x640 (vtest karesi 100), {torch.get_num_threads()} iş parçacığı, 10 tekrar medyanı: "
      + ", ".join(f"{k} {np.median(v):.1f} ms" for k, v in cpu_ms.items()))

# ---------------------------------------------------------------------------
print("\n=== 6. Kayıp: gerçek bir çiftte L_p ve L_d (240x320) ===")
g1, _, _ = kucuk[0]
Hc_ = rastgele_homografi(320, 240, **TEST_AYAR)
g2 = cv2.warpPerspective(g1, Hc_, (320, 240), flags=cv2.INTER_LINEAR)
etiket_isi = homografik_uyarlama(g1, sp_isi, [30])[30]
p1 = nokta_sec(etiket_isi, 300, 4, 0.0)
_, q1 = ortak_bolge(p1, Hc_, 320, 240)


def etiket(p, Hc=30, Wc=40):
    """Hücre etiketi: noktalı hücrede 8*r + c, boş hücrede 64. Aynı hücrede iki nokta: rastgele biri (dipnot 2)."""
    Y = np.full((Hc, Wc), 64, dtype=np.int64)
    pi = np.round(p).astype(int)
    pi = pi[(pi[:, 0] >= 0) & (pi[:, 0] < Wc * 8) & (pi[:, 1] >= 0) & (pi[:, 1] < Hc * 8)]
    cift = 0
    for x, y in pi[rng.permutation(len(pi))]:
        h, w = y // 8, x // 8
        if Y[h, w] != 64:
            cift += 1
            continue
        Y[h, w] = 8 * (y % 8) + (x % 8)
    return Y, cift


Y1, c1 = etiket(p1)
Y2, c2 = etiket(q1)
print(f"etiket: görüntü 1'de {len(p1)} nokta, {(Y1 != 64).sum()} dolu hücre / 1200, aynı hücreye düşen fazlalık {c1}")
print(f"etiket: görüntü 2'de {len(q1)} nokta, {(Y2 != 64).sum()} dolu hücre, fazlalık {c2}")
with torch.inference_mode():
    tb = torch.from_numpy(np.stack([g1, g2])).float().div(255)[:, None].to(cihaz)
    Xb, Db = basliklar(kodlayici(tb))
    Db = F.normalize(Db, dim=1)
    Lp1 = F.cross_entropy(Xb[0:1], torch.from_numpy(Y1)[None].to(cihaz)).item()
    Lp2 = F.cross_entropy(Xb[1:2], torch.from_numpy(Y2)[None].to(cihaz)).item()
Xn1 = Xb[0].permute(1, 2, 0).reshape(-1, 65).cpu().double().numpy()
lse = np.log(np.exp(Xn1 - Xn1.max(1, keepdims=True)).sum(1)) + Xn1.max(1)
Lp1_np = float(np.mean(lse - Xn1[np.arange(1200), Y1.ravel()]))
print(f"L_p(X, Y) = {Lp1:.6f} (NumPy {Lp1_np:.6f}),  L_p(X', Y') = {Lp2:.6f}")
mrk = np.array([[8 * w + 3.5, 8 * h + 3.5] for h in range(30) for w in range(40)])
uzk = np.linalg.norm(uygula(Hc_, mrk)[:, None] - mrk[None], axis=2)
Smat = (uzk <= 8).astype(np.float64)
d1 = Db[0].reshape(256, -1).T.cpu().double().numpy()
d2 = Db[1].reshape(256, -1).T.cpu().double().numpy()
ic = d1 @ d2.T
poz = 250 * Smat * np.maximum(0, 1 - ic)
neg = (1 - Smat) * np.maximum(0, ic - 0.2)
Ld = (poz + neg).sum() / 1200**2
print(f"S: {int(Smat.sum())} pozitif çift / {1200**2}; pozitif hücre başına ort. {Smat.sum(1)[Smat.sum(1) > 0].mean():.3f}")
print(f"d.d' ortalaması: pozitif {ic[Smat == 1].mean():.4f}, negatif {ic[Smat == 0].mean():.4f}")
print(f"L_d = {Ld:.6f}  (pozitif kısmı {poz.sum() / 1200**2:.6f}, negatif kısmı {neg.sum() / 1200**2:.6f})")
Dt1, Dt2 = Db[0].reshape(256, -1).T.double(), Db[1].reshape(256, -1).T.double()
St = torch.from_numpy(Smat).to(cihaz)
it = Dt1 @ Dt2.T
Ld_t = (250 * St * torch.clamp(1 - it, min=0) + (1 - St) * torch.clamp(it - 0.2, min=0)).mean().item()
print(f"torch L_d = {Ld_t:.6f}, fark {abs(Ld_t - Ld):.2e}")
print(f"toplam L = L_p + L_p' + 0.0001 L_d = {Lp1 + Lp2 + 1e-4 * Ld:.6f}")

# ---------------------------------------------------------------------------
print("\n=== Şekiller ===")
kp_sift = np.array([k.pt for k in cv2.SIFT_create(nfeatures=1000).detect(kare, None)])
kp_orb = np.array([k.pt for k in cv2.ORB_create(nfeatures=1000).detect(kare, None)])
fig, ax = plt.subplots(2, 2, figsize=(12, 9.2))
ax[0, 0].imshow(kare, cmap="gray")
ax[0, 0].scatter(kp_p[:, 0], kp_p[:, 1], s=4, c="lime")
ax[0, 0].set_title(f"SuperPoint: {len(kp_p)} nokta (eşik 0,0005, NMS 4)")
ax[0, 1].imshow(np.log10(isi_t + 1e-4), cmap="magma", vmin=-4, vmax=0)
ax[0, 1].set_title("ısı haritası, log10 ölçek (-4 ... 0)")
ax[1, 0].imshow(kare, cmap="gray")
ax[1, 0].scatter(kp_sift[:, 0], kp_sift[:, 1], s=4, c="cyan")
ax[1, 0].set_title(f"SIFT: {len(kp_sift)} nokta")
ax[1, 1].imshow(kare, cmap="gray")
ax[1, 1].scatter(kp_orb[:, 0], kp_orb[:, 1], s=4, c="orange")
ax[1, 1].set_title(f"ORB: {len(kp_orb)} nokta")
for a_ in ax.ravel():
    a_.axis("off")
fig.tight_layout()
fig.savefig(CIKTI / "0026_cikarim.png", dpi=90)
plt.close(fig)
print("yazıldı: 0026_cikarim.png")

fig, ax = plt.subplots(2, 3, figsize=(14, 7.6))
for j, (ad_d, r_) in enumerate((("SuperPoint", ha_ornek_sp), ("Harris", ha_ornek_h))):
    for i, n_ in enumerate((1, 100)):
        ax[j, i].imshow(np.log10(r_[n_] + 1e-4), cmap="magma", vmin=-4, vmax=0)
        p_ = nokta_sec(r_[n_])
        ax[j, i].scatter(p_[:, 0], p_[:, 1], s=6, c="lime")
        ax[j, i].set_title(f"{ad_d}, Nh={n_}: log10 ısı ve 300 nokta")
        ax[j, i].axis("off")
    ax[j, 2].plot(NH, [np.mean(ha_sonuc[ad_d][n_]) for n_ in NH], "o-")
    ax[j, 2].set_xscale("log")
    ax[j, 2].set_xticks(NH, [str(n_) for n_ in NH])
    ax[j, 2].set_xlabel("Nh (homografi sayısı)")
    ax[j, 2].set_ylabel("tekrarlanabilirlik (eps=3)")
    ax[j, 2].set_title(f"{ad_d}: 20 çift ortalaması")
    ax[j, 2].set_ylim(0.70, 0.85)
    ax[j, 2].grid(alpha=0.3)
fig.tight_layout()
fig.savefig(CIKTI / "0026_homografik_uyarlama.png", dpi=90)
plt.close(fig)
print("yazıldı: 0026_homografik_uyarlama.png")

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
adlar = ["SuperPoint", "SIFT", "ORB"]
xk = np.arange(3)
ax[0].bar(xk - 0.18, [rep[4][a_] for a_ in adlar], 0.36, label="NMS=4")
ax[0].bar(xk + 0.18, [rep[8][a_] for a_ in adlar], 0.36, label="NMS=8")
ax[0].set_xticks(xk, adlar)
ax[0].set_ylabel("tekrarlanabilirlik (eps=3)")
ax[0].set_title("240x320, 300 nokta, 40 çift")
ax[0].legend()
ad2 = list(hdog)
xk = np.arange(len(ad2))
for i, e in enumerate((1, 3, 5)):
    ax[1].bar(xk + (i - 1) * 0.26, [hdog[a_][i] for a_ in ad2], 0.26, label=f"eps={e}")
ax[1].set_xticks(xk, ad2)
ax[1].set_ylabel("doğru homografi oranı")
ax[1].set_title("480x640, en çok 1000 nokta, NN + RANSAC")
ax[1].legend()
fig.tight_layout()
fig.savefig(CIKTI / "0026_karsilastirma.png", dpi=90)
plt.close(fig)
print("yazıldı: 0026_karsilastirma.png")
print(f"\ntepe GPU belleği: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
print(f"toplam süre: {time.perf_counter() - T0:.1f} s")
