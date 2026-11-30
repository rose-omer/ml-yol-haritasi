"""Ders 0010 — ORB ve ikili tanımlayıcılar.

Bölümler:
  1. Elle örnek: Hamming (2 bayt), 7x7 yamada yoğunluk merkezi, dört testlik BRIEF, LSH olasılığı, piramit payı
  2. Hamming uzaklığı: dört NumPy yolu, cv2.norm ve BFMatcher ile eşitlik; rastgele bitlerde Binom(256, 1/2);
     bellek ve süre (Hamming ile 128 boyutlu float L2)
  3. BRIEF ve düzgünleştirme: gürültüde bit çevrilme oranı, kuram ve ölçüm
  4. FAST + Harris: ORB'nin 0. düzey seçimini NumPy ile birebir kurma
  5. Piramit: düzey başına nokta payı (geometrik dizi) ve toplam piksel oranı
  6. Yoğunluk merkezi: NumPy açısı ile cv2.ORB açısı; dönme ve ışık değişimi; 90 derecede tanımlayıcı eşitliği
  7. Dönmeye dayanıklılık: BRIEF (yönsüz) ile ORB (yönlü) eşleme oranı
  8. rBRIEF: açgözlü test seçimi; BRIEF, yönlendirilmiş BRIEF, rBRIEF ve OpenCV ORB'nin bit istatistikleri
  9. Eşleme: NumPy karşılıklı en yakın komşu ile BFMatcher(crossCheck); LSH çarpışma olasılığı; FLANN LSH
 10. ORB parametreleri ve CPU bütçesi (vtest.avi), ızgara ile düzgün dağılım
 11. Video: kare başına ms ve eşleşme sayısı (varsayılan vtest.avi; --kamera ile bilgisayar kamerası)
 12. SIFT ile ORB: bilinen homografide doğru eşleşme oranı ve süre
Görüntüler OpenCV örnekleridir (building.jpg, vtest.avi ve diğerleri). 11. bölüm "--kamera" ile
bilgisayar kamerasından 100 kare okur; kamera açılmazsa vtest.avi'ye döner.
Yalnız CPU, yaklaşık iki dakika. Tohum sabit.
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

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
VERI = KOK.parent / "veri" / "opencv"
rng = np.random.default_rng(0)             # tohum sabit
cv2.setRNGSeed(0)
np.set_printoptions(precision=4, suppress=True, linewidth=120)


def oku(ad, renk=False):
    yol = VERI / ad
    if not yol.exists():
        raise SystemExit(f"{yol} yok. İndir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/{ad}")
    return cv2.imread(str(yol), cv2.IMREAD_COLOR if renk else cv2.IMREAD_GRAYSCALE)


def video_kareleri(n):
    yol = VERI / "vtest.avi"
    if not yol.exists():
        raise SystemExit(f"{yol} yok. İndir: https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi")
    cap = cv2.VideoCapture(str(yol))
    kareler = []
    while len(kareler) < n:
        ok, k = cap.read()
        if not ok:
            break
        kareler.append(cv2.cvtColor(k, cv2.COLOR_BGR2GRAY))
    cap.release()
    return kareler


def kamera_kareleri(n, aygit=0):
    """--kamera: bilgisayar kamerasından n gri kare; kamera açılmazsa boş liste."""
    cap = cv2.VideoCapture(aygit)
    kareler = []
    while cap.isOpened() and len(kareler) < n:
        ok, k = cap.read()
        if not ok:
            break
        kareler.append(cv2.cvtColor(k, cv2.COLOR_BGR2GRAY))
    cap.release()
    return kareler


def baslik(s):
    print(f"\n=== {s} ===")


def ms_olc(f, isinma=3, tekrar=30):
    """Isınma + tekrar; medyan ve p95 (ms)."""
    for _ in range(isinma):
        f()
    t = []
    for _ in range(tekrar):
        t0 = time.perf_counter()
        f()
        t.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(t)), float(np.percentile(t, 95))


# ---------------------------------------------------------------- Hamming
POPCOUNT_TABLO = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def hamming_bit(a, b):
    """Tanım: bitleri aç, farklı olanları say."""
    return int(np.count_nonzero(np.unpackbits(a) != np.unpackbits(b)))


def hamming_tablo(a, b):
    """XOR + 256'lık arama tablosu (bayt başına bir okuma)."""
    return int(POPCOUNT_TABLO[np.bitwise_xor(a, b)].sum())


def hamming_bitcount(a, b):
    """XOR + np.bitwise_count (NumPy 2; işlemcinin popcnt komutu)."""
    return int(np.bitwise_count(np.bitwise_xor(a, b)).sum())


def hamming_matris(A, B, blok=256):
    """Bütün çiftler: (n1, 32) ve (n2, 32) uint8 -> (n1, n2) uzaklık.
    32 bayt = 4 tane uint64 sözcük; her çift için 4 XOR + 4 popcount + 3 toplama."""
    A64 = np.ascontiguousarray(A).view(np.uint64)
    B64 = np.ascontiguousarray(B).view(np.uint64)
    D = np.empty((len(A), len(B)), dtype=np.int32)
    for i in range(0, len(A), blok):
        x = np.bitwise_xor(A64[i:i + blok, None, :], B64[None, :, :])
        D[i:i + blok] = np.bitwise_count(x).sum(-1, dtype=np.int32)
    return D


def karsilikli_en_yakin(D):
    """Çapraz denetim: i'nin en yakını j ve j'nin en yakını i ise (i, j) tutulur."""
    j_of_i = D.argmin(1)
    i_of_j = D.argmin(0)
    i = np.arange(D.shape[0])
    tut = i_of_j[j_of_i] == i
    return i[tut], j_of_i[tut]


# ---------------------------------------------------------------- yoğunluk merkezi
def daire_sinir(r):
    """OpenCV ORB'nin umax tablosu: v satırında |u| <= umax[v].
    Önce yuvarlama, sonra 45 derece çevresinde simetri düzeltmesi (orb.cpp)."""
    vmax = int(math.floor(r * math.sqrt(2.0) / 2 + 1))
    vmin = int(math.ceil(r * math.sqrt(2.0) / 2))
    umax = [0] * (r + 2)
    for v in range(vmax + 1):
        umax[v] = int(round(math.sqrt(r * r - v * v)))
    v0 = 0
    for v in range(r, vmin - 1, -1):
        while umax[v0] == umax[v0 + 1]:
            v0 += 1
        umax[v] = v0
        v0 += 1
    return umax[:r + 1]


def daire_ofsetleri(r):
    umax = daire_sinir(r)
    u, v = [], []
    for vv in range(-r, r + 1):
        d = umax[abs(vv)]
        for uu in range(-d, d + 1):
            u.append(uu)
            v.append(vv)
    return np.array(u), np.array(v)


def ic_acilar(I, xs, ys, r=15):
    """Yoğunluk merkezi açısı (derece, [0, 360)), y aşağı.
    m10 = sum u I, m01 = sum v I (daire içinde); theta = atan2(m01, m10)."""
    u, v = daire_ofsetleri(r)
    xs = np.asarray(xs, dtype=np.int64)
    ys = np.asarray(ys, dtype=np.int64)
    deger = I[ys[:, None] + v[None, :], xs[:, None] + u[None, :]].astype(np.float64)
    m10 = deger @ u
    m01 = deger @ v
    return np.degrees(np.arctan2(m01, m10)) % 360.0, m10, m01


# ---------------------------------------------------------------- ORB piramidi ve Harris
def orb_piramidi(img, s=1.2, n_duz=8):
    """OpenCV ORB gibi: her düzey bir öncekinden INTER_LINEAR_EXACT ile küçültülür;
    boyut round(w / s^l)."""
    P = [img]
    for l in range(1, n_duz):
        olc = s ** l
        boy = (int(round(img.shape[1] / olc)), int(round(img.shape[0] / olc)))
        P.append(cv2.resize(P[-1], boy, interpolation=cv2.INTER_LINEAR_EXACT))
    return P


def harris_noktada(I, xs, ys, blok=7, k=0.04):
    """ORB'nin HarrisResponses'ı: 7x7 kutu pencerede ölçeksiz 3x3 Sobel;
    sonuç (4 * blok * 255)^-4 ile ölçeklenir."""
    I = I.astype(np.float64)
    r = blok // 2
    d = np.arange(-r - 1, r + 2)                       # 9x9 komşuluk
    xs = np.asarray(xs)[:, None, None]
    ys = np.asarray(ys)[:, None, None]
    p = I[ys + d[None, :, None], xs + d[None, None, :]]   # (n, 9, 9)
    sag, sol = p[:, :, 2:], p[:, :, :-2]
    alt, ust = p[:, 2:, :], p[:, :-2, :]
    Ix = (sag[:, :-2] + 2 * sag[:, 1:-1] + sag[:, 2:]) - (sol[:, :-2] + 2 * sol[:, 1:-1] + sol[:, 2:])
    Iy = (alt[:, :, :-2] + 2 * alt[:, :, 1:-1] + alt[:, :, 2:]) - (ust[:, :, :-2] + 2 * ust[:, :, 1:-1] + ust[:, :, 2:])
    a = (Ix * Ix).sum((1, 2))
    b = (Iy * Iy).sum((1, 2))
    c = (Ix * Iy).sum((1, 2))
    olcek = 1.0 / (4 * blok * 255.0)
    return (a * b - c * c - k * (a + b) ** 2) * olcek ** 4


def en_iyiyi_tut(yanit, n):
    """KeyPointsFilter::retainBest: n'inci en büyük yanıta eşit olanlar da kalır."""
    if n >= len(yanit):
        return np.arange(len(yanit))
    esik = np.sort(yanit)[::-1][n - 1]
    return np.flatnonzero(yanit >= esik)


def duzey_paylari(N, s, n_duz):
    """OpenCV ORB: n_0 = N (1 - q) / (1 - q^n_duz), q = 1/s; her düzey q ile çarpılır;
    son düzey kalan payı alır."""
    q = 1.0 / s
    n = N * (1 - q) / (1 - q ** n_duz)
    pay, kalan = [], N
    for _ in range(n_duz - 1):
        p = int(round(n))
        pay.append(p)
        kalan -= p
        n *= q
    pay.append(max(kalan, 0))
    return pay


# ---------------------------------------------------------------- yamalar ve test kümeleri
def yonlu_yamalar(G, xs, ys, acilar_derece, r=15):
    """(2r+1)x(2r+1) yama: G'den c + R(theta) (u, v) noktalarında iki doğrusal örnekleme.
    theta = 0 verilirse yönsüz yama çıkar. Sonuç (n, 31, 31) float32."""
    d = np.arange(-r, r + 1, dtype=np.float64)
    U, V = np.meshgrid(d, d)                           # U sütun (x), V satır (y)
    t = np.radians(np.asarray(acilar_derece, dtype=np.float64))[:, None, None]
    c, s = np.cos(t), np.sin(t)
    X = np.asarray(xs, dtype=np.float64)[:, None, None] + c * U - s * V
    Y = np.asarray(ys, dtype=np.float64)[:, None, None] + s * U + c * V
    x0 = np.floor(X).astype(np.int64)
    y0 = np.floor(Y).astype(np.int64)
    ax, ay = X - x0, Y - y0
    G = G.astype(np.float32)
    v00 = G[y0, x0]
    v01 = G[y0, x0 + 1]
    v10 = G[y0 + 1, x0]
    v11 = G[y0 + 1, x0 + 1]
    return ((1 - ay) * ((1 - ax) * v00 + ax * v01) + ay * ((1 - ax) * v10 + ax * v11)).astype(np.float32)


def gauss_ciftleri(n, r=15, S=31, rng=rng):
    """BRIEF G II: x, y ~ N(0, S^2/25), yamaya kırpılır, tam sayıya yuvarlanır."""
    P = np.rint(rng.normal(0.0, S / 5.0, size=(n, 4))).astype(np.int64)
    return np.clip(P, -r, r)                           # (x1, y1, x2, y2)


def nokta_testleri(yamalar, ciftler, r=15):
    """bit_i = [p(x1, y1) < p(x2, y2)]; ciftler merkez göreli."""
    x1, y1, x2, y2 = (ciftler[:, i] + r for i in range(4))
    return yamalar[:, y1, x1] < yamalar[:, y2, x2]      # (n, 256) bool


def pencere_toplamlari(yamalar, w=5):
    """Her yama için 5x5 alt pencere toplamları; sol üst köşe 0..26 -> (n, 27*27)."""
    n, h, _ = yamalar.shape
    C = np.zeros((n, h + 1, h + 1), dtype=np.float64)
    C[:, 1:, 1:] = yamalar.cumsum(1).cumsum(2)
    k = h - w + 1
    S = C[:, w:, w:] - C[:, :k, w:] - C[:, w:, :k] + C[:, :k, :k]
    return S.reshape(n, k * k)


def bit_istatistigi(B):
    """B: (n, 256) 0/1. Ortalamanın 0,5'ten sapması, ortalama |ilinti|,
    özdeğer yayılımı (ilk 10 bileşenin payı ve %90 için gereken bileşen)."""
    B = B.astype(np.float64)
    m = B.mean(0)
    C = np.cov(B, rowvar=False)
    sd = np.sqrt(np.clip(np.diag(C), 1e-12, None))
    R = C / np.outer(sd, sd)
    iu = np.triu_indices(B.shape[1], 1)
    ev = np.sort(np.linalg.eigvalsh(C))[::-1]
    pay = np.cumsum(ev) / ev.sum()
    return dict(sapma=float(np.abs(m - 0.5).mean()), varyans=float(np.diag(C).mean()),
                ilinti=float(np.abs(R[iu]).mean()), ilk10=float(pay[9]),
                k90=int(np.searchsorted(pay, 0.90) + 1), ev=ev, m=m)


def anahtar_noktalar_ve_yamalar(img, orb, r=15):
    """ORB noktaları; her nokta için düzey görüntüsünde (7x7, sigma 2 düzgünleştirilmiş)
    yönlü ve yönsüz 31x31 yama. Döner: yonlu, yonsuz, tanımlayıcılar."""
    kp, des = orb.detectAndCompute(img, None)
    P = orb_piramidi(img, orb.getScaleFactor(), orb.getNLevels())
    yonlu, yonsuz, dd = [], [], []
    for l in range(orb.getNLevels()):
        sec = [i for i, k in enumerate(kp) if k.octave == l]
        if not sec:
            continue
        olc = orb.getScaleFactor() ** l
        xs = np.array([int(round(kp[i].pt[0] / olc)) for i in sec])
        ys = np.array([int(round(kp[i].pt[1] / olc)) for i in sec])
        ac = np.array([kp[i].angle for i in sec])
        G = cv2.GaussianBlur(P[l], (7, 7), 2, borderType=cv2.BORDER_REFLECT_101)
        yonlu.append(yonlu_yamalar(G, xs, ys, ac, r))
        yonsuz.append(yonlu_yamalar(G, xs, ys, np.zeros(len(sec)), r))
        dd.append(des[sec])
    return np.concatenate(yonlu), np.concatenate(yonsuz), np.concatenate(dd)


# ================================================================ 1. Elle örnek
baslik("1. Elle örnek")
a = np.array([0b10110010, 0b01101100], dtype=np.uint8)
b = np.array([0b10011010, 0b11100100], dtype=np.uint8)
x = np.bitwise_xor(a, b)
print("a     =", " ".join(f"{v:08b}" for v in a))
print("b     =", " ".join(f"{v:08b}" for v in b))
print("a^b   =", " ".join(f"{v:08b}" for v in x), " popcount bayt:", POPCOUNT_TABLO[x].tolist())
print("Hamming: bit =", hamming_bit(a, b), " tablo =", hamming_tablo(a, b),
      " bitwise_count =", hamming_bitcount(a, b), " cv2.norm =", int(cv2.norm(a, b, cv2.NORM_HAMMING)))

print("\n7x7 yama, r = 3 daire; değer 20, parlak bölge (u >= 1, v <= 0) 100")
r3 = 3
print("umax (r=3) =", daire_sinir(r3), " (r=15) =", daire_sinir(15))
u3, v3 = daire_ofsetleri(r3)
print("daire piksel sayısı r=3:", len(u3), " r=15:", len(daire_ofsetleri(15)[0]))
yama = np.full((7, 7), 20.0)
for vv in range(-3, 4):
    for uu in range(-3, 4):
        if uu >= 1 and vv <= 0:
            yama[vv + 3, uu + 3] = 100.0
print(yama.astype(int))
ici = yama[v3 + 3, u3 + 3]
parlak = ici == 100
print("daire içinde parlak piksel:", int(parlak.sum()), " sum u (parlak) =", int(u3[parlak].sum()),
      " sum v (parlak) =", int(v3[parlak].sum()), " sum u (tüm daire) =", int(u3.sum()))
m00 = ici.sum()
m10 = (u3 * ici).sum()
m01 = (v3 * ici).sum()
th, _, _ = ic_acilar(yama, [3], [3], r=3)
print(f"m00 = {m00:.0f}, m10 = {m10:.0f}, m01 = {m01:.0f}, merkez = ({m10/m00:.4f}, {m01/m00:.4f}), "
      f"theta = {th[0]:.4f} derece")
yama90 = cv2.rotate(yama, cv2.ROTATE_90_CLOCKWISE)
th90, a10, a01 = ic_acilar(yama90, [3], [3], r=3)
print(f"saat yönünde 90 derece döndürülmüş yama: m10 = {a10[0]:.0f}, m01 = {a01[0]:.0f}, theta = {th90[0]:.4f}"
      f"  (beklenen {(th[0] + 90) % 360:.4f})")
thab, b10, b01 = ic_acilar(0.5 * yama + 40, [3], [3], r=3)
print(f"0.5 I + 40: m10 = {b10[0]:.0f}, m01 = {b01[0]:.0f}, theta = {thab[0]:.4f}")

print("\nDört testlik BRIEF (düzgünleştirme yok): bit_i = [p(x1) < p(x2)], bayt = sum 2^i bit_i")
ciftler4 = np.array([[-2, 0, 2, 0], [0, -2, 0, 2], [1, -1, -1, 1], [-1, -2, 2, -1]])


def dort_test(p, C):
    bitler = [int(p[y1 + 3, x1 + 3] < p[y2 + 3, x2 + 3]) for x1, y1, x2, y2 in C]
    return bitler, sum(bt << i for i, bt in enumerate(bitler))


for (x1, y1, x2, y2) in ciftler4:
    print(f"  ({x1:2d},{y1:2d}) -> {yama[y1+3, x1+3]:.0f}   ({x2:2d},{y2:2d}) -> {yama[y2+3, x2+3]:.0f}")
bt, bayt = dort_test(yama, ciftler4)
print("bitler (özgün yama):", bt, " bayt =", bayt)
bt90, bayt90 = dort_test(yama90, ciftler4)
print("bitler (90 derece döndürülmüş yama, yönsüz):", bt90, " bayt =", bayt90)
# yönlendirilmiş: test noktaları da 90 derece döndürülür: (x, y) -> (-y, x)
C90 = np.stack([-ciftler4[:, 1], ciftler4[:, 0], -ciftler4[:, 3], ciftler4[:, 2]], 1)
print("döndürülmüş test çiftleri:", C90.tolist())
bts, bayts = dort_test(yama90, C90)
print("bitler (90 derece yama, yönlendirilmiş testler):", bts, " bayt =", bayts)

print("\nLSH (bit örnekleme), n = 256, k = 12 bit/anahtar, n_tab = 6 tablo")
for d in (40, 128):
    p_yaklasik = (1 - d / 256) ** 12
    p_tam = math.comb(256 - d, 12) / math.comb(256, 12)
    print(f"  d = {d:3d}: (1-d/n)^k = {p_yaklasik:.6f}, C(n-d,k)/C(n,k) = {p_tam:.6f}, "
          f"n_tab = 6: 1-(1-p)^n_tab = {1 - (1 - p_tam) ** 6:.6f}")

print("\nPiramit payı: N = 500, s = 1.2, n_duz = 8")
q = 1 / 1.2
n0 = 500 * (1 - q) / (1 - q ** 8)
print(f"q = {q:.6f}, q^8 = {q**8:.6f}, n0 = {n0:.4f}; ham diz:", [round(n0 * q ** l, 2) for l in range(8)])
print("yuvarlanmış paylar:", duzey_paylari(500, 1.2, 8))
toplam_piksel = (1 - q ** 16) / (1 - q ** 2)
print(f"toplam piksel / 0. düzey = (1 - q^16) / (1 - q^2) = {toplam_piksel:.4f}")

# ================================================================ 2. Hamming
baslik("2. Hamming uzaklığı ve popcount")
A = rng.integers(0, 256, size=(2000, 32), dtype=np.uint8)
B = rng.integers(0, 256, size=(2000, 32), dtype=np.uint8)
D_np = hamming_matris(A, B)
ornek = [(0, 0), (5, 17), (1999, 3)]
print("tek çift, dört yol:", [(hamming_bit(A[i], B[j]), hamming_tablo(A[i], B[j]), hamming_bitcount(A[i], B[j]),
                               int(D_np[i, j]), int(cv2.norm(A[i], B[j], cv2.NORM_HAMMING))) for i, j in ornek])
bf = cv2.BFMatcher(cv2.NORM_HAMMING)
knn = bf.knnMatch(A, B, k=1)
fark_bf = max(abs(m[0].distance - D_np[m[0].queryIdx].min()) for m in knn)
print(f"BFMatcher en yakın uzaklık ile NumPy satır en küçüğü arasında en büyük fark: {fark_bf} (eşik: 0)")
tum = D_np.ravel()
print(f"rastgele çiftler: ortalama {tum.mean():.3f} (kuram 128), std {tum.std():.3f} (kuram 8), "
      f"en küçük {tum.min()}, P(d <= 64) ölçülen {np.mean(tum <= 64):.2e}")
p64 = sum(math.comb(256, i) for i in range(65)) / 2 ** 256
print(f"kuram P(d <= 64) = {p64:.3e};  en yakın komşu (2000 içinden) ortalaması {D_np.min(1).mean():.2f}")
print("bellek: ORB 32 bayt; SIFT 128 x float32 =", 128 * 4, "bayt; oran", 128 * 4 // 32)
Af = rng.standard_normal((2000, 128)).astype(np.float32)
Bf = rng.standard_normal((2000, 128)).astype(np.float32)


def l2_matris():
    return (Af * Af).sum(1)[:, None] - 2 * Af @ Bf.T + (Bf * Bf).sum(1)[None, :]


A_bits = np.unpackbits(A, axis=1)
B_bits = np.unpackbits(B, axis=1)


def hamming_acik():
    return (A_bits[:, None, :] != B_bits[None, :250, :]).sum(-1)    # yalnız 250 sütun: bellek


sure = {
    "NumPy bit açarak (2000x250)": ms_olc(hamming_acik, 1, 3),
    "NumPy uint64 + bitwise_count": ms_olc(lambda: hamming_matris(A, B), 1, 5),
    "cv2.BFMatcher Hamming knn k=1": ms_olc(lambda: bf.knnMatch(A, B, k=1), 1, 5),
    "cv2.BFMatcher L2 (128 float) k=1": ms_olc(lambda: cv2.BFMatcher(cv2.NORM_L2).knnMatch(Af, Bf, k=1), 1, 5),
    "NumPy L2 matmul (128 float)": ms_olc(l2_matris, 1, 5),
}
for ad, (md, p95) in sure.items():
    print(f"  {ad:34s} medyan {md:8.2f} ms   p95 {p95:8.2f} ms")
print("(2000 x 2000 çift; 'bit açarak' satırı 2000 x 250 çifttir, 8 ile çarpılarak karşılaştırılır)")

# ================================================================ 3. BRIEF ve düzgünleştirme
baslik("3. BRIEF: gürültüde bit çevrilme oranı ve düzgünleştirme")
bina = oku("building.jpg")
orb500 = cv2.ORB_create()
kpb = [k for k in orb500.detect(bina, None) if k.octave == 0]
xs = np.array([int(k.pt[0]) for k in kpb])
ys = np.array([int(k.pt[1]) for k in kpb])
ciftler = gauss_ciftleri(256)
sigma_n = 10.0
temiz = bina.astype(np.float32)
gurultu = rng.normal(0, sigma_n, temiz.shape).astype(np.float32)
g1d = cv2.getGaussianKernel(7, 2.0)
w2 = float(((g1d @ g1d.T) ** 2).sum())
print(f"7x7 Gauss (sigma 2) ağırlık kareleri toplamı = {w2:.5f};  sürekli yaklaşık 1/(4 pi sigma^2) = "
      f"{1 / (4 * math.pi * 4):.5f}")
from math import erf


def phi(z):
    return 0.5 * (1 + erf(z / math.sqrt(2)))


for ad, duz in (("düzgünleştirme yok", False), ("7x7 Gauss sigma=2", True)):
    if duz:
        T = cv2.GaussianBlur(temiz, (7, 7), 2, borderType=cv2.BORDER_REFLECT_101)
        Nn = cv2.GaussianBlur(temiz + gurultu, (7, 7), 2, borderType=cv2.BORDER_REFLECT_101)
        sn = sigma_n * math.sqrt(w2)
    else:
        T, Nn, sn = temiz, temiz + gurultu, sigma_n
    yT = yonlu_yamalar(T, xs, ys, np.zeros(len(xs)))
    yN = yonlu_yamalar(Nn, xs, ys, np.zeros(len(xs)))
    bT = nokta_testleri(yT, ciftler)
    bN = nokta_testleri(yN, ciftler)
    olculen = float((bT != bN).mean())
    x1, y1, x2, y2 = (ciftler[:, i] + 15 for i in range(4))
    delta = yT[:, y1, x1] - yT[:, y2, x2]
    # bağımsız gürültü varsayımı: farkın gürültü std'si sqrt(2) sn; aynı pikselse çevrilme yok
    ayni = (x1 == x2) & (y1 == y2)
    kuram = np.where(ayni[None, :], 0.0,
                     np.vectorize(phi)(-np.abs(delta) / (math.sqrt(2) * sn)))
    # ilintili gürültü: düzgünleştirilmiş gürültüde iki nokta arası ilinti
    # rho(dx, dy) = sum_k w(k) w(k + d) / sum_k w(k)^2; farkın varyansı 2 sn^2 (1 - rho)
    if duz:
        w = g1d @ g1d.T
        oto = cv2.filter2D(np.pad(w, 6), -1, w, borderType=cv2.BORDER_CONSTANT)  # 19x19 öz ilinti
        oto = oto / oto[9, 9]
        dx_, dy_ = x2 - x1, y2 - y1
        rho = np.where((np.abs(dx_) <= 9) & (np.abs(dy_) <= 9),
                       oto[np.clip(dy_ + 9, 0, 18), np.clip(dx_ + 9, 0, 18)], 0.0)
    else:
        rho = np.where(ayni, 1.0, 0.0)
    std_fark = math.sqrt(2) * sn * np.sqrt(np.clip(1 - rho, 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        z_ = np.where(std_fark[None, :] > 0, -np.abs(delta) / std_fark[None, :], -np.inf)
    kuram2 = np.vectorize(phi)(z_)
    print(f"  {ad:20s}: gürültü std {sn:6.3f}; çevrilen bit oranı ölçülen {olculen:.4f}, "
          f"kuram (bağımsız gürültü) {kuram.mean():.4f}, kuram (ilintili gürültü) {kuram2.mean():.4f}; "
          f"ortalama Hamming {olculen * 256:.1f}")
print(f"nokta sayısı {len(xs)}, test sayısı 256, sigma_n = {sigma_n}")

# ================================================================ 4. FAST + Harris
baslik("4. FAST + Harris: ORB 0. düzey seçimini NumPy ile kurma (building.jpg)")
kp_cv, des_cv = orb500.detectAndCompute(bina, None)
cv0 = {(int(k.pt[0]), int(k.pt[1])): k.response for k in kp_cv if k.octave == 0}
pay = duzey_paylari(500, 1.2, 8)
fast = cv2.FastFeatureDetector_create(20, True, cv2.FAST_FEATURE_DETECTOR_TYPE_9_16)
fk = fast.detect(bina)
H, W = bina.shape
kenar = 31
fk = [k for k in fk if kenar <= k.pt[0] < W - kenar and kenar <= k.pt[1] < H - kenar]
fy = np.array([k.response for k in fk])
aday = en_iyiyi_tut(fy, 2 * pay[0])
fx = np.array([int(fk[i].pt[0]) for i in aday])
fyy = np.array([int(fk[i].pt[1]) for i in aday])
R = harris_noktada(bina, fx, fyy)
sec = en_iyiyi_tut(R, pay[0])
bizim = {(int(fx[i]), int(fyy[i])): R[i] for i in sec}
ortak = set(bizim) & set(cv0)
gor_hata = max(abs(bizim[p] - cv0[p]) / abs(cv0[p]) for p in ortak)
print(f"FAST t=20 NMS: {len(fast.detect(bina))} nokta; kenar 31 sonrası {len(fk)}; ilk 2*{pay[0]} aday "
      f"(eşitlerle) {len(aday)}; Harris ile seçilen {len(sec)}")
print(f"cv2.ORB 0. düzey nokta sayısı {len(cv0)}; ortak {len(ortak)} (eşik: hepsi); "
      f"yanıtta en büyük göreli fark {gor_hata:.2e}")
fast_ilk = set(np.argsort(-fy[aday])[:pay[0]])
harris_ilk = set(np.argsort(-R)[:pay[0]])
print(f"FAST skoruna göre ilk {pay[0]} ile Harris'e göre ilk {pay[0]} arasında ortak: {len(fast_ilk & harris_ilk)}")
R_tum = harris_noktada(bina, np.array([int(k.pt[0]) for k in fk]), np.array([int(k.pt[1]) for k in fk]))
print(f"bütün {len(fk)} FAST noktasında Harris R < 0 (kenar benzeri): {(R_tum < 0).sum()} "
      f"(oran {(R_tum < 0).mean():.3f}); 2N aday içinde R < 0: {(R < 0).sum()} / {len(R)}")
gec = R_tum > 0
print(f"FAST skoru ile Harris R arasında Spearman sıra ilintisi (R > 0 olanlar): "
      f"{np.corrcoef(np.argsort(np.argsort(fy[gec])), np.argsort(np.argsort(R_tum[gec])))[0, 1]:.3f}")

# ================================================================ 5. Piramit
baslik("5. Piramit: düzey payları ve boyutlar")
from collections import Counter
say = Counter(k.octave for k in kp_cv)
print("formül payı   :", pay, " toplam", sum(pay))
print("cv2.ORB sayısı:", [say[l] for l in range(8)], " (eşik: aynı)")
P = orb_piramidi(bina)
print("düzey boyutları (g x y):", [f"{p.shape[1]}x{p.shape[0]}" for p in P])
olcum_oran = sum(p.size for p in P) / P[0].size
print(f"toplam piksel / 0. düzey: ölçülen {olcum_oran:.4f}, formül {toplam_piksel:.4f}; "
      f"ölçek aralığı 1.2^7 = {1.2 ** 7:.3f}; anahtar nokta boyu (size) düzeyde 31 * 1.2^l:",
      sorted({round(k.size, 2) for k in kp_cv}))

# ================================================================ 6. Yoğunluk merkezi
baslik("6. Yoğunluk merkezi: NumPy ile cv2.ORB açısı")
farklar = []
for l in range(8):
    secl = [k for k in kp_cv if k.octave == l]
    olc = 1.2 ** l
    xs_l = [int(round(k.pt[0] / olc)) for k in secl]
    ys_l = [int(round(k.pt[1] / olc)) for k in secl]
    th_l, _, _ = ic_acilar(P[l], xs_l, ys_l)
    farklar.append((np.array([k.angle for k in secl]) - th_l + 180) % 360 - 180)
farklar = np.concatenate(farklar)
print(f"{len(farklar)} nokta, 8 düzey: en büyük |fark| {np.abs(farklar).max():.4f} derece (eşik: 0.01; "
      f"OpenCV fastAtan2 yaklaşıklığı)")

# ışık değişimi
kp0 = [k for k in kp_cv if k.octave == 0]
x0s = np.array([int(k.pt[0]) for k in kp0])
y0s = np.array([int(k.pt[1]) for k in kp0])
t_a, _, _ = ic_acilar(bina.astype(np.float64), x0s, y0s)
t_b, _, _ = ic_acilar(0.5 * bina.astype(np.float64) + 40, x0s, y0s)
print(f"I -> 0.5 I + 40 (float): en büyük açı farkı {np.abs((t_a - t_b + 180) % 360 - 180).max():.2e} derece")

# 90 derece: açı ve tanımlayıcı
rot = cv2.rotate(bina, cv2.ROTATE_90_CLOCKWISE)
xr, yr = H - 1 - y0s, x0s
t_r, _, _ = ic_acilar(rot, xr, yr)
print(f"saat yönünde 90 derece: açı farkı - 90 en büyük |hata| "
      f"{np.abs((t_r - t_a - 90 + 180) % 360 - 180).max():.2e} derece")
kpo = [cv2.KeyPoint(float(x), float(y), 31.0, float(t), 0, 0, i) for i, (x, y, t) in enumerate(zip(x0s, y0s, t_a))]
kpr = [cv2.KeyPoint(float(x), float(y), 31.0, float(t), 0, 0, i) for i, (x, y, t) in enumerate(zip(xr, yr, t_r))]
ko, do_ = orb500.compute(bina, kpo)
kr, dr = orb500.compute(rot, kpr)
ido = {k.class_id: i for i, k in enumerate(ko)}
idr = {k.class_id: i for i, k in enumerate(kr)}
ortak_id = sorted(set(ido) & set(idr))
hd = np.array([hamming_bitcount(do_[ido[c]], dr[idr[c]]) for c in ortak_id])
print(f"ORB tanımlayıcı, özgün ve 90 derece döndürülmüş: {len(hd)} nokta; Hamming = 0 olan {np.sum(hd == 0)}, "
      f"en büyük {hd.max()}")

# keyfi açı: 37 derece
c = (W / 2, H / 2)
aci = 37.0
Mr = cv2.getRotationMatrix2D(c, -aci, 1.0)            # OpenCV: pozitif açı ekranda saat yönü tersi
bina37 = cv2.warpAffine(bina, Mr, (W, H), flags=cv2.INTER_LINEAR)
p37 = (Mr @ np.vstack([x0s, y0s, np.ones(len(x0s))])).T
icte = (p37[:, 0] > 20) & (p37[:, 0] < W - 21) & (p37[:, 1] > 20) & (p37[:, 1] < H - 21)
t37, _, _ = ic_acilar(bina37, np.rint(p37[icte, 0]), np.rint(p37[icte, 1]))
hata37 = (t37 - t_a[icte] - aci + 180) % 360 - 180
print(f"{aci:.0f} derece döndürme (iki doğrusal ara değerleme): {icte.sum()} nokta, |hata| medyan "
      f"{np.median(np.abs(hata37)):.2f}, %90 {np.percentile(np.abs(hata37), 90):.2f}, en büyük "
      f"{np.abs(hata37).max():.2f} derece")
_, m10_a, m01_a = ic_acilar(bina.astype(np.float64), x0s[icte], y0s[icte])
gen = np.hypot(m10_a, m01_a)
kucuk = gen < np.percentile(gen, 25)
print(f"  merkez vektörü kısa olan çeyrekte |hata| medyan {np.median(np.abs(hata37[kucuk])):.2f}, "
      f"uzun üç çeyrekte {np.median(np.abs(hata37[~kucuk])):.2f} derece")

# ================================================================ 7. BRIEF ile ORB dönmede
baslik("7. Dönme: BRIEF (yönsüz) ile ORB (yoğunluk merkezi + yönlü test)")
brief = cv2.xfeatures2d.BriefDescriptorExtractor_create(32, False)
orb1000 = cv2.ORB_create(1000)
kp1 = [k for k in orb1000.detect(bina, None) if k.octave == 0]
x1s = np.array([k.pt[0] for k in kp1])
y1s = np.array([k.pt[1] for k in kp1])
t1, _, _ = ic_acilar(bina, x1s.astype(int), y1s.astype(int))
donme_sonuc = {}
for aci in (0, 15, 30, 45, 90, 180):
    M = cv2.getRotationMatrix2D(c, -aci, 1.0)
    w_img = cv2.warpAffine(bina, M, (W, H), flags=cv2.INTER_LINEAR)
    p = (M @ np.vstack([x1s, y1s, np.ones(len(x1s))])).T
    pr = np.rint(p).astype(int)
    ic = (pr[:, 0] > 40) & (pr[:, 0] < W - 41) & (pr[:, 1] > 40) & (pr[:, 1] < H - 41)
    idx = np.flatnonzero(ic)
    tw, _, _ = ic_acilar(w_img, pr[idx, 0], pr[idx, 1])
    kA = [cv2.KeyPoint(float(x1s[i]), float(y1s[i]), 31.0, float(t1[i]), 0, 0, int(i)) for i in idx]
    kB = [cv2.KeyPoint(float(pr[i, 0]), float(pr[i, 1]), 31.0, float(tw[j]), 0, 0, int(i)) for j, i in enumerate(idx)]
    sonuc = []
    for ad, ext in (("BRIEF", brief), ("ORB", orb500)):
        ka, da = ext.compute(bina, kA)
        kb, db = ext.compute(w_img, kB)
        ida = {k.class_id: i for i, k in enumerate(ka)}
        idb = {k.class_id: i for i, k in enumerate(kb)}
        ort = sorted(set(ida) & set(idb))
        Da = da[[ida[o] for o in ort]]
        Db = db[[idb[o] for o in ort]]
        Dm = hamming_matris(Da, Db)
        dogru = float(np.mean(Dm.argmin(1) == np.arange(len(ort))))
        sonuc.append((ad, len(ort), dogru, float(np.median(np.diag(Dm)))))
    donme_sonuc[aci] = sonuc
    print(f"  {aci:3d} derece: " + "   ".join(f"{ad}: n={n}, en yakın doğru {d:.3f}, doğru çift Hamming medyan {h:.0f}"
                                          for ad, n, d, h in sonuc))

# ================================================================ 8. rBRIEF
baslik("8. rBRIEF: açgözlü test seçimi ve bit istatistikleri")
egitim_ad = ["building.jpg", "fruits.jpg", "baboon.jpg", "messi5.jpg", "sudoku.png", "graf1.png", "box_in_scene.png"]
sinama_ad = ["lena.jpg", "aloeL.jpg", "left01.jpg", "box.png"]
orb_y = cv2.ORB_create(1000)
Ey, Eys = [], []
for ad in egitim_ad:
    y, ys_, _ = anahtar_noktalar_ve_yamalar(oku(ad), orb_y)
    Ey.append(y)
Ey = np.concatenate(Ey)
Sy, Sys, Sd = [], [], []
for ad in sinama_ad:
    y, ys_, d = anahtar_noktalar_ve_yamalar(oku(ad), orb_y)
    Sy.append(y); Sys.append(ys_); Sd.append(d)
Sy, Sys, Sd = np.concatenate(Sy), np.concatenate(Sys), np.concatenate(Sd)
print(f"eğitim yaması {len(Ey)} ({len(egitim_ad)} görüntü), sınama yaması {len(Sy)} ({len(sinama_ad)} görüntü)")

k27 = 27
konum = np.array([(i // k27, i % k27) for i in range(k27 * k27)])      # (satır, sütun) sol üst
ii, jj = np.triu_indices(k27 * k27, 1)
ortusmez = (np.abs(konum[ii, 0] - konum[jj, 0]) >= 5) | (np.abs(konum[ii, 1] - konum[jj, 1]) >= 5)
M_tum = int(ortusmez.sum())
print(f"5x5 alt pencere: {k27}x{k27} = {k27*k27} konum; çift sayısı {len(ii)}; örtüşmeyen çift M = {M_tum}")
aday_i = rng.choice(np.flatnonzero(ortusmez), size=50000, replace=False)
ti, tj = ii[aday_i], jj[aday_i]
egitim_alt = Ey[rng.choice(len(Ey), size=min(3000, len(Ey)), replace=False)]
SE = pencere_toplamlari(egitim_alt)
bitE = SE[:, ti] < SE[:, tj]                                           # (n, 50000)
ort = bitE.mean(0)
sira = np.argsort(np.abs(ort - 0.5), kind="stable")
Z = (bitE - ort) / np.sqrt(np.clip(ort * (1 - ort), 1e-12, None))        # standartlaştırılmış bitler
Z = Z.astype(np.float32)
n_e = len(SE)
esik = 0.2
while True:
    secilen = [sira[0]]
    taranan = 1
    for t in sira[1:]:
        taranan += 1
        z = Z[:, t]
        r_ = np.abs(Z[:, secilen].T @ z) / n_e
        if r_.max() < esik:
            secilen.append(t)
            if len(secilen) == 256:
                break
    if len(secilen) == 256:
        break
    print(f"  eşik {esik:.2f}: yalnız {len(secilen)} test; eşik artırılır")
    esik += 0.05
print(f"açgözlü seçim: eşik {esik:.2f}, taranan aday {taranan}, seçilen 256; "
      f"seçilenlerde |ortalama - 0.5| en büyük {np.abs(ort[secilen] - 0.5).max():.4f}")

ciftler_g = gauss_ciftleri(256)
SS = pencere_toplamlari(Sy)
varyant = {
    "BRIEF (yönsüz yama)": nokta_testleri(Sys, ciftler_g),
    "yönlendirilmiş BRIEF": nokta_testleri(Sy, ciftler_g),
    "rBRIEF (bizim)": SS[:, ti[secilen]] < SS[:, tj[secilen]],
    "OpenCV ORB": np.unpackbits(Sd, axis=1, bitorder="little"),
}
ist = {}
for ad, Bt in varyant.items():
    s_ = bit_istatistigi(Bt)
    ist[ad] = s_
    print(f"  {ad:22s} |ort-0.5| {s_['sapma']:.4f}  varyans {s_['varyans']:.4f}  ort |ilinti| {s_['ilinti']:.4f}  "
          f"ilk 10 bileşen payı {s_['ilk10']:.3f}  %90 için bileşen {s_['k90']}")

# eşleme ayırt ediciliği: lena 30 derece + gürültü
lena = oku("lena.jpg")
Hl, Wl = lena.shape
kpl = [k for k in cv2.ORB_create(1000).detect(lena, None) if k.octave == 0]
xl = np.array([k.pt[0] for k in kpl]); yl = np.array([k.pt[1] for k in kpl])
Ml = cv2.getRotationMatrix2D((Wl / 2, Hl / 2), -30, 1.0)
lena30 = cv2.warpAffine(lena, Ml, (Wl, Hl), flags=cv2.INTER_LINEAR)
lena30 = np.clip(lena30 + rng.normal(0, 5, lena30.shape), 0, 255).astype(np.uint8)
pl = np.rint((Ml @ np.vstack([xl, yl, np.ones(len(xl))])).T).astype(int)
ic = (pl[:, 0] > 25) & (pl[:, 0] < Wl - 26) & (pl[:, 1] > 25) & (pl[:, 1] < Hl - 26) & \
     (xl > 25) & (xl < Wl - 26) & (yl > 25) & (yl < Hl - 26)
xa, ya = xl[ic].astype(int), yl[ic].astype(int)
xb, yb = pl[ic, 0], pl[ic, 1]
ta, _, _ = ic_acilar(lena, xa, ya)
tb, _, _ = ic_acilar(lena30, xb, yb)
Ga = cv2.GaussianBlur(lena, (7, 7), 2); Gb = cv2.GaussianBlur(lena30, (7, 7), 2)
Ya, Yb = yonlu_yamalar(Ga, xa, ya, ta), yonlu_yamalar(Gb, xb, yb, tb)
print(f"lena, 30 derece + gürültü std 5, {ic.sum()} nokta: en yakın komşunun doğru olma oranı")
for ad, f in (("yönlendirilmiş BRIEF", lambda Y: nokta_testleri(Y, ciftler_g)),
              ("rBRIEF (bizim)", lambda Y: (lambda S: S[:, ti[secilen]] < S[:, tj[secilen]])(pencere_toplamlari(Y)))):
    ba, bb = np.packbits(f(Ya), axis=1), np.packbits(f(Yb), axis=1)
    Dm = hamming_matris(ba, bb)
    dg = np.diag(Dm).astype(float)
    yanlis = Dm[~np.eye(len(Dm), dtype=bool)].astype(float)
    print(f"  {ad:22s} {np.mean(Dm.argmin(1) == np.arange(len(Dm))):.3f}; doğru çift Hamming ort {dg.mean():.1f}, "
          f"yanlış çift ort {yanlis.mean():.1f} std {yanlis.std():.1f}")

# ================================================================ 9. Eşleme
baslik("9. Eşleme: çapraz denetim, oran testi, LSH")
kareler = video_kareleri(120)
orb = cv2.ORB_create()
k_a, d_a = orb.detectAndCompute(kareler[0], None)
k_b, d_b = orb.detectAndCompute(kareler[5], None)
D = hamming_matris(d_a, d_b)
qi, tj_ = karsilikli_en_yakin(D)
bfc = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
ms_cv = bfc.match(d_a, d_b)
cift_cv = {(m.queryIdx, m.trainIdx) for m in ms_cv}
cift_np = set(zip(qi.tolist(), tj_.tolist()))
print(f"kare 0 ile kare 5: NumPy karşılıklı {len(cift_np)}, BFMatcher(crossCheck) {len(cift_cv)}, "
      f"ortak {len(cift_np & cift_cv)} (eşik: aynı küme)")
uz_cv = sorted(m.distance for m in ms_cv)
print(f"  BFMatcher uzaklıkları: medyan {np.median(uz_cv):.0f}, <= 50 olan {sum(d <= 50 for d in uz_cv)}")
knn2 = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d_a, d_b, k=2)
oran = [m for m, n in knn2 if m.distance < 0.8 * n.distance]
print(f"  oran testi 0.8: {len(oran)} eşleşme; tüm 500 sorguda d1/d2 medyan "
      f"{np.median([m.distance / max(n.distance, 1) for m, n in knn2]):.3f}")
# eşitlik bozuklukları: en yakın uzaklık tamsayı olduğu için ilk iki eşit olabilir
esit = sum(1 for m, n in knn2 if m.distance == n.distance)
print(f"  d1 = d2 (beraberlik) olan sorgu: {esit}")

print("LSH çarpışma olasılığı: k = 12, n_tab = 6; deneysel (20000 deneme) ve kuram")
n_bit, k_lsh, n_tab = 256, 12, 6
for d in (20, 40, 60, 90, 128):
    deneme = 20000
    a_ = rng.integers(0, 2, size=(deneme, n_bit), dtype=np.uint8)
    b_ = a_.copy()
    for t in range(deneme):
        b_[t, rng.choice(n_bit, d, replace=False)] ^= 1
    cakis = np.zeros(deneme, dtype=bool)
    for _ in range(n_tab):
        konumlar = np.stack([rng.choice(n_bit, k_lsh, replace=False) for _ in range(deneme)])
        satir = np.arange(deneme)[:, None]
        cakis |= (a_[satir, konumlar] == b_[satir, konumlar]).all(1)
    p_t = math.comb(n_bit - d, k_lsh) / math.comb(n_bit, k_lsh)
    print(f"  d = {d:3d}: deneysel {cakis.mean():.4f}   kuram 1-(1-p)^n_tab = {1 - (1 - p_t) ** n_tab:.4f}   "
          f"(tek tablo p = {p_t:.5f})")

veritabani = np.concatenate([orb.detectAndCompute(k, None)[1] for k in kareler[:40]])
sorgu = orb.detectAndCompute(kareler[80], None)[1]
print(f"veritabanı {len(veritabani)} tanımlayıcı (40 kare), sorgu {len(sorgu)} (kare 80)")
bf_tam = cv2.BFMatcher(cv2.NORM_HAMMING)
tam = bf_tam.knnMatch(sorgu, veritabani, k=1)
tam_d = np.array([m[0].distance for m in tam])
for tablo, anahtar, prob in ((6, 12, 1), (12, 20, 2)):
    flann = cv2.FlannBasedMatcher(dict(algorithm=6, table_number=tablo, key_size=anahtar, multi_probe_level=prob),
                                  dict(checks=50))
    flann.add([veritabani])
    t0 = time.perf_counter(); flann.train(); t_kur = (time.perf_counter() - t0) * 1e3
    sonuc = flann.knnMatch(sorgu, k=1)
    bulunan = np.array([s[0].distance if len(s) else np.inf for s in sonuc])
    md, p95 = ms_olc(lambda: flann.knnMatch(sorgu, k=1), 1, 5)
    print(f"  FLANN LSH tablo={tablo} anahtar={anahtar} çoklu yoklama={prob}: kurma {t_kur:.1f} ms, sorgu medyan "
          f"{md:.2f} ms; tam en yakını bulma oranı {np.mean(bulunan == tam_d):.3f}; aday dönmeyen sorgu "
          f"{np.sum(~np.isfinite(bulunan))}")
    ib = np.isfinite(bulunan) & (tam_d <= 40)
    print(f"    tam uzaklığı <= 40 olan sorgularda bulma oranı {np.mean(bulunan[tam_d <= 40] == tam_d[tam_d <= 40]):.3f} "
          f"({np.sum(tam_d <= 40)} sorgu)")
md, p95 = ms_olc(lambda: bf_tam.knnMatch(sorgu, veritabani, k=1), 1, 5)
print(f"  BFMatcher (tam): sorgu medyan {md:.2f} ms")

# ================================================================ 10. Parametreler, bütçe, ızgara
baslik("10. ORB parametreleri ve CPU bütçesi (vtest.avi, 768x576)")
print(f"OpenCV iş parçacığı: {cv2.getNumThreads()}")
olcum_kare = kareler[:20]


def orb_sure(orb_, kareler_):
    say_ = []
    i = [0]

    def f():
        k, d = orb_.detectAndCompute(kareler_[i[0] % len(kareler_)], None)
        say_.append(len(k))
        i[0] += 1
    md, p95 = ms_olc(f, 5, 60)
    return md, p95, int(np.median(say_))


tablo = []
for ad, kw in [("varsayılan (500, 1.2, 8, 20)", {}),
               ("nfeatures 250", dict(nfeatures=250)), ("nfeatures 1000", dict(nfeatures=1000)),
               ("nfeatures 2000", dict(nfeatures=2000)),
               ("nlevels 1", dict(nlevels=1)), ("nlevels 4", dict(nlevels=4)),
               ("scaleFactor 1.5", dict(scaleFactor=1.5)), ("scaleFactor 2.0", dict(scaleFactor=2.0)),
               ("fastThreshold 5", dict(fastThreshold=5)), ("fastThreshold 10", dict(fastThreshold=10)),
               ("fastThreshold 40", dict(fastThreshold=40))]:
    md, p95, n = orb_sure(cv2.ORB_create(**kw), olcum_kare)
    tablo.append((ad, md, p95, n))
    print(f"  {ad:30s} medyan {md:6.2f} ms  p95 {p95:6.2f} ms  nokta {n:5d}")
for oran_ in (0.5, 0.75):
    kucuk_k = [cv2.resize(k, None, fx=oran_, fy=oran_, interpolation=cv2.INTER_AREA) for k in olcum_kare]
    md, p95, n = orb_sure(cv2.ORB_create(), kucuk_k)
    tablo.append((f"çözünürlük x{oran_}", md, p95, n))
    print(f"  {'çözünürlük x' + str(oran_) + ' (' + str(kucuk_k[0].shape[1]) + 'x' + str(kucuk_k[0].shape[0]) + ')':30s} "
          f"medyan {md:6.2f} ms  p95 {p95:6.2f} ms  nokta {n:5d}")
t1d = [t for t in tablo if t[0] == "nlevels 1"][0][1]
t8d = tablo[0][1]
print(f"nlevels 8 / nlevels 1 süre oranı {t8d / t1d:.2f}; piksel oranı (formül) {toplam_piksel:.2f}")

print("Izgara ile düzgün dağılım (kare 0): 8 x 6 hücre (96 x 96 piksel)")


def izgara_orb(img, N=500, sut=8, sat=6, orb_genis=cv2.ORB_create(2000, fastThreshold=7)):
    """Sadeleştirilmiş ORB-SLAM yaklaşımı: düşük eşikle çok nokta al, her hücreden en güçlü
    ceil(N / hücre) noktayı tut, kalan payı küresel en güçlülerle doldur."""
    kp_ = orb_genis.detect(img, None)
    h_, w_ = img.shape
    hucre = [(min(int(k.pt[1] * sat / h_), sat - 1), min(int(k.pt[0] * sut / w_), sut - 1)) for k in kp_]
    kota = math.ceil(N / (sut * sat))
    gruplar = {}
    for i, hc in enumerate(hucre):
        gruplar.setdefault(hc, []).append(i)
    tut = []
    for g in gruplar.values():
        tut += sorted(g, key=lambda i: -kp_[i].response)[:kota]
    tut = sorted(tut, key=lambda i: -kp_[i].response)[:N]
    if len(tut) < N:
        kalan = sorted(set(range(len(kp_))) - set(tut), key=lambda i: -kp_[i].response)
        tut += kalan[:N - len(tut)]
    return orb_genis.compute(img, [kp_[i] for i in tut])


def doluluk(kp_, shape, sut=8, sat=6):
    h_, w_ = shape
    S = np.zeros((sat, sut), int)
    for k in kp_:
        S[min(int(k.pt[1] * sat / h_), sat - 1), min(int(k.pt[0] * sut / w_), sut - 1)] += 1
    return S


kv, dv = orb.detectAndCompute(kareler[0], None)
kg, dg_ = izgara_orb(kareler[0])
for ad, kk in (("varsayılan ORB", kv), ("ızgaralı ORB", kg)):
    S = doluluk(kk, kareler[0].shape)
    print(f"  {ad:15s}: nokta {len(kk)}, dolu hücre {np.sum(S > 0)}/48, en kalabalık hücre {S.max()} "
          f"(payı {S.max() / len(kk):.3f})")
md_g, p95_g = ms_olc(lambda: izgara_orb(kareler[0]), 3, 20)
print(f"  ızgaralı ORB süresi medyan {md_g:.2f} ms, p95 {p95_g:.2f} ms")

# ================================================================ 11. Video
baslik("11. Video: kare başına süre ve eşleşme sayısı (kare t ile t+1)")
video, kaynak = kareler[:100], "vtest.avi 768x576 (kamera için: --kamera)"
if "--kamera" in sys.argv:
    kam = kamera_kareleri(100)                 # önce kareler alınır; süre yalnız ORB ve eşlemedir
    if len(kam) >= 2:
        video, kaynak = kam, f"kamera 0, {kam[0].shape[1]}x{kam[0].shape[0]}"
    else:
        print("  kamera açılmadı; vtest.avi kullanılıyor")
print(f"  video kaynağı: {kaynak}, {len(video)} kare")
for ad, cikar in (("varsayılan ORB", lambda k: orb.detectAndCompute(k, None)),
                  ("ızgaralı ORB", lambda k: izgara_orb(k))):
    for _ in range(3):
        cikar(video[0])
    t_c, t_e, n_e_, n_iyi = [], [], [], []
    onceki = None
    for k in video:
        t0 = time.perf_counter(); kp_, d_ = cikar(k); t_c.append((time.perf_counter() - t0) * 1e3)
        if onceki is not None:
            t0 = time.perf_counter(); m_ = bfc.match(onceki, d_); t_e.append((time.perf_counter() - t0) * 1e3)
            n_e_.append(len(m_)); n_iyi.append(sum(1 for x in m_ if x.distance <= 40))
        onceki = d_
    print(f"  {ad:15s}: çıkarım medyan {np.median(t_c):5.2f} ms p95 {np.percentile(t_c, 95):5.2f}; "
          f"eşleme medyan {np.median(t_e):4.2f} ms; eşleşme medyan {np.median(n_e_):.0f} "
          f"(Hamming <= 40: {np.median(n_iyi):.0f}); 40 ms bütçenin %{(np.median(t_c) + np.median(t_e)) / 40 * 100:.1f}'i")

# ================================================================ 12. SIFT ile ORB
baslik("12. SIFT ile ORB: bilinen dönüşümde doğru eşleşme (building.jpg, hata < 3 piksel)")
sift = cv2.SIFT_create(1000)
orb_k = cv2.ORB_create(1000)
bf_l2 = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)


def dogru_oran(det, norm, img2, Hm):
    k1, d1 = det.detectAndCompute(bina, None)
    k2, d2 = det.detectAndCompute(img2, None)
    m_ = cv2.BFMatcher(norm, crossCheck=True).match(d1, d2)
    p1 = np.array([k1[m.queryIdx].pt for m in m_])
    p2 = np.array([k2[m.trainIdx].pt for m in m_])
    ph = (Hm @ np.vstack([p1.T, np.ones(len(p1))]))
    ph = (ph[:2] / ph[2]).T
    dogru = np.linalg.norm(ph - p2, axis=1) < 3
    return len(m_), int(dogru.sum())


sift_orb = []
for aci, olc in [(0, 1.0), (30, 1.0), (60, 1.0), (90, 1.0), (0, 0.8), (0, 0.6), (0, 0.5), (30, 0.7)]:
    M = cv2.getRotationMatrix2D(c, -aci, olc)
    Hm = np.vstack([M, [0, 0, 1]])
    img2 = cv2.warpAffine(bina, M, (W, H), flags=cv2.INTER_LINEAR)
    so = dogru_oran(orb_k, cv2.NORM_HAMMING, img2, Hm)
    ss = dogru_oran(sift, cv2.NORM_L2, img2, Hm)
    sift_orb.append((aci, olc, so, ss))
    print(f"  dönme {aci:2d}, ölçek {olc:.1f}:  ORB {so[1]:4d}/{so[0]:4d} = {so[1] / so[0]:.3f}   "
          f"SIFT {ss[1]:4d}/{ss[0]:4d} = {ss[1] / ss[0]:.3f}")
md_o, p_o = ms_olc(lambda: orb_k.detectAndCompute(bina, None), 3, 20)
md_s, p_s = ms_olc(lambda: sift.detectAndCompute(bina, None), 3, 20)
_, do1 = orb_k.detectAndCompute(bina, None)
_, ds1 = sift.detectAndCompute(bina, None)
md_mo, _ = ms_olc(lambda: cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(do1, do1), 2, 10)
md_ms, _ = ms_olc(lambda: bf_l2.match(ds1, ds1), 2, 10)
print(f"çıkarım (868x600, 1000 nokta): ORB medyan {md_o:.2f} ms, SIFT medyan {md_s:.2f} ms, oran {md_s / md_o:.1f}")
print(f"eşleme 1000x1000 çapraz denetim: ORB {md_mo:.2f} ms, SIFT {md_ms:.2f} ms; tanımlayıcı 32 bayt / 512 bayt")

# ================================================================ Şekiller
fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
renkli = cv2.cvtColor(bina, cv2.COLOR_GRAY2RGB)
ax[0].imshow(renkli)
for k in kp_cv[::3]:
    x_, y_ = k.pt
    r_ = k.size / 2
    ax[0].add_patch(plt.Circle((x_, y_), r_, fill=False, color="yellow", lw=0.7))
    t_ = math.radians(k.angle)
    ax[0].plot([x_, x_ + r_ * math.cos(t_)], [y_, y_ + r_ * math.sin(t_)], "r-", lw=0.8)
ax[0].set_title("ORB: daire = 31 x 1.2^düzey, çizgi = yoğunluk merkezi yönü (her 3. nokta)")
ax[0].axis("off")
ax[1].hist(hata37, bins=np.arange(-20, 20.5, 1), color="tab:blue")
ax[1].set_xlabel("açı hatası (derece)  [ölçülen - özgün - 37]")
ax[1].set_ylabel("nokta sayısı")
ax[1].set_title(f"37 derece döndürmede yönelim hatası (n = {len(hata37)})")
plt.tight_layout(); plt.savefig(CIKTI / "0010_yonelim.png", dpi=80); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
for ad, s_ in ist.items():
    ax[0].hist(s_["m"], bins=np.linspace(0, 1, 41), histtype="step", lw=1.6, label=ad)
    ax[1].plot(np.arange(1, 257), np.cumsum(s_["ev"]) / s_["ev"].sum(), lw=1.6, label=ad)
ax[0].set_xlabel("bitin 1 olma oranı (sınama yamaları)"); ax[0].set_ylabel("test sayısı"); ax[0].legend()
ax[0].set_title("Bit ortalaması: 0,5'e yakın = yüksek varyans")
ax[1].axhline(0.9, color="gray", ls=":")
ax[1].set_xlabel("özdeğer sırası"); ax[1].set_ylabel("birikimli varyans payı"); ax[1].legend()
ax[1].set_title("Özdeğer yayılımı: yavaş yükselen eğri = ilintisiz bitler")
plt.tight_layout(); plt.savefig(CIKTI / "0010_bit_istatistigi.png", dpi=80); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
for a_, (ad, kk) in zip(ax, (("varsayılan ORB (500)", kv), ("ızgaralı ORB (500, 8x6 hücre)", kg))):
    a_.imshow(kareler[0], cmap="gray")
    pp = np.array([k.pt for k in kk])
    a_.plot(pp[:, 0], pp[:, 1], "y.", ms=3)
    for i in range(1, 8):
        a_.axvline(i * 96, color="c", lw=0.5)
    for i in range(1, 6):
        a_.axhline(i * 96, color="c", lw=0.5)
    S = doluluk(kk, kareler[0].shape)
    a_.set_title(f"{ad}: dolu hücre {np.sum(S > 0)}/48"); a_.axis("off")
plt.tight_layout(); plt.savefig(CIKTI / "0010_izgara.png", dpi=80); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
nf = [(250, tablo[1]), (500, tablo[0]), (1000, tablo[2]), (2000, tablo[3])]
ax[0].plot([x for x, _ in nf], [t[1] for _, t in nf], "o-", label="nfeatures (768x576)")
coz = [(0.5, tablo[-2]), (0.75, tablo[-1]), (1.0, tablo[0])]
ax0b = ax[0].twiny()
ax0b.plot([x for x, _ in coz], [t[1] for _, t in coz], "s--", color="tab:orange", label="çözünürlük oranı (500 nokta)")
ax[0].set_xlabel("nfeatures"); ax0b.set_xlabel("çözünürlük oranı"); ax[0].set_ylabel("ms / kare (medyan)")
ax[0].legend(loc="upper left"); ax0b.legend(loc="lower right")
ax[0].set_title("ORB süresi: nokta sayısı ve çözünürlük", pad=28)
etik = [f"{a}°, x{o}" for a, o, _, _ in sift_orb]
xx = np.arange(len(sift_orb))
ax[1].bar(xx - 0.2, [so[1] / so[0] for _, _, so, _ in sift_orb], 0.4, label="ORB")
ax[1].bar(xx + 0.2, [ss[1] / ss[0] for _, _, _, ss in sift_orb], 0.4, label="SIFT")
ax[1].set_xticks(xx); ax[1].set_xticklabels(etik, rotation=30)
ax[1].set_ylabel("doğru eşleşme oranı"); ax[1].set_ylim(0, 1.3)
ax[1].legend(loc="upper right", ncol=2)                # çubukların üstünde boş şeritte
ax[1].set_title("Bilinen dönüşümde çapraz denetimli eşleşme doğruluğu")
plt.tight_layout(); plt.savefig(CIKTI / "0010_butce_ve_sift.png", dpi=80); plt.close()
print("\nPNG:", ", ".join(p.name for p in sorted(CIKTI.glob("0010_*.png"))))
