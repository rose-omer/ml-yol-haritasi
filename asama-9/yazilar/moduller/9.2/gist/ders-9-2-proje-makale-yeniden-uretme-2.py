"""Ders 0009 — Seçilen plan: OC-SORT (Cao ve ark., CVPR 2023), küçük kopya.

Hedef (Ders 04): Tablo 5, DanceTrack-val, HOTA. Satırlar: temel 47.8, +ORU 48.5, +OCM 52.1, +OCR 52.1.
DanceTrack videoları ve YOLOX ağırlığı bu makinede yok; indirme yapılmaz. Bu yüzden:
  - veri: DanceTrack'in iki özelliğini taklit eden yapay sahne (benzer görünüşlü kişiler,
    doğrusal olmayan hareket, sık örtüşme); tespitler gürültülü ve örtülünce kaybolur;
  - izleyici: OC-SORT sıfırdan NumPy ile (Kalman, ORU, OCM, OCR); makaledeki sayı değil,
    Tablo 5'teki bileşen etkilerinin yönü sınanır.
Bölümler:
  1. Yapay sahne ve tespitler.
  2. HOTA (TrackEval'in algoritması) ve elle hesaplanan üç durumla doğrulama.
  3. İzleyici: SORT temeli + ORU + OCM + OCR (bayraklarla).
  4. Belirlenimcilik: aynı girdiyle 3 koşu, SHA-256 özetleri.
  5. Ana sonuç ve ablation: 10 dizi; Ders 08 yardımcılarıyla GA, eşli t, kesin Wilcoxon, Holm.
Yalnız CPU; birkaç saniye sürer.
"""
import os

for _ad in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_ad, "1")

import ast
import hashlib
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

sys.stdout.reconfigure(encoding="utf-8")
BASLANGIC, BASLANGIC_CPU = time.perf_counter(), time.process_time()


def ders08_yukle(adlar=("t_araligi", "esli_t", "wilcoxon_kesin", "holm")):
    """Ders 08 dosyasından yalnız importları ve istenen fonksiyonları al (dosyanın kendi deneyleri koşmaz)."""
    yol = Path(__file__).resolve().parent / "0008_istatistik_karsilastirma.py"
    agac = ast.parse(yol.read_text(encoding="utf-8"))
    govde = [d for d in agac.body if isinstance(d, (ast.Import, ast.ImportFrom))
             or (isinstance(d, ast.FunctionDef) and d.name in adlar)]
    alan = {}
    exec(compile(ast.Module(govde, type_ignores=[]), str(yol), "exec"), alan)
    return [alan[ad] for ad in adlar]


t_araligi, esli_t, wilcoxon_kesin, holm = ders08_yukle()
TABLO5 = {"temel": 47.8, "+ORU": 48.5, "+OCM": 52.1, "+OCR": 52.1}   # DanceTrack-val HOTA


# ================================================================ 1. yapay sahne
def sahne(tohum, n_kisi=8, n_kare=300, w=50.0, h=120.0):
    """Her kişi: merkez = taban + genlik * sin(omega t + faz), x ve y için ayrı frekans.
    Döndürür: gt[t] = (kimlikler, kutular x1y1x2y2), tespit[t] = kutular."""
    rng = np.random.default_rng([tohum, 0])
    taban = np.c_[rng.uniform(150, 850, n_kisi), rng.uniform(150, 350, n_kisi)]
    genlik = np.c_[rng.uniform(60, 160, n_kisi), rng.uniform(20, 60, n_kisi)]
    omega = rng.uniform(2 * np.pi / 90, 2 * np.pi / 40, (n_kisi, 2))    # 40-90 karelik dönem
    faz = rng.uniform(0, 2 * np.pi, (n_kisi, 2))
    gt, tespit = [], []
    for t in range(n_kare):
        c = taban + genlik * np.sin(omega * t + faz)
        kutu = np.c_[c[:, 0] - w / 2, c[:, 1] - h / 2, c[:, 0] + w / 2, c[:, 1] + h / 2]
        gt.append((np.arange(n_kisi), kutu))
        on = kutu[:, 3]                                            # alt kenarı büyük olan öndedir
        kayip = rng.random(n_kisi) < 0.03                          # tespitçinin rastgele kaçırması
        for i in range(n_kisi):
            for j in range(n_kisi):
                if on[j] > on[i] and ortu_orani(kutu[i], kutu[j]) > 0.5 and rng.random() < 0.8:
                    kayip[i] = True                                # yarısından çoğu örtülü
        d = kutu[~kayip] + rng.normal(0, 3.0, (int((~kayip).sum()), 4))   # 3 piksel köşe gürültüsü
        tespit.append(d)
    return gt, tespit


def ortu_orani(a, b):
    """a kutusunun b tarafından örtülen alan oranı."""
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return iw * ih / ((a[2] - a[0]) * (a[3] - a[1]))


def iou(a, b):
    """a: (n,4), b: (m,4), x1y1x2y2 -> (n,m) IoU matrisi."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    kes = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    alan_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    alan_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return kes / (alan_a[:, None] + alan_b[None, :] - kes)


# ================================================================ 2. HOTA
ALFALAR = np.arange(0.05, 0.99, 0.05)                              # TrackEval: 19 eşik


def hota(gt, iz):
    """Luiten ve ark. (2020) HOTA, TrackEval hota.py algoritmasıyla.
    gt, iz: kare başına (kimlikler, kutular). Döndürür: HOTA, DetA, AssA (19 eşiğin ortalaması)."""
    g_id = {k: i for i, k in enumerate(sorted({int(k) for ids, _ in gt for k in ids}))}
    t_id = {k: i for i, k in enumerate(sorted({int(k) for ids, _ in iz for k in ids}))}
    G, T = len(g_id), len(t_id)
    olasi = np.zeros((G, T))
    g_say, t_say = np.zeros(G), np.zeros(T)
    benz = []
    for (gi, gk), (ti, tk) in zip(gt, iz):                         # 1. geçiş: küresel hizalama puanı
        gi = np.array([g_id[int(k)] for k in gi], int)
        ti = np.array([t_id[int(k)] for k in ti], int)
        s = iou(gk, tk) if len(gi) and len(ti) else np.zeros((len(gi), len(ti)))
        payda = s.sum(0)[None, :] + s.sum(1)[:, None] - s
        s_iou = np.divide(s, payda, out=np.zeros_like(s), where=payda > 1e-10)
        olasi[gi[:, None], ti[None, :]] += s_iou
        g_say[gi] += 1
        t_say[ti] += 1
        benz.append((gi, ti, s))
    hiza = olasi / np.maximum(1e-10, g_say[:, None] + t_say[None, :] - olasi)
    TP, FN, FP = (np.zeros(len(ALFALAR)) for _ in range(3))
    eslesme = np.zeros((len(ALFALAR), G, T))
    for gi, ti, s in benz:                                          # 2. geçiş: kare başına eşleme
        if len(gi) == 0 or len(ti) == 0:
            FN += len(gi)
            FP += len(ti)
            continue
        r, c = linear_sum_assignment(-(hiza[gi[:, None], ti[None, :]] * s))
        for a, alfa in enumerate(ALFALAR):
            tut = s[r, c] >= alfa - 1e-10
            n = int(tut.sum())
            TP[a] += n
            FN[a] += len(gi) - n
            FP[a] += len(ti) - n
            eslesme[a, gi[r[tut]], ti[c[tut]]] += 1
    AssA = np.zeros(len(ALFALAR))
    for a in range(len(ALFALAR)):
        m = eslesme[a]
        ass = m / np.maximum(1, g_say[:, None] + t_say[None, :] - m)
        AssA[a] = (m * ass).sum() / max(1, TP[a])
    DetA = TP / np.maximum(1, TP + FN + FP)
    return {"HOTA": float(np.mean(np.sqrt(DetA * AssA))), "DetA": float(DetA.mean()),
            "AssA": float(AssA.mean())}


def kutu_kaydir(k, dx):
    return k + np.array([dx, 0, dx, 0])


print("=== 2. HOTA doğrulaması (elle hesaplanan üç durum) ===")
k0 = np.array([[0.0, 0, 50, 100]])
gt_dz = [(np.array([0]), k0) for _ in range(10)]
d1 = hota(gt_dz, gt_dz)
d2 = hota(gt_dz, [(np.array([1 if t < 5 else 2]), k0) for t in range(10)])
dx06 = 50 * (1 - 0.6) / (1 + 0.6)                                   # IoU = (50-dx)/(50+dx) = 0.6
d3 = hota(gt_dz, [(np.array([1]), kutu_kaydir(k0, dx06)) for _ in range(10)])
print(f"(a) izleyici = GT          : HOTA {d1['HOTA']:.4f} DetA {d1['DetA']:.4f} AssA {d1['AssA']:.4f}  beklenen 1")
print(f"(b) 5. karede kimlik değişir: HOTA {d2['HOTA']:.4f} AssA {d2['AssA']:.4f}  beklenen sqrt(0.5) = {np.sqrt(0.5):.4f}")
print(f"(c) her karede IoU 0.6     : HOTA {d3['HOTA']:.4f}  beklenen 12/19 = {12 / 19:.4f} (19 eşiğin 12'si <= 0.6)")
hota_dogru = (abs(d1["HOTA"] - 1) < 1e-9 and abs(d2["HOTA"] - np.sqrt(0.5)) < 1e-9
              and abs(d3["HOTA"] - 12 / 19) < 1e-9)


# ================================================================ 3. izleyici
@dataclass(frozen=True)
class Ayar:
    oru: bool = True            # ORU: gözlem merkezli yeniden güncelleme
    ocm: bool = True            # OCM: gözlem merkezli momentum
    ocr: bool = True            # OCR: gözlem merkezli kurtarma
    iou_esik: float = 0.3
    ocm_agirlik: float = 0.2    # resmî koddaki inertia
    delta_t: int = 3            # OCM yönü için gözlem aralığı
    max_yas: int = 30
    min_vurus: int = 3


def xysr(k):
    w, h = k[2] - k[0], k[3] - k[1]
    return np.array([k[0] + w / 2, k[1] + h / 2, w * h, w / h])


def kutu(z):
    w = np.sqrt(max(z[2] * z[3], 1e-6))
    h = z[2] / w
    return np.array([z[0] - w / 2, z[1] - h / 2, z[0] + w / 2, z[1] + h / 2])


class Iz:
    """SORT Kalman süzgeci: durum [x, y, s, r, vx, vy, vs], ölçüm [x, y, s, r] (Bewley ve ark. 2016)."""
    F = np.eye(7)
    F[[0, 1, 2], [4, 5, 6]] = 1
    H = np.eye(4, 7)

    def __init__(self, k, kimlik, t, ayar):
        self.x = np.r_[xysr(k), 0, 0, 0]
        self.P = np.diag([10, 10, 10, 10, 1e4, 1e4, 1e4]).astype(float)
        self.Q = np.diag([1, 1, 1, 1, 0.01, 0.01, 1e-4])
        self.R = np.diag([1, 1, 10, 10]).astype(float)
        self.kimlik, self.ayar = kimlik, ayar
        self.gozlem = {t: k}                                        # kare -> gözlenen kutu
        self.son_t, self.vurus, self.kayip = t, 1, 0
        self.donmus = None                                          # ORU için kaybolma anındaki durum
        self.hiz = None                                             # OCM: gözlemlerden birim yön (dy, dx)

    def tahmin(self):
        if self.x[2] + self.x[6] <= 0:
            self.x[6] = 0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.kayip += 1
        if self.kayip > 1:
            self.vurus = 0
        return kutu(self.x)

    def _guncelle(self, z):
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = (np.eye(7) - K @ self.H) @ self.P

    def kayip_kare(self):
        """Bu karede gözlem yok: ilk kayıpta durumu dondur (resmî kodda freeze)."""
        if self.donmus is None:
            self.donmus = (self.x.copy(), self.P.copy())

    def guncelle(self, k, t):
        bosluk = t - self.son_t
        if self.ayar.oru and self.donmus is not None and bosluk > 1:
            # ORU: donmuş duruma dön; son gözlemden yeni gözleme doğrusal sanal gözlemlerle yeniden süz
            self.x, self.P = self.donmus
            a, b = xysr(self.gozlem[self.son_t]), xysr(k)
            wa, ha = np.sqrt(a[2] * a[3]), np.sqrt(a[2] / a[3])
            wb, hb = np.sqrt(b[2] * b[3]), np.sqrt(b[2] / b[3])
            for i in range(1, bosluk + 1):
                f = i / bosluk
                x, y = a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])
                w, h = wa + f * (wb - wa), ha + f * (hb - ha)
                self._guncelle(np.array([x, y, w * h, w / h]))
                if i < bosluk:
                    self.x = self.F @ self.x
                    self.P = self.F @ self.P @ self.F.T + self.Q
        else:
            self._guncelle(xysr(k))
        self.donmus = None
        self.hiz = birim_yon(self.onceki_gozlem(t), k)
        self.gozlem[t] = k
        self.son_t, self.kayip = t, 0
        self.vurus += 1

    def onceki_gozlem(self, t):
        """t - delta_t, ..., t - 1 karelerinden ilk bulunan gözlem; yoksa son gözlem (resmî k_previous_obs)."""
        for d in range(self.ayar.delta_t, 0, -1):
            if t - d in self.gozlem:
                return self.gozlem[t - d]
        return self.gozlem[self.son_t]


def birim_yon(a, b):
    ca = np.array([(a[0] + a[2]) / 2, (a[1] + a[3]) / 2])
    cb = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
    d = cb - ca
    n = np.hypot(*d) + 1e-6
    return np.array([d[1], d[0]]) / n


def esle(maliyet_artisi, iou_m, esik):
    """Macar algoritmasıyla en büyük (IoU + ek puan); IoU eşiğin altındaki eşleşmeler atılır."""
    if iou_m.size == 0:
        return []
    r, c = linear_sum_assignment(-(iou_m + maliyet_artisi))
    return [(i, j) for i, j in zip(r, c) if iou_m[i, j] >= esik]


def izle(tespit, ayar):
    izler, kimlik, cikti = [], 0, []
    for t, D in enumerate(tespit):
        tah = np.array([iz.tahmin() for iz in izler]).reshape(-1, 4)
        M = iou(D, tah) if len(D) and len(izler) else np.zeros((len(D), len(izler)))
        ek = np.zeros_like(M)
        if ayar.ocm and M.size:                                     # OCM: yön tutarlılığı puanı
            for j, iz in enumerate(izler):
                if iz.hiz is None:
                    continue
                v, onceki = iz.hiz, iz.onceki_gozlem(t)
                for i in range(len(D)):
                    u = birim_yon(onceki, D[i])
                    aci = np.arccos(np.clip(v @ u, -1, 1))
                    ek[i, j] = ayar.ocm_agirlik * (np.pi / 2 - abs(aci)) / np.pi
        eslesen = esle(ek, M, ayar.iou_esik)
        bos_d = sorted(set(range(len(D))) - {i for i, _ in eslesen})
        bos_i = sorted(set(range(len(izler))) - {j for _, j in eslesen})
        if ayar.ocr and bos_d and bos_i:                             # OCR: son gözleme göre ikinci tur
            son = np.array([izler[j].gozlem[izler[j].son_t] for j in bos_i])
            M2 = iou(D[bos_d], son)
            ek2 = esle(np.zeros_like(M2), M2, ayar.iou_esik)
            eslesen += [(bos_d[i], bos_i[j]) for i, j in ek2]
            bos_d = sorted(set(bos_d) - {bos_d[i] for i, _ in ek2})
            bos_i = sorted(set(bos_i) - {bos_i[j] for _, j in ek2})
        for i, j in eslesen:
            izler[j].guncelle(D[i], t)
        for j in bos_i:
            izler[j].kayip_kare()
        for i in bos_d:
            izler.append(Iz(D[i], kimlik, t, ayar))
            kimlik += 1
        ids, kutular = [], []
        for iz in izler:
            if iz.kayip < 1 and (iz.vurus >= ayar.min_vurus or t < ayar.min_vurus):
                ids.append(iz.kimlik)
                kutular.append(kutu(iz.x))
        cikti.append((np.array(ids, int), np.array(kutular).reshape(-1, 4)))
        izler = [iz for iz in izler if iz.kayip <= ayar.max_yas]
    return cikti


# ================================================================ 4. belirlenimcilik
print("\n=== 4. Belirlenimcilik: aynı tespitlerle 3 koşu ===")
TAM = Ayar()
gt0, tespit0 = sahne(0)
ozetler = []
for k in range(3):
    c = izle(tespit0, TAM)
    h = hashlib.sha256()
    for ids, kt in c:
        h.update(ids.tobytes())
        h.update(np.round(kt, 6).tobytes())
    ozetler.append(h.hexdigest()[:16])
print("SHA-256 (ilk 16):", ozetler, "-> aynı" if len(set(ozetler)) == 1 else "-> FARKLI")

# ================================================================ 5. ana sonuç ve ablation
print("\n=== 5. Ana sonuç ve ablation: 10 yapay dizi (8 kişi, 300 kare) ===")
DIZILER = list(range(10))
veri = [sahne(s) for s in DIZILER]
n_gt = sum(len(ids) for g, _ in veri for ids, _ in g)
n_tes = sum(len(d) for _, ts in veri for d in ts)
print(f"GT kutusu {n_gt}, tespit {n_tes} (kaçırma %{100 * (1 - n_tes / n_gt):.1f})")
kosullar = [
    ("tam OC-SORT", TAM),
    ("- ORU", replace(TAM, oru=False)),
    ("- OCM", replace(TAM, ocm=False)),
    ("- OCR", replace(TAM, ocr=False)),
    ("SORT temeli (üçü de yok)", replace(TAM, oru=False, ocm=False, ocr=False)),
]
sonuc = {}
for ad, a in kosullar:
    sonuc[ad] = [hota(g, izle(ts, a)) for g, ts in veri]


def ort_ga(x):
    ort, _, se, tk, _ = t_araligi(x)
    return ort, tk * se


print("| koşul | HOTA (ort ± GA) | DetA | AssA | fark (ort ± GA) | p eşli t | p Holm | p Wilcoxon |")
print("|---|---|---|---|---|---|---|---|")
temel = np.array([100 * r["HOTA"] for r in sonuc["tam OC-SORT"]])
pler, satir = [], []
for ad, _ in kosullar:
    x = np.array([100 * r["HOTA"] for r in sonuc[ad]])
    det = np.mean([100 * r["DetA"] for r in sonuc[ad]])
    ass = np.mean([100 * r["AssA"] for r in sonuc[ad]])
    m, y = ort_ga(x)
    if ad == "tam OC-SORT":
        satir.append([ad, f"{m:.2f} ± {y:.2f}", f"{det:.2f}", f"{ass:.2f}", "—", "—", None, "—"])
        continue
    d = x - temel
    md, yd = ort_ga(d)
    p = float(esli_t(temel, x)[1]) if np.ptp(d) > 0 else (1.0 if d[0] == 0 else 0.0)
    pler.append(p)
    satir.append([ad, f"{m:.2f} ± {y:.2f}", f"{det:.2f}", f"{ass:.2f}", f"{md:+.2f} ± {yd:.2f}",
                  f"{p:.4f}", len(pler) - 1, f"{wilcoxon_kesin(d)[3]:.4f}"])
ph = holm(pler)[0]
for s in satir:
    s[6] = "—" if s[6] is None else f"{ph[s[6]]:.4f}"
    print("| " + " | ".join(s) + " |")
print(f"Wilcoxon, n={len(DIZILER)}, iki yanlı en küçük p: {2 / 2 ** len(DIZILER):.4f}")
ocm_etki = -ort_ga(np.array([100 * r["HOTA"] for r in sonuc["- OCM"]]) - temel)[0]
print(f"Tablo 5 farkları (DanceTrack-val): ORU {TABLO5['+ORU'] - TABLO5['temel']:+.1f}, "
      f"OCM {TABLO5['+OCM'] - TABLO5['+ORU']:+.1f}, OCR {TABLO5['+OCR'] - TABLO5['+OCM']:+.1f}; "
      f"tam {TABLO5['+OCR']}")
print(f"OCM etkisi: ölçülen {ocm_etki:+.2f}, Tablo 5 {TABLO5['+OCM'] - TABLO5['+ORU']:+.1f} -> "
      f"hedef etkinin %{100 * ocm_etki / (TABLO5['+OCM'] - TABLO5['+ORU']):.0f}'i (mutlak HOTA karşılaştırılamaz: veri farklı)")

sure, cpu = time.perf_counter() - BASLANGIC, time.process_time() - BASLANGIC_CPU
print(f"\nGPU saati: 0; CPU süresi (process_time) {cpu:.1f} s; duvar saati {sure:.1f} s")
esikler = [
    ("O1 HOTA elle hesaplanan üç durumda doğru", hota_dogru),
    ("O2 izleyici belirlenimci (3 koşu aynı)", len(set(ozetler)) == 1),
    ("O3 en az 3 dizi", len(DIZILER) >= 3),
]
for ad, ok in esikler:
    print(f"{ad:45s} {'GEÇTİ' if ok else 'KALDI'}")
