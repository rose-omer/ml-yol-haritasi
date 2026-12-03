"""Ders 0029 — SORT ve takip metrikleri: MOTA, IDF1, HOTA.

Bölümler:
  1. Çekirdek denetimi: Macar (Ders 0018, macar_n3) = scipy; Kalman işlevleri Ders 0028'den
  2. Elle örnek: IoU, 1-IoU maliyeti, Macar, eşik (bir kare, 2 iz, 3 tespit)
  3. Örtülme oyuncağı: max_age ve min_hits ile kimlik değişimi, parçalanma
  4. Aynı izde üç metrik: A (ortada değişim), B (sonda değişim), C (yarıda kayıp); LocA ve alfa
  5. MOT17 FRCNN dizileri (02, 04, 05, 09): SORT; kendi MOTA/IDF1/HOTA ve TrackEval karşılaştırması
  6. max_age ve min_hits taraması
  7. Tespit kalitesi: DPM / FRCNN / SDP
  8. Metrik duyarlılığı: GT üzerinde kontrollü bozma (FN, FP, kimlik değişimi, konum gürültüsü)
  9. HOTA'nın alfa eğrisi (DetA, AssA)
Çalıştırma (CPU yeter; GPU kullanılmaz):
  asama-5/.venv-gpu/Scripts/python.exe -X utf8 asama-5/kod/0029_sort_takip_metrikleri.py > asama-5/kod/cikti/0029_cikti.txt
Tohum sabit. Veri: asama-5/veri/MOT17/train. TrackEval: asama-5/veri/TrackEval (git klonu).
Ders 0018 ve 0028 betikleri içe aktarılınca deneylerini koşturur; bu yüzden yalnız işlev tanımlarını
AST ile çekiyoruz (dosyalara dokunulmaz).
"""
import ast
import builtins
import contextlib
import io
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment

KOD = Path(__file__).resolve().parent
KOK = KOD.parent
VERI = KOK / "veri" / "MOT17" / "train"
CIKTI = KOD / "cikti"
CALISMA = CIKTI / "0029_takip"
CIKTI.mkdir(exist_ok=True)
CALISMA.mkdir(exist_ok=True)
np.set_printoptions(precision=4, suppress=True, linewidth=130)
EPS = np.finfo(float).eps


def baslik(s):
    print()
    print("=== " + s + " ===")


def cek(dosya, adlar):
    """Bir betikten yalnız üst düzey işlev tanımlarını yükler (betik koşmaz)."""
    agac = ast.parse(Path(dosya).read_text(encoding="utf-8"))
    dugumler = [n for n in agac.body if isinstance(n, ast.FunctionDef) and n.name in adlar]
    ns = {"np": np}
    exec(compile(ast.Module(dugumler, []), str(dosya), "exec"), ns)
    assert all(a in ns for a in adlar), adlar
    return ns


k28 = cek(KOD / "0028_kalman_filtresi.py", ["tahmin", "guncelle", "kutu_to_z", "x_to_kutu"])
k18 = cek(KOD / "0018_macar_atama.py", ["macar_n3"])
tahmin, guncelle = k28["tahmin"], k28["guncelle"]
kutu_to_z, x_to_kutu = k28["kutu_to_z"], k28["x_to_kutu"]
macar_n3 = k18["macar_n3"]

# SORT'un Kalman sabitleri (Ders 0028, bölüm 5; SORT §3.2 durumu [u, v, s, r, du, dv, ds])
F7 = np.eye(7); F7[0, 4] = F7[1, 5] = F7[2, 6] = 1.0
H7 = np.zeros((4, 7)); H7[:4, :4] = np.eye(4)
R7 = np.eye(4); R7[2:, 2:] *= 10.0
Q7 = np.eye(7); Q7[-1, -1] *= 0.01; Q7[4:, 4:] *= 0.01
P7 = np.eye(7); P7[4:, 4:] *= 1000.0; P7 *= 10.0


# --------------------------------------------------------------------------
# IoU, ilişkilendirme, SORT
# --------------------------------------------------------------------------
def iou_matris(a, b):
    """a (n,4), b (m,4) kutuları (x1,y1,x2,y2) -> (n,m) IoU."""
    a = np.asarray(a, float).reshape(-1, 4); b = np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    w = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    h = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    ic = w * h
    alan_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    alan_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    birlesim = alan_a[:, None] + alan_b[None, :] - ic
    return np.where(birlesim > 0, ic / np.where(birlesim > 0, birlesim, 1), 0.0)


def iliskilendir(iz_kutu, tespit, esik):
    """Satır = iz, sütun = tespit. Maliyet 1-IoU; Macar (Ders 0018); IoU < esik olan çiftler atılır.
    Dönüş: eşleşen (iz, tespit) çiftleri, eşleşmeyen izler, eşleşmeyen tespitler."""
    n, m = len(iz_kutu), len(tespit)
    if n == 0 or m == 0:
        return [], list(range(n)), list(range(m))
    iou = iou_matris(iz_kutu, tespit)
    es = macar_n3(1.0 - iou)[0]
    cift = [(i, int(es[i])) for i in range(n) if es[i] >= 0 and iou[i, es[i]] >= esik]
    kul_i = {i for i, _ in cift}; kul_j = {j for _, j in cift}
    return cift, [i for i in range(n) if i not in kul_i], [j for j in range(m) if j not in kul_j]


class Iz:
    def __init__(self, kutu, kimlik):
        self.x = np.r_[kutu_to_z(kutu), 0.0, 0.0, 0.0]
        self.P = P7.copy()
        self.id = kimlik
        self.gecen = 0      # son güncellemeden beri kare (time_since_update)
        self.isabet = 0     # toplam eşleşme
        self.seri = 0       # ardışık eşleşme (hit_streak)

    def tahmin_et(self):
        if self.x[6] + self.x[2] <= 0:      # alan negatife gitmesin (Ders 0028, Hata 4)
            self.x[6] = 0.0
        self.x, self.P = tahmin(self.x, self.P, F7, Q7)
        if self.gecen > 0:
            self.seri = 0
        self.gecen += 1
        return x_to_kutu(self.x)

    def guncelle(self, kutu):
        self.x, self.P = guncelle(self.x, self.P, kutu_to_z(kutu), H7, R7)[:2]
        self.gecen = 0
        self.isabet += 1
        self.seri += 1


class Sort:
    def __init__(self, max_age=1, min_hits=3, iou_esik=0.3):
        self.max_age, self.min_hits, self.iou_esik = max_age, min_hits, iou_esik
        self.izler, self.kare, self.sayac = [], 0, 0

    def adim(self, tespit):
        """tespit (n,4) xyxy -> satırlar (x1,y1,x2,y2,id)."""
        self.kare += 1
        tespit = np.asarray(tespit, float).reshape(-1, 4)
        tah = np.array([iz.tahmin_et() for iz in self.izler]).reshape(-1, 4)
        gecerli = np.isfinite(tah).all(1)
        self.izler = [iz for iz, g in zip(self.izler, gecerli) if g]; tah = tah[gecerli]
        cift, _, bos_t = iliskilendir(tah, tespit, self.iou_esik)
        for i, j in cift:
            self.izler[i].guncelle(tespit[j])
        for j in bos_t:
            self.sayac += 1
            iz = Iz(tespit[j], self.sayac)
            iz.isabet = iz.seri = 1             # ilk tespit de bir isabettir
            self.izler.append(iz)
        cikis = []
        for iz in self.izler:
            if iz.gecen < 1 and (iz.seri >= self.min_hits or self.kare <= self.min_hits):
                cikis.append([*x_to_kutu(iz.x), iz.id])
        self.izler = [iz for iz in self.izler if iz.gecen <= self.max_age]
        return np.array(cikis).reshape(-1, 5)


# --------------------------------------------------------------------------
# MOT17 okuma/yazma
# --------------------------------------------------------------------------
def seq_uzunluk(seq):
    for s in (VERI / seq / "seqinfo.ini").read_text().splitlines():
        if s.startswith("seqLength"):
            return int(s.split("=")[1])


def kare_listesi(satirlar, T, sutun):
    """satirlar (N, k) -> kare başına satır grupları (0 tabanlı kare)."""
    out = [[] for _ in range(T)]
    for r in satirlar:
        out[int(r[0]) - 1].append(r)
    return [np.array(o).reshape(-1, satirlar.shape[1]) for o in out]


def oku_gt(seq):
    a = np.loadtxt(VERI / seq / "gt" / "gt.txt", delimiter=",")
    T = seq_uzunluk(seq)
    gt = []
    for g in kare_listesi(a, T, 9):
        kutu = np.c_[g[:, 2], g[:, 3], g[:, 2] + g[:, 4], g[:, 3] + g[:, 5]]
        gt.append((g[:, 1].astype(int), kutu, g[:, 7].astype(int), g[:, 6].astype(int)))
    return gt


def oku_tespit(seq, esik):
    a = np.loadtxt(VERI / seq / "det" / "det.txt", delimiter=",")
    a = a[(a[:, 6] >= esik) & (a[:, 4] > 0) & (a[:, 5] > 0)]
    T = seq_uzunluk(seq)
    return [np.c_[g[:, 2], g[:, 3], g[:, 2] + g[:, 4], g[:, 3] + g[:, 5]] for g in kare_listesi(a, T, 10)]


def yaz_iz(yol, cikislar):
    """MOTChallenge biçimi: kare, id, x, y, w, h, puan, -1, -1, -1."""
    with open(yol, "w") as f:
        for t, c in enumerate(cikislar, 1):
            for x1, y1, x2, y2, k in c:
                f.write("%d,%d,%.2f,%.2f,%.2f,%.2f,1,-1,-1,-1\n" % (t, k, x1, y1, x2 - x1, y2 - y1))


def oku_iz(yol, T):
    try:
        a = np.loadtxt(yol, delimiter=",", ndmin=2)
    except Exception:
        a = np.zeros((0, 10))
    out = []
    for g in kare_listesi(a, T, 10) if len(a) else [np.zeros((0, 10))] * T:
        kutu = np.c_[g[:, 2], g[:, 3], g[:, 2] + g[:, 4], g[:, 3] + g[:, 5]] if len(g) else np.zeros((0, 4))
        out.append((g[:, 1].astype(int) if len(g) else np.zeros(0, int), kutu))
    return out


# --------------------------------------------------------------------------
# Metrikler (sıfırdan): ön işleme, CLEAR (MOTA), kimlik (IDF1), HOTA
# --------------------------------------------------------------------------
DISTRAKTOR = (2, 7, 8, 12)   # person_on_vehicle, static_person, distractor, reflection


def hazirla(gt, iz):
    """MOT17 ön işleme (TrackEval ile aynı kural): bütün GT'ye eşleşip distraktör çıkan iz kutuları atılır;
    GT'den yalnız yaya ve bayrağı 1 olanlar kalır; kimlikler 0..n-1'e yeniden numaralanır."""
    T = len(gt)
    gi_l, ti_l, s_l = [], [], []
    for (gid, gk, gs, gb), (tid, tk) in zip(gt, iz):
        S = iou_matris(gk, tk)
        sil = np.zeros(0, int)
        if len(gid) and len(tid):
            M = S.copy(); M[M < 0.5 - EPS] = 0
            r, c = linear_sum_assignment(-M)
            ok = M[r, c] > EPS
            r, c = r[ok], c[ok]
            sil = c[np.isin(gs[r], DISTRAKTOR)]
        kal_t = np.setdiff1d(np.arange(len(tid)), sil)
        kal_g = (gb != 0) & (gs == 1)
        gi_l.append(gid[kal_g]); ti_l.append(tid[kal_t]); s_l.append(S[kal_g][:, kal_t])
    hepsi_g = np.unique(np.concatenate(gi_l)) if sum(len(x) for x in gi_l) else np.zeros(0, int)
    hepsi_t = np.unique(np.concatenate(ti_l)) if sum(len(x) for x in ti_l) else np.zeros(0, int)
    gm = {int(k): i for i, k in enumerate(hepsi_g)}; tm = {int(k): i for i, k in enumerate(hepsi_t)}
    gi_l = [np.array([gm[int(k)] for k in x], int) for x in gi_l]
    ti_l = [np.array([tm[int(k)] for k in x], int) for x in ti_l]
    return dict(gt=gi_l, iz=ti_l, S=s_l, G=len(hepsi_g), Z=len(hepsi_t),
                n_gt=sum(len(x) for x in gi_l), n_iz=sum(len(x) for x in ti_l))


def clear(v, esik=0.5):
    """CLEAR MOT (HOTA makalesi §4.1): kare başına Macar eşlemesi; bir önceki karedeki eşleşme +1000 ile korunur."""
    G = v["G"]
    son_iz = np.full(G, np.nan)          # her GT kimliğinin son eşleştiği iz (IDSW için)
    onceki = np.full(G, np.nan)          # bir önceki karedeki eşleşme (süreklilik ödülü)
    sayi = np.zeros(G); esl = np.zeros(G); parca = np.zeros(G)
    r = dict(TP=0, FP=0, FN=0, IDSW=0, motp=0.0)
    for gi, ti, S in zip(v["gt"], v["iz"], v["S"]):
        if len(gi) == 0:
            r["FP"] += len(ti); continue
        if len(ti) == 0:
            r["FN"] += len(gi); sayi[gi] += 1; continue
        M = 1000.0 * (ti[None, :] == onceki[gi[:, None]]) + S
        M[S < esik - EPS] = 0
        a, b = linear_sum_assignment(-M)
        ok = M[a, b] > EPS
        a, b = a[ok], b[ok]
        mg, mt = gi[a], ti[b]
        r["IDSW"] += int(np.sum(~np.isnan(son_iz[mg]) & (son_iz[mg] != mt)))
        sayi[gi] += 1; esl[mg] += 1
        yeni = np.isnan(onceki)
        son_iz[mg] = mt
        onceki[:] = np.nan; onceki[mg] = mt
        parca += yeni & ~np.isnan(onceki)
        r["TP"] += len(mg); r["FN"] += len(gi) - len(mg); r["FP"] += len(ti) - len(mg)
        r["motp"] += S[a, b].sum()
    r["Frag"] = int(np.sum(parca[parca > 0] - 1))
    r["gt"] = r["TP"] + r["FN"]
    return clear_son(r)


def clear_son(r):
    gt = max(1, r["TP"] + r["FN"])
    r["MOTA"] = (r["TP"] - r["FP"] - r["IDSW"]) / gt
    r["MOTP"] = r["motp"] / max(1, r["TP"])
    return r


def kimlik(v, esik=0.5):
    """IDF1 (HOTA makalesi §4.2): küresel iz-iz Macar eşlemesi; maliyet = IDFN + IDFP."""
    G, Z = v["G"], v["Z"]
    ortak = np.zeros((G, Z)); gs = np.zeros(G); zs = np.zeros(Z)
    for gi, ti, S in zip(v["gt"], v["iz"], v["S"]):
        a, b = np.nonzero(S >= esik)
        ortak[gi[a], ti[b]] += 1
        gs[gi] += 1; zs[ti] += 1
    fp = np.zeros((G + Z, G + Z)); fn = np.zeros((G + Z, G + Z))
    fp[G:, :Z] = 1e10; fn[:G, Z:] = 1e10
    for g in range(G):
        fn[g, :Z] = gs[g]; fn[g, Z + g] = gs[g]
    for z in range(Z):
        fp[:G, z] = zs[z]; fp[z + G, z] = zs[z]
    fn[:G, :Z] -= ortak; fp[:G, :Z] -= ortak
    r_, c_ = linear_sum_assignment(fn + fp)
    IDFN = int(fn[r_, c_].sum()); IDFP = int(fp[r_, c_].sum()); IDTP = int(gs.sum()) - IDFN
    return kimlik_son(dict(IDTP=IDTP, IDFP=IDFP, IDFN=IDFN))


def kimlik_son(r):
    r["IDF1"] = r["IDTP"] / max(1.0, r["IDTP"] + 0.5 * r["IDFP"] + 0.5 * r["IDFN"])
    return r


ALFA = np.arange(0.05, 0.951, 0.05)


def hota(v):
    """HOTA (makale (13)-(21)); eşleme küresel hizalama skoru x benzerlik ile (TrackEval uygulaması)."""
    G, Z, A = v["G"], v["Z"], len(ALFA)
    pot = np.zeros((G, Z)); gs = np.zeros((G, 1)); zs = np.zeros((1, Z))
    for gi, ti, S in zip(v["gt"], v["iz"], v["S"]):
        den = S.sum(0)[None, :] + S.sum(1)[:, None] - S
        sj = np.zeros_like(S); mk = den > EPS
        sj[mk] = S[mk] / den[mk]
        pot[gi[:, None], ti[None, :]] += sj
        gs[gi] += 1; zs[0, ti] += 1
    glob = pot / (gs + zs - pot)
    esl = [np.zeros((G, Z)) for _ in ALFA]
    TP = np.zeros(A); FN = np.zeros(A); FP = np.zeros(A); loc = np.zeros(A)
    for gi, ti, S in zip(v["gt"], v["iz"], v["S"]):
        if len(gi) == 0:
            FP += len(ti); continue
        if len(ti) == 0:
            FN += len(gi); continue
        a, b = linear_sum_assignment(-(glob[gi[:, None], ti[None, :]] * S))
        for k, al in enumerate(ALFA):
            ok = S[a, b] >= al - EPS
            aa, bb = a[ok], b[ok]
            TP[k] += len(aa); FN[k] += len(gi) - len(aa); FP[k] += len(ti) - len(aa)
            if len(aa):
                loc[k] += S[aa, bb].sum()
                esl[k][gi[aa], ti[bb]] += 1
    assa = np.zeros(A)
    for k in range(A):
        ass = esl[k] / np.maximum(1, gs + zs - esl[k])
        assa[k] = (esl[k] * ass).sum() / max(1.0, TP[k])
    loca = np.maximum(1e-10, loc) / np.maximum(1e-10, TP)
    return hota_son(dict(TP=TP, FN=FN, FP=FP, AssA=assa, LocA=loca))


def hota_son(r):
    r["DetA"] = r["TP"] / np.maximum(1, r["TP"] + r["FN"] + r["FP"])
    r["HOTAa"] = np.sqrt(r["DetA"] * r["AssA"])
    r["HOTA"] = r["HOTAa"].mean()
    return r


def degerlendir(gt, iz):
    v = hazirla(gt, iz)
    return dict(c=clear(v), i=kimlik(v), h=hota(v), v=v)


def birlestir(liste):
    """Dizileri birleştir: sayaçlar toplanır; AssA ve LocA TP ile ağırlıklanır (TrackEval kuralı)."""
    c = {k: sum(x["c"][k] for x in liste) for k in ("TP", "FP", "FN", "IDSW", "motp", "Frag")}
    c = clear_son(c)
    i = kimlik_son({k: sum(x["i"][k] for x in liste) for k in ("IDTP", "IDFP", "IDFN")})
    TP = sum(x["h"]["TP"] for x in liste)
    h = dict(TP=TP, FN=sum(x["h"]["FN"] for x in liste), FP=sum(x["h"]["FP"] for x in liste))
    for k in ("AssA", "LocA"):
        h[k] = sum(x["h"][k] * x["h"]["TP"] for x in liste) / np.maximum(1, TP)
    return dict(c=c, i=i, h=hota_son(h))


def satir(ad, r):
    return "%-22s MOTA %7.3f  IDF1 %7.3f  HOTA %7.3f  DetA %7.3f  AssA %7.3f  LocA %7.3f  IDSW %5d  FP %6d  FN %6d" % (
        ad, 100 * r["c"]["MOTA"], 100 * r["i"]["IDF1"], 100 * r["h"]["HOTA"], 100 * r["h"]["DetA"].mean(),
        100 * r["h"]["AssA"].mean(), 100 * r["h"]["LocA"].mean(), r["c"]["IDSW"], r["c"]["FP"], r["c"]["FN"])


# --------------------------------------------------------------------------
baslik("1. Çekirdek denetimi")
rng = np.random.default_rng(0)
maks_fark = 0.0
for _ in range(400):
    n, m = rng.integers(1, 12, 2)
    C = rng.random((n, m))
    es = macar_n3(C)[0]
    ra, ca = linear_sum_assignment(C)
    maliyet_n3 = sum(C[i, es[i]] for i in range(n) if es[i] >= 0)
    maks_fark = max(maks_fark, abs(maliyet_n3 - C[ra, ca].sum()), abs(int((es >= 0).sum()) - min(n, m)))
print("macar_n3 (Ders 0018) ve scipy: 400 rastgele dikdörtgen matris; en büyük maliyet farkı = %.2e" % maks_fark)
x0 = np.r_[kutu_to_z(np.array([100.0, 200, 140, 300])), 0, 0, 0]
print("Ders 0028'den: kutu_to_z((100,200,140,300)) =", x0[:4], "; x_to_kutu geri =", x_to_kutu(x0))
a_ = rng.random((5, 4)) * 100; a_[:, 2:] += a_[:, :2] + 5
b_ = rng.random((7, 4)) * 100; b_[:, 2:] += b_[:, :2] + 5
dolu = np.array([[max(0, min(p[2], q[2]) - max(p[0], q[0])) * max(0, min(p[3], q[3]) - max(p[1], q[1])) /
                  ((p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) -
                   max(0, min(p[2], q[2]) - max(p[0], q[0])) * max(0, min(p[3], q[3]) - max(p[1], q[1])))
                  for q in b_] for p in a_])
print("iou_matris ve çift döngü: en büyük fark = %.2e" % abs(iou_matris(a_, b_) - dolu).max())

# --------------------------------------------------------------------------
baslik("2. Elle örnek: bir karede ilişkilendirme")
T1 = np.array([100.0, 100, 140, 200]); T2 = np.array([200.0, 100, 240, 200])
D = np.array([[104.0, 102, 144, 202], [210.0, 100, 250, 200], [400.0, 300, 430, 360]])
iou = iou_matris(np.array([T1, T2]), D)
print("tahmin kutuları: T1 =", T1, " T2 =", T2)
print("tespitler: D1 =", D[0], " D2 =", D[1], " D3 =", D[2])
print("T1-D1: kesişim = %.0f ; birleşim = %.0f ; IoU = %.6f" % (36 * 98, 4000 + 4000 - 36 * 98, iou[0, 0]))
print("T2-D2: kesişim = %.0f ; birleşim = %.0f ; IoU = %.6f" % (30 * 100, 4000 + 4000 - 3000, iou[1, 1]))
print("IoU matrisi (satır iz, sütun tespit):")
print(iou)
print("maliyet 1-IoU:")
print(1 - iou)
es, u, vv, islem = macar_n3(1 - iou)
print("Macar eşlemesi (iz -> tespit):", es, "; toplam maliyet = %.6f" % sum((1 - iou)[i, es[i]] for i in range(2)))
cift, bos_i, bos_t = iliskilendir(np.array([T1, T2]), D, 0.3)
print("eşik 0,3: eşleşen (iz, tespit) =", cift, "; eşleşmeyen iz =", bos_i, "; eşleşmeyen tespit =", bos_t,
      "-> D3 için yeni iz")
D2 = D.copy(); D2[1] = [222.0, 100, 262, 200]
iou2 = iou_matris(np.array([T1, T2]), D2)
cift2, bos_i2, bos_t2 = iliskilendir(np.array([T1, T2]), D2, 0.3)
print("D2 22 piksel kayarsa: IoU(T2,D2) = %.6f (= 18*100/(8000-1800) = %.6f) ; eşik 0,3 -> eşleşen = %s ; eşleşmeyen iz = %s"
      % (iou2[1, 1], 1800 / 6200, cift2, bos_i2))
Mz = np.array([[0.95, 0.31], [0.31, 0.20]])
es_a = macar_n3(1 - Mz)[0]
es_y = macar_n3(np.where(Mz < 0.3, 10.0, 1 - Mz))[0]
print("IoU = [[0,95; 0,31]; [0,31; 0,20]], eşik 0,3. Önce eşle sonra at: eşleşme %s, geçerli %d ; önce yasakla sonra eşle: eşleşme %s, geçerli %d" % (
    es_a, sum(Mz[i, es_a[i]] >= 0.3 for i in range(2)), es_y, sum(Mz[i, es_y[i]] >= 0.3 for i in range(2))))
# Kalman tek adım: iz 7B durum, kutu tespitle güncellenir
iz = Iz(T1, 1)
kt = iz.tahmin_et()
print("yeni iz, ilk tahmin kutusu (hız 0):", kt)
iz.guncelle(D[0])
print("D1 ile güncelleme sonrası durum x =", iz.x, "; sonraki tahmin:", iz.tahmin_et())

# --------------------------------------------------------------------------
baslik("3. Örtülme oyuncağı: max_age, min_hits, kimlik değişimi")
TT = 40
rg = np.random.default_rng(7)
gt_oy = []
for t in range(TT):
    a_x = 20 + 8 * t; b_x = 600 - 5 * t
    gt_oy.append((np.array([1, 2]), np.array([[a_x, 100, a_x + 40, 200.0], [b_x, 150, b_x + 50, 270.0]]),
                  np.array([1, 1]), np.array([1, 1])))
tes_oy = []
for t in range(TT):
    k = gt_oy[t][1] + rg.normal(0, 1.0, (2, 4))
    tes_oy.append(k[1:] if 20 <= t < 25 else k)       # A kare 20-24'te örtülü (tespit yok)
print("A: 8 piksel/kare sağa; B: 5 piksel/kare sola; A, 0 tabanlı kare 20-24'te (5 kare) örtülü; tespit gürültüsü 1 piksel")
oy_sonuc = {}
for ad, ma, mh in [("max_age=1,min_hits=3", 1, 3), ("max_age=4,min_hits=3", 4, 3), ("max_age=5,min_hits=3", 5, 3),
                   ("max_age=5,min_hits=1", 5, 1)]:
    s = Sort(ma, mh, 0.3)
    cik = [s.adim(k) for k in tes_oy]
    iz_oy = [(c[:, 4].astype(int), c[:, :4]) for c in cik]
    r = degerlendir(gt_oy, iz_oy)
    oy_sonuc[ad] = r
    kim = " ".join("k%d:%s" % (t, [int(q) for q in sorted(set(c[:, 4]))]) for t, c in enumerate(cik) if t in (19, 20, 25, 26, 27, 28))
    print("%-22s TP %3d FP %2d FN %2d IDSW %d Frag %d | MOTA %.4f IDF1 %.4f HOTA %.4f | iz kimlikleri %s" % (
        ad, r["c"]["TP"], r["c"]["FP"], r["c"]["FN"], r["c"]["IDSW"], r["c"]["Frag"], r["c"]["MOTA"], r["i"]["IDF1"],
        r["h"]["HOTA"], kim))

# --------------------------------------------------------------------------
baslik("4. Aynı izde üç metrik: A, B, C ve alfa")
TN = 20


def tek_nesne(kimlikler, kutular=None, yok=(), w=9):
    """Tek GT nesnesi (kimlik 1), 20 kare, kutu w x w; iz kutuları verilen kimliklerle."""
    gt_ = []; iz_ = []
    for t in range(TN):
        kb = np.array([[10.0 + t, 10.0, 10.0 + w + t, 10.0 + w]])
        gt_.append((np.array([1]), kb, np.array([1]), np.array([1])))
        if t in yok:
            iz_.append((np.zeros(0, int), np.zeros((0, 4))))
        else:
            k2 = kb.copy() if kutular is None else kb + kutular
            iz_.append((np.array([kimlikler[t]]), k2))
    return gt_, iz_


gA, iA = tek_nesne([1] * 10 + [2] * 10)
gB, iB = tek_nesne([1] * 18 + [2] * 2)
gC, iC = tek_nesne([1] * 20, yok=range(10, 20))
gD, iD = tek_nesne([1] * 18 + [2] * 2, kutular=np.array([[1.0, 0, 1, 0]]))   # B ile aynı kimlikler, her kutu 1 piksel kaymış
print("GT: tek nesne, 20 kare, kutu 9x9, sürekli; iz A: kimlik 1 (10 kare) sonra 2 (10 kare); B: 1 (18) sonra 2 (2); "
      "C: yalnız ilk 10 karede, kimlik 1; D = B + kutular 1 piksel kayık (IoU = 8/10)")
uc = {}
for ad, g_, i_ in [("A", gA, iA), ("B", gB, iB), ("C", gC, iC), ("D", gD, iD)]:
    r = degerlendir(g_, i_)
    uc[ad] = r
    print("%s: TP %2d FP %2d FN %2d IDSW %d | MOTA %.4f | IDTP %2d IDFP %2d IDFN %2d IDF1 %.4f | DetA(0.5) %.4f AssA(0.5) %.4f HOTA(0.5) %.4f | "
          "LocA %.4f HOTA %.4f" % (ad, r["c"]["TP"], r["c"]["FP"], r["c"]["FN"], r["c"]["IDSW"], r["c"]["MOTA"],
                                    r["i"]["IDTP"], r["i"]["IDFP"], r["i"]["IDFN"], r["i"]["IDF1"],
                                    r["h"]["DetA"][9], r["h"]["AssA"][9], r["h"]["HOTAa"][9], r["h"]["LocA"][0], r["h"]["HOTA"]))
rD = uc["D"]["h"]
print("D: HOTA_alfa (alfa 0,05 ... 0,95):", np.round(rD["HOTAa"], 4))
print("D: HOTA_alfa > 0 olan alfa sayısı = %d ; HOTA = (16/19) x HOTA_alfa(0.8) = %.4f x %.4f = %.4f" % (
    int((rD["HOTAa"] > 0).sum()), 16 / 19, rD["HOTAa"][0], 16 / 19 * rD["HOTAa"][0]))
print("B için elle: AssA = (18 x 18/20 + 2 x 2/20)/20 = %.4f ; HOTA = sqrt(1 x AssA) = %.4f" % (
    (18 * 18 / 20 + 2 * 2 / 20) / 20, np.sqrt((18 * 18 / 20 + 2 * 2 / 20) / 20)))

# --------------------------------------------------------------------------
baslik("5. MOT17 FRCNN: SORT, kendi metriklerimiz ve TrackEval")
SEQ = ["MOT17-02-FRCNN", "MOT17-04-FRCNN", "MOT17-05-FRCNN", "MOT17-09-FRCNN"]
DET_ESIK = 0.5
GT = {s: oku_gt(s) for s in SEQ}
for s in SEQ:
    g = GT[s]
    ped = sum(int(((x[2] == 1) & (x[3] != 0)).sum()) for x in g)
    dis = sum(int((np.isin(x[2], DISTRAKTOR)).sum()) for x in g)
    print("%s: %d kare, GT yaya kutusu %d, distraktör kutusu %d" % (s, len(g), ped, dis))


def sort_dizi(seq, ma=1, mh=3, esik=0.3, det=None):
    t0 = time.time()
    tes = oku_tespit(det or seq, DET_ESIK)
    s = Sort(ma, mh, esik)
    cik = [s.adim(k) for k in tes]
    return cik, time.time() - t0, sum(len(k) for k in tes)


def calistir(ad, seqler, ma, mh, esik=0.3, dets=None, yaz=True):
    sonuc = {}; sure = 0.0; kare = 0
    kd = CALISMA / "izciler" / ad / "data"
    kd.mkdir(parents=True, exist_ok=True)
    for s in seqler:
        cik, dt, nt = sort_dizi(s, ma, mh, esik, None if dets is None else s.replace("FRCNN", dets))
        yaz_iz(kd / (s + ".txt"), cik)
        iz = oku_iz(kd / (s + ".txt"), len(GT[s]))
        sonuc[s] = degerlendir(GT[s], iz)
        sure += dt; kare += len(GT[s])
    return sonuc, sure, kare


ana, sure, kare = calistir("sort_ana", SEQ, 1, 3)
for s in SEQ:
    print(satir(s[5:], ana[s]))
tum = birlestir([ana[s] for s in SEQ])
print(satir("BİRLEŞİK", tum))
print("SORT + okuma + metrik süresi: %.1f s, %d kare (SORT tek başına yaklaşık %.0f kare/s)" % (sure, kare, kare / sure))
# Dedektör tavanı: kimlikler yok sayılır (MODA = (TP - FP) / GT); kalan FN, dedektörün kaçırdığıdır
tav = []
for s in SEQ:
    tes = oku_tespit(s, DET_ESIK); sayac = 0; iz_ = []
    for k in tes:
        iz_.append((np.arange(sayac, sayac + len(k)), k)); sayac += len(k)
    tav.append(degerlendir(GT[s], iz_))
tv = birlestir(tav)
print("dedektör tavanı (tespit puanı >= %.1f, kimlikler yok sayılır): TP %d FP %d FN %d ; MODA %.3f ; SORT'un FN fazlası = %d" % (
    DET_ESIK, tv["c"]["TP"], tv["c"]["FP"], tv["c"]["FN"], 100 * (tv["c"]["TP"] - tv["c"]["FP"]) / (tv["c"]["TP"] + tv["c"]["FN"]),
    tum["c"]["FN"] - tv["c"]["FN"]))
ilk = (CALISMA / "izciler" / "sort_ana" / "data" / "MOT17-09-FRCNN.txt").read_text().splitlines()[:3]
print("izci dosyası (MOT17-09-FRCNN.txt) ilk 3 satır:")
for s_ in ilk:
    print("  " + s_)

# TrackEval (Luiten ve ark.), yalnız karşılaştırma için
for ad_ in ("int", "float", "bool", "object"):          # TrackEval eski NumPy takma adlarını kullanır
    if not hasattr(np, ad_):
        setattr(np, ad_, getattr(builtins, ad_))
sys.path.insert(0, str(KOK / "veri" / "TrackEval"))
import trackeval  # noqa: E402


def trackeval_calistir(ad, seqler):
    smap = CALISMA / ("seqmap_%s.txt" % ad)
    smap.write_text("name\n" + "\n".join(seqler) + "\n")
    ec = trackeval.Evaluator.get_default_eval_config()
    ec.update(USE_PARALLEL=False, PRINT_RESULTS=False, PRINT_CONFIG=False, TIME_PROGRESS=False,
              OUTPUT_SUMMARY=False, OUTPUT_DETAILED=False, PLOT_CURVES=False)
    dc = trackeval.datasets.MotChallenge2DBox.get_default_dataset_config()
    dc.update(GT_FOLDER=str(VERI), TRACKERS_FOLDER=str(CALISMA / "izciler"), OUTPUT_FOLDER=str(CALISMA / "cikis"),
              TRACKERS_TO_EVAL=[ad], CLASSES_TO_EVAL=["pedestrian"], BENCHMARK="MOT17", SPLIT_TO_EVAL="train",
              INPUT_AS_ZIP=False, PRINT_CONFIG=False, DO_PREPROC=True, TRACKER_SUB_FOLDER="data",
              OUTPUT_SUB_FOLDER="", SKIP_SPLIT_FOL=True, SEQMAP_FILE=str(smap))
    ev = trackeval.Evaluator(ec)
    with contextlib.redirect_stdout(io.StringIO()):     # TrackEval'in ayar dökümü çıktıyı kirletmesin
      res, _ = ev.evaluate([trackeval.datasets.MotChallenge2DBox(dc)],
                         [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR(), trackeval.metrics.Identity()])
    return res["MotChallenge2DBox"][ad]


t0 = time.time()
te = trackeval_calistir("sort_ana", SEQ)
print("TrackEval süresi: %.1f s" % (time.time() - t0))
print("%-22s %-8s %12s %12s %12s" % ("dizi", "alan", "bizim", "TrackEval", "fark"))
enb = 0.0
for s in SEQ + ["BİRLEŞİK"]:
    t = te["COMBINED_SEQ" if s == "BİRLEŞİK" else s]["pedestrian"]
    b = tum if s == "BİRLEŞİK" else ana[s]
    cifter = [("MOTA", b["c"]["MOTA"], t["CLEAR"]["MOTA"]), ("IDF1", b["i"]["IDF1"], t["Identity"]["IDF1"]),
              ("HOTA", b["h"]["HOTA"], np.mean(t["HOTA"]["HOTA"])), ("DetA", b["h"]["DetA"].mean(), np.mean(t["HOTA"]["DetA"])),
              ("AssA", b["h"]["AssA"].mean(), np.mean(t["HOTA"]["AssA"])), ("LocA", b["h"]["LocA"].mean(), np.mean(t["HOTA"]["LocA"])),
              ("IDSW", b["c"]["IDSW"], t["CLEAR"]["IDSW"]), ("FP", b["c"]["FP"], t["CLEAR"]["CLR_FP"]),
              ("FN", b["c"]["FN"], t["CLEAR"]["CLR_FN"]), ("IDTP", b["i"]["IDTP"], t["Identity"]["IDTP"])]
    for ad, x, y in cifter:
        enb = max(enb, abs(x - y))
        if s in ("MOT17-05-FRCNN", "BİRLEŞİK"):
            print("%-22s %-8s %12.6f %12.6f %12.2e" % (s[5:] if s != "BİRLEŞİK" else s, ad, 100 * x if ad in ("MOTA", "IDF1", "HOTA", "DetA", "AssA", "LocA") else x,
                                                      100 * y if ad in ("MOTA", "IDF1", "HOTA", "DetA", "AssA", "LocA") else y, abs(x - y)))
print("5 dizi/alan karşılaştırmasında en büyük mutlak fark (oran birimi) = %.2e" % enb)

# --------------------------------------------------------------------------
baslik("6. max_age ve min_hits taraması (4 dizi birleşik)")
tarama = []
for ma, mh in [(1, 3), (1, 1), (3, 3), (5, 3), (10, 3), (30, 3)]:
    r, sr, _ = calistir("tarama_%d_%d" % (ma, mh), SEQ, ma, mh)
    b = birlestir([r[s] for s in SEQ])
    tarama.append(((ma, mh), b))
    print(satir("max_age=%d min_hits=%d" % (ma, mh), b), " Frag %d" % b["c"]["Frag"])

# --------------------------------------------------------------------------
baslik("7. Tespit kalitesi: DPM, FRCNN, SDP (aynı SORT, aynı 0,5 eşik; 02, 05, 09)")
S3 = ["MOT17-02-FRCNN", "MOT17-05-FRCNN", "MOT17-09-FRCNN"]
detsonuc = {}
for dt_ in ("DPM", "FRCNN", "SDP"):
    r, _, _ = calistir("det_" + dt_, S3, 1, 3, dets=dt_)
    b = birlestir([r[s] for s in S3])
    detsonuc[dt_] = b
    print(satir(dt_, b))

# --------------------------------------------------------------------------
baslik("8. Metrik duyarlılığı: 05 dizisinin GT'sini iz olarak bozmak")
s05 = "MOT17-05-FRCNN"
gtl = GT[s05]
temiz = [(g[0][(g[2] == 1) & (g[3] != 0)], g[1][(g[2] == 1) & (g[3] != 0)]) for g in gtl]
n_kutu = sum(len(x[0]) for x in temiz)
rs = np.random.default_rng(2026)
kim_max = max(int(x[0].max()) for x in temiz if len(x[0]))


def boz_fn(p):
    out = []
    for i, k in temiz:
        m = rs.random(len(i)) >= p
        out.append((i[m], k[m]))
    return out


def boz_fp(p):
    out = []; sayac = [kim_max + 1]
    for i, k in temiz:
        m = rs.random(len(i)) < p
        ek = k[m] + np.c_[1.5 * (k[m][:, 2] - k[m][:, 0]), np.zeros(m.sum()), 1.5 * (k[m][:, 2] - k[m][:, 0]), np.zeros(m.sum())]
        ek_id = np.arange(sayac[0], sayac[0] + m.sum()); sayac[0] += int(m.sum())
        out.append((np.r_[i, ek_id], np.vstack([k, ek])))
    return out


def boz_kimlik(p):
    """Her GT izi p olasılıkla rastgele bir kareden sonra yeni kimliğe geçer."""
    kes = {}
    for t, (i, k) in enumerate(temiz):
        for u in i:
            kes.setdefault(int(u), []).append(t)
    yeni_id = {}; sayac = kim_max + 1
    for u, kareler in sorted(kes.items()):
        if len(kareler) >= 4 and rs.random() < p:
            yeni_id[u] = (kareler[rs.integers(1, len(kareler) - 1)], sayac); sayac += 1
    out = []
    for t, (i, k) in enumerate(temiz):
        i2 = np.array([yeni_id[int(u)][1] if int(u) in yeni_id and t >= yeni_id[int(u)][0] else u for u in i], int)
        out.append((i2, k))
    return out, len(yeni_id)


def boz_konum(oran):
    out = []
    for i, k in temiz:
        w = (k[:, 2] - k[:, 0])[:, None]; h = (k[:, 3] - k[:, 1])[:, None]
        g = rs.normal(0, oran, k.shape) * np.hstack([w, h, w, h])
        out.append((i, k + g))
    return out


duyar = []
ds = [("temiz (GT = iz)", temiz), ("FN: %10 kutu silindi", boz_fn(0.10)), ("FP: %10 sahte kutu", boz_fp(0.10)),
      ]
b30, n30 = boz_kimlik(0.3); b100, n100 = boz_kimlik(1.0)
ds += [("kimlik: %30 iz değişti", b30), ("kimlik: %100 iz değişti", b100), ("konum: sigma = %5 boyut", boz_konum(0.05)),
       ("konum: sigma = %10 boyut", boz_konum(0.10))]
print("GT yaya kutusu = %d ; kimlik değişimi eklenen iz sayısı: %%30 -> %d ; %%100 -> %d" % (n_kutu, n30, n100))
for ad, iz_ in ds:
    r = degerlendir(gtl, iz_)
    duyar.append((ad, r))
    print(satir(ad, r))

# --------------------------------------------------------------------------
baslik("9. HOTA'nın alfa eğrisi (SORT, 05 dizisi)")
h05 = ana[s05]["h"]
print("alfa    :", " ".join("%5.2f" % a for a in ALFA[::2]))
print("HOTA_a  :", " ".join("%5.3f" % x for x in h05["HOTAa"][::2]))
print("DetA_a  :", " ".join("%5.3f" % x for x in h05["DetA"][::2]))
print("AssA_a  :", " ".join("%5.3f" % x for x in h05["AssA"][::2]))
print("LocA_a  :", " ".join("%5.3f" % x for x in h05["LocA"][::2]))
print("HOTA = ortalama(HOTA_a) = %.4f ; DetA ortalaması %.4f x AssA ortalaması %.4f -> kök = %.4f (HOTA'ya eşit değil: kök ortalamadan önce alınır)" % (
    h05["HOTA"], h05["DetA"].mean(), h05["AssA"].mean(), np.sqrt(h05["DetA"].mean() * h05["AssA"].mean())))

# --------------------------------------------------------------------------
baslik("10. Alıştırma ve sınav denetimi")
Tz = np.array([[0.0, 0, 10, 10], [10.0, 0, 20, 10]]); Dz = np.array([[2.0, 0, 12, 10], [11.0, 0, 21, 10]])
iz_ = iou_matris(Tz, Dz)
print("Alıştırma 1: IoU =", iz_.ravel(), "; maliyet =", (1 - iz_).ravel(), "; eşleşme =", macar_n3(1 - iz_)[0],
      "; toplam maliyet = %.4f (öteki eşleşme %.4f)" % ((1 - iz_)[0, 0] + (1 - iz_)[1, 1], (1 - iz_)[0, 1] + (1 - iz_)[1, 0]))
gE, iE = tek_nesne([1] * 10 + [0] * 5 + [2] * 5, yok=range(10, 15))
rE = degerlendir(gE, iE)
print("Alıştırma 2 (E: kimlik 1 kare 0-9, kayıp 10-14, kimlik 2 kare 15-19): TP %d FN %d FP %d IDSW %d MOTA %.4f | IDTP %d IDFP %d IDFN %d IDF1 %.4f | "
      "DetA %.4f AssA %.4f HOTA %.4f" % (rE["c"]["TP"], rE["c"]["FN"], rE["c"]["FP"], rE["c"]["IDSW"], rE["c"]["MOTA"], rE["i"]["IDTP"],
                                       rE["i"]["IDFP"], rE["i"]["IDFN"], rE["i"]["IDF1"], rE["h"]["DetA"][9], rE["h"]["AssA"][9], rE["h"]["HOTAa"][9]))
g9, i9 = tek_nesne([1] * 18 + [2] * 2, kutular=np.array([[1.0, 0, 1, 0]]), w=19)
r9 = degerlendir(g9, i9)
print("Alıştırma 3 (IoU = 0,9): HOTA_alfa(0,5) = %.4f ; HOTA = %.4f ; 18/19 x %.4f = %.4f" % (
    r9["h"]["HOTAa"][9], r9["h"]["HOTA"], r9["h"]["HOTAa"][9], 18 / 19 * r9["h"]["HOTAa"][9]))
g7, i7 = tek_nesne([1] * 18 + [2] * 2, kutular=np.array([[3.0, 0, 3, 0]]), w=17)
r7 = degerlendir(g7, i7)
print("Sınav 5 (IoU = 0,7): HOTA_alfa(0,5) = %.4f ; HOTA = %.4f ; 14/19 x %.4f = %.4f" % (
    r7["h"]["HOTAa"][9], r7["h"]["HOTA"], r7["h"]["HOTAa"][9], 14 / 19 * r7["h"]["HOTAa"][9]))
g3, i3 = tek_nesne([1] * 12 + [2] * 8)
r3 = degerlendir(g3, i3)
print("Sınav 3 (kimlik 1 kare 0-11, kimlik 2 kare 12-19): MOTA %.4f IDF1 %.4f HOTA %.4f" % (r3["c"]["MOTA"], r3["i"]["IDF1"], r3["h"]["HOTA"]))

# --------------------------------------------------------------------------
# Şekiller
# --------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ad_ = ["%d/%d" % k for k, _ in tarama]
x_ = np.arange(len(tarama)); w_ = 0.27
for j, (nm, f) in enumerate([("MOTA", lambda b: b["c"]["MOTA"]), ("IDF1", lambda b: b["i"]["IDF1"]), ("HOTA", lambda b: b["h"]["HOTA"])]):
    ax[0].bar(x_ + (j - 1) * w_, [100 * f(b) for _, b in tarama], w_, label=nm)
ax[0].set_xticks(x_); ax[0].set_xticklabels(ad_); ax[0].set_xlabel("max_age / min_hits"); ax[0].set_ylabel("puan (%)")
ax[0].set_ylim(30, 80); ax[0].legend(); ax[0].set_title("SORT parametreleri ve metrikler")
ax[1].plot(x_, [b["c"]["IDSW"] for _, b in tarama], "o-", label="IDSW")
ax[1].plot(x_, [b["c"]["Frag"] for _, b in tarama], "s-", label="Frag")
ax[1].set_xticks(x_); ax[1].set_xticklabels(ad_); ax[1].set_xlabel("max_age / min_hits"); ax[1].legend(); ax[1].set_title("kimlik değişimi ve parçalanma")
fig.tight_layout(); fig.savefig(CIKTI / "0029_sort_parametre.png", dpi=110); plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 3.9))
etk = [a for a, _ in duyar]; x_ = np.arange(len(duyar)); w_ = 0.27
for j, (nm, f) in enumerate([("MOTA", lambda b: b["c"]["MOTA"]), ("IDF1", lambda b: b["i"]["IDF1"]), ("HOTA", lambda b: b["h"]["HOTA"])]):
    ax.bar(x_ + (j - 1) * w_, [100 * f(r) for _, r in duyar], w_, label=nm)
ax.set_xticks(x_); ax.set_xticklabels([e.replace(": ", ":\n") for e in etk], fontsize=7.5)
ax.set_ylabel("puan (%)"); ax.set_ylim(0, 118); ax.legend(ncol=3, loc="upper center"); ax.set_title("Kontrollü bozma: üç metrik farklı tepki verir")
fig.tight_layout(); fig.savefig(CIKTI / "0029_metrik_duyarlilik.png", dpi=110); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.5, 3.8))
ax.plot(ALFA, h05["HOTAa"], "o-", label="HOTA$_\\alpha$"); ax.plot(ALFA, h05["DetA"], "s--", label="DetA$_\\alpha$")
ax.plot(ALFA, h05["AssA"], "^--", label="AssA$_\\alpha$"); ax.plot(ALFA, h05["LocA"], ":", color="gray", label="LocA$_\\alpha$")
ax.set_xlabel("$\\alpha$ (IoU eşiği)"); ax.set_ylabel("skor"); ax.set_ylim(0, 1.02); ax.legend(); ax.set_title("SORT, MOT17-05-FRCNN")
fig.tight_layout(); fig.savefig(CIKTI / "0029_hota_alfa.png", dpi=110); plt.close(fig)
print()
print("PNG: 0029_sort_parametre.png, 0029_metrik_duyarlilik.png, 0029_hota_alfa.png")
