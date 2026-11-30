"""Ders 0020 — Değişken eliminasyonu ve inanç yayılımı (degisken_eliminasyonu).

Bölümler:
  1. Alarm ağı (Ders 0019'daki ağın aynısı) ve numaralandırma: birleşik dağılım, sorgular,
     kaba kuvvetin terim sayısı
  2. Değişken eliminasyonu, elle örnek: P(B | J = 1, M = 1), sıra (E, A); her ara faktör;
     bütün koşullu marjinallerin numaralandırmayla farkı
  3. Eliminasyon sırası: alarm ağında iki sıra; 4 x 4 ızgarada satır sırası, en az komşu,
     en az dolgu ve 1000 rastgele sıra; ara faktör boyutları, indirgenmiş genişlik; sonuç farkı
  4. Faktör grafiğinde toplam-çarpım (PRML 8.66, 8.69): mesaj sayısı 2 x kenar; marjinaller ve
     Z = P(kanıt) numaralandırmayla
  5. En büyük-çarpım: VE ile MAP ve geri izleme; PRML Tablo 8.1 (tek tek en olası != birlikte en olası)
  6. Gizli Markov modeli: ileri algoritma (PRML 13.36) ve Viterbi (13.68-13.71); numaralandırma ve
     genel VE ile karşılaştırma
  7. Döngülü inanç yayılımı: 3 x 3 ızgarada kesin marjinallerle hata; ağaçta (alarm) kesinlik
Yalnız CPU, tohum sabit. Grafikler PNG (kod/cikti/0020_*.png).
"""
import itertools
import time
from functools import reduce
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=6, suppress=True)
BASLA = time.perf_counter()


# ---------------------------------------------------------------- faktör sınıfı
class Faktor:
    """Ayrık faktör: kapsam (değişken adları) ve her eksende bir değişken olan NumPy dizisi."""

    def __init__(self, kapsam, degerler):
        self.d = tuple(kapsam)
        self.v = np.asarray(degerler, dtype=float)
        assert self.v.ndim == len(self.d), (self.d, self.v.shape)

    def _hizala(self, hedef):
        """Diziyi hedef kapsamın eksen sırasına getir; olmayan değişkene 1 boyutlu eksen koy."""
        var_olan = [x for x in hedef if x in self.d]
        v = np.transpose(self.v, [self.d.index(x) for x in var_olan])
        sekil = [self.v.shape[self.d.index(x)] if x in self.d else 1 for x in hedef]
        return v.reshape(sekil)

    def __mul__(self, diger):
        """Faktör çarpımı: kapsam birleşimi; ortak değişkende değerler aynı indisle eşlenir."""
        hedef = self.d + tuple(x for x in diger.d if x not in self.d)
        return Faktor(hedef, self._hizala(hedef) * diger._hizala(hedef))

    def topla(self, x):
        """Marjinalleştirme: x üzerinden toplam; x kapsamdan düşer."""
        e = self.d.index(x)
        return Faktor(self.d[:e] + self.d[e + 1:], self.v.sum(axis=e))

    def enbuyuk(self, x):
        """En büyük-marjinalleştirme: x üzerinden max; x kapsamdan düşer."""
        e = self.d.index(x)
        return Faktor(self.d[:e] + self.d[e + 1:], self.v.max(axis=e))

    def indirge(self, x, deger):
        """Kanıtla indirgeme: x = deger dilimini al; x kapsamdan düşer."""
        if x not in self.d:
            return self
        e = self.d.index(x)
        return Faktor(self.d[:e] + self.d[e + 1:], np.take(self.v, deger, axis=e))

    def __repr__(self):
        return f"Faktor{self.d} {self.v.ravel()}"


def carp(faktorler):
    """Faktör listesinin çarpımı; boş liste için skaler 1."""
    return reduce(lambda a, b: a * b, faktorler, Faktor((), 1.0))


def kpt(cocuk, ebeveynler, p1):
    """İkili değişken için KPT faktörü. p1[ebeveyn değerleri] = P(cocuk = 1 | ebeveynler).
    Eksen sırası: (cocuk, ebeveynler...); değer 0 = yanlış, 1 = doğru."""
    p1 = np.asarray(p1, dtype=float)
    return Faktor((cocuk,) + tuple(ebeveynler), np.stack([1 - p1, p1]))


def degisken_eliminasyonu(faktorler, sira, kanit=None, islem="toplam", kayit=False):
    """Değişken eliminasyonu. Önce kanıtla indirge; sonra sıradaki her x için:
    x'i içeren faktörleri çarp (psi), x'i topla ya da max al (tau), listeye geri koy.
    Döndürür: kalan faktörlerin çarpımı, adım kaydı [(x, psi kapsamı, |psi|, tau kapsamı, |tau|)],
    ve max için geri izlemede kullanılacak psi'ler."""
    kanit = kanit or {}
    liste = []
    for f in faktorler:
        for x, deger in kanit.items():
            f = f.indirge(x, deger)
        liste.append(f)
    adimlar, psiler = [], []
    for x in sira:
        ilgili = [f for f in liste if x in f.d]
        liste = [f for f in liste if x not in f.d]
        psi = carp(ilgili)
        tau = psi.topla(x) if islem == "toplam" else psi.enbuyuk(x)
        adimlar.append((x, psi.d, psi.v.size, tau.d, tau.v.size))
        psiler.append((x, psi))
        if kayit:
            print(f"  {x} elendi: psi{psi.d} = {psi.v.ravel()}  ->  tau{tau.d} = {tau.v.ravel()}")
        liste.append(tau)
    return carp(liste), adimlar, psiler


def geri_izle(psiler, kanit=None):
    """Max-çarpım VE'den sonra geri izleme (PRML 8.101-8.102'nin genel hâli): sırayı tersten dolaş;
    her psi'yi daha önce atanmış değişkenlerle indirge ve kalan tek eksende argmax al."""
    atama = dict(kanit or {})
    for x, psi in reversed(psiler):
        f = psi
        for y in psi.d:
            if y != x:
                f = f.indirge(y, atama[y])
        atama[x] = int(np.argmax(f.v))
    return atama


# ================================================================= 1. Alarm ağı ve numaralandırma
print("=== 1. Alarm ağı (Ders 0019'daki ağın aynısı) ve numaralandırma ===")
# B: hırsız, E: deprem, A: alarm, J: John arar, M: Mary arar. B -> A <- E, A -> J, A -> M.
pB = kpt("B", (), 0.001)
pE = kpt("E", (), 0.002)
pA = kpt("A", ("B", "E"), [[0.001, 0.29], [0.94, 0.95]])   # p1[b, e]
pJ = kpt("J", ("A",), [0.05, 0.90])
pM = kpt("M", ("A",), [0.01, 0.70])
ALARM = [pB, pE, pA, pJ, pM]
DEG = ["B", "E", "A", "J", "M"]


def birlesik(atama):
    """Bayes ağı çarpanlara ayırma (PRML 8.5): her düğümün KPT girdisinin çarpımı."""
    p = 1.0
    for f in ALARM:
        p *= f.v[tuple(atama[x] for x in f.d)]
    return p


def numaralandir(sorgu, kanit):
    """Kaba kuvvet: bütün 2^5 atamayı dolaş, kanıtla uyuşanları topla; P(sorgu | kanıt)."""
    pay = np.zeros(2)
    for degerler in itertools.product([0, 1], repeat=len(DEG)):
        atama = dict(zip(DEG, degerler))
        if all(atama[x] == v for x, v in kanit.items()):
            pay[atama[sorgu]] += birlesik(atama)
    return pay / pay.sum(), pay.sum()


toplam = sum(birlesik(dict(zip(DEG, d))) for d in itertools.product([0, 1], repeat=5))
print(f"birleşik dağılımın toplamı (32 atama): {toplam:.15f}")
kanit = {"J": 1, "M": 1}
post_B, p_kanit = numaralandir("B", kanit)
print(f"numaralandırma: P(J=1, M=1) = {p_kanit:.10f}   P(B=1 | J=1, M=1) = {post_B[1]:.6f}")
print(f"numaralandırma: P(J=1) = {numaralandir('J', {})[0][1]:.6f}   "
      f"P(A=1 | J=1, M=1) = {numaralandir('A', kanit)[0][1]:.6f}")
print("kaba kuvvet terim sayısı (n ikili değişken, her terim n-1 çarpma):")
for n in (5, 10, 20, 30):
    print(f"  n = {n:2d}: 2^n = {2**n:>13,d} terim, yaklaşık {(n - 1) * 2**n:>15,d} çarpma")

# ================================================================= 2. VE elle örnek
print("\n=== 2. Değişken eliminasyonu: P(B | J=1, M=1), sıra (E, A) ===")
print("kanıtla indirgenmiş faktörler (değer sırası: 0, 1):")
print(f"  phi_J(A) = P(J=1 | A) = {pJ.indirge('J', 1).v}")
print(f"  phi_M(A) = P(M=1 | A) = {pM.indirge('M', 1).v}")
sonuc, adimlar, _ = degisken_eliminasyonu(ALARM, ["E", "A"], kanit, kayit=True)
print(f"kalan faktör (B): P(B, J=1, M=1) = {sonuc.v}  (kapsam {sonuc.d})")
Z = sonuc.v.sum()
print(f"Z = P(J=1, M=1) = {Z:.10f}   P(B=1 | J=1, M=1) = {sonuc.v[1] / Z:.6f}")
assert abs(sonuc.v[1] / Z - post_B[1]) < 1e-12
en_buyuk_fark = 0.0
for hedef in ["B", "E", "A"]:
    sira = [x for x in ["B", "E", "A"] if x != hedef]
    f, _, _ = degisken_eliminasyonu(ALARM, sira, kanit)
    en_buyuk_fark = max(en_buyuk_fark, np.abs(f.v / f.v.sum() - numaralandir(hedef, kanit)[0]).max())
for hedef in DEG:                                      # kanıtsız marjinaller
    sira = [x for x in DEG if x != hedef]
    f, _, _ = degisken_eliminasyonu(ALARM, sira)
    en_buyuk_fark = max(en_buyuk_fark, np.abs(f.v - numaralandir(hedef, {})[0]).max())
print(f"VE ile numaralandırma, 8 marjinalde en büyük mutlak fark: {en_buyuk_fark:.2e}  (eşik 1e-12)")
assert en_buyuk_fark < 1e-12


# ================================================================= 3. Eliminasyon sırası
print("\n=== 3. Eliminasyon sırası, ara faktör boyutu, indirgenmiş genişlik ===")


def ozet(adimlar):
    en_psi = max(a[2] for a in adimlar)
    genislik = max(len(a[1]) for a in adimlar) - 1
    return en_psi, genislik, sum(a[2] for a in adimlar)


SIRALAR = {"sıra 1 (B, E, A, M)": ["B", "E", "A", "M"], "sıra 2 (A, B, E, M)": ["A", "B", "E", "M"]}
alarm_adim = {}
for ad, sira in SIRALAR.items():
    f, adimlar, _ = degisken_eliminasyonu(ALARM, sira)
    alarm_adim[ad] = adimlar
    print(f"{ad}: P(J=1) = {f.v[1]:.6f}")
    for x, pd, ps, td, ts in adimlar:
        print(f"    {x}: psi kapsamı {''.join(pd):<6s} |psi| = {ps:2d}   tau kapsamı {''.join(td) or '-':<5s} |tau| = {ts:2d}")
    en_psi, gen, top = ozet(adimlar)
    print(f"    en büyük |psi| = {en_psi}, indirgenmiş genişlik = {gen}, toplam psi girdisi = {top}")


def izgara(n, rho, h):
    """n x n ikili ızgara MRF'si: tekli exp(h_i s_i), ikili exp(rho s_i s_j), s = 2x - 1."""
    s = np.array([-1.0, 1.0])
    ad = lambda r, c: f"x{r}{c}"
    fs = [Faktor((ad(r, c),), np.exp(h[r, c] * s)) for r in range(n) for c in range(n)]
    for r in range(n):
        for c in range(n):
            if c + 1 < n:
                fs.append(Faktor((ad(r, c), ad(r, c + 1)), np.exp(rho * np.outer(s, s))))
            if r + 1 < n:
                fs.append(Faktor((ad(r, c), ad(r + 1, c)), np.exp(rho * np.outer(s, s))))
    return fs, [ad(r, c) for r in range(n) for c in range(n)]


def etkilesim_grafi(faktorler):
    """Yönsüz grafik: aynı faktörde geçen iki değişken komşudur (Bayes ağında ahlâklı grafik)."""
    g = {}
    for f in faktorler:
        for x in f.d:
            g.setdefault(x, set()).update(y for y in f.d if y != x)
    return g


def acgozlu_sira(faktorler, olcut, kalan_son=None):
    """En az komşu (min-neighbors) ya da en az dolgu (min-fill) açgözlü sıra.
    Eşitlikte ad sırası. Elenen düğümün komşuları birbirine bağlanır (dolgu kenarları)."""
    g = {x: set(k) for x, k in etkilesim_grafi(faktorler).items()}
    sira = []
    while len(g) > (1 if kalan_son else 0):
        def maliyet(x):
            k = list(g[x])
            if olcut == "komsu":
                return len(k)
            return sum(1 for i in range(len(k)) for j in range(i + 1, len(k)) if k[j] not in g[k[i]])
        adaylar = [x for x in g if x != kalan_son]
        x = min(sorted(adaylar), key=maliyet)
        for a in g[x]:
            g[a] |= g[x] - {a}
            g[a].discard(x)
        del g[x]
        sira.append(x)
    return sira


def genislik_simule(faktorler, sira):
    """Sayı hesaplamadan, yalnız kapsamlarla: her adımda |psi kapsamı| - 1'in en büyüğü."""
    g = {x: set(k) for x, k in etkilesim_grafi(faktorler).items()}
    w = 0
    for x in sira:
        w = max(w, len(g[x]))
        for a in g[x]:
            g[a] |= g[x] - {a}
            g[a].discard(x)
        del g[x]
    return w


rng = np.random.default_rng(0)
h4 = rng.normal(0, 0.5, size=(4, 4))
IZ4, ADLAR4 = izgara(4, 0.5, h4)
hedef = "x00"
digerleri = [x for x in ADLAR4 if x != hedef]
rastgele_gen = []
en_kotu, en_kotu_w = None, -1
for _ in range(1000):
    s = list(rng.permutation(digerleri))
    w = genislik_simule(IZ4, s)
    rastgele_gen.append(w)
    if w > en_kotu_w:
        en_kotu, en_kotu_w = s, w
rastgele_gen = np.array(rastgele_gen)
print(f"4 x 4 ızgara (16 ikili değişken, ρ = 0.5), sorgu P({hedef}); 1000 rastgele sıranın indirgenmiş genişliği:")
print(f"  en küçük {rastgele_gen.min()}, medyan {np.median(rastgele_gen):.0f}, en büyük {rastgele_gen.max()}; "
      f"dağılım {{genişlik: sayı}} = {{{', '.join(f'{w}: {c}' for w, c in zip(*np.unique(rastgele_gen, return_counts=True)))}}}")
IZ_SIRALAR = {
    "satır sırası": [x for x in ADLAR4 if x != hedef][::-1],
    "en az komşu": acgozlu_sira(IZ4, "komsu", kalan_son=hedef),
    "en az dolgu": acgozlu_sira(IZ4, "dolgu", kalan_son=hedef),
    "en kötü rastgele": en_kotu,
}
# Kesin değer: 2^16 atamalı birleşik tablo (kaba kuvvet)
tam = carp(IZ4)
e = tam.d.index(hedef)
tam_marj = tam.v.sum(axis=tuple(j for j in range(16) if j != e))
tam_marj = tam_marj / tam_marj.sum()
izgara_adim = {}
for ad, sira in IZ_SIRALAR.items():
    f, adimlar, _ = degisken_eliminasyonu(IZ4, sira)
    izgara_adim[ad] = adimlar
    p = f.v / f.v.sum()
    en_psi, gen, top = ozet(adimlar)
    print(f"  {ad:<17s}: indirgenmiş genişlik {gen:2d}, en büyük |psi| = {en_psi:6d}, toplam psi girdisi = {top:7d}, "
          f"P({hedef}=1) = {p[1]:.10f}, kaba kuvvetten fark {abs(p[1] - tam_marj[1]):.1e}")
    assert abs(p[1] - tam_marj[1]) < 1e-12
print(f"  kaba kuvvet tablosu: 2^16 = {tam.v.size} girdi")

fig, eks = plt.subplots(1, 2, figsize=(11, 4))
for ad, adimlar in alarm_adim.items():
    eks[0].plot(range(1, len(adimlar) + 1), [a[2] for a in adimlar], "o-", label=ad)
eks[0].set_xlabel("eleme adımı"); eks[0].set_ylabel("|psi| (ara çarpım girdisi)")
eks[0].set_title("Alarm ağı, P(J): iki sıra"); eks[0].set_xticks(range(1, 5)); eks[0].legend()
for ad, adimlar in izgara_adim.items():
    eks[1].plot(range(1, len(adimlar) + 1), [a[2] for a in adimlar], "o-", ms=3, label=ad)
eks[1].set_yscale("log", base=2)
eks[1].set_xlabel("eleme adımı"); eks[1].set_ylabel("|psi| (log2 ölçek)")
eks[1].set_title("4 x 4 ızgara, P(x00): dört sıra"); eks[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0020_eliminasyon_sirasi.png", dpi=130)
plt.close(fig)


# ================================================================= 4. Toplam-çarpım
print("\n=== 4. Faktör grafiğinde toplam-çarpım (alarm ağı bir ağaçtır) ===")


def toplam_carpim(faktorler, kart, islem="toplam"):
    """Ağaç yapılı faktör grafiğinde mesaj geçirme (PRML 8.66, 8.69; yapraklar 8.70-8.71).
    Her yönlü mesaj bir kez hesaplanır (bellekleme). Döndürür: normalize edilmemiş marjinaller,
    mesaj sözlüğü."""
    komsu_v = {x: [i for i, f in enumerate(faktorler) if x in f.d] for x in kart}
    mesajlar = {}

    def v_f(x, i):                                     # (8.69): diğer faktörlerden gelenlerin çarpımı
        if ("v", x, i) not in mesajlar:
            m = np.ones(kart[x])
            for j in komsu_v[x]:
                if j != i:
                    m = m * f_v(j, x)
            mesajlar[("v", x, i)] = m
        return mesajlar[("v", x, i)]

    def f_v(i, x):                                     # (8.66): faktör x diğer mesajlar, x dışını topla
        if ("f", i, x) not in mesajlar:
            psi = faktorler[i]
            for y in faktorler[i].d:
                if y != x:
                    psi = psi * Faktor((y,), v_f(y, i))
            for y in faktorler[i].d:
                if y != x:
                    psi = psi.topla(y) if islem == "toplam" else psi.enbuyuk(y)
            mesajlar[("f", i, x)] = psi.v
        return mesajlar[("f", i, x)]

    for i, f in enumerate(faktorler):                  # bütün yönlü mesajlar: her kenarda iki yön
        for x in f.d:
            f_v(i, x)
            v_f(x, i)
    marj = {x: np.prod([f_v(i, x) for i in komsu_v[x]], axis=0) for x in kart}   # (8.63)
    return marj, mesajlar


KART = {x: 2 for x in DEG}
gosterge = [Faktor(("J",), [0.0, 1.0]), Faktor(("M",), [0.0, 1.0])]   # I(J = 1), I(M = 1) (PRML §8.4.4 sonu)
FG = ALARM + gosterge
marj, mesajlar = toplam_carpim(FG, KART)
kenar = sum(len(f.d) for f in FG)
print(f"faktör sayısı {len(FG)}, kenar sayısı {kenar}, hesaplanan mesaj sayısı {len(mesajlar)} (= 2 x kenar)")
print(f"mu_(P(J|A) -> A) = {mesajlar[('f', 3, 'A')]}   mu_(P(M|A) -> A) = {mesajlar[('f', 4, 'A')]}")
print(f"mu_(P(A|B,E) -> A) = {mesajlar[('f', 2, 'A')]}   (= P(A), kanıt yukarı akmaz)")
print(f"mu_(P(A|B,E) -> B) = {mesajlar[('f', 2, 'B')]}")
fark = 0.0
for x in DEG:
    Zx = marj[x].sum()
    fark = max(fark, abs(Zx - p_kanit), np.abs(marj[x] / Zx - numaralandir(x, kanit)[0]).max())
print(f"her değişkende Z = sum marjinal = P(J=1, M=1) = {marj['B'].sum():.10f}")
print(f"P(B=1|kanıt) = {marj['B'][1] / marj['B'].sum():.6f}  P(E=1|kanıt) = {marj['E'][1] / marj['E'].sum():.6f}  "
      f"P(A=1|kanıt) = {marj['A'][1] / marj['A'].sum():.6f}")
print(f"toplam-çarpım ile numaralandırma, 5 marjinal ve Z'de en büyük fark: {fark:.2e}  (eşik 1e-12)")
assert fark < 1e-12


# ================================================================= 5. En büyük-çarpım ve MAP
print("\n=== 5. En büyük-çarpım: MAP (en olası açıklama) ===")
f, adimlar, psiler = degisken_eliminasyonu(ALARM, ["E", "A", "B"], kanit, islem="enbuyuk", kayit=True)
atama = geri_izle(psiler, kanit)
kaba = max((birlesik(dict(zip(DEG, d))), d) for d in itertools.product([0, 1], repeat=5)
           if d[3] == 1 and d[4] == 1)
print(f"max-çarpım VE: max p(B,E,A,J=1,M=1) = {f.v:.10f}, geri izleme: B={atama['B']} E={atama['E']} A={atama['A']}")
print(f"numaralandırma: max = {kaba[0]:.10f}, atama (B,E,A,J,M) = {kaba[1]}")
assert abs(f.v - kaba[0]) < 1e-15 and (atama["B"], atama["E"], atama["A"]) == kaba[1][:3]
mx, _ = toplam_carpim(FG, KART, islem="enbuyuk")
print(f"max-çarpım mesajlarıyla max-marjinaller: B {mx['B']}, A {mx['A']}; her birinin max'ı = {mx['B'].max():.10f}")
print(f"karşılaştırma: tek tek en olası B = {int(np.argmax(marj['B']))} (P(B=1|kanıt) = 0.284 < 0.5)")
T81 = np.array([[0.3, 0.4], [0.3, 0.0]])                # PRML Tablo 8.1: satır y, sütun x
px, py = T81.sum(0), T81.sum(1)
print(f"PRML Tablo 8.1: p(x) = {px}, p(y) = {py}; tek tek en olası (x, y) = ({px.argmax()}, {py.argmax()}) "
      f"olasılığı {T81[py.argmax(), px.argmax()]:.1f}; birlikte en olası (x, y) = "
      f"({np.unravel_index(T81.argmax(), T81.shape)[1]}, {np.unravel_index(T81.argmax(), T81.shape)[0]}) olasılığı {T81.max():.1f}")


# ================================================================= 6. HMM: ileri ve Viterbi
print("\n=== 6. Gizli Markov modeli: ileri algoritma ve Viterbi ===")
pi = np.array([0.5, 0.5])
A_ = np.array([[0.8, 0.2], [0.3, 0.7]])                # A_[j, k] = p(z_n = k | z_{n-1} = j)
E_ = np.array([[0.9, 0.1], [0.2, 0.8]])                # E_[k, x] = p(x_n = x | z_n = k)
x_obs = [0, 1, 1]


def ileri(x):
    """alfa(z_1) = pi * p(x_1|z_1) (13.37); alfa(z_n) = p(x_n|z_n) sum_j alfa(z_{n-1}=j) A[j, .] (13.36)."""
    alfa = [pi * E_[:, x[0]]]
    for xn in x[1:]:
        alfa.append(E_[:, xn] * (alfa[-1] @ A_))
    return alfa


def viterbi(x):
    """omega(z_1) = ln pi + ln p(x_1|z_1) (13.69); omega(z_{n+1}) = ln p(x_{n+1}|z_{n+1})
    + max_j {ln A[j, .] + omega(z_n=j)} (13.68, geçiş terimi düzeltilmiş); geri izleme (13.71)."""
    omega = [np.log(pi) + np.log(E_[:, x[0]])]
    psi = []
    for xn in x[1:]:
        aday = omega[-1][:, None] + np.log(A_)          # aday[j, k]
        psi.append(aday.argmax(0))
        omega.append(np.log(E_[:, xn]) + aday.max(0))
    yol = [int(omega[-1].argmax())]
    for p in reversed(psi):
        yol.append(int(p[yol[-1]]))
    return omega, psi, yol[::-1]


alfa = ileri(x_obs)
for n, a in enumerate(alfa, 1):
    print(f"  alfa(z_{n}) = {a}")
print(f"p(X) = sum alfa(z_3) = {alfa[-1].sum():.6f}")
omega, psi_v, yol = viterbi(x_obs)
for n, o in enumerate(omega, 1):
    print(f"  omega(z_{n}) = {o}   exp = {np.exp(o)}")
print(f"  geri izleme tabloları psi(z_2), psi(z_3) = {psi_v}")
print(f"Viterbi yolu = {yol}, olasılığı p(X, Z*) = {np.exp(omega[-1].max()):.6f}")


def hmm_numaralandir(x):
    K, N = 2, len(x)
    toplam_p, en_iyi = 0.0, (0.0, None)
    for z in itertools.product(range(K), repeat=N):
        p = pi[z[0]] * E_[z[0], x[0]]
        for n in range(1, N):
            p *= A_[z[n - 1], z[n]] * E_[z[n], x[n]]
        toplam_p += p
        en_iyi = max(en_iyi, (p, z))
    return toplam_p, en_iyi


tp, (bp, bz) = hmm_numaralandir(x_obs)
print(f"numaralandırma (2^3 = 8 yol): p(X) = {tp:.6f}, en olası yol {list(bz)} olasılığı {bp:.6f}")
assert abs(tp - alfa[-1].sum()) < 1e-15 and list(bz) == yol


def hmm_faktorleri(x):
    fs = [Faktor(("z1",), pi * E_[:, x[0]])]
    for n in range(2, len(x) + 1):
        fs.append(Faktor((f"z{n-1}", f"z{n}"), A_ * E_[:, x[n - 1]][None, :]))   # f_n (13.46)
    return fs


fs = hmm_faktorleri(x_obs)
f, _, _ = degisken_eliminasyonu(fs, ["z1", "z2"])
print(f"genel VE, sıra (z1, z2): tau(z3) = {f.v}  (= alfa(z_3))")
assert np.allclose(f.v, alfa[-1], atol=1e-15)
rng = np.random.default_rng(1)
x_uzun = list(rng.integers(0, 2, size=12))
tp, (bp, bz) = hmm_numaralandir(x_uzun)
_, _, yol_u = viterbi(x_uzun)
print(f"N = 12: numaralandırma 2^12 = 4096 yol; ileri p(X) farkı {abs(tp - ileri(x_uzun)[-1].sum()):.1e}, "
      f"Viterbi yolu numaralandırmayla aynı: {list(bz) == yol_u}")
for N in (10, 50, 100):
    print(f"  N = {N:3d}, K = 2: numaralandırma {2**N:.3e} yol; ileri algoritma N K^2 = {N * 4} çarpma")


# ================================================================= 7. Döngülü inanç yayılımı
print("\n=== 7. Döngülü inanç yayılımı (eşzamanlı çizelge, flooding) ===")


def dongulu_bp(faktorler, kart, kesin, en_cok=300, tol=1e-12):
    """Eşzamanlı çizelge: bir adımda önce bütün değişken -> faktör mesajları eski faktör mesajlarından,
    sonra bütün faktör -> değişken mesajları bu yeni mesajlardan aynı anda güncellenir (PRML §8.4.7).
    Mesajlar 1'e normalize edilir; başlangıç düzgün. Döndürür: inançlar, adım sayısı, hata geçmişi."""
    komsu_v = {x: [i for i, f in enumerate(faktorler) if x in f.d] for x in kart}
    m_vf = {(x, i): np.ones(kart[x]) / kart[x] for i, f in enumerate(faktorler) for x in f.d}
    m_fv = {(i, x): np.ones(kart[x]) / kart[x] for i, f in enumerate(faktorler) for x in f.d}
    gecmis = []
    for t in range(1, en_cok + 1):
        yeni_vf = {}
        for (x, i) in m_vf:
            m = np.prod([m_fv[(j, x)] for j in komsu_v[x] if j != i] or [np.ones(kart[x])], axis=0)
            yeni_vf[(x, i)] = m / m.sum()
        yeni_fv = {}
        for (i, x) in m_fv:
            psi = faktorler[i]
            for y in faktorler[i].d:
                if y != x:
                    psi = psi * Faktor((y,), yeni_vf[(y, i)])
            for y in faktorler[i].d:
                if y != x:
                    psi = psi.topla(y)
            yeni_fv[(i, x)] = psi.v / psi.v.sum()
        degisim = max(max(np.abs(yeni_fv[k] - m_fv[k]).max() for k in m_fv),
                      max(np.abs(yeni_vf[k] - m_vf[k]).max() for k in m_vf))
        m_vf, m_fv = yeni_vf, yeni_fv
        inanc = {}
        for x in kart:
            b = np.prod([m_fv[(i, x)] for i in komsu_v[x]], axis=0)
            inanc[x] = b / b.sum()
        gecmis.append(max(abs(inanc[x][1] - kesin[x]) for x in kart))
        if degisim < tol:
            break
    return inanc, t, gecmis


def kesin_marjinaller(faktorler, adlar):
    tam = carp(faktorler)
    tam_v = np.transpose(tam.v, [tam.d.index(x) for x in adlar])
    tam_v = tam_v / tam_v.sum()
    return {x: tam_v.sum(axis=tuple(j for j in range(len(adlar)) if j != i))[1] for i, x in enumerate(adlar)}


# Ağaç: alarm ağı ve kanıt. Döngülü BP'nin aynı kodu ağaçta kesin sonuca yakınsar.
kesin_alarm = {x: numaralandir(x, kanit)[0][1] for x in DEG}
_, t_agac, g_agac = dongulu_bp(FG, KART, kesin_alarm)
print(f"ağaç (alarm + kanıt): {t_agac} adımda durdu; son hata {g_agac[-1]:.1e}")
assert g_agac[-1] < 1e-12
rng = np.random.default_rng(2)
h3 = rng.normal(0, 0.5, size=(3, 3))
egriler = {}
for rho in (0.25, 0.5, 1.0):
    IZ3, ADLAR3 = izgara(3, rho, h3)
    kesin3 = kesin_marjinaller(IZ3, ADLAR3)
    inanc, t, gecmis = dongulu_bp(IZ3, {x: 2 for x in ADLAR3}, kesin3)
    egriler[rho] = gecmis
    print(f"3 x 3 ızgara, ρ = {rho:4.2f}: {t:3d} adım, en büyük |P_BP(x=1) - P_kesin(x=1)| = {gecmis[-1]:.6f}; "
          f"merkez x11: BP {inanc['x11'][1]:.6f}, kesin {kesin3['x11']:.6f}")
fig, ax = plt.subplots(figsize=(6.5, 4))
for rho, g in egriler.items():
    ax.semilogy(range(1, len(g) + 1), g, label=f"3 x 3 ızgara, ρ = {rho}")
ax.semilogy(range(1, len(g_agac) + 1), np.maximum(g_agac, 1e-17), "k--", label="alarm ağı (ağaç)")
ax.set_xlabel("eşzamanlı çizelge adımı"); ax.set_ylabel("en büyük marjinal hatası")
ax.set_title("Döngülü inanç yayılımı: ağaçta kesin, döngüde yaklaşık")
ax.legend(); fig.tight_layout()
fig.savefig(CIKTI / "0020_dongulu_bp.png", dpi=130)
plt.close(fig)
print(f"\nToplam süre: {time.perf_counter() - BASLA:.1f} s")
