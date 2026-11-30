"""Ders 0019 — Bayes ağları ve koşullu bağımsızlık (bayes_aglari).

Bölümler:
  1. Alarm ağı: koşullu olasılık tabloları, (8.5) ile 32 satırlık birleşik tablo, parametre sayısı
  2. Üç temel yapı (zincir, çatal, çarpışan): marjinal ve koşullu bağımsızlığın sayısal sınaması
  3. d-ayrılma: yol sayma (PRML §8.2.2 kuralı) ve erişilebilirlik algoritması; iki ağda
     bütün sorgular, sonuçların birleşik tablodan sayısal koşullu olasılıklarla doğrulanması
  4. Açıklayıp götürme: PRML yakıt göstergesi (8.30)-(8.33) ve alarm ağı
  5. Markov örtüsü: p(x_i | geri kalan) = p(x_i | örtü)
  6. Tam gözlemde sayımla MLE ve Dirichlet önseliyle düzeltme; N'ye göre KL
  7. Naif Bayes: Bayes ağı olarak yazım, varsayımın bedeli, sklearn CategoricalNB ile karşılaştırma
  8. Markov rastgele alanı: potansiyel, Z, ayrılma, Hammersley-Clifford (Möbius sınaması), ahlâklama
  9. Faktör grafiği: Bayes ağından ve Markov rastgele alanından dönüşüm, ağaç mı döngülü mü
 10. Ok nedensellik değildir: ters sırayla en küçük I-haritası, Markov denkliği
Yalnız CPU, tohum sabit. Grafik PNG (kod/cikti/0019_*.png).
"""
import itertools
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")                      # ekran açmadan PNG yaz
import matplotlib.pyplot as plt
import numpy as np
from sklearn.naive_bayes import CategoricalNB

CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
np.set_printoptions(precision=6, suppress=True)
BASLA = time.perf_counter()


# ---------------------------------------------------------------- Bayes ağı: yapı ve birleşik tablo
class BayesAgi:
    """İkili değişkenli Bayes ağı. ebeveyn: {düğüm: [ebeveynler]}; kpt: {düğüm: dizi}.
    kpt[d][e1, e2, ...] = p(d = 1 | ebeveynler = (e1, e2, ...)); ebeveynsiz düğümde skaler."""

    def __init__(self, sira, ebeveyn, kpt):
        self.sira = list(sira)                          # topolojik sıra: ebeveyn önce gelir
        self.ebeveyn = {d: list(ebeveyn.get(d, [])) for d in sira}
        self.kpt = {d: np.asarray(kpt[d], dtype=float) for d in sira}
        self.cocuk = {d: [c for c in sira if d in self.ebeveyn[c]] for d in sira}

    def kosullu(self, d, deger, ebeveyn_degerleri):
        """p(d = deger | ebeveynler)."""
        p1 = self.kpt[d][tuple(ebeveyn_degerleri)] if self.ebeveyn[d] else float(self.kpt[d])
        return p1 if deger == 1 else 1.0 - p1

    def birlesik(self):
        """(8.5): p(x) = prod_k p(x_k | pa_k). Dönüş: her eksen bir değişken (sira sırasıyla)."""
        P = np.ones([2] * len(self.sira))
        for x in itertools.product((0, 1), repeat=len(self.sira)):
            deg = dict(zip(self.sira, x))
            for d in self.sira:
                P[x] *= self.kosullu(d, deg[d], [deg[e] for e in self.ebeveyn[d]])
        return P

    def parametre_sayisi(self):
        """Her düğüm: (K-1) * (ebeveyn durum sayısı) = 2^|pa| (K = 2)."""
        return sum(2 ** len(self.ebeveyn[d]) for d in self.sira)

    def ornekle(self, N, rng):
        """Ata sırasıyla örnekleme (ancestral sampling): önce ebeveyn, sonra çocuk."""
        X = {}
        for d in self.sira:
            if self.ebeveyn[d]:
                p1 = self.kpt[d][tuple(X[e] for e in self.ebeveyn[d])]
            else:
                p1 = np.full(N, float(self.kpt[d]))
            X[d] = (rng.uniform(size=N) < p1).astype(np.int64)
        return np.stack([X[d] for d in self.sira], axis=1)


def marjinal(P, sira, tut):
    """Birleşik tablodan 'tut' değişkenlerinin marjinali; eksenler 'tut' sırasıyla."""
    topla = tuple(i for i, d in enumerate(sira) if d not in tut)
    M = P.sum(axis=topla)
    kalan = [d for d in sira if d in tut]
    return np.transpose(M, [kalan.index(d) for d in tut])


def ki_sapma(P, sira, X, Y, Z):
    """Sayısal koşullu bağımsızlık ölçüsü: max |p(x, y | z) - p(x | z) p(y | z)| (bütün x, y, z).
    Bütün durumların olasılığı pozitif olduğu için bölme güvenlidir."""
    X, Y, Z = list(X), list(Y), list(Z)
    Pxyz = marjinal(P, sira, X + Y + Z)
    Pz = marjinal(P, sira, Z) if Z else np.array(1.0)
    Pxz = marjinal(P, sira, X + Z)
    Pyz = marjinal(P, sira, Y + Z)
    nx, ny = len(X), len(Y)
    # Eksen düzeni: Pxyz [X..., Y..., Z...]; Pxz [X..., Z...]; Pyz [Y..., Z...]
    sol = Pxyz / Pz
    sag = np.expand_dims(Pxz / Pz, axis=tuple(range(nx, nx + ny))) * \
        np.expand_dims(Pyz / Pz, axis=tuple(range(0, nx)))
    return float(np.abs(sol - sag).max())


# ---------------------------------------------------------------- d-ayrılma
def torunlar(ag, d):
    """d'nin torunları (çocuk, çocuğun çocuğu, ...); d dahil değil."""
    sonuc, yigin = set(), list(ag.cocuk[d])
    while yigin:
        c = yigin.pop()
        if c not in sonuc:
            sonuc.add(c)
            yigin.extend(ag.cocuk[c])
    return sonuc


def d_ayrik_yol(ag, X, Y, Z):
    """PRML §8.2.2 kuralının doğrudan uygulaması: X'ten Y'ye her basit yolu (okların yönüne
    bakmadan) say; yol tıkalı değilse d-ayrılma yoktur. Üstel sayıda yol olabilir; denetim içindir."""
    Z = set(Z)
    komsu = {d: set(ag.ebeveyn[d]) | set(ag.cocuk[d]) for d in ag.sira}

    def tikali(yol):
        for i in range(1, len(yol) - 1):
            u, m, w = yol[i - 1], yol[i], yol[i + 1]
            bas_basa = u in ag.ebeveyn[m] and w in ag.ebeveyn[m]       # u -> m <- w
            if bas_basa:
                if m not in Z and not (torunlar(ag, m) & Z):          # kural (b)
                    return True
            elif m in Z:                                              # kural (a)
                return True
        return False

    def yollar(simdiki, hedef, yol):
        if simdiki == hedef:
            yield list(yol)
            return
        for k in komsu[simdiki]:
            if k not in yol:
                yol.append(k)
                yield from yollar(k, hedef, yol)
                yol.pop()

    for x in X:
        for y in Y:
            for yol in yollar(x, y, [x]):
                if not tikali(yol):
                    return False
    return True


def d_ayrik(ag, X, Y, Z):
    """Erişilebilirlik algoritması: (düğüm, yön) çiftleri üzerinde genişlik öncelikli arama.
    yön 'yukari': düğüme bir çocuğundan gelindi; 'asagi': bir ebeveyninden gelindi.
    Maliyet O(düğüm + kenar). Y'deki bir düğüme etkin bir yolla ulaşılırsa d-ayrılma yoktur."""
    Z = set(Z)
    # 1. Z'nin ataları (Z dahil): çarpışan ancak kendisi ya da bir torunu Z'deyse açılır.
    A, yigin = set(), list(Z)
    while yigin:
        d = yigin.pop()
        if d not in A:
            A.add(d)
            yigin.extend(ag.ebeveyn[d])
    # 2. X'ten başla; X'teki düğüm her iki yöne de çıkabilsin diye 'yukari' ile başlar.
    kuyruk = [(x, "yukari") for x in X]
    gorulen, ulasilan = set(), set()
    while kuyruk:
        d, yon = kuyruk.pop()
        if (d, yon) in gorulen:
            continue
        gorulen.add((d, yon))
        if d not in Z:
            ulasilan.add(d)
        if yon == "yukari" and d not in Z:
            # çocuk -> d: d zincirin ortası (çocuk <- d <- ebeveyn) ya da çatal (çocuk <- d -> çocuk)
            kuyruk += [(e, "yukari") for e in ag.ebeveyn[d]]
            kuyruk += [(c, "asagi") for c in ag.cocuk[d]]
        elif yon == "asagi":
            if d not in Z:                                  # ebeveyn -> d -> çocuk (zincir)
                kuyruk += [(c, "asagi") for c in ag.cocuk[d]]
            if d in A:                                      # ebeveyn -> d <- ebeveyn (açık çarpışan)
                kuyruk += [(e, "yukari") for e in ag.ebeveyn[d]]
    return not (set(Y) & ulasilan)


# ---------------------------------------------------------------- Alarm ağı
# B: hırsız, E: deprem, A: alarm, J: John arar, M: Mary arar. 1 = olay var.
ALARM = BayesAgi(
    sira="BEAJM",
    ebeveyn={"A": ["B", "E"], "J": ["A"], "M": ["A"]},
    kpt={"B": 0.001, "E": 0.002,
         "A": [[0.001, 0.29],          # A[b, e]: b = 0 satırı (e = 0, e = 1)
               [0.94, 0.95]],          #          b = 1 satırı
         "J": [0.05, 0.90],            # J[a]
         "M": [0.01, 0.70]})           # M[a]
P = ALARM.birlesik()
S = ALARM.sira

# ================================================================= 1. Birleşik tablo
print("=== 1. Alarm ağı: (8.5) ile birleşik tablo ===")
print("ebeveynler:", {d: ALARM.ebeveyn[d] for d in S})
print(f"satır sayısı = {P.size}, toplam = {P.sum():.15f}")
print("en olası 6 satır (B E A J M : p):")
for i in np.argsort(P.ravel())[::-1][:6]:
    x = np.unravel_index(i, P.shape)
    print("  ", "".join(map(str, x)), f": {P[x]:.8f}")
x = (0, 0, 1, 1, 1)
print(f"elle örnek p(B=0, E=0, A=1, J=1, M=1) = {P[x]:.8f}"
      f"  (= 0.999 * 0.998 * 0.001 * 0.90 * 0.70 = {0.999 * 0.998 * 0.001 * 0.90 * 0.70:.8f})")
print(f"parametre sayısı: tam tablo 2^5 - 1 = {2**5 - 1}, çarpanlı = {ALARM.parametre_sayisi()}")
for K, M in ((2, 5), (2, 20), (3, 20), (10, 20)):
    zincir = (K - 1) + (M - 1) * K * (K - 1)
    print(f"  K = {K:2d}, M = {M:2d}: tam tablo K^M - 1 = {K**M - 1:.3e}, zincir {zincir}, bağımsız M(K-1) = {M * (K - 1)}")

# ================================================================= 2. Üç temel yapı
print("\n=== 2. Üç temel yapı: rastgele KOT ile max |p(a,b|z) - p(a|z)p(b|z)| ===")
rng = np.random.default_rng(0)


def rastgele_kpt(ebeveyn, sira, rng):
    return {d: (rng.uniform(0.1, 0.9, size=[2] * len(ebeveyn.get(d, []))) if ebeveyn.get(d)
                else rng.uniform(0.1, 0.9)) for d in sira}


YAPILAR = {"zincir  a -> c -> b": {"c": ["a"], "b": ["c"]},
           "çatal   a <- c -> b": {"a": ["c"], "b": ["c"]},
           "çarpışan a -> c <- b": {"c": ["a", "b"]}}
SIRA_YAPI = {"zincir  a -> c -> b": "acb", "çatal   a <- c -> b": "cab", "çarpışan a -> c <- b": "abc"}
for ad, eb in YAPILAR.items():
    sira = SIRA_YAPI[ad]                                # topolojik sıra
    ag = BayesAgi(sira, eb, rastgele_kpt(eb, sira, rng))
    Q = ag.birlesik()
    s0 = ki_sapma(Q, ag.sira, ["a"], ["b"], [])
    s1 = ki_sapma(Q, ag.sira, ["a"], ["b"], ["c"])
    print(f"  {ad}:  koşulsuz {s0:.3e} (d-ayrık: {d_ayrik(ag, ['a'], ['b'], [])}),"
          f"  c verilince {s1:.3e} (d-ayrık: {d_ayrik(ag, ['a'], ['b'], ['c'])})")

# ================================================================= 3. d-ayrılma
print("\n=== 3. d-ayrılma: iki algoritma ve sayısal doğrulama ===")
ESIK_BAGIMSIZ, ESIK_BAGIMLI = 1e-12, 1e-9


def butun_sorgular(ag, Q, en_cok_z=None):
    """Her (x, y) çifti ve geri kalanların her Z alt kümesi için: yol kuralı, algoritma, sayısal."""
    uyusma, ayrik_sap, bagli_sap, n = 0, [], [], 0
    for x, y in itertools.combinations(ag.sira, 2):
        geri = [d for d in ag.sira if d not in (x, y)]
        for r in range(len(geri) + 1 if en_cok_z is None else en_cok_z + 1):
            for Z in itertools.combinations(geri, r):
                a = d_ayrik(ag, [x], [y], Z)
                b = d_ayrik_yol(ag, [x], [y], Z)
                uyusma += a == b
                s = ki_sapma(Q, ag.sira, [x], [y], Z)
                (ayrik_sap if a else bagli_sap).append(s)
                n += 1
    return n, uyusma, np.array(ayrik_sap), np.array(bagli_sap)


n, uy, ayr, bag = butun_sorgular(ALARM, P)
print(f"alarm ağı: {n} sorgu (x, y, Z); algoritma = yol kuralı: {uy}/{n}")
print(f"  d-ayrık {len(ayr)} sorgu: en büyük sapma {ayr.max():.3e}  (eşik {ESIK_BAGIMSIZ:.0e} altında: {(ayr < ESIK_BAGIMSIZ).sum()}/{len(ayr)})")
print(f"  d-bağlı {len(bag)} sorgu: en küçük sapma {bag.min():.3e}  (eşik {ESIK_BAGIMLI:.0e} üstünde: {(bag > ESIK_BAGIMLI).sum()}/{len(bag)})")
ornekler = [("B", "E", []), ("B", "E", ["A"]), ("B", "E", ["J"]), ("J", "M", []),
            ("J", "M", ["A"]), ("B", "J", ["A"]), ("B", "M", ["J"]), ("E", "J", ["A", "B"])]
for x, y, Z in ornekler:
    print(f"  {x} ⊥ {y} | {{{','.join(Z)}}}: d-ayrık = {str(d_ayrik(ALARM, [x], [y], Z)):5s}"
          f"  sapma = {ki_sapma(P, S, [x], [y], Z):.3e}")

# PRML Şekil 8.22: a -> e <- f -> b, e -> c
EB822 = {"e": ["a", "f"], "b": ["f"], "c": ["e"]}
AG822 = BayesAgi("afebc", EB822, rastgele_kpt(EB822, "afebc", rng))
Q822 = AG822.birlesik()
print("PRML Şekil 8.22:")
print(f"  (a) a ⊥ b | c ? d-ayrık = {d_ayrik(AG822, ['a'], ['b'], ['c'])}, sapma = {ki_sapma(Q822, AG822.sira, ['a'], ['b'], ['c']):.3e}")
print(f"  (b) a ⊥ b | f ? d-ayrık = {d_ayrik(AG822, ['a'], ['b'], ['f'])}, sapma = {ki_sapma(Q822, AG822.sira, ['a'], ['b'], ['f']):.3e}")

# PRML Şekil 8.2: yedi düğüm, rastgele KOT
EB82 = {"x4": ["x1", "x2", "x3"], "x5": ["x1", "x3"], "x6": ["x4"], "x7": ["x4", "x5"]}
S82 = ["x1", "x2", "x3", "x4", "x5", "x6", "x7"]
AG82 = BayesAgi(S82, EB82, rastgele_kpt(EB82, S82, rng))
Q82 = AG82.birlesik()
n, uy, ayr, bag = butun_sorgular(AG82, Q82)
print(f"PRML Şekil 8.2 (7 düğüm, rastgele KOT): {n} sorgu; algoritma = yol kuralı: {uy}/{n}")
print(f"  d-ayrık {len(ayr)}: en büyük sapma {ayr.max():.3e} ({(ayr < ESIK_BAGIMSIZ).sum()}/{len(ayr)} eşik altında)")
print(f"  d-bağlı {len(bag)}: en küçük sapma {bag.min():.3e} ({(bag > ESIK_BAGIMLI).sum()}/{len(bag)} eşik üstünde)")

# ================================================================= 4. Açıklayıp götürme
print("\n=== 4. Açıklayıp götürme ===")
YAKIT = BayesAgi("BFG", {"G": ["B", "F"]},
                 {"B": 0.9, "F": 0.9, "G": [[0.1, 0.2], [0.2, 0.8]]})   # G[b, f] = p(G=1 | B=b, F=f)
QY = YAKIT.birlesik()                                                   # eksenler [B, F, G]
pG0 = QY[:, :, 0].sum()
pG0_F0 = QY[:, 0, 0].sum() / QY[:, 0, :].sum()
pF0_G0 = QY[:, 0, 0].sum() / pG0
pF0_G0B0 = QY[0, 0, 0] / QY[0, :, 0].sum()
print("PRML yakıt göstergesi (B = akü, F = yakıt, G = gösterge):")
print(f"  p(F=0)             = {QY[:, 0, :].sum():.6f}")
print(f"  p(G=0)             = {pG0:.6f}   (8.30: 0.315)")
print(f"  p(G=0 | F=0)       = {pG0_F0:.6f}   (8.31: 0.81)")
print(f"  p(F=0 | G=0)       = {pF0_G0:.6f}   (8.32: ≃ 0.257)")
print(f"  p(F=0 | G=0, B=0)  = {pF0_G0B0:.6f}   (8.33: ≃ 0.111)")
pA1 = P[:, :, 1].sum()
print("Alarm ağı:")
print(f"  p(B=1)             = {P[1].sum():.6f}")
print(f"  p(B=1 | A=1)       = {P[1, :, 1].sum() / pA1:.6f}")
print(f"  p(B=1 | A=1, E=1)  = {P[1, 1, 1].sum() / P[:, 1, 1].sum():.6f}")
print(f"  p(B=1 | A=1, E=0)  = {P[1, 0, 1].sum() / P[:, 0, 1].sum():.6f}")
pJM = P[:, :, :, 1, 1].sum()
print(f"  p(B=1 | J=1, M=1)  = {P[1, :, :, 1, 1].sum() / pJM:.6f}   (pay {P[1, :, :, 1, 1].sum():.8f}, payda {pJM:.8f})")
print(f"  p(E=1 | J=1, M=1)  = {P[:, 1, :, 1, 1].sum() / pJM:.6f}")
print(f"  p(B=1 | J=1, M=1, E=1) = {P[1, 1, :, 1, 1].sum() / P[:, 1, :, 1, 1].sum():.6f}")

# ================================================================= 5. Markov örtüsü
print("\n=== 5. Markov örtüsü: ebeveyn + çocuk + eş ebeveyn ===")


def markov_ortusu(ag, d):
    ortu = set(ag.ebeveyn[d]) | set(ag.cocuk[d])
    for c in ag.cocuk[d]:
        ortu |= set(ag.ebeveyn[c])
    ortu.discard(d)
    return [x for x in ag.sira if x in ortu]


for d in S:
    ortu = markov_ortusu(ALARM, d)
    geri = [x for x in S if x not in ortu and x != d]
    s = ki_sapma(P, S, [d], geri, ortu) if geri else 0.0
    print(f"  MÖ({d}) = {{{','.join(ortu)}}}; {d} ⊥ {{{','.join(geri)}}} | örtü: sapma {s:.3e}")
s_eksik = ki_sapma(P, S, ["B"], ["E", "J", "M"], ["A"])
print(f"  yalnız ebeveyn + çocuk (B için {{A}}): B ⊥ {{E,J,M}} | A sapması {s_eksik:.3e}  -> eş ebeveyn E gerekli")
# p(B=1 | E, A, J, M) ile p(B=1 | E, A): bütün 16 durumda en büyük fark
pB_hepsi = P[1] / P.sum(axis=0)                                        # [e, a, j, m]
PBEA = P.sum(axis=(3, 4))
pB_ortu = PBEA[1] / PBEA.sum(axis=0)                                   # [e, a]
print(f"  max |p(B=1 | E,A,J,M) - p(B=1 | E,A)| = {np.abs(pB_hepsi - pB_ortu[:, :, None, None]).max():.3e}")

# ================================================================= 6. MLE ve Dirichlet
print("\n=== 6. Tam gözlemde sayımla MLE ve Dirichlet önseli ===")


def kpt_tahmin(ag, veri, alfa):
    """Her KOT satırı: (N_{1|j} + alfa) / (N_j + 2 alfa). alfa = 0 MLE (PRML 2.33);
    alfa > 0 Dirichlet(alfa, alfa) önselinde posterior ortalaması (PML1 4.158)."""
    sut = {d: i for i, d in enumerate(ag.sira)}
    kpt, bos = {}, []
    for d in ag.sira:
        eb = ag.ebeveyn[d]
        tablo = np.zeros([2] * len(eb)) if eb else np.zeros(())
        for j in itertools.product((0, 1), repeat=len(eb)):
            maske = np.ones(len(veri), bool)
            for e, v in zip(eb, j):
                maske &= veri[:, sut[e]] == v
            Nj = maske.sum()
            N1 = veri[maske, sut[d]].sum()
            if Nj + 2 * alfa == 0:
                tablo[j] = np.nan                              # 0/0: tanımsız satır
                bos.append((d, j))
            else:
                tablo[j] = (N1 + alfa) / (Nj + 2 * alfa)
        kpt[d] = tablo
    return kpt, bos


def kl(Pg, Qt):
    """KL(p || q) = sum p ln(p / q); q'da sıfır ya da tanımsız varsa sonsuz."""
    if np.isnan(Qt).any() or (Qt[Pg > 0] <= 0).any():
        return np.inf
    return float(np.sum(Pg * np.log(Pg / Qt)))


rng = np.random.default_rng(1)
veri = ALARM.ornekle(1000, rng)
print(f"N = 1000 örnek: B=1 sayısı {veri[:, 0].sum()}, E=1 sayısı {veri[:, 1].sum()}, A=1 sayısı {veri[:, 2].sum()}")
for alfa in (0.0, 1.0):
    kpt, bos = kpt_tahmin(ALARM, veri, alfa)
    print(f"  alfa = {alfa}: p(B=1) = {float(kpt['B']):.6f}, p(A=1 | B, E) =\n{kpt['A']}")
    print(f"    tanımsız satırlar: {bos}")
Ns = [100, 300, 1000, 3000, 10_000, 30_000, 100_000, 300_000, 1_000_000]
TEKRAR = 5
sonuc = {a: np.zeros((len(Ns), TEKRAR)) for a in (0.0, 0.1, 1.0)}
for i, N in enumerate(Ns):
    for t in range(TEKRAR):
        veri = ALARM.ornekle(N, np.random.default_rng(100 * i + t))
        if N == Ns[-1]:
            m11 = (veri[:, 0] == 1) & (veri[:, 1] == 1)                # ebeveyn durumu B=1, E=1
            print(f"  N = {N}, tekrar {t}: (B=1, E=1) sayısı {m11.sum()}, bunlarda A=1 sayısı {veri[m11, 2].sum()}")
        for a in sonuc:
            kpt, _ = kpt_tahmin(ALARM, veri, a)
            if any(np.isnan(v).any() for v in kpt.values()):
                sonuc[a][i, t] = np.inf
                continue
            ag_t = BayesAgi(S, ALARM.ebeveyn, kpt)
            sonuc[a][i, t] = kl(P, ag_t.birlesik())
print("KL(gerçek || tahmin), 5 tekrarın ortancası (inf: sıfır ya da tanımsız olasılık):")
print("       N   MLE (alfa=0)  sonlu   alfa=0.1     alfa=1")
for i, N in enumerate(Ns):
    m = sonuc[0.0][i]
    print(f"  {N:8d}  {np.median(m):11.3e}  {np.isfinite(m).sum()}/{TEKRAR}  "
          f"{np.median(sonuc[0.1][i]):9.3e}  {np.median(sonuc[1.0][i]):9.3e}")

fig, ax = plt.subplots(figsize=(7.2, 4.3))
for a, renk, ad in ((0.0, "C3", "MLE (α = 0)"), (0.1, "C0", "Dirichlet α = 0,1"), (1.0, "C2", "Dirichlet α = 1")):
    sonlu = np.isfinite(sonuc[a]).all(axis=1)
    ax.loglog(np.array(Ns)[sonlu], np.median(sonuc[a], axis=1)[sonlu], "o-", color=renk, label=ad)
n_sonsuz = int(np.isinf(sonuc[0.0]).sum())
ax.text(0.03, 0.06, f"MLE: {n_sonsuz}/{sonuc[0.0].size} çalıştırmada KL = ∞", transform=ax.transAxes, color="C3")
ax.set_xlabel("örnek sayısı N")
ax.set_ylabel("KL(gerçek ‖ tahmin)  (5 tekrarın ortancası)")
ax.set_title("Alarm ağı: sayımla KOT tahmini")
ax.grid(True, which="both", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(CIKTI / "0019_mle_dirichlet.png", dpi=130)
plt.close(fig)

# ================================================================= 7. Naif Bayes
print("\n=== 7. Naif Bayes: sınıf B, öznitelikler J ve M ===")
PBJM = marjinal(P, S, ["B", "J", "M"])                                 # [b, j, m]
pB = PBJM.sum(axis=(1, 2))
pJ_B = PBJM.sum(axis=2) / pB[:, None]                                  # [b, j]
pM_B = PBJM.sum(axis=1) / pB[:, None]                                  # [b, m]
print(f"p(J=1 | B) = {pJ_B[:, 1]},  p(M=1 | B) = {pM_B[:, 1]}")
print(f"J ⊥ M | B ? d-ayrık = {d_ayrik(ALARM, ['J'], ['M'], ['B'])}, sapma = {ki_sapma(P, S, ['J'], ['M'], ['B']):.3e}")
print("  j m   kesin p(B=1|j,m)   naif Bayes")
for j, m in itertools.product((0, 1), repeat=2):
    kesin = PBJM[1, j, m] / PBJM[:, j, m].sum()
    nb = pB * pJ_B[:, j] * pM_B[:, m]
    print(f"  {j} {m}   {kesin:.6f}          {nb[1] / nb.sum():.6f}")
# Veriden: kendi sayım kodumuz ile sklearn CategoricalNB (alfa = 1)
rng = np.random.default_rng(2)
egitim, test = ALARM.ornekle(200_000, rng), ALARM.ornekle(200_000, rng)
Xe, ye = egitim[:, [3, 4]], egitim[:, 0]
Xt, yt = test[:, [3, 4]], test[:, 0]
alfa = 1.0
on = np.bincount(ye, minlength=2) / len(ye)                            # sınıf önseli: düzeltmesiz (sklearn gibi)
olas = np.zeros((2, 2, 2))                                             # [öznitelik, sınıf, değer]
for f in range(2):
    for c in range(2):
        say = np.bincount(Xe[ye == c, f], minlength=2)
        olas[f, c] = (say + alfa) / (say.sum() + 2 * alfa)
log_post = np.log(on)[None, :] + sum(np.log(olas[f][:, Xt[:, f]]).T for f in range(2))
bizim = np.exp(log_post - log_post.max(1, keepdims=True))
bizim /= bizim.sum(1, keepdims=True)
sk = CategoricalNB(alpha=alfa).fit(Xe, ye)
print(f"sayım kodu ile CategoricalNB predict_proba: max fark {np.abs(bizim - sk.predict_proba(Xt)).max():.3e}")
kesin_test = (PBJM[1] / PBJM.sum(axis=0))[Xt[:, 0], Xt[:, 1]]
nb_test = bizim[:, 1]


def log_kayip(p, y):
    p = np.clip(p, 1e-15, 1 - 1e-15)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


print(f"test log-kaybı (N = {len(yt)}, B=1 sayısı {yt.sum()}): kesin posterior {log_kayip(kesin_test, yt):.6f},"
      f" naif Bayes {log_kayip(nb_test, yt):.6f}")

# ================================================================= 8. Markov rastgele alanı
print("\n=== 8. Markov rastgele alanı ===")
psi = np.array([[2.0, 1.0], [1.0, 2.0]])
Z3 = sum(psi[a, b] * psi[b, c] for a, b, c in itertools.product((0, 1), repeat=3))
print(f"zincir x1 - x2 - x3, psi = [[2,1],[1,2]]: Z = {Z3:.1f}, p(0,0,0) = {psi[0, 0] ** 2 / Z3:.6f},"
      f" p(0,1,0) = {psi[0, 1] * psi[1, 0] / Z3:.6f}")
# Dört düğümlü döngü x1 - x2 - x3 - x4 - x1; Ising enerjisi E = -beta sum s_i s_j - h sum s_i, s = 2x - 1
rng = np.random.default_rng(3)
KENAR = [(0, 1), (1, 2), (2, 3), (3, 0)]
beta, h = rng.uniform(0.2, 1.0, size=4), rng.uniform(-0.5, 0.5, size=4)
Pm = np.zeros([2] * 4)
for x in itertools.product((0, 1), repeat=4):
    s = 2 * np.array(x) - 1
    enerji = -sum(beta[k] * s[i] * s[j] for k, (i, j) in enumerate(KENAR)) - h @ s
    Pm[x] = np.exp(-enerji)                                             # (8.41): psi = exp(-E)
Zm = Pm.sum()
Pm /= Zm
SM = ["x1", "x2", "x3", "x4"]
print(f"döngü x1-x2-x3-x4-x1: Z = {Zm:.6f} (16 durumun toplamı)")
print(f"  x1 ⊥ x3 | x2,x4 : sapma {ki_sapma(Pm, SM, ['x1'], ['x3'], ['x2', 'x4']):.3e}")
print(f"  x2 ⊥ x4 | x1,x3 : sapma {ki_sapma(Pm, SM, ['x2'], ['x4'], ['x1', 'x3']):.3e}")
print(f"  x1 ⊥ x3 (koşulsuz): sapma {ki_sapma(Pm, SM, ['x1'], ['x3'], []):.3e}")
print(f"  x1 ⊥ x3 | x2     : sapma {ki_sapma(Pm, SM, ['x1'], ['x3'], ['x2']):.3e}")


def mobius(Pt):
    """Hammersley-Clifford ispatındaki yapı: phi_S(x_S) = sum_{U ⊆ S} (-1)^{|S|-|U|} ln p(x_U, 0_geri).
    ln p(x) = sum_S phi_S(x_S). phi_S sıfır değilse S kümesi bir etkileşim taşır."""
    n = Pt.ndim
    lnP = np.log(Pt)
    sonuc = {}
    for r in range(1, n + 1):
        for Sk in itertools.combinations(range(n), r):
            en_buyuk = 0.0
            for xS in itertools.product((0, 1), repeat=r):
                phi = 0.0
                for q in range(r + 1):
                    for U in itertools.combinations(range(r), q):
                        x = [0] * n
                        for u in U:
                            x[Sk[u]] = xS[u]
                        phi += (-1) ** (r - q) * lnP[tuple(x)]
                en_buyuk = max(en_buyuk, abs(phi))
            sonuc[Sk] = en_buyuk
    return sonuc


kliks = {(0,), (1,), (2,), (3,), (0, 1), (1, 2), (2, 3), (0, 3)}
for ad, Pt in (("döngü MRF'si", Pm), ("rastgele pozitif dağılım", rng.dirichlet(np.ones(16)).reshape([2] * 4))):
    phi = mobius(Pt)
    klik_disi = max(v for k, v in phi.items() if k not in kliks)
    klik = max(v for k, v in phi.items() if k in kliks and len(k) == 2)
    print(f"  Möbius ({ad}): klik dışı max |phi_S| = {klik_disi:.3e}, kenar klikleri max |phi_S| = {klik:.3e}")
# Ahlâklama: alarm ağı -> ahlâki çizge; potansiyel = KOT çarpımı, Z = 1
kenarlar = set()
for d in S:
    for e in ALARM.ebeveyn[d]:
        kenarlar.add(frozenset((d, e)))
    for e1, e2 in itertools.combinations(ALARM.ebeveyn[d], 2):
        kenarlar.add(frozenset((e1, e2)))                              # ebeveynleri "evlendir"
print("ahlâki çizge kenarları:", sorted("-".join(sorted(k)) for k in kenarlar))
# klik {B,E,A}: psi = p(B)p(E)p(A|B,E); {A,J}: p(J|A); {A,M}: p(M|A)
psi_BEA = marjinal(P, S, ["B", "E", "A"])                              # p(B)p(E)p(A|B,E) = p(B,E,A)
pA = psi_BEA.sum(axis=(0, 1))
psi_AJ = marjinal(P, S, ["A", "J"]) / pA[:, None]                      # p(J|A)
psi_AM = marjinal(P, S, ["A", "M"]) / pA[:, None]                      # p(M|A)
Pmoral = psi_BEA[:, :, :, None, None] * psi_AJ[None, None, :, :, None] * psi_AM[None, None, :, None, :]
print(f"  potansiyel çarpımının toplamı Z = {Pmoral.sum():.15f}; max |fark| = {np.abs(Pmoral - P).max():.3e}")
AHLAKI = {d: set() for d in S}
for k in kenarlar:
    a, b = tuple(k)
    AHLAKI[a].add(b)
    AHLAKI[b].add(a)


def ayrik_yonsuz(komsu, X, Y, Z):
    """Yönsüz çizgede ayrılma: Z'yi sil, X'ten Y'ye yol var mı (PRML §8.3.1)."""
    gorulen, yigin = set(X), list(X)
    while yigin:
        d = yigin.pop()
        for k in komsu[d]:
            if k not in gorulen and k not in Z:
                gorulen.add(k)
                yigin.append(k)
    return not (gorulen & set(Y))


print(f"  B ⊥ E: Bayes ağında d-ayrık = {d_ayrik(ALARM, ['B'], ['E'], [])}, ahlâki çizgede ayrık = {ayrik_yonsuz(AHLAKI, ['B'], ['E'], set())}")

# ================================================================= 9. Faktör grafiği
print("\n=== 9. Faktör grafiği ===")


def faktor_grafi(faktorler, degiskenler):
    kenar = sum(len(v) for v in faktorler.values())
    dugum = len(faktorler) + len(degiskenler)
    # Bağlı mı? (iki parçalı çizgede genişlik öncelikli arama)
    komsu = {d: set() for d in list(faktorler) + list(degiskenler)}
    for f, vs in faktorler.items():
        for v in vs:
            komsu[f].add(v)
            komsu[v].add(f)
    gorulen, yigin = {degiskenler[0]}, [degiskenler[0]]
    while yigin:
        d = yigin.pop()
        for k in komsu[d]:
            if k not in gorulen:
                gorulen.add(k)
                yigin.append(k)
    bagli = len(gorulen) == dugum
    return dugum, kenar, bagli and kenar == dugum - 1


FG_BN = {"f_B": ["B"], "f_E": ["E"], "f_A": ["A", "B", "E"], "f_J": ["J", "A"], "f_M": ["M", "A"]}
d_, k_, agac = faktor_grafi(FG_BN, list(S))
print(f"alarm ağından: {d_} düğüm, {k_} kenar, ağaç mı = {agac}")
FG_MRF = {f"f_{i + 1}{j + 1}": [SM[i], SM[j]] for i, j in KENAR}
d_, k_, agac = faktor_grafi(FG_MRF, SM)
print(f"döngü MRF'sinden (kenar faktörleri): {d_} düğüm, {k_} kenar, ağaç mı = {agac}")
# Ahlâki çizgedeki B-E-A üçgeni döngüdür; faktör grafiğinde değildir.
print(f"ahlâki çizge: {len(S)} düğüm, {len(kenarlar)} kenar (ağaç için {len(S) - 1} olmalı)")
# Faktör çarpımı = birleşik tablo
fB = np.array([1 - 0.001, 0.001]); fE = np.array([1 - 0.002, 0.002])
fA = np.stack([1 - ALARM.kpt["A"], ALARM.kpt["A"]], axis=-1)           # [b, e, a]
fJ = np.stack([1 - ALARM.kpt["J"], ALARM.kpt["J"]], axis=-1)           # [a, j]
fM = np.stack([1 - ALARM.kpt["M"], ALARM.kpt["M"]], axis=-1)           # [a, m]
carpim = np.einsum("b,e,bea,aj,am->beajm", fB, fE, fA, fJ, fM)
print(f"faktör çarpımı ile birleşik tablo: max |fark| = {np.abs(carpim - P).max():.3e}")

# ================================================================= 10. Ok nedensellik değildir
print("\n=== 10. Ok nedensellik değildir ===")


def en_kucuk_imap(Pt, sira_eski, sira_yeni, esik=ESIK_BAGIMSIZ):
    """Yeni sırada her düğüme, öncüllerinden en küçük ebeveyn kümesini seç:
    x_i ⊥ (öncüller \\ U) | U sayısal olarak sağlanıyorsa U yeterlidir (PML1 3.103)."""
    ebeveyn = {}
    for i, d in enumerate(sira_yeni):
        onculler = sira_yeni[:i]
        for r in range(len(onculler) + 1):
            bulundu = None
            for U in itertools.combinations(onculler, r):
                geri = [x for x in onculler if x not in U]
                if not geri or ki_sapma(Pt, sira_eski, [d], geri, list(U)) < esik:
                    bulundu = list(U)
                    break
            if bulundu is not None:
                ebeveyn[d] = bulundu
                break
    return ebeveyn


YENI = list("MJABE")
eb_yeni = en_kucuk_imap(P, S, YENI)
print("sıra M, J, A, B, E için en küçük ebeveyn kümeleri:", eb_yeni)
kpt_yeni = {}
for d in YENI:
    eb = eb_yeni[d]
    ortak = marjinal(P, S, eb + [d])
    kpt_yeni[d] = (ortak[..., 1] / ortak.sum(axis=-1)) if eb else float(ortak[1])
AG_YENI = BayesAgi(YENI, eb_yeni, kpt_yeni)
Pyeni = AG_YENI.birlesik()                                             # eksenler M, J, A, B, E
Pyeni = np.transpose(Pyeni, [YENI.index(d) for d in S])                # B, E, A, J, M sırasına çevir
print(f"parametre sayısı: nedensel sıra {ALARM.parametre_sayisi()}, ters sıra {AG_YENI.parametre_sayisi()};"
      f" iki ağın birleşik tablosu max |fark| = {np.abs(Pyeni - P).max():.3e}")
# Markov denkliği: zincir, ters zincir ve çatal aynı d-ayrılma sonuçlarını verir; çarpışan vermez.
iskelet = {"a -> c -> b": {"c": ["a"], "b": ["c"]}, "a <- c <- b": {"c": ["b"], "a": ["c"]},
           "a <- c -> b": {"a": ["c"], "b": ["c"]}, "a -> c <- b": {"c": ["a", "b"]}}
for ad, eb in iskelet.items():
    ag = BayesAgi("abc", eb, rastgele_kpt(eb, "abc", rng))     # yalnız yapı kullanılır
    print(f"  {ad}: a⊥b = {d_ayrik(ag, ['a'], ['b'], [])!s:5s}  a⊥b|c = {d_ayrik(ag, ['a'], ['b'], ['c'])!s:5s}")
# Zincir a -> c -> b ile üretilen tabloyu ters zincir b -> c -> a ile tam yaz
eb = {"c": ["a"], "b": ["c"]}
ZN = BayesAgi("acb", eb, rastgele_kpt(eb, "acb", rng))
Pz = ZN.birlesik()                                                     # [a, c, b]
pb = Pz.sum(axis=(0, 1))
pc_b = Pz.sum(axis=0) / pb[None, :]                                    # [c, b] = p(c | b)
pa_c = Pz.sum(axis=2) / Pz.sum(axis=(0, 2))[None, :]                   # [a, c] = p(a | c)
Pters = pb[None, None, :] * pc_b[None, :, :] * pa_c[:, :, None]
print(f"  a -> c -> b tablosu, b -> c -> a çarpanlarıyla: max |fark| = {np.abs(Pters - Pz).max():.3e}")

print("\nPNG:", "0019_mle_dirichlet.png")
print(f"süre: {time.perf_counter() - BASLA:.1f} sn")
