"""Ders 0001 — Dil modelleme ve n-gram modelleri.

Bölümler:
  1. Elle örnek: üç kelimelik derlemde bigram sayımı, MLE, Laplace, add-k,
     ara değerleme, Kneser-Ney, stupid backoff, indirimli geri çekilme,
     perplexity, örnekleme.
  2. Lagrange sonucu: sayım oranı log-olabilirliği en büyük yapar (rastgele rakipler).
  3. TinyShakespeare: karakter düzeyi unigram/bigram/trigram; MLE, Laplace,
     add-k, ara değerleme, Kneser-Ney; düzgün modelin perplexity'si = |V|.
  4. Seyreklik ve n'nin etkisi (n = 1..6): tablo büyümesi, görülmemiş bağlam.
  5. Metin üretimi (bigram ve trigram).
  6. Türkçe metin: karakter ve bayt düzeyi model; token başına perplexity
     ile bayt başına bit karşılaştırması.
  7. Bigram'ı tek katmanlı sinir ağı olarak gradyan inişiyle eğitme;
     sayım çözümüne yakınsama.
  8. Gömme + MLP dil modeli (Bengio tarzı), aynı bağlam uzunluğundaki n-gram ile.

Çalıştırma (yalnız CPU, ~1-2 dakika):
  asama-7\\.venv-gpu\\Scripts\\python.exe asama-7\\kod\\0001_ngram_dil_modeli.py
"""
import math
import os
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

KOD = Path(__file__).resolve().parent
VERI = KOD.parent / "veri"
CIKTI = KOD / "cikti"
TS_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


# ---------------------------------------------------------------- veri
def tinyshakespeare():
    """Ham dosyayı veri/ altında arar; yoksa indirir (geçici adla, sonra yeniden adlandırır)."""
    yol = VERI / "tinyshakespeare.txt"
    if not yol.exists():
        VERI.mkdir(parents=True, exist_ok=True)
        gecici = VERI / "0001_tinyshakespeare.indiriliyor"
        urllib.request.urlretrieve(TS_URL, gecici)
        os.replace(gecici, yol)
    return yol.read_text(encoding="utf-8")


def turkce_metin(hedef=600_000):
    """HF wikimedia/wikipedia 20231101.tr akışından ilk ~600 bin karakter; veri/ altına önbellek."""
    yol = VERI / "0001_trwiki.txt"
    if not yol.exists():
        from datasets import load_dataset
        ds = load_dataset("wikimedia/wikipedia", "20231101.tr", split="train", streaming=True)
        parca, n = [], 0
        for ornek in ds:
            parca.append(ornek["text"])
            n += len(ornek["text"])
            if n >= hedef:
                break
        yol.write_text("\n\n".join(parca)[:hedef], encoding="utf-8")
    return yol.read_text(encoding="utf-8")


# ---------------------------------------------------------------- n-gram sayımı
def ngram_say(metin, n):
    """Metindeki bütün n-gram'ların sayısı (anahtar: n karakterlik dizgi)."""
    return Counter(metin[i:i + n] for i in range(len(metin) - n + 1))


def baglam_toplami(tablo):
    """c(u) = sum_w c(u w): bağlamın kaç kez bir karakterle devam ettiği (SLP3 Denk. 3.10)."""
    tot, takip = Counter(), Counter()
    for g, c in tablo.items():
        tot[g[:-1]] += c
        takip[g[:-1]] += 1            # N1+(u .): u'dan sonra gelen farklı karakter sayısı
    return tot, takip


class AddK:
    """n-gram, add-k yumuşatma: (c(u w) + k) / (c(u) + k |V|). k = 0 MLE'dir (SLP3 Denk. 3.12, 3.28)."""
    def __init__(self, egitim, n, V, k):
        self.n, self.V, self.k = n, V, k
        self.tab = ngram_say(egitim, n)
        self.tot, _ = baglam_toplami(self.tab)

    def p(self, u, w):
        u = u[len(u) - (self.n - 1):] if self.n > 1 else ""
        pay = self.tab.get(u + w, 0) + self.k
        payda = self.tot.get(u, 0) + self.k * self.V
        return pay / payda if payda > 0 else 1.0 / self.V   # bağlam hiç görülmediyse (yalnız k=0'da) düzgün


class AraDeger:
    """Doğrusal ara değerleme (SLP3 Denk. 3.29): sum_m lam_m P_ML(w | son m-1 karakter).
    Görülmemiş bağlamın ağırlığı bir alt mertebeye aktarılır; böylece toplam yine 1'dir."""
    def __init__(self, egitim, n, V, lam):
        assert abs(sum(lam) - 1) < 1e-12 and len(lam) == n
        self.n, self.V, self.lam = n, V, lam
        self.tab = [None] + [ngram_say(egitim, m) for m in range(1, n + 1)]
        self.tot = [None] + [baglam_toplami(self.tab[m])[0] for m in range(1, n + 1)]

    def p(self, u, w):
        toplam, aktar = 0.0, 0.0
        for m in range(self.n, 0, -1):            # yüksek mertebeden alçağa
            lam = self.lam[m - 1] + aktar
            b = u[len(u) - (m - 1):] if m > 1 else ""
            c_u = self.tot[m].get(b, 0)
            if c_u == 0:
                aktar = lam                        # bu mertebenin ağırlığı alta geçer
                continue
            aktar = 0.0
            toplam += lam * self.tab[m].get(b + w, 0) / c_u
        return toplam


class KneserNey:
    """Ara değerlemeli Kneser-Ney (Chen-Goodman biçimi), sabit indirim d.
    En üst mertebe ham sayım, alt mertebeler devam sayımı N1+(. g) kullanır; taban düzgün 1/|V|."""
    def __init__(self, egitim, n, V, d=0.75):
        self.n, self.V, self.d = n, V, d
        ham = [None] + [ngram_say(egitim, m) for m in range(1, n + 1)]
        self.T = [None] * (n + 1)
        self.T[n] = ham[n]
        for m in range(1, n):
            dev = Counter()
            for g in ham[m + 1]:
                dev[g[1:]] += 1                    # g[1:]'nin farklı sol komşu sayısı
            self.T[m] = dev
        self.tot, self.takip = [None] * (n + 1), [None] * (n + 1)
        for m in range(1, n + 1):
            self.tot[m], self.takip[m] = baglam_toplami(self.T[m])

    def _p(self, m, u, w):
        if m == 0:
            return 1.0 / self.V
        b = u[len(u) - (m - 1):] if m > 1 else ""
        c_u = self.tot[m].get(b, 0)
        alt = self._p(m - 1, u, w)
        if c_u == 0:
            return alt
        ust = max(self.T[m].get(b + w, 0) - self.d, 0.0) / c_u
        lam = self.d * self.takip[m][b] / c_u     # indirimle boşalan kütle
        return ust + lam * alt

    def p(self, u, w):
        return self._p(self.n, u, w)


def ortalama_nll(model, metin, bas):
    """-(1/N) sum ln p(x_t | x_<t), t = bas..len-1. Sıfır olasılık sayısını da döndürür."""
    toplam, sifir = 0.0, 0
    for t in range(bas, len(metin)):
        p = model.p(metin[t - bas:t], metin[t])
        if p <= 0.0:
            sifir += 1
            continue
        toplam -= math.log(p)
    N = len(metin) - bas
    return (math.inf if sifir else toplam / N), sifir, N


def dagilim(model, u, sozluk):
    return np.array([model.p(u, w) for w in sozluk])


# ---------------------------------------------------------------- yardımcı
def baslik(s):
    print(f"\n=== {s} ===")


def elle_ornek():
    baslik("1. Elle örnek: derlem .aba. .ab. .bba.")
    kelimeler = ["aba", "ab", "bba"]
    S = [".", "a", "b"]
    ciftler = Counter()
    for k in kelimeler:
        s = "." + k + "."
        for i in range(len(s) - 1):
            ciftler[(s[i], s[i + 1])] += 1
    C = np.array([[ciftler[(u, w)] for w in S] for u in S], dtype=float)
    print("sayım matrisi C[u, w] (satır u = önceki, sütun w = sonraki; sıra . a b):")
    print(C.astype(int))
    cu = C.sum(1)
    print("c(u) =", cu.astype(int))
    P_mle = C / cu[:, None]
    np.set_printoptions(precision=6, suppress=True)
    print("MLE P(w|u):\n", P_mle)
    P_lap = (C + 1) / (cu[:, None] + 3)
    print("Laplace P(w|u):\n", P_lap)
    P_k = (C + 0.5) / (cu[:, None] + 0.5 * 3)
    print("add-k (k=0.5) P(w|u):\n", P_k)
    hedef = Counter(w for (u, w), c in ciftler.items() for _ in range(c))
    P1 = np.array([hedef[w] for w in S], float) / sum(hedef.values())
    print("unigram P(w) (hedef sayımı", [hedef[w] for w in S], "):", P1)
    lam = 0.7
    P_int = lam * P_mle + (1 - lam) * P1[None, :]
    print("ara değerleme 0.7*bigram + 0.3*unigram:\n", P_int)
    # Kneser-Ney (bigram, d = 0.75)
    d = 0.75
    sol = np.array([(C[:, j] > 0).sum() for j in range(3)], float)   # N1+(. w)
    Pcont = sol / (C > 0).sum()
    takip = (C > 0).sum(1)
    P_kn = np.maximum(C - d, 0) / cu[:, None] + (d * takip / cu)[:, None] * Pcont[None, :]
    print("N1+(. w) =", sol.astype(int), " N1+(..) =", int((C > 0).sum()), " P_cont =", Pcont)
    print("lambda(u) = d*N1+(u .)/c(u) =", d * takip / cu)
    print("Kneser-Ney P(w|u):\n", P_kn)
    print("satır toplamları (MLE, Laplace, add-k, ara, KN):",
          [np.allclose(M.sum(1), 1) for M in (P_mle, P_lap, P_k, P_int, P_kn)])
    # stupid backoff skoru: a'dan sonra a görülmedi -> 0.4 * c(a)/N
    sb_aa = 0.4 * P1[1]
    sb_satir = np.where(C[1] > 0, P_mle[1], 0.4 * P1)
    print(f"stupid backoff S(a|a) = 0.4*P(a) = {sb_aa:.6f}; S(.|a) satır toplamı = {sb_satir.sum():.6f}")
    # indirimli (Katz tipi) geri çekilme, d = 0.75, alt mertebe unigram P1
    bos = ((C == 0) * P1[None, :]).sum(1)                    # görülmemiş devamların alt mertebe kütlesi
    alfa = np.divide(d * takip / cu, bos, out=np.zeros(3), where=bos > 0)
    P_bo = np.where(C > 0, (C - d) / cu[:, None], alfa[:, None] * P1[None, :])
    P_bo[bos == 0] = P_mle[bos == 0]                         # görülmemiş devam yoksa indirim yapılmaz
    print("Katz tipi geri çekilme: alfa(u) =", alfa, " P(w|a) =", P_bo[1], " satır toplamları =", P_bo.sum(1))

    ix = {c: i for i, c in enumerate(S)}
    for test in ["ab", "aab"]:
        s = "." + test + "."
        for ad, P in (("MLE", P_mle), ("Laplace", P_lap), ("KN", P_kn)):
            ps = [P[ix[s[i]], ix[s[i + 1]]] for i in range(len(s) - 1)]
            N = len(ps)
            prod = float(np.prod(ps))
            ppl = math.inf if prod == 0 else prod ** (-1 / N)
            print(f"  test .{test}. {ad:8s} olasılıklar={np.round(ps, 6).tolist()} çarpım={prod:.6f} N={N} PPL={ppl:.6f}")
    ppl_duz = ((1 / 3) ** 4) ** (-1 / 4)
    print(f"  düzgün model (1/3) .aab. PPL = {ppl_duz:.6f}")
    # örnekleme: ters CDF ile, verilen u sayılarıyla
    u_say = [0.81, 0.40, 0.66, 0.95]
    durum, uretim = ".", ""
    for u in u_say:
        cdf = np.cumsum(P_lap[ix[durum]])
        j = int(np.searchsorted(cdf, u, side="right"))
        print(f"  örnek: bağlam '{durum}' CDF={np.round(cdf, 6).tolist()} u={u} -> '{S[j]}'")
        durum = S[j]
        if durum == ".":
            break
        uretim += durum
    print("  üretilen kelime:", repr(uretim))
    return P_mle, C


def lagrange_dogrula(C):
    baslik("2. Lagrange sonucu: sayım oranı en büyük log-olabilirliği verir")
    rng = np.random.default_rng(0)
    c = C[0]                                  # bağlam '.': sayımlar (0, 2, 1), sıra . a b
    p_hat = c / c.sum()
    ll = lambda p: float(np.sum(np.where(c > 0, c * np.log(np.where(c > 0, p, 1.0)), 0.0)))
    en_iyi_rakip = max(ll(q) for q in rng.dirichlet(np.ones(3), size=100_000))
    print(f"bağlam '.': c = {c.astype(int)}, p_hat = {np.round(p_hat, 6)}, logL(p_hat) = {ll(p_hat):.6f}")
    print(f"100000 rastgele dağılımın en iyisi logL = {en_iyi_rakip:.6f}  (p_hat'i geçen: {en_iyi_rakip > ll(p_hat)})")


def shakespeare_bolumu(metin):
    baslik("3. TinyShakespeare, karakter düzeyi")
    sozluk = sorted(set(metin))
    V = len(sozluk)
    n = len(metin)
    a, b = int(0.8 * n), int(0.9 * n)
    egit, gel, test = metin[:a], metin[a:b], metin[b:]
    print(f"karakter: {n}, |V| = {V}, eğitim/geliştirme/test = {len(egit)}/{len(gel)}/{len(test)}")
    print(f"UTF-8 bayt / karakter (test) = {len(test.encode('utf-8')) / len(test):.4f}")
    BAS = 5                                   # her model aynı hedeflerde ölçülür: t >= 5

    class Duz:
        def p(self, u, w):
            return 1.0 / V
    sonuc = {}

    def olc(ad, model, kume=test):
        nll, sifir, N = ortalama_nll(model, kume, BAS)
        sonuc[ad] = nll
        ppl = math.exp(nll) if nll < math.inf else math.inf
        bpc = nll / math.log(2)
        print(f"  {ad:34s} NLL={nll:.4f} nat  PPL={ppl:9.4f}  bit/karakter={bpc:.4f}  sıfır olasılık={sifir}  (N={N})")
        return nll

    olc("düzgün 1/|V|", Duz())
    print(f"  ln|V| = {math.log(V):.4f}, |V| = {V}")
    olc("unigram MLE", AddK(egit, 1, V, 0.0))
    olc("bigram MLE", AddK(egit, 2, V, 0.0))
    olc("bigram Laplace (k=1)", AddK(egit, 2, V, 1.0))
    olc("trigram MLE", AddK(egit, 3, V, 0.0))
    olc("trigram Laplace (k=1)", AddK(egit, 3, V, 1.0))
    # add-k: k geliştirme kümesinde seçilir
    for nn in (2, 3):
        kler = [1.0, 0.3, 0.1, 0.03, 0.01, 0.003]
        dev = [(ortalama_nll(AddK(egit, nn, V, k), gel, BAS)[0], k) for k in kler]
        print(f"  n={nn} add-k geliştirme NLL:", ", ".join(f"k={k}:{v:.4f}" for v, k in dev))
        k_iyi = min(dev)[1]
        olc(f"{'bi' if nn == 2 else 'tri'}gram add-k (k={k_iyi})", AddK(egit, nn, V, k_iyi))
    # ara değerleme: lambda ızgarası geliştirmede
    izgara = [(l1, l2, round(1 - l1 - l2, 2)) for l1 in (0.01, 0.05, 0.1, 0.2)
              for l2 in (0.1, 0.2, 0.3, 0.4) if 1 - l1 - l2 > 0]
    dev = []
    for lam in izgara:
        dev.append((ortalama_nll(AraDeger(egit, 3, V, lam), gel, BAS)[0], lam))
    nll_iyi, lam_iyi = min(dev)
    print(f"  ara değerleme en iyi (lam1, lam2, lam3) = {lam_iyi} (geliştirme NLL {nll_iyi:.4f})")
    olc(f"trigram ara değerleme {lam_iyi}", AraDeger(egit, 3, V, lam_iyi))
    olc("bigram Kneser-Ney (d=0.75)", KneserNey(egit, 2, V))
    kn3 = KneserNey(egit, 3, V)
    olc("trigram Kneser-Ney (d=0.75)", kn3)
    # normalizasyon denetimi
    rng = np.random.default_rng(0)
    baglamlar = [test[i:i + 2] for i in rng.integers(0, len(test) - 2, 5)] + ["Qz", "\n\n"]
    for ad, m in (("ara değerleme", AraDeger(egit, 3, V, lam_iyi)), ("Kneser-Ney", kn3),
                  ("add-k", AddK(egit, 3, V, 0.1))):
        toplamlar = [dagilim(m, u, sozluk).sum() for u in baglamlar]
        print(f"  {ad}: 7 bağlamda sum_w P(w|u) en büyük |1 - toplam| = {max(abs(1 - s) for s in toplamlar):.2e}")
    sb = AraDeger(egit, 3, V, (0, 0, 1))
    # stupid backoff skorları toplamı (dağılım değil)
    tab3, tab2, tab1 = sb.tab[3], sb.tab[2], sb.tab[1]
    tot3, tot2 = sb.tot[3], sb.tot[2]
    def sb_skor(u, w):
        if tab3.get(u + w, 0) > 0:
            return tab3[u + w] / tot3[u]
        if tab2.get(u[-1] + w, 0) > 0:
            return 0.4 * tab2[u[-1] + w] / tot2[u[-1]]
        return 0.16 * tab1[w] / len(egit)
    print("  stupid backoff skor toplamı, bağlam 'th' ve 'Qz':",
          f"{sum(sb_skor('th', w) for w in sozluk):.4f}", f"{sum(sb_skor('Qz', w) for w in sozluk):.4f}")
    return egit, gel, test, sozluk, V, kn3, sonuc


def seyreklik_bolumu(egit, gel, test, V):
    baslik("4. Seyreklik: n = 1..6")
    BAS = 5
    satir = []
    for n in range(1, 7):
        tab = ngram_say(egit, n)
        tot, _ = baglam_toplami(tab)
        test_ng = [test[t - n + 1:t + 1] for t in range(BAS, len(test))]
        gorulmemis = sum(1 for g in test_ng if g not in tab) / len(test_ng)
        baglamsiz = sum(1 for g in test_ng if g[:-1] not in tot) / len(test_ng) if n > 1 else 0.0
        egit_nll = ortalama_nll(AddK(egit, n, V, 0.0), egit, BAS)[0]
        kler = [1.0, 0.1, 0.01, 0.001]
        k_iyi = min((ortalama_nll(AddK(egit, n, V, k), gel, BAS)[0], k) for k in kler)[1]
        addk_nll = ortalama_nll(AddK(egit, n, V, k_iyi), test, BAS)[0]
        kn_nll = ortalama_nll(KneserNey(egit, n, V), test, BAS)[0]
        satir.append((n, len(tab), V ** n, gorulmemis, baglamsiz, egit_nll, k_iyi, addk_nll, kn_nll))
        print(f"  n={n}: farklı n-gram={len(tab):7d}  |V|^n={V ** n:.3e}  doluluk={len(tab) / V ** n:.2e}  "
              f"testte görülmemiş n-gram=%{100 * gorulmemis:5.2f}  görülmemiş bağlam=%{100 * baglamsiz:5.2f}  "
              f"eğitim PPL(MLE)={math.exp(egit_nll):6.3f}  test PPL add-k(k={k_iyi})={math.exp(addk_nll):6.3f}  "
              f"test PPL KN={math.exp(kn_nll):6.3f}")
    S = np.array(satir, dtype=float)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].semilogy(S[:, 0], S[:, 2], "o--", label="olası n-gram |V|^n")
    ax[0].semilogy(S[:, 0], S[:, 1], "o-", label="eğitimde görülen farklı n-gram")
    ax[0].set_xlabel("n"); ax[0].set_ylabel("sayı (log)"); ax[0].legend(); ax[0].grid(alpha=.3)
    ax0b = ax[0].twinx()
    ax0b.plot(S[:, 0], 100 * S[:, 3], "s:", color="C3", label="testte görülmemiş n-gram (%)")
    ax0b.set_ylabel("görülmemiş (%)", color="C3"); ax0b.legend(loc="lower right")
    ax[0].set_title("Tablo büyümesi ve seyreklik")
    ax[1].plot(S[:, 0], np.exp(S[:, 5]), "o-", label="eğitim PPL (MLE)")
    ax[1].plot(S[:, 0], np.exp(S[:, 7]), "s-", label="test PPL (add-k, k geliştirmede)")
    ax[1].plot(S[:, 0], np.exp(S[:, 8]), "^-", label="test PPL (Kneser-Ney)")
    ax[1].set_xlabel("n"); ax[1].set_ylabel("perplexity"); ax[1].set_yscale("log")
    ax[1].legend(); ax[1].grid(alpha=.3); ax[1].set_title("Eğitim ve test perplexity'si")
    fig.tight_layout()
    fig.savefig(CIKTI / "0001_seyreklik_ve_ppl.png", dpi=120)
    plt.close(fig)
    return satir


def ornekle(model, sozluk, bas, uzunluk, rng):
    """Ters CDF ile örnekleme (SLP3 §3.4): u ~ U(0,1), CDF'de u'yu aşan ilk karakter."""
    metin = bas
    for _ in range(uzunluk):
        p = dagilim(model, metin[-2:], sozluk)
        cdf = np.cumsum(p)
        j = min(int(np.searchsorted(cdf, rng.random() * cdf[-1], side="right")), len(sozluk) - 1)
        metin += sozluk[j]
    return metin


def turkce_bolumu():
    baslik("6. Türkçe metin: karakter ve bayt düzeyi model")
    metin = turkce_metin()
    a = int(0.9 * len(metin))
    egit, test = metin[:a], metin[a:]
    egit_b = egit.encode("utf-8").decode("latin-1")   # her bayt tek karakter olur
    test_b = test.encode("utf-8").decode("latin-1")
    nbayt = len(test.encode("utf-8"))
    print(f"test: {len(test)} karakter, {nbayt} bayt, bayt/karakter = {nbayt / len(test):.4f}")
    Vc = len(set(metin))
    Vb = 256
    for ad, e, t, V in (("karakter", egit, test, Vc), ("bayt", egit_b, test_b, Vb)):
        for n in (2, 3):
            m = KneserNey(e, n, V)
            nll, _, N = ortalama_nll(m, "\n\n" + t, 2)    # başa iki satır sonu: her test token'ı tahmin edilir
            bit_toplam = nll * N / math.log(2)
            print(f"  {ad:8s} |V|={V:4d} n={n}: token sayısı={N}  token başına PPL={math.exp(nll):7.3f}  "
                  f"bit/token={nll / math.log(2):.4f}  bayt başına bit={bit_toplam / nbayt:.4f}")


def noral_bigram(egit, test, sozluk, V):
    baslik("7. Bigram = tek katmanlı sinir ağı, gradyan inişi")
    torch.manual_seed(0)
    ix = {c: i for i, c in enumerate(sozluk)}
    x = torch.tensor([ix[c] for c in egit[:-1]])
    y = torch.tensor([ix[c] for c in egit[1:]])
    N = len(y)
    C = torch.zeros(V, V, dtype=torch.float64)
    C.index_put_((x, y), torch.ones(N, dtype=torch.float64), accumulate=True)
    n_u = C.sum(1)
    P_mle = C / n_u[:, None]
    logP = torch.where(C > 0, torch.log(P_mle.clamp_min(1e-300)), torch.zeros_like(P_mle))
    nll_mle = float(-(C * logP).sum() / N)
    print(f"bigram çifti N = {N}; sayım çözümünün eğitim NLL'i = {nll_mle:.6f}")
    en_sik = float(n_u.max() / N)
    print(f"en sık bağlam '{sozluk[int(n_u.argmax())]}' payı n_u/N = {en_sik:.4f}; güvenli adım sınırı 2/(0.5*max n_u/N) = {4 / en_sik:.1f}")

    W = torch.zeros(V, V, dtype=torch.float64, requires_grad=True)

    def kayip_cift(W):        # tanımdaki hâl: one-hot girdi @ W, her çift için çapraz entropi
        top = 0.0
        for s in range(0, N, 200_000):
            xo = F.one_hot(x[s:s + 200_000], V).double()
            top += F.cross_entropy(xo @ W, y[s:s + 200_000], reduction="sum")
        return top / N

    def kayip_sayim(W):       # aynı kayıp, yeterli istatistik C ile: -(1/N) sum C * log_softmax(W)
        return -(C * torch.log_softmax(W, dim=1)).sum() / N

    with torch.no_grad():
        print(f"W = 0: çift kaybı = {float(kayip_cift(W)):.6f}, sayım kaybı = {float(kayip_sayim(W)):.6f}, "
              f"ln|V| = {math.log(V):.6f}")
    eta, adim = 20.0, 50_000
    kayit = []
    for t in range(1, adim + 1):
        L = kayip_sayim(W)
        W.grad = None
        L.backward()
        with torch.no_grad():
            W -= eta * W.grad
        Ld = L.item()
        if t < 100 or t % 100 == 0:
            kayit.append((t, Ld - nll_mle))
        if t in (1, 10, 100, 1000, 10_000, 50_000):
            print(f"  adım {t:6d}: kayıp = {Ld:.6f}  fark (kayıp - sayım NLL) = {Ld - nll_mle:.3e}")
    with torch.no_grad():
        P_nn = torch.softmax(W, 1)
        kl_agirlikli = float(((n_u / N)[:, None] * torch.where(C > 0, P_mle * (logP - torch.log(P_nn)),
                                                                torch.zeros_like(P_mle))).sum())
        Lson = float(kayip_sayim(W))
        Lcift = float(kayip_cift(W))
        sik = n_u >= 1000
        fark_sik = float((P_nn[sik] - P_mle[sik]).abs().max())
        fark_tum = float((P_nn - P_mle).abs().max())
        grad_norm = float(torch.linalg.norm(W.grad))
    print(f"son kayıp (sayım) = {Lson:.6f}, (çift, one-hot) = {Lcift:.6f}, fark = {abs(Lson - Lcift):.1e}")
    print(f"kayıp farkı = {Lson - nll_mle:.3e}; sum_u (n_u/N) KL(P_mle_u || P_nn_u) = {kl_agirlikli:.3e}")
    print(f"sık bağlamlar (n_u >= 1000, {int(sik.sum())} satır): en büyük |P_nn - P_mle| = {fark_sik:.2e}")
    print(f"bütün satırlar: en büyük |P_nn - P_mle| = {fark_tum:.2e}; gradyan normu = {grad_norm:.2e}")
    print(f"ölçüt: kayıp farkı < 1e-3 -> {Lson - nll_mle < 1e-3}; sık satır farkı < 1e-2 -> {fark_sik < 1e-2}")
    # test
    xt = torch.tensor([ix[c] for c in test[:-1]]); yt = torch.tensor([ix[c] for c in test[1:]])
    with torch.no_grad():
        nll_t = float(F.cross_entropy(W[xt], yt))
    print(f"sinir ağı bigram test PPL = {math.exp(nll_t):.4f}")
    K = np.array(kayit)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].loglog(K[:, 0], K[:, 1], "-")
    ax[0].set_xlabel("gradyan inişi adımı"); ax[0].set_ylabel("kayıp − sayım çözümü NLL (nat)")
    ax[0].grid(alpha=.3, which="both"); ax[0].set_title("Kayıp farkı = ağırlıklı KL")
    m = (C > 0).numpy()
    renk = np.log10(n_u.numpy())[:, None].repeat(V, 1)[m]
    sc = ax[1].scatter(P_mle.numpy()[m], P_nn.numpy()[m], c=renk, s=6, cmap="viridis")
    ax[1].plot([0, 1], [0, 1], "k--", lw=.8)
    ax[1].set_xlabel("sayım çözümü P(w|u)"); ax[1].set_ylabel("sinir ağı softmax(W)[u, w]")
    ax[1].set_title("50 000 adım sonra olasılıklar")
    fig.colorbar(sc, ax=ax[1], label="log10 n_u (bağlam sıklığı)")
    fig.tight_layout()
    fig.savefig(CIKTI / "0001_noral_bigram.png", dpi=120)
    plt.close(fig)


def mlp_bolumu(egit, gel, test, sozluk, V, kn_sonuc):
    baslik("8. Gömme + MLP dil modeli (Bengio tarzı), bağlam 5 karakter")
    torch.manual_seed(0)
    ix = {c: i for i, c in enumerate(sozluk)}
    B = 5

    def kume(s):
        d = torch.tensor([ix[c] for c in s])
        X = torch.stack([d[i:len(d) - B + i] for i in range(B)], 1)
        return X, d[B:]
    Xe, Ye = kume(egit); Xg, Yg = kume(gel); Xt, Yt = kume(test)
    d_emb, H = 16, 256
    E = torch.randn(V, d_emb) * 0.1
    W1 = torch.randn(B * d_emb, H) * (5 / 3) / math.sqrt(B * d_emb)
    b1 = torch.zeros(H)
    W2 = torch.randn(H, V) * 0.01
    b2 = torch.zeros(V)
    par = [E, W1, b1, W2, b2]
    for p in par:
        p.requires_grad_(True)
    nparam = sum(p.numel() for p in par)
    opt = torch.optim.AdamW(par, lr=3e-3, weight_decay=0.0)

    def ileri(X):
        h = torch.tanh(E[X].view(len(X), -1) @ W1 + b1)
        return h @ W2 + b2
    adim, bs = 8000, 256
    t0 = time.time()
    for t in range(adim):
        j = torch.randint(0, len(Xe), (bs,))
        L = F.cross_entropy(ileri(Xe[j]), Ye[j])
        opt.zero_grad(); L.backward(); opt.step()
        if t == 5000:
            for g in opt.param_groups:
                g["lr"] = 3e-4
    with torch.no_grad():
        nll_g = float(F.cross_entropy(ileri(Xg), Yg))
        nll_t = float(F.cross_entropy(ileri(Xt), Yt))
        nll_e = float(F.cross_entropy(ileri(Xe[:200_000]), Ye[:200_000]))
    print(f"parametre = {nparam}, adım = {adim}, batch = {bs}, süre = {time.time() - t0:.1f} s")
    print(f"MLP eğitim PPL (ilk 200k) = {math.exp(nll_e):.4f}, geliştirme PPL = {math.exp(nll_g):.4f}, "
          f"test PPL = {math.exp(nll_t):.4f}")
    n6, tab6, _, _, _, _, _, _, kn6 = kn_sonuc[5]
    print(f"aynı bağlam: 6-gram Kneser-Ney test PPL = {math.exp(kn6):.4f}, tablo girdisi (farklı 6-gram) = {int(tab6)}")
    for b in (5, 10, 20):
        print(f"  bağlam {b:2d}: MLP parametresi = {V * d_emb + b * d_emb * H + H + H * V + V:7d}   "
              f"olası (b+1)-gram |V|^(b+1) = {float(V) ** (b + 1):.2e}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    CIKTI.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"Python {sys.version.split()[0]}, NumPy {np.__version__}, PyTorch {torch.__version__}, "
          f"Matplotlib {matplotlib.__version__}")
    P_mle, C = elle_ornek()
    lagrange_dogrula(C)
    metin = tinyshakespeare()
    egit, gel, test, sozluk, V, kn3, _ = shakespeare_bolumu(metin)
    satir = seyreklik_bolumu(egit, gel, test, V)
    baslik("5. Metin üretimi (tohum 0)")
    rng = np.random.default_rng(0)
    print("[bigram Laplace]\n" + ornekle(AddK(egit, 2, V, 1.0), sozluk, "\n\n", 200, rng)[2:])
    print("[trigram Kneser-Ney]\n" + ornekle(kn3, sozluk, "\n\n", 200, rng)[2:])
    turkce_bolumu()
    noral_bigram(egit, test, sozluk, V)
    mlp_bolumu(egit, gel, test, sozluk, V, satir)
    print(f"\nPNG: 0001_seyreklik_ve_ppl.png 0001_noral_bigram.png; toplam süre {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
