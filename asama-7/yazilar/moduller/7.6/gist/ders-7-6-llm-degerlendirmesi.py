"""Ders 0023 — LLM değerlendirmesi: ölçütler ve istatistik.

Bölüm A (CPU, saf Python + NumPy): pass@k yansız tahmincisi, tam eşleşme ve token F1, binom güven
aralıkları (Wald, Wilson, Clopper-Pearson), eşli ve eşsiz standart hata (2411.00640 denklem 5-7),
güç analizi (denklem 9-10), Bradley-Terry / Elo, yargıç yanlılığı benzetimi, bulaşma n-gram denetimi.
Bölüm B (GPU): Qwen2.5-0.5B/1.5B-Instruct ile MMLU alt kümesinde çoktan seçmeli puanlama
(harf, seçenek log olasılığı, uzunluk normalizasyonu), az örnekli ve biçim etkisi, perplexity ve
bit/bayt, eşli bootstrap ile iki modelin farkı.
Bölüm C (GPU): GSM8K alt kümesinde n=16 örnekten pass@k, tam eşleşme.

Çalıştırma: python araclar/gpu_calistir.py asama-7/.venv-gpu/Scripts/python.exe -X utf8 -u
            asama-7/kod/0023_degerlendirme.py > asama-7/kod/cikti/0023_cikti.txt
(Yalnız A için: ... 0023_degerlendirme.py A)
"""
import math
import os
import re
import sys
import time
from collections import Counter
from itertools import combinations

import numpy as np

KOK = os.path.dirname(os.path.abspath(__file__))
CIKTI = os.path.join(KOK, "cikti")
os.makedirs(CIKTI, exist_ok=True)
TUR = sys.argv[1] if len(sys.argv) > 1 else "ABC"
Z975 = 1.959964
Z80 = 0.841621


def baslik(s):
    print("\n" + "=" * 78 + "\n" + s + "\n" + "=" * 78)


# ----------------------------------------------------------------------------- A: istatistik


def pass_at_k(n, c, k):
    """Yansız pass@k: 1 - C(n-c, k) / C(n, k). Kararlı çarpım biçimi: 1 - prod_{i=n-c+1}^{n} (1 - k/i)."""
    if n - c < k:
        return 1.0
    return 1.0 - float(np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def pass_at_k_tam(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def pass_at_k_saf(n, c, k):
    """Yanlı 'tak-çalıştır' tahmin: 1 - (1 - c/n)^k."""
    return 1.0 - (1.0 - c / n) ** k


def normalize_yanit(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def tam_esleme(tahmin, hedef):
    return float(normalize_yanit(tahmin) == normalize_yanit(hedef))


def token_f1(tahmin, hedef):
    t, h = normalize_yanit(tahmin).split(), normalize_yanit(hedef).split()
    ortak = sum((Counter(t) & Counter(h)).values())
    if ortak == 0:
        return 0.0
    p, r = ortak / len(t), ortak / len(h)
    return 2 * p * r / (p + r)


def wald(x, n, z=Z975):
    p = x / n
    h = z * math.sqrt(p * (1 - p) / n)
    return p - h, p + h


def wilson(x, n, z=Z975):
    p = x / n
    d = 1 + z * z / n
    m = (p + z * z / (2 * n)) / d
    h = z / d * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, m - h), min(1.0, m + h)


def binom_cdf(x, n, p):
    if p <= 0:
        return 1.0
    if p >= 1:
        return 1.0 if x >= n else 0.0
    return sum(math.exp(math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
                        + i * math.log(p) + (n - i) * math.log1p(-p)) for i in range(0, x + 1))


def clopper_pearson(x, n, a=0.05):
    def bisect(f, lo, hi):
        for _ in range(80):
            mid = (lo + hi) / 2
            if f(mid):
                hi = mid
            else:
                lo = mid
        return (lo + hi) / 2
    # alt sınır: P(X >= x | L) = a/2  <=>  P(X <= x-1 | L) = 1 - a/2
    alt = 0.0 if x == 0 else bisect(lambda p: binom_cdf(x - 1, n, p) <= 1 - a / 2, 0.0, 1.0)
    ust = 1.0 if x == n else bisect(lambda p: binom_cdf(x, n, p) <= a / 2, 0.0, 1.0)
    return alt, ust


def se_ortalama(s):
    s = np.asarray(s, float)
    return float(np.sqrt(s.var(ddof=1) / len(s)))


def se_fark_eslesmis(a, b):
    d = np.asarray(a, float) - np.asarray(b, float)
    return float(np.sqrt(d.var(ddof=1) / len(d)))


def se_fark_eslesmemis(a, b):
    return math.hypot(se_ortalama(a), se_ortalama(b))


def eslesmis_bootstrap(a, b, B=10000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(a, float) - np.asarray(b, float)
    n = len(d)
    idx = rng.integers(0, n, size=(B, n))
    fark = d[idx].mean(axis=1)
    return fark, tuple(np.percentile(fark, [2.5, 97.5]))


def gerekli_n(delta, omega2, sa2=0.0, sb2=0.0, ka=1, kb=1, z1=Z975, z2=Z80):
    return (z1 + z2) ** 2 * (omega2 + sa2 / ka + sb2 / kb) / delta ** 2


def en_kucuk_etki(n, omega2, sa2=0.0, sb2=0.0, ka=1, kb=1, z1=Z975, z2=Z80):
    return (z1 + z2) * math.sqrt((omega2 + sa2 / ka + sb2 / kb) / n)


def bt_uydur(kazanc, iter_=2000):
    """Bradley-Terry en çok olabilirlik, Hunter (2004) MM güncellemesi.
    kazanc[i, j] = i'nin j'ye karşı kazandığı maç sayısı. Dönüş: p, sum p = M."""
    M = kazanc.shape[0]
    n_ij = kazanc + kazanc.T
    W = kazanc.sum(axis=1)
    p = np.ones(M)
    for _ in range(iter_):
        payda = n_ij / (p[:, None] + p[None, :])
        np.fill_diagonal(payda, 0.0)
        yeni = W / payda.sum(axis=1)
        yeni *= M / yeni.sum()
        if np.max(np.abs(yeni - p)) < 1e-12:
            p = yeni
            break
        p = yeni
    return p


def elo_calistir(maclar, M, K=16.0, baslangic=1000.0):
    r = np.full(M, baslangic)
    for i, j, kazanan_i in maclar:
        beklenen = 1.0 / (1.0 + 10 ** ((r[j] - r[i]) / 400.0))
        s = 1.0 if kazanan_i else 0.0
        r[i] += K * (s - beklenen)
        r[j] -= K * (s - beklenen)
    return r


def ngram_orani(metin, referans, n=8):
    def gram(s):
        t = s.lower().split()
        return {tuple(t[i:i + n]) for i in range(len(t) - n + 1)}
    g = gram(metin)
    return len(g & gram(referans)) / max(len(g), 1)


def bolum_a():
    baslik("A1  pass@k yansız tahmincisi (Chen ve ark. 2021; makale indirilmedi, formül türetilir)")
    print("Elle: n=5, c=2, k=2 -> 1 - C(3,2)/C(5,2) = 1 - 3/10 = %.4f" % pass_at_k_tam(5, 2, 2))
    print("Kararlı çarpım biçimi: 1 - (1-2/4)(1-2/5) = %.4f" % pass_at_k(5, 2, 2))
    print("Saf tahmin 1-(1-c/n)^k = 1-(0,6)^2 = %.4f (yanlı)" % pass_at_k_saf(5, 2, 2))
    n_, c_ = 5, np.arange(0, 6)
    print("n=5 için c ve k'ya göre yansız pass@k:")
    print("   c   " + "  ".join("k=%d   " % k for k in (1, 2, 3, 4, 5)))
    for c in c_:
        print("   %d   " % c + "  ".join("%.4f" % pass_at_k_tam(5, int(c), k) for k in (1, 2, 3, 4, 5)))
    # tanım denetimi: tüm k-alt kümelerinde en az bir doğru olma oranı
    for n, c, k in [(5, 2, 2), (10, 3, 4), (16, 5, 4), (12, 1, 6)]:
        v = np.array([1] * c + [0] * (n - c))
        alt = list(combinations(range(n), k))
        oran = np.mean([v[list(a)].max() for a in alt])
        print("n=%2d c=%2d k=%d: %d alt küme, doğrudan sayım %.10f | formül %.10f | çarpım %.10f"
              % (n, c, k, len(alt), oran, pass_at_k_tam(n, c, k), pass_at_k(n, c, k)))
    # yanlılık benzetimi: gerçek p, n=10 örnek, k=5
    rng = np.random.default_rng(0)
    p, n, k, N = 0.30, 10, 5, 400000
    c = rng.binomial(n, p, size=N)
    dogru = 1 - (1 - p) ** k
    yansiz = np.array([pass_at_k(n, int(ci), k) for ci in range(n + 1)])[c].mean()
    saf = np.mean(1 - (1 - c / n) ** k)
    print("Benzetim p=%.2f, n=%d, k=%d, %d tekrar: gerçek pass@k=%.5f | yansız ortalama=%.5f | saf ortalama=%.5f"
          % (p, n, k, N, dogru, yansiz, saf))
    p2 = 0.05
    c2 = rng.binomial(n, p2, size=N)
    d2 = 1 - (1 - p2) ** k
    y2 = np.array([pass_at_k(n, int(ci), k) for ci in range(n + 1)])[c2].mean()
    s2 = np.mean(1 - (1 - c2 / n) ** k)
    print("Benzetim p=%.2f, n=%d, k=%d: gerçek=%.5f | yansız=%.5f | saf=%.5f" % (p2, n, k, d2, y2, s2))

    baslik("A2  Tam eşleşme ve token F1 (SQuAD tarzı normalizasyon)")
    cift = [("The Eiffel Tower", "Eiffel Tower"), ("in 1969", "1969"), ("Paris, France", "Paris"),
            ("blue whale", "the blue whale")]
    for t, h in cift:
        print("tahmin=%-18r hedef=%-18r EM=%.0f  F1=%.4f" % (t, h, tam_esleme(t, h), token_f1(t, h)))
    print("Elle: 'Paris, France' -> ['paris','france'] vs ['paris']: ortak=1, P=1/2, R=1, F1=2PR/(P+R)=%.4f"
          % (2 * 0.5 * 1 / 1.5))

    baslik("A3  Binom güven aralığı: 57/100 ve 8/100, 3/10")
    for x, n in [(57, 100), (8, 100), (3, 10), (0, 20)]:
        w, wi, cp = wald(x, n), wilson(x, n), clopper_pearson(x, n)
        print("x=%2d n=%3d p=%.3f | Wald [%.4f, %.4f] | Wilson [%.4f, %.4f] | Clopper-Pearson [%.4f, %.4f]"
              % (x, n, x / n, w[0], w[1], wi[0], wi[1], cp[0], cp[1]))
    # kapsama (coverage) benzetimi
    rng = np.random.default_rng(1)
    for p, n in [(0.5, 50), (0.1, 50), (0.03, 100)]:
        xs = rng.binomial(n, p, size=20000)
        kw = np.mean([wald(int(x), n)[0] <= p <= wald(int(x), n)[1] for x in xs])
        kv = np.mean([wilson(int(x), n)[0] <= p <= wilson(int(x), n)[1] for x in xs])
        print("kapsama p=%.2f n=%3d: Wald %.4f | Wilson %.4f (hedef 0,95)" % (p, n, kw, kv))

    baslik("A4  Eşli ve eşsiz standart hata, eşli bootstrap (2411.00640 §4, denklem 5-7)")
    rng = np.random.default_rng(2)
    n = 500
    zorluk = rng.normal(0, 1.2, size=n)  # soru zorluğu iki modelde ortak
    pa = 1 / (1 + np.exp(-(zorluk * -1 + 0.35)))
    pb = 1 / (1 + np.exp(-(zorluk * -1 + 0.10)))
    a = (rng.random(n) < pa).astype(float)
    b = (rng.random(n) < pb).astype(float)
    fark = a.mean() - b.mean()
    se_u, se_e = se_fark_eslesmemis(a, b), se_fark_eslesmis(a, b)
    print("n=%d  A=%.4f  B=%.4f  fark=%.4f  corr(a,b)=%.3f" % (n, a.mean(), b.mean(), fark, np.corrcoef(a, b)[0, 1]))
    print("eşsiz SE (denk. 5 öncesi) = %.4f -> CI [%.4f, %.4f], z=%.3f" % (se_u, fark - Z975 * se_u, fark + Z975 * se_u, fark / se_u))
    print("eşli  SE (denklem 7)       = %.4f -> CI [%.4f, %.4f], z=%.3f" % (se_e, fark - Z975 * se_e, fark + Z975 * se_e, fark / se_e))
    d, ci = eslesmis_bootstrap(a, b)
    print("eşli bootstrap 10000 tekrar: ortalama %.4f, SE %.4f, yüzdelik CI [%.4f, %.4f]" % (d.mean(), d.std(ddof=1), ci[0], ci[1]))
    print("SE oranı eşsiz/eşli = %.3f" % (se_u / se_e))
    n11 = int(((a == 1) & (b == 1)).sum()); n10 = int(((a == 1) & (b == 0)).sum())
    n01 = int(((a == 0) & (b == 1)).sum()); n00 = int(((a == 0) & (b == 0)).sum())
    print("birleşik tablo: ikisi doğru %d | yalnız A %d | yalnız B %d | ikisi yanlış %d" % (n11, n10, n01, n00))
    print("Elle: fark = (n10 - n01)/n = (%d - %d)/%d = %.4f; eşli SE yalnız uyuşmazlıklara bağlı: sqrt((n10+n01 - (n10-n01)^2/n)/(n(n-1))) = %.4f"
          % (n10, n01, n, (n10 - n01) / n, math.sqrt((n10 + n01 - (n10 - n01) ** 2 / n) / (n * (n - 1)))))
    # kapsama: eşli yöntem gerçek farkı kapsar mı
    kap = {"eşsiz": 0, "eşli": 0}
    gercek = float(pa.mean() - pb.mean())
    R = 600
    rr = np.random.default_rng(3)
    for r in range(R):
        aa = (rr.random(n) < pa).astype(float)
        bb = (rr.random(n) < pb).astype(float)
        f = aa.mean() - bb.mean()
        s1, s2 = se_fark_eslesmemis(aa, bb), se_fark_eslesmis(aa, bb)
        kap["eşsiz"] += abs(f - gercek) <= Z975 * s1
        kap["eşli"] += abs(f - gercek) <= Z975 * s2
    print("Soru kümesi sabit, yanıtlar %d kez yeniden çekildi: gerçek fark %.4f; 95%% CI kapsaması eşsiz %.3f, eşli %.3f"
          % (R, gercek, kap["eşsiz"] / R, kap["eşli"] / R))
    print("z puanları: eşsiz %.2f, eşli %.2f (eşli SE küçük, çünkü corr(a,b) > 0)" % (fark / se_u, fark / se_e))

    baslik("A5  Güç analizi (2411.00640 denklem 9, 10)")
    n9 = gerekli_n(0.03, 1 / 9)
    print("Denklem 9: sa2=sb2=0, omega2=1/9, delta=0,03, alpha=0,05, beta=0,20 -> n = %.1f (makale: yaklaşık 969)" % n9)
    print("z_{0,025}=%.4f, z_{0,20}=%.4f, (z1+z2)^2=%.4f" % (Z975, Z80, (Z975 + Z80) ** 2))
    for K in (1, 10):
        print("Denklem 10: n=198, sa2=sb2=1/6, omega2=1/9, KA=KB=%2d -> en küçük etki %.4f" % (K, en_kucuk_etki(198, 1 / 9, 1 / 6, 1 / 6, K, K)))
    print("(Makale metni K=1 için %%13,2 ve K=10 için %%7,5 yazar; z=1,96 ve 0,8416 ile K=10 için %.2f%% çıkar.)" % (100 * en_kucuk_etki(198, 1 / 9, 1 / 6, 1 / 6, 10, 10)))
    for delta in (0.10, 0.05, 0.03, 0.02, 0.01):
        print("delta=%.2f -> gereken n (omega2=1/9) = %d" % (delta, math.ceil(gerekli_n(delta, 1 / 9))))

    baslik("A6  Bradley-Terry ve Elo: benzetilmiş arena")
    gercek_s = np.array([0.0, 0.5, 0.9, 1.2, 2.0])  # logit ölçeğinde güç
    M = len(gercek_s)
    rng = np.random.default_rng(4)
    N = 3000
    maclar = []
    for _ in range(N):
        i, j = rng.choice(M, size=2, replace=False)
        pij = 1 / (1 + math.exp(-(gercek_s[i] - gercek_s[j])))
        maclar.append((int(i), int(j), bool(rng.random() < pij)))
    kaz = np.zeros((M, M))
    for i, j, w in maclar:
        if w:
            kaz[i, j] += 1
        else:
            kaz[j, i] += 1
    # elle: 3 model, 3 maç
    k3 = np.array([[0, 2, 1], [1, 0, 1], [0, 1, 0]], float)
    p3 = bt_uydur(k3)
    print("Elle (3 model): kazanç matrisi %s -> BT p = %s (toplam %.4f)" % (k3.astype(int).tolist(), np.round(p3, 4).tolist(), p3.sum()))
    p = bt_uydur(kaz)
    log_p = np.log(p)
    log_p -= log_p.mean()
    gercek_c = gercek_s - gercek_s.mean()
    print("Gerçek güç (ortalanmış): " + " ".join("%+.3f" % v for v in gercek_c))
    print("BT log p (ortalanmış):  " + " ".join("%+.3f" % v for v in log_p))
    # gradyan ile doğrulama: log olabilirlik gradyanı sıfır mı
    n_ij = kaz + kaz.T
    th = np.log(p)
    sig = 1 / (1 + np.exp(-(th[:, None] - th[None, :])))
    grad = kaz.sum(axis=1) - (n_ij * sig).sum(axis=1)
    print("BT çözümünde log olabilirlik gradyanı, en büyük |bileşen| = %.2e" % np.abs(grad).max())
    elo_olcek = 400 / math.log(10)
    print("BT -> Elo ölçeği (400/ln10 = %.1f ile çarpılmış, ortalanmış): " % elo_olcek + " ".join("%+.1f" % (elo_olcek * v) for v in log_p))
    elo = elo_calistir(maclar, M)
    print("Elo (K=16, sıra: üretim sırası), ortalanmış:  " + " ".join("%+.1f" % v for v in (elo - elo.mean())))
    sonuc = []
    for s in range(30):
        r2 = np.random.default_rng(100 + s)
        sira = r2.permutation(N)
        e = elo_calistir([maclar[i] for i in sira], M)
        sonuc.append(e - e.mean())
    sonuc = np.array(sonuc)
    print("Elo, maç sırası 30 kez karıştırılınca ortalama %s, std %s" % (np.round(sonuc.mean(0), 1).tolist(), np.round(sonuc.std(0), 1).tolist()))
    # bootstrap güven aralığı
    bt_b = []
    r3 = np.random.default_rng(5)
    for _ in range(300):
        ornek = r3.integers(0, N, size=N)
        kb = np.zeros((M, M))
        for q in ornek:
            i, j, w = maclar[q]
            if w:
                kb[i, j] += 1
            else:
                kb[j, i] += 1
        lp = np.log(bt_uydur(kb, 500))
        bt_b.append(elo_olcek * (lp - lp.mean()))
    bt_b = np.array(bt_b)
    lo, hi = np.percentile(bt_b, [2.5, 97.5], axis=0)
    for i in range(M):
        print("model %d: BT Elo %+7.1f  %%95 bootstrap [%+7.1f, %+7.1f]" % (i, elo_olcek * log_p[i], lo[i], hi[i]))

    baslik("A7  Yargıç yanlılığı benzetimi (gerçek yargıç modeli değil; yapay kurulum)")
    rng = np.random.default_rng(6)
    N = 4000
    d = rng.normal(0, 1.0, size=N)  # A'nın B'ye göre gizil kalite farkı
    lenfark = rng.normal(0, 1.0, size=N)  # uzunluk farkı (standartlaştırılmış), kaliteden bağımsız
    def yargic(dq, lf, konum, uzun):
        """A'yı seçme olasılığı: kalite + konum yanlılığı (A'ya) + uzunluk yanlılığı"""
        z = 1.5 * dq + konum + uzun * lf
        return 1 / (1 + np.exp(-z))
    gercek_a = d > 0
    for ad, konum, uzun in [("yanlılık yok", 0.0, 0.0), ("konum +0,8", 0.8, 0.0), ("uzunluk +0,8", 0.0, 0.8), ("konum +0,8, uzunluk +0,8", 0.8, 0.8)]:
        s1 = rng.random(N) < yargic(d, lenfark, konum, uzun)  # sıra (A,B)
        s2 = rng.random(N) < yargic(-d, -lenfark, konum, uzun)  # sıra (B,A): ilk konumdaki B'dir; True = ilk (B) seçildi
        a_secildi_1 = s1
        a_secildi_2 = ~s2  # B,A sırasında ilk yanıt B; ilk seçilmediyse A seçilmiştir
        tek = np.mean(a_secildi_1 == gercek_a)
        tutarli = a_secildi_1 == a_secildi_2
        ikili = np.mean((a_secildi_1 == gercek_a)[tutarli])
        # uzunluk: kaliteyi kontrol et, uzun olanın seçilme oranı (kalite eşit varsayımıyla dq=0 alt kümesi)
        ayni = np.abs(d) < 0.1
        uz = np.mean(np.where(lenfark[ayni] > 0, a_secildi_1[ayni], ~a_secildi_1[ayni]))
        print("%-26s tek sıra doğruluk %.4f | iki sıra tutarlı oran %.4f | tutarlılarda doğruluk %.4f | A'nın seçilme oranı %.4f | kalite eşitken uzunu seçme %.4f"
              % (ad, tek, tutarli.mean(), ikili, a_secildi_1.mean(), uz))

    baslik("A8  Bulaşma denetimi: 8-gram örtüşmesi (oyuncak)")
    ref = "natalia sold clips to 48 of her friends in april and then she sold half as many clips in may how many clips did natalia sell altogether"
    temiz = "a baker made 36 loaves on monday and then sold half as many on tuesday how many loaves did the baker have left over after both days"
    sizmis = "problem natalia sold clips to 48 of her friends in april and then she sold half as many clips in may how many clips did natalia sell"
    print("temiz metin  8-gram örtüşmesi: %.3f" % ngram_orani(temiz, ref))
    print("sızmış metin 8-gram örtüşmesi: %.3f" % ngram_orani(sizmis, ref))

    baslik("A9  HumanEval biçimi: işlev + gizli birim testi, elle yazılmış 5 aday, pass@k")
    istem = ('def kumulatif_en_buyuk(xs):\n    """Her konumda, o konuma kadarki en büyük değeri döndür.\n'
             '    >>> kumulatif_en_buyuk([1, 3, 2, 5, 4])\n    [1, 3, 3, 5, 5]\n    """\n')
    adaylar = [
        "    m, out = None, []\n    for x in xs:\n        m = x if m is None or x > m else m\n        out.append(m)\n    return out\n",
        "    from itertools import accumulate\n    return list(accumulate(xs, max))\n",
        "    m, out = 0, []\n    for x in xs:\n        m = max(m, x)\n        out.append(m)\n    return out\n",
        "    return [max(xs)] * len(xs)\n",
        "    return [max(xs[:i]) for i in range(len(xs))]\n",
    ]
    testler = [([1, 3, 2, 5, 4], [1, 3, 3, 5, 5]), ([], []), ([-3, -1, -2], [-3, -1, -1]), ([7], [7])]
    print("istem (modele verilen kısım):\n" + istem + "gizli test sayısı: %d" % len(testler))
    dogru_sayisi = 0
    for i, govde in enumerate(adaylar, 1):
        ns = {}
        try:
            exec(istem + govde, ns)
            for girdi, beklenen in testler:
                assert ns["kumulatif_en_buyuk"](list(girdi)) == beklenen
            sonuc_ad = "geçti"
            dogru_sayisi += 1
        except Exception as e:
            sonuc_ad = "kaldı (%s)" % type(e).__name__
        print("aday %d: %s" % (i, sonuc_ad))
    n_a = len(adaylar)
    print("n=%d c=%d: pass@1=%.4f pass@2=%.4f pass@3=%.4f | saf pass@2=%.4f"
          % (n_a, dogru_sayisi, pass_at_k(n_a, dogru_sayisi, 1), pass_at_k(n_a, dogru_sayisi, 2),
             pass_at_k(n_a, dogru_sayisi, 3), pass_at_k_saf(n_a, dogru_sayisi, 2)))


# ----------------------------------------------------------------------------- B: çoktan seçmeli


def yukle_mmlu():
    from datasets import load_dataset
    konular = ["high_school_geography", "elementary_mathematics", "high_school_biology", "world_religions",
               "college_computer_science", "astronomy", "philosophy", "marketing"]
    rng = np.random.default_rng(0)
    test, dev = [], {}
    for k in konular:
        d = load_dataset("cais/mmlu", k)
        idx = rng.choice(len(d["test"]), size=40, replace=False)
        for i in sorted(idx):
            r = d["test"][int(i)]
            test.append(dict(konu=k, soru=r["question"], sec=list(r["choices"]), y=int(r["answer"])))
        dev[k] = [dict(soru=r["question"], sec=list(r["choices"]), y=int(r["answer"])) for r in d["dev"]]
    return test, dev


HARF = "ABCD"


def konu_adi(k):
    return k.replace("_", " ")


def blok_f1(ornek, cevapli):
    s = "Question: %s\n" % ornek["soru"].strip()
    for h, c in zip(HARF, ornek["sec"]):
        s += "%s. %s\n" % (h, str(c).strip())
    s += "Answer:"
    if cevapli:
        s += " %s\n\n" % HARF[ornek["y"]]
    return s


def blok_f2(ornek, cevapli):
    s = "Q: %s\n" % ornek["soru"].strip()
    for h, c in zip(HARF, ornek["sec"]):
        s += "(%s) %s\n" % (h, str(c).strip())
    s += "The correct option is ("
    if cevapli:
        s += "%s)\n\n" % HARF[ornek["y"]]
    return s


def istem_kur(ornek, dev, kisim, blok, shots):
    giris = "The following are multiple choice questions (with answers) about %s.\n\n" % konu_adi(ornek["konu"])
    ek = "".join(blok(d, True) for d in dev[ornek["konu"]][:shots])
    return giris + ek + blok(ornek, False)


class Puanlayici:
    def __init__(self, ad):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.ad = ad
        self.tok = AutoTokenizer.from_pretrained(ad)
        self.model = AutoModelForCausalLM.from_pretrained(ad, dtype=torch.float16).cuda().eval()
        self.harf_f1 = [self.tok.encode(" " + h)[0] for h in HARF]
        self.harf_f2 = [self.tok.encode(h)[0] for h in HARF]
        for h in HARF:
            assert len(self.tok.encode(" " + h)) == 1 and len(self.tok.encode(h)) == 1

    def harf_olasiliklari(self, istem, bicim):
        torch = self.torch
        ids = self.tok(istem, return_tensors="pt").input_ids.cuda()
        with torch.no_grad():
            lg = self.model(ids).logits[0, -1].float()
        idler = self.harf_f1 if bicim == "f1" else self.harf_f2
        return torch.log_softmax(lg[idler], dim=0).cpu().numpy()

    def secenek_logp(self, ctx, conts):
        """Her devam için (toplam log p, token sayısı)."""
        torch = self.torch
        ctx_ids = self.tok(ctx).input_ids
        diziler = []
        for c in conts:
            tam = self.tok(ctx + c).input_ids
            assert tam[:len(ctx_ids)] == ctx_ids
            diziler.append(tam)
        L = max(len(d) for d in diziler)
        pad = self.tok.pad_token_id or 0
        x = torch.full((len(diziler), L), pad, dtype=torch.long)
        m = torch.zeros((len(diziler), L), dtype=torch.long)
        for i, d in enumerate(diziler):
            x[i, :len(d)] = torch.tensor(d)
            m[i, :len(d)] = 1
        with torch.no_grad():
            lg = self.model(x.cuda(), attention_mask=m.cuda()).logits.float()
        lp = torch.log_softmax(lg, dim=-1)
        sonuc = []
        for i, d in enumerate(diziler):
            t = torch.tensor(d[len(ctx_ids):]).cuda()
            pos = torch.arange(len(ctx_ids) - 1, len(d) - 1).cuda()
            sonuc.append((lp[i, pos, t].sum().item(), len(t)))
        return sonuc


def wilson_str(x, n):
    lo, hi = wilson(int(x), int(n))
    return "[%.3f, %.3f]" % (lo, hi)


def bolum_b():
    import torch
    baslik("B1  Veri: MMLU alt kümesi (cais/mmlu), 8 konu x 40 soru, tohum 0")
    test, dev = yukle_mmlu()
    n = len(test)
    y = np.array([t["y"] for t in test])
    print("soru sayısı n=%d; doğru seçenek dağılımı A,B,C,D = %s" % (n, np.bincount(y, minlength=4).tolist()))
    print("rastgele seçim beklentisi 0,2500; hep-'en sık harf' tabanı %.4f" % (np.bincount(y).max() / n))

    baslik("B2  Qwen2.5-0.5B-Instruct: puanlama yöntemleri (aynı %d soru)" % n)
    P = Puanlayici("Qwen/Qwen2.5-0.5B-Instruct")
    print("aygıt:", torch.cuda.get_device_name(0), "| torch", torch.__version__)
    sonuc = {}

    def harf_calistir(ad, bicim, shots, kaydir=0, blok=None):
        blok = blok or (blok_f1 if bicim == "f1" else blok_f2)
        tah, dogru = [], []
        for t in test:
            o = dict(t)
            if kaydir:
                o["sec"] = t["sec"][kaydir:] + t["sec"][:kaydir]
                o["y"] = (t["y"] - kaydir) % 4
            lp = P.harf_olasiliklari(istem_kur(o, dev, None, blok, shots), bicim)
            tah.append(int(np.argmax(lp)))
            dogru.append(o["y"])
        tah, dogru = np.array(tah), np.array(dogru)
        return (tah == dogru).astype(float), tah, dogru

    def cloze_calistir(shots):
        s_t, s_k, s_c = [], [], []
        for t in test:
            ctx = istem_kur(dict(t), dev, None, lambda o, c: ("Question: %s\nAnswer:" % o["soru"].strip()) + (" %s\n\n" % o["sec"][o["y"]] if c else ""), shots)
            conts = [" " + str(c).strip() for c in t["sec"]]
            r = P.secenek_logp(ctx, conts)
            toplam = np.array([a for a, _ in r])
            ntok = np.array([b for _, b in r])
            nchar = np.array([len(c) for c in conts])
            s_t.append(int(np.argmax(toplam) == t["y"]))
            s_k.append(int(np.argmax(toplam / ntok) == t["y"]))
            s_c.append(int(np.argmax(toplam / nchar) == t["y"]))
        return np.array(s_t, float), np.array(s_k, float), np.array(s_c, float)

    t0 = time.time()
    for shots in (0, 5):
        d, tah, dg = harf_calistir("harf", "f1", shots)
        sonuc["harf_f1_%d" % shots] = d
        print("harf tahmini, biçim 1, %d-shot : doğruluk %.4f  %%95 Wilson %s | tahmin edilen harf dağılımı A,B,C,D = %s"
              % (shots, d.mean(), wilson_str(d.sum(), n), np.bincount(tah, minlength=4).tolist()))
    for shots in (0, 5):
        ts, tk, tc = cloze_calistir(shots)
        sonuc["cloze_toplam_%d" % shots], sonuc["cloze_token_%d" % shots], sonuc["cloze_char_%d" % shots] = ts, tk, tc
        print("seçenek log olasılığı, %d-shot : toplam %.4f | token başına %.4f | karakter başına %.4f"
              % (shots, ts.mean(), tk.mean(), tc.mean()))
    print("(süre %.0f sn)" % (time.time() - t0))

    baslik("B3  İstem biçimi ve seçenek sırası etkisi (0,5B, harf tahmini, 5-shot)")
    d, tah, dg = harf_calistir("harf", "f2", 5)
    sonuc["harf_f2_5"] = d
    print("biçim 2 ('Q:', '(A)', 'The correct option is ('): doğruluk %.4f  Wilson %s" % (d.mean(), wilson_str(d.sum(), n)))
    d1 = sonuc["harf_f1_5"]
    print("biçim 1 ile biçim 2 aynı soruda: fark %.4f, eşli SE %.4f, uyuşmazlık sayısı %d" % (d1.mean() - d.mean(), se_fark_eslesmis(d1, d), int((d1 != d).sum())))
    perm = []
    for s in range(4):
        d, tah, dg = harf_calistir("perm", "f1", 5, kaydir=s)
        perm.append(d)
        print("seçenekler %d kaydırıldı: doğruluk %.4f | tahmin harf dağılımı %s | doğru harf dağılımı %s"
              % (s, d.mean(), np.bincount(tah, minlength=4).tolist(), np.bincount(dg, minlength=4).tolist()))
    perm = np.array(perm)
    print("4 döngüsel sıranın doğruluk aralığı: en düşük %.4f, en yüksek %.4f" % (perm.mean(1).min(), perm.mean(1).max()))
    tum_dogru = perm.min(axis=0).mean()
    print("her 4 sırada da doğru bilinen soru oranı %.4f | en az bir sırada doğru %.4f | ortalama doğruluk %.4f"
          % (tum_dogru, perm.max(axis=0).mean(), perm.mean()))

    baslik("B4  Perplexity ve bit/bayt: belirteçleyiciye bağımlılık")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    metinler = {}
    metinler["Türkçe vikipedi"] = open(os.path.join(KOK, "..", "veri", "0001_trwiki.txt"), encoding="utf-8").read()[:50000]
    metinler["TinyShakespeare"] = open(os.path.join(KOK, "..", "veri", "tinyshakespeare.txt"), encoding="utf-8").read()[:50000]
    ppl_sonuc = {}
    PARCA, ADET = 1200, 30
    for ad in ["gpt2", "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"]:
        if ad == "Qwen/Qwen2.5-0.5B-Instruct":
            tok, model = P.tok, P.model
        else:
            tok = AutoTokenizer.from_pretrained(ad)
            model = AutoModelForCausalLM.from_pretrained(ad, dtype=torch.float16).cuda().eval()
        for mk, metin in metinler.items():
            nll, ntok, nbyte = 0.0, 0, 0
            for b in range(ADET):
                parca = metin[b * PARCA:(b + 1) * PARCA]
                ids = tok(parca).input_ids
                x = torch.tensor([ids]).cuda()
                with torch.no_grad():
                    lg = model(x).logits[0, :-1].float()
                lp = torch.log_softmax(lg, -1)
                nll += -lp.gather(1, x[0, 1:, None]).sum().item()
                ntok += len(ids) - 1
                nbyte += len(parca.encode("utf-8")) - len(tok.decode(ids[:1]).encode("utf-8"))
            ppl_sonuc[(ad, mk)] = (math.exp(nll / ntok), nll / math.log(2) / nbyte, ntok, nbyte)
            print("%-28s %-17s token=%6d bayt=%6d | perplexity/token %9.3f | bit/bayt %.4f | bayt/token %.3f"
                  % (ad, mk, ntok, nbyte, math.exp(nll / ntok), nll / math.log(2) / nbyte, nbyte / ntok))
        if ad != "Qwen/Qwen2.5-0.5B-Instruct":
            del model
            torch.cuda.empty_cache()

    baslik("B5  İki modelin farkı: 0,5B ve 1,5B (harf, 5-shot), eşli bootstrap")
    del P
    torch.cuda.empty_cache()
    P2 = Puanlayici("Qwen/Qwen2.5-1.5B-Instruct")
    P = P2
    tah, dogru = [], []
    for t in test:
        lp = P.harf_olasiliklari(istem_kur(dict(t), dev, None, blok_f1, 5), "f1")
        tah.append(int(np.argmax(lp)))
        dogru.append(t["y"])
    b_d = (np.array(tah) == np.array(dogru)).astype(float)
    a_d = sonuc["harf_f1_5"]
    print("0,5B doğruluk %.4f Wilson %s | 1,5B doğruluk %.4f Wilson %s" % (a_d.mean(), wilson_str(a_d.sum(), n), b_d.mean(), wilson_str(b_d.sum(), n)))
    fark = b_d.mean() - a_d.mean()
    se_u, se_e = se_fark_eslesmemis(b_d, a_d), se_fark_eslesmis(b_d, a_d)
    print("fark (1,5B - 0,5B) = %.4f" % fark)
    print("eşsiz: SE %.4f, %%95 CI [%.4f, %.4f], z=%.3f" % (se_u, fark - Z975 * se_u, fark + Z975 * se_u, fark / se_u))
    print("eşli (denklem 7): SE %.4f, %%95 CI [%.4f, %.4f], z=%.3f" % (se_e, fark - Z975 * se_e, fark + Z975 * se_e, fark / se_e))
    dd, ci = eslesmis_bootstrap(b_d, a_d)
    print("eşli bootstrap (10000): SE %.4f, yüzdelik CI [%.4f, %.4f], P(fark<=0) = %.4f" % (dd.std(ddof=1), ci[0], ci[1], (dd <= 0).mean()))
    n11 = int(((b_d == 1) & (a_d == 1)).sum()); n10 = int(((b_d == 1) & (a_d == 0)).sum())
    n01 = int(((b_d == 0) & (a_d == 1)).sum()); n00 = int(((b_d == 0) & (a_d == 0)).sum())
    print("birleşik tablo: ikisi doğru %d | yalnız 1,5B %d | yalnız 0,5B %d | ikisi yanlış %d" % (n11, n10, n01, n00))
    print("corr(a,b) = %.4f; SE oranı eşsiz/eşli = %.3f" % (np.corrcoef(a_d, b_d)[0, 1], se_u / se_e))
    # kesin McNemar (iki yanlı binom işaret sınaması)
    m = n10 + n01
    k = min(n10, n01)
    p_mc = min(1.0, 2 * binom_cdf(k, m, 0.5))
    print("McNemar kesin (işaret sınaması) iki yanlı p = %.3g (uyuşmazlık %d)" % (p_mc, m))
    # küçük fark örneği: 0,5B harf 5-shot ve biçim 2 (aynı model, biçim farkı)
    f2 = sonuc["harf_f2_5"]
    ddf, cif = eslesmis_bootstrap(a_d, f2)
    print("aynı model, biçim 1 - biçim 2: fark %.4f, eşli bootstrap CI [%.4f, %.4f] -> %s" % (a_d.mean() - f2.mean(), cif[0], cif[1], "0'ı içerir" if cif[0] <= 0 <= cif[1] else "0'ı içermez"))
    # güç: bu verideki omega2 ve en küçük etki
    xa, xb = a_d, b_d
    omega2 = float(np.var(xb - xa, ddof=1))
    print("fark varyansı V = Var(s_B - s_A) = %.4f (K=1: omega2 + sigma2'ler birlikte) -> en küçük etki (n=%d, alpha=0,05, güç 0,80) = %.4f"
          % (omega2, n, en_kucuk_etki(n, omega2)))
    print("bu farkı (%.3f) %%80 güçle yakalamak için gereken n = %d" % (abs(fark), math.ceil(gerekli_n(abs(fark), omega2))))
    # kaydet: çizim için
    np.savez(os.path.join(CIKTI, "0023_mmlu.npz"), a=a_d, b=b_d, **{k: v for k, v in sonuc.items()})
    del P
    torch.cuda.empty_cache()
    return sonuc, ppl_sonuc, dd, (a_d, b_d)


# ----------------------------------------------------------------------------- C: GSM8K pass@k

YONERGE = "\nSolve step by step. End your reply with a final line of the form 'Final answer: <number>'."


def hedef_sayi(metin):
    m = re.search(r"####\s*(-?[\d,]*\.?\d+)", metin)
    return float(m.group(1).replace(",", "")) if m else None


def sayi_siki(metin):
    """Sıkı kural: yalnız 'Final answer: N' satırı."""
    m = re.search(r"Final answer:\s*\**\s*\$?\s*(-?[\d,]*\.?\d+)", metin)
    return float(m.group(1).replace(",", "")) if m else None


def sayi_esnek(metin):
    """Esnek kural: sıkı kural, yoksa metindeki son sayı."""
    v = sayi_siki(metin)
    if v is not None:
        return v
    bul = re.findall(r"-?\d[\d,]*\.?\d*", metin)
    if not bul:
        return None
    try:
        return float(bul[-1].replace(",", "").rstrip("."))
    except ValueError:
        return None


def esit(v, h):
    return float(v is not None and h is not None and abs(v - h) < 1e-6)


def bolum_c():
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    baslik("C1  GSM8K alt kümesi: Qwen2.5-0.5B-Instruct, sohbet şablonu, n=16 örnek, pass@k (esnek ayıklama)")
    d = load_dataset("openai/gsm8k", "main")
    te = d["test"]
    rng = np.random.default_rng(0)
    N = 64
    idx = np.sort(rng.choice(len(te), size=N, replace=False))
    sorular = [te[int(i)]["question"].strip() for i in idx]
    hedef = [hedef_sayi(te[int(i)]["answer"]) for i in idx]
    ad = "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(ad, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(ad, dtype=torch.float16).cuda().eval()
    istemler = [tok.apply_chat_template([{"role": "user", "content": q + YONERGE}], tokenize=False, add_generation_prompt=True)
                for q in sorular]
    print("soru sayısı N=%d, istem uzunluğu ~%d token, en çok 320 yeni token" % (N, len(tok(istemler[0]).input_ids)))

    def uret(sicaklik, tohum):
        torch.manual_seed(tohum)
        x = tok(istemler, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            if sicaklik > 0:
                o = model.generate(**x, do_sample=True, temperature=sicaklik, top_p=1.0, top_k=0, max_new_tokens=320,
                                   pad_token_id=tok.pad_token_id)
            else:
                o = model.generate(**x, do_sample=False, max_new_tokens=320, pad_token_id=tok.pad_token_id)
        return tok.batch_decode(o[:, x.input_ids.shape[1]:], skip_special_tokens=True)

    t0 = time.time()
    gr = uret(0.0, 0)
    dg_s = np.array([esit(sayi_siki(g), hedef[i]) for i, g in enumerate(gr)])
    dg_e = np.array([esit(sayi_esnek(g), hedef[i]) for i, g in enumerate(gr)])
    biçim = np.mean([sayi_siki(g) is not None for g in gr])
    print("açgözlü çözümleme: sıkı kural tam eşleşme %.4f Wilson %s | esnek kural %.4f Wilson %s | 'Final answer' biçimine uyan %.2f (süre %.0f sn)"
          % (dg_s.mean(), wilson_str(dg_s.sum(), N), dg_e.mean(), wilson_str(dg_e.sum(), N), biçim, time.time() - t0))
    print("açgözlü çıktının son satırı (soru %d): %r | hedef %s" % (idx[0], gr[0].strip().split("\n")[-1][:120], hedef[0]))
    # hata sınıflandırması (otomatik, kaba), esnek kurala göre: doğru / yakın yanlış / uzak yanlış / sayı yok
    sinif = Counter()
    for i, g in enumerate(gr):
        v = sayi_esnek(g)
        if dg_e[i] == 1:
            sinif["doğru"] += 1
        elif v is None:
            sinif["sayı yok"] += 1
        elif hedef[i] and abs(v - hedef[i]) / abs(hedef[i]) <= 0.1:
            sinif["yakın yanlış (göreli hata <= %10)"] += 1
        else:
            sinif["uzak yanlış"] += 1
    for k_, v_ in sorted(sinif.items()):
        print("açgözlü hata sınıfı %-36s %3d" % (k_, v_))
    print("sıkı kuralın kaçırdığı doğru yanıt (biçim kaybı): %d soru" % int(((dg_s == 0) & (dg_e == 1)).sum()))
    n_ornek = 16
    dogru = np.zeros((N, n_ornek))
    dogru_s = np.zeros((N, n_ornek))
    T = 0.8
    for r in range(n_ornek):
        o = uret(T, 1000 + r)
        for i, g in enumerate(o):
            dogru[i, r] = esit(sayi_esnek(g), hedef[i])
            dogru_s[i, r] = esit(sayi_siki(g), hedef[i])
        print("  örnek turu %2d/%d: tur doğruluğu (esnek kural) %.3f, sıkı kural %.3f (süre %.0f sn)"
              % (r + 1, n_ornek, dogru[:, r].mean(), dogru_s[:, r].mean(), time.time() - t0))
    print("16 turun ortalaması: esnek %.4f, sıkı %.4f; aşağıdaki pass@k esnek kuralla" % (dogru.mean(), dogru_s.mean()))
    c = dogru.sum(1).astype(int)
    print("sıcaklık %.1f, n=%d: soru başına doğru sayısı c dağılımı (c=0..16): %s" % (T, n_ornek, np.bincount(c, minlength=17).tolist()))
    print("hiç doğru olmayan soru: %d, her seferinde doğru: %d" % ((c == 0).sum(), (c == n_ornek).sum()))
    ks = [1, 2, 4, 8, 16]
    pk = {k: np.mean([pass_at_k(n_ornek, int(ci), k) for ci in c]) for k in ks}
    sk = {k: np.mean([pass_at_k_saf(n_ornek, int(ci), k) for ci in c]) for k in ks}
    # bootstrap CI (soru üzerinden)
    rb = np.random.default_rng(7)
    pb = {k: [] for k in ks}
    tab = {k: np.array([pass_at_k(n_ornek, ci, k) for ci in range(n_ornek + 1)]) for k in ks}
    for _ in range(5000):
        ii = rb.integers(0, N, size=N)
        for k in ks:
            pb[k].append(tab[k][c[ii]].mean())
    for k in ks:
        lo, hi = np.percentile(pb[k], [2.5, 97.5])
        print("pass@%-2d yansız %.4f  %%95 bootstrap [%.4f, %.4f] | saf 1-(1-c/n)^k %.4f (yanlı fark %+.4f)" % (k, pk[k], lo, hi, sk[k], sk[k] - pk[k]))
    # tanım denetimi: k=2 ve k=4 için tüm alt kümeler
    for k in (2, 4):
        alt = list(combinations(range(n_ornek), k))
        ort = np.mean([[dogru[i, list(a)].max() for a in alt] for i in range(N)])
        print("denetim k=%d: %d alt küme x %d soru doğrudan sayım %.8f | formül %.8f" % (k, len(alt), N, ort, pk[k]))
    print("pass@1 (n=16 örnekten) %.4f ile tek örnek ortalaması %.4f aynı sayıdır: c/n ortalaması" % (pk[1], dogru.mean()))
    np.savez(os.path.join(CIKTI, "0023_gsm.npz"), c=c, dogru=dogru, ks=np.array(ks), pk=np.array([pk[k] for k in ks]), sk=np.array([sk[k] for k in ks]))
    return c, pk, sk


# ----------------------------------------------------------------------------- Çizimler


def ciz(sonuc=None, dd=None, ab=None, gsm=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10})
    # Şekil 1: pass@k yanlılık ve GSM8K eğrisi
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    rng = np.random.default_rng(0)
    n, k = 10, 5
    ps = np.linspace(0.01, 0.6, 30)
    yansiz, saf, gercek = [], [], []
    for p in ps:
        c = rng.binomial(n, p, size=60000)
        tab = np.array([pass_at_k(n, ci, k) for ci in range(n + 1)])
        yansiz.append(tab[c].mean())
        saf.append(np.mean(1 - (1 - c / n) ** k))
        gercek.append(1 - (1 - p) ** k)
    ax[0].plot(ps, gercek, "k-", label="gerçek pass@5")
    ax[0].plot(ps, yansiz, "o", ms=3, label="yansız tahmin (ortalama)")
    ax[0].plot(ps, saf, "--", label="saf 1-(1-c/n)^k (ortalama)")
    ax[0].set_xlabel("tek örnek başarı olasılığı p"); ax[0].set_ylabel("pass@5"); ax[0].set_title("n=10 örnekle tahminin yanlılığı"); ax[0].legend()
    if gsm is not None:
        c, pk, sk = gsm
        ks = [1, 2, 4, 8, 16]
        ax[1].plot(ks, [pk[k] for k in ks], "o-", label="yansız (n=16)")
        ax[1].plot(ks, [sk[k] for k in ks], "s--", label="saf")
        ax[1].set_xscale("log", base=2); ax[1].set_xlabel("k"); ax[1].set_ylabel("pass@k"); ax[1].set_title("GSM8K alt kümesi, Qwen2.5-0.5B-Instruct"); ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(CIKTI, "0023_passk.png"), dpi=120)
    plt.close(fig)
    if sonuc is not None:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        adlar = ["harf\n0-shot", "harf\n5-shot", "toplam\nlogp 5", "token\nnorm 5", "karakter\nnorm 5", "biçim 2\nharf 5"]
        anah = ["harf_f1_0", "harf_f1_5", "cloze_toplam_5", "cloze_token_5", "cloze_char_5", "harf_f2_5"]
        acc = [sonuc[k].mean() for k in anah]
        nn = len(sonuc[anah[0]])
        err = [[a - wilson(int(round(a * nn)), nn)[0] for a in acc], [wilson(int(round(a * nn)), nn)[1] - a for a in acc]]
        ax[0].bar(range(len(acc)), acc, yerr=err, capsize=3, color="#4c78a8")
        ax[0].axhline(0.25, color="k", ls=":"); ax[0].set_xticks(range(len(acc))); ax[0].set_xticklabels(adlar, fontsize=8)
        ax[0].set_ylabel("doğruluk (Wilson %95)"); ax[0].set_title("Qwen2.5-0.5B-Instruct, MMLU alt kümesi (n=%d)" % nn)
        if dd is not None:
            ax[1].hist(dd, bins=50, color="#72b7b2")
            ax[1].axvline(0, color="k"); ax[1].axvline(np.percentile(dd, 2.5), color="r", ls="--"); ax[1].axvline(np.percentile(dd, 97.5), color="r", ls="--")
            ax[1].set_xlabel("doğruluk farkı (1,5B - 0,5B)"); ax[1].set_title("eşli bootstrap, 10000 tekrar")
        fig.tight_layout()
        fig.savefig(os.path.join(CIKTI, "0023_mmlu.png"), dpi=120)
        plt.close(fig)


def main():
    t0 = time.time()
    print("Python", sys.version.split()[0], "| numpy", np.__version__)
    if "A" in TUR:
        bolum_a()
    sonuc = ppl = dd = ab = gsm = None
    if "B" in TUR:
        sonuc, ppl, dd, ab = bolum_b()
    if "C" in TUR:
        gsm = bolum_c()
    if "B" in TUR or "C" in TUR:
        ciz(sonuc, dd, ab, gsm)
    print("\ntoplam süre %.0f sn" % (time.time() - t0))


if __name__ == "__main__":
    main()
