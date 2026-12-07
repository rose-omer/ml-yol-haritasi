"""Ders 0009 — Proje: bir makalenin ana sonucunu yeniden üretmek.

Makale: Zhang, Bengio, Hardt, Recht, Vinyals (ICLR 2017), arXiv 1611.03530.
Ana sonuç (Tablo 1): MLP 1x512, CIFAR10, rastgele etiket -> eğitim doğruluğu 99.34, test 10.61.
Küçük kopya: aynı MLP 1x512, sklearn digits (8x8), CPU, tek iş parçacığı.

Bölümler:
  0. Yapılandırma, tohum, veri.
  1. Model, eğitim ve değerlendirme (sıfırdan, NumPy).
  2. Hata ayıklama günlüğü: parametre sayısı, değerlendirme doğrulaması,
     başlangıç kaybı, tek batch ezberleme, öğrenme oranı çizelgesi.
  3. Ana sonuç: 5 tohum, hedefin yüzdesi, ortalama ± güven aralığı, süre.
  4. Etiket bozma taraması (Şekil 1b-1c karşılığı).
  5. Ablation A (rastgele etiket) ve ablation B (gerçek etiket); Ders 08 yardımcılarıyla eşli t,
     kesin Wilcoxon ve Holm.
  6. Şekiller ve özet.
Tohum sabit; bütün koşu birkaç dakikadan kısa sürer.
"""
import os

for _ad in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_ad, "1")        # numpy yüklenmeden önce: tek iş parçacığı

import ast
import importlib
import random
import sys
import time
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy import stats
import matplotlib

matplotlib.use("Agg")                      # ekran yok; PNG'ye çiz
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

sys.stdout.reconfigure(encoding="utf-8")   # Windows konsolunda Türkçe harfler
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
F32 = np.float32


# ================================================================ 0. yapılandırma
@dataclass(frozen=True)
class Ayar:
    gizli: int = 512            # MLP 1x512; 0 = gizli katman yok (doğrusal softmax)
    eta0: float = 0.01          # Zhang ve ark. Ek A: MLP için başlangıç öğrenme oranı
    beta: float = 0.9           # Ek A: momentum
    azalma: float = 0.95        # Ek A: epoch başına çarpan (CIFAR10 epoch'u)
    adim_ref: int = 391         # VARSAYIM: 50000 / 128 = 390.6 -> CIFAR10 epoch'u 391 adım
    cizelge: str = "adim"       # "adim": 0.95 her 391 adımda; "epoch": 0.95 bizim her epoch'ta
    batch: int = 32             # VARSAYIM: makale batch boyutunu vermez
    epoch: int = 200
    lam: float = 0.0            # ağırlık sönümü; Tablo 1 rastgele etiket satırı: kapalı
    artirma: bool = False       # ±1 piksel rastgele kaydırma (rastgele kırpmanın karşılığı)
    tutarli: bool = True        # rastgele etiketler bütün epoch'larda aynı mı


TAM = Ayar()
TOHUMLAR = [0, 1, 2, 3, 4]
C = 10                                       # sınıf sayısı
HEDEF_EGITIM, HEDEF_TEST = 99.34, 10.61      # Tablo 1, MLP 1x512, rastgele etiket


def tohum_sabitle(tohum, deterministik=False):
    """Aşama 3, Ders 0030'daki yardımcı: bütün rastgelelik kaynaklarını tek tohumdan kur."""
    os.environ["PYTHONHASHSEED"] = str(tohum)
    random.seed(tohum)
    np.random.seed(tohum)
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return None                          # torch yoksa burada biter (bu dosya torch kullanmaz)
    torch.manual_seed(tohum)
    torch.cuda.manual_seed_all(tohum)
    if deterministik:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    return torch


def beyazlat(x):
    """TensorFlow per_image_whitening (Ek A): her görüntüden kendi ortalamasını çıkar, düzeltilmiş std'ye böl."""
    ort = x.mean(axis=1, keepdims=True)
    std = np.maximum(x.std(axis=1, keepdims=True), 1.0 / np.sqrt(x.shape[1]))
    return ((x - ort) / std).astype(F32)


def kaydir(x_ham, rng):
    """8x8 görüntüyü sıfır dolgu ile her eksende -1, 0 ya da +1 piksel kaydır."""
    n = len(x_ham)
    img = np.pad(x_ham.reshape(n, 8, 8), ((0, 0), (1, 1), (1, 1)))
    dy, dx = rng.integers(0, 3, n), rng.integers(0, 3, n)
    sat = dy[:, None] + np.arange(8)
    sut = dx[:, None] + np.arange(8)
    return img[np.arange(n)[:, None, None], sat[:, :, None], sut[:, None, :]].reshape(n, 64)


veri = load_digits()
X_ham = veri.data / 16.0                     # piksel 0..16 -> [0, 1] (Ek A'da /255)
y_tum = veri.target
Xh_egt, Xh_tst, y_egt, y_tst = train_test_split(
    X_ham, y_tum, test_size=450, stratify=y_tum, random_state=0)   # bölme bütün tohumlarda aynı
X_egt, X_tst = beyazlat(Xh_egt), beyazlat(Xh_tst)
N, D = X_egt.shape


def etiket_boz(y, p, rng):
    """Zhang §2.1: her etiket p olasılıkla düzgün dağılımlı rastgele bir sınıfla değişir."""
    degis = rng.random(len(y)) < p
    y2 = y.copy()
    y2[degis] = rng.integers(0, C, degis.sum())
    return y2


# ================================================================ 1. model, eğitim, değerlendirme
def ilklendir(d, h, rng):
    """He (Kaiming) ilk katman, 1/sqrt(fan_in) son katman, sapmalar sıfır."""
    if h == 0:
        return {"W2": rng.normal(0, np.sqrt(1 / d), (d, C)).astype(F32), "b2": np.zeros(C, F32)}
    return {"W1": rng.normal(0, np.sqrt(2 / d), (d, h)).astype(F32), "b1": np.zeros(h, F32),
            "W2": rng.normal(0, np.sqrt(1 / h), (h, C)).astype(F32), "b2": np.zeros(C, F32)}


def ileri(P, x):
    """Logit ve geri geçiş için ara değerler."""
    if "W1" in P:
        a = x @ P["W1"] + P["b1"]
        h = np.maximum(a, 0)
    else:
        a, h = None, x
    return h @ P["W2"] + P["b2"], (x, a, h)


def kayip_ve_gradyan(P, x, y):
    """Ortalama çapraz entropi ve gradyanlar (Aşama 3, Ders 0006-0007)."""
    z, (x, a, h) = ileri(P, x)
    z = z - z.max(axis=1, keepdims=True)                  # taşmayı önle
    lse = np.log(np.exp(z).sum(axis=1))
    kayip = float(np.mean(lse - z[np.arange(len(y)), y]))
    g = np.exp(z - lse[:, None])                           # softmax olasılıkları
    g[np.arange(len(y)), y] -= 1.0
    g /= len(y)                                            # dL/dz = (p - e_y) / B
    G = {"W2": h.T @ g, "b2": g.sum(axis=0)}
    if a is not None:
        ga = (g @ P["W2"].T) * (a > 0)
        G["W1"], G["b1"] = x.T @ ga, ga.sum(axis=0)
    return kayip, G


def tahmin(P, x):
    return ileri(P, x)[0].argmax(axis=1)


def dogruluk(P, x, y):
    """Değerlendirme kodu: yüzde doğruluk = 100 * ortalama 1[argmax z = y]."""
    return 100.0 * float(np.mean(tahmin(P, x) == y))


def egit(y_etiket, ayar, tohum, x_ham=None, x=None):
    """SGD + momentum (PyTorch biçimi: v <- beta v + g; theta <- theta - eta v)."""
    tohum_sabitle(tohum)
    x_ham = Xh_egt if x_ham is None else x_ham
    x = X_egt if x is None else x
    r_model = np.random.default_rng([tohum, 1])            # ilklendirme
    r_batch = np.random.default_rng([tohum, 2])            # yalnız batch sırası
    r_etiket = np.random.default_rng([tohum, 3])           # tutarsız etiket için yeni çekiliş
    r_artirma = np.random.default_rng([tohum, 4])          # artırma: batch sırasını kaydırmaz
    P = ilklendir(x.shape[1], ayar.gizli, r_model)
    V = {k: np.zeros_like(v) for k, v in P.items()}
    adim, gecmis, y_aktif = 0, [], y_etiket
    bas = time.perf_counter()
    for e in range(ayar.epoch):
        if not ayar.tutarli:                               # HATA biçimi: her epoch yeni rastgele etiket
            y_aktif = r_etiket.integers(0, C, len(y_etiket))
        sira = r_batch.permutation(len(x))
        toplam = 0.0
        for i in range(0, len(x), ayar.batch):
            j = sira[i:i + ayar.batch]
            xb = beyazlat(kaydir(x_ham[j], r_artirma)) if ayar.artirma else x[j]
            kayip, G = kayip_ve_gradyan(P, xb, y_aktif[j])
            toplam += kayip * len(j)
            if ayar.cizelge == "adim":
                eta = ayar.eta0 * ayar.azalma ** (adim / ayar.adim_ref)
            else:
                eta = ayar.eta0 * ayar.azalma ** e
            for k in P:
                if ayar.lam > 0 and k.startswith("W"):
                    G[k] = G[k] + ayar.lam * P[k]          # L2 ağırlık sönümü yalnız ağırlıklara
                V[k] = ayar.beta * V[k] + G[k]
                P[k] = P[k] - eta * V[k]
            adim += 1
        gecmis.append((toplam / len(x), dogruluk(P, x, y_aktif)))   # (ortalama kayıp, eğitim doğruluğu)
    sure = time.perf_counter() - bas
    return {"P": P, "gecmis": gecmis, "sure": sure, "adim": adim, "y_son": y_aktif}


def uyum_epochu(gecmis, esik=99.0):
    """Eğitim doğruluğunun ilk kez eşiği geçtiği epoch (1'den sayılır); yoksa None."""
    for e, (_, acc) in enumerate(gecmis, start=1):
        if acc >= esik:
            return e
    return None


ONBELLEK = {}


def kosu(ayar, p, tohum):
    """Bir koşul + bir tohum. Etiketler tohuma bağlıdır; aynı tohum bütün koşullarda aynı etiketi alır."""
    anahtar = (ayar, p, tohum)
    if anahtar not in ONBELLEK:
        y_boz = etiket_boz(y_egt, p, np.random.default_rng([tohum, 0]))
        s = egit(y_boz, ayar, tohum)
        s["egitim"] = s["gecmis"][-1][1]                   # son epoch, eğitildiği etiketlere göre
        s["test"] = dogruluk(s["P"], X_tst, y_tst)
        s["y_boz"] = y_boz
        ONBELLEK[anahtar] = s
    return ONBELLEK[anahtar]


# ================================================================ istatistik (Ders 08 yardımcıları)
def ders08_yukle(adlar=("t_araligi", "bootstrap_yuzdelik", "esli_t", "wilcoxon_kesin", "holm")):
    """Ders 08 dosyasından yalnız importları ve istenen fonksiyonları al (dosyanın kendi deneyleri koşmaz)."""
    yol = Path(__file__).resolve().parent / "0008_istatistik_karsilastirma.py"
    agac = ast.parse(yol.read_text(encoding="utf-8"))
    govde = [d for d in agac.body if isinstance(d, (ast.Import, ast.ImportFrom))
             or (isinstance(d, ast.FunctionDef) and d.name in adlar)]
    alan = {}
    exec(compile(ast.Module(govde, type_ignores=[]), str(yol), "exec"), alan)
    return [alan[ad] for ad in adlar]


t_araligi, bootstrap_yuzdelik, esli_t, wilcoxon_kesin, holm = ders08_yukle()


def ort_ga(x):
    """t_araligi'ndan ortalama ve %95 GA yarı genişliği: t_{0.975; n-1} * s / sqrt(n)."""
    ort, _, se, tk, _ = t_araligi(x)
    return ort, tk * se


def esli_p(kosul, temel):
    """Ders 08 esli_t (d = kosul - temel). Bütün farklar eşitse s_d = 0 olur, t tanımsızdır: p elle verilir."""
    d = np.asarray(kosul, float) - np.asarray(temel, float)
    if np.all(d == d[0]):
        return 1.0 if d[0] == 0 else 0.0
    return float(esli_t(temel, kosul)[1])


def ozet(degerler):
    m, y = ort_ga(degerler)
    return f"{m:6.2f} ± {y:5.2f}"


def md_tablo(basliklar, satirlar):
    cizgi = "| " + " | ".join(basliklar) + " |"
    ayrac = "|" + "|".join("---" for _ in basliklar) + "|"
    return "\n".join([cizgi, ayrac] + ["| " + " | ".join(str(h) for h in s) + " |" for s in satirlar])


def baslik(metin):
    print(f"\n=== {metin} ===")


BASLANGIC = time.perf_counter()
BASLANGIC_CPU = time.process_time()
print(f"veri: eğitim {N} x {D}, test {len(X_tst)}; sınıf {C}; tohumlar {TOHUMLAR}")
print(f"ayar: {TAM}")

# ================================================================ 2. hata ayıklama günlüğü
baslik("2. Hata ayıklama günlüğü")
gunluk = []


def gunluge_yaz(belirti, hipotez, deney, sonuc, gecti):
    gunluk.append((belirti, hipotez, deney, sonuc, "GEÇTİ" if gecti else "KALDI"))
    print(f"[{len(gunluk)}] {belirti}\n    hipotez: {hipotez}\n    deney  : {deney}\n"
          f"    sonuç  : {sonuc} -> {'GEÇTİ' if gecti else 'KALDI'}")


def param_sayisi(d, h, c):
    return d * h + h + h * c + c


ps_cifar = param_sayisi(28 * 28 * 3, 512, C)
ps_digits = param_sayisi(D, 512, C)
gunluge_yaz("Tablo 1'de MLP 1x512 için 1,209,866 parametre yazıyor; bizim mimari aynı mı?",
            "28x28x3 girdi, 512 gizli, 10 çıktı, sapmalı iki tam bağlı katman",
            "d*h + h + h*C + C formülü",
            f"CIFAR10 girdisiyle {ps_cifar:,d} (tablo 1,209,866); digits ile {ps_digits:,d}; "
            f"örnek başına parametre CIFAR10 {ps_cifar / 50000:.1f}, digits {ps_digits / N:.1f}",
            ps_cifar == 1_209_866)

# Resmî ağırlık yok: bağımsız bir uygulamanın (scikit-learn) eğittiği ağırlıkları "resmî ağırlık" sayarız.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", ConvergenceWarning)
    skl = MLPClassifier(hidden_layer_sizes=(512,), activation="relu", max_iter=60, random_state=0)
    skl.fit(X_egt.astype(np.float64), y_egt)
P_skl = {"W1": skl.coefs_[0], "b1": skl.intercepts_[0], "W2": skl.coefs_[1], "b2": skl.intercepts_[1]}
X_tst64 = X_tst.astype(np.float64)
bizim = dogruluk(P_skl, X_tst64, y_tst)
onlarin = 100 * skl.score(X_tst64, y_tst)
ucuncu = 100 * accuracy_score(y_tst, skl.predict(X_tst64))
farkli = int(np.sum(tahmin(P_skl, X_tst64) != skl.predict(X_tst64)))
z = ileri(P_skl, X_tst64)[0]
p_biz = np.exp(z - z.max(1, keepdims=True))
p_biz /= p_biz.sum(1, keepdims=True)
olas_fark = float(np.abs(p_biz - skl.predict_proba(X_tst64)).max())
gunluge_yaz("Değerlendirme kodumuz doğru mu? Makalenin resmî ağırlığı yok.",
            "dogruluk() bağımsız bir uygulamanın ağırlığıyla onun kendi skorunu vermeli",
            "sklearn MLPClassifier ağırlıklarını ileri() içine yükle; skor, accuracy_score, olasılık karşılaştır",
            f"bizim {bizim:.4f}, sklearn.score {onlarin:.4f}, accuracy_score {ucuncu:.4f}; "
            f"farklı tahmin {farkli}/450; olasılık farkı en çok {olas_fark:.2e}",
            farkli == 0 and bizim == onlarin == ucuncu and olas_fark < 1e-9)

y_rast0 = etiket_boz(y_egt, 1.0, np.random.default_rng([0, 0]))
P0 = ilklendir(D, 512, np.random.default_rng([0, 1]))
acilim = {}
for olcek in (1.0, 0.1, 0.01):                             # son katmanı küçült: logitler küçülür
    Pk = dict(P0, W2=P0["W2"] * olcek)
    zk = ileri(Pk, X_egt)[0]
    s2 = float(zk.var(axis=1).mean())                      # örnek içi logit varyansı σ_z² (ddof=0), ortalama
    delta = float((zk.mean(axis=1) - zk[np.arange(N), y_rast0]).mean())   # δ: ortalama (z_ort - z_y)
    Lk, _ = kayip_ve_gradyan(Pk, X_egt, y_rast0)
    acilim[olcek] = (Lk, np.log(C) + delta + s2 / 2, s2, delta)   # ikinci dereceden açılım: ln C + δ + σ²/2
satir = "; ".join(f"ölçek {k}: L0 = {L:.4f}, açılım {T:.4f} (σ² = {s2:.4f}, δ = {dl:.4f})"
                  for k, (L, T, s2, dl) in acilim.items())
L0 = acilim[1.0][0]
gunluge_yaz("Başlangıç kaybı ln 10 = 2.3026 olmalıydı; 2.82 çıktı.",
            "logitler küçük değil; kayıp yaklaşık ln C + δ + σ²/2 (σ²: örnek içi logit varyansı)",
            "son katmanı 1, 0.1, 0.01 ile ölçekle; kaybı açılımla karşılaştır",
            satir + f"; ln 10 = {np.log(C):.4f}",
            abs(acilim[0.1][0] - acilim[0.1][1]) < 1e-3 and abs(acilim[0.01][0] - np.log(C)) < 0.01)

TEK_ADIM = 200
tek = egit(y_rast0[:32], replace(TAM, epoch=TEK_ADIM), 0, x_ham=Xh_egt[:32], x=X_egt[:32])
gunluge_yaz("Eğitim döngüsü öğrenebiliyor mu?",
            "32 örneklik tek batch ezberlenebilmeli (Ders 06 sırası; eşik: kayıp < 0.01)",
            f"32 örnek, rastgele etiket, {TEK_ADIM} adım",
            f"son eğitim doğruluğu {tek['gecmis'][-1][1]:.1f}%, son kayıp {tek['gecmis'][-1][0]:.4f}",
            tek["gecmis"][-1][1] == 100.0 and tek["gecmis"][-1][0] < 0.01)

ep = egit(y_rast0, replace(TAM, cizelge="epoch"), 0)
ad = kosu(TAM, 1.0, 0)
eta_son_epoch = TAM.eta0 * TAM.azalma ** (TAM.epoch - 1)
eta_son_adim = TAM.eta0 * TAM.azalma ** ((ad["adim"] - 1) / TAM.adim_ref)
gunluge_yaz("Makaledeki çizelge harfiyen (0.95 her epoch'ta) uygulanınca rastgele etiket ezberlenmiyor.",
            "digits epoch'u 43 adım, CIFAR10 epoch'u 391 adım; 0.95/epoch bizde öğrenme oranını ~9 kat hızlı söndürür",
            "aynı tohum: 0.95 her epoch'ta ile 0.95 her 391 adımda",
            f"epoch çizelgesi: eğitim {ep['gecmis'][-1][1]:.2f}% (son eta {eta_son_epoch:.2e}); "
            f"adım çizelgesi: eğitim {ad['egitim']:.2f}% (son eta {eta_son_adim:.2e})",
            ad["egitim"] > ep["gecmis"][-1][1] + 20)

# ================================================================ 3. ana sonuç
baslik("3. Ana sonuç: MLP 1x512, rastgele etiket (p = 1), 5 tohum")
ana = [kosu(TAM, 1.0, t) for t in TOHUMLAR]
egt = [s["egitim"] for s in ana]
tst = [s["test"] for s in ana]
for t, s in zip(TOHUMLAR, ana):
    degisen = 100 * np.mean(s["y_boz"] != y_egt)
    print(f"tohum {t}: eğitim {s['egitim']:6.2f}%  test {s['test']:6.2f}%  "
          f"uyum epoch'u {uyum_epochu(s['gecmis'])}  süre {s['sure']:.1f} s  (değişen etiket {degisen:.1f}%)")
m_egt, y_egt_ga = ort_ga(egt)
m_tst, y_tst_ga = ort_ga(tst)
print(f"eğitim doğruluğu: {m_egt:.2f} ± {y_egt_ga:.2f} (t, %95, n=5); hedef {HEDEF_EGITIM} "
      f"-> hedefin %{100 * m_egt / HEDEF_EGITIM:.2f}'i")
print(f"test doğruluğu  : {m_tst:.2f} ± {y_tst_ga:.2f} (t, %95, n=5); aralık "
      f"[{m_tst - y_tst_ga:.2f}, {m_tst + y_tst_ga:.2f}]; şans düzeyi {100 / C:.2f}; makale {HEDEF_TEST}")
dogru0 = tahmin(ana[0]["P"], X_tst) == y_tst
(alt, ust), _ = bootstrap_yuzdelik(lambda idx: 100 * dogru0[idx].mean(), len(dogru0), 10_000,
                                    np.random.default_rng(9))
print(f"tohum 0 test doğruluğu {100 * dogru0.mean():.2f}; bootstrap %95 GA (450 örnek, B=10000): [{alt:.2f}, {ust:.2f}]")

baslik("3b. Kontrol: gerçek etiket (p = 0), aynı ayar")
gercek = [kosu(TAM, 0.0, t) for t in TOHUMLAR]
print(f"eğitim {ozet([s['egitim'] for s in gercek])}   test {ozet([s['test'] for s in gercek])}   "
      f"uyum epoch'ları {[uyum_epochu(s['gecmis']) for s in gercek]}")
print(f"genelleme açığı: gerçek {np.mean([s['egitim'] - s['test'] for s in gercek]):.2f} puan, "
      f"rastgele {np.mean([s['egitim'] - s['test'] for s in ana]):.2f} puan")

# ================================================================ 4. bozulma taraması
baslik("4. Etiket bozma taraması (Şekil 1b ve 1c karşılığı), 3 tohum")
P_LISTE = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
tarama = {}
for p in P_LISTE:
    ss = [kosu(TAM, p, t) for t in TOHUMLAR[:3]]
    tarama[p] = ss
uyum0 = np.mean([uyum_epochu(s["gecmis"]) for s in tarama[0.0]])
print(" p    değişen%  beklenen%  eğitim%   test hatası%   uyum epoch'u  göreli süre")
onceki = -1.0
monoton = True
for p, ss in tarama.items():
    degisen = np.mean([100 * np.mean(s["y_boz"] != y_egt) for s in ss])
    hata = np.mean([100 - s["test"] for s in ss])
    uy = np.mean([uyum_epochu(s["gecmis"]) for s in ss])
    monoton &= hata > onceki
    onceki = hata
    print(f"{p:3.1f}   {degisen:7.2f}   {100 * p * (C - 1) / C:7.2f}   {np.mean([s['egitim'] for s in ss]):6.2f}"
          f"   {hata:9.2f}      {uy:8.1f}      {uy / uyum0:6.2f}")
print(f"test hatası p ile kesin artıyor mu: {monoton}")

def ablation_tablosu(sonuc, olcut):
    adlar = list(sonuc)
    temel = sonuc[adlar[0]]
    pler, wler, dler = [], [], []
    for ad_ in adlar[1:]:
        d = np.asarray(sonuc[ad_]) - np.asarray(temel)
        pler.append(esli_p(sonuc[ad_], temel))
        wler.append(wilcoxon_kesin(d)[3])                  # Ders 08: kesin p; bütün farklar sıfırsa 1
        dler.append(d)
    ph = holm(pler)[0]
    satirlar = [[adlar[0], ozet(temel), "—", "—", "—", "—", len(temel)]]
    for i, ad_ in enumerate(adlar[1:]):
        m, y = ort_ga(dler[i])
        satirlar.append([ad_, ozet(sonuc[ad_]), f"{m:+.2f} ± {y:.2f}", f"{pler[i]:.4f}",
                         f"{ph[i]:.4f}", f"{wler[i]:.4f}", len(temel)])
    print(md_tablo(["koşul", f"{olcut} (ort ± GA)", "fark (ort ± GA)", "p eşli t", "p Holm",
                    "p Wilcoxon", "tohum"], satirlar))
    return ph


# ================================================================ 5. ablation
baslik("5a. Ablation A: rastgele etiket, eğitim doğruluğu (ana bileşenler çıkarılır)")
kosullar_a = [
    ("tam: MLP 1x512, sabit etiket", TAM),
    ("- gizli katman (doğrusal)", replace(TAM, gizli=0)),
    ("- genişlik (512 -> 16)", replace(TAM, gizli=16)),
    ("- etiket tutarlılığı", replace(TAM, tutarli=False)),
    ("+ ağırlık sönümü 5e-4", replace(TAM, lam=5e-4)),
]
sonuc_a = {ad_: [kosu(a, 1.0, t)["egitim"] for t in TOHUMLAR] for ad_, a in kosullar_a}
ph_a = ablation_tablosu(sonuc_a, "eğitim %")
for ad_, d in sonuc_a.items():
    print(f"{ad_:30s} tohumlar: {[round(v, 2) for v in d]}")
baslik("5b. Ablation B: gerçek etiket, test doğruluğu (açık düzenlileştirme çıkarılır)")
REG = replace(TAM, lam=5e-4, artirma=True)
kosullar_b = [
    ("tam: artırma + ağırlık sönümü", REG),
    ("- artırma", replace(REG, artirma=False)),
    ("- ağırlık sönümü", replace(REG, lam=0.0)),
    ("- ikisi de (Tablo 1 'no/no')", TAM),
]
sonuc_b = {ad_: [kosu(a, 0.0, t)["test"] for t in TOHUMLAR] for ad_, a in kosullar_b}
ph_b = ablation_tablosu(sonuc_b, "test %")
for ad_, d in sonuc_b.items():
    print(f"{ad_:30s} tohumlar: {[round(v, 2) for v in d]}")
print("Wilcoxon, n=5, iki yanlı en küçük p:", 2 / 2 ** 5, "| wilcoxon_kesin, beş fark aynı işaretli:",
      wilcoxon_kesin([-1.0, -2.0, -3.0, -4.0, -5.0])[3])

# ================================================================ 6. şekiller ve özet
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
renk = plt.cm.viridis(np.linspace(0, 0.9, len(P_LISTE)))
for k, p in enumerate(P_LISTE):
    g = np.array(tarama[p][0]["gecmis"])
    ax[0].plot(np.arange(1, len(g) + 1) * ana[0]["adim"] / TAM.epoch / 1000, g[:, 0], color=renk[k],
               label=f"p = {p:.1f}")
ax[0].set_xlabel("bin adım")
ax[0].set_ylabel("eğitim kaybı (ortalama)")
ax[0].set_title("(a) öğrenme eğrileri, tohum 0")
ax[0].legend(fontsize=8)
uy = [np.mean([uyum_epochu(s["gecmis"]) for s in tarama[p]]) / uyum0 for p in P_LISTE]
ax[1].plot(P_LISTE, uy, "o-")
ax[1].set_xlabel("etiket bozma oranı p")
ax[1].set_ylabel("göreli uyum süresi (p=0'a göre)")
ax[1].set_title("(b) yakınsama yavaşlaması, 3 tohum")
hata = [np.mean([100 - s["test"] for s in tarama[p]]) for p in P_LISTE]
ax[2].plot(P_LISTE, hata, "o-", label="ölçülen")
ax[2].axhline(100 * (1 - 1 / C), ls="--", color="gray", label="şans: 90")
ax[2].set_xlabel("etiket bozma oranı p")
ax[2].set_ylabel("test hatası (%)")
ax[2].set_title("(c) genelleme hatası, 3 tohum")
ax[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig(CIKTI / "0009_bozulma.png", dpi=120)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for eks, sonuc, etik in ((ax[0], sonuc_a, "eğitim doğruluğu (%), rastgele etiket"),
                         (ax[1], sonuc_b, "test doğruluğu (%), gerçek etiket")):
    adlar = list(sonuc)
    for i, ad_ in enumerate(adlar):
        eks.scatter(sonuc[ad_], np.full(len(sonuc[ad_]), i), s=18)
        m, y = ort_ga(sonuc[ad_])
        eks.errorbar(m, i, xerr=y, fmt="k|", capsize=4)
    eks.set_yticks(range(len(adlar)))
    eks.set_yticklabels(adlar, fontsize=8)
    eks.invert_yaxis()
    eks.set_xlabel(etik)
ax[0].set_title("Ablation A: nokta = tohum, çubuk = %95 t GA")
ax[1].set_title("Ablation B: nokta = tohum, çubuk = %95 t GA")
fig.tight_layout()
fig.savefig(CIKTI / "0009_ablation.png", dpi=120)
plt.close(fig)

baslik("6. Özet ve eşikler")
toplam_sure = time.perf_counter() - BASLANGIC
cpu_sure = time.process_time() - BASLANGIC_CPU             # süreç CPU süresi (bütün iş parçacıkları)
egitim_sure = sum(s["sure"] for s in ONBELLEK.values())
print(f"koşu sayısı (önbellekte tekil) {len(ONBELLEK)}; eğitim süresi toplamı {egitim_sure:.0f} s; "
      f"betik toplamı {toplam_sure:.0f} s")
print(f"GPU saati: 0 (yalnız CPU); CPU süresi (process_time): {cpu_sure:.0f} s = {cpu_sure / 3600:.3f} saat; "
      f"duvar saati {toplam_sure / 3600:.3f} saat")
esikler = [
    ("E1 parametre sayısı Tablo 1 ile aynı", gunluk[0][4] == "GEÇTİ"),
    ("E2 değerlendirme kodu bağımsız uygulamayla aynı (resmî ağırlık yok)", gunluk[1][4] == "GEÇTİ"),
    ("E3 başlangıç kaybı: açılım (ölçek 0.1) ve ln 10 (ölçek 0.01)", gunluk[2][4] == "GEÇTİ"),
    ("E4 tek batch ezberlendi (kayıp < 0.01)", gunluk[3][4] == "GEÇTİ"),
    (f"E5 ana sonuç: eğitim ort. >= hedefin %99'u ({0.99 * HEDEF_EGITIM:.2f})", m_egt >= 0.99 * HEDEF_EGITIM),
    ("E6 rastgele etikette test GA'sı şans düzeyini (10) içerir",
     m_tst - y_tst_ga <= 100 / C <= m_tst + y_tst_ga),
    ("E7 test hatası p ile kesin artar", monoton),
    ("E8 gerçek etikette eğitim doğruluğu 100", all(s["egitim"] == 100.0 for s in gercek)),
    ("E9 en az 3 tohum", len(TOHUMLAR) >= 3),
]
for ad_, ok in esikler:
    print(f"{ad_:70s} {'GEÇTİ' if ok else 'KALDI'}")
print("PNG: 0009_bozulma.png, 0009_ablation.png")
