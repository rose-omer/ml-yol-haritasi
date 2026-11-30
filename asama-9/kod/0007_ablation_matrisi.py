"""Ders 0007: deney tasarımı ve ablation.

Ne yapar:
  1. Elle örnekleri doğrular: 2x2 faktöriyel etkiler, Dodge ve ark. beklenen en iyi doğrulama
     başarımı (Denklem 8), deney matrisinin koşu sayısı.
  2. Deney matrisini YAML'dan okur; tek değişken kuralını denetler; her koşul için ayrı çalışma
     klasörü açar (config.yaml yazar).
  3. Pilot koşuyla süre tahmin eder; bütçeyi aşan matrisi çalıştırmaz.
  4. Her koşulu aynı hesap bütçesiyle (aynı gradyan adımı), aynı ayar çabasıyla (aynı öğrenme oranı
     ızgarası) ve aynı değerlendirme fonksiyonuyla koşar. Karar doğrulamada; test yalnız sonda.
  5. Klasörlerdeki sonuc.json dosyalarını okuyup Markdown ablation tablosu üretir. Bu kısım ikinci
     betik olarak tek başına da çalışır: --yalniz-tablo seçeneği yalnız klasörlerden tablo üretir.
  6. 2x2 faktöriyel etkileşimi, beklenti-sonuç karşılaştırmasını (olumsuz sonuçlar dahil) ve
     eşit olmayan ayar çabasının etkisini (Dodge eğrisi) raporlar; deney günlüğü yazar; 3 PNG çizer.

Veri: scikit-learn rakam kümesi (8x8 gri görüntü, 1797 örnek). Model: tek gizli katmanlı MLP.
Çalıştırma (depo kökünden):
  asama-2/.venv/Scripts/python.exe asama-9/kod/0007_ablation_matrisi.py
  asama-2/.venv/Scripts/python.exe asama-9/kod/0007_ablation_matrisi.py --yalniz-tablo
"""
import importlib
import json
import math
import os
import platform
import random
import sys
import time
import warnings
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
import yaml
from sklearn.datasets import load_digits
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier

sys.stdout.reconfigure(encoding="utf-8")

CIKTI = Path(__file__).resolve().parent / "cikti"
KOSU_KOK = CIKTI / "0007_kosular"                  # her koşul için bir alt klasör
MATRIS_DOSYASI = CIKTI / "0007_deney_matrisi.yaml"

# Deney matrisi koşudan ÖNCE yazılır: soru, ölçüt, bütçe, koşullar ve her koşulun beklentisi.
MATRIS_YAML = """\
soru: >-
  8x8 rakam sınıflandırmada tam modelin üç bileşeni (S: girdi standardizasyonu,
  G: gürültü artırması, C: L2 cezası) test doğruluğuna ayrı ayrı ne kadar katkı yapar?
karar_olcutu: dogrulama_dogrulugu      # öğrenme oranı seçimi doğrulamada; test yalnız sonda
butce:
  adim: 600                            # her koşulda gradyan güncellemesi (aynı hesap bütçesi)
  batch: 50
  gizli: 32
  tohumlar: [0, 1, 2, 3, 4]
  lr_izgarasi: [0.001, 0.003, 0.01, 0.03, 0.1]   # her koşul için aynı ayar çabası
  en_cok_saniye: 600
referans:                              # tam model
  standardizasyon: true
  artirma: gurultu                     # yok | gurultu | kaydirma
  sigma: 0.15
  kopya: 4
  alpha: 0.03                          # L2 cezası; 0.0 = bileşen yok
kosullar:
  - {ad: tam, tur: referans, degisiklik: {}}
  - {ad: eksi_G, tur: cikarma, degisiklik: {artirma: yok},
     beklenti: {yon: dusus, esik: 1.0}}
  - {ad: eksi_S, tur: cikarma, degisiklik: {standardizasyon: false},
     beklenti: {yon: dusus, esik: 0.5}}
  - {ad: eksi_C, tur: cikarma, degisiklik: {alpha: 0.0},
     beklenti: {yon: dusus, esik: 0.5}}
  - {ad: G_yerine_kaydirma, tur: degistirme, degisiklik: {artirma: kaydirma},
     beklenti: {yon: fark_yok, esik: 0.5}}
  - {ad: sigma_0.05, tur: tarama, degisiklik: {sigma: 0.05},
     beklenti: {yon: fark_yok, esik: 0.5}}
  - {ad: sigma_0.30, tur: tarama, degisiklik: {sigma: 0.30},
     beklenti: {yon: fark_yok, esik: 0.5}}
  - {ad: eksi_G_eksi_C, tur: faktoriyel, degisiklik: {artirma: yok, alpha: 0.0}}
  - {ad: temel, tur: temel_cizgi, degisiklik: {artirma: yok, standardizasyon: false, alpha: 0.0},
     beklenti: {yon: dusus, esik: 2.0}}
"""
TUR_SIRASI = ["referans", "cikarma", "degistirme", "tarama", "faktoriyel", "temel_cizgi"]
TEK_DEGISKEN_TURLERI = {"cikarma", "degistirme", "tarama"}


# ---------------------------------------------------------------- tohum (Aşama 3, Ders 0030)
def tohum_sabitle(tohum, deterministik=False):
    """Bütün rastgelelik kaynaklarını tek tohumdan kur. Torch varsa onu da kur."""
    os.environ["PYTHONHASHSEED"] = str(tohum)        # yalnız alt süreçlere etkir; bu süreç zaten başladı
    random.seed(tohum)                               # Python rastgele sayıları
    np.random.seed(tohum)                            # NumPy global üreteci
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return None                                  # torch yok: burada biter
    torch.manual_seed(tohum)                         # CPU ve CUDA üreteçleri
    torch.cuda.manual_seed_all(tohum)                # çok GPU için açık çağrı (zararsız)
    if deterministik:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")   # CUDA başlamadan önce kurulmalı
        torch.backends.cudnn.benchmark = False       # algoritma seçimi sabit
        torch.backends.cudnn.deterministic = True    # cuDNN evrişimleri deterministik
        torch.use_deterministic_algorithms(True, warn_only=True)   # deterministiği olmayan işlem uyarı verir
    return torch


# ---------------------------------------------------------------- 1. elle örnek yardımcıları
def faktoriyel_etkiler(y00, y10, y01, y11):
    """2x2 tasarım. İlk indis A, ikinci indis B (0 = yok, 1 = var). x = -1/+1 kodlamasıyla
    y = mu + a*xA + b*xB + c*xA*xB modelinin katsayıları ve farkların farkı."""
    mu = (y00 + y10 + y01 + y11) / 4
    a = (-y00 + y10 - y01 + y11) / 4
    b = (-y00 - y10 + y01 + y11) / 4
    c = (y00 - y10 - y01 + y11) / 4
    farklarin_farki = (y11 - y01) - (y10 - y00)
    return mu, a, b, c, farklarin_farki


def beklenen_en_iyi(degerler, n):
    """Dodge ve ark. (2019) Denklem 8: N gözlemden, n denemelik bütçede beklenen en iyi değer.
    Makalede Denklem 7'de payda n yazılı; ampirik dağılım N gözlemle kurulduğu için burada N kullanılır."""
    v = np.asarray(degerler, dtype=float)
    N = len(v)
    toplam = 0.0
    for u in np.unique(v):
        f_le = np.sum(v <= u) / N                    # P(V <= u)
        f_lt = np.sum(v < u) / N                     # P(V < u)
        toplam += u * (f_le ** n - f_lt ** n)        # u * P(V*_n = u)
    return toplam


def kosu_sayisi(K, izgara, tohum):
    """Ayar koşuları K*|izgara|*n, test için yeniden koşu K*n."""
    return K * izgara * tohum + K * tohum


# ---------------------------------------------------------------- 2. matris ve klasörler
def matris_oku(yol):
    with open(yol, encoding="utf-8") as f:
        return yaml.safe_load(f)


def kosul_ayari(matris, kosul):
    """Referans ayarın üstüne koşulun değişikliğini yazar."""
    ayar = dict(matris["referans"])
    for anahtar, deger in kosul["degisiklik"].items():
        if anahtar not in ayar:
            raise KeyError(f"{kosul['ad']}: bilinmeyen anahtar {anahtar}")
        ayar[anahtar] = deger
    return ayar


def matris_denetle(matris):
    """Tek değişken kuralı: çıkarma, değiştirme ve taramada referanstan tam bir öğe farklı olmalı."""
    adlar = [k["ad"] for k in matris["kosullar"]]
    if len(set(adlar)) != len(adlar):
        raise ValueError("koşul adları tekrar ediyor")
    if sum(k["tur"] == "referans" for k in matris["kosullar"]) != 1:
        raise ValueError("tam bir referans koşulu olmalı")
    satirlar = []
    for k in matris["kosullar"]:
        ayar = kosul_ayari(matris, k)
        fark = [a for a in ayar if ayar[a] != matris["referans"][a]]
        if k["tur"] in TEK_DEGISKEN_TURLERI and len(fark) != 1:
            raise ValueError(f"{k['ad']}: tek değişken kuralı bozuk, değişen öğeler {fark}")
        satirlar.append((k["ad"], k["tur"], fark))
    return satirlar


def klasorleri_ac(matris, kok):
    """Her koşul için kok/<ad>/config.yaml yazar. Var olan klasörün üstüne yazar (silmez)."""
    for k in matris["kosullar"]:
        klasor = kok / k["ad"]
        klasor.mkdir(parents=True, exist_ok=True)
        config = {"ad": k["ad"], "tur": k["tur"], "ayar": kosul_ayari(matris, k),
                  "butce": matris["butce"], "beklenti": k.get("beklenti")}
        with open(klasor / "config.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)
    return sorted(p.name for p in kok.iterdir() if p.is_dir())


# ---------------------------------------------------------------- 3-4. veri, eğitim, tek değerlendirme
def veri_yukle():
    X, y = load_digits(return_X_y=True)
    X = X / 16.0                                     # piksel 0..16 -> 0..1
    p = np.random.default_rng(0).permutation(len(y)) # bölme bütün koşullarda aynı (tohum 0)
    eg, dg, ts = p[:100], p[100:800], p[800:]
    return (X[eg], y[eg]), (X[dg], y[dg]), (X[ts], y[ts])


def artir(X, y, ayar, rng):
    """G: Gaussian gürültü kopyaları; basit karşılığı: 1 piksel dairesel kaydırma kopyaları."""
    if ayar["artirma"] == "yok":
        return X, y
    kopyalar = []
    if ayar["artirma"] == "gurultu":
        for _ in range(ayar["kopya"]):
            kopyalar.append(np.clip(X + rng.normal(0.0, ayar["sigma"], X.shape), 0.0, 1.0))
    elif ayar["artirma"] == "kaydirma":
        im = X.reshape(-1, 8, 8)
        for dy, dx in [(0, 1), (0, -1), (1, 0), (-1, 0)][:ayar["kopya"]]:
            kopyalar.append(np.roll(im, (dy, dx), axis=(1, 2)).reshape(-1, 64))
    else:
        raise ValueError(ayar["artirma"])
    return np.concatenate([X] + kopyalar), np.tile(y, 1 + len(kopyalar))


def egit(ayar, butce, lr, tohum, egitim):
    """Bir koşu. Dönüş: (model, dönüştürücü, atılan adım sayısı)."""
    tohum_sabitle(tohum)
    rng = np.random.default_rng(tohum)
    X, y = artir(*egitim, ayar, rng)
    if ayar["standardizasyon"]:
        ort, ss = X.mean(axis=0), X.std(axis=0) + 1e-8   # yalnız eğitim verisinden
        donustur = lambda Z: (Z - ort) / ss
    else:
        donustur = lambda Z: Z
    adim_epoch = math.ceil(len(X) / butce["batch"])
    epoch = butce["adim"] // adim_epoch              # aynı adım bütçesi: artırılmış veri daha az epoch
    model = MLPClassifier(hidden_layer_sizes=(butce["gizli"],), alpha=ayar["alpha"],
                          batch_size=butce["batch"], learning_rate_init=lr, max_iter=epoch,
                          tol=0.0, n_iter_no_change=epoch + 1, random_state=tohum)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(donustur(X), y)
    return model, donustur, model.n_iter_ * adim_epoch


def degerlendir(model, donustur, veri):
    """Bütün koşulların kullandığı TEK değerlendirme kodu: doğruluk (%)."""
    X, y = veri
    return 100.0 * float(np.mean(model.predict(donustur(X)) == y))


def kosulu_calistir(matris, kosul, veri):
    """Ayar: lr ızgarası x tohumlar, yalnız doğrulama. Seçim: ortalama doğrulaması en yüksek lr.
    Son ölçüm: seçilen lr ile her tohum yeniden eğitilir; test burada ve yalnız bir kez okunur."""
    egitim, dogrulama, test = veri
    butce, ayar = matris["butce"], kosul_ayari(matris, kosul)
    klasor = KOSU_KOK / kosul["ad"]
    t0 = time.perf_counter()
    kayit = []
    with open(klasor / "ayar_kayitlari.jsonl", "w", encoding="utf-8") as f:
        for lr in butce["lr_izgarasi"]:
            for s in butce["tohumlar"]:
                model, don, adim = egit(ayar, butce, lr, s, egitim)
                d = degerlendir(model, don, dogrulama)
                kayit.append((lr, s, d))
                f.write(json.dumps({"lr": lr, "tohum": s, "dogrulama": d, "adim": adim}) + "\n")
    ort = {lr: np.mean([d for l, _, d in kayit if l == lr]) for lr in butce["lr_izgarasi"]}
    lr_sec = max(butce["lr_izgarasi"], key=lambda lr: ort[lr])   # eşitlikte ızgaradaki ilk lr
    dog, tst, adimlar = [], [], []
    for s in butce["tohumlar"]:
        model, don, adim = egit(ayar, butce, lr_sec, s, egitim)
        d = degerlendir(model, don, dogrulama)
        onceki = [x for l, t, x in kayit if l == lr_sec and t == s][0]
        if d != onceki:
            raise RuntimeError(f"{kosul['ad']} tohum {s}: yeniden koşu aynı doğrulamayı vermedi")
        dog.append(d)
        tst.append(degerlendir(model, don, test))
        adimlar.append(adim)
    sonuc = {"ad": kosul["ad"], "tur": kosul["tur"], "lr": lr_sec, "tohumlar": butce["tohumlar"],
             "dogrulama": dog, "test": tst, "adim": adimlar,
             "sure_sn": round(time.perf_counter() - t0, 2)}
    with open(klasor / "sonuc.json", "w", encoding="utf-8") as f:
        json.dump(sonuc, f, indent=1)
    return sonuc


# ---------------------------------------------------------------- 5. ablation tablosu (Markdown)
def sonuclari_oku(kok):
    sonuclar = {}
    for yol in sorted(kok.glob("*/sonuc.json")):
        with open(yol, encoding="utf-8") as f:
            s = json.load(f)
        sonuclar[s["ad"]] = s
    return sonuclar


def tablo_uret(matris, sonuclar):
    """Satır sırası: referans, çıkarmalar, değiştirme, tarama, faktöriyel, temel çizgi.
    Δ: aynı tohumdaki test farklarının ortalaması (satır - tam); s_d: bu farkların standart sapması."""
    ref_ad = next(k["ad"] for k in matris["kosullar"] if k["tur"] == "referans")
    ref = np.array(sonuclar[ref_ad]["test"])
    sira = sorted(matris["kosullar"], key=lambda k: TUR_SIRASI.index(k["tur"]))
    satirlar = ["| # | Koşul | Tür | Değişiklik | lr | Doğrulama (%) | Test (%) | Δ test | s_d | n | Not |",
                "|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, k in enumerate(sira, 1):
        s = sonuclar[k["ad"]]
        dg, ts = np.array(s["dogrulama"]), np.array(s["test"])
        degisiklik = ", ".join(f"{a}={v}" for a, v in k["degisiklik"].items()) or "—"
        if k["tur"] == "referans":
            delta, sd, not_ = "—", "—", "referans satırı"
        else:
            d = ts - ref                             # eşli: aynı tohum, aynı test örnekleri
            delta, sd = f"{d.mean():+.2f}", f"{d.std(ddof=1):.2f}"
            not_ = "gürültü içinde" if abs(d.mean()) < d.std(ddof=1) else ""
        satirlar.append(f"| {i} | {k['ad']} | {k['tur']} | {degisiklik} | {s['lr']:g} | "
                        f"{dg.mean():.2f} ± {dg.std(ddof=1):.2f} | {ts.mean():.2f} ± {ts.std(ddof=1):.2f} | "
                        f"{delta} | {sd} | {len(ts)} | {not_} |")
    return "\n".join(satirlar)


def beklenti_denetle(kosul, delta):
    b = kosul.get("beklenti")
    if not b:
        return "—"
    if b["yon"] == "dusus":
        return "tuttu" if delta <= -b["esik"] else "TUTMADI"
    return "tuttu" if abs(delta) < b["esik"] else "TUTMADI"


# ---------------------------------------------------------------- 6. Dodge: ayar çabası
def rastgele_arama(matris, kosul_ad, N, veri):
    """lr log-düzgün [1e-4, 1e-1] aralığından N deneme (ızgarayı kapsar); deneme i tohum i ile.
    Yalnız doğrulama."""
    kosul = next(k for k in matris["kosullar"] if k["ad"] == kosul_ad)
    ayar = kosul_ayari(matris, kosul)
    lrler = 10 ** np.random.default_rng(100).uniform(-4, -1, N)   # iki ailede aynı lr listesi
    sonuc = []
    for i, lr in enumerate(lrler):
        model, don, _ = egit(ayar, matris["butce"], float(lr), i, veri[0])
        sonuc.append(degerlendir(model, don, veri[1]))
    return sonuc


def yalniz_tablo():
    """İkinci betik: yalnız matris dosyasını ve klasörlerdeki sonuc.json dosyalarını okur."""
    matris = matris_oku(MATRIS_DOSYASI)
    tablo = tablo_uret(matris, sonuclari_oku(KOSU_KOK))
    (CIKTI / "0007_ablation.md").write_text("# Ablation tablosu\n\n" + tablo + "\n", encoding="utf-8")
    print(tablo)


def main():
    CIKTI.mkdir(exist_ok=True)
    print("Ortam: Python", platform.python_version(), "| NumPy", np.__version__,
          "| scikit-learn", sklearn.__version__, "| PyYAML", yaml.__version__)

    print("\n=== 1. Elle örnekler ===")
    mu, a, b, c, ff = faktoriyel_etkiler(90.0, 93.0, 91.0, 93.5)
    print(f"2x2: mu={mu:.3f} a(A)={a:.3f} b(B)={b:.3f} c(AxB)={c:.3f} farkların farkı={ff:.2f}")
    print(f"     tamdan A çıkarma farkı y11-y01={93.5 - 91.0:.2f} = 2a+2c={2 * a + 2 * c:.2f};"
          f" temele A ekleme farkı y10-y00={93.0 - 90.0:.2f} = 2a-2c={2 * a - 2 * c:.2f}")
    v = [0.90, 0.92, 0.92, 0.95]
    print("Dodge Denk. 8, v =", v)
    for n in (1, 2, 4):
        print(f"  n={n}: E[V*_n] = {beklenen_en_iyi(v, n):.6f}")
    print(f"  n=1 ortalamaya eşit mi: {abs(beklenen_en_iyi(v, 1) - np.mean(v)) < 1e-12}")
    tam_e, eksi_e = np.array([91.2, 90.8, 91.5]), np.array([89.9, 89.6, 90.4])
    d = eksi_e - tam_e                               # aynı tohumdaki fark (eşli)
    print(f"Eşli fark: d={np.round(d, 2)} Δ={d.mean():+.2f} s_d={d.std(ddof=1):.2f}")
    print("Koşu sayısı K=9, |lr|=5, n=5:", kosu_sayisi(9, 5, 5), "+ Dodge 2x20 =", kosu_sayisi(9, 5, 5) + 40,
          "+ eşit epoch denemesi 5 =", kosu_sayisi(9, 5, 5) + 45)

    print("\n=== 2. Matris: YAML -> denetim -> klasörler ===")
    MATRIS_DOSYASI.write_text(MATRIS_YAML, encoding="utf-8")
    matris = matris_oku(MATRIS_DOSYASI)
    print("Soru:", matris["soru"])
    for ad, tur, fark in matris_denetle(matris):
        print(f"  {ad:18s} {tur:12s} değişen öğe sayısı={len(fark)} {fark}")
    bozuk = {"referans": matris["referans"],
             "kosullar": [{"ad": "tam", "tur": "referans", "degisiklik": {}},
                          {"ad": "kotu", "tur": "cikarma", "degisiklik": {"alpha": 0.0, "sigma": 0.3}}]}
    try:
        matris_denetle(bozuk)
    except ValueError as e:
        print("  Bozuk matris yakalandı:", e)
    klasorler = klasorleri_ac(matris, KOSU_KOK)
    print(f"  {len(klasorler)} klasör:", ", ".join(klasorler))

    print("\n=== 3. Bütçe: pilot koşu ile süre tahmini ===")
    veri = veri_yukle()
    print("Bölme (eğitim/doğrulama/test):", len(veri[0][1]), len(veri[1][1]), len(veri[2][1]))
    b = matris["butce"]
    K = len(matris["kosullar"])
    R = kosu_sayisi(K, len(b["lr_izgarasi"]), len(b["tohumlar"])) + 2 * 20 + len(b["tohumlar"])
    tohum_sabitle(0)                                 # ilk çağrı torch'u yükler; pilot süresine katma
    t0 = time.perf_counter()
    for kosul_ad in ("tam", "temel"):
        k = next(k for k in matris["kosullar"] if k["ad"] == kosul_ad)
        egit(kosul_ayari(matris, k), b, 0.001, 99, veri[0])
    t_pilot = (time.perf_counter() - t0) / 2
    tahmin = R * t_pilot
    print(f"Toplam koşu R={R}, pilot ortalama {t_pilot:.2f} sn/koşu, tahmin {tahmin:.0f} sn,"
          f" sınır {b['en_cok_saniye']} sn -> {'BAŞLA' if tahmin <= b['en_cok_saniye'] else 'DUR'}")
    if tahmin > b["en_cok_saniye"]:
        sys.exit("Bütçe aşılıyor: matrisi küçült.")

    print("\n=== 4. Koşular (ayar doğrulamada, test yalnız sonda) ===")
    t_bas = time.perf_counter()
    for k in matris["kosullar"]:
        s = kosulu_calistir(matris, k, veri)
        print(f"  {k['ad']:18s} lr={s['lr']:<7g} adım={s['adim'][0]} doğrulama={np.mean(s['dogrulama']):.2f}"
              f" test={np.mean(s['test']):.2f} ({s['sure_sn']:.1f} sn)")
        if s["lr"] in (b["lr_izgarasi"][0], b["lr_izgarasi"][-1]):
            print("    UYARI: seçilen lr ızgaranın kenarında; ızgarayı o yönde genişlet")

    print("\n=== 5. Ablation tablosu (klasörlerden okunarak) ===")
    sonuclar = sonuclari_oku(KOSU_KOK)
    tablo = tablo_uret(matris, sonuclar)
    (CIKTI / "0007_ablation.md").write_text("# Ablation tablosu\n\n" + tablo + "\n", encoding="utf-8")
    print(tablo)

    print("\n=== 6a. Beklenti ve sonuç (olumsuz sonuçlar dahil) ===")
    ref = np.array(sonuclar["tam"]["test"])
    beklenti_satirlari = []
    for k in matris["kosullar"]:
        if k["tur"] == "referans":
            continue
        delta = float(np.mean(np.array(sonuclar[k["ad"]]["test"]) - ref))
        durum = beklenti_denetle(k, delta)
        b_ = k.get("beklenti")
        metin = "—" if not b_ else (f"en az {b_['esik']} puan düşüş" if b_["yon"] == "dusus"
                                    else f"mutlak Δ < {b_['esik']}")
        beklenti_satirlari.append((k["ad"], metin, delta, durum))
        print(f"  {k['ad']:18s} beklenti: {metin:22s} Δ={delta:+.2f} -> {durum}")

    print("\n=== 6b. 2x2 faktöriyel (G x C, S açık), test ===")
    hucre = {(0, 0): "eksi_G_eksi_C", (1, 0): "eksi_C", (0, 1): "eksi_G", (1, 1): "tam"}
    y = {g: np.array(sonuclar[ad]["test"]) for g, ad in hucre.items()}
    mu, a, b2, c, ff = faktoriyel_etkiler(*(y[g].mean() for g in [(0, 0), (1, 0), (0, 1), (1, 1)]))
    ff_tohum = (y[(1, 1)] - y[(0, 1)]) - (y[(1, 0)] - y[(0, 0)])
    for g, ad in hucre.items():
        print(f"  G={g[0]} C={g[1]} ({ad:14s}): {y[g].mean():.2f}")
    print(f"  mu={mu:.3f} a(G)={a:.3f} b(C)={b2:.3f} c(GxC)={c:.3f}")
    print(f"  G'nin etkisi C yokken {y[(1, 0)].mean() - y[(0, 0)].mean():+.2f}, C varken"
          f" {y[(1, 1)].mean() - y[(0, 1)].mean():+.2f}; farkların farkı={ff:+.2f}")
    tek_toplam = (y[(0, 1)].mean() - y[(1, 1)].mean()) + (y[(1, 0)].mean() - y[(1, 1)].mean())
    print(f"  Tek tek çıkarma farklarının toplamı {tek_toplam:+.2f}; ikisini birlikte çıkarma"
          f" {y[(0, 0)].mean() - y[(1, 1)].mean():+.2f}")
    print("  tohum başına farkların farkı:", np.round(ff_tohum, 2), f"s={ff_tohum.std(ddof=1):.2f}")

    print("\n=== 6c. Ayar çabası: Dodge beklenen en iyi doğrulama (N=20 rastgele lr) ===")
    arama = {ad: rastgele_arama(matris, ad, 20, veri) for ad in ("temel", "tam")}
    egriler = {ad: [beklenen_en_iyi(v, n) for n in range(1, 21)] for ad, v in arama.items()}
    for ad in arama:
        e = egriler[ad]
        print(f"  {ad:6s} E[V*_1]={e[0]:.2f} E[V*_5]={e[4]:.2f} E[V*_20]={e[19]:.2f} gözlenen en iyi={max(arama[ad]):.2f}")
    print(f"  Adil fark (ikisi de n=20): {egriler['tam'][19] - egriler['temel'][19]:+.2f}")
    print(f"  Adil olmayan fark (tam n=20, temel n=1): {egriler['tam'][19] - egriler['temel'][0]:+.2f}")
    print("\n=== 6d. Hesap bütçesi: eşit epoch (G'li model 5 kat adım) ve eşit adım ===")
    k_tam = next(k for k in matris["kosullar"] if k["ad"] == "tam")
    b_epoch = dict(b, adim=5 * b["adim"])           # artırılmış veri 5 kat: eşit epoch = 5 kat adım
    tam_uzun = []
    for s_ in b["tohumlar"]:
        model, don, adim = egit(kosul_ayari(matris, k_tam), b_epoch, sonuclar["tam"]["lr"], s_, veri[0])
        tam_uzun.append(degerlendir(model, don, veri[2]))
    eksi_g = np.array(sonuclar["eksi_G"]["test"])
    print(f"  tam {adim} adım: test {np.mean(tam_uzun):.2f}; eksi_G {b['adim']} adım: test {eksi_g.mean():.2f}")
    print(f"  G'nin katkısı eşit epoch ile {np.mean(tam_uzun) - eksi_g.mean():+.2f},"
          f" eşit adım ile {ref.mean() - eksi_g.mean():+.2f}")
    toplam_sure = time.perf_counter() - t_bas
    print(f"\nGerçek süre (koşular + arama): {toplam_sure:.0f} sn; tahmin {tahmin:.0f} sn")

    # deney günlüğü (Schulman'ın günlük girdisi biçiminde: ne yapıldı, sonuç, sonraki adım)
    gunluk = [f"# Deney günlüğü — {date.today().isoformat()}", "", "## Soru", matris["soru"], "",
              "## Yapılan", f"{K} koşul x {len(b['lr_izgarasi'])} lr x {len(b['tohumlar'])} tohum;"
              f" her koşul {b['adim']} adım. Süre {toplam_sure:.0f} sn.", "", "## Beklenti ve sonuç",
              "| Koşul | Beklenti | Δ test | Durum |", "|---|---|---|---|"]
    gunluk += [f"| {ad} | {m} | {d:+.2f} | {du} |" for ad, m, d, du in beklenti_satirlari]
    gunluk += ["", "## Olumsuz sonuçlar (tutmayan beklentiler)"]
    gunluk += [f"- {ad}: beklenti {m}, gözlenen Δ {d:+.2f}" for ad, m, d, du in beklenti_satirlari
               if du == "TUTMADI"] or ["- yok"]
    gunluk += ["", "## Sonraki adım",
               f"- G x C farkların farkı {ff:+.2f} puan: G ve C toplamsal değil; tek satırlık çıkarma yetmez.",
               "- Test kümesi bu soru için kullanıldı; yeni soru yeni doğrulama ölçümüyle başlar."]
    (CIKTI / "0007_deney_gunlugu.md").write_text("\n".join(gunluk) + "\n", encoding="utf-8")

    # şekil 1: ablation farkları
    sira = [k for k in sorted(matris["kosullar"], key=lambda k: TUR_SIRASI.index(k["tur"]))
            if k["tur"] != "referans"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for i, k in enumerate(sira):
        d = np.array(sonuclar[k["ad"]]["test"]) - ref
        ax.barh(i, d.mean(), color="#1f5fbf" if d.mean() >= 0 else "#c2571a", alpha=0.6)
        ax.plot(d, np.full(len(d), i), "k.", ms=5)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_yticks(range(len(sira)), [k["ad"] for k in sira])
    ax.invert_yaxis()
    ax.set_xlabel("Δ test doğruluğu (puan), tam modele göre; nokta = bir tohum")
    ax.set_title("Ablation: her satır tam modelden ne kadar farklı")
    fig.tight_layout()
    fig.savefig(CIKTI / "0007_ablation.png", dpi=130)
    plt.close(fig)

    # şekil 2: etkileşim grafiği
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for s_, renk in ((0, "#c2571a"), (1, "#1f5fbf")):
        ax.plot([0, 1], [y[(0, s_)].mean(), y[(1, s_)].mean()], "o-", color=renk,
                label=f"C {'var' if s_ else 'yok'}")
    ax.set_xticks([0, 1], ["G yok", "G var"])
    ax.set_ylabel("test doğruluğu (%), 5 tohum ortalaması")
    ax.set_title("2x2 faktöriyel: paralel değilse etkileşim var")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CIKTI / "0007_etkilesim.png", dpi=130)
    plt.close(fig)

    # şekil 3: Dodge eğrileri
    fig, ax = plt.subplots(figsize=(6, 4))
    n = np.arange(1, 21)
    for ad, renk in (("temel", "#c2571a"), ("tam", "#1f5fbf")):
        ax.plot(n, egriler[ad], "-", color=renk, label=f"{ad}: E[V*_n]")
        ax.axhline(max(arama[ad]), color=renk, ls=":", lw=1)
    ax.set_xlabel("n (ayar denemesi sayısı)")
    ax.set_ylabel("beklenen en iyi doğrulama doğruluğu (%)")
    ax.set_title("Dodge ve ark. Denk. 8: sonuç ayar bütçesine bağlı")
    ax.legend()
    fig.tight_layout()
    fig.savefig(CIKTI / "0007_beklenen_en_iyi.png", dpi=130)
    plt.close(fig)
    print("Yazıldı: 0007_deney_matrisi.yaml, 0007_kosular/, 0007_ablation.md, 0007_deney_gunlugu.md,"
          " 0007_ablation.png, 0007_etkilesim.png, 0007_beklenen_en_iyi.png")


if __name__ == "__main__":
    yalniz_tablo() if "--yalniz-tablo" in sys.argv else main()
