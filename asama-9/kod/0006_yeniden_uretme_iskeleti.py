"""Ders 0006 — Makale yeniden üretme: proje iskeleti.

Bu betik küçük bir yeniden üretme projesini baştan sona yürütür:
  0. Ortak parçalar: tohum_sabitle (Aşama 3, Ders 0030), yapılandırma denetimi,
     hata ayıklama günlüğü yardımcısı (belirti, hipotez, deney, sonuç).
  1. "Makale K": bu ders için kurgulanmış kısa makale. Resmî kodu bu betikte çalışır;
     makale sayısı ve resmî ağırlık buradan gelir (gerçek bir yayın değildir).
  2. Yapılandırma dosyası: her ayarın değeri ve kaynağı; ek ile kod çelişkisi.
  3. Hata ayıklama sırası: veri yükleme, başlangıç kaybı, tek batch ezberleme,
     resmî ağırlıkla değerlendirme.
  4. Küçültülmüş deney ve hesap bütçesi.
  5. Tam yeniden üretme (5 tohum), hedefe uzaklık ve "yüzde kaç" hesabı.
  6. Hedeften uzaklaşmanın nedeni: değerlendirme protokolü; sorun (issue) taslağı.
Yalnız CPU, NumPy + scikit-learn (yalnız veri ve temel çizgi); tohum sabit.
"""
import importlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")                          # ekran yok; PNG'ye çiz
import matplotlib.pyplot as plt
import sklearn
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

sys.stdout.reconfigure(encoding="utf-8")       # Windows konsolunda Türkçe harfler
KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
CIKTI.mkdir(exist_ok=True)
GUNLUK = CIKTI / "0006_hata_gunlugu.jsonl"


# ================================================================ 0. ortak parçalar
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


ZORUNLU = ["mimari", "on_isleme", "artirma", "eniyileyici", "ogrenme_orani", "momentum",
           "agirlik_sonumu", "cizelge", "batch", "epoch", "tohum_sayisi", "bolme", "degerlendirme"]


def ayar_denetle(ayar):
    """Eksik alanı, kaynağı 'varsayım' olanı ve çelişkiyi listeler."""
    eksik = [a for a in ZORUNLU if a not in ayar]
    varsayim = [a for a in ZORUNLU if a in ayar and ayar[a]["kaynak"].startswith("varsayım")]
    celiski = [a for a in ZORUNLU if a in ayar and "celiski" in ayar[a]]
    return eksik, varsayim, celiski


def gunluge_yaz(belirti, hipotez, deney, sonuc, karar=""):
    """Hata ayıklama günlüğüne bir kayıt ekler (JSONL: her satır bir kayıt). Sıra numarası döner."""
    onceki = GUNLUK.read_text(encoding="utf-8").splitlines() if GUNLUK.exists() else []
    kayit = {"no": len(onceki) + 1, "zaman": time.strftime("%Y-%m-%d %H:%M:%S"),
             "belirti": belirti, "hipotez": hipotez, "deney": deney, "sonuc": sonuc, "karar": karar}
    with GUNLUK.open("a", encoding="utf-8") as f:
        f.write(json.dumps(kayit, ensure_ascii=False) + "\n")
    return kayit["no"]


def gunlugu_md():
    """JSONL günlüğünü Markdown tablosuna çevirir (zaman sütunu yazılmaz)."""
    satirlar = [json.loads(s) for s in GUNLUK.read_text(encoding="utf-8").splitlines()]
    cikis = ["| no | belirti | hipotez | deney | sonuç | karar |", "|---|---|---|---|---|---|"]
    for k in satirlar:
        cikis.append(f"| {k['no']} | {k['belirti']} | {k['hipotez']} | {k['deney']} | {k['sonuc']} | {k['karar']} |")
    return "\n".join(cikis)


# ---- küçük MLP (NumPy): 64 -> H -> 10, ReLU, softmax çapraz entropi
def mlp_kur(gizli, rng):
    """He ilklendirme (ReLU için), sapmalar sıfır."""
    return {"W1": rng.normal(0, np.sqrt(2 / 64), (64, gizli)), "b1": np.zeros(gizli),
            "W2": rng.normal(0, np.sqrt(2 / gizli), (gizli, 10)), "b2": np.zeros(10)}


def ileri(p, X):
    h = np.maximum(0, X @ p["W1"] + p["b1"])
    return h, h @ p["W2"] + p["b2"]                 # gizli çıkış ve logit


def kayip_ve_gradyan(p, X, y):
    h, z = ileri(p, X)
    z = z - z.max(axis=1, keepdims=True)             # sayısal kararlılık: logsumexp kaydırması
    pr = np.exp(z)
    pr /= pr.sum(axis=1, keepdims=True)
    B = len(y)
    kayip = -np.log(pr[np.arange(B), y]).mean()
    dz = pr.copy()
    dz[np.arange(B), y] -= 1
    dz /= B                                          # ortalama kaybın logit gradyanı: (p - onehot)/B
    g = {"W2": h.T @ dz, "b2": dz.sum(0)}
    dh = (dz @ p["W2"].T) * (h > 0)                  # ReLU türevi
    g["W1"] = X.T @ dh
    g["b1"] = dh.sum(0)
    return kayip, g


def dogruluk(p, X, y):
    return 100.0 * (ileri(p, X)[1].argmax(1) == y).mean()


def egit(ayar, X_tr, y_tr, X_te, y_te, tohum, epoch=None):
    """SGD + momentum, kosinüs çizelgesi (adım başına), L2 ağırlık sönümü (gradyana eklenir).
    Her epoch sonunda test doğruluğu da kaydedilir (yalnız protokol karşılaştırması için)."""
    tohum_sabitle(tohum)
    rng = np.random.default_rng(tohum)
    p = mlp_kur(ayar["mimari"]["deger"]["gizli"], rng)
    v = {k: np.zeros_like(w) for k, w in p.items()}
    E = epoch or ayar["epoch"]["deger"]
    B = ayar["batch"]["deger"]
    eta0, beta = ayar["ogrenme_orani"]["deger"], ayar["momentum"]["deger"]
    lam = ayar["agirlik_sonumu"]["deger"]
    adim_epoch = int(np.ceil(len(y_tr) / B))
    T, t = E * adim_epoch, 0
    kayiplar, test_acc, en_iyi = [], [], (-1.0, None)
    for e in range(E):
        sira = rng.permutation(len(y_tr))
        for i in range(adim_epoch):
            idx = sira[i * B:(i + 1) * B]
            L, g = kayip_ve_gradyan(p, X_tr[idx], y_tr[idx])
            eta = 0.5 * eta0 * (1 + np.cos(np.pi * t / T))   # kosinüs: eta0'dan 0'a
            for k in p:
                gk = g[k] + (lam * p[k] if k.startswith("W") else 0)   # sapmaya sönüm yok
                v[k] = beta * v[k] + gk
                p[k] = p[k] - eta * v[k]
            kayiplar.append(L)
            t += 1
        acc = dogruluk(p, X_te, y_te)
        test_acc.append(acc)
        if acc > en_iyi[0]:
            en_iyi = (acc, {k: w.copy() for k, w in p.items()})
    return p, np.array(kayiplar), np.array(test_acc), en_iyi


# ================================================================ 1. Makale K ve resmî kod
print("=== 1. Makale K (kurgusal): resmî kodun çalıştırılması ===")
if GUNLUK.exists():
    GUNLUK.unlink()                                  # her koşu temiz günlükle başlar
X_ham, y = load_digits(return_X_y=True)              # 1797 görüntü, 8x8 = 64 piksel, değer 0..16
print(f"veri: X {X_ham.shape}, y {y.shape}, piksel aralığı {X_ham.min():.0f}..{X_ham.max():.0f}, "
      f"sınıf sayısı {len(np.unique(y))}")

RESMI = {   # resmî depodaki config (makale metni ve ekle çelişebilir)
    "mimari": {"deger": {"gizli": 64, "aktivasyon": "ReLU"}, "kaynak": "makale Bölüm 3"},
    "on_isleme": {"deger": "x / 16", "kaynak": "resmî kod data.py"},
    "artirma": {"deger": "yok", "kaynak": "makale Bölüm 4"},
    "eniyileyici": {"deger": "SGD + momentum", "kaynak": "makale Bölüm 4"},
    "ogrenme_orani": {"deger": 0.05, "kaynak": "makale Tablo 5 (ek)"},
    "momentum": {"deger": 0.9, "kaynak": "makale Tablo 5 (ek)"},
    "agirlik_sonumu": {"deger": 5e-4, "kaynak": "resmî kod config.yaml",
                       "celiski": "ek Tablo 5: 1e-4"},
    "cizelge": {"deger": "kosinüs, adım başına, warmup yok", "kaynak": "resmî kod train.py"},
    "batch": {"deger": 32, "kaynak": "makale Bölüm 4"},
    "epoch": {"deger": 30, "kaynak": "makale Bölüm 4"},
    "tohum_sayisi": {"deger": 5, "kaynak": "makale Tablo 1 dipnotu"},
    "bolme": {"deger": "test_size=0.25, stratify=y, random_state=0", "kaynak": "resmî kod data.py"},
    "degerlendirme": {"deger": "epoch'lar içinde en yüksek test doğruluğu", "kaynak": "resmî kod train.py"},
}


def resmi_bolme(X):
    return train_test_split(X, y, test_size=0.25, stratify=y, random_state=0)


X_tr, X_te, y_tr, y_te = resmi_bolme(X_ham / 16.0)
yazar = []
for s in range(5):                                   # yazarların 5 tohumu (resmî protokol: en iyi epoch)
    _, _, acc_e, en_iyi = egit(RESMI, X_tr, y_tr, X_te, y_te, tohum=s)
    yazar.append(en_iyi[0])
    if s == 0:
        RESMI_AGIRLIK = en_iyi[1]                    # "yayımlanan" ağırlık: tohum 0, en iyi epoch
hedef_ort, hedef_std = np.mean(yazar), np.std(yazar, ddof=1)
print("yazarların tohum sonuçları (%):", np.round(yazar, 2))
print(f"MAKALE SAYISI (Tablo 1): test doğruluğu {hedef_ort:.2f} ± {hedef_std:.2f} (n=5, ± std)")
print(f"resmî ağırlık için makale sayısı (ek Tablo 6, tohum 0): {yazar[0]:.2f}")

# ================================================================ 2. yapılandırma dosyası
print("\n=== 2. Yapılandırma: makale + ek + resmî koddan çıkarılan ayarlar ===")
BIZIM = json.loads(json.dumps(RESMI))                # derin kopya
del BIZIM["degerlendirme"]                           # makale metni protokolü yazmıyor: önce eksik
eksik, varsayim, celiski = ayar_denetle(BIZIM)
print("ilk taslak -> eksik:", eksik, "| varsayım:", varsayim, "| çelişki:", celiski)
BIZIM["degerlendirme"] = {"deger": "son epoch test doğruluğu",
                          "kaynak": "varsayım (makale metni yazmıyor)"}
eksik, varsayim, celiski = ayar_denetle(BIZIM)
print("ikinci taslak -> eksik:", eksik, "| varsayım:", varsayim, "| çelişki:", celiski)
(CIKTI / "0006_ayar.json").write_text(json.dumps(BIZIM, ensure_ascii=False, indent=2), encoding="utf-8")
print("yazıldı: cikti/0006_ayar.json")

# çelişki için ucuz deney: iki değerle 3 tohum, kısa koşu (10 epoch)
print("-- çelişki deneyi: ağırlık sönümü 1e-4 (ek) ile 5e-4 (kod), 10 epoch, 3 tohum, son epoch --")
celiski_sonuc = {}
for lam in (1e-4, 5e-4):
    a = json.loads(json.dumps(BIZIM))
    a["agirlik_sonumu"]["deger"] = lam
    acc = [egit(a, X_tr, y_tr, X_te, y_te, tohum=s, epoch=10)[2][-1] for s in range(3)]
    celiski_sonuc[lam] = acc
    print(f"lambda={lam:.0e}: {np.round(acc, 2)}  ortalama {np.mean(acc):.2f}")
fark = np.mean(celiski_sonuc[5e-4]) - np.mean(celiski_sonuc[1e-4])
gunluge_yaz("ek Tablo 5 ağırlık sönümü 1e-4, resmî config 5e-4",
            "makale sayısını resmî kod üretti; kodun değeri geçerli",
            "10 epoch, 3 tohum, iki değer", f"ortalama fark {fark:+.2f} puan",
            "karar kuralı: sayıyı üretmek için resmî kod (5e-4); ikisi de ayar dosyasında")

# ================================================================ 3. hata ayıklama sırası
print("\n=== 3. Hata ayıklama sırası ===")
print("-- 3a. veri yükleme --")
X_tr_h, X_te_h, _, _ = resmi_bolme(X_ham)            # ilk sürümümüz: ölçekleme unutuldu
print(f"bizim yükleyici: eğitim {X_tr_h.shape}, test {X_te_h.shape}, max piksel {X_tr_h.max():.1f} "
      f"(beklenen 1.0), sınıf sayımları eğitim {np.bincount(y_tr).min()}..{np.bincount(y_tr).max()}")
gunluge_yaz("girdi en büyük değeri 16.0, beklenen 1.0", "x/16 ölçeklemesi atlandı",
            "yükleyici çıktısının min/max değerine bak", "max 16.0: hipotez doğru", "yükleyiciye x/16 eklendi")

print("-- 3b. başlangıç kaybı (beklenen ln 10) --")
rng0 = np.random.default_rng(0)
p0 = mlp_kur(64, rng0)
L_ham, _ = kayip_ve_gradyan(p0, X_tr_h, y_tr)
L_olcekli, _ = kayip_ve_gradyan(p0, X_tr, y_tr)
print(f"ln 10 = {np.log(10):.4f} | ölçeksiz girdiyle ilk kayıp {L_ham:.4f} | x/16 ile ilk kayıp {L_olcekli:.4f}")
L_son = None
for olcek in (1.0, 0.01):
    p0s = dict(p0, W2=p0["W2"] * olcek)
    L_son, _ = kayip_ve_gradyan(p0s, X_tr, y_tr)
    print(f"  son katman ölçeği {olcek}: ilk kayıp {L_son:.4f}  |fark ln10| = {abs(L_son - np.log(10)):.4f}")
gunluge_yaz(f"ölçeksiz girdide ilk kayıp {L_ham:.2f} >> ln10",
            "büyük girdi büyük logit üretiyor", "aynı ağırlıkla x/16 girdiyle kaybı ölç",
            f"x/16 ile {L_olcekli:.2f}", "ölçekleme doğrulandı; ilk kayıp ln10 civarında")

print("-- 3c. tek batch ezberleme (32 örnek, ağırlık sönümü yok, eşik 0.01) --")
tohum_sabitle(0)
rng1 = np.random.default_rng(0)
p1 = mlp_kur(64, rng1)
v1 = {k: np.zeros_like(w) for k, w in p1.items()}
Xb, yb = X_tr[:32], y_tr[:32]
ezber = []
for adim in range(300):
    L, g = kayip_ve_gradyan(p1, Xb, yb)
    ezber.append(L)
    for k in p1:
        v1[k] = 0.9 * v1[k] + g[k]
        p1[k] -= 0.05 * v1[k]
ilk_alt = next(i for i, x in enumerate(ezber) if x < 0.01)
print(f"adım 0: {ezber[0]:.4f}  adım 100: {ezber[100]:.4f}  adım 299: {ezber[-1]:.5f}  "
      f"ilk kez < 0.01: adım {ilk_alt}  -> {'geçti' if ezber[-1] < 0.01 else 'KALDI'}")
print(f"batch doğruluğu: {dogruluk(p1, Xb, yb):.1f}%")

print("-- 3d. resmî ağırlıkla değerlendirme (eşik: makale sayısından fark < 0.05 puan) --")
X_tr2, X_te2, y_tr2, y_te2 = train_test_split(X_ham / 16.0, y, test_size=0.25, random_state=42)
acc_yanlis = dogruluk(RESMI_AGIRLIK, X_te2, y_te2)   # ilk değerlendirme kodumuz: bölme farklı
print(f"bizim ilk değerlendirme kodu (random_state=42, stratify yok): {acc_yanlis:.2f}  "
      f"makale {yazar[0]:.2f}  fark {acc_yanlis - yazar[0]:+.2f} -> "
      f"{'geçti' if abs(acc_yanlis - yazar[0]) < 0.05 else 'KALDI'}")
X_ham_tr, X_ham_te = resmi_bolme(X_ham)[:2]
sizinti = np.mean([any((r == X_ham_tr).all(1)) for r in train_test_split(
    X_ham, y, test_size=0.25, random_state=42)[1]])
print(f"  bu test kümesinin {100 * sizinti:.1f}%'i resmî eğitim kümesinde (sızıntı: sayı şişer)")
acc_dogru = dogruluk(RESMI_AGIRLIK, X_te, y_te)
print(f"düzeltilmiş değerlendirme (resmî bölme): {acc_dogru:.2f}  makale {yazar[0]:.2f}  "
      f"fark {acc_dogru - yazar[0]:+.2f} -> {'geçti' if abs(acc_dogru - yazar[0]) < 0.05 else 'KALDI'}")
gunluge_yaz(f"resmî ağırlıkla {acc_yanlis:.2f}, makale {yazar[0]:.2f}",
            "test kümesi farklı (bölme ayarı)", "resmî data.py'deki bölmeyi kullan",
            f"{acc_dogru:.2f}: makaleyle aynı", "değerlendirme kodu doğrulandı")

# ================================================================ 4. küçültülmüş deney ve bütçe
print("\n=== 4. Küçültülmüş deney ve hesap bütçesi ===")
n_kucuk = len(y_tr) // 4
t0 = time.perf_counter()
_, k_kayip, k_acc, _ = egit(BIZIM, X_tr[:n_kucuk], y_tr[:n_kucuk], X_te, y_te, tohum=0, epoch=5)
sure = time.perf_counter() - t0
v_olcum = 5 * n_kucuk / sure                         # saniyede işlenen örnek (değerlendirme dahil)
print(f"küçük deney: {n_kucuk} örnek, 5 epoch, 1 tohum -> son test doğruluğu {k_acc[-1]:.2f}% "
      f"(şans düzeyi 10%)")
E, N, n_tohum = BIZIM["epoch"]["deger"], len(y_tr), BIZIM["tohum_sayisi"]["deger"]
H_tam = n_tohum * E * N / (v_olcum * 3600)
oran_kucuk = (5 * n_kucuk) / (n_tohum * E * N)
print(f"tam deney maliyeti (örnek geçişi): {n_tohum} x {E} x {N} = {n_tohum * E * N}; "
      f"küçük deney bunun {100 * oran_kucuk:.2f}%'i")
print(f"ölçülen hız ve tam deney tahmini: v ve H makineye bağlı; H < 0.01 saat "
      f"-> {'evet' if H_tam < 0.01 else 'hayır'}")

# ================================================================ 5. tam yeniden üretme
print("\n=== 5. Tam yeniden üretme: 5 tohum, bizim ayar (son epoch) ===")
bizim, egriler, tum_acc = [], [], []
for s in range(5):
    _, kay, acc_e, en_iyi = egit(BIZIM, X_tr, y_tr, X_te, y_te, tohum=100 + s)   # yazarlarınkinden farklı tohum
    bizim.append(acc_e[-1])
    egriler.append(kay)
    tum_acc.append(acc_e)
bizim = np.array(bizim)
tum_acc = np.array(tum_acc)
ort, std = bizim.mean(), bizim.std(ddof=1)
print("bizim tohum sonuçları (%):", np.round(bizim, 2))
print(f"bizim: {ort:.2f} ± {std:.2f} (n=5)   hedef: {hedef_ort:.2f} ± {hedef_std:.2f} (n=5)")
delta = ort - hedef_ort
rho = 100 * ort / hedef_ort
e_b, e_h = 100 - ort, 100 - hedef_ort
taban = LogisticRegression(max_iter=2000).fit(X_tr, y_tr).score(X_te, y_te) * 100
kapanan = 100 * (ort - taban) / (hedef_ort - taban)
se = np.sqrt(std ** 2 / 5 + hedef_std ** 2 / 5)
print(f"mutlak fark      Delta = {delta:+.2f} puan")
print(f"hedefin yüzdesi  rho   = {rho:.2f}%")
print(f"hata oranı       bizim {e_b:.2f}%  hedef {e_h:.2f}%  oran {e_b / e_h:.2f}x")
print(f"temel çizgi (lojistik regresyon) {taban:.2f}% -> kapanan aralık {kapanan:.1f}%")
print(f"kaba eleme: |Delta| = {abs(delta):.2f}, 2*SE = {2 * se:.2f} -> "
      f"{'gürültü içinde' if abs(delta) < 2 * se else 'belirgin fark'}")
gunluge_yaz(f"5 tohum ortalaması {ort:.2f}, hedef {hedef_ort:.2f} (Delta {delta:+.2f})",
            "fark değerlendirme protokolünden (makale en iyi epoch'u raporluyor olabilir)",
            "aynı koşularda epoch'lar içindeki en yüksek test doğruluğunu hesapla",
            "aşağıda (bölüm 6)", "")

# ================================================================ 6. hedeften uzaklaşmanın nedeni ve issue taslağı
print("\n=== 6. Hedeften uzaklaşmanın nedeni: değerlendirme protokolü ===")
bizim_maks = tum_acc.max(axis=1)
ort_m, std_m = bizim_maks.mean(), bizim_maks.std(ddof=1)
se_m = np.sqrt(std_m ** 2 / 5 + hedef_std ** 2 / 5)
print(f"aynı koşular, en iyi epoch protokolü: {ort_m:.2f} ± {std_m:.2f}  hedef {hedef_ort:.2f}  "
      f"Delta {ort_m - hedef_ort:+.2f}  2*SE {2 * se_m:.2f} -> "
      f"{'gürültü içinde' if abs(ort_m - hedef_ort) < 2 * se_m else 'belirgin fark'}")
print(f"en iyi epoch seçiminin iyimser payı (bizim koşular): {ort_m - ort:+.2f} puan")
en_iyi_epoch = tum_acc.argmax(axis=1) + 1
print("en iyi epoch (tohum başına):", en_iyi_epoch.tolist(), "| o epoch doğrulukları:", np.round(bizim_maks, 2))
gunluge_yaz("son epoch ile hedef arasında fark", "protokol farkı",
            "en iyi epoch protokolüyle yeniden hesap", f"{ort_m:.2f} (hedef {hedef_ort:.2f})",
            "rapora iki sayı: son epoch (dürüst) ve en iyi epoch (makale protokolü); yazarlara sorun aç")

print("\n-- hata ayıklama günlüğü (Markdown) --")
print(gunlugu_md())
print("\n-- sorun (issue) taslağı --")
print(f"""Başlık: Tablo 1 değerlendirme protokolü: son epoch mu, en iyi epoch mu?
Ortam: Python {sys.version.split()[0]}, NumPy {np.__version__}, scikit-learn {sklearn.__version__}, CPU
Adımlar: resmî config + resmî bölme, 5 tohum, 30 epoch.
Beklenen: Tablo 1 {hedef_ort:.2f} ± {hedef_std:.2f}
Gözlenen: son epoch {ort:.2f} ± {std:.2f}; en iyi epoch {ort_m:.2f} ± {std_m:.2f}
Soru: train.py test kümesinde en iyi epoch'u seçiyor. Tablo 1 bu protokolle mi üretildi?
Ek: resmî ağırlıkla değerlendirme makale sayısını veriyor ({acc_dogru:.2f}).""")

# ---------------------------------------------------------------- şekiller
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
ax[0].semilogy(ezber, color="#4C72B0")
ax[0].axhline(np.log(10), color="gray", ls="--", lw=1)
ax[0].text(299, np.log(10) * 1.15, "ln 10", ha="right", fontsize=8)
ax[0].axhline(0.01, color="#C44E52", ls=":", lw=1)
ax[0].text(299, 0.0115, "eşik 0,01", ha="right", fontsize=8, color="#C44E52")
ax[0].set_ylim(top=5)
ax[0].set_xlabel("adım")
ax[0].set_ylabel("kayıp (log ölçek)")
ax[0].set_title("Tek batch ezberleme (32 örnek)", fontsize=10)
for kay in egriler:
    ax[1].plot(np.convolve(kay, np.ones(43) / 43, mode="valid"), lw=1)
ax[1].set_yscale("log")
ax[1].set_xlabel("adım (43 adımlık kayan ortalama)")
ax[1].set_title("Tam eğitim, 5 tohum", fontsize=10)
fig.tight_layout()
fig.savefig(CIKTI / "0006_kayip_egrileri.png", dpi=120)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7.5, 3.4))
ax.axhspan(hedef_ort - hedef_std, hedef_ort + hedef_std, color="#DD8452", alpha=0.25,
           label="makale: ortalama ± std")
ax.axhline(hedef_ort, color="#DD8452", lw=1.5)
x = np.arange(1, tum_acc.shape[1] + 1)
for i, a in enumerate(tum_acc):
    ax.plot(x, a, color="#4C72B0", lw=0.8, alpha=0.7, label="bizim 5 tohum (her epoch)" if i == 0 else None)
ax.scatter(np.full(5, x[-1] + 0.6), bizim, color="#4C72B0", zorder=3, s=18, label="son epoch")
ax.scatter(en_iyi_epoch, bizim_maks, color="#C44E52", marker="^", zorder=3, s=22, label="en iyi epoch")
ax.set_ylim(93, 100)
ax.set_xlabel("epoch")
ax.set_ylabel("test doğruluğu (%)")
ax.set_title("Hedefe uzaklık: son epoch ile en iyi epoch protokolü", fontsize=10)
ax.legend(fontsize=7, loc="lower right")
fig.tight_layout()
fig.savefig(CIKTI / "0006_hedef_uzaklik.png", dpi=120)
plt.close(fig)
print("\nPNG: 0006_kayip_egrileri.png, 0006_hedef_uzaklik.png")
