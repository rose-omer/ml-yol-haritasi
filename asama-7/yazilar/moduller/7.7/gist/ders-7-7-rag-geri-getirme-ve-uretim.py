"""Ders 0025 — RAG: geri getirme ve üretim.

Çalıştırma (depo kökünden; GPU kuralı gereği gpu_calistir.py ile):
    asama-7\\.venv-gpu\\Scripts\\python.exe araclar\\gpu_calistir.py ^
        asama-7\\.venv-gpu\\Scripts\\python.exe asama-7\\kod\\0025_rag.py > asama-7\\kod\\cikti\\0025_cikti.txt
GPU: gömme modeli (intfloat/multilingual-e5-small) ve üretici (Qwen/Qwen2.5-1.5B-Instruct, bfloat16).
Tohum sabit. Çıktı: kod/cikti/0025_cikti.txt ve kod/cikti/0025_*.png.
Derlem: sitenin ders HTML'leri. İlk çalıştırmada metne çevrilip asama-7/veri/0025_derlem.json
dosyasına dondurulur; sonraki çalıştırmalar aynı anlık görüntüyü kullanır.
"""
import glob
import hashlib
import html
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import faiss
import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import sentence_transformers  # noqa: E402
import transformers  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")          # Windows konsolunda Türkçe harfler için
torch.manual_seed(0)
RNG = np.random.default_rng(0)
KOK = Path(__file__).resolve().parents[2]         # depo kökü
CIKTI = Path(__file__).resolve().parent / "cikti"
CIKTI.mkdir(exist_ok=True)
DERLEM = KOK / "asama-7" / "veri" / "0025_derlem.json"
GOMME_ADI = "intfloat/multilingual-e5-small"
URETICI_ADI = "Qwen/Qwen2.5-1.5B-Instruct"
CIHAZ = "cuda"


def baslik(s):
    print(f"\n=== {s} ===")


def esik(ad, deger, sinir):
    """Doğrulamanın sonucunu ve eşiğini yazar; eşik aşılırsa betik durur."""
    durum = "GEÇTİ" if deger < sinir else "KALDI"
    print(f"{ad}: {deger:.2e} (eşik {sinir:.0e}) {durum}")
    assert deger < sinir, ad


# ---------------------------------------------------------------- jetonlama
KELIME = re.compile(r"\w+")


def tr_kucuk(s):
    """Türkçe küçük harf: I -> ı, İ -> i (Python'un lower() kuralı İ'yi i + nokta yapar)."""
    return s.replace("I", "ı").replace("İ", "i").lower()


def jetonla(s, kok=0):
    """Kelime jetonları. kok > 0 ise her kelimenin ilk `kok` harfi (kaba Türkçe gövde)."""
    t = KELIME.findall(tr_kucuk(s))
    return [w[:kok] for w in t] if kok else t


# ---------------------------------------------------------------- seyrek geri getirme
class BM25:
    """Saf Python BM25 (Okapi). IDF: ln(1 + (N - df + 0,5)/(df + 0,5))."""

    def __init__(self, belgeler, k1=1.2, b=0.75):
        self.k1, self.b = k1, b
        self.N = len(belgeler)
        self.boy = [len(d) for d in belgeler]
        self.ort = sum(self.boy) / self.N
        self.ters = defaultdict(list)                       # terim -> [(belge no, tf)]
        for i, d in enumerate(belgeler):
            for t, c in Counter(d).items():
                self.ters[t].append((i, c))
        self.idf = {t: math.log(1 + (self.N - len(p) + 0.5) / (len(p) + 0.5))
                    for t, p in self.ters.items()}

    def puanla(self, sorgu):
        puan = defaultdict(float)
        for t in set(sorgu):                                # sorgudaki her ayrı terim bir kez
            for i, tf in self.ters.get(t, ()):
                K = self.k1 * (1 - self.b + self.b * self.boy[i] / self.ort)
                puan[i] += self.idf[t] * tf * (self.k1 + 1) / (tf + K)
        return puan

    def ara(self, sorgu, k=100):
        p = self.puanla(sorgu)
        return [i for i, _ in sorted(p.items(), key=lambda x: (-x[1], x[0]))[:k]]


class TfIdf:
    """SLP3 (11.4)-(11.6): tf = 1 + log10(sayı), idf = log10(N/df); kosinüs puanı."""

    def __init__(self, belgeler):
        self.N = len(belgeler)
        self.ters = defaultdict(list)
        for i, d in enumerate(belgeler):
            for t, c in Counter(d).items():
                self.ters[t].append((i, 1 + math.log10(c)))
        self.idf = {t: math.log10(self.N / len(p)) for t, p in self.ters.items()}
        kare = np.zeros(self.N)
        for t, p in self.ters.items():
            for i, tf in p:
                kare[i] += (tf * self.idf[t]) ** 2
        self.norm = np.sqrt(kare) + 1e-12

    def ara(self, sorgu, k=100):
        q = {t: (1 + math.log10(c)) * self.idf[t] for t, c in Counter(sorgu).items() if t in self.idf}
        qn = math.sqrt(sum(v * v for v in q.values())) + 1e-12
        puan = defaultdict(float)
        for t, w in q.items():
            for i, tf in self.ters[t]:
                puan[i] += w * tf * self.idf[t]
        return [i for i, _ in sorted(((i, s / (qn * self.norm[i])) for i, s in puan.items()),
                                     key=lambda x: (-x[1], x[0]))[:k]]


def rrf(siralamalar, k=60, n=100):
    """Karşılıklı sıra füzyonu: puan(d) = toplam 1/(k + sıra)."""
    puan = defaultdict(float)
    for s in siralamalar:
        for r, i in enumerate(s, 1):
            puan[i] += 1.0 / (k + r)
    return [i for i, _ in sorted(puan.items(), key=lambda x: (-x[1], x[0]))[:n]]


# ---------------------------------------------------------------- ölçütler
def olc(siralama, ilgili, ks=(1, 3, 5, 10, 20)):
    """isabet@k (en az bir ilgili), recall@k (SLP3 11.14), RR, nDCG@10 (ikili ilgi)."""
    ilk = next((r for r, i in enumerate(siralama, 1) if i in ilgili), None)
    sonuc = {"rr": 1.0 / ilk if ilk else 0.0}
    for k in ks:
        sonuc[f"isabet@{k}"] = float(ilk is not None and ilk <= k)
        sonuc[f"recall@{k}"] = len(set(siralama[:k]) & ilgili) / len(ilgili)
    dcg = sum(1 / math.log2(r + 1) for r, i in enumerate(siralama[:10], 1) if i in ilgili)
    idcg = sum(1 / math.log2(r + 1) for r in range(1, min(len(ilgili), 10) + 1))
    sonuc["ndcg@10"] = dcg / idcg
    return sonuc


def ortala(liste):
    return {a: float(np.mean([x[a] for x in liste])) for a in liste[0]}


# ---------------------------------------------------------------- derlem
def temizle(s):
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def ders_bolumleri(yol):
    """Bir ders HTML'ini bölümlere ayırır: (ders başlığı, bölüm adı, düz metin)."""
    s = yol.read_text(encoding="utf-8")
    ad = temizle(re.search(r"<h1>(.*?)</h1>", s, re.S).group(1))
    s = re.sub(r"<head>.*?</head>", " ", s, flags=re.S)
    s = re.sub(r"<(script|style|svg|pre|nav)\b.*?</\1>", " ", s, flags=re.S)   # kod, şekil, menü
    for p in re.split(r"(?=<section\b)", s):
        h2 = re.search(r"<h2>(.*?)</h2>", p, re.S)
        metin = temizle(p)
        if len(metin.split()) >= 5:
            yield {"dosya": yol.relative_to(KOK).as_posix(), "ders": ad,
                   "bolum": temizle(h2.group(1)) if h2 else "Giriş", "metin": metin}


def derlem_yukle():
    if not DERLEM.exists():
        dosyalar = sorted(p for p in KOK.glob("asama-[1-9]/lessons/*.html")
                          if not p.name.startswith("0025-") or p.parent.parent.name != "asama-7")
        bolumler = [b for p in dosyalar for b in ders_bolumleri(p)]
        DERLEM.parent.mkdir(exist_ok=True)
        DERLEM.write_text(json.dumps(bolumler, ensure_ascii=False), encoding="utf-8")
    ham = DERLEM.read_bytes()
    return json.loads(ham.decode("utf-8")), hashlib.sha256(ham).hexdigest()[:12]


def parcala(bolumler, boy, ortusme):
    """Bölüm içinde kelime pencereleri: boy kelime, ortusme kelime örtüşme. Bölüm sınırı aşılmaz."""
    adim = boy - ortusme
    parcalar = []
    for b in bolumler:
        w = b["metin"].split()
        for bas in range(0, len(w), adim):
            parcalar.append({"dosya": b["dosya"], "ders": b["ders"], "bolum": b["bolum"],
                             "metin": " ".join(w[bas:bas + boy])})
            if bas + boy >= len(w):
                break
    return parcalar


def ust_veri_ekle(p):
    """İndekslenen metin: ders başlığı ve bölüm adı başa eklenir (DPR'de başlık + [SEP])."""
    return f"{p['ders']} — {p['bolum']}: {p['metin']}"


# ---------------------------------------------------------------- soru seti
# (soru, altın dosya, anahtar (altın parçada geçmesi gereken dize), kabul edilen cevaplar)
SORULAR = [
    ("Kayma matrisi [[1,1],[0,1]]'in en büyük tekil değeri kaçtır?",
     "asama-1/lessons/0002-ozayrisim-svd-dusuk-rutbe.html", r"1{,}618", ["1,618", "1.618"]),
    ("Güç yinelemesiyle SVD projesinde görüntünün ikinci bileşeninde ölçülen yakınsama oranı ρ kaçtır?",
     "asama-1/lessons/0005-proje-guc-yinelemesiyle-svd.html", r"0{,}92023", ["0,920", "0.920"]),
    ("PAC sonlu sınıf sınırında hipotez sınıfını 1000 kat büyütmek logaritmik terime yaklaşık ne ekler?",
     "asama-1/lessons/0012-pac-ogrenme-vc-boyutu.html", r"6{,}9", ["6,9", "6.9"]),
    ("GELU'nun tanh yaklaşımında z küpünün katsayısı nedir?",
     "asama-3/lessons/0002-aktivasyon-fonksiyonlari.html", r"0{,}044715", ["0,044715", "0.044715"]),
    ("ReLU ağlarında Kaiming ilklendirmesi ağırlık varyansını ne seçer?",
     "asama-3/lessons/0015-ilklendirme-xavier-kaiming.html", r"2/n_{in}", ["2/n", "2/(n", "2/fan"]),
    ("BT.709 standardında yeşil kanalın luma katsayısı kaçtır?",
     "asama-4/lessons/0004-renk-uzaylari-ve-kare-bicimleri.html", r"0,7152", ["0,7152", "0.7152"]),
    ("OpenCV 8 bitlik HSV'de ton (H) kanalı hangi aralıkta değer alır?",
     "asama-4/lessons/0004-renk-uzaylari-ve-kare-bicimleri.html", r"[0, 180)", ["180"]),
    ("RANSAC eşiğinde α = 0,95 ve iki boyutlu hata için eşik kaç σ'dır?",
     "asama-4/lessons/0011-ransac-ve-saglam-kestirim.html", r"2{,}45", ["2,45", "2.45"]),
    ("Bir homografi matrisinin kaç serbestlik derecesi vardır?",
     "asama-4/lessons/0012-homografi-dlt-ve-duzlem-esleme.html", r"8 serbestlik", ["8"]),
    ("Homografiyi kestirmek için en az kaç nokta çifti gerekir?",
     "asama-4/lessons/0012-homografi-dlt-ve-duzlem-esleme.html", r"En az 4 nokta", ["4"]),
    ("COLMAP başlangıç çiftini seçerken medyan üçgenleme açısı için hangi eşiği kullanır?",
     "asama-4/lessons/0023-sfm-ve-colmap.html", r"COLMAP 16°", ["16"]),
    ("SuperPoint dedektör başlığındaki softmax kaç kanal üzerinde alınır?",
     "asama-4/lessons/0026-superpoint.html", r"65 kanal", ["65"]),
    ("ImageNet eğitim kümesinde yaklaşık kaç görüntü vardır?",
     "asama-5/lessons/0004-lenet-alexnet-vgg.html", r"1,28 milyon", ["1,28", "1.28", "1281"]),
    ("ResNet'in kök katmanı 224 piksellik girdiyi kaç piksele indirir?",
     "asama-5/lessons/0005-resnet-ailesi.html", r"224'ü 56'ya", ["56"]),
    ("MobileNetV2'nin ters artık bloğunda hangi aktivasyon kullanılır?",
     "asama-5/lessons/0006-mobilenet-efficientnet.html", r"ReLU6", ["relu6"]),
    ("ConvNeXt'te 7×7 derinlik çekirdeğine geçmek kaç GFLOP ekler?",
     "asama-5/lessons/0007-convnext.html", r"+0,08 G", ["0,08", "0.08"]),
    ("GAN'da optimal ayırıcıyla değer fonksiyonunun ulaşabileceği en küçük değer nedir?",
     "asama-6/lessons/0004-gan-min-max-optimal-ayirici.html", r"1{,}386", ["1,386", "1.386", "ln4", "log4"]),
    ("Üretici veri dağılımını tam öğrenince optimal ayırıcı her yerde hangi değeri verir?",
     "asama-6/lessons/0004-gan-min-max-optimal-ayirici.html", r"D^\star = 1/2", ["1/2", "0,5", "0.5"]),
    ("Düzgün 8 bitlik bir modelin bit/boyut (bpd) değeri kaçtır?",
     "asama-6/lessons/0001-uretken-model-degerlendirme-olcutleri.html", r"8 bitlik model 8 verir", ["8"]),
    ("Bayt düzeyinde BPE'de K birleştirmeden sonra sözlük boyutu kaç olur?",
     "asama-7/lessons/0002-bpe-tokenizer-sifirdan.html", r"256 + K", ["256"]),
    ("SwiGLU kullanan FFN'de gizli boyut d'nin kaç katı seçilir?",
     "asama-7/lessons/0007-transformer-blogu.html", r"\tfrac{8}{3}d", ["8/3", "8d/3", "2,67", "2.67", "2,66", "2.66"]),
    ("Bir transformer bloğunda yaklaşık kaç parametre vardır?",
     "asama-7/lessons/0007-transformer-blogu.html", r"12d^2", ["12d"]),
    ("Paylaşımlı bellekte transpozda bank çatışmasını önlemek için satır genişliği kaç seçilir?",
     "asama-8/lessons/0003-cuda-bellek-hiyerarsisi.html", r"d = 33", ["33"]),
    ("Medium için 7 inç genişlikte 200 DPI şekil kaç piksel genişliğindedir?",
     "asama-9/lessons/0013-sekil-uretimi-matplotlib-excalidraw.html", r"1400 px", ["1400", "1.400"]),
    ("Zhang ve ark. rastgele etiket deneyinde MLP 1×512'nin CIFAR10 eğitim doğruluğu kaçtır?",
     "asama-9/lessons/0009-proje-makale-yeniden-uretme.html", r"99,34", ["99,34", "99.34"]),
    ("Holm yönteminde i. sıradaki p değeri hangi eşikle karşılaştırılır?",
     "asama-9/lessons/0008-istatistiksel-karsilastirma.html", r"\alpha/(m-i+1)", ["m-i+1"]),
    ("PyTorch momentumunda etkin öğrenme oranı nedir?",
     "asama-3/lessons/0010-momentum-nesterov.html", r"\eta/(1-\beta)", ["1-β", "1-\\beta", "1-beta"]),
    ("M bloklu bir artık ağ kaç yola açılır?",
     "asama-3/lessons/0018-artik-baglantilar.html", r"2^M", ["2^m", "2**m"]),
    ("Kamera iç parametre matrisi K en çok kaç serbestlik derecesine sahiptir?",
     "asama-4/lessons/0001-delikli-kamera-ic-ve-dis-parametreler.html", r"en çok 5 serbestlik", ["5"]),
    ("Düzgün dağılımlı bir dil modelinin perplexity değeri neye eşittir?",
     "asama-7/lessons/0001-dil-modelleme-ve-n-gram.html", r"Düzgün modelde tam olarak", ["sözlük", "|v|", "vocabulary"]),
    ("CUDA'da n elemanı B iş parçacıklı bloklarla işlemek için kaç blok gerekir?",
     "asama-8/lessons/0002-cuda-is-parcacigi-hiyerarsisi.html", r"\lceil n/B\rceil", ["(n+b-1)/b", "n/b"]),
    ("Gauss kod çözücülü VAE'de KL ağırlığı β kod çözücü varyansıyla nasıl ilişkilidir?",
     "asama-6/lessons/0003-vae-yeniden-parametreleme-egitim.html", r"\beta = 2\sigma_x^2", ["2σ", "2\\sigma", "2sigma"]),
    ("sklearn'deki ccp_alpha maliyet-karmaşıklık budamasındaki α ile nasıl ilişkilidir?",
     "asama-2/lessons/0004-karar-agaclari-cart.html", r"ccp_alpha", ["α/n", "alpha/n"]),
    ("XGBoost'ta bir yaprağın en iyi ağırlığı nedir?",
     "asama-2/lessons/0007-xgboost-ikinci-dereceden-amac.html", r"-G_j/(H_j+\lambda)", ["g_j/(h_j", "g/(h", "-g_j/"]),
]
CEVAPSIZ = [
    "Shor algoritması RSA-2048'i kırmak için kaç mantıksal kübit gerektirir?",
    "AlphaFold 2'nin Evoformer yığınında kaç blok vardır?",
    "Bu derslerde kullanılan Kubernetes kümesinde kaç düğüm vardır?",
    "Türkiye'de 2025 yılında kaç elektrikli otomobil satıldı?",
]


def norm_cevap(s):
    s = tr_kucuk(s).replace("−", "-").replace("²", "^2").replace("ᴹ", "^m")
    return re.sub(r"\s+", "", s)


def dogru_mu(cikti, kabul):
    c = norm_cevap(cikti)
    if "bilmiyorum" in c:
        return False
    return any(norm_cevap(k) in c for k in kabul)


# ================================================================ 1. elle örnek
def elle_ornek():
    baslik("1. Elle örnek: BM25, TF-IDF, kosinüs, RRF, ölçütler, RAG formülleri, DPR kaybı")
    belgeler = [["lora", "rank", "seçimi", "lora"],
                ["rank", "ve", "svd"],
                ["adam", "eniyileyici", "öğrenme", "oranı", "ve", "ısınma"]]
    sorgu = ["lora", "rank"]
    bm = BM25(belgeler, k1=1.2, b=0.75)
    print(f"N = {bm.N}, uzunluklar = {bm.boy}, ortalama = {bm.ort:.5f}")
    for t in sorgu:
        print(f"df({t}) = {len(bm.ters[t])}, IDF({t}) = {bm.idf[t]:.5f}")
    p = bm.puanla(sorgu)
    for i in range(3):
        K = bm.k1 * (1 - bm.b + bm.b * bm.boy[i] / bm.ort)
        print(f"d{i + 1}: K = k1·(1-b+b·|d|/ort) = {K:.6f}, puan = {p.get(i, 0.0):.5f}")
    elle = {0: 1.86374, 1: 0.53768}                       # dersteki elle hesap (5 hane)
    esik("BM25 elle hesap ile kod farkı", max(abs(p[i] - v) for i, v in elle.items()), 1e-4)
    bm0 = BM25(belgeler, k1=1.2, b=0.0)
    print(f"b = 0 iken d2 puanı = {bm0.puanla(sorgu)[1]:.5f} (uzunluk cezası yok)")
    for k1 in (0.0, 1.2, 100.0):
        oran = (2 * (k1 + 1) / (2 + k1)) / (1 * (k1 + 1) / (1 + k1)) if k1 > 0 else 1.0
        print(f"k1 = {k1:5.1f}: tf=2 katkısı / tf=1 katkısı (K = k1 alınırsa) = {oran:.4f}")
    tfidf_lora = (1 + math.log10(2)) * math.log10(3 / 1)
    print(f"TF-IDF(lora, d1) = (1+log10 2)·log10(3/1) = {tfidf_lora:.5f}")

    q = np.array([0.6, 0.8])
    d = {"A": np.array([1.0, 0.0]), "B": np.array([0.8, 0.6]), "C": np.array([3.0, 4.0])}
    for ad, v in d.items():
        print(f"q·{ad} = {q @ v:.4f}, kosinüs = {q @ v / np.linalg.norm(v):.4f}")

    rr = rrf([["A", "B", "C", "D"], ["C", "A", "D", "B"]], k=60)
    puan = {x: sum(1 / (60 + s.index(x) + 1) for s in (["A", "B", "C", "D"], ["C", "A", "D", "B"]))
            for x in "ABCD"}
    print("RRF puanları: " + ", ".join(f"{x} = {puan[x]:.6f}" for x in "ABCD") + f"; sıra = {rr}")

    m = olc(["d1", "d2", "d3", "d4", "d5"], {"d2", "d4"}, ks=(1, 3, 5))
    print("ilgili sıralar 2 ve 4: " + ", ".join(f"{a} = {v:.5f}" for a, v in m.items()))
    esik("nDCG@10 elle (0,65092) farkı", abs(m["ndcg@10"] - 0.65092), 1e-5)

    pz = np.array([0.6, 0.4])                              # p_eta(z|x)
    pa = np.array([0.9, 0.3])                              # p_theta(y1=a | x, z)
    pb = np.array([0.2, 0.9])                              # p_theta(y2=b | x, z, a)
    seq = float(np.sum(pz * pa * pb))
    tok = float(np.sum(pz * pa) * np.sum(pz * pb))
    print(f"RAG-Sequence p(y|x) = {seq:.4f}, RAG-Token p(y|x) = {tok:.4f}")
    esik("RAG-Sequence elle (0,216) farkı", abs(seq - 0.216), 1e-12)
    esik("RAG-Token elle (0,3168) farkı", abs(tok - 0.3168), 1e-12)

    s = torch.tensor([2.0, 1.8, 1.0, 0.5], dtype=torch.float64, requires_grad=True)  # s+, zor, orta, kolay
    kayip = -torch.log_softmax(s, 0)[0]
    kayip.backward()
    pr = torch.softmax(s.detach(), 0)
    print(f"DPR kaybı = {kayip.item():.5f}; softmax = {[round(x, 5) for x in pr.tolist()]}")
    print(f"gradyan (autograd) = {[round(x, 5) for x in s.grad.tolist()]}")
    beklenen = pr.clone()
    beklenen[0] -= 1
    esik("gradyan = softmax - birim vektör farkı", (s.grad - beklenen).abs().max().item(), 1e-12)


# ================================================================ ana akış
def main():
    t_bas = time.time()
    print(f"torch {torch.__version__}, transformers {transformers.__version__}, "
          f"sentence-transformers {sentence_transformers.__version__}, faiss {faiss.__version__}, "
          f"numpy {np.__version__}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    elle_ornek()

    # ------------------------------------------------------------ 2. derlem ve parçalama
    baslik("2. Derlem, parçalama ve soru seti denetimi")
    bolumler, ozet = derlem_yukle()
    dosyalar = sorted({b["dosya"] for b in bolumler})
    print(f"derlem: {len(dosyalar)} ders dosyası, {len(bolumler)} bölüm, "
          f"{sum(len(b['metin'].split()) for b in bolumler)} kelime, sha256 = {ozet}")
    dosya_metni = defaultdict(str)
    for b in bolumler:
        dosya_metni[b["dosya"]] += " " + b["metin"]
    for soru, dosya, anahtar, _ in SORULAR:
        assert anahtar in dosya_metni[dosya], (soru, anahtar)
    print(f"soru seti: {len(SORULAR)} cevaplı + {len(CEVAPSIZ)} cevapsız; "
          f"her anahtar altın dosyada geçiyor: GEÇTİ")

    def ilgililer(parcalar):
        return [{i for i, p in enumerate(parcalar) if p["dosya"] == d and a in p["metin"]}
                for _, d, a, _ in SORULAR]

    print("parça boyu taraması (BM25, 5 harf kök, k1 = 1,2, b = 0,75):")
    print(f"{'boy':>4} {'örtüşme':>8} {'parça':>7} {'ort. kelime':>12} {'ilgisiz soru':>13} "
          f"{'isabet@5':>9} {'MRR':>6}")
    for boy, ort in ((60, 0), (60, 15), (120, 0), (120, 30), (240, 0), (240, 60)):
        pp = parcala(bolumler, boy, ort)
        ilg = ilgililer(pp)
        bmx = BM25([jetonla(ust_veri_ekle(p), 5) for p in pp])
        sonuc = ortala([olc(bmx.ara(jetonla(s, 5)), g) for (s, *_), g in zip(SORULAR, ilg) if g])
        print(f"{boy:>4} {ort:>8} {len(pp):>7} {np.mean([len(p['metin'].split()) for p in pp]):>12.1f} "
              f"{sum(1 for g in ilg if not g):>13} {sonuc['isabet@5']:>9.3f} {sonuc['rr']:>6.3f}")

    parcalar = parcala(bolumler, 120, 30)
    ILG = ilgililer(parcalar)
    assert all(ILG), "her cevaplı soru için en az bir ilgili parça olmalı"
    print(f"ana ayar: 120 kelime, 30 örtüşme -> {len(parcalar)} parça; "
          f"soru başına ilgili parça: ort. {np.mean([len(g) for g in ILG]):.2f}, "
          f"en az {min(len(g) for g in ILG)}, en çok {max(len(g) for g in ILG)}")
    metinler = [ust_veri_ekle(p) for p in parcalar]

    # ------------------------------------------------------------ 3. seyrek geri getirme
    baslik("3. Seyrek geri getirme: saf Python BM25 ve TF-IDF")
    t0 = time.time()
    jet_kelime = [jetonla(m) for m in metinler]
    jet_kok = [jetonla(m, 5) for m in metinler]
    bm_kelime, bm_kok = BM25(jet_kelime), BM25(jet_kok)
    tfidf = TfIdf(jet_kelime)
    print(f"üç indeks kuruldu: {time.time() - t0:.1f} s; sözlük: kelime {len(bm_kelime.ters)}, "
          f"kök {len(bm_kok.ters)} terim")

    # BM25 doğrulaması: aynı formülün NumPy ile vektörel hesabı (ilk 3000 parça, ilk 10 soru)
    alt = jet_kok[:3000]
    bm_alt = BM25(alt)
    fark = 0.0
    for s, *_ in SORULAR[:10]:
        terimler = sorted(set(jetonla(s, 5)))
        tf = np.array([[Counter(d)[t] for t in terimler] for d in alt], dtype=np.float64)
        df = (tf > 0).sum(0)
        idf = np.log(1 + (len(alt) - df + 0.5) / (df + 0.5))
        L = np.array([len(d) for d in alt], dtype=np.float64)
        K = 1.2 * (1 - 0.75 + 0.75 * L / L.mean())
        vek = (idf * tf * 2.2 / (tf + K[:, None])).sum(1)
        p = bm_alt.puanla(jetonla(s, 5))
        fark = max(fark, max(abs(vek[i] - p.get(i, 0.0)) for i in range(len(alt))))
    esik("saf Python BM25 ile NumPy BM25 en büyük farkı", fark, 1e-9)

    SIRA = {}
    t0 = time.time()
    SIRA["TF-IDF"] = [tfidf.ara(jetonla(s)) for s, *_ in SORULAR]
    SIRA["BM25 (kelime)"] = [bm_kelime.ara(jetonla(s)) for s, *_ in SORULAR]
    SIRA["BM25 (5 harf kök)"] = [bm_kok.ara(jetonla(s, 5)) for s, *_ in SORULAR]
    print(f"seyrek arama: {len(SORULAR)} soru x 3 yöntem, {time.time() - t0:.2f} s")

    print("k1 ve b taraması (BM25, 5 harf kök), MRR:")
    print("   k1 \\ b " + " ".join(f"{b:>6}" for b in (0.0, 0.5, 0.75, 1.0)))
    for k1 in (0.5, 1.2, 2.0):
        satir = []
        for b in (0.0, 0.5, 0.75, 1.0):
            bmx = BM25(jet_kok, k1=k1, b=b)
            satir.append(np.mean([olc(bmx.ara(jetonla(s, 5)), g)["rr"] for (s, *_), g in zip(SORULAR, ILG)]))
        print(f"   {k1:>6} " + " ".join(f"{x:>6.3f}" for x in satir))

    # ------------------------------------------------------------ 4. yoğun geri getirme ve FAISS
    baslik("4. Yoğun geri getirme: e5 çift kodlayıcı ve FAISS")
    gm = SentenceTransformer(GOMME_ADI, device=CIHAZ)
    t0 = time.time()
    P = gm.encode(["passage: " + m for m in metinler], batch_size=128, normalize_embeddings=True,
                  convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
    torch.cuda.synchronize()
    t_belge = time.time() - t0
    t0 = time.time()
    Q = gm.encode(["query: " + s for s, *_ in SORULAR] + ["query: " + s for s in CEVAPSIZ],
                  batch_size=64, normalize_embeddings=True, convert_to_numpy=True,
                  show_progress_bar=False).astype(np.float32)
    t_sorgu = (time.time() - t0) / len(Q)
    print(f"gömme: {P.shape[0]} parça x {P.shape[1]} boyut, {t_belge:.1f} s "
          f"({1000 * t_belge / P.shape[0]:.2f} ms/parça); sorgu başına {1000 * t_sorgu:.1f} ms")
    esik("parça vektörü normu |‖p‖ - 1| en büyük", float(np.abs(np.linalg.norm(P, axis=1) - 1).max()), 1e-5)

    duz = faiss.IndexFlatIP(P.shape[1])
    duz.add(P)
    D, I = duz.search(Q[:len(SORULAR)], 100)
    tam = Q[:len(SORULAR)] @ P.T
    esik("FAISS düz iç çarpım ile NumPy Q·Pᵀ farkı",
         float(np.abs(D - np.take_along_axis(tam, I, 1)).max()), 1e-5)
    esik("FAISS ilk 100 puanı ile NumPy sıralı ilk 100 puan farkı",
         float(np.abs(D - -np.sort(-tam, axis=1)[:, :100]).max()), 1e-5)
    ornek = P[0]
    kos = P[:5] @ ornek
    l2 = ((P[:5] - ornek) ** 2).sum(1)
    esik("birim vektörde ‖p-q‖² = 2 - 2 cos farkı", float(np.abs(l2 - (2 - 2 * kos)).max()), 1e-5)
    SIRA["Yoğun (e5)"] = [list(map(int, r)) for r in I]

    # ANN: IVF ve HNSW, düz indekse göre recall@10 ve süre
    sorgu_ann = P[RNG.choice(len(P), 2000, replace=False)]
    t0 = time.time()
    _, I_duz = duz.search(sorgu_ann, 10)
    t_duz = (time.time() - t0) / len(sorgu_ann)
    nlist = int(round(math.sqrt(len(P))))
    niceleyici = faiss.IndexFlatIP(P.shape[1])
    ivf = faiss.IndexIVFFlat(niceleyici, P.shape[1], nlist, faiss.METRIC_INNER_PRODUCT)
    ivf.train(P)
    ivf.add(P)
    print(f"ANN (2000 sorgu, düz indeks gerçek kabul): N = {len(P)}, nlist = round(√N) = {nlist}")
    print(f"   düz (Flat)            recall@10 = 1.000, {1e6 * t_duz:8.1f} µs/sorgu")
    ann = {"IVF": [], "HNSW": []}
    for nprobe in (1, 2, 4, 8, 16, 32):
        ivf.nprobe = nprobe
        t0 = time.time()
        _, Ix = ivf.search(sorgu_ann, 10)
        t = (time.time() - t0) / len(sorgu_ann)
        r = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(Ix, I_duz)])
        ann["IVF"].append((t, r))
        print(f"   IVF nprobe = {nprobe:<3}       recall@10 = {r:.3f}, {1e6 * t:8.1f} µs/sorgu")
    hnsw = faiss.IndexHNSWFlat(P.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
    hnsw.hnsw.efConstruction = 200
    hnsw.add(P)
    for ef in (16, 32, 64, 128, 256):
        hnsw.hnsw.efSearch = ef
        t0 = time.time()
        _, Ix = hnsw.search(sorgu_ann, 10)
        t = (time.time() - t0) / len(sorgu_ann)
        r = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(Ix, I_duz)])
        ann["HNSW"].append((t, r))
        print(f"   HNSW M = 32, ef = {ef:<4} recall@10 = {r:.3f}, {1e6 * t:8.1f} µs/sorgu")

    # ------------------------------------------------------------ 5. karma arama (RRF)
    baslik("5. Karma arama: RRF (k = 60)")
    SIRA["Karma (BM25 kök + e5, RRF)"] = [rrf([a, b]) for a, b in
                                          zip(SIRA["BM25 (5 harf kök)"], SIRA["Yoğun (e5)"])]

    # ------------------------------------------------------------ 6. yeniden sıralama
    baslik("6. Yeniden sıralama: LLM'i sıfır atışlı çapraz kodlayıcı olarak kullanmak")
    tok = AutoTokenizer.from_pretrained(URETICI_ADI)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(URETICI_ADI, dtype=torch.bfloat16).to(CIHAZ).eval()
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None
    evet, hayir = tok.encode("Evet")[0], tok.encode("Hayır")[0]
    print(f"üretici: {URETICI_ADI}, {sum(p.numel() for p in model.parameters()) / 1e9:.2f} milyar "
          f"parametre; jeton: Evet = {evet} ({tok.decode([evet])!r}), Hayır = {hayir} ({tok.decode([hayir])!r})")

    @torch.no_grad()
    def evet_puani(ciftler, batch=16):
        puan = []
        for i in range(0, len(ciftler), batch):
            mesajlar = [[{"role": "system", "content": "Belgenin soruyu cevaplayıp cevaplamadığına karar ver. "
                                                       "Yalnız Evet ya da Hayır yaz."},
                         {"role": "user", "content": f"Soru: {s}\n\nBelge: {d}\n\n"
                                                     "Bu belge sorunun cevabını içeriyor mu?"}]
                        for s, d in ciftler[i:i + batch]]
            girdi = tok([tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                         for m in mesajlar], return_tensors="pt", padding=True).to(CIHAZ)
            logit = model(**girdi, logits_to_keep=1).logits[:, -1].float()   # yalnız son konum
            puan += (logit[:, evet] - logit[:, hayir]).tolist()
        return puan

    M_ADAY = 20
    ciftler = [(s, metinler[i]) for (s, *_), r in zip(SORULAR, SIRA["Karma (BM25 kök + e5, RRF)"])
               for i in r[:M_ADAY]]
    torch.cuda.synchronize()
    t0 = time.time()
    puanlar = evet_puani(ciftler)
    torch.cuda.synchronize()
    t_cift = (time.time() - t0) / len(ciftler)
    yeni = []
    for j, r in enumerate(SIRA["Karma (BM25 kök + e5, RRF)"]):
        p = puanlar[j * M_ADAY:(j + 1) * M_ADAY]
        ust = [i for _, i in sorted(zip(p, r[:M_ADAY]), key=lambda x: -x[0])]
        yeni.append(ust + r[M_ADAY:])
    SIRA["Karma + yeniden sıralama"] = yeni
    print(f"{len(ciftler)} (soru, parça) çifti; çift başına {1000 * t_cift:.1f} ms "
          f"-> sorgu başına {M_ADAY * t_cift * 1000:.0f} ms (ilk {M_ADAY} aday). "
          f"Bütün {len(P)} parçayı böyle puanlamak sorgu başına ~{len(P) * t_cift:.0f} s sürerdi; "
          f"çift kodlayıcıda sorgu kodlama {1000 * t_sorgu:.1f} ms + düz arama {1e6 * t_duz:.0f} µs")

    # ------------------------------------------------------------ 7. karşılaştırma tablosu
    baslik("7. Geri getirme karşılaştırması (34 soru)")
    print(f"{'yöntem':<28} {'isabet@1':>8} {'isabet@5':>8} {'recall@5':>8} {'recall@10':>9} "
          f"{'isabet@20':>9} {'MRR':>6} {'nDCG@10':>8}")
    OLC = {}
    for ad, siralar in SIRA.items():
        OLC[ad] = [olc(s, g) for s, g in zip(siralar, ILG)]
        o = ortala(OLC[ad])
        print(f"{ad:<28} {o['isabet@1']:>8.3f} {o['isabet@5']:>8.3f} {o['recall@5']:>8.3f} "
              f"{o['recall@10']:>9.3f} {o['isabet@20']:>9.3f} {o['rr']:>6.3f} {o['ndcg@10']:>8.3f}")
    ks = list(range(1, 21))
    plt.figure(figsize=(7, 4.2))
    for ad, siralar in SIRA.items():
        plt.plot(ks, [np.mean([olc(s, g, ks=(k,))[f"isabet@{k}"] for s, g in zip(siralar, ILG)]) for k in ks],
                 marker="o", ms=3, label=ad)
    plt.xlabel("k (getirilen parça sayısı)")
    plt.ylabel("isabet@k (en az bir ilgili parça)")
    plt.title(f"{len(SORULAR)} Türkçe soru, {len(P)} parça")
    plt.xticks([1, 5, 10, 15, 20])
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(CIKTI / "0025_isabet_k.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(6, 3.8))
    for ad, nok in ann.items():
        ax.plot([1e6 * t for t, _ in nok], [r for _, r in nok], marker="o", label=ad)
    ax.axvline(1e6 * t_duz, color="gray", ls="--", label="düz (Flat)")
    ax.set_xscale("log")
    ax.set_xlabel("sorgu başına süre (µs, log)")
    ax.set_ylabel("recall@10 (düz indekse göre)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(CIKTI / "0025_ann.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------ 8. üretim
    baslik("8. Üretim: kapalı kitap, RAG ve altın bağlam")

    @torch.no_grad()
    def uret(mesaj_listesi, batch=8, yeni_jeton=48):
        cikti = []
        for i in range(0, len(mesaj_listesi), batch):
            girdi = tok([tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
                         for m in mesaj_listesi[i:i + batch]], return_tensors="pt", padding=True).to(CIHAZ)
            g = model.generate(**girdi, max_new_tokens=yeni_jeton, do_sample=False,
                               pad_token_id=tok.pad_token_id)
            cikti += tok.batch_decode(g[:, girdi["input_ids"].shape[1]:], skip_special_tokens=True)
        return [c.strip() for c in cikti]

    SISTEM_RAG = ("Yalnız verilen belgelerdeki bilgiyle cevap ver. Cevap belgelerde yoksa yalnız "
                  "'Bilmiyorum' yaz. Kısa cevap ver ve dayandığın belgeyi [n] biçiminde göster.")
    SISTEM_KAPALI = "Soruyu kısa cevapla. Emin değilsen yalnız 'Bilmiyorum' yaz."

    def rag_mesaji(soru, idler):
        baglam = "\n\n".join(f"[{n}] ({parcalar[i]['ders']} — {parcalar[i]['bolum']})\n{parcalar[i]['metin']}"
                             for n, i in enumerate(idler, 1))
        return [{"role": "system", "content": SISTEM_RAG},
                {"role": "user", "content": f"Belgeler:\n{baglam}\n\nSoru: {soru}"}]

    tum_sorular = [s for s, *_ in SORULAR] + CEVAPSIZ
    karma_cevapsiz = [rrf([bm_kok.ara(jetonla(s, 5)), list(map(int, duz.search(Q[len(SORULAR) + j:len(SORULAR) + j + 1], 100)[1][0]))])
                      for j, s in enumerate(CEVAPSIZ)]
    karma_tum = SIRA["Karma (BM25 kök + e5, RRF)"] + karma_cevapsiz
    K_BAGLAM = 5
    t0 = time.time()
    kapali = uret([[{"role": "system", "content": SISTEM_KAPALI}, {"role": "user", "content": s}]
                   for s in tum_sorular])
    rag = uret([rag_mesaji(s, r[:K_BAGLAM]) for s, r in zip(tum_sorular, karma_tum)])
    altin_id = []
    for r, g in zip(SIRA["Karma (BM25 kök + e5, RRF)"], ILG):
        sirali = [i for i in r if i in g]
        altin_id.append(sirali[0] if sirali else min(g))
    altin = uret([rag_mesaji(s, [i]) for (s, *_), i in zip(SORULAR, altin_id)])
    print(f"{len(kapali) + len(rag) + len(altin)} üretim, {time.time() - t0:.1f} s")

    def puanla(cevaplar):
        dogru = [dogru_mu(c, kabul) for c, (*_, kabul) in zip(cevaplar, SORULAR)]
        bilmiyor = ["bilmiyorum" in norm_cevap(c) for c in cevaplar[len(SORULAR):]]
        return dogru, bilmiyor

    d_kapali, b_kapali = puanla(kapali)
    d_rag, b_rag = puanla(rag)
    d_altin, _ = puanla(altin)
    n = len(SORULAR)
    print(f"{'kip':<34} {'doğru (cevaplı)':>16} {'Bilmiyorum (cevapsız)':>22}")
    print(f"{'kapalı kitap (bağlam yok)':<34} {sum(d_kapali):>9}/{n} = {np.mean(d_kapali):.3f} "
          f"{sum(b_kapali):>14}/{len(CEVAPSIZ)}")
    print(f"{'RAG (karma ilk 5)':<34} {sum(d_rag):>9}/{n} = {np.mean(d_rag):.3f} "
          f"{sum(b_rag):>14}/{len(CEVAPSIZ)}")
    print(f"{'altın bağlam (yalnız ilgili parça)':<34} {sum(d_altin):>9}/{n} = {np.mean(d_altin):.3f}")
    ps = np.mean(d_rag)
    print(f"RAG doğruluğu için kaba %95 aralık (normal yaklaşım): {ps:.3f} ± "
          f"{1.96 * math.sqrt(ps * (1 - ps) / n):.3f}")

    # ------------------------------------------------------------ 9. hata kaynağı ve sadakat
    baslik("9. Hata kaynağı: geri getirme mi, üretim mi?")
    bulundu = [o["isabet@5"] == 1.0 for o in OLC["Karma (BM25 kök + e5, RRF)"]]
    tablo = Counter((b, d) for b, d in zip(bulundu, d_rag))
    print(f"                           üretim doğru   üretim yanlış")
    print(f"ilgili parça ilk 5'te      {tablo[(True, True)]:>12}   {tablo[(True, False)]:>13}   <- yanlışlar üretim hatası")
    print(f"ilgili parça ilk 5'te yok  {tablo[(False, True)]:>12}   {tablo[(False, False)]:>13}   <- yanlışlar geri getirme hatası")
    kaynak_dogru, dayanak = 0, 0
    for j, ((*_, kabul), r, c, ok) in enumerate(zip(SORULAR, SIRA["Karma (BM25 kök + e5, RRF)"], rag, d_rag)):
        if not ok:
            continue
        atif = [int(x) for x in re.findall(r"\[(\d+)\]", c) if 1 <= int(x) <= K_BAGLAM]
        verilen = r[:K_BAGLAM]
        if any(verilen[x - 1] in ILG[j] for x in atif):
            kaynak_dogru += 1
        baglam = norm_cevap(" ".join(parcalar[i]["metin"] for i in verilen))
        if any(norm_cevap(k) in baglam for k in kabul):
            dayanak += 1
    print(f"doğru RAG cevaplarında: kabul edilen dize bağlamda geçiyor (dayanak) {dayanak}/{sum(d_rag)}; "
          f"gösterilen [n] ilgili parçayı işaret ediyor {kaynak_dogru}/{sum(d_rag)}")
    print("örnek cevaplar (soru | kapalı kitap | RAG):")
    for j in (0, 5, 12, 20, n, n + 1):
        s = tum_sorular[j]
        print(f"  S{j + 1}: {s}\n     kapalı: {kapali[j][:110]!r}\n     RAG:    {rag[j][:110]!r}")

    # ------------------------------------------------------------ 10. bağlam ortasında kaybolma
    baslik("10. Bağlam ortasında kaybolma: altın parçanın konumu (10 parçalık bağlam)")
    K_LITM = 10
    mesajlar, anahtar = [], []
    for j, ((s, *_), r, g) in enumerate(zip(SORULAR, SIRA["Karma (BM25 kök + e5, RRF)"], ILG)):
        celdirici = [i for i in r if i not in g and parcalar[i]["dosya"] != SORULAR[j][1]][:K_LITM - 1]
        assert len(celdirici) == K_LITM - 1
        for konum in range(K_LITM):
            idler = celdirici[:konum] + [altin_id[j]] + celdirici[konum:]
            mesajlar.append(rag_mesaji(s, idler))
            anahtar.append((j, konum))
    t0 = time.time()
    cevap = uret(mesajlar, batch=4)
    dogruluk = np.zeros(K_LITM)
    for (j, konum), c in zip(anahtar, cevap):
        dogruluk[konum] += dogru_mu(c, SORULAR[j][3])
    dogruluk /= len(SORULAR)
    uz = np.mean([len(tok(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True))["input_ids"])
                  for m in mesajlar[:K_LITM]])
    print(f"{len(mesajlar)} üretim, {time.time() - t0:.1f} s; ortalama istem uzunluğu ~{uz:.0f} jeton")
    print("konum:    " + " ".join(f"{k + 1:>5}" for k in range(K_LITM)))
    print("doğruluk: " + " ".join(f"{x:>5.3f}" for x in dogruluk))
    print(f"baş (1) = {dogruluk[0]:.3f}, orta (4-7) ort. = {dogruluk[3:7].mean():.3f}, son (10) = {dogruluk[-1]:.3f}")
    plt.figure(figsize=(6, 3.6))
    plt.plot(range(1, K_LITM + 1), dogruluk, marker="o")
    plt.axhline(np.mean(d_kapali), color="gray", ls="--", label="kapalı kitap")
    plt.xlabel("altın parçanın bağlamdaki konumu (1 = ilk)")
    plt.ylabel("doğruluk")
    plt.ylim(0, 1)
    plt.xticks(range(1, K_LITM + 1))
    plt.title(f"{len(SORULAR)} soru, {K_LITM} parçalık bağlam, {URETICI_ADI.split('/')[1]}")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(CIKTI / "0025_konum.png", dpi=150)
    plt.close()

    baslik("Özet")
    print(f"tepe GPU belleği: {torch.cuda.max_memory_allocated() / 2**30:.2f} GB; "
          f"toplam süre: {time.time() - t_bas:.0f} s")


if __name__ == "__main__":
    main()
