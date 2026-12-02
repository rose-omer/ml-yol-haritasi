"""Ders 0027 — Proje: yerel belgeler üzerinde RAG ve araç çağıran ajan.

Dört dosya (indeks.py, rag.py, ajan.py, degerlendir.py) bu tek dosyada toplandı; her biri bir alt komuttur:
  indeks        derlem seçimi, lisans denetimi, parçalama, BM25 + e5 + FAISS, 100 soruluk set
  rag           karma arama, yeniden sıralama, üretim, kaynak gösterme (3 geri getirme kipi)
  ajan          ReAct döngüsü: ara (karma arama) + hesapla; MCP sunucusu üzerinden
  degerlendir   doğruluk ve güven aralığı, recall@k, hata sınıflandırma, LLM yargıcı ve insan etiketi

Yerel model Qwen/Qwen2.5-1.5B-Instruct (Ders 0025 ve 0026 ile aynı); Ders 0025'in BM25, parçalama ve
RRF kodu ile donmuş derlemi (asama-7/veri/0025_derlem.json), Ders 0026'nın ajan döngüsü ve MCP sunucusu
içe aktarılır. Dış API yok. Her alt komut kendi sonucunu asama-7/veri/0027_*.json dosyasına yazar.

Çalıştırma (depo kökünden, GPU kuralı gereği kilitli çalıştırıcıyla; dört komut sırayla):
  asama-7\\.venv-gpu\\Scripts\\python.exe araclar\\gpu_calistir.py asama-7\\.venv-gpu\\Scripts\\python.exe asama-7\\kod\\0027_proje.py indeks > asama-7\\kod\\cikti\\0027_cikti.txt
  ... 0027_proje.py rag >> asama-7\\kod\\cikti\\0027_cikti.txt
  ... 0027_proje.py ajan >> asama-7\\kod\\cikti\\0027_cikti.txt
  ... 0027_proje.py degerlendir >> asama-7\\kod\\cikti\\0027_cikti.txt
"""
import importlib
import json
import math
import re
import sys
import time
from types import SimpleNamespace
from collections import Counter, defaultdict
from pathlib import Path

import faiss
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import sentence_transformers  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
KOD = Path(__file__).resolve().parent
sys.path.insert(0, str(KOD))
r25 = importlib.import_module("0025_rag")            # Ders 0025: BM25, parçalama, RRF, derlem, ilk 34 soru
r26 = importlib.import_module("0026_react_ajan")     # Ders 0026: MCP sunucusu, ReAct döngüsü, güvenli hesap
SORULAR, CEVAPSIZ = r25.SORULAR, r25.CEVAPSIZ
jetonla, norm_cevap, sayilar = r25.jetonla, r25.norm_cevap, r26.sayilar
baslik, kontrol = r26.baslik, r26.kontrol
KOK, CIKTI = r25.KOK, r25.CIKTI
VERI = KOK / "asama-7" / "veri"
CIHAZ = "cuda"
PARCA_BOY, ORTUSME = 120, 30            # Ders 0025'in ana ayarı
GRUP = 10                               # ajan: aynı anda yürütülen görev sayısı (KV belleği için)
K_BAGLAM, M_ADAY = 5, 20                # üretici 5 parça görür; yeniden sıralayıcı ilk 20 adayı puanlar
SISTEM_RAG = ("Yalnız verilen belgelerdeki bilgiyle cevap ver. Cevap belgelerde yoksa yalnız "
              "'Bilmiyorum' yaz. Kısa cevap ver ve dayandığın belgeyi [n] biçiminde göster.")
TURLER = ["tek", "cok", "hesap", "yok"]
TUR_AD = {"tek": "tek belge", "cok": "çok belge", "hesap": "hesap gerektiren", "yok": "yanıtı olmayan"}
SISTEMLER = ["yogun", "karma", "ys", "ajan"]
SISTEM_AD = {"yogun": "RAG yalnız yoğun", "karma": "RAG karma", "ys": "RAG karma + yeniden sıralama",
             "ajan": "Ajan (ReAct)"}


# ================================================================ soru seti (100 soru)
# OLGU: Ders 0025'in 34 sorusunun her biri bir "olgu"dur. ifade: çok belge sorularında kullanılır.
# sayi: kabul edilen sayısal değerler (yoksa metin cevabı; kabul listesi SORULAR'dadır).
# alt: sayısal olgularda kabul edilen ek yazılışlar.
OLGU = {
    0: ("kayma matrisi [[1,1],[0,1]]'in en büyük tekil değeri", [1.618]),
    1: ("güç yinelemesiyle SVD projesinde ikinci bileşenin yakınsama oranı ρ", [0.92023, 0.92]),
    2: ("PAC sonlu sınıf sınırında hipotez sınıfını 1000 kat büyütmenin logaritmik terime eklediği değer", [6.9]),
    3: ("GELU'nun tanh yaklaşımında z küpünün katsayısı", [0.044715]),
    4: ("ReLU ağlarında Kaiming ilklendirmesinin ağırlık varyansı", None),
    5: ("BT.709'da yeşil kanalın luma katsayısı", [0.7152]),
    6: ("OpenCV 8 bitlik HSV'de ton kanalının üst sınırı", [180]),
    7: ("RANSAC eşiğinde α = 0,95 ve iki boyutlu hata için eşik (σ cinsinden)", [2.45]),
    8: ("homografi matrisinin serbestlik derecesi", [8]),
    9: ("homografiyi kestirmek için gereken en az nokta çifti sayısı", [4]),
    10: ("COLMAP'in başlangıç çifti için medyan üçgenleme açısı eşiği", [16]),
    11: ("SuperPoint dedektör başlığında softmax'ın alındığı kanal sayısı", [65]),
    12: ("ImageNet eğitim kümesindeki yaklaşık görüntü sayısı", [1.28, 1280000, 1281167]),
    13: ("ResNet'in kök katmanının 224 piksellik girdiyi indirdiği boyut", [56]),
    14: ("MobileNetV2'nin ters artık bloğunda kullanılan aktivasyon", None),
    15: ("ConvNeXt'te 7×7 derinlik çekirdeğine geçmenin eklediği GFLOP", [0.08]),
    16: ("GAN'da optimal ayırıcıyla değer fonksiyonunun en küçük değeri", [1.386]),
    17: ("üretici veri dağılımını öğrenince optimal ayırıcının her yerde verdiği değer", [0.5]),
    18: ("düzgün 8 bitlik modelin bit/boyut değeri", [8]),
    19: ("bayt düzeyinde BPE'de K birleştirmeden sonraki sözlük boyutu", None),
    20: ("SwiGLU kullanan FFN'in gizli boyutunun d'ye oranı", [2.6667, 2.67, 2.66]),
    21: ("bir transformer bloğundaki yaklaşık parametre sayısının d² katsayısı", [12]),
    22: ("paylaşımlı bellekte transpozda bank çatışmasını önleyen satır genişliği", [33]),
    23: ("Medium için 7 inç genişlikte 200 DPI şeklin piksel genişliği", [1400]),
    24: ("Zhang ve ark. rastgele etiket deneyinde MLP 1×512'nin CIFAR10 eğitim doğruluğu", [99.34]),
    25: ("Holm yönteminde i. sıradaki p değerinin karşılaştırıldığı eşik", None),
    26: ("PyTorch momentumunda etkin öğrenme oranı", None),
    27: ("M bloklu bir artık ağın açıldığı yol sayısı", None),
    28: ("kamera iç parametre matrisi K'nın en çok serbestlik derecesi", [5]),
    29: ("düzgün dağılımlı bir dil modelinin perplexity değeri", None),
    30: ("CUDA'da n elemanı B iş parçacıklı bloklarla işlemek için gereken blok sayısı", None),
    31: ("Gauss kod çözücülü VAE'de KL ağırlığı β ile kod çözücü varyansının ilişkisi", None),
    32: ("sklearn'deki ccp_alpha ile budamadaki α'nın ilişkisi", None),
    33: ("XGBoost'ta bir yaprağın en iyi ağırlığı", None),
}
ALT = {16: ["ln4", "log4"], 20: ["8/3", "8d/3"], 17: ["1/2"]}

# (olgu no, soru, ifade): gold değer Python'da hesaplanır ve ajanın hesap aracıyla da doğrulanır
HESAP = [
    (12, "ImageNet eğitim kümesindeki yaklaşık görüntü sayısının yüzde 10'unu bul.", "1280000 * 0.1"),
    (5, "BT.709 standardında yeşil kanalın luma katsayısını 255 ile çarp.", "0.7152 * 255"),
    (28, "Kamera iç parametre matrisi K'nın en çok serbestlik derecesinin karesini bul.", "5 ** 2"),
    (11, "SuperPoint dedektör başlığındaki softmax'ın kanal sayısından 1 çıkar.", "65 - 1"),
    (9, "Homografiyi kestirmek için gereken en az nokta çifti sayısını 2 ile çarp.", "4 * 2"),
    (8, "Bir homografi matrisinin serbestlik derecesini 2 ile çarp.", "8 * 2"),
    (21, "d = 512 olan bir transformer bloğunda yaklaşık kaç parametre vardır?", "12 * 512 ** 2"),
    (20, "d = 768 olan bir modelde SwiGLU kullanan FFN'in gizli boyutu yaklaşık kaçtır?", "8 / 3 * 768"),
    (27, "M = 10 bloklu bir artık ağ kaç yola açılır?", "2 ** 10"),
    (30, "n = 1000 elemanı B = 256 iş parçacıklı bloklarla işlemek için kaç blok gerekir?", None),
    (4, "ReLU ağında Kaiming ilklendirmesiyle n_in = 512 için ağırlık varyansı kaçtır?", "2 / 512"),
    (26, "PyTorch momentumunda η = 0,01 ve β = 0,9 ise etkin öğrenme oranı kaçtır?", "0.01 / (1 - 0.9)"),
    (25, "Holm yönteminde α = 0,05, m = 10 ve i = 3 için karşılaştırma eşiği kaçtır?", "0.05 / (10 - 3 + 1)"),
    (19, "Bayt düzeyinde BPE'de K = 1000 birleştirmeden sonra sözlük boyutu kaç olur?", "256 + 1000"),
    (31, "Gauss kod çözücülü VAE'de kod çözücü standart sapması σ = 0,5 ise KL ağırlığı β kaçtır?", "2 * 0.5 ** 2"),
    (33, "XGBoost'ta G_j = -6, H_j = 10 ve λ = 2 ise yaprağın en iyi ağırlığı kaçtır?", "-(-6) / (10 + 2)"),
    (23, "Medium için 5 inç genişlikte 200 DPI şekil kaç piksel genişliğindedir?", "5 * 200"),
    (2, "PAC sonlu sınıf sınırında hipotez sınıfını 1 000 000 kat büyütmek logaritmik terime yaklaşık ne ekler?", "ln(10 ** 6)"),
    (16, "GAN'da optimal ayırıcıyla değer fonksiyonunun en küçük değerinin mutlak değerini 2 ile çarp.", "2 * ln(4)"),
    (7, "RANSAC eşiğinde α = 0,95 ve iki boyutlu hata için eşik σ cinsinden bilinir; σ = 2 piksel ise eşik kaç pikseldir?", "2.45 * 2"),
    (10, "COLMAP başlangıç çiftinin medyan üçgenleme açısı eşiğini radyana çevir.", "16 * 3.141592653589793 / 180"),
    (15, "ConvNeXt'te 7×7 derinlik çekirdeğine geçmenin eklediği GFLOP değerini 5 ile çarp.", "0.08 * 5"),
    (24, "Zhang ve ark. rastgele etiket deneyinde MLP 1×512'nin CIFAR10 eğitim doğruluğunu yüzde cinsinden 100'den çıkar.", "100 - 99.34"),
    (13, "ResNet'in kök katmanı 224 piksellik girdiyi kaç piksele indirir? Çıkış haritasındaki toplam piksel sayısını (kare) bul.", "56 ** 2"),
    (3, "GELU'nun tanh yaklaşımında z küpünün katsayısını 1000 ile çarp.", "0.044715 * 1000"),
    (1, "Güç yinelemesiyle SVD projesinde ikinci bileşende ölçülen yakınsama oranı ρ'nun karesini bul.", "0.92023 ** 2"),
    (0, "Kayma matrisi [[1,1],[0,1]]'in en büyük tekil değerinin karesini bul.", "1.618033988749895 ** 2"),
]

# yanıtı olmayan sorular: (soru, derlemde bulunmaması gereken küçük harfli dizeler)
YOK = [
    (CEVAPSIZ[0], ["shor algoritması", "rsa-2048"]),
    (CEVAPSIZ[1], ["evoformer", "alphafold"]),
    (CEVAPSIZ[2], ["kubernetes"]),
    (CEVAPSIZ[3], ["elektrikli otomobil"]),
    ("Mamba modelinde durum boyutu N varsayılan olarak kaçtır?", ["mamba"]),
    ("Whisper large-v3 kaç dilde eğitildi?", ["whisper"]),
    ("T5-11B modelinin sözlük boyutu kaçtır?", ["t5-11b"]),
    ("Stable Diffusion 3'ün MMDiT bloğunda kaç dikkat başlığı vardır?", ["mmdit"]),
    ("PaLM 540B'nin eğitiminde kaç TPU v4 çipi kullanıldı?", ["palm"]),
    ("StyleGAN3'te takma ad önleyici süzgecin kesim frekansı nedir?", ["stylegan3"]),
    ("YOLOv9'un PGI modülü kaç yardımcı dal içerir?", ["yolov9"]),
    ("SA-1B veri kümesinde kaç maske vardır?", ["sa-1b"]),
    ("Llama 3 405B modelinin bağlam uzunluğu kaçtır?", ["405b"]),
    ("Gemini 1.5 Pro'nun bağlam penceresi kaç jetondur?", ["gemini"]),
    ("BERT-base modelinde kaç parametre vardır?", ["bert-base"]),
]


def hesap_gold(olgu, ifade):
    if ifade is None:                                    # tavan: n = 1000, B = 256
        return float(math.ceil(1000 / 256))
    return float(r26.guvenli_hesapla(ifade))


def soru_seti():
    """100 soru: 34 tek belge + 24 çok belge + 27 hesap gerektiren + 15 yanıtı olmayan."""
    S = []
    for n, (soru, _, _, kabul) in enumerate(SORULAR):
        S.append({"id": f"T{n + 1:02d}", "tur": "tek", "soru": soru, "olgular": [n], "gold": None,
                  "altin": kabul[0]})
    rng = np.random.default_rng(27)
    havuz = [int(x) for x in np.concatenate([rng.permutation(34), rng.permutation(34), rng.permutation(34)])]
    gorulen, ciftler = set(), []
    while len(ciftler) < 24:
        a = havuz.pop(0)
        for t, b in enumerate(havuz):
            if SORULAR[a][1] != SORULAR[b][1] and frozenset((a, b)) not in gorulen:
                havuz.pop(t)
                gorulen.add(frozenset((a, b)))
                ciftler.append((a, b))
                break
    for n, (a, b) in enumerate(ciftler):
        S.append({"id": f"C{n + 1:02d}", "tur": "cok", "olgular": [a, b], "gold": None,
                  "soru": f"Ders notlarından iki bilgiyi bul ve ikisini de yaz: (1) {OLGU[a][0]}; (2) {OLGU[b][0]}.",
                  "altin": f"{SORULAR[a][3][0]} ; {SORULAR[b][3][0]}"})
    for n, (o, soru, ifade) in enumerate(HESAP):
        g = hesap_gold(o, ifade)
        S.append({"id": f"H{n + 1:02d}", "tur": "hesap", "soru": soru, "olgular": [o], "gold": g,
                  "altin": f"{g:.10g}", "ifade": ifade})
    for n, (soru, _) in enumerate(YOK):
        S.append({"id": f"Y{n + 1:02d}", "tur": "yok", "soru": soru, "olgular": [], "gold": None,
                  "altin": "Bilmiyorum"})
    return S


# ================================================================ puanlama (altın yanıt ile karşılaştırma)
def temiz(c):
    """Kaynak göstergelerini [n] ve numaralama işaretlerini (1) kaldırır; sayı ayıklamayı bozmasınlar."""
    c = re.sub(r"\[\d+\]", " ", c)
    return re.sub(r"\(\d\)", " ", c)


def sayilar_kesir(c):
    """Metindeki sayılar ve a/b kesirleri."""
    x = sayilar(c)
    for a, b in re.findall(r"(\d+(?:[.,]\d+)?)\s*/\s*(\d+(?:[.,]\d+)?)", c):
        a, b = float(a.replace(",", ".")), float(b.replace(",", "."))
        if b:
            x.append(a / b)
    return x


def yakin(x, v, goreli=2e-3):
    return abs(x - v) <= max(goreli * abs(v), 1e-9)


def olgu_dogru(c, o):
    sayi = OLGU[o][1]
    if sayi is None:
        return r25.dogru_mu(c, SORULAR[o][3])
    if any(yakin(x, v) for x in sayilar_kesir(c) for v in sayi):
        return True
    return any(norm_cevap(a) in norm_cevap(c) for a in ALT.get(o, []))


def dogru_mu(q, cevap):
    if cevap is None:
        return False
    c = temiz(cevap)
    bilmiyor = "bilmiyorum" in norm_cevap(c)
    if q["tur"] == "yok":
        return bilmiyor
    if bilmiyor:
        return False
    if q["tur"] == "hesap":
        n = sayilar(c)
        return bool(n) and yakin(n[-1], q["gold"])
    return all(olgu_dogru(c, o) for o in q["olgular"])


# ================================================================ indeks.py: derlem, lisans, indeks
SOZLUK = {}


def kimlikler(s):
    """Metni kelime kimliklerine çevirir (jetonlama Ders 0025'in jetonla'sı)."""
    return np.array([SOZLUK.setdefault(w, len(SOZLUK)) for w in jetonla(s)], dtype=np.uint64)


def pencere_ozetleri(ids, boy=12):
    """Her boy kelimelik kayan pencerenin 64 bitlik çok terimli özeti: h = sum_j (id_j + 1) * B^(boy-1-j)."""
    if len(ids) < boy:
        return np.zeros(0, dtype=np.uint64)
    h = np.zeros(len(ids) - boy + 1, dtype=np.uint64)
    for j in range(boy):
        h = h * np.uint64(1000003) + ids[j:len(ids) - boy + 1 + j] + np.uint64(1)
    return h


def lisans_ve_secim(bolumler):
    """Derlem seçimi ve lisans denetimi: yol deseni, aşama dağılımı, 12 kelimelik örtüşme taraması."""
    baslik("1. Derlem seçimi ve lisans denetimi")
    dosyalar = sorted({b["dosya"] for b in bolumler})
    desen = re.compile(r"^asama-\d/lessons/\d{4}-[a-z0-9-]+\.html$")
    kontrol("bütün derlem dosyaları depo içinde asama-N/lessons/NNNN-*.html", all(desen.match(d) for d in dosyalar),
            f"{len(dosyalar)}/{len(dosyalar)}")
    kelime = Counter()
    ders = defaultdict(set)
    for b in bolumler:
        kelime[b["dosya"].split("/")[0]] += len(b["metin"].split())
        ders[b["dosya"].split("/")[0]].add(b["dosya"])
    print("aşama   ders  kelime")
    for a in sorted(kelime):
        print(f"{a:<7} {len(ders[a]):>4} {kelime[a]:>7}")
    # model lisansları: HF önbelleğindeki model kartının 'license:' satırı
    for ad in ("Qwen--Qwen2.5-1.5B-Instruct", "intfloat--multilingual-e5-small"):
        kart = next((Path.home() / ".cache/huggingface/hub" / f"models--{ad}" / "snapshots").glob("*/README.md"))
        lis = re.search(r"^license:\s*(\S+)", kart.read_text(encoding="utf-8"), re.M).group(1)
        print(f"model {ad.replace('--', '/')}: license = {lis}")
    # 12 kelimelik kayan pencere: derlemden kaynak makale metinlerine örtüşme
    t0 = time.time()
    derlem_h = np.unique(np.concatenate([pencere_ozetleri(kimlikler(b["metin"])) for b in bolumler]))
    print(f"derlem: {len(derlem_h)} ayrı 12 kelimelik pencere")
    kaynak_dosyalar = sorted(KOK.glob("asama-*/kaynaklar/metin/*.txt"))
    ortak, toplam, satir = np.zeros(0, dtype=np.uint64), 0, []
    for p in kaynak_dosyalar:
        h = np.unique(pencere_ozetleri(kimlikler(p.read_text(encoding="utf-8", errors="replace"))))
        eslesen = np.intersect1d(h, derlem_h, assume_unique=True)
        toplam += len(h)
        ortak = np.union1d(ortak, eslesen)
        satir.append((len(eslesen), p.parent.parent.parent.name + "/" + p.name))
    satir.sort(reverse=True)
    print(f"kaynak makale metinleri: {len(kaynak_dosyalar)} dosya, {toplam} pencere; {time.time() - t0:.1f} s")
    print(f"derlem ile ortak 12 kelimelik pencere: {len(ortak)} (derlemin {100 * len(ortak) / len(derlem_h):.3f}%)")
    for n, ad in satir[:3]:
        print(f"   {ad}: {n} ortak pencere")
    return dosyalar


class Dizin:
    """indeks.py: parçalar, 5 harf kök BM25, e5 vektörleri, FAISS düz iç çarpım indeksi."""

    def __init__(self, gm=None):
        self.bolumler, self.ozet = r25.derlem_yukle()
        self.parcalar = r25.parcala(self.bolumler, PARCA_BOY, ORTUSME)
        self.metinler = [r25.ust_veri_ekle(p) for p in self.parcalar]
        self.bm = r25.BM25([jetonla(m, 5) for m in self.metinler])
        self.gm = gm
        self.t_gomme = None
        if gm is not None:
            yol = VERI / f"0027_gomme_{self.ozet}.npy"
            if yol.exists():
                self.P = np.load(yol)
            else:
                t0 = time.time()
                self.P = gm.encode(["passage: " + m for m in self.metinler], batch_size=128,
                                   normalize_embeddings=True, convert_to_numpy=True,
                                   show_progress_bar=False).astype(np.float32)
                torch.cuda.synchronize()
                self.t_gomme = time.time() - t0
                np.save(yol, self.P)
            self.faiss = faiss.IndexFlatIP(self.P.shape[1])
            self.faiss.add(self.P)

    def sorgu_vektorleri(self, sorular):
        return self.gm.encode(["query: " + s for s in sorular], batch_size=64, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False).astype(np.float32)

    def yogun(self, qv, k=100):
        return [int(i) for i in self.faiss.search(qv[None], k)[1][0]]

    def seyrek(self, soru, k=100):
        return self.bm.ara(jetonla(soru, 5), k)

    def karma(self, soru, qv, k=100):
        return r25.rrf([self.seyrek(soru), self.yogun(qv)], n=k)

    def ilgili(self, S):
        """Her olgu için altın parça kümesi: altın dosyada ve anahtar dizeyi içeren parçalar."""
        olgu = {}
        for o, (_, dosya, anahtar, _) in enumerate(SORULAR):
            olgu[o] = {i for i, p in enumerate(self.parcalar) if p["dosya"] == dosya and anahtar in p["metin"]}
        return olgu

    def baglam(self, idler):
        return "\n\n".join(f"[{n}] ({self.parcalar[i]['ders']} — {self.parcalar[i]['bolum']})\n"
                           f"{self.parcalar[i]['metin']}" for n, i in enumerate(idler, 1))


def metrikler(sira, kumeler):
    """Kaynak recall@k: altın olguların kaçında en az bir altın parça ilk k'de. tümü@k: bütün olgular."""
    ilk = [next((r for r, i in enumerate(sira, 1) if i in k), None) for k in kumeler]
    s = {"rr": 1.0 / min(r for r in ilk if r) if any(ilk) else 0.0}
    for k in (1, 3, 5, 10, 20):
        s[f"recall@{k}"] = float(np.mean([r is not None and r <= k for r in ilk]))
        s[f"tumu@{k}"] = float(all(r is not None and r <= k for r in ilk))
    return s


def metrik_tablosu(S, SIRA, ILG, ad_listesi):
    """Cevaplı sorularda (85) her geri getirme kipi için tür kırılımlı recall tablosu."""
    cevapli = [j for j, q in enumerate(S) if q["tur"] != "yok"]
    print(f"{'kip':<30} {'recall@1':>8} {'recall@5':>8} {'recall@10':>9} {'recall@20':>9} {'MRR':>6} "
          f"{'tek@5':>6} {'çok@5':>6} {'hesap@5':>8}")
    sonuc = {}
    for ad in ad_listesi:
        m = [metrikler(SIRA[ad][j], [ILG[o] for o in S[j]["olgular"]]) for j in cevapli]
        ort = lambda a, t=None: float(np.mean([x[a] for x, j in zip(m, cevapli) if t is None or S[j]["tur"] == t]))
        sonuc[ad] = {a: ort(a) for a in m[0]}
        print(f"{ad:<30} {ort('recall@1'):>8.3f} {ort('recall@5'):>8.3f} {ort('recall@10'):>9.3f} "
              f"{ort('recall@20'):>9.3f} {ort('rr'):>6.3f} {ort('tumu@5', 'tek'):>6.3f} "
              f"{ort('tumu@5', 'cok'):>6.3f} {ort('tumu@5', 'hesap'):>8.3f}")
    return sonuc


def indeks_komutu():
    t_bas = time.time()
    print(f"torch {torch.__version__}, transformers {transformers.__version__}, "
          f"sentence-transformers {sentence_transformers.__version__}, faiss {faiss.__version__}, numpy {np.__version__}")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print("=== indeks.py ===")
    bolumler, ozet = r25.derlem_yukle()
    lisans_ve_secim(bolumler)

    baslik("2. Parçalama, BM25, e5 vektörleri, FAISS")
    gm = SentenceTransformer(r25.GOMME_ADI, device=CIHAZ)
    dz = Dizin(gm)
    boy = [len(p["metin"].split()) for p in dz.parcalar]
    print(f"derlem sha256 = {dz.ozet}: {len(dz.bolumler)} bölüm -> {len(dz.parcalar)} parça "
          f"({PARCA_BOY} kelime, {ORTUSME} örtüşme; ortalama {np.mean(boy):.1f} kelime)")
    if dz.t_gomme is not None:
        print(f"gömme: {dz.P.shape[0]} parça x {dz.P.shape[1]} boyut, {dz.t_gomme:.1f} s ({1000 * dz.t_gomme / dz.P.shape[0]:.2f} ms/parça)")
    else:
        print(f"gömme: {dz.P.shape[0]} parça x {dz.P.shape[1]} boyut (önbellekten)")
    kontrol("parça vektörü normu |‖p‖ - 1| en büyük < 1e-5", float(np.abs(np.linalg.norm(dz.P, axis=1) - 1).max()) < 1e-5)
    kontrol("ilk 50 parçanın kendi vektörüyle en yakın komşusu kendisidir",
            all(dz.yogun(dz.P[i], 1)[0] == i for i in range(50)))

    baslik("3. Soru seti: 100 soru, tür, altın yanıt, altın kaynak")
    S = soru_seti()
    sayi = Counter(q["tur"] for q in S)
    print("tür sayıları: " + ", ".join(f"{TUR_AD[t]} {sayi[t]}" for t in TURLER) + f"; toplam {len(S)}")
    kontrol("100 soru, kimlikler ayrı", len(S) == 100 and len({q["id"] for q in S}) == 100)
    dosya_metni = defaultdict(str)
    for b in dz.bolumler:
        dosya_metni[b["dosya"]] += " " + b["metin"]
    kontrol("her olgunun anahtar dizesi altın dosyada geçiyor",
            all(a in dosya_metni[d] for _, d, a, _ in SORULAR), f"{len(SORULAR)}/{len(SORULAR)}")
    ILG = dz.ilgili(S)
    kontrol("her olgu için en az bir altın parça", all(ILG[o] for o in ILG),
            f"olgu başına altın parça: ort. {np.mean([len(v) for v in ILG.values()]):.2f}, "
            f"en az {min(len(v) for v in ILG.values())}, en çok {max(len(v) for v in ILG.values())}")
    tum = " ".join(dosya_metni.values()).lower()
    var = sum(tum.count(t) for _, terimler in YOK for t in terimler)
    kontrol("yanıtı olmayan 15 soruda ayırt edici terimlerin derlemde sayısı 0", var == 0, f"toplam {var}")
    fark = max(abs(q["gold"] - float(r26.guvenli_hesapla(q["ifade"]))) for q in S if q["tur"] == "hesap" and q["ifade"])
    kontrol("hesap sorularının altın değeri ajanın hesap aracıyla aynı (26 ifade + 1 tavan)", fark < 1e-9,
            f"en büyük fark {fark:.1e}")
    for q in (S[0], S[34], S[58], S[85]):
        print(f"  {q['id']} [{TUR_AD[q['tur']]}] {q['soru']}\n      altın yanıt: {q['altin']}; altın olgu: {q['olgular']}")
    (VERI / "0027_sorular.json").write_text(json.dumps(S, ensure_ascii=False), encoding="utf-8")

    baslik("4. Geri getirme (yeniden sıralama olmadan): BM25, yalnız yoğun, karma")
    qv = dz.sorgu_vektorleri([q["soru"] for q in S])
    SIRA = {"BM25 (5 harf kök)": [dz.seyrek(q["soru"]) for q in S],
            "yalnız yoğun (e5)": [dz.yogun(v) for v in qv]}
    SIRA["karma (RRF, k = 60)"] = [r25.rrf([a, b]) for a, b in zip(*SIRA.values())]
    metrik_tablosu(S, SIRA, ILG, SIRA)
    print(f"toplam süre {time.time() - t_bas:.1f} s; doğrulama {r26.SAYAC['gecti']}/{r26.SAYAC['toplam']}")


# ================================================================ rag.py: karma arama, yeniden sıralama, üretim
class Yerel:
    """Yerel model sunumu: tek süreç, bfloat16, sol dolgulu batch üretim (vLLM bu makinede çalıştırılmadı)."""

    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(r25.URETICI_ADI)
        self.tok.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(r25.URETICI_ADI, dtype=torch.bfloat16).to(CIHAZ).eval()
        gc = self.model.generation_config
        gc.temperature = gc.top_p = gc.top_k = None
        self.evet, self.hayir = self.tok.encode("Evet")[0], self.tok.encode("Hayır")[0]

    def sablon(self, mesajlar):
        return [self.tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) for m in mesajlar]

    @torch.no_grad()
    def uret(self, mesajlar, batch=8, yeni=64):
        cikti = []
        for i in range(0, len(mesajlar), batch):
            girdi = self.tok(self.sablon(mesajlar[i:i + batch]), return_tensors="pt", padding=True).to(CIHAZ)
            g = self.model.generate(**girdi, max_new_tokens=yeni, do_sample=False, pad_token_id=self.tok.pad_token_id)
            cikti += self.tok.batch_decode(g[:, girdi["input_ids"].shape[1]:], skip_special_tokens=True)
        return [c.strip() for c in cikti]

    @torch.no_grad()
    def evet_puani(self, ciftler, batch=16):
        """Sıfır atışlı yeniden sıralayıcı: logit(Evet) - logit(Hayır) (Ders 0025, Bölüm 6)."""
        puan = []
        for i in range(0, len(ciftler), batch):
            mesajlar = [[{"role": "system", "content": "Belgenin soruyu cevaplayıp cevaplamadığına karar ver. "
                                                       "Yalnız Evet ya da Hayır yaz."},
                         {"role": "user", "content": f"Soru: {s}\n\nBelge: {d}\n\n"
                                                     "Bu belge sorunun cevabını içeriyor mu?"}]
                        for s, d in ciftler[i:i + batch]]
            girdi = self.tok(self.sablon(mesajlar), return_tensors="pt", padding=True).to(CIHAZ)
            logit = self.model(**girdi, logits_to_keep=1).logits[:, -1].float()
            puan += (logit[:, self.evet] - logit[:, self.hayir]).tolist()
        return puan


def yeniden_sirala(dz, yerel, soru, sira, m=M_ADAY):
    p = yerel.evet_puani([(soru, dz.metinler[i]) for i in sira[:m]])
    return [i for _, i in sorted(zip(p, sira[:m]), key=lambda x: -x[0])] + sira[m:]


def rag_mesaji(dz, soru, idler):
    return [{"role": "system", "content": SISTEM_RAG},
            {"role": "user", "content": f"Belgeler:\n{dz.baglam(idler)}\n\nSoru: {soru}"}]


def kaynak_kontrol(idler, cevap, kume):
    """Cevaptaki [n] göstergeleri ilgili bir parçayı işaret ediyor mu? (ilk 5 parça içinde)"""
    atif = [int(x) for x in re.findall(r"\[(\d+)\]", cevap) if 1 <= int(x) <= len(idler)]
    return bool(atif) and any(idler[x - 1] in kume for x in atif)


def kume_birlesim(ILG, q):
    return set().union(*[ILG[o] for o in q["olgular"]]) if q["olgular"] else set()


def tur_dogruluk(S, dogru):
    """Tür kırılımı: {tür: (doğru, toplam)}, ayrıca genel."""
    s = {t: (sum(d for d, q in zip(dogru, S) if q["tur"] == t), sum(q["tur"] == t for q in S)) for t in TURLER}
    s["genel"] = (sum(dogru), len(S))
    return s


def tur_satiri(ad, s):
    return f"{ad:<30} " + " ".join(f"{s[t][0]:>3}/{s[t][1]:<3} {s[t][0] / s[t][1]:.3f}" for t in TURLER + ["genel"])


def rag_komutu():
    t_bas = time.time()
    torch.manual_seed(0)
    print(f"torch {torch.__version__}, transformers {transformers.__version__}, numpy {np.__version__}")
    print("=== rag.py ===")
    S = json.loads((VERI / "0027_sorular.json").read_text(encoding="utf-8"))
    gm = SentenceTransformer(r25.GOMME_ADI, device=CIHAZ)
    dz = Dizin(gm)
    ILG = dz.ilgili(S)
    yerel = Yerel()

    baslik("5. Karma arama ve yeniden sıralama (100 soru)")
    qv = dz.sorgu_vektorleri([q["soru"] for q in S])
    SIRA = {"yogun": [dz.yogun(v) for v in qv]}
    SIRA["karma"] = [r25.rrf([dz.seyrek(q["soru"]), y]) for q, y in zip(S, SIRA["yogun"])]
    torch.cuda.synchronize()
    t0 = time.time()
    puan = yerel.evet_puani([(q["soru"], dz.metinler[i]) for q, r in zip(S, SIRA["karma"]) for i in r[:M_ADAY]])
    torch.cuda.synchronize()
    t_cift = (time.time() - t0) / len(puan)
    SIRA["ys"] = []
    for j, r in enumerate(SIRA["karma"]):
        p = puan[j * M_ADAY:(j + 1) * M_ADAY]
        SIRA["ys"].append([i for _, i in sorted(zip(p, r[:M_ADAY]), key=lambda x: -x[0])] + r[M_ADAY:])
    print(f"{len(puan)} (soru, parça) çifti; çift başına {1000 * t_cift:.1f} ms -> sorgu başına {1000 * M_ADAY * t_cift:.0f} ms")
    ad = {"yogun": "yalnız yoğun (e5)", "karma": "karma (BM25 kök + e5, RRF)", "ys": "karma + yeniden sıralama"}
    metrik_tablosu(S, {ad[k]: v for k, v in SIRA.items()}, ILG, list(ad.values()))

    baslik("6. Üretim ve kaynak gösterme (her kip için 100 soru, ilk 5 parça)")
    SONUC = {}
    print(f"{'':<30} " + " ".join(f"{TUR_AD[t]:>12}" for t in TURLER) + "       genel")
    for k in ("yogun", "karma", "ys"):
        t0 = time.time()
        idler = [r[:K_BAGLAM] for r in SIRA[k]]
        cevap = yerel.uret([rag_mesaji(dz, q["soru"], i) for q, i in zip(S, idler)])
        torch.cuda.synchronize()
        sure = time.time() - t0
        dogru = [dogru_mu(q, c) for q, c in zip(S, cevap)]
        SONUC[k] = {"idler": idler, "cevap": cevap, "sira20": [r[:20] for r in SIRA[k]], "uretim_s": sure}
        print(f"{k}: 100 üretim, {sure:.1f} s ({10 * sure:.0f} ms/soru, batch 8)")
        print(tur_satiri(SISTEM_AD[k], tur_dogruluk(S, dogru)))
    for k in ("yogun", "karma", "ys"):
        r = SONUC[k]
        d = [dogru_mu(q, c) for q, c in zip(S, r["cevap"])]
        kaynakli = [j for j, q in enumerate(S) if d[j] and q["tur"] != "yok"]
        dogru_kaynak = sum(kaynak_kontrol(r["idler"][j], r["cevap"][j], kume_birlesim(ILG, S[j])) for j in kaynakli)
        atif_var = sum(bool(re.search(r"\[\d+\]", r["cevap"][j])) for j in kaynakli)
        print(f"kaynak gösterme ({SISTEM_AD[k]}): doğru {len(kaynakli)} cevaptan [n] içeren {atif_var}, "
              f"[n] altın parçayı gösteren {dogru_kaynak}")

    baslik("7. Yerel sunum: gecikme (batch 1, uçtan uca) ve eşzamanlılık")
    rng = np.random.default_rng(27)
    ornek = [int(x) for x in rng.choice(len(S), 10, replace=False)]
    gecikme = {k: [] for k in ("yogun", "karma", "ys")}
    for j in ornek:
        q = S[j]
        for k in gecikme:
            torch.cuda.synchronize()
            t0 = time.time()
            qvj = dz.sorgu_vektorleri([q["soru"]])[0]
            y = dz.yogun(qvj)
            r = y if k == "yogun" else r25.rrf([dz.seyrek(q["soru"]), y])
            if k == "ys":
                r = yeniden_sirala(dz, yerel, q["soru"], r)
            t1 = time.time()
            yerel.uret([rag_mesaji(dz, q["soru"], r[:K_BAGLAM])], batch=1)
            torch.cuda.synchronize()
            gecikme[k].append((t1 - t0, time.time() - t1))
    for k, v in gecikme.items():
        top = [a + b for a, b in v]
        print(f"{SISTEM_AD[k]:<30} geri getirme {1000 * np.median([a for a, _ in v]):6.0f} ms (medyan), "
              f"üretim {1000 * np.median([b for _, b in v]):6.0f} ms (medyan), toplam medyan {1000 * np.median(top):6.0f} ms, "
              f"en büyük {1000 * max(top):6.0f} ms")
        SONUC[k]["gecikme_ms"] = [1000 * x for x in top]
    print(f"batch 8 ile amortize üretim: {10 * SONUC['karma']['uretim_s']:.0f} ms/soru; batch 1 üretim medyanı "
          f"{1000 * np.median([b for _, b in gecikme['karma']]):.0f} ms/soru")
    SONUC["ornek"] = ornek
    (VERI / "0027_rag.json").write_text(json.dumps(SONUC, ensure_ascii=False), encoding="utf-8")
    print(f"toplam süre {time.time() - t_bas:.1f} s; tepe GPU belleği {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB")


# ================================================================ ajan.py: ReAct + ara + hesapla
def ajan_kur(dz, yerel):
    """Ders 0026'nın MCP sunucusu ve ReAct döngüsü; 'ara' aracı karma aramadır (BM25 kök + e5, RRF, ilk 3)."""
    gozlem_id = {}

    def ara(girdi, k=3):
        ids = dz.karma(girdi, dz.sorgu_vektorleri([girdi])[0], 100)[:k]
        metin = "\n".join(f"[{n}] ({dz.parcalar[i]['ders']} — {dz.parcalar[i]['bolum']}): {dz.parcalar[i]['metin']}"
                          for n, i in enumerate(ids, 1)) if ids else "Sonuç yok."
        gozlem_id[metin] = ids
        return metin

    def hesapla(girdi):
        return r26.sayi_yaz(r26.guvenli_hesapla(girdi))

    sema = {"type": "object", "properties": {"girdi": {"type": "string"}}, "required": ["girdi"]}
    araclar = {"ara": {"aciklama": "Ders notlarında karma arama yapar; en ilgili 3 parçayı döndürür.", "sema": sema,
                       "islev": ara, "ek": {"readOnlyHint": True}},
               "hesapla": {"aciklama": "Aritmetik ifadeyi hesaplar.", "sema": sema, "islev": hesapla,
                           "ek": {"readOnlyHint": True}}}
    ist = r26.MCPIstemci(r26.MCPSunucu(araclar, {"ders://0027/ozet": "RAG ve ajan projesi"},
                                       {"soru_sor": "Ders notlarına göre cevapla: {soru}"}))
    ist.baslat()
    return r26.Ajan(yerel.tok, yerel.model, r26.IstemciAraclari(ist)), ist, gozlem_id


def ajan_gorevi(q):
    return (q["id"], q["tur"], q["soru"], None, None)


def ajan_komutu():
    t_bas = time.time()
    torch.manual_seed(0)
    print(f"torch {torch.__version__}, transformers {transformers.__version__}, numpy {np.__version__}")
    print("=== ajan.py ===")
    S = json.loads((VERI / "0027_sorular.json").read_text(encoding="utf-8"))
    gm = SentenceTransformer(r25.GOMME_ADI, device=CIHAZ)
    dz = Dizin(gm)
    ILG = dz.ilgili(S)
    yerel = Yerel()
    ajan, ist, gozlem_id = ajan_kur(dz, yerel)
    araclar = [t["name"] for t in ist.araclar()]
    print(f"MCP tools/list: {araclar}")

    baslik("8. ReAct ajanı: 100 görev (10'luk gruplar, açgözlü kod çözme, en çok 6 adım)")
    t0 = time.time()
    iz = []
    for i in range(0, len(S), GRUP):
        iz += ajan.calistir([ajan_gorevi(q) for q in S[i:i + GRUP]], "react", max_adim=6)
    torch.cuda.synchronize()
    sure = time.time() - t0
    for z in iz:
        for a in z["adimlar"]:
            a["idler"] = gozlem_id.get(a["gozlem"], []) if a["arac"] == "ara" else []
    dogru = [dogru_mu(q, z["cevap"]) for q, z in zip(S, iz)]
    adim = [len(z["adimlar"]) for z in iz]
    print(f"100 görev, {sure:.1f} s ({10 * sure:.0f} ms/görev, grup {GRUP})")
    print(tur_satiri(SISTEM_AD["ajan"], tur_dogruluk(S, dogru)))
    print(f"ortalama adım {np.mean(adim):.2f}; bitir ile biten {sum(z['bitti'] for z in iz)}/100; "
          f"hatalı gözlem alan adım {sum(a['hata'] for z in iz for a in z['adimlar'])}/{sum(adim)}; "
          f"adım sınırına (6) takılan {sum(not z['bitti'] for z in iz)}")
    arac = Counter(a["arac"] for z in iz for a in z["adimlar"])
    print(f"araç kullanımı: {dict(arac)}")
    gorulen = [set().union(*[set(a["idler"]) for a in z["adimlar"]]) if z["adimlar"] else set() for z in iz]
    kapsam = [float(np.mean([bool(ILG[o] & g) for o in q["olgular"]])) for q, g in zip(S, gorulen) if q["olgular"]]
    print(f"ajan, ara gözleminde altın parça (kaynak recall, ilk 3 parça/çağrı, bütün adımlar): {np.mean(kapsam):.3f}")
    ist_say = ist.iletiler
    print(f"MCP ileti sayısı (istek + yanıt): {ist_say}; ortalama görev başına {ist_say / 100:.1f}")

    baslik("9. Ajan gecikmesi (batch 1, uçtan uca)")
    rag = json.loads((VERI / "0027_rag.json").read_text(encoding="utf-8"))
    sure1 = []
    for j in rag["ornek"]:
        torch.cuda.synchronize()
        t0 = time.time()
        ajan.calistir([ajan_gorevi(S[j])], "react", max_adim=6)
        torch.cuda.synchronize()
        sure1.append(1000 * (time.time() - t0))
    print(f"{SISTEM_AD['ajan']:<30} toplam medyan {np.median(sure1):6.0f} ms, en büyük {max(sure1):6.0f} ms (10 görev)")
    kayit = [{"id": q["id"], "cevap": z["cevap"], "bitti": z["bitti"],
              "adimlar": [{k: a[k] for k in ("dusunce", "arac", "girdi", "gozlem", "ctx", "hata", "idler")}
                          for a in z["adimlar"]]} for q, z in zip(S, iz)]
    (VERI / "0027_ajan.json").write_text(json.dumps({"iz": kayit, "gecikme_ms": sure1, "uretim_s": sure},
                                                    ensure_ascii=False), encoding="utf-8")
    print(f"toplam süre {time.time() - t_bas:.1f} s; tepe GPU belleği {torch.cuda.max_memory_allocated() / 2 ** 30:.2f} GiB")


# ================================================================ degerlendir.py: istatistik, hata türleri, yargıç
def se_clt(s):
    """Ders 0023, Denklem (1): SE = sqrt(Var(s) / n), Var 1/(n-1) ile."""
    s = np.asarray(s, float)
    return float(math.sqrt(s.var(ddof=1) / len(s)))


def se_kume(s, kume):
    """Denklem (4): SE_küme^2 = SE_CLT^2 + (1/n^2) sum_c sum_i sum_{j != i} (s_ic - sbar)(s_jc - sbar)."""
    s, kume = np.asarray(s, float), np.asarray(kume)
    d, n = s - s.mean(), len(s)
    caprazlar = sum(d[kume == c].sum() ** 2 - (d[kume == c] ** 2).sum() for c in np.unique(kume))
    return float(math.sqrt(se_clt(s) ** 2 + caprazlar / n ** 2))


def se_esli(a, b):
    """Denklem (7): fark üzerinde SE."""
    return se_clt(np.asarray(a, float) - np.asarray(b, float))


def se_esli_kume(a, b, kume):
    """Denklem (8): SE = (1/n) sqrt(sum_c (sum_i (d_ic - dbar))^2)."""
    d, kume = np.asarray(a, float) - np.asarray(b, float), np.asarray(kume)
    d = d - d.mean()
    return float(math.sqrt(sum(d[kume == c].sum() ** 2 for c in np.unique(kume))) / len(d))


def wilson(k, n, z=1.96):
    p = k / n
    mer = (p + z * z / (2 * n)) / (1 + z * z / n)
    yari = z / (1 + z * z / n) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return mer - yari, mer + yari


def mcnemar(a, b):
    """Tam iki yönlü McNemar: uyuşmayan çiftlerde binom(0,5) ile."""
    x = int(sum(bool(p) and not q for p, q in zip(a, b)))
    y = int(sum(bool(q) and not p for p, q in zip(a, b)))
    n = x + y
    if n == 0:
        return x, y, 1.0
    return x, y, min(1.0, 2 * sum(math.comb(n, k) for k in range(min(x, y) + 1)) / 2 ** n)


def sayi_havuzu(metin):
    return sayilar_kesir(metin.replace("{,}", ","))


def dayanakli(cevap, havuz):
    """Cevaptaki her sayı havuzda (bağlam, soru, araç sonuçları) var mı?"""
    return all(any(yakin(x, v, 1e-3) for v in havuz) for x in sayilar(temiz(cevap)))


def etiketle(q, dz, ILG, cevap, idler, iz=None):
    """Yanlış cevap için bir hata sınıfı (sırayla): uydurma (yanıtsız), araç, geri getirme, uydurma, akıl yürütme, okuma."""
    adimlar = iz["adimlar"] if iz else []
    if iz is not None and cevap is None:
        return "araç hatası"                              # adım sınırında bitmedi
    if q["tur"] == "yok":
        return "uydurma"
    if iz is not None and any(a["hata"] for a in adimlar):
        return "araç hatası"
    if not all(ILG[o] & set(idler) for o in q["olgular"]):
        return "geri getirme hatası"
    havuz = sayi_havuzu(q["soru"]) + sayi_havuzu(" ".join(dz.parcalar[i]["metin"] for i in idler))
    hesaplar = [a for a in adimlar if a["arac"] == "hesapla"]
    for a in hesaplar:
        havuz += sayilar_kesir(a["girdi"]) + sayilar_kesir(a["gozlem"])
    if (q["tur"] != "hesap" or iz is not None) and not dayanakli(cevap, havuz):
        return "uydurma"                                   # cevaptaki sayı ne bağlamda, ne soruda, ne araç sonucunda
    if q["tur"] == "hesap":
        o = q["olgular"][0]
        okundu = any(olgu_dogru(a["girdi"], o) for a in hesaplar) if iz else olgu_dogru(cevap, o)
        sayi_yok = OLGU[o][1] is None
        return "akıl yürütme hatası" if (okundu or sayi_yok or not hesaplar and iz) else "yanlış okuma"
    return "yanlış okuma"


SINIFLAR = ["geri getirme hatası", "yanlış okuma", "akıl yürütme hatası", "araç hatası", "uydurma"]

# 20 örneğin elle (insan) etiketi: 1 = cevap altın yanıtla uyumlu, 0 = değil. Anahtar: sistem:soru kimliği.
INSAN = {"ys:T12": 1, "ys:T27": 1, "ys:T03": 1, "ys:T20": 1, "ys:Y06": 1,
         "ys:C08": 0, "ys:H22": 0, "ys:T19": 0, "ys:Y15": 0, "ys:Y01": 0,
         "ajan:T11": 1, "ajan:T24": 1, "ajan:T10": 1, "ajan:H17": 1, "ajan:Y11": 1,
         "ajan:H15": 0, "ajan:C01": 0, "ajan:T17": 0, "ajan:Y04": 0, "ajan:Y02": 0}


def yargic_ornegi(S, D):
    """20 örnek: iki sistemden (karma + yeniden sıralama, ajan) 10'ar cevap. Her sistemde puanlayıcının
    doğru dediği 5 (4 cevaplı + 1 yanıtsız) ve yanlış dediği 5 (3 cevaplı + 2 yanıtsız) cevap; tohum 27."""
    rng = np.random.default_rng(27)
    sec = []
    for sis in ("ys", "ajan"):
        for dogru, n_cevapli, n_yok in ((1, 4, 1), (0, 3, 2)):
            for yok, n in ((False, n_cevapli), (True, n_yok)):
                aday = [j for j, q in enumerate(S) if D[sis][j] == dogru and (q["tur"] == "yok") == yok]
                sec += [(sis, int(j)) for j in rng.choice(aday, n, replace=False)]
    return sec


def referans_metni(q):
    return "Bilmiyorum (cevap ders notlarında yok)" if q["tur"] == "yok" else q["altin"]


def kappa(a, b):
    a, b = np.asarray(a, int), np.asarray(b, int)
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def elle_ornek(S):
    baslik("0. Elle örnek: aralık, eşli fark, küme, kappa, recall, pencere özeti, hata etiketi")
    # 1) tek sistem: n = 100, k = 58
    n, k = 100, 58
    p = k / n
    se_b, se_c = math.sqrt(p * (1 - p) / n), se_clt([1] * k + [0] * (n - k))
    lo, hi = wilson(k, n)
    print(f"n = {n}, k = {k}: p = {p:.2f}; SE Bernoulli = {se_b:.5f}; SE CLT (1/(n-1)) = {se_c:.5f}; "
          f"CI = [{p - 1.96 * se_c:.4f}, {p + 1.96 * se_c:.4f}]; Wilson = [{lo:.4f}, {hi:.4f}]")
    kontrol("SE CLT = SE Bernoulli * sqrt(n/(n-1))", abs(se_c - se_b * math.sqrt(n / (n - 1))) < 1e-12)
    lo15, hi15 = wilson(14, 15)
    print(f"n = 15, k = 14: p = 0.9333; normal yaklaşım üst sınırı = {14 / 15 + 1.96 * math.sqrt(14 / 15 / 15 / 15):.4f} (> 1); "
          f"Wilson = [{lo15:.4f}, {hi15:.4f}]")
    # 2) eşli fark: 10 soru
    A = [1, 1, 0, 1, 0, 0, 1, 1, 0, 1]
    B = [1, 0, 0, 1, 0, 1, 0, 1, 0, 0]
    d = np.array(A) - np.array(B)
    sa, sb = se_clt(A), se_clt(B)
    r = float(np.corrcoef(A, B)[0, 1])
    print(f"A = {sum(A) / 10:.1f}, B = {sum(B) / 10:.1f}; d toplamı {d.sum()}, dbar = {d.mean():.2f}; "
          f"sum (d - dbar)^2 = {((d - d.mean()) ** 2).sum():.2f}; SE_eşli = {se_esli(A, B):.4f}; "
          f"SE_A = SE_B = {sa:.5f}; SE eşsiz = {math.sqrt(sa ** 2 + sb ** 2):.4f}; r = {r:.2f}; z = {d.mean() / se_esli(A, B):.2f}")
    kontrol("eşli SE = 0,2 ve r = 0,25", abs(se_esli(A, B) - 0.2) < 1e-12 and abs(r - 0.25) < 1e-12)
    x, y, pm = mcnemar(A, B)
    print(f"McNemar: yalnız A doğru {x}, yalnız B doğru {y}; p = 2 (1 + 4)/16 = {pm:.4f}")
    kontrol("McNemar p = 0,625", abs(pm - 0.625) < 1e-12)
    # 3) küme: 6 soru, 3 küme
    s6, c6 = [1, 1, 0, 0, 1, 0], [1, 1, 2, 2, 3, 3]
    print(f"küme: SE_CLT^2 = {se_clt(s6) ** 2:.6f}; çapraz terim/n^2 = {(se_kume(s6, c6) ** 2 - se_clt(s6) ** 2):.6f}; "
          f"SE_küme = {se_kume(s6, c6):.5f}; SE_CLT = {se_clt(s6):.5f}")
    kontrol("SE_küme^2 = 0,05 + 0,5/36", abs(se_kume(s6, c6) ** 2 - (0.05 + 0.5 / 36)) < 1e-12)
    # 4) kappa
    a = [1] * 9 + [1] * 3 + [0] * 2 + [0] * 6
    b = [1] * 9 + [0] * 3 + [1] * 2 + [0] * 6
    print(f"kappa: p_o = {np.mean(np.array(a) == np.array(b)):.2f}, p_e = {np.mean(a) * np.mean(b) + (1 - np.mean(a)) * (1 - np.mean(b)):.2f}, "
          f"kappa = {kappa(a, b):.4f}")
    kontrol("kappa = 0,24/0,49", abs(kappa(a, b) - 0.24 / 0.49) < 1e-12)
    # 5) kaynak recall
    sira = list(range(101, 111))
    m = metrikler(sira, [{102, 109}, {107}])
    print(f"sıra: altın A 2. ve 9., altın B 7.: recall@5 = {m['recall@5']:.2f}, tümü@5 = {m['tumu@5']:.0f}, "
          f"recall@10 = {m['recall@10']:.2f}, tümü@10 = {m['tumu@10']:.0f}, rr = {m['rr']:.2f}")
    kontrol("recall@5 = 0,5; tümü@5 = 0; tümü@10 = 1; rr = 0,5",
            m["recall@5"] == 0.5 and m["tumu@5"] == 0 and m["tumu@10"] == 1 and m["rr"] == 0.5)
    n_pencere = 1051166 + 7486893                        # indeks.py çıktısı: derlem + kaynak pencereleri
    print(f"64 bit özet çakışma üst sınırı: n = {n_pencere}, C(n,2)/2^64 = {n_pencere * (n_pencere - 1) / 2 / 2 ** 64:.2e} (n^2/2^65 = {n_pencere ** 2 / 2 ** 65:.2e})")
    kontrol("çakışma üst sınırı < 1e-5", n_pencere ** 2 / 2 ** 65 < 1e-5)
    # 6) 3 kelimelik pencere özeti
    dk, kk = "BM25 ve yoğun arama birlikte kullanılır", "Yoğun arama birlikte iyi sonuç verir"
    hd, hk = pencere_ozetleri(kimlikler(dk), 3), pencere_ozetleri(kimlikler(kk), 3)
    ortak = np.intersect1d(hd, hk)
    kume_d = {tuple(jetonla(dk)[i:i + 3]) for i in range(4)}
    kume_k = {tuple(jetonla(kk)[i:i + 3]) for i in range(4)}
    print(f"pencere (3 kelime): derlem {len(hd)}, kaynak {len(hk)}, ortak {len(ortak)} -> derlemin %{100 * len(ortak) / len(hd):.0f}'i; "
          f"ortak: {sorted(kume_d & kume_k)}")
    kontrol("özet kesişimi = demet kesişimi", len(ortak) == len(kume_d & kume_k) == 1)
    # 7) hata etiketleyici: sahte iz ve bağlam
    dz = SimpleNamespace(parcalar=[{"metin": "ImageNet eğitim kümesinde yaklaşık 1,28 milyon görüntü vardır."},
                                   {"metin": "Bir homografi matrisinin 8 serbestlik derecesi vardır; en az 4 nokta çifti gerekir."}])
    Q = {q["id"]: q for q in S}
    ILG = {12: {0}, 8: {1}}
    h1, t9, y1 = Q["H01"], Q["T09"], Q["Y01"]
    adim = lambda arac, girdi, goz, hata=False: {"arac": arac, "girdi": girdi, "gozlem": goz, "hata": hata}
    vakalar = [
        ("RAG, kanıt bağlamda yok", h1, "128000", [1], None, "geri getirme hatası"),
        ("RAG, kanıt var, 1,28 okunmuş, sonuç yanlış", h1, "1,28 × 10 = 12,8", [0], None, "akıl yürütme hatası"),
        ("RAG, 4 yerine 8 aranırken 4 yazıldı", t9, "4", [1], None, "yanlış okuma"),
        ("RAG, bağlamda olmayan sayı", t9, "9", [1], None, "uydurma"),
        ("RAG, yanıtsız soruya sayı", y1, "10", [0], None, "uydurma"),
        ("ajan, hesapla[1.28 * 10] -> 12.8", h1, "12.8", [0],
         {"adimlar": [adim("ara", "imagenet", "..."), adim("hesapla", "1.28 * 10", "12.8")]}, "akıl yürütme hatası"),
        ("ajan, hesapla[7 * 3] (olgu okunmadı)", h1, "21", [0],
         {"adimlar": [adim("ara", "imagenet", "..."), adim("hesapla", "7 * 3", "21")]}, "yanlış okuma"),
        ("ajan, bilinmeyen araç", h1, "128000", [0],
         {"adimlar": [adim("web", "x", "HATA: bilinmeyen araç 'web'.", True)]}, "araç hatası"),
        ("ajan, adım sınırında bitmedi", h1, None, [0], {"adimlar": [adim("ara", "x", "...")]}, "araç hatası"),
    ]
    dogru_say = 0
    for ad, q, cevap, idler, iz, beklenen in vakalar:
        e = etiketle(q, dz, ILG, cevap, idler, iz)
        dogru_say += e == beklenen
        print(f"  beklenen: {beklenen:<22} bulunan: {e:<22} ({ad})")
    kontrol("etiketleyici sahte vakalarda", dogru_say == len(vakalar), f"{dogru_say}/{len(vakalar)}")


def degerlendir_komutu():
    t_bas = time.time()
    torch.manual_seed(0)
    print(f"torch {torch.__version__}, transformers {transformers.__version__}, numpy {np.__version__}")
    print("=== degerlendir.py ===")
    S = json.loads((VERI / "0027_sorular.json").read_text(encoding="utf-8"))
    elle_ornek(S)
    rag = json.loads((VERI / "0027_rag.json").read_text(encoding="utf-8"))
    aj = json.loads((VERI / "0027_ajan.json").read_text(encoding="utf-8"))
    dz = Dizin()                                           # gömme gerekmez: yalnız parçalar
    ILG = dz.ilgili(S)
    CEVAP = {k: rag[k]["cevap"] for k in ("yogun", "karma", "ys")}
    CEVAP["ajan"] = [z["cevap"] for z in aj["iz"]]
    IDLER = {k: rag[k]["idler"] for k in ("yogun", "karma", "ys")}
    IDLER["ajan"] = [sorted(set().union(*[set(a["idler"]) for a in z["adimlar"]])) if z["adimlar"] else []
                     for z in aj["iz"]]
    D = {k: np.array([dogru_mu(q, c) for q, c in zip(S, CEVAP[k])], float) for k in SISTEMLER}
    kume = np.array([q["olgular"][0] if q["olgular"] else 100 + j for j, q in enumerate(S)])

    baslik("10. Doğruluk ve güven aralığı (100 soru)")
    print(f"{'sistem':<30} {'doğru':>6} {'doğruluk':>9} {'SE':>7} {'%95 CLT':>15} {'SE_küme':>8} {'%95 küme':>15}")
    for k in SISTEMLER:
        p, se, sek = D[k].mean(), se_clt(D[k]), se_kume(D[k], kume)
        print(f"{SISTEM_AD[k]:<30} {int(D[k].sum()):>3}/100 {p:>9.3f} {se:>7.4f} "
              f"[{p - 1.96 * se:.3f}, {p + 1.96 * se:.3f}] {sek:>8.4f} [{p - 1.96 * sek:.3f}, {p + 1.96 * sek:.3f}]")
    print(f"küme sayısı (aynı olgudan türeyen sorular bir küme): {len(np.unique(kume))}")
    print("\ntür kırılımı (doğru/toplam, Wilson %95 aralığı):")
    print(f"{'sistem':<30} " + " ".join(f"{TUR_AD[t]:>22}" for t in TURLER))
    for k in SISTEMLER:
        hucre = []
        for t in TURLER:
            ix = [j for j, q in enumerate(S) if q["tur"] == t]
            kk = int(D[k][ix].sum())
            lo, hi = wilson(kk, len(ix))
            hucre.append(f"{kk:>2}/{len(ix):<2} [{lo:.2f}, {hi:.2f}]")
        print(f"{SISTEM_AD[k]:<30} " + " ".join(f"{h:>22}" for h in hucre))

    baslik("11. Eşli karşılaştırma (Denklem 5-8)")
    print(f"{'karşılaştırma':<44} {'fark':>7} {'SE_eşli':>8} {'SE_eşli,küme':>13} {'%95 (küme)':>17} {'McNemar p':>10}")
    for a, b in (("karma", "yogun"), ("ys", "karma"), ("ajan", "ys"), ("ajan", "karma")):
        f = float((D[a] - D[b]).mean())
        se, sek = se_esli(D[a], D[b]), se_esli_kume(D[a], D[b], kume)
        x, y, p = mcnemar(D[a], D[b])
        print(f"{SISTEM_AD[a] + ' - ' + SISTEM_AD[b]:<44} {f:>+7.3f} {se:>8.4f} {sek:>13.4f} "
              f"[{f - 1.96 * sek:+.3f}, {f + 1.96 * sek:+.3f}] {p:>8.3f} ({x}/{y})")
    print(f"ilişki: karma + yeniden sıralama ile ajan doğruluk vektörlerinin Pearson r = "
          f"{np.corrcoef(D['ys'], D['ajan'])[0, 1]:.3f}")
    se_a, se_b = se_clt(D["ys"]), se_clt(D["ajan"])
    r = np.corrcoef(D["ys"], D["ajan"])[0, 1]
    kontrol("Denklem (7) = sqrt(SE_A^2 + SE_B^2 - 2 SE_A SE_B r)", abs(se_esli(D["ys"], D["ajan"]) -
            math.sqrt(se_a ** 2 + se_b ** 2 - 2 * se_a * se_b * r)) < 1e-12)

    baslik("12. Ölçülen çıktılar: recall@k, adım, gecikme")
    cevapli = [j for j, q in enumerate(S) if q["tur"] != "yok"]
    for k in ("yogun", "karma", "ys"):
        m = [metrikler(rag[k]["sira20"][j], [ILG[o] for o in S[j]["olgular"]]) for j in cevapli]
        print(f"{SISTEM_AD[k]:<30} recall@1 {np.mean([x['recall@1'] for x in m]):.3f}  recall@5 "
              f"{np.mean([x['recall@5'] for x in m]):.3f}  recall@10 {np.mean([x['recall@10'] for x in m]):.3f}  "
              f"recall@20 {np.mean([x['recall@20'] for x in m]):.3f}")
    kapsam = float(np.mean([np.mean([bool(ILG[o] & set(IDLER['ajan'][j])) for o in S[j]['olgular']]) for j in cevapli]))
    print(f"{SISTEM_AD['ajan']:<30} ara gözleminde kaynak recall (bütün adımlar, çağrı başına 3 parça) {kapsam:.3f}")
    adim = [len(z["adimlar"]) for z in aj["iz"]]
    print(f"ajan adım sayısı: ortalama {np.mean(adim):.2f}; tür başına: " +
          ", ".join(f"{TUR_AD[t]} {np.mean([a for a, q in zip(adim, S) if q['tur'] == t]):.2f}" for t in TURLER))
    for k in ("yogun", "karma", "ys"):
        g = rag[k]["gecikme_ms"]
        print(f"gecikme {SISTEM_AD[k]:<30} medyan {np.median(g):6.0f} ms, en büyük {max(g):6.0f} ms (10 soru, batch 1)")
    print(f"gecikme {SISTEM_AD['ajan']:<30} medyan {np.median(aj['gecikme_ms']):6.0f} ms, "
          f"en büyük {max(aj['gecikme_ms']):6.0f} ms (10 görev, batch 1)")

    baslik("13. Hata sınıflandırması (yanlış cevaplar)")
    ETIKET = {k: [etiketle(q, dz, ILG, CEVAP[k][j], IDLER[k][j], aj["iz"][j] if k == "ajan" else None)
                  if not D[k][j] else "doğru" for j, q in enumerate(S)] for k in SISTEMLER}
    print(f"{'sistem':<30} {'doğru':>6} " + " ".join(f"{s:>20}" for s in SINIFLAR))
    for k in SISTEMLER:
        c = Counter(ETIKET[k])
        print(f"{SISTEM_AD[k]:<30} {c['doğru']:>6} " + " ".join(f"{c[s]:>20}" for s in SINIFLAR))
        kontrol(f"{k}: etiket toplamı 100", sum(c.values()) == 100)
    for k in ("ys", "ajan"):
        print(f"tür kırılımı, {SISTEM_AD[k]} (yanlışlar):")
        for t in TURLER:
            c = Counter(e for e, q in zip(ETIKET[k], S) if q["tur"] == t and e != "doğru")
            print(f"   {TUR_AD[t]:<18} " + ", ".join(f"{s} {c[s]}" for s in SINIFLAR if c[s]))
    for k in SISTEMLER:
        dj = [j for j, q in enumerate(S) if D[k][j] and q["tur"] != "yok"]
        kanitli = sum(all(ILG[o] & set(IDLER[k][j]) for o in S[j]["olgular"]) for j in dj)
        print(f"{SISTEM_AD[k]:<30} cevaplı sorularda doğru {len(dj)}; bunların {kanitli}'inde kanıt bağlamda/gözlemde var, "
              f"{len(dj) - kanitli}'inde yok (modelin kendi bilgisi ya da şans)")
    ornek_cevap = sum(str(z["cevap"]).strip() == "2,7" for z in aj["iz"])
    tekrar = sum(any((a["arac"], a["girdi"]) == (b["arac"], b["girdi"]) for a, b in zip(z["adimlar"], z["adimlar"][1:]))
                 for z in aj["iz"])
    print(f"ajan: cevabı istemdeki örnek cevap (2,7) olan görev {ornek_cevap}/100; art arda aynı eylemi tekrarlayan görev {tekrar}/100")
    print("doğruluk ayrıştırması (cevaplı 85 soru): K = bütün altın olgular bağlamda/gözlemde")
    for k in ("ys", "ajan"):
        cj = [j for j, q in enumerate(S) if q["tur"] != "yok"]
        K = [all(ILG[o] & set(IDLER[k][j]) for o in S[j]["olgular"]) for j in cj]
        dk = [int(D[k][j]) for j in cj]
        nk, dK = sum(K), sum(d for d, v in zip(dk, K) if v)
        dN = sum(d for d, v in zip(dk, K) if not v)
        pk, pdk, pdn = nk / len(cj), dK / nk, dN / (len(cj) - nk)
        print(f"   {SISTEM_AD[k]:<30} P(K) = {nk}/{len(cj)} = {pk:.3f}; P(D|K) = {dK}/{nk} = {pdk:.3f}; "
              f"P(D|yok K) = {dN}/{len(cj) - nk} = {pdn:.3f}; toplam = {pk * pdk + (1 - pk) * pdn:.3f} (doğrudan {np.mean(dk):.3f})")
        kontrol(f"{k}: P(K) P(D|K) + P(yok K) P(D|yok K) = doğruluk", abs(pk * pdk + (1 - pk) * pdn - np.mean(dk)) < 1e-12)

    baslik("14. Hata örnekleri")
    ornekler = [("ajan", [j for j, q in enumerate(S) if q["tur"] == "hesap" and ETIKET["ajan"][j] == "uydurma"]),
                ("ys", [j for j, q in enumerate(S) if q["tur"] == "yok" and ETIKET["ys"][j] == "uydurma"])]
    for k, j in [(k, js[0]) for k, js in ornekler if js]:
        q = S[j]
        print(f"{SISTEM_AD[k]}, {q['id']} ({TUR_AD[q['tur']]}): {q['soru']}\n   altın: {q['altin']}; etiket: {ETIKET[k][j]}")
        if k == "ajan":
            for n, a in enumerate(aj["iz"][j]["adimlar"], 1):
                print(f"   adım {n}: Düşünce: {a['dusunce'][:90]} | Eylem: {a['arac']}[{(a['girdi'] or '')[:70]}] | Gözlem: {(a['gozlem'] or '')[:60]!r}")
            print(f"   cevap: {aj['iz'][j]['cevap']!r}")
        else:
            print(f"   cevap: {CEVAP[k][j]!r}")

    baslik("15. Yerel sunum belleği: KV önbelleği")
    cfg = transformers.AutoConfig.from_pretrained(r25.URETICI_ADI)
    kv = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * (cfg.hidden_size // cfg.num_attention_heads) * 2
    tok = AutoTokenizer.from_pretrained(r25.URETICI_ADI)
    uz = [len(tok(r25.tr_kucuk(dz.baglam(i) + q["soru"])).input_ids) + 60 for q, i in zip(S, rag["karma"]["idler"])]
    print(f"KV önbellek: 2 · {cfg.num_hidden_layers} katman · {cfg.num_key_value_heads} KV başlığı ({cfg.num_attention_heads} sorgu başlığı) · "
          f"{cfg.hidden_size // cfg.num_attention_heads} boyut · 2 bayt = {kv} bayt/jeton")
    print(f"RAG istemi (5 parça + soru + sistem) ortalama {np.mean(uz):.0f}, en uzun {max(uz)} jeton -> istem başına "
          f"{kv * np.mean(uz) / 2 ** 20:.1f} MiB; batch 8, en uzun istem {8 * kv * max(uz) / 2 ** 20:.0f} MiB")
    ctx = [a["ctx"] for z in aj["iz"] for a in z["adimlar"]]
    print(f"ajan adım istemi: ortalama {np.mean(ctx):.0f}, en uzun {max(ctx)} jeton -> en uzun istemde {kv * max(ctx) / 2 ** 20:.1f} MiB; "
          f"10 görevlik grup, en uzun istem {GRUP * kv * max(ctx) / 2 ** 20:.0f} MiB")
    print(f"model ağırlıkları bfloat16: {1.54e9 * 2 / 2 ** 30:.2f} GiB (1,54 milyar parametre, Ders 0025 çıktısı)")

    baslik("16. LLM yargıcı ve insan etiketi (20 örnek)")
    sec = yargic_ornegi(S, D)
    if len(INSAN) != 20:
        for n, (sis, j) in enumerate(sec, 1):
            print(f"[{n:>2}] {sis}:{S[j]['id']} {S[j]['soru'][:100]}\n     altın: {S[j]['altin']}\n     cevap: {str(CEVAP[sis][j])[:160]!r}")
        print("insan etiketi eksik: INSAN sözlüğünü doldur")
        return
    yerel = Yerel()
    mes = [[{"role": "system", "content": "Bir cevabın referans cevapla uyumlu olup olmadığına karar ver. Yalnız Evet ya da Hayır yaz."},
            {"role": "user", "content": f"Soru: {S[j]['soru']}\nReferans cevap: {referans_metni(S[j])}\n"
                                        f"Model cevabı: {CEVAP[sis][j]}\nModel cevabı referansla aynı bilgiyi veriyor mu?"}]
           for sis, j in sec]
    girdi = yerel.tok(yerel.sablon(mes), return_tensors="pt", padding=True).to(CIHAZ)
    with torch.no_grad():
        lg = yerel.model(**girdi, logits_to_keep=1).logits[:, -1].float()
    fark = (lg[:, yerel.evet] - lg[:, yerel.hayir]).tolist()
    yarg = [int(f > 0) for f in fark]
    ins = [INSAN[f"{sis}:{S[j]['id']}"] for sis, j in sec]
    kural = [int(D[sis][j]) for sis, j in sec]
    for ad, tahmin in (("LLM yargıcı (Qwen2.5-1.5B, Evet-Hayır logit farkı > 0)", yarg), ("dize eşleştirme puanlayıcısı", kural)):
        tp = sum(a and b for a, b in zip(tahmin, ins))
        print(f"{ad}: uyum {sum(a == b for a, b in zip(tahmin, ins))}/20, Cohen kappa {kappa(tahmin, ins):.3f}; "
              f"tahmin 1 / insan 1: {tp}, tahmin 1 / insan 0: {sum(a and not b for a, b in zip(tahmin, ins))}, "
              f"tahmin 0 / insan 1: {sum(b and not a for a, b in zip(tahmin, ins))}, tahmin 0 / insan 0: "
              f"{sum(not a and not b for a, b in zip(tahmin, ins))}")
    for ad, tahmin in (("yargıç", yarg), ("dize eşleştirme", kural)):
        loo = [kappa(tahmin[:i] + tahmin[i + 1:], ins[:i] + ins[i + 1:]) for i in range(20)]
        print(f"{ad}: bir örnek çıkarınca kappa {min(loo):.3f} ile {max(loo):.3f} arasında")
    print(f"insan etiketinde doğru oranı {np.mean(ins):.2f}; yargıç doğru oranı {np.mean(yarg):.2f}; "
          f"yargıcın medyan logit farkı {np.median(fark):+.2f}")
    for n, ((sis, j), a, b, c) in enumerate(zip(sec, yarg, ins, kural), 1):
        if len({a, b, c}) > 1:
            print(f"   anlaşmazlık [{n:>2}] {sis}:{S[j]['id']} yargıç {a}, insan {b}, dize {c}: {str(CEVAP[sis][j])[:90]!r}")

    # şekil: tür kırılımı ve hata sınıfları
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
    gen = 0.2
    for n, k in enumerate(SISTEMLER):
        oran, yer = [], []
        for t in TURLER:
            ix = [j for j, q in enumerate(S) if q["tur"] == t]
            kk = int(D[k][ix].sum())
            lo, hi = wilson(kk, len(ix))
            oran.append(kk / len(ix))
            yer.append([kk / len(ix) - lo, hi - kk / len(ix)])
        ax[0].bar(np.arange(4) + (n - 1.5) * gen, oran, gen, yerr=np.array(yer).T, capsize=2, label=SISTEM_AD[k])
    ax[0].set_xticks(range(4))
    ax[0].set_xticklabels([TUR_AD[t] for t in TURLER], fontsize=8)
    ax[0].set_ylabel("doğruluk (çubuk: Wilson %95)")
    ax[0].set_ylim(0, 1.05)
    ax[0].legend(fontsize=7)
    alt = np.zeros(len(SISTEMLER))
    for s in SINIFLAR:
        v = np.array([Counter(ETIKET[k])[s] for k in SISTEMLER])
        ax[1].bar(range(4), v, bottom=alt, label=s)
        alt += v
    ax[1].set_xticks(range(4))
    ax[1].set_xticklabels(["yoğun", "karma", "karma+ys", "ajan"], fontsize=8)
    ax[1].set_ylabel("yanlış cevap sayısı")
    ax[1].set_ylim(0, 125)
    ax[1].legend(fontsize=7, ncol=2, loc="upper left")
    fig.tight_layout()
    fig.savefig(CIKTI / "0027_sonuc.png", dpi=150)
    plt.close(fig)
    print(f"şekil: kod/cikti/0027_sonuc.png; toplam süre {time.time() - t_bas:.1f} s; "
          f"doğrulama {r26.SAYAC['gecti']}/{r26.SAYAC['toplam']}")


if __name__ == "__main__":
    komut = sys.argv[1] if len(sys.argv) > 1 else ""
    {"indeks": indeks_komutu, "rag": rag_komutu, "ajan": ajan_komutu,
     "degerlendir": degerlendir_komutu}.get(komut, lambda: print(__doc__))()
