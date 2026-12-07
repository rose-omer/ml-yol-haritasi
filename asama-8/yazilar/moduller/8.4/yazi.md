# Derin Öğrenme 8.4 — Toplu çıkarım ve model sunumu: dinamik batch, kuyruk modeli ve Triton

Derin Öğrenme Türkçe · Aşama 8 · Ders 8.4 · Okuma süresi: yaklaşık 168 dk

**Bu dersin sonunda:**

- Batch başına maliyet modelini t(B) = t₀ + cB olarak ölçülen bir YOLO11n eğrisine uydurur, verimin doyma noktasını hesaplar, M/M/1 kuyruğunda W = 1/(μ−λ) sonucunu türetir, dinamik batch planlayıcısını sıfırdan yazıp gerçek GPU ölçümüyle sınarsın.
- Triton model deposunu ve config.pbtxt alanlarını yazar, eşzamanlılık, batch boyutu ve verim ilişkisini Little yasasıyla türetir, örnek grubunun etkisini açıklar, topluluk ile BLS'i ayırt eder, Prometheus sayaçlarından kuyruk ve hesap süresini okursun.
- Dinamik batch açık ve kapalı, üç max\_queue\_delay değeri ve 1 ile 2 örnek için sekiz yapılandırmayı ölçer, kuyruk oranını türetir ve p95 ≤ 50 ms bütçesinde yapılandırmayı gerekçeyle seçersin.
- Her konunun kodunu çalıştırır, ölçtüğün değeri kuramsal hesapla karşılaştırırsın.

## Bu derste

- Konu 1: Toplu çıkarım ve dinamik batch
- Konu 2: Triton Inference Server ile model sunumu
- Konu 3: Proje: Triton'da dinamik batch ölçümü

## Konu 1: Toplu çıkarım ve dinamik batch

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0001).** Ağırlıkları bellekten bir kez okuyup *B* girdiye uygularsan aritmetik yoğunluk (FLOP/bayt) nasıl değişir?

**Soru 2 (Ders 0012).** ONNX modelinde batch boyutunu çalışma zamanında değiştirmek için ne yaparsın?

**Soru 3.** Soru 3 (matematik): 0 < *ρ* < 1 için `Σ_(n≥0) ρ^n` ve `Σ_(n≥0) nρ^n` nedir?

### Neden gerekli

Bir görüntüyü tek başına GPU'ya vermek GPU'nun çoğunu boşta bırakır. Çekirdek başlatma, ağırlık okuma ve küçük tensörler sabit bir bedel getirir. Aynı bedeli *B* isteğe bölüştürürsen istek başına süre düşer ve saniyedeki istek sayısı (verim) artar. Ama istekler aynı anda gelmez. İlk gelen istek diğerlerini beklerse gecikmesi uzar. Bir mühendislik ödünleşimi çıkar:

- **Verim** batch ile artar, bir tavana (1/*c*) yaklaşır.
- **Gecikme** = kuyrukta bekleme + batch'in dolmasını bekleme + hesap süresi. Her biri *B* ve yük ile büyür.
- **Kuyruk gecikmesi** kullanım oranı *ρ* → 1 iken sınırsız büyür. Bu, ortalama yükün kapasiteye yakın olduğu her sistemde geçerlidir.

Dinamik batch (Triton'daki adıyla *dynamic batcher*) bu ödünleşimi iki sayıyla yönetir: en büyük batch boyutu ve en eski isteğin bekleyebileceği süre. Bu ders (a) hesap süresini ölçüp modelleyecek, (b) kuyruk kuramından gecikmenin neden patladığını türetecek, (c) planlayıcıyı sıfırdan yazıp bütün bunları sınayacak. Ders 0021 aynı planlayıcıyı Triton'un `config.pbtxt` dosyasıyla yapılandırır; Ders 0022 gerçek sunucuda ölçer. LLM sunumunda sürekli batch Aşama 7, Ders 0016'dadır.

**Bu makinede ne var.** Triton sunucusu burada çalışmaz (Docker yok). Bu yüzden planlayıcı Python'da sıfırdan yazıldı; gerçek GPU ölçümü ONNX Runtime CUDA ile alındı. Derste `config.pbtxt` yalnız metin olarak verilir ve **çalıştırılmadı**.

### Sezgi

Otobüs benzetmesi: durak (GPU) her kalkışta sabit bir bedel öder (*t*₀: kapıları kapat, yola çık) ve her yolcu için küçük bir ek bedel (*c*). Boş otobüs kalkarsa yolcu başına maliyet büyüktür. Dolana kadar beklersen ilk yolcu geç kalır. Dinamik batch: "otobüs ya dolunca ya da ilk yolcu *D* süre bekleyince kalkar".

Şekil 1 elle seçilmiş *t*₀ = 2 ms, *c* = 0,5 ms değerleriyle iki eğriyi gösterir. Sol: *t*(*B*) doğrudur. Sağ: verim *B*/*t*(*B*) önce hızlı artar, sonra 1/*c* = 2000 istek/s tavanına yaklaşır. Yarı doyma noktası `B_(1/2) = t_0/c = 4`'tür.

![t(B) doğrusu ve verim eğrisi](gorsel/k1-sek-01.png)

*Şekil 1. Maliyet modeli *t*(*B*) = 2 + 0,5*B* ms (elle seçilmiş sayılar, ölçüm değil). Sol: hesap süresi. Sağ: verim *B*/*t*(*B*). Noktalar *B* ∈ {1, 4, 8, 16, 32}. *B* = 4'te verim tavanın yarısıdır; *B* = 36'da %90'ıdır.*

Şekil 2, dinamik batch'in elle çözülen izini gösterir (Elle örnek bölümündeki sayılar). Yedi istek, *B*ₘₐₓ = 4, *D* = 3 ms. İlk batch pencere dolmadan, dördüncü istek gelince hemen gider (2,5 ms). İkinci batch pencerenin sonunda, yalnız iki istekle gider. Üçüncüde tek istek 3 ms bekler. Sıfır istek bekleyen bir pencere yoktur: pencere ilk isteğin gelişiyle başlar.

![dinamik batch olay izi](gorsel/k1-sek-02.png)

*Şekil 2. Dinamik batch olay izi: mavi noktalar varışlar (numaralı), mavi şerit bekleme penceresi *D* = 3 ms, yeşil şeritler GPU'daki batch yürütmesi (*t*(*B*) = 2 + 0,5*B* ms). İlk batch dolduğu için 2,5 ms'de hemen gider; ikinci ve üçüncü pencerenin sonunda gider.*

Üçüncü sezgi: kuyruk. Doğrudan hesap süresi 10 ms olan bir sunucu saniyede en çok 100 istek işler. Saniyede 90 istek gelirse sunucu %90 doludur. Ortalama olarak sorun yok gibi görünür; ama gelişler rastgeledir, bazen peş peşe gelir ve kuyruk uzar. Doluluk %99'a çıkınca kuyruk hiç boşalmaz. Şekil 3 bunun sayısını verir (Bölüm 5'te türetilir).

![M/M/1 ortalama gecikmesi kullanım oranıyla patlar](gorsel/k1-sek-03.png)

*Şekil 3. M/M/1 ortalama gecikmesi *W* = 1/(*μ* − *λ*), *μ* = 100 istek/s. *ρ* = 0,5'te 20 ms; 0,9'da 100 ms; 0,99'da 1000 ms. Dikey eksen logaritmiktir; eğri *ρ* = 1'de sonsuza gider.*

### Matematik: adım adım

**Gösterim.** *B*: batch boyutu. *t*(*B*): *B* istekli bir batch'in GPU süresi. *λ*: istek varış hızı (istek/s). *μ*: hizmet hızı (istek/s). *ρ* = *λ*/*μ*: kullanım oranı. *W*: bir isteğin sistemde geçirdiği ortalama süre (bekleme + hizmet). `W_q`: yalnız bekleme. *D*: en eski isteğin kuyrukta bekleyebileceği en uzun süre (Triton'da `max_queue_delay_microseconds`). *B*ₘₐₓ: en büyük batch (`max_batch_size`).

#### Bölüm 1. Maliyet modeli

![Türetme kartı: Bölüm 1. Maliyet modeli](gorsel/k1-tur-01.png)

*Türetme kartı: Bölüm 1. Maliyet modeli (adımlar numaralı).*

#### Bölüm 2. Verim ve doyma

![Türetme kartı: Bölüm 2. Verim ve doyma](gorsel/k1-tur-02.png)

*Türetme kartı: Bölüm 2. Verim ve doyma (adımlar numaralı, sonuç kutusu en altta).*

#### Bölüm 3. Statik ve dinamik batch

![Türetme kartı: Bölüm 3. Statik ve dinamik batch](gorsel/k1-tur-03.png)

*Türetme kartı: Bölüm 3. Statik ve dinamik batch (adımlar numaralı).*

#### Bölüm 4. Doyuma yakın sistemde batch kendiliğinden büyür

![Türetme kartı: Bölüm 4. Doyuma yakın sistemde batch kendiliğinden büyür](gorsel/k1-tur-04.png)

*Türetme kartı: Bölüm 4. Doyuma yakın sistemde batch kendiliğinden büyür (adımlar numaralı).*

#### Bölüm 5. Kuyruk kuramına giriş: M/M/1

M/M/1: varışlar Poisson (hız *λ*), hizmet süreleri üstel (hız *μ*), tek sunucu, ilk gelen ilk hizmet alır. Üstel dağılımın belleksizliği (kalan süre geçmişten bağımsızdır) türetmenin temelidir.

![Türetme kartı: Bölüm 5. Kuyruk kuramına giriş: M/M/1](gorsel/k1-tur-05.png)

*Türetme kartı: Bölüm 5. Kuyruk kuramına giriş: M/M/1 (adımlar numaralı, sonuç kutusu en altta).*

**Kaynak notu.** Kaynak notunda kuyruk kuramı kaynağı yok. Bu bölümdeki her adım yukarıda baştan sona yazıldı ve kodun 3. bölümünde (Lindley özyinelemesiyle benzetim) sayısal olarak sınandı. PASTA ve Little yasası bilinen sonuçlar olarak kullanıldı, bu derste ispatlanmadı.

#### Bölüm 6. Poisson varış ile düzenli kare varışı

![Türetme kartı: Bölüm 6. Poisson varış ile düzenli kare varışı](gorsel/k1-tur-06.png)

*Türetme kartı: Bölüm 6. Poisson varış ile düzenli kare varışı (adımlar numaralı).*

#### Bölüm 7. Uçtan uca gecikme ve p95 bütçesi

![Türetme kartı: Bölüm 7. Uçtan uca gecikme ve p95 bütçesi](gorsel/k1-tur-07.png)

*Türetme kartı: Bölüm 7. Uçtan uca gecikme ve p95 bütçesi (adımlar numaralı).*

#### Bölüm 8. Değişken boyutlu girdide dolgu

![Türetme kartı: Bölüm 8. Değişken boyutlu girdide dolgu](gorsel/k1-tur-08.png)

*Türetme kartı: Bölüm 8. Değişken boyutlu girdide dolgu (adımlar numaralı).*

#### Bölüm 9. Çok akışlı video analitiği

![Türetme kartı: Bölüm 9. Çok akışlı video analitiği](gorsel/k1-tur-09.png)

*Türetme kartı: Bölüm 9. Çok akışlı video analitiği (adımlar numaralı).*

### Elle örnek

Bütün dersi tek bir model üzerinde izleyelim: *t*(*B*) = 2 + 0,5*B* ms, yani *t*₀ = 2 ms, *c* = 0,5 ms. (Sayılar öğretmek için seçildi; ölçüm değil.)

#### Adım 1: verim tablosu

*V*(*B*) = 1000 *B*/*t*(*B*) istek/s. Doyma verimi 1/*c* = 2000 istek/s.

- *B* = 1: *t* = 2 + 0,5 = 2,5 ms; *V* = 1000/2,5 = 400; doyma oranı 400/2000 = 0,200.
- *B* = 4: *t* = 4 ms; *V* = 4000/4 = 1000; oran 0,500. `B_(1/2) = t_0/c = 4` ile uyumlu.
- *B* = 16: *t* = 10 ms; *V* = 1600; oran 0,800. Formül: 16/(16 + 4) = 0,8.
- *B* = 32: *t* = 18 ms; *V* = 1777,8; oran 0,889; istek başına 18/32 = 0,5625 ms (*c* = 0,5'e yaklaşıyor).

#### Adım 2: M/M/1, *μ* = 100 istek/s

- *λ* = 50: *ρ* = 0,5; *W* = 1/(100 − 50) = 20 ms; `W_q = 0,5·20 = 10` ms; *L* = 1; Little: *λW* = 50·0,02 = 1. Doğru.
- *λ* = 90: *W* = 1/10 = 100 ms; `W_q = 90` ms; *L* = 9; p95 = 2,996·100 = 299,6 ms.
- *λ* = 99: *W* = 1000 ms. Hizmet süresi 1/*μ* = 10 ms'dir; kuyruk onu yüz katına çıkardı.

#### Adım 3: dinamik batch izi

Varışlar (ms): 0; 1; 2; 2,5; 7; 8; 20. *B*ₘₐₓ = 4, *D* = 3 ms, *t*(*B*) = 2 + 0,5*B*. Sunucu başta serbest.

- **Batch 1.** Baş istek *a* = 0. Pencere sonu 0 + 3 = 3. Dördüncü istek *a*₄ = 2,5 (batch dolar). *s* = max(0, min(2,5; 3)) = 2,5. 2,5 ms'ye dek gelen: 4 istek, *k* = 4. Süre 2 + 2 = 4 ms; bitiş 6,5. Gecikmeler: 6,5 − 0 = 6,5; 5,5; 4,5; 6,5 − 2,5 = 4,0.
- **Batch 2.** Sunucu 6,5'te serbest. Baş istek *a* = 7. *t*ᵢₗₖ = max(6,5; 7) = 7. Pencere sonu 10. Dolma için baştan sayarak dördüncü istek (*a*ₕ₊₃) gerekir; sıra 7. istekle biter, o istek yok: `t_(dolu) = ∞`. *s* = max(7, min(∞, 10)) = 10. 10 ms'ye dek gelen: iki istek (7 ve 8), *k* = 2. Süre 2 + 1 = 3; bitiş 13. Gecikmeler: 13 − 7 = 6; 13 − 8 = 5.
- **Batch 3.** Baş istek *a* = 20; sunucu 13'ten beri serbest. Pencere sonu 23; *s* = 23; *k* = 1; süre 2,5; bitiş 25,5. Gecikme 5,5.
- Batch boyutları [4, 2, 1]; gecikmeler [6,5; 5,5; 4,5; 4,0; 6,0; 5,0; 5,5]. Kodun 1. bölümü aynısını verir.

#### Adım 4: sabit nokta

- *λ* = 1 istek/ms (1000 istek/s), *D* = 0: `B^⋆ = λ t_0/(1−λ c) = 2/(1−0,5) = 4`. Denetim: *t*(4) = 4 ms, *λt*(4) = 4. Doğru.
- *λ* = 1,5: `B^⋆ = 3/(1−0,75) = 12`; *t*(12) = 8 ms, 1,5·8 = 12. Doğru.
- *λ* = 2: *λc* = 1: sabit nokta yok. 2 istek/ms = 1/*c* doyma verimidir; bu hızda hiçbir batch kuyruğu eritemez.

#### Adım 5: dolgu

320×320 = 102 400 piksel, 640×640 = 409 600 piksel. Sekiz istek: 4 tane 320×320, 4 tane 640×640; hepsi 640×640'a doldurulur. Hesaplanan: 8·409 600 = 3 276 800. Yararlı: 4·102 400 + 4·409 600 = 2 048 000. *η* = 1 − 2 048 000/3 276 800 = 0,375, yani %37,5.

### Kod: sıfırdan ve doğrulama

Dosya: `asama-8/kod/0020_dinamik_batch.py`. Çalıştırma: `asama-8\.venv-gpu\Scripts\python.exe -X utf8 araclar\gpu_calistir.py asama-8\.venv-gpu\Scripts\python.exe -X utf8 asama-8\kod\0020_dinamik_batch.py`. GPU kullanır; tek çalıştırma birkaç dakika sürer (10 dakikanın altında; GPU kuyruğunda beklemek hariç). Tohum sabit (`default_rng(0)`, `torch.manual_seed(0)`). Ortam: Python 3.12, torch 2.15.0+cu132, onnx 1.23.2, onnxruntime-gpu 1.32.0, RTX 5070 Ti. YOLO11n ağırlığı `asama-5/agirlik/ultralytics/yolo11n.pt`; ONNX dosyası `asama-8/.denetim/0020_yolo11n.onnx` (10,1 MiB, opset 17, *B*, *H*, *W* dinamik).

**Yardımcı fonksiyonlar.**

- `simule(arr, bmax, gecikme, tfn, tercih)`: Bölüm 3'ün kuralı. Varış zamanlarını, *B*ₘₐₓ'ı, *D*'yi, hesap süresi fonksiyonunu alır; her isteğin gecikmesini, batch boyutlarını ve bitiş zamanını döndürür.
- `poisson(lam, n)`: üstel aralıkların birikimli toplamı.
- `olc(B, kaynak, n)`: ONNX Runtime `IOBinding` ile GPU'daki bir `torch` tensöründen çalıştırır (CPU-GPU kopyası ölçüme girmez), 5 ısınma sonrası *n* çağrının süre dizisini döndürür. ONNX Runtime çağrı dönünce GPU işini bitirmiştir; ayrı eşzamanlama gerekmez.
- `tfn(k)`: ölçülen medyanlardan doğrusal ara değerleme; benzetimcinin *t*(*B*)'si.
- `canli(varis, bmax, D)`: `asyncio.Queue` ile çalışan gerçek planlayıcı. Üretici görev zamanlanmış varışları kuyruğa koyar; işçi görev kuralı uygular ve GPU çağrısını `run_in_executor` ile ayrı iş parçacığında yapar. Gecikme, zamanlanmış varıştan bitişe ölçülür (gecikmiş üretimi saymamak için).

**Bölümler.**

1. Elle örnek: *t*(*B*) tablosu, M/M/1 sayıları, dinamik batch izi (elle bulunanla karşılaştırma).
2. YOLO11n *t*(*B*): 10 batch boyutu, her biri 100 ölçüm; iki doğru uydurması.
3. M/M/1: Lindley özyinelemesiyle (*W*ₙ₊₁ = max(0, *W*ₙ + *S*ₙ − *A*ₙ₊₁)) 1 000 000 istek; *W*, `W_q`, p95 kuramla karşılaştırılır.
4. Varış süreci: Poisson ile 1-64 kameranın aynı *ρ* = 0,8'deki beklemesi; her satır 30 çekilişin ortalaması.
5. Dinamik batch benzetimi: dört yükte, altı *D* değeri; sabit nokta; tercih edilen boyutlar.
6. p95 ≤ 30 ms bütçesinde ikili aramayla en büyük *λ*.
7. Canlı asyncio planlayıcısı ile benzetim, aynı varışlarda.
8. Dolgu: kuram ve ölçüm.
9. Şekiller.

```
"""Ders 0020 — Toplu çıkarım ve dinamik batch.

Bölümler:
  1. Elle örnek: t(B) = t0 + c B tablosu, M/M/1 sayıları, dinamik batch olay izi (elle hesaplananla aynı).
  2. YOLO11n: ONNX Runtime CUDA ile ölçülen t(B); doğru uydurma (tüm B ve B >= 8); verim ve doyma.
  3. M/M/1: Lindley özyinelemesiyle benzetim ile W = 1/(mu - lambda) karşılaştırması.
  4. Varış süreci: Poisson ile N kameranın düzenli karelerinin toplamı (aynı kullanım oranı).
  5. Dinamik batch benzetimcisi: bekleme penceresi taraması (p50, p95, verim, ortalama batch); tercih edilen boyutlar.
  6. p95 bütçesi altında en büyük varış hızı (ikili arama) ve yapılandırma seçimi.
  7. Canlı asyncio planlayıcısı (gerçek GPU) ile benzetimcinin aynı varışlarda karşılaştırması.
  8. Değişken boyutlu girdi: dolgu (padding) maliyeti; hesap ve ölçüm.
  9. Şekiller (0020_tb_verim.png, 0020_p95_tarama.png, 0020_mm1.png).

Triton sunucusu bu makinede yok (Docker yok): planlayıcı sıfırdan yazıldı; config.pbtxt yalnız metindir.
GPU: çalıştırma araclar/gpu_calistir.py ile. Tohum sabit. Geçici dosyalar asama-8/.denetim/0020_*.
Çalıştırma:
  asama-8/.venv-gpu/Scripts/python.exe -X utf8 araclar/gpu_calistir.py asama-8/.venv-gpu/Scripts/python.exe -X utf8 asama-8/kod/0020_dinamik_batch.py > asama-8/kod/cikti/0020_cikti.txt
"""
import asyncio
import contextlib
import io
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import onnx
import onnxruntime as ort
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
torch.manual_seed(0)
rng = np.random.default_rng(0)

KOD = Path(__file__).resolve().parent
KOK = KOD.parent
CIKTI = KOD / "cikti"
GECICI = KOK / ".denetim"
GECICI.mkdir(exist_ok=True)
CIKTI.mkdir(exist_ok=True)
YOLO_AG = KOK.parent / "asama-5/agirlik/ultralytics/yolo11n.pt"
ONNX = GECICI / "0020_yolo11n.onnx"
BUTCE_MS = 30.0          # p95 gecikme bütçesi (ms)
BMAX = 32


# ------------------------------------------------------------------ yardımcılar
def sessiz(f, *a, **k):
    tampon = io.StringIO()
    with contextlib.redirect_stdout(tampon), contextlib.redirect_stderr(tampon):
        return f(*a, **k)


def pct(x, q):
    return float(np.percentile(x, q))


def simule(arr, bmax, gecikme, tfn, tercih=()):
    """Triton dinamik batch kuralının olay güdümlü benzetimi.

    arr: sıralı varış zamanları (s). gecikme: en eski isteğin kuyrukta bekleyebileceği süre (s).
    tfn(k): k'lı batch'in hesap süresi (s). tercih: tercih edilen batch boyutları (boş: yok).
    Sunucu serbest ve kuyruk dolu ise: batch bmax'a ya da bir tercih boyutuna ulaşınca hemen,
    yoksa en eski istek 'gecikme' kadar beklediğinde gider.
    Döner: (her isteğin uçtan uca gecikmesi, batch boyutları, bitiş zamanı).
    """
    n = len(arr)
    bitis = np.empty(n)
    boyut = []
    bas = 0
    serbest = 0.0
    tercih = sorted(tercih)
    while bas < n:
        t0 = max(serbest, arr[bas])
        son = arr[bas] + gecikme
        hedefler = [bmax] + [p for p in tercih if p < bmax]
        t_dolu = min((arr[bas + h - 1] if bas + h - 1 < n else np.inf) for h in hedefler)
        s = max(t0, min(t_dolu, son))
        gelen = np.searchsorted(arr, s, side="right") - bas
        k = min(bmax, gelen)
        if tercih:
            uygun = [p for p in tercih if p <= k]
            if uygun:
                k = max(uygun)
        d = s + tfn(k)
        bitis[bas:bas + k] = d
        boyut.append(k)
        bas += k
        serbest = d
    return bitis - arr, np.array(boyut), bitis[-1]


def poisson(lam, n):
    return np.cumsum(rng.exponential(1 / lam, n))


# ------------------------------------------------------------------ 1. elle örnek
print("=== 1. Elle örnek ===")
t0e, ce = 2.0, 0.5
print(f"t(B) = {t0e} + {ce} B  (ms)   doyma verimi 1/c = {1000 / ce:.0f} istek/s   B_yarı = t0/c = {t0e / ce:.0f}")
print(" B   t(B) ms   verim istek/s   doyma oranı   istek başına ms")
for B in (1, 2, 4, 8, 16, 32):
    t = t0e + ce * B
    v = 1000 * B / t
    print(f"{B:2d}   {t:6.2f}   {v:13.1f}   {v / (1000 / ce):11.3f}   {t / B:15.3f}")
mu = 100.0
print("\nM/M/1, mu = 100 istek/s:")
for lam in (50, 80, 90, 95, 99):
    print(f"  lambda={lam:3d}  rho={lam / mu:.2f}  W = 1/(mu-lambda) = {1000 / (mu - lam):7.1f} ms   Wq = rho/(mu-lambda) = {1000 * lam / mu / (mu - lam):7.1f} ms")

arr_e = np.array([0, 1, 2, 2.5, 7, 8, 20]) / 1000
gec_e, _, _ = simule(arr_e, 4, 0.003, lambda k: (2.0 + 0.5 * k) / 1000)
_, bs_e, _ = simule(arr_e, 4, 0.003, lambda k: (2.0 + 0.5 * k) / 1000)
print("\nDinamik batch izi: varış ms = [0, 1, 2, 2.5, 7, 8, 20], bmax=4, D=3 ms, t(B)=2+0,5B ms")
print("  batch boyutları:", bs_e.tolist(), "  gecikmeler ms:", [round(float(1000 * g), 2) for g in gec_e])
print("  elle: [4, 2, 1] ve [6.5, 5.5, 4.5, 4.0, 6.0, 5.0, 5.5]")

# ------------------------------------------------------------------ 2. t(B) ölçümü
print("\n=== 2. YOLO11n t(B): ONNX Runtime CUDA ===")
print("ort", ort.__version__, "| torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0))
if not ONNX.exists():
    from ultralytics import YOLO
    yolo = YOLO(str(YOLO_AG)).model.float().eval()
    yolo.fuse(verbose=False)
    for p_ in yolo.parameters():
        p_.requires_grad_(False)
    yolo.model[-1].dynamic = True

    class Sarmal(nn.Module):
        def __init__(self, a):
            super().__init__()
            self.a = a

        def forward(self, x):
            o = self.a(x)
            return o[0] if isinstance(o, (tuple, list)) else o

    sar = Sarmal(yolo).eval()
    sessiz(torch.onnx.export, sar, (torch.randn(2, 3, 640, 640),), str(ONNX), dynamo=False, opset_version=17,
           input_names=["goruntu"], output_names=["cikti"],
           dynamic_axes={"goruntu": {0: "batch", 2: "h", 3: "w"}, "cikti": {0: "batch"}})
onnx.checker.check_model(str(ONNX))
print(f"ONNX: {ONNX.name}, {os.path.getsize(ONNX) / 2**20:.1f} MiB")
sess = ort.InferenceSession(str(ONNX), providers=[("CUDAExecutionProvider", {
    "gpu_mem_limit": 4 * 2**30, "cudnn_conv_algo_search": "HEURISTIC"})])
print("sağlayıcı:", sess.get_providers()[0])
GIRDI = torch.randn(BMAX, 3, 640, 640, device="cuda")
GIRDI_K = torch.randn(BMAX, 3, 320, 320, device="cuda")
ADI = sess.get_inputs()[0].name
CADI = sess.get_outputs()[0].name


def calistir(x):
    io_ = sess.io_binding()
    io_.bind_input(ADI, "cuda", 0, np.float32, tuple(x.shape), x.data_ptr())
    io_.bind_output(CADI, "cuda", 0)
    sess.run_with_iobinding(io_)


def olc(B, kaynak=GIRDI, n=100):
    x = kaynak[:B].contiguous()
    for _ in range(5):
        calistir(x)
    s = []
    for _ in range(n):
        a = time.perf_counter()
        calistir(x)
        s.append(time.perf_counter() - a)
    return np.array(s)


BLER = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]
tmed = {}
print(" B   medyan ms   p95 ms   verim istek/s   istek başına ms")
for B in BLER:
    s = olc(B)
    tmed[B] = float(np.median(s))
    print(f"{B:2d}   {1000 * tmed[B]:9.3f}   {1000 * pct(s, 95):6.3f}   {B / tmed[B]:13.1f}   {1000 * tmed[B] / B:15.3f}")
Bs = np.array(BLER, float)
Ts = np.array([tmed[b] for b in BLER])


def uydur(maske):
    A = np.stack([np.ones(maske.sum()), Bs[maske]], 1)
    (a, b), *_ = np.linalg.lstsq(A, Ts[maske], rcond=None)
    tah = a + b * Bs[maske]
    r2 = 1 - ((Ts[maske] - tah) ** 2).sum() / ((Ts[maske] - Ts[maske].mean()) ** 2).sum()
    return a, b, r2


for ad, m in (("tüm B", Bs >= 1), ("B >= 8", Bs >= 8)):
    a, b, r2 = uydur(m)
    print(f"uydurma ({ad}): t0 = {1000 * a:.3f} ms, c = {1000 * b:.4f} ms/istek, R^2 = {r2:.5f}, "
          f"doyma verimi 1/c = {1 / b:.0f} istek/s, B_yarı = t0/c = {a / b:.1f}")
T0, C = uydur(Bs >= 8)[:2]
v1 = 1 / tmed[1]
vmax = BMAX / tmed[BMAX]
print(f"B=1 verimi {v1:.0f} istek/s; B=32 verimi {vmax:.0f} istek/s; oran {vmax / v1:.2f}")
print(f"B=1: istek başına GPU süresi {1000 * tmed[1]:.3f} ms; B=32: {1000 * tmed[32] / 32:.3f} ms")


def tfn(k):
    return float(np.interp(k, Bs, Ts))


# ------------------------------------------------------------------ 3. M/M/1
print("\n=== 3. M/M/1: benzetim ve W = 1/(mu - lambda) ===")
MU = 100.0
NM = 1_000_000
rhos = [0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95]
mm1 = []
print(" rho    W kuram ms   W benzetim ms   Wq kuram ms   Wq benzetim ms   L=lam*W kuram   fark %   p95 kuram ms   p95 benzetim ms")
for rho in rhos:
    lam = rho * MU
    A = rng.exponential(1 / lam, NM)
    S = rng.exponential(1 / MU, NM)
    bek = np.empty(NM)
    w = 0.0
    for i in range(NM):                       # Lindley: W_{n+1} = max(0, W_n + S_n - A_{n+1})
        bek[i] = w
        w = w + S[i] - A[i]
        if w < 0:
            w = 0.0
    at = NM // 10
    wq = bek[at:].mean()
    soj = bek[at:] + S[at:]
    wb = soj.mean()
    kw = 1000 / (MU - lam)
    kq = 1000 * rho / (MU - lam)
    mm1.append((rho, kw, 1000 * wb))
    print(f"{rho:4.2f}   {kw:10.2f}   {1000 * wb:13.2f}   {kq:11.2f}   {1000 * wq:14.2f}   {lam * kw / 1000:13.3f}   {100 * (1000 * wb - kw) / kw:+6.1f}   "
          f"{np.log(20) * kw:12.2f}   {1000 * pct(soj, 95):15.2f}")

# ------------------------------------------------------------------ 4. varış süreci
print("\n=== 4. Varış süreci: Poisson ve N kamera (kullanım oranı 0,8, B=1, sabit hizmet süresi) ===")
t1 = tmed[1]
lam4 = 0.8 / t1
NA = 20_000
DENEME = 30
print(f"hizmet süresi t(1) = {1000 * t1:.3f} ms, lambda = {lam4:.0f} istek/s (rho = 0,80); her satır {DENEME} bağımsız kamera fazı çekilişinin ortalaması (± standart sapma)")
print("  süreç          değişim katsayısı   ortalama bekleme ms (± sd)   p95 gecikme ms (± sd)")


def kamera_varis(N):
    fps = lam4 / N
    faz = rng.uniform(0, 1 / fps, N)
    adet = NA // N + 1
    z = (faz[:, None] + np.arange(adet)[None, :] / fps).ravel()
    z.sort()
    return z[:NA]


for ad, uret in [("Poisson", lambda N: poisson(lam4, NA))] + [(f"{N:2d} kamera", (lambda N_: (lambda _: kamera_varis(N_)))(N)) for N in (1, 2, 4, 16, 64)]:
    cv, bk, p95 = [], [], []
    for _ in range(DENEME):
        a = uret(None)
        g, _, _ = simule(a, 1, 0.0, lambda k: t1)
        ara = np.diff(a)
        cv.append(ara.std() / ara.mean())
        bk.append(1000 * (g.mean() - t1))
        p95.append(1000 * pct(g, 95))
    print(f"  {ad:12s}   {np.mean(cv):17.3f}   {np.mean(bk):12.3f} ± {np.std(bk):6.3f}        {np.mean(p95):12.3f} ± {np.std(p95):6.3f}")

# ------------------------------------------------------------------ 5. dinamik batch taraması
print("\n=== 5. Dinamik batch benzetimi: bekleme penceresi taraması ===")
mu1 = 1 / tmed[1]
muB = BMAX / tmed[BMAX]
print(f"t(1) tabanlı hizmet hızı mu1 = {mu1:.0f} istek/s; B=32 doyma hızı = {muB:.0f} istek/s")
NS = 60_000
LAMS = [0.5 * mu1, 1.5 * mu1, 3.0 * mu1, 5.0 * mu1]
DLER = [0.0, 0.5e-3, 1e-3, 2e-3, 4e-3, 8e-3]
tarama = {}
for lam in LAMS:
    a = poisson(lam, NS)
    print(f"\nlambda = {lam:.0f} istek/s (= {lam / mu1:.1f} x mu1), Poisson, bmax = {BMAX}")
    print("  D ms    p50 ms    p95 ms    verim istek/s   ort. batch   en büyük batch")
    for D in DLER:
        g, bs_, bit = simule(a, BMAX, D, tfn)
        ver = NS / (bit - a[0])
        tarama[(lam, D)] = (pct(g, 50), pct(g, 95), ver, bs_.mean())
        print(f"  {1000 * D:4.1f}   {1000 * pct(g, 50):8.2f}  {1000 * pct(g, 95):8.2f}  {ver:13.1f}   {bs_.mean():10.2f}   {bs_.max():14d}")
print("\nD = 0 için sabit nokta: B_{n+1} = max(1, lambda t(B_n)); t ölçülen eğriden; çözümlü formül B* = lambda t0 / (1 - lambda c) (B >= 8 uydurması):")
for lam in LAMS:
    ortb = tarama[(lam, 0.0)][3]
    bn = 1.0
    for _ in range(200):
        bn = min(float(BMAX), max(1.0, lam * tfn(bn)))
    cozum = f"{lam * T0 / (1 - lam * C):6.2f}" if lam * C < 1 else " yok  "
    print(f"  lambda = {lam:4.0f}: sayısal sabit nokta {bn:6.2f}   çözümlü B* {cozum}   benzetimde ortalama batch {ortb:6.2f}")
g1, bs1, bit1 = simule(poisson(mu1 * 0.5, NS), 1, 0.0, tfn)
print(f"\nbatch kapalı (bmax=1) lambda = 0,5 x mu1: p50 {1000 * pct(g1, 50):.2f} ms, p95 {1000 * pct(g1, 95):.2f} ms")

print("\nTercih edilen boyutlar (lambda = 5 x mu1, D = 4 ms, bmax = 32):")
a = poisson(5.0 * mu1, NS)
for ad, tr in (("yok", ()), ("{8}", (8,)), ("{4, 16}", (4, 16)), ("{16}", (16,))):
    g, bs_, bit = simule(a, BMAX, 4e-3, tfn, tercih=tr)
    print(f"  tercih {ad:8s}  p50 {1000 * pct(g, 50):7.2f} ms  p95 {1000 * pct(g, 95):7.2f} ms  ort. batch {bs_.mean():5.2f}  verim {NS / (bit - a[0]):8.1f}")

# ------------------------------------------------------------------ 6. p95 bütçesi
print(f"\n=== 6. p95 <= {BUTCE_MS:.0f} ms bütçesinde en büyük varış hızı ===")
NB = 40_000
tohum_a = rng.exponential(1.0, NB)      # birim hızlı aralıklar: lambda ile ölçeklenir (aynı rastgelelik)


def p95_lam(lam, bmax, D):
    a = np.cumsum(tohum_a / lam)
    g, _, _ = simule(a, bmax, D, tfn)
    return pct(g, 95)


def en_buyuk_lam(bmax, D):
    lo, hi = 1.0, 3 * muB
    if p95_lam(lo, bmax, D) > BUTCE_MS / 1000:
        return 0.0
    for _ in range(18):
        mid = 0.5 * (lo + hi)
        if p95_lam(mid, bmax, D) <= BUTCE_MS / 1000:
            lo = mid
        else:
            hi = mid
    return lo


print("  bmax   D ms   en büyük lambda (istek/s)   o hızda p95 ms")
sonuc6 = {}
for bmax in (1, 4, 8, 16, 32):
    for D in (0.0, 2e-3, 5e-3, 10e-3):
        if bmax == 1 and D > 0:
            continue
        L = en_buyuk_lam(bmax, D)
        sonuc6[(bmax, D)] = L
        print(f"  {bmax:4d}   {1000 * D:4.1f}   {L:24.1f}   {1000 * p95_lam(max(L, 1.0), bmax, D):13.2f}")
(eb, ed), el = max(sonuc6.items(), key=lambda kv: kv[1])
print(f"en iyi: bmax = {eb}, D = {1000 * ed:.1f} ms, lambda = {el:.0f} istek/s; batch kapalı: {sonuc6[(1, 0.0)]:.0f} istek/s; oran {el / sonuc6[(1, 0.0)]:.2f}")

# ------------------------------------------------------------------ 7. canlı asyncio planlayıcı
print("\n=== 7. Canlı asyncio planlayıcısı (gerçek GPU) ve benzetim: aynı varışlar ===")
sl = []
for _ in range(50):
    a = time.perf_counter()
    asyncio.run(asyncio.sleep(0.001))
    sl.append(time.perf_counter() - a)
print(f"asyncio.sleep(1 ms) gerçek süre: medyan {1000 * np.median(sl):.2f} ms, en büyük {1000 * max(sl):.2f} ms (Windows zamanlayıcı çözünürlüğü; bu yüzden planlayıcı döngüsü sleep(0) ile yoklar)")


def calistir_olcu(x):
    a = time.perf_counter()
    calistir(x)
    return time.perf_counter() - a


async def canli(varis, bmax, D):
    kuyruk = asyncio.Queue()
    gec = []
    boyut = []
    olcum = []
    bitti = asyncio.Event()
    yur = asyncio.get_running_loop()
    ilk = time.perf_counter() + 0.05

    async def uretici():
        i = 0
        n = len(varis)
        while i < n:
            simdi = time.perf_counter() - ilk
            while i < n and varis[i] <= simdi:
                kuyruk.put_nowait(ilk + varis[i])          # zamanlanmış varış: ölçüm eksik saymaz
                i += 1
            await asyncio.sleep(0)
        bitti.set()

    async def isci():
        ek = []
        yapilan = 0
        while yapilan < len(varis):
            while not kuyruk.empty():
                ek.append(kuyruk.get_nowait())
            if not ek:
                await asyncio.sleep(0)
                continue
            while True:
                while not kuyruk.empty():
                    ek.append(kuyruk.get_nowait())
                if len(ek) >= bmax or time.perf_counter() >= ek[0] + D:
                    break
                await asyncio.sleep(0)
            k = min(len(ek), bmax)
            grup = ek[:k]
            del ek[:k]
            ta_ = time.perf_counter()
            ic = await yur.run_in_executor(None, calistir_olcu, GIRDI[:k])
            t = time.perf_counter()
            olcum.append((k, ic, t - ta_))
            gec.extend(t - z for z in grup)
            boyut.append(k)
            yapilan += k

    await asyncio.gather(uretici(), isci())
    return np.array(gec), np.array(boyut), np.array(olcum)


sys.setswitchinterval(1e-4)           # yoklayan döngü GIL'i 5 ms tutmasın; iş parçacığı dönüşünü geciktirmesin
for k_ in range(1, BMAX + 1):         # her batch boyutunu ısıt: ilk çağrı yeni şekil için plan ve bellek kurar
    for _ in range(3):
        calistir(GIRDI[:k_])
print("  lambda x mu1  bmax  D ms |  canlı p50  p95  ort. batch | ölçülen batch süresi / t(k) | benzetim p50  p95  ort. batch | kalibre benzetim p50  p95")
canli_sonuc = []
NC = 3000
for kat, bmax, D in [(0.5, 1, 0.0), (1.5, 32, 0.0), (1.5, 32, 2e-3), (3.0, 32, 2e-3), (3.0, 32, 8e-3), (5.0, 32, 0.0)]:
    lam = kat * mu1
    var = np.cumsum(rng.exponential(1 / lam, NC))
    gc, bc, ol = asyncio.run(canli(var, bmax, D))
    gs, bsim, _ = simule(var, bmax, D, tfn)
    r_ic = ol[:, 1].sum() / sum(tfn(k) for k in ol[:, 0])       # iş parçacığı içi süre / t(k)
    r_dis = ol[:, 2].sum() / sum(tfn(k) for k in ol[:, 0])      # await süresi / t(k)
    gk, bk_, _ = simule(var, bmax, D, lambda k: r_dis * tfn(k))
    canli_sonuc.append((kat, bmax, D, pct(gc, 50), pct(gc, 95), pct(gs, 50), pct(gs, 95)))
    print(f"  {kat:10.1f}  {bmax:4d}  {1000 * D:3.0f} | {1000 * pct(gc, 50):9.2f}  {1000 * pct(gc, 95):6.2f}  {bc.mean():6.2f} | "
          f"iç {r_ic:5.2f}, dış {r_dis:5.2f} | {1000 * pct(gs, 50):10.2f}  {1000 * pct(gs, 95):6.2f}  {bsim.mean():6.2f} | {1000 * pct(gk, 50):15.2f}  {1000 * pct(gk, 95):6.2f}")

# ------------------------------------------------------------------ 8. dolgu
print("\n=== 8. Değişken boyutlu girdi: dolgu maliyeti ===")
boylar = np.array([(320, 320), (480, 480), (640, 640)])
olas = np.array([0.5, 0.25, 0.25])
BATCH = 8
kayip_rastgele, kayip_sirali = [], []
for _ in range(2000):
    idx = rng.choice(3, size=64, p=olas)
    alan = np.array([boylar[i, 0] * boylar[i, 1] for i in idx], float)
    for sira, kay in ((False, kayip_rastgele), (True, kayip_sirali)):
        a_ = np.sort(alan) if sira else alan
        tam = 0.0
        yararli = 0.0
        for j in range(0, 64, BATCH):
            g = a_[j:j + BATCH]
            tam += g.max() * len(g)
            yararli += g.sum()
        kay.append(1 - yararli / tam)
print(f"boyut karışımı: 320x320 %50, 480x480 %25, 640x640 %25; batch = {BATCH}; her denemede 64 istek, 2000 deneme")
print(f"beklenen dolgu israfı (alan oranı): geliş sırasında {100 * np.mean(kayip_rastgele):.1f}%, boyuta göre gruplanınca {100 * np.mean(kayip_sirali):.1f}%")
print("ölçüm (8 istek: 4 adet 320x320 + 4 adet 640x640):")
ta = [olc(8, GIRDI), olc(4, GIRDI_K), olc(4, GIRDI)]
t_dolgu = float(np.median(ta[0]))
t_grup = float(np.median(ta[1]) + np.median(ta[2]))
print(f"  hepsi 640x640'a doldurulup tek batch (B=8): {1000 * t_dolgu:.3f} ms")
print(f"  boyuta göre iki batch (4 x 320 + 4 x 640):  {1000 * t_grup:.3f} ms  (4x320: {1000 * np.median(ta[1]):.3f}, 4x640: {1000 * np.median(ta[2]):.3f})")
for Bq in (8, 32):
    t640, t320 = float(np.median(olc(Bq, GIRDI))), float(np.median(olc(Bq, GIRDI_K)))
    print(f"  B={Bq:2d}: t(640x640) = {1000 * t640:.3f} ms, t(320x320) = {1000 * t320:.3f} ms, oran {t640 / t320:.2f}  (alan oranı 4,00)")
t32a = float(np.median(olc(32, GIRDI)))
t16a, t16b = float(np.median(olc(16, GIRDI))), float(np.median(olc(16, GIRDI_K)))
print(f"  32 istek (16 x 320 + 16 x 640): hepsi 640'a doldurulur, tek batch {1000 * t32a:.3f} ms; iki kovaya ayrılır {1000 * (t16a + t16b):.3f} ms (16x640: {1000 * t16a:.3f}, 16x320: {1000 * t16b:.3f})")
print(f"  hesap israfı kuramı: dolguda 4x320 parçası 4 kat fazla alan taşır; 8x640x640 = 3 276 800 piksel, yararlı = 4x640x640 + 4x320x320 = 2 048 000 piksel, israf %{100 * (1 - 2048000 / 3276800):.1f}")

# ------------------------------------------------------------------ 9. şekiller
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(Bs, 1000 * Ts, "o-", label="ölçülen t(B)")
ax[0].plot(Bs, 1000 * (T0 + C * Bs), "--", label="doğru uydurma (B ≥ 8)")
ax[0].set_xlabel("batch boyutu B")
ax[0].set_ylabel("t(B) (ms)")
ax[0].legend()
ax[0].grid(alpha=.3)
ax[1].plot(Bs, Bs / Ts, "o-", color="tab:green")
ax[1].axhline(1 / C, ls=":", color="gray", label="1/c")
ax[1].set_xlabel("batch boyutu B")
ax[1].set_ylabel("verim (istek/s)")
ax[1].legend()
ax[1].grid(alpha=.3)
fig.suptitle("YOLO11n, ONNX Runtime CUDA, 640x640: t(B) ve verim")
fig.tight_layout()
fig.savefig(CIKTI / "0020_tb_verim.png", dpi=130)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for lam in LAMS:
    ax[0].plot([1000 * D for D in DLER], [1000 * tarama[(lam, D)][1] for D in DLER], "o-", label=f"λ = {lam / mu1:.1f} μ1")
ax[0].set_yscale("log")
ax[0].set_xlabel("bekleme penceresi D (ms)")
ax[0].set_ylabel("p95 gecikme (ms)")
ax[0].legend()
ax[0].grid(alpha=.3, which="both")
for lam in LAMS:
    ax[1].plot([1000 * D for D in DLER], [tarama[(lam, D)][2] for D in DLER], "o-", label=f"λ = {lam / mu1:.1f} μ1")
ax[1].set_xlabel("bekleme penceresi D (ms)")
ax[1].set_ylabel("verim (istek/s)")
ax[1].legend()
ax[1].grid(alpha=.3)
fig.suptitle("Dinamik batch benzetimi (bmax = 32, Poisson varış)")
fig.tight_layout()
fig.savefig(CIKTI / "0020_p95_tarama.png", dpi=130)
plt.close(fig)

fig, ax = plt.subplots(figsize=(6, 4))
rr = np.linspace(0.05, 0.97, 200)
ax.plot(rr, 1000 / (MU * (1 - rr)), label="W = 1/(μ-λ)")
ax.plot([m[0] for m in mm1], [m[2] for m in mm1], "o", label="benzetim")
ax.set_yscale("log")
ax.set_xlabel("kullanım oranı ρ")
ax.set_ylabel("ortalama gecikme (ms), μ = 100/s")
ax.legend()
ax.grid(alpha=.3, which="both")
fig.tight_layout()
fig.savefig(CIKTI / "0020_mm1.png", dpi=130)
plt.close(fig)
print("\nPNG: 0020_tb_verim.png 0020_p95_tarama.png 0020_mm1.png")
sb, st = torch.cuda.mem_get_info()
print(f"GPU kullanılan (bütün süreçler, bitişte): {(st - sb) / 2**20:.0f} MiB; torch tepe: {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")
```

Gerçek çıktı (bu makinede çalıştırıldı; dosya: `asama-8/kod/cikti/0020_cikti.txt`):

```
=== 1. Elle örnek ===
t(B) = 2.0 + 0.5 B  (ms)   doyma verimi 1/c = 2000 istek/s   B_yarı = t0/c = 4
 B   t(B) ms   verim istek/s   doyma oranı   istek başına ms
 1     2.50           400.0         0.200             2.500
 2     3.00           666.7         0.333             1.500
 4     4.00          1000.0         0.500             1.000
 8     6.00          1333.3         0.667             0.750
16    10.00          1600.0         0.800             0.625
32    18.00          1777.8         0.889             0.562

M/M/1, mu = 100 istek/s:
  lambda= 50  rho=0.50  W = 1/(mu-lambda) =    20.0 ms   Wq = rho/(mu-lambda) =    10.0 ms
  lambda= 80  rho=0.80  W = 1/(mu-lambda) =    50.0 ms   Wq = rho/(mu-lambda) =    40.0 ms
  lambda= 90  rho=0.90  W = 1/(mu-lambda) =   100.0 ms   Wq = rho/(mu-lambda) =    90.0 ms
  lambda= 95  rho=0.95  W = 1/(mu-lambda) =   200.0 ms   Wq = rho/(mu-lambda) =   190.0 ms
  lambda= 99  rho=0.99  W = 1/(mu-lambda) =  1000.0 ms   Wq = rho/(mu-lambda) =   990.0 ms

Dinamik batch izi: varış ms = [0, 1, 2, 2.5, 7, 8, 20], bmax=4, D=3 ms, t(B)=2+0,5B ms
  batch boyutları: [4, 2, 1]   gecikmeler ms: [6.5, 5.5, 4.5, 4.0, 6.0, 5.0, 5.5]
  elle: [4, 2, 1] ve [6.5, 5.5, 4.5, 4.0, 6.0, 5.0, 5.5]

=== 2. YOLO11n t(B): ONNX Runtime CUDA ===
ort 1.32.0 | torch 2.15.0+cu132 | GPU: NVIDIA GeForce RTX 5070 Ti
ONNX: 0020_yolo11n.onnx, 10.1 MiB
sağlayıcı: CUDAExecutionProvider
 B   medyan ms   p95 ms   verim istek/s   istek başına ms
 1      11.347   18.239            88.1            11.347
 2      14.770   22.901           135.4             7.385
 3       8.926   12.861           336.1             2.975
 4       8.308   13.544           481.4             2.077
 6       9.476   13.997           633.1             1.579
 8      11.622   14.876           688.3             1.453
12      14.492   17.835           828.1             1.208
16      17.267   22.403           926.6             1.079
24      27.138   30.574           884.4             1.131
32      35.921   41.489           890.8             1.123
uydurma (tüm B): t0 = 7.167 ms, c = 0.8111 ms/istek, R^2 = 0.88198, doyma verimi 1/c = 1233 istek/s, B_yarı = t0/c = 8.8
uydurma (B >= 8): t0 = 2.182 ms, c = 1.0384 ms/istek, R^2 = 0.99033, doyma verimi 1/c = 963 istek/s, B_yarı = t0/c = 2.1
B=1 verimi 88 istek/s; B=32 verimi 891 istek/s; oran 10.11
B=1: istek başına GPU süresi 11.347 ms; B=32: 1.123 ms

=== 3. M/M/1: benzetim ve W = 1/(mu - lambda) ===
 rho    W kuram ms   W benzetim ms   Wq kuram ms   Wq benzetim ms   L=lam*W kuram   fark %   p95 kuram ms   p95 benzetim ms
0.10        11.11           11.10          1.11             1.11           0.111     -0.1          33.29             33.23
0.30        14.29           14.28          4.29             4.28           0.429     -0.1          42.80             42.78
0.50        20.00           20.01         10.00            10.01           1.000     +0.1          59.91             59.74
0.70        33.33           33.44         23.33            23.43           2.333     +0.3          99.86            100.51
0.80        50.00           49.36         40.00            39.39           4.000     -1.3         149.79            147.96
0.90       100.00           95.83         90.00            85.85           9.000     -4.2         299.57            287.75
0.95       200.00          199.15        190.00           189.16          19.000     -0.4         599.15            612.73

=== 4. Varış süreci: Poisson ve N kamera (kullanım oranı 0,8, B=1, sabit hizmet süresi) ===
hizmet süresi t(1) = 11.347 ms, lambda = 71 istek/s (rho = 0,80); her satır 30 bağımsız kamera fazı çekilişinin ortalaması (± standart sapma)
  süreç          değişim katsayısı   ortalama bekleme ms (± sd)   p95 gecikme ms (± sd)
  Poisson                    1.000         22.552 ±  1.154              86.645 ±  4.941
   1 kamera                  0.000          0.000 ±  0.000              11.347 ±  0.000
   2 kamera                  0.511          2.392 ±  1.787              16.130 ±  3.575
   4 kamera                  0.777          5.356 ±  3.167              23.431 ±  5.824
  16 kamera                  0.950         11.347 ±  5.928              40.705 ± 11.782
  64 kamera                  0.995         18.843 ±  8.558              62.689 ± 20.474

=== 5. Dinamik batch benzetimi: bekleme penceresi taraması ===
t(1) tabanlı hizmet hızı mu1 = 88 istek/s; B=32 doyma hızı = 891 istek/s

lambda = 44 istek/s (= 0.5 x mu1), Poisson, bmax = 32
  D ms    p50 ms    p95 ms    verim istek/s   ort. batch   en büyük batch
   0.0      11.35     22.72           44.0         1.11                6
   0.5      11.85     22.75           44.0         1.12                6
   1.0      12.35     22.93           44.0         1.14                5
   2.0      13.35     23.04           44.0         1.17                5
   4.0      15.35     23.20           44.0         1.23                5
   8.0      19.35     23.19           44.0         1.37                5

lambda = 132 istek/s (= 1.5 x mu1), Poisson, bmax = 32
  D ms    p50 ms    p95 ms    verim istek/s   ort. batch   en büyük batch
   0.0      16.33     24.72          132.6         1.77                9
   0.5      16.29     24.64          132.6         1.79               10
   1.0      16.24     24.68          132.6         1.81               10
   2.0      16.61     24.71          132.6         1.85               10
   4.0      16.96     24.61          132.6         1.94               10
   8.0      17.82     24.22          132.6         2.20                9

lambda = 264 istek/s (= 3.0 x mu1), Poisson, bmax = 32
  D ms    p50 ms    p95 ms    verim istek/s   ort. batch   en büyük batch
   0.0      15.53     23.06          263.1         2.92               12
   0.5      15.54     23.05          263.1         2.94               12
   1.0      15.56     23.03          263.1         2.95               14
   2.0      15.66     23.05          263.1         2.98               12
   4.0      15.56     23.02          263.1         3.05               13
   8.0      16.04     22.77          263.1         3.37               14

lambda = 441 istek/s (= 5.0 x mu1), Poisson, bmax = 32
  D ms    p50 ms    p95 ms    verim istek/s   ort. batch   en büyük batch
   0.0      15.23     22.89          442.8         4.55               17
   0.5      15.27     22.99          442.7         4.57               17
   1.0      15.27     23.03          442.8         4.57               17
   2.0      15.31     23.04          442.8         4.60               17
   4.0      15.18     22.88          442.8         4.61               17
   8.0      15.69     22.77          442.8         4.95               17

D = 0 için sabit nokta: B_{n+1} = max(1, lambda t(B_n)); t ölçülen eğriden; çözümlü formül B* = lambda t0 / (1 - lambda c) (B >= 8 uydurması):
  lambda =   44: sayısal sabit nokta   1.00   çözümlü B*   0.10   benzetimde ortalama batch   1.11
  lambda =  132: sayısal sabit nokta   1.91   çözümlü B*   0.33   benzetimde ortalama batch   1.77
  lambda =  264: sayısal sabit nokta   2.28   çözümlü B*   0.80   benzetimde ortalama batch   2.92
  lambda =  441: sayısal sabit nokta   3.73   çözümlü B*   1.77   benzetimde ortalama batch   4.55

batch kapalı (bmax=1) lambda = 0,5 x mu1: p50 11.35 ms, p95 34.34 ms

Tercih edilen boyutlar (lambda = 5 x mu1, D = 4 ms, bmax = 32):
  tercih yok       p50   15.15 ms  p95   22.94 ms  ort. batch  4.60  verim    442.7
  tercih {8}       p50   15.31 ms  p95   23.41 ms  ort. batch  4.58  verim    442.7
  tercih {4, 16}   p50   19.76 ms  p95   31.90 ms  ort. batch  3.92  verim    442.7
  tercih {16}      p50   15.15 ms  p95   22.94 ms  ort. batch  4.60  verim    442.7

=== 6. p95 <= 30 ms bütçesinde en büyük varış hızı ===
  bmax   D ms   en büyük lambda (istek/s)   o hızda p95 ms
     1    0.0                       37.0           29.99
     4    0.0                      395.8           29.86
     4    2.0                      396.8           29.97
     4    5.0                      396.0           29.99
     4   10.0                      403.1           29.99
     8    0.0                      593.3           29.93
     8    2.0                      592.4           29.92
     8    5.0                      595.3           29.95
     8   10.0                      594.5           30.00
    16    0.0                      757.2           29.94
    16    2.0                      757.6           29.99
    16    5.0                      757.5           29.93
    16   10.0                      749.1           29.99
    32    0.0                      742.0           29.93
    32    2.0                      741.0           29.95
    32    5.0                      743.2           29.97
    32   10.0                      736.9           30.00
en iyi: bmax = 16, D = 2.0 ms, lambda = 758 istek/s; batch kapalı: 37 istek/s; oran 20.46

=== 7. Canlı asyncio planlayıcısı (gerçek GPU) ve benzetim: aynı varışlar ===
asyncio.sleep(1 ms) gerçek süre: medyan 15.50 ms, en büyük 32.06 ms (Windows zamanlayıcı çözünürlüğü; bu yüzden planlayıcı döngüsü sleep(0) ile yoklar)
  lambda x mu1  bmax  D ms |  canlı p50  p95  ort. batch | ölçülen batch süresi / t(k) | benzetim p50  p95  ort. batch | kalibre benzetim p50  p95
         0.5     1    0 |     10.76   27.10    1.00 | iç  0.82, dış  0.85 |      11.35   32.82    1.00 |            9.63   24.80
         1.5    32    0 |     88.15  256.37    3.14 | iç  1.73, dış  1.76 |      16.23   24.39    1.76 |           27.71   40.66
         1.5    32    2 |    152.85  267.77    5.93 | iç  2.97, dış  2.99 |      16.61   24.78    1.87 |           45.38   67.77
         3.0    32    2 |    136.05  222.90   20.13 | iç  3.31, dış  3.32 |      15.52   22.97    2.91 |           92.55  211.73
         3.0    32    8 |    142.42  229.36   22.06 | iç  3.27, dış  3.29 |      16.06   22.84    3.40 |          115.00  279.78
         5.0    32    0 |    130.76  199.49   28.30 | iç  2.02, dış  2.04 |      15.15   22.91    4.52 |          135.00  205.48

=== 8. Değişken boyutlu girdi: dolgu maliyeti ===
boyut karışımı: 320x320 %50, 480x480 %25, 640x640 %25; batch = 8; her denemede 64 istek, 2000 deneme
beklenen dolgu israfı (alan oranı): geliş sırasında 46.0%, boyuta göre gruplanınca 7.1%
ölçüm (8 istek: 4 adet 320x320 + 4 adet 640x640):
  hepsi 640x640'a doldurulup tek batch (B=8): 10.577 ms
  boyuta göre iki batch (4 x 320 + 4 x 640):  16.953 ms  (4x320: 8.523, 4x640: 8.430)
  B= 8: t(640x640) = 11.411 ms, t(320x320) = 8.387 ms, oran 1.36  (alan oranı 4,00)
  B=32: t(640x640) = 36.096 ms, t(320x320) = 11.719 ms, oran 3.08  (alan oranı 4,00)
  32 istek (16 x 320 + 16 x 640): hepsi 640'a doldurulur, tek batch 35.764 ms; iki kovaya ayrılır 27.011 ms (16x640: 17.951, 16x320: 9.060)
  hesap israfı kuramı: dolguda 4x320 parçası 4 kat fazla alan taşır; 8x640x640 = 3 276 800 piksel, yararlı = 4x640x640 + 4x320x320 = 2 048 000 piksel, israf %37.5

PNG: 0020_tb_verim.png 0020_p95_tarama.png 0020_mm1.png
GPU kullanılan (bütün süreçler, bitişte): 3609 MiB; torch tepe: 188 MiB
```

#### Çıktıyı oku

- **1. bölüm:** tablo, elle hesapla aynı (*B* = 4: 1000 istek/s, oran 0,500; *B* = 32: 1777,8). Dinamik batch izi [4, 2, 1] ve gecikmeler [6,5; 5,5; 4,5; 4,0; 6,0; 5,0; 5,5], elle bulunanla birebir aynı.
- **2. bölüm (ölçüm):** *B* = 1'de 11,347 ms (88 istek/s); *B* = 16'da 17,267 ms, 926,6 istek/s; *B* = 32'de 35,921 ms, 890,8 istek/s. Verim *B* = 1'den *B* = 32'ye 10,1 kat arttı ama tepe *B* = 16'dadır; 24 ve 32'de artmıyor. Tüm noktalara doğru uydurma zayıf: *R*² = 0,882. Neden: küçük *B*'de (*B* ≤ 6) süre 8-15 ms bandında, *B* ile düzenli artmıyor (*B* = 2'de 14,8 ms, *B* = 3'te 8,9 ms). Bu bölgede çağrı süresi hesaptan çok çekirdek başlatma ve CPU zamanına bağlı; makinede yüzlerce başka süreç koşuyor, ölçüm gürültülü (*B* = 1 için p95 18,2 ms). *B* ≥ 8 için doğru iyi uyuyor: *R*² = 0,990, *t*₀ = 2,18 ms, *c* = 1,038 ms/istek, doyma verimi 1/*c* = 963 istek/s (ölçülen tepe 927). Yani *t*₀ + *cB* modeli bu GPU'da yalnız doyma bölgesinde geçerli; küçük *B*'de model yerine ölçülen eğri kullanılır (`tfn` bunu yapar).
- **Ölçümün tekrarlanabilirliği.** Aynı betiğin önceki bir koşusunda *t*(1) = 7,9 ms çıktı (bu koşuda 11,3 ms). Makine paylaşımlıdır; *t*(1) ±%40 oynadı. Bu yüzden "batch kapalıya göre kaç kat" gibi oranlar *t*(1)'e çok duyarlıdır (aşağıda 6. bölüm).
- **3. bölüm:** benzetilen *W*, *W* = 1/(*μ* − *λ*)'dan en çok %4,2 sapıyor (*ρ* = 0,9); diğer *ρ* için %1,3'ü aşmıyor. *ρ* büyüdükçe örnek ortalaması yavaş yakınsar (ardışık gecikmeler birbirine bağlıdır), bu yüzden sapma *ρ* ile büyür; 1 milyon istek yetmedi. p95 kuramı ln 20·*W* benzetimle uyumlu: *ρ* = 0,5'te 59,91 ve 59,74 ms; *ρ* = 0,9'da 299,57 ve 287,75 ms. Little yasası *L* = *λW* sütunu *ρ*/(1 − *ρ*) ile aynı (0,429; 1,000; 9,000).
- **4. bölüm:** aynı *ρ* = 0,8'de Poisson varışta ortalama bekleme 22,6 ms (p95 86,6 ms). Tek kamerada bekleme 0, p95 = hizmet süresi 11,3 ms. Kamera sayısı arttıkça değişim katsayısı 0'dan 0,995'e, bekleme 0'dan 18,8 ms'ye çıkıyor ve Poisson değerine yaklaşıyor (64 kamerada hâlâ altında: 18,8 ± 8,6 ms). Faz çekilişleri arasındaki standart sapma büyük: aynı *N* için şanslı ve şanssız faz dizilimi vardır. Tek bir çekilişle sonuç çıkarmak yanıltır (ilk denemede tek çekilişle 64 kameranın beklemesi Poisson'dan büyük çıktı; 30 çekilişin ortalaması bunu düzeltti).
- **5. bölüm:** *λ* = 0,5*μ*₁'de *D* yalnız gecikme ekliyor: *D* = 8 ms'de p50 11,35'ten 19,35 ms'ye çıkıyor, ortalama batch 1,11'den 1,37'ye, p95 22,7'den 23,2'ye. Verim değişmiyor (44,0 istek/s: yük batch'ten bağımsız taşınıyor). *λ* ≥ 1,5*μ*₁'de *D* neredeyse etkisiz (p95 ±0,5 ms), çünkü sunucu meşgulken kuyruk zaten birikiyor: ortalama batch *D* = 0'da 1,77 / 2,92 / 4,55. Dinamik batch'in asıl kazancı pencereden değil bu doğal birikimden geliyor. Bunu *B*ₘₐₓ = 1 ile karşılaştır: *λ* = 0,5*μ*₁'de batch kapalıyken p95 34,3 ms; açıkken (*D* = 0) 22,7 ms.
- **Sabit nokta (Bölüm 4).** Ölçülen *t*(*B*) eğrisiyle sayısal sabit nokta 1,00 / 1,91 / 2,28 / 3,73; benzetimdeki ortalama 1,11 / 1,77 / 2,92 / 4,55. Sıra ve büyüklük doğru, yüksek yükte ∼ %20 düşük (Poisson değişimi ortalamayı büyütür; kuram buna bakmıyor). Çözümlü formül *λt*₀/(1 − *λc*) (0,10 ... 1,77) bu GPU için *kullanışsız*: doğru *B* ≥ 8'e uydurulmuştu, gerçek batch'ler 1-5 aralığında kaldı. Formül yalnız *t*(*B*)'nin doğrusal olduğu bölgede geçerlidir.
- **Tercih edilen boyutlar:** *λ* = 5*μ*₁, *D* = 4 ms. Tercih yokken p95 22,94 ms. `{8}`: 23,41 ms. `{4, 16}`: 31,90 ms ve ortalama batch 4,60'tan 3,92'ye düşüyor: 5-15 istek biriktiğinde kural batch'i 4'e indirip kalanı geride bırakıyor. Triton belgesinin "çoğu model için önerilmez" uyarısı burada ölçüldü.
- **6. bölüm:** *p*95 ≤ 30 ms için taşınabilen en büyük *λ*: batch kapalı 37 istek/s; *B*ₘₐₓ = 4: 396; 8: 593; 16: 757; 32: 742. En iyi *B*ₘₐₓ = 16, *D* = 2 ms: 758 istek/s. *D* ve *B*ₘₐₓ = 16/32 farkı %2 içinde (ikili aramanın ve benzetimin gürültüsü); bu yüzden "en iyi" yapılandırmayı tek nokta saymak yerine plato olarak oku: *B*ₘₐₓ ≥ 16, *D* ≤ 5 ms. *B*ₘₐₓ = 32 hafifçe düşük: tek batch'in süresi 35,9 ms bütçeyi (30 ms) zaten aşıyor. Kural: *t*(*B*ₘₐₓ) bütçenin altında kalmalı. Oran 20,5; ama *t*(1)'in önceki koşudaki 7,9 ms değeriyle aynı hesap 9,9 kat veriyor. Oranı *t*(1)'e güvenerek değil, kendi ölçümünle tekrar ederek ver.
- **7. bölüm (canlı ve benzetim):** `asyncio.sleep(0,001)` gerçekte 15,5 ms sürdü (Windows zamanlayıcı çözünürlüğü). Bu yüzden döngü `sleep(0)` ile yoklar. Düşük yükte (0,5*μ*₁, *B*ₘₐₓ = 1) canlı ve benzetim yakın: p50 10,76 ve 11,35 ms; p95 27,10 ve 32,82 ms. Yüksek yükte **uyuşmuyor**: 1,5*μ*₁'de canlı p50 88 ms, benzetim 16 ms; canlı ortalama batch 3,14, benzetim 1,76. Betik, iş parçacığı içinde ölçülen batch süresini *t*(*k*) ile karşılaştırır: oran 0,82 (düşük yük) ile 3,3 (3*μ*₁) arasında. Yani canlı süreçte GPU çağrısı, tek başına ölçülenden 2-3 kat yavaş. Bu fark olmadan benzetim tutuyor (düşük yükte); fark varken kalibre edilmiş benzetim de (sabit çarpanla) tutmuyor, çünkü çarpan yükle değişiyor. Nedenini ayırt edecek ölçüm yapılmadı. Olası neden: yoklayan olay döngüsü iş parçacığı CPU ve GIL için ONNX Runtime'ın Python tarafı ile yarışıyor, makine de paylaşımlı. **Sonuç:** benzetimci, tahminin dayandığı *t*(*B*)'nin gerçek sunucuda da geçerli olduğu ölçüldükten sonra güvenilir; planlayıcı dil çalışma zamanı (burada Python) *t*(*B*)'ye ek yük bindirebilir. Triton'un C++ planlayıcısı bu yüzden vardır; Ders 0022 aynı karşılaştırmayı Triton'da yapar.
- **8. bölüm (dolgu):** kuram: 64 isteği geliş sırasıyla 8'lik batch'lere bölünce hesaplanan alanın %46,0'ı boşa gider; boyuta göre sıralayınca %7,1. Ölçüm: *B* = 8'de 640×640 ve 320×320 süreleri 11,41 ve 8,39 ms (oran 1,36; alan oranı 4): küçük batch'te GPU hesap sınırlı değil, süre alanla orantılı artmıyor. Sonuç: dört 320 + dört 640 isteği tek batch'te doldurmak 10,58 ms; ikiye bölmek 16,95 ms; *doldurmak daha hızlı*. *B* = 32'de oran 3,08 (alana yaklaştı): 16 + 16 istek tek batch'te doldurulunca 35,76 ms, iki kovaya bölününce 27,01 ms (%24 kazanç). Dolgu maliyeti GPU hesap sınırlıyken (büyük batch) gerçektir; küçük batch'te ikinci bir batch'in sabit yükü dolgudan pahalıdır.
- **Bellek:** ONNX Runtime GPU bellek sınırı 4 GiB'a kondu; betik bitişinde sürücü tüm süreçler için 3609 MiB kullanım gösterdi (başka oturumların payı dahil; kendi payım ayrı ölçülmedi). 6 GB sınırının altında.

![YOLO11n t(B) ve verim eğrisi](gorsel/k1-sek-04.png)

*Şekil 4. YOLO11n, ONNX Runtime CUDA, 640×640: ölçülen *t*(*B*) (sol) ve verim (sağ). Kesikli doğru *B* ≥ 8 uydurması (*t*₀ = 2,18 ms, *c* = 1,038 ms). Küçük *B*'de ölçüm doğrudan uzaklaşır; verim *B* = 16'da tepe yapıp yatay kalır.*

![Bekleme penceresi taramasında p95 gecikme ve verim](gorsel/k1-sek-05.png)

*Şekil 5. Dinamik batch benzetimi, *B*ₘₐₓ = 32, Poisson varış. Sol: p95 gecikme (log), *D* ile hemen hemen düz. Sağ: verim *λ* ile aynı (sistem kararlı olduğu sürece verim varış hızına eşittir); *D* onu değiştirmez.*

![M/M/1 gecikmesi, kuram ve benzetim](gorsel/k1-sek-06.png)

*Şekil 6. M/M/1 ortalama gecikmesi: çizgi 1/(*μ* − *λ*), noktalar 1 milyon istekli benzetim (*μ* = 100 istek/s). *ρ* = 0,9'daki nokta çizginin hafifçe altında (%4,2); büyük *ρ*'da örnek ortalaması yavaş yakınsar.*

#### Triton eşlemesi (çalıştırılmadı)

Bu bölüm yalnız metindir. Docker ve Triton bu makinede yok; aşağıdaki yapılandırma **çalıştırılmadı** ve alan adları Ders 0021'de belgeden doğrulanacaktır. Benzetimcinin parametreleri ile Triton'un anahtarları (batcher belgesi, adres Kaynak bölümünde):

- *B*ₘₐₓ ↔ `max_batch_size`
- *D* ↔ `dynamic_batching { max_queue_delay_microseconds: ... }` (mikrosaniye; 2 ms = 2000)
- `tercih` ↔ `preferred_batch_size: [ ... ]`

```
# model deposu: yolo11n/config.pbtxt + yolo11n/1/model.onnx   (ÇALIŞTIRILMADI)
name: "yolo11n"
backend: "onnxruntime"
max_batch_size: 16
input [ { name: "goruntu"  data_type: TYPE_FP32  dims: [ 3, 640, 640 ] } ]
output [ { name: "cikti"   data_type: TYPE_FP32  dims: [ 84, 8400 ] } ]
dynamic_batching {
  max_queue_delay_microseconds: 2000
}
```

Seçimin dayanağı bu dersin ölçümleri: *B*ₘₐₓ = 16 (tepe verim; 32'de tek batch 30 ms bütçeyi aşıyor), *D* = 2 ms (plato içinde, küçük), tercih edilen boyut yok (ölçümde zarar verdi).

### Sık yapılan hatalar

**Hata 1: Ortalama gecikmeye bakıp bütçe koymak.** Belirti: ortalama 100 ms, ama kullanıcıların yirmide biri 300 ms'den fazla bekliyor. Neden: M/M/1'de gecikme üsteldir, p95 = 2,996 *W* (Bölüm 5). Benzetimde *ρ* = 0,9 için ortalama 95,8 ms, p95 287,8 ms çıktı. Düzeltme: bütçeyi p95 ya da p99 üzerinden koy; gecikmeyi histogramla sakla.

**Hata 2: Kullanım oranını %90'ın üstüne planlamak.** Belirti: ortalama yük kapasitenin altında, ama gecikme dakikalar içinde fırlıyor. Neden: *W* = (1/*μ*)/(1 − *ρ*): *ρ* = 0,9'da hizmet süresinin 10 katı, 0,99'da 100 katı. Düzeltme: *ρ*'yu 0,6-0,7'de tut; bütçeden geri hesapla (Alıştırma 1: *μ* = 50, p95 ≤ 100 ms için *ρ* yalnız 0,40).

**Hata 3: Bekleme penceresini her zaman yararlı sanmak.** Belirti: *D* arttırıldı, p50 yükseldi, verim değişmedi. Neden: sunucu meşgulken kuyruk zaten birikir; *D* yalnız sunucu *boşken* işe yarar. Bu derste *λ* = 0,5*μ*₁'de *D* = 8 ms p50'yi 11,35'ten 19,35 ms'ye çıkardı, verimi (44,0 istek/s) değiştirmedi. Düzeltme: *D*'yi taramadan koyma; *D* = 0 ile başla ve p95 bütçesi altında *D*'nin kazandırdığını ölç.

**Hata 4: Her şekil için ısınmadan ölçmek.** Belirti: ilk çağrılar sonraki çağrılardan yavaş; ölçüm medyanı ve p95 bozulur. Neden: dinamik şekilde yeni bir *B* ilk kez görülünce çalışma zamanı o şekil için hazırlık yapabilir (bu derste ayrıca ölçülmedi). Düzeltme: her *B* için önce birkaç çağrı yap, sonra ölç (kod: `olc` 5 ısınma; canlı bölümde 1'den 32'ye 3'er çağrı). Not: ısıtma, bu makinede canlı planlayıcı ile benzetim arasındaki yüksek yük farkını gidermedi (Çıktıyı oku, 7. bölüm); ilk denemede (yalnız *B* = 1 ısıtılmıştı) canlı p50 171 ms, benzetim 11 ms idi; ısıtma ve GIL ayarından sonra 88 ve 16 ms.

**Hata 5: asyncio.sleep ile milisaniye zamanlamak.** Belirti: 1 ms beklemesi istenen döngü 15 ms'de bir uyanıyor; planlayıcı ve istek üreteci sistematik gecikir. Neden: Windows zamanlayıcı çözünürlüğü; ölçüldü: `asyncio.sleep(0,001)` gerçekte medyan 15,5 ms. Düzeltme: milisaniye altı süre gereken yerde `sleep(0)` ile yokla (CPU harcar) ya da zamanlayıcı çözünürlüğünü yükselt; ölçümde zamanlanmış varıştan say, böylece gecikmiş üretim ölçümü saklamaz.

**Hata 6: Dolguyu her zaman pahalı ya da her zaman bedava saymak.** Belirti: boyuta göre kova kurdun, verim düştü; ya da hiç kova kurmadın, GPU aşırı hesaplıyor. Neden: dolgu israfı kuramda %37,5'ti. Ölçümde *B* = 8 için tek doldurulmuş batch 10,58 ms, iki kova 16,95 ms (doldurmak daha hızlı); *B* = 32 için 35,76 ms ve 27,01 ms (kova daha hızlı). Düzeltme: kovalamayı ancak batch'ler hesap sınırlı bölgede kalıyorsa (yeterince büyük) kullan; kendi eğrinde *t*(*B*, *a*)'yı iki boyutta ölç.

**Hata 7: max\_batch\_size'ı belleğe göre seçmek.** Belirti: batch büyütüldü, verim arttı sandın, ama p95 bütçesi bozuldu. Neden: verim *B* = 16'dan sonra artmadı (926,6 istek/s, 884,4 ve 890,8), ama *t*(32) = 35,9 ms tek başına 30 ms bütçesini aşıyor. Düzeltme: *B*ₘₐₓ için ölçülen tepeyi ve *t*(*B*ₘₐₓ) ≤ bütçe koşulunu birlikte ara.

**Hata 8: Poisson varsaymak ya da düzenli varsaymak.** Belirti: kapasite planı gerçekten çok geniş ya da çok dar. Neden: aynı *ρ* = 0,8 için tek kamerada bekleme 0, Poisson'da 22,6 ms (ölçüldü). Düzeltme: kayıtlı varışlardan değişim katsayısını ölç; kamera sayısı azsa düzenli, çoksa Poisson'a yakın varsay.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *t*(*B*) = 3 + 0,5*B* ms. *B* = 24 için verim, doyma veriminin kaçıdır?

a) 0,5 (yarısı)

b) 0,8

c) 0,9

d) 0,667

**Soru 2.** M/M/1 sunucusunda *μ* = 200 istek/s, *λ* = 190 istek/s. Ortalama gecikme ve p95 yaklaşık nedir?

a) 5 ms ve 15 ms

b) 100 ms ve 100 ms

c) 50 ms ve 150 ms

d) 100 ms ve 300 ms

**Soru 3.** Sunucu serbest. *B*ₘₐₓ = 8, *D* = 2 ms. İstekler 5; 5,5; 6,5; 8 ms'de gelir (başka istek yok). Batch kaçta ve kaç istekle gider?

a) 5 ms'de, 1 istek

b) 8 ms'de, 4 istek

c) 7 ms'de, 3 istek

d) 7 ms'de, 4 istek

**Soru 4.** *t*(*B*) = 2 + 0,5*B* ms, *λ* = 1,5 istek/ms, *D* = 0, sunucu hep meşgul. Kararlı ortalama batch nedir?

a) 12

b) 3

c) 6

d) Sabit nokta yok

**Soru 5.** Bir batch'te iki 640×640 ve iki 320×320 girdi var; hepsi 640×640'a doldurulur. Hesaplanan piksellerin kaçı boşa gider?

a) %25

b) %37,5

c) %50

d) %62,5

### Kendin yap

1. **p95 bütçesinden hız.** M/M/1 sunucusu, *μ* = 50 istek/s. p95 gecikme 100 ms'yi aşmayacak. En büyük *λ* kaçtır? O *λ*'da *ρ* ve ortalama gecikme nedir? **Cevap:**  p95 = ln 20/(*μ* − *λ*) ≤ 0,1 s ⇒ *μ* − *λ* ≥ 29,96 ⇒ *λ* ≤ 20,04 istek/s. *ρ* = 20,04/50 = 0,401. *W* = 1/29,96 = 33,4 ms (p95'in üçte biri). Sonuç: sunucu kapasitesinin yalnız %40'ı kullanılabilir. Bütçe sıkılaşınca kullanılabilir yük hızla düşer.
2. **Kendi eğrini ölç.** Kodun 2. bölümündeki `olc` ile kendi modelin için *B* ∈ {1, 2, 4, 8, 16, 32} ölç; her *B* için 100 yineleme ve medyan al. Tüm noktalara ve *B* ≥ 8'e doğru uydur; *R*², *t*₀, *c*, `B_(1/2)` hesapla. En büyük batch'i hangi *B*'de keseceğini söyle; verim eğrisi hangi *B*'den sonra düşüyor? **Cevap:**  Adımlar: (1) ONNX'i dinamik batch ile dışa aktar (Ders 0012). (2) Her *B* için 5 ısınma, 100 ölçüm. GPU çağrısını zamanlamadan önce eşzamanla (ONNX Runtime `run_with_iobinding` kendisi bekler; PyTorch'ta `torch.cuda.synchronize()`). (3) *V* = *B*/*t* çiz. (4) En büyük batch'i verimin tepe verdiği *B*'de ya da hemen altında seç; tepeden sonra verim düşüyorsa daha büyük batch yalnız gecikme getirir. Bu dersin YOLO11n ölçümünde tepe *B* = 16'dadır (kodun çıktısına bak); senin modelinde farklı çıkabilir. Kullandığın makinede başka süreçler GPU ve CPU kullanıyorsa sayılar günden güne değişir; ölçümü iki kez al.
3. **`L_q` türet.** M/M/1'de kuyruktaki (hizmette olmayan) ortalama istek sayısı `L_q`'yu iki yoldan bul: (a) `L_q = Σ_(n≥1) (n − 1)π_n`; (b) Little yasası `L_q = λW_q`. İki sonucu karşılaştır. **Cevap:**  (a) `L_q = Σ_(n≥1) (n − 1)(1 − ρ)ρ^n = L − (1 − π_0) = ρ/(1 − ρ) − ρ = ρ^2/(1 − ρ)`, çünkü `Σ_(n≥1) π_n = 1 − π_0 = ρ`. (b) `W_q = ρ/(μ − λ)` ve *λ* = *ρμ*: `λW_q = ρμ·ρ/(μ(1 − ρ)) = ρ^2/(1 − ρ)`. İkisi aynıdır. Sayı örneği: *ρ* = 0,9 için `L_q = 0,81/0,1 = 8,1` istek kuyrukta bekler.

**Medium yazısı fikri.** Başlık: "Dinamik batch'in iki ayarı: ne zaman işe yarar, ne zaman yalnız gecikme ekler". Üç şekil: (1) Şekil 1 gibi *t*(*B*) ve verim; (2) *W* = 1/(*μ* − *λ*) patlaması; (3) (*B*ₘₐₓ, *D*) taramasında p95 bütçesi altında en büyük *λ*.

## Konu 2: Triton Inference Server ile model sunumu

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0020).** Dinamik batch kuralında en büyük batch boyutu *B*ₘₐₓ ve bekleme penceresi *D* ne yapar?

**Soru 2 (Ders 0014).** TensorRT'de optimizasyon profili (min, opt, max) neden gerekir?

**Soru 3.** Little yasası nedir?

### Neden gerekli

Ders 0020'de dinamik batch planlayıcısını kendimiz yazdık. Üretimde bu planlayıcıyı, HTTP ve gRPC uç noktalarını, model sürümlerini, ölçüm uç noktasını ve birden çok modelin ardışık çalışmasını her projede yeniden yazmak istemezsin. Triton Inference Server bunları hazır verir. Sen yalnız bir model deposu ve her model için bir `config.pbtxt` yazarsın.

- **Hazır planlayıcı:** dinamik batch, örnek grupları, kuyruk ilkeleri.
- **Çok arka uç:** TensorRT, ONNX Runtime, PyTorch, Python. Aynı sunucuda karışık modeller.
- **Ölçülebilirlik:** Prometheus ölçüm uç noktası ve `perf_analyzer` ile hazır yük aracı.

Ad uyarısı: NVIDIA bu ürünü sonradan NVIDIA Dynamo-Triton adıyla da anıyor (müfredat notu: Mart 2025). Okuduğum belge sayfalarında (batcher, model\_configuration, metrics, ensemble\_models) bu ad geçmiyor; yeniden adlandırmayı doğrulamadım. Triton Inference Server, OpenAI'ın "Triton" GPU çekirdek diliyle (`triton.jit`) ilgisizdir. Bu derste her "Triton" sunucuyu ifade eder. LLM sunumu Aşama 7, Ders 0016'dadır.

**Bu makinede ne var.** Docker ve Triton sunucusu yok; `tritonclient` kurulu değil. Bu yüzden: (1) model deposunu betik kurar ve `config.pbtxt` dosyalarını küçük bir çözücüyle ONNX ve TensorRT planına karşı **denetler**; (2) planlayıcı Python'da (Ders 0020) ve GPU'da ONNX Runtime ile ölçülür; (3) `config.pbtxt`, `model.py`, gRPC istemcisi, `perf_analyzer` komutu ve LitServe kodu **yalnız metindir, çalıştırılmadı** (Python sözdizimi dışında). Sunucu açılsaydı port 8100 ve üstü kullanılırdı; 8000, 1984, 8554, 8555 bu makinede yasak.

### Sezgi

Triton'u bir *posta merkezi* gibi düşün. Ön kapı (HTTP, gRPC) paketi alır. Sıralama bandı (kuyruk ve dinamik batcher) paketleri koliye doldurur: ya koli dolunca ya da ilk paket *D* süre bekleyince. İşçi (örnek) kolinin tamamını makineye (GPU) verir. Makine tek ise işçi sayısını artırmak yalnız makinenin *boşta kaldığı* aralıkları doldurur. Topluluk ise paketin birden çok makineden art arda geçmesini tarif eden bir güzergâh kâğıdıdır.

![Model deposu ve bir isteğin Triton içindeki yolu](gorsel/k2-sek-01.png)

*Şekil 1. Model deposu düzeni (sol) ve bir isteğin yolu (sağ). Her model bir dizindir; sürüm klasörü sayıdır (`1/`). Dinamik batcher kuyruğun başında durur; `instance_group` aynı modelin kaç kopyasının GPU'da çalıştığını belirler.*

Kapalı döngü sezgisi (`perf_analyzer` böyle çalışır): *C* istemci var; her biri yanıtı alınca hemen yeni istek yollar. Sistemdeki istek sayısı sabit *C*'dir. Bu yüzden *C* küçükken sunucu kuyruğu hiçbir zaman *B*ₘₐₓ'a ulaşamaz ve batch boyutu *C*'nin kendisi olur. Bekleme penceresi *D* bu durumda yalnız gecikme ekler; çünkü başka kimse gelemez. Bunu Bölüm 3'te türetip Şekil 3'te ölçeceğiz.

### Matematik: adım adım

**Gösterim.** *B*: batch boyutu; *B*ₘₐₓ: `max_batch_size`; *t*(*B*): *B* istekli batch'in hesap süresi; *D*: `max_queue_delay_microseconds` (saniyeye çevrilmiş); *C*: eşzamanlılık (kapalı döngüde istemci sayısı); *X*: verim (istek/s); *R*: bir isteğin ortalama uçtan uca süresi; *n*: örnek sayısı (`instance_group` `count`).

#### Bölüm 1. Model deposu ve `config.pbtxt` kuralları

![Türetme kartı: Bölüm 1. Model deposu ve config.pbtxt kuralları](gorsel/k2-tur-01.png)

*Türetme kartı: Bölüm 1. Model deposu ve config.pbtxt kuralları (adımlar numaralı).*

#### Bölüm 2. Dinamik batcher kuralı (Ders 0020'den)

![Türetme kartı: Bölüm 2. Dinamik batcher kuralı (Ders 0020'den)](gorsel/k2-tur-02.png)

*Türetme kartı: Bölüm 2. Dinamik batcher kuralı (Ders 0020'den) (adımlar numaralı).*

#### Bölüm 3. Kapalı döngü: Little yasası ve kararlı hâl

![Türetme kartı: Bölüm 3. Kapalı döngü: Little yasası ve kararlı hâl](gorsel/k2-tur-03.png)

*Türetme kartı: Bölüm 3. Kapalı döngü: Little yasası ve kararlı hâl (adımlar numaralı, sonuç kutusu en altta).*

#### Bölüm 4. Örnek grubu: neden bazen ×2, bazen ×1

![Türetme kartı: Bölüm 4. Örnek grubu: neden bazen ×2, bazen ×1](gorsel/k2-tur-04.png)

*Türetme kartı: Bölüm 4. Örnek grubu: neden bazen ×2, bazen ×1 (adımlar numaralı).*

#### Bölüm 5. Topluluk, iş mantığı betiği ve ön/son işleme

![Türetme kartı: Bölüm 5. Topluluk, iş mantığı betiği ve ön/son işleme](gorsel/k2-tur-05.png)

*Türetme kartı: Bölüm 5. Topluluk, iş mantığı betiği ve ön/son işleme (adımlar numaralı).*

#### Bölüm 6. İstemci: yük boyutu ve kopya

![Türetme kartı: Bölüm 6. İstemci: yük boyutu ve kopya](gorsel/k2-tur-06.png)

*Türetme kartı: Bölüm 6. İstemci: yük boyutu ve kopya (adımlar numaralı).*

#### Bölüm 7. Ölçüm: `perf_analyzer`, `model_analyzer`, Prometheus

![Türetme kartı: Bölüm 7. Ölçüm: perf_analyzer, model_analyzer, Prometheus](gorsel/k2-tur-07.png)

*Türetme kartı: Bölüm 7. Ölçüm: perf\_analyzer, model\_analyzer, Prometheus (adımlar numaralı).*

#### Bölüm 8. Python sunum çatıları

1. Triton ağır, ayrı bir süreçtir; modeli sunucuya *koyarsın*. LitServe, BentoML, Ray Serve ise Python kodunun içinde modeli *çağıran* çatılardır.
2. LitServe 0.2.19 paketini indirip kaynağını okudum (sunucuyu çalıştırmadım: `zmq` kurulu değil ve yerel sunucu açmak yasak kapsamında). Doğrulanan: `LitAPI` yöntemleri `setup`, `decode_request`, `batch`, `predict`, `unbatch`, `encode_response`; `LitAPI(max_batch_size=..., batch_timeout=...)`; `LitServer(..., accelerator="cuda", workers_per_device=...)`; `batch_timeout` saniye cinsinden, varsayılan 0.0.
3. BentoML ve Ray Serve için belge okumadım; tablodaki hücreler genel bilgidir ve işaretlidir.

![Tablo](gorsel/k2-tab-01.png)

Karar kuralı: tek model, hızlı prototip, Python içi ön işleme → hafif çatı. Birden çok model ve arka uç, hazır ölçüm uç noktası, tek GPU'da çok örnek → Triton. Bu kural ölçüme değil okumaya dayanır.

### Elle örnek

Model: *t*(*B*) = 2 + 0,5*B* ms (öğretmek için seçildi; ölçüm değil), *B*ₘₐₓ = 16. Kod aynı sayıları üretir (çıktı 1. bölüm).

#### Adım 1: *C* = 4, *D* = 0

*C* ≤ *B*ₘₐₓ: *k* = 4, *t*(4) = 2 + 2 = 4 ms. *R* = 0 + 4 = 4 ms. *X* = 4/4 ms = 1 istek/ms = 1000 istek/s. Little: *C*/*X* = 4/1000 s = 4 ms. ✓.

#### Adım 2: *C* = 4, *D* = 2 ms

Kuyruk 4 istek, *B*ₘₐₓ = 16'ya ulaşmaz; sunucu 2 ms bekler. *R* = 2 + 4 = 6 ms. *X* = 4/6 istek/ms = 666,7 istek/s. Pencere verimi 1000'den 666,7'ye indirdi (−%33,3).

#### Adım 3: *C* = 16, *D* = 0

*t*(16) = 2 + 8 = 10 ms. *R* = 10 ms, *X* = 16/10 = 1,6 istek/ms = 1600 istek/s. Kuyruk payı 1 − 16/16 = 0.

#### Adım 4: *C* = 32, *D* fark etmez

Kuyrukta 32 istek; *k* = 16, *t* = 10 ms. *X* = 1600 istek/s. Little: *R* = 32/1600 = 0,02 s = 20 ms. Bölüm 3'ün formülü: *C* *t*/*B*ₘₐₓ = 32·10/16 = 20 ms ✓. İstek önce bir batch'in bitmesini (10 ms) bekler, sonra kendi batch'i 10 ms çalışır: 10 + 10 = 20 ms; kuyruk payı 1/2. *D* = 2 ms yazsan da sonuç aynı (kod: *C* = 32, *D* = 2: 20,00 ms).

#### Adım 5: `dims` kuralı

ONNX girdisi (batch, 3, *h*, *w*), yapılandırma `max_batch_size = 16`, `dims = [3, 640, 640]`. Tam şekil [−1] + [3, 640, 640] = [−1, 3, 640, 640]: ONNX'in (batch, 3, *h*, *w*) şekline uyar (*h*, *w* dinamik, 640 ile çakışır). Bir istek 3·640·640·4 = 4 915 200 bayt.

#### Adım 6: örnek grubu

*B* = 4, *a* = 2 ms, *g* = 2 ms (varsayım). *X*₁ = 4/4 ms = 1000 istek/s. *n* = 2: min(2·1000, 4/2 ms) = min(2000, 2000) = 2000 (×2). *n* = 3: min(3000, 2000) = 2000: üçüncü örnek GPU tavanına çarpar, kazandırmaz. *g* = 8 ms olsaydı (*a* = 2): *X*₁ = 4/10 = 400; *X*₂ = min(800, 500) = 500 (×1,25).

#### Adım 7: sayaçlardan okuma

`inference_count` 960, `exec_count` 120 → ortalama batch 960/120 = 8. Kuyruk toplamı 1 924 067 *μ*s /960 = 2004 *μ*s = 2,00 ms: *D* = 2 ms'ye eşit; Bölüm 3, Durum 1 (`C = 8 < 16`) bunu öngörür (çıktı 7. bölüm).

### Kod: sıfırdan ve doğrulama

Dosya: `asama-8/kod/0021_triton_model_sunumu.py`. Çalıştırma: `asama-8\.venv-gpu\Scripts\python.exe -X utf8 araclar\gpu_calistir.py asama-8\.venv-gpu\Scripts\python.exe -X utf8 asama-8\kod\0021_triton_model_sunumu.py > asama-8\kod\cikti\0021_cikti.txt`. GPU kullanır (kilit ve bellek kapısı `gpu_calistir.py`'de); tek çalıştırma 10 dakikanın altında (GPU kuyruğunda beklemek hariç; TensorRT planı derlemesi 43 s). Tohum sabit. Ortam: Python 3.12, torch 2.15.0+cu132, onnx 1.23.2, onnxruntime-gpu 1.32.0, TensorRT 11.5.0.63, OpenCV (bus.jpg için), RTX 5070 Ti. ONNX modeli Ders 0020'nin dışa aktardığı `0020_yolo11n.onnx` (YOLO11n; *B*, *h*, *w* dinamik); betik onu model deposuna kopyalar. Geçici dosyalar `asama-8/.denetim/0021_yap/` altında. Ders 0020 kodu bir betiktir ve içe aktarılınca baştan sona koşar (dakikalar sürer), bu yüzden içe aktarılamadı; aynı `IOBinding` ölçüm yöntemi ve aynı kural yeniden yazıldı. Kapalı döngü benzetimi (`simule_kapali`) ve iki kurallı açık döngü benzetimi (`simule_acik`) bu derste yeni.

- `pbtxt_oku`: protobuf metin biçiminin alt kümesini (alan, iç ileti, liste) çözen 40 satırlık çözücü. Her alan liste döner.
- `letterbox`, `sonisleme`: gerçek ön işleme (kenar rengi 114, RGB, 0-1) ve son işleme (güven eşiği 0,25, NMS 0,45; özgün koordinata geri dönüş). `model.py` metni `letterbox`'ı `inspect.getsource` ile alır: ders metni ile çalıştırılan kod aynıdır.
- `simule_kapali(C, bmax, D, tfn)`: Bölüm 3'ün benzetimi.
- `canli_kapali`: GPU'da gerçek kapalı döngü: *C* istemci eş yordamı, *n* örnek işçisi (her biri kendi ONNX Runtime oturumu), Triton kuralı.
- `simule_acik(..., kural)`: Triton ve LitServe bekleme kuralları (Bölüm 2, adım 3).

```
"""Ders 0021 — Triton Inference Server ile model sunumu.

Triton sunucusu bu makinede yok (Docker yok). Bu betik:
  1. Elle örnek: kapalı döngü (eşzamanlılık C) için dinamik batch sayıları.
  2. Model deposu kurar (ONNX Runtime modeli, TensorRT planı, Python arka uçlu ön/son işleme, topluluk),
     config.pbtxt dosyalarını okuyup ONNX/TensorRT ile tutarlılığını denetler (küçük pbtxt çözücü).
  3. t(B): ONNX Runtime CUDA ve TensorRT planı, aynı YOLO11n.
  4. Örnek grubu (instance_group): 1 ve 2 ONNX Runtime oturumu aynı GPU'da eşzamanlı.
  5. Topluluk DAG'ı (ön işleme -> YOLO -> son işleme) süreç içinde çalıştırılır; aşama süreleri.
  6. İstemci yükü: JSON ile ikili gönderim boyutu ve süresi; gRPC istemci metni (çalıştırılmadı).
  7. perf_analyzer eşdeğeri: kapalı döngü eşzamanlılık taraması, canlı (GPU) ve benzetim; Prometheus sayaçları.
  8. LitServe kuralı (kaynak koddan) ile Triton kuralının açık döngüde benzetimle karşılaştırması.
  9. Şekiller.
Triton ve LitServe sunucusu çalıştırılmadı; çalıştırılmayan her şey çıktıda öyle işaretlidir.
Çalıştırma (cwd = ml-yol-haritasi):
  asama-8/.venv-gpu/Scripts/python.exe -X utf8 araclar/gpu_calistir.py asama-8/.venv-gpu/Scripts/python.exe -X utf8 asama-8/kod/0021_triton_model_sunumu.py > asama-8/kod/cikti/0021_cikti.txt
"""
import asyncio
import inspect
import json
import re
import shutil
import sys
import threading
import time
import warnings
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
torch.manual_seed(0)
rng = np.random.default_rng(0)

KOD = Path(__file__).resolve().parent
KOK = KOD.parent                                   # asama-8
CIKTI = KOD / "cikti"
GECICI = KOK / ".denetim" / "0021_yap"
DEPO = GECICI / "model_repo"
ONNX_KAYNAK = KOK / ".denetim" / "0020_yolo11n.onnx"      # Ders 0020 dışa aktarması (B, H, W dinamik)
RESIM = KOK / ".venv-gpu/Lib/site-packages/ultralytics/assets/bus.jpg"
GECICI.mkdir(parents=True, exist_ok=True)
CIKTI.mkdir(exist_ok=True)
BMAX = 16
YAZ = print


def pct(x, q):
    return float(np.percentile(x, q))


# ------------------------------------------------------------------ pbtxt çözücü (protobuf metin biçiminin alt kümesi)
def pbtxt_oku(metin):
    """config.pbtxt -> {alan: [değer, ...]}; her alan liste; iç ileti sözlüktür; sıralı sayılar sayıya çevrilir."""
    tok = re.findall(r'"[^"]*"|-?\d+(?:\.\d+)?|[A-Za-z_][A-Za-z_0-9]*|[{}\[\]:,]', re.sub(r"#.*", "", metin))
    konum = [0]

    def deger():
        t = tok[konum[0]]
        if t == "{":
            konum[0] += 1
            m = mesaj("}")
            konum[0] += 1
            return [m]
        if t == "[":
            konum[0] += 1
            cikis = []
            while tok[konum[0]] != "]":
                if tok[konum[0]] == ",":
                    konum[0] += 1
                    continue
                cikis.extend(deger())
            konum[0] += 1
            return cikis
        konum[0] += 1
        if t.startswith('"'):
            return [t[1:-1]]
        if re.fullmatch(r"-?\d+", t):
            return [int(t)]
        return [t]

    def mesaj(bitis):
        d = {}
        while konum[0] < len(tok) and tok[konum[0]] != bitis:
            ad = tok[konum[0]]
            konum[0] += 1
            if tok[konum[0]] == ":":
                konum[0] += 1
            d.setdefault(ad, []).extend(deger())
        return d

    return mesaj(None)


def ilk(d, ad, varsayilan=None):
    return d[ad][0] if ad in d else varsayilan


# ------------------------------------------------------------------ yapılandırma ve ön/son işleme metinleri
CONFIG_ORT = """name: "yolo11n"
backend: "onnxruntime"
max_batch_size: 16
input [ { name: "goruntu"  data_type: TYPE_FP32  dims: [ 3, 640, 640 ] } ]
output [ { name: "cikti"   data_type: TYPE_FP32  dims: [ 84, 8400 ] } ]
instance_group [ { count: 2  kind: KIND_GPU  gpus: [ 0 ] } ]
dynamic_batching { max_queue_delay_microseconds: 2000 }
"""
CONFIG_TRT = """name: "yolo11n_trt"
platform: "tensorrt_plan"
max_batch_size: 16
input [ { name: "goruntu"  data_type: TYPE_FP32  dims: [ 3, 640, 640 ] } ]
output [ { name: "cikti"   data_type: TYPE_FP32  dims: [ 84, 8400 ] } ]
instance_group [ { count: 1  kind: KIND_GPU } ]
dynamic_batching { max_queue_delay_microseconds: 2000 }
"""
CONFIG_ON = """name: "yolo_on"
backend: "python"
max_batch_size: 8
input [ { name: "HAM_JPEG"  data_type: TYPE_UINT8  dims: [ -1 ] } ]
output [
  { name: "GORUNTU_ON"  data_type: TYPE_FP32  dims: [ 3, 640, 640 ] },
  { name: "OLCEK_PAD"   data_type: TYPE_FP32  dims: [ 4 ] }
]
instance_group [ { count: 2  kind: KIND_CPU } ]
"""
CONFIG_SON = """name: "yolo_son"
backend: "python"
max_batch_size: 8
input [
  { name: "CIKTI_HAM"  data_type: TYPE_FP32  dims: [ 84, 8400 ] },
  { name: "OLCEK_PAD"  data_type: TYPE_FP32  dims: [ 4 ] }
]
output [ { name: "TESPIT"  data_type: TYPE_FP32  dims: [ -1, 6 ] } ]
instance_group [ { count: 2  kind: KIND_CPU } ]
"""
CONFIG_HAT = """name: "yolo_hat"
platform: "ensemble"
max_batch_size: 8
input [ { name: "JPEG"  data_type: TYPE_UINT8  dims: [ -1 ] } ]
output [ { name: "TESPIT"  data_type: TYPE_FP32  dims: [ -1, 6 ] } ]
ensemble_scheduling {
  step [
    { model_name: "yolo_on"  model_version: -1
      input_map  { key: "HAM_JPEG"   value: "JPEG" }
      output_map { key: "GORUNTU_ON" value: "goruntu_tensor" }
      output_map { key: "OLCEK_PAD"  value: "olcek_pad" } },
    { model_name: "yolo11n"  model_version: -1
      input_map  { key: "goruntu"    value: "goruntu_tensor" }
      output_map { key: "cikti"      value: "cikti_ham" } },
    { model_name: "yolo_son"  model_version: -1
      input_map  { key: "CIKTI_HAM"  value: "cikti_ham" }
      input_map  { key: "OLCEK_PAD"  value: "olcek_pad" }
      output_map { key: "TESPIT"     value: "TESPIT" } }
  ]
}
"""


def letterbox(img, boy=640):
    """BGR görüntü -> (1x3xboy x boy FP32 RGB 0-1, [oran, pad_x, pad_y, 0]); kenar rengi 114."""
    h, w = img.shape[:2]
    oran = boy / max(h, w)
    nh, nw = round(h * oran), round(w * oran)
    kucuk = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    tuval = np.full((boy, boy, 3), 114, np.uint8)
    py, px = (boy - nh) // 2, (boy - nw) // 2
    tuval[py:py + nh, px:px + nw] = kucuk
    x = tuval[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.ascontiguousarray(x), np.array([oran, px, py, 0], np.float32)


def sonisleme(cikti, olcek_pad, guven=0.25, iou=0.45):
    """(84, 8400) ham çıktı -> (n, 6) [x1, y1, x2, y2, skor, sınıf] özgün görüntü koordinatlarında."""
    kutu = cikti[:4].T
    skor = cikti[4:].max(0)
    sinif = cikti[4:].argmax(0)
    ok = skor > guven
    kutu, skor, sinif = kutu[ok], skor[ok], sinif[ok]
    xy = np.stack([kutu[:, 0] - kutu[:, 2] / 2, kutu[:, 1] - kutu[:, 3] / 2, kutu[:, 2], kutu[:, 3]], 1)
    sec = cv2.dnn.NMSBoxes(xy.tolist(), skor.tolist(), guven, iou)
    sec = np.array(sec, int).reshape(-1)
    oran, px, py = olcek_pad[:3]
    x1 = (xy[sec, 0] - px) / oran
    y1 = (xy[sec, 1] - py) / oran
    x2 = (xy[sec, 0] + xy[sec, 2] - px) / oran
    y2 = (xy[sec, 1] + xy[sec, 3] - py) / oran
    return np.stack([x1, y1, x2, y2, skor[sec], sinif[sec]], 1).astype(np.float32)


MODEL_PY_ON = '''import json
import cv2
import numpy as np
import triton_python_backend_utils as pb_utils

''' + inspect.getsource(letterbox) + '''

class TritonPythonModel:
    def initialize(self, args):
        self.cfg = json.loads(args["model_config"])

    def execute(self, requests):
        yanitlar = []
        for istek in requests:
            jpeg = pb_utils.get_input_tensor_by_name(istek, "HAM_JPEG").as_numpy()   # (n, bayt)
            xs, ops = zip(*[letterbox(cv2.imdecode(j.astype(np.uint8), cv2.IMREAD_COLOR)) for j in jpeg])
            yanitlar.append(pb_utils.InferenceResponse(output_tensors=[
                pb_utils.Tensor("GORUNTU_ON", np.stack(xs)),
                pb_utils.Tensor("OLCEK_PAD", np.stack(ops))]))
        return yanitlar

    def finalize(self):
        pass
'''

MODEL_PY_BLS = '''import numpy as np
import triton_python_backend_utils as pb_utils

class TritonPythonModel:
    def execute(self, requests):
        yanitlar = []
        for istek in requests:
            x = pb_utils.get_input_tensor_by_name(istek, "GORUNTU_ON")
            alt = pb_utils.InferenceRequest(model_name="yolo11n", requested_output_names=["cikti"], inputs=[
                pb_utils.Tensor("goruntu", x.as_numpy())])
            yanit = alt.exec()                                   # iş mantığı betiği: koşula göre başka model çağrılabilir
            if yanit.has_error():
                raise pb_utils.TritonModelException(yanit.error().message())
            cikti = pb_utils.get_output_tensor_by_name(yanit, "cikti")
            yanitlar.append(pb_utils.InferenceResponse(output_tensors=[pb_utils.Tensor("cikti", cikti.as_numpy())]))
        return yanitlar
'''

ISTEMCI_GRPC = '''import numpy as np
import tritonclient.grpc as grpcclient

istemci = grpcclient.InferenceServerClient(url="localhost:8101")           # sunucu --grpc-port 8101 ile açılmış olmalı
x = np.zeros((1, 3, 640, 640), np.float32)
girdi = grpcclient.InferInput("goruntu", list(x.shape), "FP32")
girdi.set_data_from_numpy(x)
sonuc = istemci.infer("yolo11n", [girdi], outputs=[grpcclient.InferRequestedOutput("cikti")])
print(sonuc.as_numpy("cikti").shape)
'''

LITSERVE_METIN = '''import litserve as ls
import numpy as np
import onnxruntime as ort

class YoloAPI(ls.LitAPI):
    def setup(self, device):
        self.sess = ort.InferenceSession("yolo11n.onnx", providers=["CUDAExecutionProvider"])

    def decode_request(self, request):
        return np.asarray(request["goruntu"], np.float32)               # (3, 640, 640)

    def batch(self, inputs):
        return np.stack(inputs)

    def predict(self, x):
        return self.sess.run(None, {"goruntu": x})[0]

    def unbatch(self, output):
        return list(output)

    def encode_response(self, output):
        return {"cikti_sekil": list(output.shape)}

sunucu = ls.LitServer(YoloAPI(max_batch_size=16, batch_timeout=0.002), accelerator="cuda", workers_per_device=2)
sunucu.run(port=8103)
'''

PERF_KOMUT = ("perf_analyzer -m yolo11n -u localhost:8100 -i http --shape goruntu:3,640,640 "
              "--concurrency-range 1:64:2 --percentile=95 -f yolo11n_tarama.csv")
DOCKER_KOMUT = ("docker run --gpus all -p 8100:8000 -p 8101:8001 -p 8102:8002 -v MODEL_DEPO:/models "
                "nvcr.io/nvidia/tritonserver:SURUM-py3 tritonserver --model-repository=/models")


# ------------------------------------------------------------------ 1. elle örnek: kapalı döngü
def simule_kapali(C, bmax, D, tfn, parti=4000):
    """Kapalı döngü, tek örnek: C istemci, her biri yanıtı alınca hemen yeni istek yollar.
    Sunucu boşalınca kuyruk bmax'tan azsa en eski istek D kadar bekletilir (başka varış olamaz:
    bütün istemciler kuyrukta ya da yeni biten batch'te). Döner: (gecikme dizisi, batch boyutları, bitiş)."""
    q = deque([0.0] * C)
    f = 0.0
    gec, boyut = [], []
    for _ in range(parti):
        s = f if len(q) >= bmax else max(f, q[0] + D)
        k = min(bmax, len(q))
        d = s + tfn(k)
        gec.extend(d - q.popleft() for _ in range(k))
        q.extend([d] * k)
        boyut.append(k)
        f = d
    return np.array(gec), np.array(boyut), f


YAZ("=== 1. Elle örnek: kapalı döngü, t(B) = 2 + 0,5 B ms, B_max = 16 ===")
te = lambda k: (2.0 + 0.5 * k) / 1000
YAZ(" C    D ms   batch   gecikme ms   verim istek/s   C/verim (Little) ms")
for C, D in [(4, 0.0), (4, 2.0), (16, 0.0), (32, 0.0), (32, 2.0)]:
    g, b, f = simule_kapali(C, 16, D / 1000, te)
    X = len(g) / f
    YAZ(f"{C:2d}   {D:4.1f}   {b[-1]:5d}   {1000 * g[-1]:10.2f}   {X:13.1f}   {1000 * C / X:19.2f}")
YAZ("elle: C=4, D=0: batch 4, t=4 ms, verim 1000; D=2: döngü 6 ms, verim 666,7; C=32: batch 16, t=10 ms, verim 1600, gecikme C/X = 20 ms")

# ------------------------------------------------------------------ 2. model deposu
YAZ("\n=== 2. Model deposu ve config.pbtxt denetimi ===")
if DEPO.exists():
    shutil.rmtree(DEPO)
for ad, cfg in [("yolo11n", CONFIG_ORT), ("yolo11n_trt", CONFIG_TRT), ("yolo_on", CONFIG_ON),
                ("yolo_son", CONFIG_SON), ("yolo_hat", CONFIG_HAT)]:
    (DEPO / ad / "1").mkdir(parents=True)
    (DEPO / ad / "config.pbtxt").write_text(cfg, encoding="utf-8")
shutil.copy(ONNX_KAYNAK, DEPO / "yolo11n/1/model.onnx")
(DEPO / "yolo_on/1/model.py").write_text(MODEL_PY_ON, encoding="utf-8")
(DEPO / "yolo_son/1/model.py").write_text("# sonisleme() işlevi betikte: kod/0021_triton_model_sunumu.py\n", encoding="utf-8")
(DEPO / "yolo11n/bls_ornek_model.py.txt").write_text(MODEL_PY_BLS, encoding="utf-8")
for ad, metin in [("MODEL_PY_ON", MODEL_PY_ON), ("MODEL_PY_BLS", MODEL_PY_BLS), ("ISTEMCI_GRPC", ISTEMCI_GRPC),
                  ("LITSERVE_METIN", LITSERVE_METIN)]:
    compile(metin, ad, "exec")                     # yalnız sözdizimi; içe aktarma ve çalıştırma yok
YAZ("model_py_on, model_py_bls, istemci_grpc, litserve_metin: sözdizimi geçerli (derlendi; ÇALIŞTIRILMADI)")
YAZ("depo düzeni:")
for p in sorted(DEPO.rglob("*")):
    if p.is_file() or p.name == "1":
        YAZ("  " + str(p.relative_to(DEPO)).replace("\\", "/") + ("/" if p.is_dir() else f"  ({p.stat().st_size} bayt)"))

TIP = {"TYPE_FP32": 1, "TYPE_UINT8": 2}                       # onnx TensorProto kodları
m = onnx.load(str(DEPO / "yolo11n/1/model.onnx"))
g_in, g_out = m.graph.input[0], m.graph.output[0]


def onnx_sekil(vi):
    return [d.dim_value if d.dim_value else (d.dim_param or "?") for d in vi.type.tensor_type.shape.dim]


YAZ(f"ONNX girdi {g_in.name} {onnx_sekil(g_in)} tip {g_in.type.tensor_type.elem_type}; çıktı {g_out.name} {onnx_sekil(g_out)}")
cfg = pbtxt_oku(CONFIG_ORT)
mb = ilk(cfg, "max_batch_size")
gi, go = cfg["input"][0], cfg["output"][0]
tam_girdi = [-1] + gi["dims"] if mb > 0 else gi["dims"]
YAZ(f"config: max_batch_size={mb}, girdi {ilk(gi, 'name')} dims={gi['dims']} -> tam şekil {tam_girdi}")
hatalar = []
if ilk(gi, "name") != g_in.name or ilk(go, "name") != g_out.name:
    hatalar.append("ad uyuşmuyor")
if TIP[ilk(gi, "data_type")] != g_in.type.tensor_type.elem_type:
    hatalar.append("girdi veri tipi uyuşmuyor")
og = onnx_sekil(g_in)
if len(og) != len(tam_girdi) or any(isinstance(o, int) and o != c for o, c in zip(og, tam_girdi) if c != -1):
    hatalar.append(f"girdi şekli uyuşmuyor {og} / {tam_girdi}")
if mb > 0 and isinstance(og[0], int):
    hatalar.append("max_batch_size > 0 ama ONNX batch ekseni sabit")
YAZ("config.pbtxt - ONNX tutarlılığı:", "TAMAM" if not hatalar else hatalar)
ig = cfg["instance_group"][0]
dyn = cfg["dynamic_batching"][0]
YAZ(f"örnek grubu: count={ilk(ig, 'count')} kind={ilk(ig, 'kind')}; dynamic_batching: max_queue_delay_microseconds={ilk(dyn, 'max_queue_delay_microseconds')} "
    f"-> D = {ilk(dyn, 'max_queue_delay_microseconds') / 1000:.1f} ms; preferred_batch_size yok")
bozuk = CONFIG_ORT.replace("dims: [ 3, 640, 640 ]", "dims: [ 1, 3, 640, 640 ]", 1)
og2 = pbtxt_oku(bozuk)["input"][0]["dims"]
YAZ(f"sınama: dims'e batch ekseni de yazılırsa tam şekil {[-1] + og2}, ONNX {og}: uyuşmaz (betiğin denetimi yakalar; Triton'un tepkisi denenmedi)")

# ------------------------------------------------------------------ ONNX Runtime ve TensorRT yardımcıları
GIRDI = torch.randn(32, 3, 640, 640, device="cuda")
ADI, CADI = g_in.name, g_out.name


def yeni_oturum():
    return ort.InferenceSession(str(DEPO / "yolo11n/1/model.onnx"), providers=[("CUDAExecutionProvider", {
        "gpu_mem_limit": 2 * 2**30, "cudnn_conv_algo_search": "HEURISTIC"})])


def calistir(sess, x):
    io_ = sess.io_binding()
    io_.bind_input(ADI, "cuda", 0, np.float32, tuple(x.shape), x.data_ptr())
    io_.bind_output(CADI, "cuda", 0)
    sess.run_with_iobinding(io_)


def olc(fn, B, n=60):
    for _ in range(5):
        fn(B)
    s = []
    for _ in range(n):
        a = time.perf_counter()
        fn(B)
        s.append(time.perf_counter() - a)
    return np.array(s)


SESS = yeni_oturum()
for k_ in range(1, BMAX + 1):                       # her batch boyutunu ısıt
    for _ in range(2):
        calistir(SESS, GIRDI[:k_])

# ------------------------------------------------------------------ 3. t(B): ONNX Runtime ve TensorRT
YAZ("\n=== 3. t(B): ONNX Runtime CUDA ve TensorRT planı (YOLO11n, 640x640, FP32) ===")
YAZ("ort", ort.__version__, "| torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0))
BLER = [1, 2, 4, 8, 12, 16]
t_ort = {B: olc(lambda b: calistir(SESS, GIRDI[:b].contiguous()), B) for B in BLER}
t_trt, trt_not = {}, ""
try:
    import tensorrt as trt

    class G(trt.ILogger):
        def __init__(self):
            trt.ILogger.__init__(self)

        def log(self, severity, msg):
            pass

    L = G()
    bld = trt.Builder(L)
    net = bld.create_network(0)
    pr = trt.OnnxParser(net, L)
    assert pr.parse_from_file(str(DEPO / "yolo11n/1/model.onnx")), [pr.get_error(i).desc() for i in range(pr.num_errors)]
    c = bld.create_builder_config()
    c.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    p = bld.create_optimization_profile()
    p.set_shape(ADI, (1, 3, 640, 640), (8, 3, 640, 640), (BMAX, 3, 640, 640))
    c.add_optimization_profile(p)
    a = time.perf_counter()
    plan = bld.build_serialized_network(net, c)
    sure_derle = time.perf_counter() - a
    (DEPO / "yolo11n_trt/1/model.plan").write_bytes(bytes(plan))
    eng = trt.Runtime(L).deserialize_cuda_engine(bytes(plan))
    ctx = eng.create_execution_context()
    akis = torch.cuda.Stream()
    ad_in = [eng.get_tensor_name(i) for i in range(eng.num_io_tensors) if eng.get_tensor_mode(eng.get_tensor_name(i)) == trt.TensorIOMode.INPUT][0]
    ad_out = [eng.get_tensor_name(i) for i in range(eng.num_io_tensors) if eng.get_tensor_mode(eng.get_tensor_name(i)) == trt.TensorIOMode.OUTPUT][0]
    pmin, popt, pmax = eng.get_tensor_profile_shape(ad_in, 0)
    YAZ(f"TensorRT {trt.__version__}: plan {len(bytes(plan)) / 2**20:.1f} MiB, derleme {sure_derle:.0f} s, girdi {ad_in}, çıktı {ad_out}, profil min/opt/max = {tuple(pmin)} / {tuple(popt)} / {tuple(pmax)}")
    Y = {B: torch.empty((B, 84, 8400), device="cuda") for B in BLER}

    def trt_calistir(B):
        ctx.set_input_shape(ad_in, (B, 3, 640, 640))
        ctx.set_tensor_address(ad_in, GIRDI.data_ptr())
        ctx.set_tensor_address(ad_out, Y[B].data_ptr())
        assert ctx.execute_async_v3(akis.cuda_stream)
        akis.synchronize()

    t_trt = {B: olc(trt_calistir, B) for B in BLER}
    # config.pbtxt - plan tutarlılığı
    cfg_t = pbtxt_oku(CONFIG_TRT)
    ok_t = (ilk(cfg_t["input"][0], "name") == ad_in and ilk(cfg_t["output"][0], "name") == ad_out
            and ilk(cfg_t, "max_batch_size") <= pmax[0] and ilk(cfg_t, "platform") == "tensorrt_plan")
    YAZ("config.pbtxt (tensorrt_plan) - plan tutarlılığı (ad, max_batch_size <= profil üst sınırı):", "TAMAM" if ok_t else "UYUŞMUYOR")
except Exception as e:
    trt_not = f"{type(e).__name__}: {str(e)[:200]}"
    YAZ("TensorRT adımı başarısız:", trt_not)
YAZ(" B   ORT medyan ms   ORT p95 ms   ORT verim   TRT medyan ms   TRT p95 ms   TRT verim   TRT/ORT süre")
for B in BLER:
    o = t_ort[B]
    if t_trt:
        r = t_trt[B]
        YAZ(f"{B:2d}   {1000 * np.median(o):12.3f}   {1000 * pct(o, 95):10.3f}   {B / np.median(o):9.1f}   "
            f"{1000 * np.median(r):13.3f}   {1000 * pct(r, 95):10.3f}   {B / np.median(r):9.1f}   {np.median(r) / np.median(o):12.2f}")
    else:
        YAZ(f"{B:2d}   {1000 * np.median(o):12.3f}   {1000 * pct(o, 95):10.3f}   {B / np.median(o):9.1f}")
Bs = np.array(BLER, float)
Ts = np.array([np.median(t_ort[b]) for b in BLER])


def tfn(k):
    return float(np.interp(k, Bs, Ts))


# ------------------------------------------------------------------ 4. örnek grubu
YAZ("\n=== 4. Örnek grubu: aynı GPU'da 1 ve 2 ONNX Runtime oturumu (Triton instance_group count) ===")


def esz_verim(B, n_ornek, sure=2.0):
    oturum = [yeni_oturum() for _ in range(n_ornek)]
    x = GIRDI[:B].contiguous()
    for s in oturum:
        for _ in range(5):
            calistir(s, x)
    sayac = [0] * n_ornek
    dur = threading.Event()

    def is_(j):
        while not dur.is_set():
            calistir(oturum[j], x)
            sayac[j] += 1

    ipler = [threading.Thread(target=is_, args=(j,)) for j in range(n_ornek)]
    a = time.perf_counter()
    for t in ipler:
        t.start()
    time.sleep(sure)
    dur.set()
    for t in ipler:
        t.join()
    gecen = time.perf_counter() - a
    return sum(sayac) * B / gecen, [1000 * gecen / max(s, 1) for s in sayac]


YAZ(" B   1 örnek istek/s   2 örnek istek/s   oran   2 örnekte örnek başına batch süresi ms")
inst_sonuc = {}
for B in (1, 4, 8, 16):
    v1, _ = esz_verim(B, 1)
    v2, ms2 = esz_verim(B, 2)
    inst_sonuc[B] = (v1, v2)
    YAZ(f"{B:2d}   {v1:15.1f}   {v2:16.1f}   {v2 / v1:4.2f}   {ms2[0]:.2f} ve {ms2[1]:.2f}")

# ------------------------------------------------------------------ 5. topluluk DAG'ı (süreç içi)
YAZ("\n=== 5. Topluluk (ensemble): DAG denetimi ve süreç içi çalıştırma ===")
hat = pbtxt_oku(CONFIG_HAT)
adimlar = hat["ensemble_scheduling"][0]["step"]
modeller = {ad: pbtxt_oku((DEPO / ad / "config.pbtxt").read_text(encoding="utf-8")) for ad in ("yolo_on", "yolo11n", "yolo_son")}
hat_girdi = {ilk(g, "name") for g in hat["input"]}
hat_cikti = {ilk(g, "name") for g in hat["output"]}
hatalar2 = []
for a_ in adimlar:
    cfg_m = modeller[ilk(a_, "model_name")]
    m_in = {ilk(g, "name") for g in cfg_m["input"]}
    m_out = {ilk(g, "name") for g in cfg_m["output"]}
    if {ilk(i, "key") for i in a_.get("input_map", [])} != m_in:
        hatalar2.append(f"{ilk(a_, 'model_name')}: girdi anahtarları model girdileriyle uyuşmuyor")
    if not {ilk(i, "key") for i in a_.get("output_map", [])} <= m_out:
        hatalar2.append(f"{ilk(a_, 'model_name')}: çıktı anahtarı modelde yok")
hazir = set(hat_girdi)
sira, kalan = [], list(adimlar)
while kalan:
    uygun = [a_ for a_ in kalan if {ilk(i, "value") for i in a_["input_map"]} <= hazir]
    if not uygun:
        hatalar2.append("döngü ya da bağlanmamış tensör")
        break
    for a_ in uygun:
        sira.append(ilk(a_, "model_name"))
        hazir |= {ilk(i, "value") for i in a_["output_map"]}
        kalan.remove(a_)
if not hat_cikti <= hazir:
    hatalar2.append("topluluk çıktısı üretilmiyor")
YAZ("topluluk adımları, topolojik sıra:", " -> ".join(sira), "| denetim:", "TAMAM" if not hatalar2 else hatalar2)

jpeg = np.frombuffer(RESIM.read_bytes(), np.uint8)
SESS2 = SESS


def f_on(d):
    x, op = letterbox(cv2.imdecode(d["HAM_JPEG"], cv2.IMREAD_COLOR))
    return {"GORUNTU_ON": x[None], "OLCEK_PAD": op}


def f_yolo(d):
    x = torch.from_numpy(d["goruntu"]).cuda()
    return {"cikti": ort_cikti(SESS2, x)}


def ort_cikti(sess, x):
    return sess.run([CADI], {ADI: x.cpu().numpy()})[0]


def f_son(d):
    return {"TESPIT": sonisleme(d["CIKTI_HAM"][0], d["OLCEK_PAD"])}


KAYIT = {"yolo_on": f_on, "yolo11n": f_yolo, "yolo_son": f_son}


def hat_calistir(jpeg_bayt, sure=None):
    tens = {"JPEG": jpeg_bayt}
    for ad in sira:
        a_ = next(s for s in adimlar if ilk(s, "model_name") == ad)
        girdi = {ilk(i, "key"): tens[ilk(i, "value")] for i in a_["input_map"]}
        t = time.perf_counter()
        cikis = KAYIT[ad](girdi)
        if sure is not None:
            sure[ad] = sure.get(ad, []) + [time.perf_counter() - t]
        for i in a_["output_map"]:
            tens[ilk(i, "value")] = cikis[ilk(i, "key")]
    return tens["TESPIT"]


for _ in range(3):
    hat_calistir(jpeg)
sureler = {}
for _ in range(30):
    det = hat_calistir(jpeg, sureler)
x_dogrudan, op = letterbox(cv2.imdecode(jpeg, cv2.IMREAD_COLOR))
ham = ort_cikti(SESS, torch.from_numpy(x_dogrudan[None]).cuda())
det2 = sonisleme(ham[0], op)
YAZ(f"bus.jpg: topluluk çıktısı {det.shape}, doğrudan çağrı {det2.shape}, aynı mı: {np.array_equal(det, det2)}")
sinif_say = {int(c): int((det[:, 5] == c).sum()) for c in np.unique(det[:, 5])}
YAZ(f"algılanan sınıf kimlikleri ve sayıları (COCO: 0 kişi, 5 otobüs): {sinif_say}; en yüksek skor {det[:, 4].max():.3f}")
for ad in sira:
    YAZ(f"  aşama {ad:9s}: medyan {1000 * np.median(sureler[ad]):7.3f} ms   p95 {1000 * pct(sureler[ad], 95):7.3f} ms")
tum = np.sum([sureler[a_] for a_ in sira], 0)
YAZ(f"  toplam (aşamalar toplamı): medyan {1000 * np.median(tum):.3f} ms, p95 {1000 * pct(tum, 95):.3f} ms; ön + son işleme payı {100 * (1 - np.median(sureler['yolo11n']) / np.median(tum)):.1f} %")
YAZ("not: ölçüm süreç içi, B=1; Triton'da her aşama arasında tensör aktarımı ve zamanlayıcı ek süre koyar (ölçülmedi).")

# ------------------------------------------------------------------ 6. istemci yükü
YAZ("\n=== 6. İstemci: yük boyutu ve kopya maliyeti (B=1, 3x640x640 FP32) ===")
x1 = GIRDI[:1].cpu().numpy()
bayt = x1.nbytes
YAZ(f"ikili yük: {bayt} bayt = 3 x 640 x 640 x 4 = {3 * 640 * 640 * 4}")
ts, js = [], []
for _ in range(3):
    a = time.perf_counter()
    s = json.dumps(x1.tolist())
    ts.append(time.perf_counter() - a)
YAZ(f"JSON metni: {len(s)} bayt ({len(s) / bayt:.2f} kat); json.dumps(tolist) medyan {1000 * np.median(ts):.1f} ms")
tb, tk = [], []
for _ in range(50):
    a = time.perf_counter()
    b_ = x1.tobytes()
    tb.append(time.perf_counter() - a)
    a = time.perf_counter()
    y_ = np.copy(x1)
    tk.append(time.perf_counter() - a)
YAZ(f"ikili: tobytes medyan {1000 * np.median(tb):.3f} ms; bellekte kopya (np.copy) medyan {1000 * np.median(tk):.3f} ms")
YAZ(f"istemci tarafı JSON/ikili süre oranı: {np.median(ts) / np.median(tb):.0f}")
YAZ("gRPC istemcisi (tritonclient.grpc) ve sunucu başlatma komutu metin olarak derste; Triton ve tritonclient bu makinede yok: ÇALIŞTIRILMADI.")

# ------------------------------------------------------------------ 7. kapalı döngü tarama
YAZ("\n=== 7. Eşzamanlılık taraması (perf_analyzer eşdeğeri): kapalı döngü, B_max = 16 ===")
YAZ("perf_analyzer komutu (ÇALIŞTIRILMADI):", PERF_KOMUT)
sys.setswitchinterval(1e-4)


async def canli_kapali(C, bmax, D, n_ornek, sure=2.0, atla=0.4):
    oturum = [SESS] + [yeni_oturum() for _ in range(n_ornek - 1)]
    for s in oturum[1:]:
        for k_ in (1, 4, 8, 16):
            calistir(s, GIRDI[:k_])
    yur = asyncio.get_running_loop()
    bekleyen = []
    kayit = []                                     # (gelis, batch_basi, bitis, k, hesap)
    bas = time.perf_counter()
    bitis = bas + sure
    aktif = [C]

    async def istemci():
        while time.perf_counter() < bitis:
            f = yur.create_future()
            bekleyen.append((time.perf_counter(), f))
            await f
        aktif[0] -= 1

    def hesapla(s, k):
        a = time.perf_counter()
        calistir(s, GIRDI[:k])
        return time.perf_counter() - a

    async def isci(j):
        while True:
            while True:
                n = len(bekleyen)
                if aktif[0] == 0 and n == 0:
                    return
                if n >= bmax or (n > 0 and time.perf_counter() >= bekleyen[0][0] + D):
                    break
                await asyncio.sleep(0)
            grup = bekleyen[:bmax]
            del bekleyen[:bmax]
            ta = time.perf_counter()
            ic = await yur.run_in_executor(None, hesapla, oturum[j], len(grup))
            tb_ = time.perf_counter()
            for t_g, f in grup:
                kayit.append((t_g, ta, tb_, len(grup), ic))
                f.set_result(None)

    await asyncio.gather(*[istemci() for _ in range(C)], *[isci(j) for j in range(n_ornek)])
    k = np.array(kayit)
    k = k[k[:, 0] >= bas + atla]
    pencere = bitis - (bas + atla)
    return k, pencere


def ozet(k, pencere):
    gec = k[:, 2] - k[:, 0]
    return dict(p50=1000 * pct(gec, 50), p95=1000 * pct(gec, 95), verim=len(k) / pencere,
                ort_batch=float(np.mean(k[:, 3])), kuyruk=float(np.mean(k[:, 1] - k[:, 0])),
                hesap=float(np.mean(k[:, 4])), n=len(k), batch_say=len(set(k[:, 1])))


CS = [1, 2, 4, 8, 16, 32, 64]
AYAR = [("Triton kuralı, D=0, 1 örnek", 0.0, 1), ("Triton kuralı, D=2 ms, 1 örnek", 2e-3, 1), ("Triton kuralı, D=0, 2 örnek", 0.0, 2)]
canli = {}
sim = {}
ornek_k = None
YAZ("                              C |  canlı p50  p95 ms  istek/s  ort.batch  kuyruk/toplam |  benzetim p50  p95 ms  istek/s  ort.batch")
for ad, D, ni in AYAR:
    YAZ(f"-- {ad}")
    for C in CS:
        k, pen = asyncio.run(canli_kapali(C, BMAX, D, ni))
        o = ozet(k, pen)
        canli[(ad, C)] = o
        if ni == 1:
            gs, bs, f = simule_kapali(C, BMAX, D, tfn, 6000)
            sim[(ad, C)] = dict(p50=1000 * pct(gs, 50), p95=1000 * pct(gs, 95), verim=len(gs) / f, ort_batch=float(np.mean(bs)))
            s_ = sim[(ad, C)]
            ss = f"{s_['p50']:13.2f}  {s_['p95']:6.2f}  {s_['verim']:7.1f}  {s_['ort_batch']:9.2f}"
        else:
            ss = "      (benzetim yalnız 1 örnek)"
        YAZ(f"{'':28s}{C:3d} | {o['p50']:10.2f}  {o['p95']:6.2f}  {o['verim']:7.1f}  {o['ort_batch']:9.2f}  {o['kuyruk'] / (o['kuyruk'] + o['hesap']):13.3f} | {ss}")
        if ni == 1 and D == 2e-3 and C == 8:
            ornek_k = (k, pen)

k, pen = ornek_k
YAZ("\nPrometheus metin biçimi, canlı koşunun (D=2 ms, C=8) sayaçlarından üretildi; adlar Triton belgesindeki adlardır, değerler bu betiğin sayaçlarıdır (Triton ÇALIŞTIRILMADI):")
YAZ(f'nv_inference_count{{model="yolo11n",version="1"}} {len(k)}')
YAZ(f'nv_inference_exec_count{{model="yolo11n",version="1"}} {len(set(k[:, 1]))}')
YAZ(f'nv_inference_queue_duration_us{{model="yolo11n",version="1"}} {int(1e6 * np.sum(k[:, 1] - k[:, 0]))}')
YAZ(f'nv_inference_compute_infer_duration_us{{model="yolo11n",version="1"}} {int(1e6 * np.sum(k[:, 4]))}')
YAZ(f"türetilen: istek başına kuyruk {1000 * np.mean(k[:, 1] - k[:, 0]):.2f} ms, hesap {1000 * np.mean(k[:, 4]):.2f} ms; ortalama batch = inference_count / exec_count = {len(k) / len(set(k[:, 1])):.2f}")

# ------------------------------------------------------------------ 8. LitServe kuralı ve Triton kuralı (açık döngü, benzetim)
YAZ("\n=== 8. Bekleme kuralı: Triton ve LitServe 0.2.19 (açık döngü, Poisson, benzetim) ===")
YAZ("LitServe 0.2.19 paketi indirildi, kaynak okundu (litserve/loops/base.py, collate_requests); sunucu ÇALIŞTIRILMADI (zmq yok, yerel sunucu açılmadı).")
YAZ("kural farkı: Triton, bekleme süresini EN ESKİ İSTEĞİN varışından sayar; LitServe, toplama döngüsüne GİRİŞTEN sayar ve süre dolana dek (ya da batch dolana dek) toplar.")


def simule_acik(arr, bmax, D, tfn, kural):
    n = len(arr)
    bitis = np.empty(n)
    bas, f = 0, 0.0
    while bas < n:
        a0 = arr[bas]
        dolu = arr[bas + bmax - 1] if bas + bmax - 1 < n else np.inf
        if kural == "triton":
            s = max(f, a0) if D == 0 else max(f, min(dolu, a0 + D))
            s = max(s, a0)
        else:                                          # litserve: pencere f'de açılır, D'lik dilimlerle ilerler
            if D == 0:
                s = max(f, a0)
            else:
                kapan = f + D * max(1, int(np.ceil((a0 - f) / D - 1e-12)))
                s = max(f, min(dolu, kapan))
        k = min(bmax, np.searchsorted(arr, s, side="right") - bas)
        d = s + tfn(k)
        bitis[bas:bas + k] = d
        bas += k
        f = d
    return bitis - arr


t1 = tfn(1)
YAZ(f"t(1) = {1000 * t1:.2f} ms; lambda = kat x 1/t(1); D = 2 ms; B_max = 16; 40000 istek")
YAZ("kat   kural      p50 ms   p95 ms   ortalama ms")
acik = {}
for kat in (0.1, 0.3, 0.6, 1.2):
    arr = np.cumsum(rng.exponential(t1 / kat, 40000))
    for kural, D in (("triton", 0.0), ("triton", 2e-3), ("litserve", 2e-3)):
        gg = 1000 * simule_acik(arr, BMAX, D, tfn, kural)
        acik[(kat, kural, D)] = (pct(gg, 50), pct(gg, 95), gg.mean())
        YAZ(f"{kat:3.1f}   {kural:8s} D={1000 * D:.0f}  {pct(gg, 50):7.2f}  {pct(gg, 95):7.2f}  {gg.mean():10.2f}")
YAZ("not: yalnız benzetim; iki kuralın canlı ölçümü yok (LitServe sunucusu çalıştırılmadı).")

# ------------------------------------------------------------------ 9. şekiller
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
for (ad, D, ni), ren in zip(AYAR, ("C0", "C1", "C2")):
    ax[0].plot(CS, [canli[(ad, C)]["p95"] for C in CS], "o-", color=ren, label=ad)
    ax[1].plot(CS, [canli[(ad, C)]["verim"] for C in CS], "o-", color=ren, label=ad)
    if ni == 1:
        ax[0].plot(CS, [sim[(ad, C)]["p95"] for C in CS], "--", color=ren, alpha=.6)
        ax[1].plot(CS, [sim[(ad, C)]["verim"] for C in CS], "--", color=ren, alpha=.6)
for a in ax[:2]:
    a.set_xscale("log", base=2)
    a.set_xlabel("eşzamanlılık C")
    a.grid(alpha=.3)
ax[0].set_yscale("log")
ax[0].set_ylabel("p95 gecikme (ms)")
ax[1].set_ylabel("verim (istek/s)")
ax[0].set_title("çizgi: canlı, kesikli: benzetim")
ax[0].legend(fontsize=7)
ax[2].plot(BLER, [1000 * np.median(t_ort[b]) for b in BLER], "o-", label="ONNX Runtime CUDA")
if t_trt:
    ax[2].plot(BLER, [1000 * np.median(t_trt[b]) for b in BLER], "s-", label="TensorRT planı")
ax[2].set_xlabel("batch B")
ax[2].set_ylabel("medyan t(B) (ms)")
ax[2].grid(alpha=.3)
ax[2].legend()
fig.tight_layout()
fig.savefig(CIKTI / "0021_es_zamanli.png", dpi=110)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
bb = list(inst_sonuc)
x = np.arange(len(bb))
ax[0].bar(x - .2, [inst_sonuc[b][0] for b in bb], .4, label="1 örnek")
ax[0].bar(x + .2, [inst_sonuc[b][1] for b in bb], .4, label="2 örnek")
ax[0].set_xticks(x, [f"B={b}" for b in bb])
ax[0].set_ylabel("istek/s")
ax[0].legend()
ax[0].set_title("örnek grubu")
adlar = [a_ for a_ in sira]
ax[1].bar(adlar, [1000 * np.median(sureler[a_]) for a_ in adlar])
ax[1].set_ylabel("medyan süre (ms)")
ax[1].set_title("topluluk aşamaları (B=1)")
fig.tight_layout()
fig.savefig(CIKTI / "0021_ornek_grubu.png", dpi=110)
plt.close(fig)
YAZ("\nPNG: 0021_es_zamanli.png 0021_ornek_grubu.png")
YAZ(f"GPU bellek: torch tepe {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB (ORT ve TensorRT kendi havuzlarını ayrıca kullanır)")
```

**Çalıştırılmadı olarak işaretli metinler.** Aşağıdaki dosyalar betik tarafından yazıldı ve yalnız Python sözdizimi `compile` ile denendi (`config.pbtxt` dosyaları ayrıca `pbtxt_oku` ile okunup modele karşı denetlendi; Triton onları yüklemedi).

`yolo11n/config.pbtxt` (ONNX Runtime, iki örnek, *D* = 2 ms):

```
name: "yolo11n"
backend: "onnxruntime"
max_batch_size: 16
input [ { name: "goruntu"  data_type: TYPE_FP32  dims: [ 3, 640, 640 ] } ]
output [ { name: "cikti"   data_type: TYPE_FP32  dims: [ 84, 8400 ] } ]
instance_group [ { count: 2  kind: KIND_GPU  gpus: [ 0 ] } ]
dynamic_batching { max_queue_delay_microseconds: 2000 }
```

`yolo11n_trt/config.pbtxt` (TensorRT planı; plan `1/model.plan`, betik derledi):

```
name: "yolo11n_trt"
platform: "tensorrt_plan"
max_batch_size: 16
input [ { name: "goruntu"  data_type: TYPE_FP32  dims: [ 3, 640, 640 ] } ]
output [ { name: "cikti"   data_type: TYPE_FP32  dims: [ 84, 8400 ] } ]
instance_group [ { count: 1  kind: KIND_GPU } ]
dynamic_batching { max_queue_delay_microseconds: 2000 }
```

`yolo_on/config.pbtxt` ve `yolo_son/config.pbtxt` (Python arka uç; CPU örnekleri):

```
name: "yolo_on"
backend: "python"
max_batch_size: 8
input [ { name: "HAM_JPEG"  data_type: TYPE_UINT8  dims: [ -1 ] } ]
output [
  { name: "GORUNTU_ON"  data_type: TYPE_FP32  dims: [ 3, 640, 640 ] },
  { name: "OLCEK_PAD"   data_type: TYPE_FP32  dims: [ 4 ] }
]
instance_group [ { count: 2  kind: KIND_CPU } ]
```

```
name: "yolo_son"
backend: "python"
max_batch_size: 8
input [
  { name: "CIKTI_HAM"  data_type: TYPE_FP32  dims: [ 84, 8400 ] },
  { name: "OLCEK_PAD"  data_type: TYPE_FP32  dims: [ 4 ] }
]
output [ { name: "TESPIT"  data_type: TYPE_FP32  dims: [ -1, 6 ] } ]
instance_group [ { count: 2  kind: KIND_CPU } ]
```

`yolo_hat/config.pbtxt` (topluluk):

```
name: "yolo_hat"
platform: "ensemble"
max_batch_size: 8
input [ { name: "JPEG"  data_type: TYPE_UINT8  dims: [ -1 ] } ]
output [ { name: "TESPIT"  data_type: TYPE_FP32  dims: [ -1, 6 ] } ]
ensemble_scheduling {
  step [
    { model_name: "yolo_on"  model_version: -1
      input_map  { key: "HAM_JPEG"   value: "JPEG" }
      output_map { key: "GORUNTU_ON" value: "goruntu_tensor" }
      output_map { key: "OLCEK_PAD"  value: "olcek_pad" } },
    { model_name: "yolo11n"  model_version: -1
      input_map  { key: "goruntu"    value: "goruntu_tensor" }
      output_map { key: "cikti"      value: "cikti_ham" } },
    { model_name: "yolo_son"  model_version: -1
      input_map  { key: "CIKTI_HAM"  value: "cikti_ham" }
      input_map  { key: "OLCEK_PAD"  value: "olcek_pad" }
      output_map { key: "TESPIT"     value: "TESPIT" } }
  ]
}
```

`yolo_on/1/model.py` (Python arka uç; `triton_python_backend_utils` bu makinede yok):

```
import json
import cv2
import numpy as np
import triton_python_backend_utils as pb_utils

def letterbox(img, boy=640):
    """BGR görüntü -> (1x3xboy x boy FP32 RGB 0-1, [oran, pad_x, pad_y, 0]); kenar rengi 114."""
    h, w = img.shape[:2]
    oran = boy / max(h, w)
    nh, nw = round(h * oran), round(w * oran)
    kucuk = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    tuval = np.full((boy, boy, 3), 114, np.uint8)
    py, px = (boy - nh) // 2, (boy - nw) // 2
    tuval[py:py + nh, px:px + nw] = kucuk
    x = tuval[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
    return np.ascontiguousarray(x), np.array([oran, px, py, 0], np.float32)


class TritonPythonModel:
    def initialize(self, args):
        self.cfg = json.loads(args["model_config"])

    def execute(self, requests):
        yanitlar = []
        for istek in requests:
            jpeg = pb_utils.get_input_tensor_by_name(istek, "HAM_JPEG").as_numpy()   # (n, bayt)
            xs, ops = zip(*[letterbox(cv2.imdecode(j.astype(np.uint8), cv2.IMREAD_COLOR)) for j in jpeg])
            yanitlar.append(pb_utils.InferenceResponse(output_tensors=[
                pb_utils.Tensor("GORUNTU_ON", np.stack(xs)),
                pb_utils.Tensor("OLCEK_PAD", np.stack(ops))]))
        return yanitlar

    def finalize(self):
        pass
```

İş mantığı betiği örneği (BLS; yalnız metin):

```
import numpy as np
import triton_python_backend_utils as pb_utils

class TritonPythonModel:
    def execute(self, requests):
        yanitlar = []
        for istek in requests:
            x = pb_utils.get_input_tensor_by_name(istek, "GORUNTU_ON")
            alt = pb_utils.InferenceRequest(model_name="yolo11n", requested_output_names=["cikti"], inputs=[
                pb_utils.Tensor("goruntu", x.as_numpy())])
            yanit = alt.exec()                                   # iş mantığı betiği: koşula göre başka model çağrılabilir
            if yanit.has_error():
                raise pb_utils.TritonModelException(yanit.error().message())
            cikti = pb_utils.get_output_tensor_by_name(yanit, "cikti")
            yanitlar.append(pb_utils.InferenceResponse(output_tensors=[pb_utils.Tensor("cikti", cikti.as_numpy())]))
        return yanitlar
```

gRPC istemcisi (yalnız metin; sunucu `--grpc-port 8101` ile açılırsa):

```
import numpy as np
import tritonclient.grpc as grpcclient

istemci = grpcclient.InferenceServerClient(url="localhost:8101")           # sunucu --grpc-port 8101 ile açılmış olmalı
x = np.zeros((1, 3, 640, 640), np.float32)
girdi = grpcclient.InferInput("goruntu", list(x.shape), "FP32")
girdi.set_data_from_numpy(x)
sonuc = istemci.infer("yolo11n", [girdi], outputs=[grpcclient.InferRequestedOutput("cikti")])
print(sonuc.as_numpy("cikti").shape)
```

Aynı modelin LitServe ile sunumu (yalnız metin; parametre adları 0.2.19 kaynağından doğrulandı, sunucu çalıştırılmadı):

```
import litserve as ls
import numpy as np
import onnxruntime as ort

class YoloAPI(ls.LitAPI):
    def setup(self, device):
        self.sess = ort.InferenceSession("yolo11n.onnx", providers=["CUDAExecutionProvider"])

    def decode_request(self, request):
        return np.asarray(request["goruntu"], np.float32)               # (3, 640, 640)

    def batch(self, inputs):
        return np.stack(inputs)

    def predict(self, x):
        return self.sess.run(None, {"goruntu": x})[0]

    def unbatch(self, output):
        return list(output)

    def encode_response(self, output):
        return {"cikti_sekil": list(output.shape)}

sunucu = ls.LitServer(YoloAPI(max_batch_size=16, batch_timeout=0.002), accelerator="cuda", workers_per_device=2)
sunucu.run(port=8103)
```

Sunucu başlatma ve yük komutları (çalıştırılmadı; `MODEL_DEPO` ve `SURUM` yer tutucudur, doldurmadım):

```
docker run --gpus all -p 8100:8000 -p 8101:8001 -p 8102:8002 -v MODEL_DEPO:/models nvcr.io/nvidia/tritonserver:SURUM-py3 tritonserver --model-repository=/models
perf_analyzer -m yolo11n -u localhost:8100 -i http --shape goruntu:3,640,640 --concurrency-range 1:64:2 --percentile=95 -f yolo11n_tarama.csv
```

**Çıktı** (`kod/cikti/0021_cikti.txt`, birebir):

```
=== 1. Elle örnek: kapalı döngü, t(B) = 2 + 0,5 B ms, B_max = 16 ===
 C    D ms   batch   gecikme ms   verim istek/s   C/verim (Little) ms
 4    0.0       4         4.00          1000.0                  4.00
 4    2.0       4         6.00           666.7                  6.00
16    0.0      16        10.00          1600.0                 10.00
32    0.0      16        20.00          1600.0                 20.00
32    2.0      16        20.00          1600.0                 20.00
elle: C=4, D=0: batch 4, t=4 ms, verim 1000; D=2: döngü 6 ms, verim 666,7; C=32: batch 16, t=10 ms, verim 1600, gecikme C/X = 20 ms

=== 2. Model deposu ve config.pbtxt denetimi ===
model_py_on, model_py_bls, istemci_grpc, litserve_metin: sözdizimi geçerli (derlendi; ÇALIŞTIRILMADI)
depo düzeni:
  yolo11n/1/
  yolo11n/1/model.onnx  (10574532 bayt)
  yolo11n/bls_ornek_model.py.txt  (890 bayt)
  yolo11n/config.pbtxt  (329 bayt)
  yolo11n_trt/1/
  yolo11n_trt/config.pbtxt  (323 bayt)
  yolo_hat/1/
  yolo_hat/config.pbtxt  (862 bayt)
  yolo_on/1/
  yolo_on/1/model.py  (1366 bayt)
  yolo_on/config.pbtxt  (319 bayt)
  yolo_son/1/
  yolo_son/1/model.py  (64 bayt)
  yolo_son/config.pbtxt  (315 bayt)
ONNX girdi goruntu ['batch', 3, 'h', 'w'] tip 1; çıktı cikti ['batch', 'Concatcikti_dim_1', 'Concatcikti_dim_2']
config: max_batch_size=16, girdi goruntu dims=[3, 640, 640] -> tam şekil [-1, 3, 640, 640]
config.pbtxt - ONNX tutarlılığı: TAMAM
örnek grubu: count=2 kind=KIND_GPU; dynamic_batching: max_queue_delay_microseconds=2000 -> D = 2.0 ms; preferred_batch_size yok
sınama: dims'e batch ekseni de yazılırsa tam şekil [-1, 1, 3, 640, 640], ONNX ['batch', 3, 'h', 'w']: uyuşmaz (betiğin denetimi yakalar; Triton'un tepkisi denenmedi)

=== 3. t(B): ONNX Runtime CUDA ve TensorRT planı (YOLO11n, 640x640, FP32) ===
ort 1.32.0 | torch 2.15.0+cu132 | GPU: NVIDIA GeForce RTX 5070 Ti
TensorRT 11.5.0.63: plan 11.8 MiB, derleme 43 s, girdi goruntu, çıktı cikti, profil min/opt/max = (1, 3, 640, 640) / (8, 3, 640, 640) / (16, 3, 640, 640)
config.pbtxt (tensorrt_plan) - plan tutarlılığı (ad, max_batch_size <= profil üst sınırı): TAMAM
 B   ORT medyan ms   ORT p95 ms   ORT verim   TRT medyan ms   TRT p95 ms   TRT verim   TRT/ORT süre
 1          9.185       17.167       108.9           5.226        7.350       191.4           0.57
 2         11.211       21.448       178.4           5.179        9.539       386.1           0.46
 4         15.515       21.044       257.8           4.723        7.056       846.9           0.30
 8         15.535       19.369       515.0           6.378        8.500      1254.2           0.41
12         19.046       24.427       630.0           8.118        9.638      1478.2           0.43
16         22.768       28.320       702.7          10.426       11.918      1534.7           0.46

=== 4. Örnek grubu: aynı GPU'da 1 ve 2 ONNX Runtime oturumu (Triton instance_group count) ===
 B   1 örnek istek/s   2 örnek istek/s   oran   2 örnekte örnek başına batch süresi ms
 1              61.1              113.8   1.86   17.49 ve 17.65
 4             263.7              584.2   2.22   13.46 ve 13.93
 8             682.8              870.7   1.28   18.98 ve 17.81
16             886.2              954.9   1.08   34.36 ve 32.70

=== 5. Topluluk (ensemble): DAG denetimi ve süreç içi çalıştırma ===
topluluk adımları, topolojik sıra: yolo_on -> yolo11n -> yolo_son | denetim: TAMAM
bus.jpg: topluluk çıktısı (5, 6), doğrudan çağrı (5, 6), aynı mı: True
algılanan sınıf kimlikleri ve sayıları (COCO: 0 kişi, 5 otobüs): {0: 4, 5: 1}; en yüksek skor 0.939
  aşama yolo_on  : medyan   9.424 ms   p95  12.021 ms
  aşama yolo11n  : medyan  13.114 ms   p95  20.729 ms
  aşama yolo_son : medyan   1.686 ms   p95   2.419 ms
  toplam (aşamalar toplamı): medyan 24.329 ms, p95 31.794 ms; ön + son işleme payı 46.1 %
not: ölçüm süreç içi, B=1; Triton'da her aşama arasında tensör aktarımı ve zamanlayıcı ek süre koyar (ölçülmedi).

=== 6. İstemci: yük boyutu ve kopya maliyeti (B=1, 3x640x640 FP32) ===
ikili yük: 4915200 bayt = 3 x 640 x 640 x 4 = 4915200
JSON metni: 25355680 bayt (5.16 kat); json.dumps(tolist) medyan 445.2 ms
ikili: tobytes medyan 0.773 ms; bellekte kopya (np.copy) medyan 0.760 ms
istemci tarafı JSON/ikili süre oranı: 576
gRPC istemcisi (tritonclient.grpc) ve sunucu başlatma komutu metin olarak derste; Triton ve tritonclient bu makinede yok: ÇALIŞTIRILMADI.

=== 7. Eşzamanlılık taraması (perf_analyzer eşdeğeri): kapalı döngü, B_max = 16 ===
perf_analyzer komutu (ÇALIŞTIRILMADI): perf_analyzer -m yolo11n -u localhost:8100 -i http --shape goruntu:3,640,640 --concurrency-range 1:64:2 --percentile=95 -f yolo11n_tarama.csv
                              C |  canlı p50  p95 ms  istek/s  ort.batch  kuyruk/toplam |  benzetim p50  p95 ms  istek/s  ort.batch
-- Triton kuralı, D=0, 1 örnek
                              1 |       9.04   13.42    106.2       1.00          0.001 |          9.19    9.19    108.9       1.00
                              2 |       8.41   12.77    227.5       2.00          0.001 |         11.21   11.21    178.4       2.00
                              4 |       8.57   15.31    437.5       4.00          0.001 |         15.52   15.52    257.8       4.00
                              8 |      11.58   15.93    670.0       8.00          0.002 |         15.53   15.53    515.0       8.00
                             16 |      17.83   21.64    880.0      16.00          0.001 |         22.77   22.77    702.7      16.00
                             32 |      34.74   38.04    920.0      16.00          0.501 |         45.54   45.54    702.7      16.00
                             64 |      69.95   76.30    900.0      16.00          0.754 |         91.07   91.07    702.7      16.00
-- Triton kuralı, D=2 ms, 1 örnek
                              1 |      10.93   16.19     87.5       1.00          0.182 |         11.19   11.19     89.4       1.00
                              2 |      11.31   18.77    168.7       2.00          0.176 |         13.21   13.21    151.4       2.00
                              4 |      11.47   16.02    335.0       4.00          0.175 |         17.52   17.52    228.4       4.00
                              8 |      12.95   16.15    600.0       8.00          0.154 |         17.53   17.53    456.2       8.00
                             16 |      17.51   21.76    910.0      16.00          0.002 |         22.77   22.77    702.7      16.00
                             32 |      34.77   39.42    900.0      16.00          0.501 |         45.54   45.54    702.7      16.00
                             64 |      69.51   73.86    930.0      16.00          0.754 |         91.07   91.07    702.7      16.00
-- Triton kuralı, D=0, 2 örnek
                              1 |      17.79   24.45     55.6       1.00          0.000 |       (benzetim yalnız 1 örnek)
                              2 |      14.70   25.94    128.7       2.00          0.000 |       (benzetim yalnız 1 örnek)
                              4 |      14.08   20.55    282.5       4.00          0.001 |       (benzetim yalnız 1 örnek)
                              8 |      17.46   21.15    465.0       8.00          0.001 |       (benzetim yalnız 1 örnek)
                             16 |      22.96   26.48    690.0      16.00          0.001 |       (benzetim yalnız 1 örnek)
                             32 |      40.02   45.57    800.0      16.00          0.001 |       (benzetim yalnız 1 örnek)
                             64 |      76.70   85.04    840.0      16.00          0.499 |       (benzetim yalnız 1 örnek)

Prometheus metin biçimi, canlı koşunun (D=2 ms, C=8) sayaçlarından üretildi; adlar Triton belgesindeki adlardır, değerler bu betiğin sayaçlarıdır (Triton ÇALIŞTIRILMADI):
nv_inference_count{model="yolo11n",version="1"} 960
nv_inference_exec_count{model="yolo11n",version="1"} 120
nv_inference_queue_duration_us{model="yolo11n",version="1"} 1924067
nv_inference_compute_infer_duration_us{model="yolo11n",version="1"} 10541458
türetilen: istek başına kuyruk 2.00 ms, hesap 10.98 ms; ortalama batch = inference_count / exec_count = 8.00

=== 8. Bekleme kuralı: Triton ve LitServe 0.2.19 (açık döngü, Poisson, benzetim) ===
LitServe 0.2.19 paketi indirildi, kaynak okundu (litserve/loops/base.py, collate_requests); sunucu ÇALIŞTIRILMADI (zmq yok, yerel sunucu açılmadı).
kural farkı: Triton, bekleme süresini EN ESKİ İSTEĞİN varışından sayar; LitServe, toplama döngüsüne GİRİŞTEN sayar ve süre dolana dek (ya da batch dolana dek) toplar.
t(1) = 9.19 ms; lambda = kat x 1/t(1); D = 2 ms; B_max = 16; 40000 istek
kat   kural      p50 ms   p95 ms   ortalama ms
0.1   triton   D=0     9.19    13.91        9.66
0.1   triton   D=2    11.19    13.82       11.53
0.1   litserve D=2    10.33    15.97       10.81
0.3   triton   D=0     9.19    17.46       10.73
0.3   triton   D=2    11.19    17.48       12.32
0.3   litserve D=2    10.70    19.66       12.16
0.6   triton   D=0    10.47    19.78       12.49
0.6   triton   D=2    12.25    19.89       13.60
0.6   litserve D=2    12.85    22.25       14.25
1.2   triton   D=0    16.09    24.14       16.01
1.2   triton   D=2    15.99    24.21       16.47
1.2   litserve D=2    18.11    27.05       18.21
not: yalnız benzetim; iki kuralın canlı ölçümü yok (LitServe sunucusu çalıştırılmadı).

PNG: 0021_es_zamanli.png 0021_ornek_grubu.png
GPU bellek: torch tepe 272 MiB (ORT ve TensorRT kendi havuzlarını ayrıca kullanır)
```

#### Çıktıyı oku

- **1. bölüm:** elle örnekle birebir: *C* = 4: 4,00 ms ve 1000,0 istek/s; *D* = 2: 6,00 ms, 666,7; *C* = 16: 10,00 ms, 1600,0; *C* = 32: 20,00 ms, her iki *D* için aynı. "Little" sütunu *C*/*X* her satırda *R*'ye eşit.
- **2. bölüm:** depo düzeni Şekil 1'dekiyle aynı. ONNX girdisi (batch, 3, *h*, *w*); `dims: [3, 640, 640]` ile tam şekil [−1, 3, 640, 640]: denetim TAMAM. Bilerek bozulmuş `dims` (batch ekseni fazladan yazılmış) betiğin denetiminde uyuşmazlık verdi; Triton'un buna tepkisini denemedim.
- **3. bölüm:** TensorRT planı 11,8 MiB, 43 s'de derlendi; `max_batch_size = 16` profil üst sınırına eşit: TAMAM. *B* = 16'da ONNX Runtime 22,77 ms (702,7 istek/s), TensorRT 10,43 ms (1534,7 istek/s); süre oranı 0,30-0,57. TensorRT'nin küçük batch'te 4,7-5,2 ms'de düz kalması küçük *B*'de süreyi çağrı yükünün (CPU) belirlediğini gösterir. ONNX Runtime ölçümü gürültülü: *B* = 4 (15,5 ms) *B* = 1'den (9,2 ms) yavaş görünüyor; Ders 0020'de aynı makine ±%40 oynadı. Bu yüzden benzetim, bu tabloyu *t*(*B*) olarak kullandığında canlı koşudan sapıyor (aşağıda).
- **4. bölüm (örnek grubu):** iki oturumun verimi tek oturuma göre *B* = 1: ×1,86; *B* = 4: ×2,22; *B* = 8: ×1,28; *B* = 16: ×1,08. Eğilim Bölüm 4 modeliyle uyumlu: küçük batch'te ikinci örnek boşlukları doldurur, *B* = 16'da GPU'ya çarpar. ×2,22 ise *n* = 2 için ×2 üst sınırını aşıyor; tek örnek ölçümü (263,7 istek/s) düşük kalmış olabilir (makine paylaşımlı, ölçüm tek tekrar). Bu satırı eğilim olarak oku, tek bir oran olarak değil.
- **5. bölüm (topluluk):** DAG denetimi TAMAM, sıra `yolo_on → yolo11n → yolo_son`. Topluluk çıktısı ile doğrudan çağrının çıktısı aynı (5 tespit; 4 kişi ve 1 otobüs; en yüksek skor 0,939). Aşama süreleri (B=1, süreç içi): ön işleme 9,42 ms (JPEG çözme + letterbox), model 13,11 ms (CPU'dan GPU'ya girdi ve çıktıyı CPU'ya alma dahil), son işleme 1,69 ms; toplam 24,33 ms; ön ve son işleme payı %46,1. Yani bu hatta model süresi sıfıra insese bile uçtan uca süre en çok %53,9 azalır (en çok 2,17 kat; Amdahl).
- **6. bölüm:** ikili yük 4 915 200 bayt. JSON metni 25 355 680 bayt (5,16 kat) ve kodlaması 445 ms; ikili `tobytes` 0,77 ms (oran ≈ 576). Bir bellek kopyası 0,76 ms. Tek istek için JSON kodlaması modelden (13 ms) kat kat pahalı.
- **7. bölüm (kapalı döngü, *D* = 0):** ortalama batch *C*'ye eşit (*C* ≤ 16) ve 16'da sabit; Bölüm 3 Durum 1 ve 2 doğru. Kuyruk/toplam payı *C* = 32'de 0,501 ve *C* = 64'te 0,754: kuramın 1/2 ve 3/4 değerleri. Verim *C* = 16'da 880, *C* = 32'de 920, *C* = 64'te 900 istek/s: tavan ≈ 900 (ölçüm gürültüsü ±%3); p95 gecikme *C* ile doğrusal artıyor (21,6; 38,0; 76,3 ms).
- ***D* = 2 ms:** *C* ≤ 8 iken kuyruk payı 0,15-0,18 (süre 2 ms'lik pencere); *C* = 1'de verim 106,2'den 87,5 istek/s'ye düştü; *C* ≥ 16'da fark yok (910, 900, 930 istek/s). Bölüm 3'ün sonucu: pencere kapalı döngüde *C* < *B*ₘₐₓ iken yalnız gecikme ekler.
- **Benzetim ile canlı fark:** benzetim *t*(*B*)'yi 3. bölümün (gürültülü) tablosundan alır. *C* = 16'da benzetim 702,7 istek/s ve p50 22,77 ms; canlı 880 istek/s ve 17,83 ms. *C* = 4'te benzetim 15,52 ms, canlı 8,57 ms. Fark, tablodaki *t*(*B*)'nin canlı koşudaki ısınmış oturumdan yüksek ölçülmesinden; şeklin (doğrusal *C*-gecikme, tavan) benzetimle canlıda aynı olduğunu söyleyebilirim, mutlak sayıların aynı olduğunu söyleyemem.
- **İki örnek (*D* = 0):** *C* = 32'de 800, *C* = 64'te 840 istek/s; tek örnekte 920 ve 900. İki örnek burada verimi artırmadı (GPU tavanı; Bölüm 4). *C* = 1'de 55,6 istek/s tek örneğin 106,2'sinden düşük: iki işçi aynı olay döngüsünde yoklama yaptığı ve ölçüm gürültülü olduğu için bunu bir ürün davranışı olarak yorumlamıyorum; nedenini ayırt etmedim.
- **Prometheus metni:** *D* = 2 ms, *C* = 8 koşusundan: 960 istek, 120 batch, ortalama batch 8,00; istek başına kuyruk 2,00 ms, hesap 10,98 ms. Adlar Triton belgesindekilerle aynı; değerleri betiğin sayaçları üretti. Triton'un `compute_infer_duration` sayacının istek mi batch mi başına topladığını belgeden doğrulamadım; burada istek başına topladım.
- **8. bölüm (kural karşılaştırması, benzetim):** *λ* = 0,1/*t*(1)'de *D* = 2 ms: Triton p50 11,19 ms, LitServe kuralı 10,33 ms (pencere ortalama yarıya yakın bekletiyor); p95 ise Triton 13,82, LitServe 15,97 ms. *λ* = 1,2/*t*(1)'de Triton *D* = 2 neredeyse *D* = 0 ile aynı (p95 24,21 ve 24,14), LitServe kuralı 27,05 ms. Bu yalnız benzetimdir; LitServe sunucusunu çalıştırmadım ve toplama döngüsünün sistem gecikmelerini (iş parçacığı, kuyruk iletişimi) modellemedim.
- **Bellek:** torch tepe 272 MiB; ONNX Runtime oturumları 2 GiB sınırlı, TensorRT çalışma alanı 2 GiB. Süreç başına tepe GPU belleğini ayrıca ölçmedim.

![Topluluk DAG'ı: ön işleme, model, son işleme ve olcek_pad tensörü](gorsel/k2-sek-02.png)

*Şekil 2. Topluluk DAG'ı. Tensör adları `value` alanlarıdır; ön işlemenin `olcek_pad` çıktısı modeli atlayıp son işlemeye gider. Süreler çıktı 5. bölümdendir (B=1, süreç içi).*

![Eşzamanlılık taraması: p95 gecikme, verim, ve t(B) ONNX Runtime ile TensorRT](gorsel/k2-sek-03.png)

*Şekil 3. Sol: p95 gecikme (log) *C*'ye göre; çizgi canlı, kesikli benzetim (*D* = 0 mavi, *D* = 2 ms turuncu, iki örnek yeşil yalnız canlı). Orta: verim; *C* ≥ 16'da tavan. Sağ: ONNX Runtime ve TensorRT planının *t*(*B*) eğrisi.*

![Örnek grubu ve topluluk aşama süreleri](gorsel/k2-sek-04.png)

*Şekil 4. Sol: 1 ve 2 örnekle verim (*B* = 1, 4, 8, 16); kazanç *B* büyüdükçe 1'e iner. Sağ: topluluk aşamalarının medyan süresi (B=1).*

### Sık yapılan hatalar

**Hata 1: dims'e batch eksenini yazmak.** Belirti: model yüklenmez ya da şekil uyuşmazlığı. Neden: `max_batch_size > 0` iken tam şekil `[−1]+dims` (model yapılandırma belgesi). `dims: [ 1, 3, 640, 640 ]` yazarsan tam şekil [−1, 1, 3, 640, 640]. Düzeltme: batch eksenini yazma; çözücü ile modele karşı denetle (çıktı 2. bölüm).

**Hata 2: Kapalı döngüde max\_queue\_delay koymak ve düşük eşzamanlılık taramak.** Belirti: *C* = 1'de verim düşük, istek başına kuyruk 2 ms. Neden: *C* < *B*ₘₐₓ iken kuyruk dolamaz, pencere her döngüde *D* ekler (Bölüm 3). Ölçüldü: *C* = 1, *D* = 2 ms'de 87,5 istek/s (*D* = 0: 106,2); kuyruk payı 0,18. Düzeltme: *D* = 0 ile başla; *D*'yi açık döngü yükünde (Poisson) ölç.

**Hata 3: Tensörü JSON ile göndermek.** Belirti: istemci CPU'su ve ağ doluyor, model boşta. Neden: 4,7 MiB'lık tensör JSON'da 24,2 MiB (5,16 kat) ve yalnız kodlama 445 ms (ölçüldü); ikili 0,77 ms. Düzeltme: ikili gönderim (gRPC ya da ikili HTTP uzantısı), aynı makinede paylaşımlı bellek.

**Hata 4: Örnek sayısını artırarak GPU'yu hızlandırmayı beklemek.** Belirti: `count: 2` yazdın, verim artmadı, gecikme arttı. Neden: GPU tek batch'te zaten doluysa ikinci örnek kuyrukta bekler (Bölüm 4). Ölçüldü: *B* = 16'da ×1,08; *B* = 1'de ×1,86. Canlı kapalı döngüde *D* = 0, *C* = 32: 800 istek/s (tek örnek 920). Düzeltme: örnek sayısını *B*ₘₐₓ ve yük ile birlikte tara.

**Hata 5: Gürültülü tek bir t(B) ölçümüyle kapasite planlamak.** Belirti: benzetim 703 istek/s der, canlı 880 ölçer. Neden: *t*(*B*) tablosu paylaşımlı makinede tek koşuda alındı (*B* = 4, *B* = 1'den yavaş görünüyor). Düzeltme: kapasite kararını canlı taramayla (Ders 0022) ver; benzetimi şekil kontrolü için kullan.

**Hata 6: Yalnız model süresini hızlandırmak.** Belirti: TensorRT'ye geçtin, uçtan uca süre az düştü. Neden: ön ve son işleme topluluk süresinin %46,1'ini aldı (ölçüldü, B=1); Amdahl. Düzeltme: aşama sürelerini ayrı ölç; ön işlemeyi ayrı CPU örnekleriyle çoğalt ya da GPU'ya taşı.

**Hata 7: Topluluk ile iş mantığı betiğini karıştırmak.** Belirti: koşullu çağrı ya da döngü gerekti, topluluğa yazamadın. Neden: topluluk sabit DAG'dır (`input_map`, `output_map`); koşul koyamazsın. Düzeltme: koşul gerekiyorsa Python arka uçta BLS yaz; sabit güzergâh yetiyorsa topluluk. Bu derste BLS metni çalıştırılmadı.

**Hata 8: Varsayılan portlarla sunucuyu açmak.** Belirti: bu makinede canlı uygulama çöker ya da sunucu başlamaz. Neden: Triton'un varsayılan ölçüm portu 8002 (metrics belgesi); HTTP 8000 ve gRPC 8001 varsayılanları genel bilgidir, doğrulanmadı; 8000 bu makinede canlı API'nindir. Düzeltme: sunucuyu kapsayıcıda yönlendirilmiş portlarla (8100, 8101, 8102) aç; açmadan önce portun boş olduğunu denetle. Komut metni derstedir, çalıştırılmadı.

**Hata 9: TensorRT planını başka sürümde yüklemek.** Belirti: plan yüklenmez. Neden: plan, derlendiği TensorRT sürümüne ve GPU ailesine bağlıdır (TensorRT genel kuralı; Triton imajıyla denenmedi). Düzeltme: planı sunucu imajındaki TensorRT ile üret ya da ONNX'i koyup ONNX Runtime'ın TensorRT sağlayıcısını kullan.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Kapalı döngü, tek örnek: *t*(*B*) = 2 + 0,5*B* ms, *B*ₘₐₓ = 16, *D* = 1 ms, *C* = 6. Ortalama gecikme *R* nedir?

a) 5 ms

b) 6 ms

c) 8 ms

d) 10 ms

**Soru 2.** ONNX girdisi (batch, 3, 224, 224), `max_batch_size: 8`. `config.pbtxt` girdisinin `dims` değeri ne olmalı?

a) `[ 8, 3, 224, 224 ]`

b) `[ -1, 3, 224, 224 ]`

c) `[ 3, 224, 224 ]`

d) `[ 1, 3, 224, 224 ]`

**Soru 3.** Kapalı döngü: *C* = 48, *B*ₘₐₓ = 16, *t*(16) = 10 ms. Ortalama gecikme nedir?

a) 30 ms

b) 10 ms

c) 20 ms

d) 48 ms

**Soru 4.** *B* = 4 için *a* = 2 ms (GPU boşta), *g* = 2 ms (GPU meşgul). 3 örnekle verim (istek/s) kaçtır?

a) 3000

b) 1000

c) 4000

d) 2000

**Soru 5.** Sayaçlar: `nv_inference_count` 1200, `nv_inference_exec_count` 100, `nv_inference_queue_duration_us` 3 000 000. Ortalama batch ve istek başına kuyruk süresi?

a) 8 ve 3 ms

b) 12 ve 2,5 ms

c) 12 ve 30 ms

d) 100 ve 2,5 ms

### Kendin yap

1. **Kapalı döngü hesabı.** *t*(*B*) = 3 + 0,4*B* ms, *B*ₘₐₓ = 16, *D* = 1,5 ms, *C* = 10. *R* ve *X* nedir? **Cevap:**  *C* < *B*ₘₐₓ, pencere bekler. *t*(10) = 3 + 4 = 7 ms. *R* = 1,5 + 7 = 8,5 ms. *X* = 10/8,5 istek/ms = 1176,5 istek/s. Little: *C*/*X* = 10/1176,5 = 8,5 ms ✓. *D* = 0 olsaydı *X* = 10/7 = 1428,6 istek/s.
2. **Bütçeden eşzamanlılık.** Aynı model, *D* = 0, ortalama gecikme ≤ 40 ms olsun. Verimi tavanda tutarak en büyük *C* kaçtır? **Cevap:**  *C* ≥ 16 için *t*(16) = 3 + 6,4 = 9,4 ms, *X* = 16/9,4 = 1,702 istek/ms. *R* = *C*/*X* ≤ 40 ms ⇒ *C* ≤ 40·1,702 = 68,09 ⇒ *C* = 68. *C* = 16'da *R* = 9,4 ms ve verim zaten tavanda: *C*'yi 16'nın ötesine büyütmek yalnız gecikme getirir. Bu, ortalama için; p95 için ölçüm gerekir (Ders 0022).
3. **Topluluk hatası bul.** Üç adım: A (girdi `IMG` ↔ topluluk `RESIM`, çıktı `t1`); B (girdi `t2`, çıktı `t3`); C (girdi `t3`, çıktı topluluk `SONUC`). Betiğin DAG denetimi ne bulur? **Cevap:**  Başta *H* = {RESIM}. A beslenebilir, çalışır: *H* = {RESIM, *t*1}. B girdisi *t*2: hiçbir adım üretmiyor, B beslenemez; C girdisi *t*3'ü B üretir, C de beslenemez. İlerleme yok: "döngü ya da bağlanmamış tensör". Düzeltme: B'nin girdisini *t*1 yap. Çözücü ve denetim kodu (`hatalar2`) bu durumu yakalar.

**Medium yazısı fikri.** Başlık: "perf\_analyzer neden iki ayarda tavana çarpar? Kapalı döngü ve Little yasası". Üç şekil: (1) *R*(*C*) ve *X*(*C*); (2) *D*'nin *C* < *B*ₘₐₓ'da yalnız gecikme eklemesi; (3) örnek grubu kazancının *B* ile düşmesi.

## Konu 3: Proje: Triton'da dinamik batch ölçümü

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0021).** Kapalı döngüde *C* ≥ *B*ₘₐₓ iken tek örneğin verimi *X* ve ortalama gecikmesi *R* nedir?

**Soru 2 (Ders 0021).** Kapalı döngüde `C < B_(max)` iken *D* = `max_queue_delay` ne yapar?

**Soru 3 (Ders 0020).** Benzetimci hizmet süresini nereden alır ve bunun sonucu ne olur?

### Neden gerekli

Ders 0020 dinamik batch'i kuramla, Ders 0021 Triton'un yapılandırma alanlarıyla anlattı. Bir sunucuyu üretime koymadan önce şu soruya ölçümle cevap vermen gerekir: *p95 gecikme 50 ms'yi aşmadan en çok kaç istek/s işlerim ve bunun için hangi ayarları seçerim?* Bu ders o ölçümün projesidir.

- Ayar sayısı çok: dinamik batch açık mı, *D* kaç, kaç örnek, istemci eşzamanlılığı kaç. Sezgiyle seçilmez; tarama yazılır.
- Tek ölçüm yanıltır. Paylaşımlı makinede aynı kural iki koşuda 2 kat farklı sayı verebilir (bu derste ölçüldü). Karar, tekrar koşularıyla tartılmalıdır.
- Triton sunucusu bu makinede yok (Docker yok). Planlayıcı Ders 0020 ve 0021'de yazdığımız kural; ölçülen sayılar *bu planlayıcının* sayılarıdır. Triton'un HTTP/gRPC ve serileştirme ek yükü ölçüye girmez. `config.pbtxt`, `tritonserver` ve `perf_analyzer` komutları yalnız metindir ve "ÇALIŞTIRILMADI" diye işaretlidir.

**Donanım ve sürüm satırı (sonuç tablosunun parçası).** NVIDIA GeForce RTX 5070 Ti, sürücü 621.14, Windows 11, Python 3.12.10, torch 2.15.0+cu132, onnx 1.23.2, onnxruntime-gpu 1.32.0 (CUDAExecutionProvider), model YOLO11n FP32, girdi 3×640×640, *B*ₘₐₓ = 16. GPU, çalışan canlı bir uygulamayla paylaşılıyor: bizim yük yokken NVML kullanımı ortalama %42,1. Triton: yok. perf\_analyzer: yok.

### Sezgi

Sunucuyu bir *asansör* gibi düşün. Katta *C* kişi var; asansör (örnek) çıkınca herkes hemen yeniden bineceği için yine *C* kişi sıra bekler. Kapı süresi *D*: asansör dolmasa da ilk gelen *D* kadar bekledikten sonra kalkar. Asansör 16 kişilik (*B*ₘₐₓ). Kapasite sabit olduğundan sıra uzadıkça herkesin toplam süresi artar, ama saatteki yolcu sayısı artmaz.

Ölçmeden önce dört beklenti yaz (hipotez):

1. **Batch kapalı:** *X* sabit kalır, ≈ *n*/*t*(1); *C* arttıkça sıra uzar, p95 doğrusal artar.
2. **Batch açık:** *X*, *C* ≈ *nB*ₘₐₓ noktasına kadar artar, sonra düzleşir; p95 o noktadan sonra yine doğrusal artar.
3. ***D* > 0:** `C < B_(max)` iken zarar verir; *C* ≥ *B*ₘₐₓ iken etkisizdir, çünkü kuyruk zaten doludur.
4. **İkinci örnek:** yalnız kuyrukta iki dolu batch yetecek kadar istek varsa iş bulur; GPU zaten dolu ise kazanç küçüktür. Kazanç ölçümle sınanır.

![Deney düzeneği: istemciler, kuyruk, dinamik batcher, örnekler ve üç zaman damgası](gorsel/k3-sek-01.png)

*Şekil 1. Deney düzeneği. Üç zaman damgası (`t_g` varış, *t*ₐ batch başlangıcı, `t_b` bitiş) bütün çıktıları verir: gecikme *R*, kuyruk süresi *W*, verim *X* ve kuyruk oranı *q*. *n* örnek aynı kuyruğu paylaşır.*

![C=3 istemci için D=0 ve D=2 ms zaman çizelgesi](gorsel/k3-sek-02.png)

*Şekil 2. Aynı üç istemci, iki ayar. Sarı bloklar kuyrukta geçen süredir (*W* = *D*), yeşil bloklar hesaptır. Kuyruk *B*ₘₐₓ = 4'e hiç ulaşmadığından pencere her döngüde dolar. Ölçüm tablosunda `C < 16` satırlarında aynı etkiyi göreceğiz.*

### Matematik: adım adım

**Gösterim.** *C*: istemci sayısı (eşzamanlılık); *n*: örnek sayısı (`instance_group` `count`); *B*ₘₐₓ: en büyük batch (batch kapalı iken 1); *D*: `max_queue_delay_microseconds` (saniyeye çevrilmiş); *t*ₙ(*B*): *n* örnek aynı anda çalışırken *B* istekli batch'in hesap süresi; *X*: istek/s; *R*: bir isteğin varıştan bitişe süresi; *W*: kuyruk süresi; *q* = *W̄*/*R̄*: kuyruk oranı; `ρ_g`: hesap doluluğu.

#### Bölüm 1. Deney tasarımı ve ölçüt tanımları

![Türetme kartı: Bölüm 1. Deney tasarımı ve ölçüt tanımları](gorsel/k3-tur-01.png)

*Türetme kartı: Bölüm 1. Deney tasarımı ve ölçüt tanımları (adımlar numaralı).*

#### Bölüm 2. Kapalı döngüde iki kimlik: Little iki kez

![Türetme kartı: Bölüm 2. Kapalı döngüde iki kimlik: Little iki kez](gorsel/k3-tur-02.png)

*Türetme kartı: Bölüm 2. Kapalı döngüde iki kimlik: Little iki kez (adımlar numaralı, sonuç kutusu en altta).*

#### Bölüm 3. Bekleme penceresi ve *C*/*X* ayrışımı

![Türetme kartı: Bölüm 3. Bekleme penceresi ve C/X ayrışımı](gorsel/k3-tur-03.png)

*Türetme kartı: Bölüm 3. Bekleme penceresi ve C/X ayrışımı (adımlar numaralı).*

#### Bölüm 4. Bütçe ve eşzamanlılık seçimi

![Türetme kartı: Bölüm 4. Bütçe ve eşzamanlılık seçimi](gorsel/k3-tur-04.png)

*Türetme kartı: Bölüm 4. Bütçe ve eşzamanlılık seçimi (adımlar numaralı).*

#### Bölüm 5. Gürültü, tekrar ve standart hata

![Türetme kartı: Bölüm 5. Gürültü, tekrar ve standart hata](gorsel/k3-tur-05.png)

*Türetme kartı: Bölüm 5. Gürültü, tekrar ve standart hata (adımlar numaralı).*

#### Bölüm 6. Ölçümün benzetimle karşılaştırılması

![Türetme kartı: Bölüm 6. Ölçümün benzetimle karşılaştırılması](gorsel/k3-tur-06.png)

*Türetme kartı: Bölüm 6. Ölçümün benzetimle karşılaştırılması (adımlar numaralı).*

### Elle örnek

Model: *t*(*B*) = 2 + 0,5*B* ms (öğretmek için seçildi; ölçüm değil), *B*ₘₐₓ = 4. Kod aynı sayıları üretir (çıktı 1. bölüm).

#### Adım 1: batch kapalı, *C* = 8, *n* = 1

*t*(1) = 2 + 0,5 = 2,5 ms. *X* = 1/2,5 ms = 400 istek/s. *R̄* = *C*/*X* = 8/400 s = 20 ms. *q* = 1 − 1/8 = 0,875: kuyruk 0,875·20 = 17,5 ms, hesap 2,5 ms; toplam 20 ✓.

#### Adım 2: batch açık, *B*ₘₐₓ = 4, *C* = 8

*t*(4) = 2 + 2 = 4 ms. *X* = 4/4 ms = 1000 istek/s. *R̄* = 8/1000 = 8 ms. *q* = 1 − 4/8 = 0,5: kuyruk 4 ms, hesap 4 ms ✓. Batch açmak *X*'i 2,5 kat artırdı, *R*'yi 2,5 kat düşürdü.

#### Adım 3: `C = 3 < B_(max)`, *D* = 0

Kuyrukta 3 istek, *k* = 3, *t*(3) = 3,5 ms. *X* = 3/3,5 ms = 857,1 istek/s; *R̄* = 3,5 ms; *q* = 0.

#### Adım 4: *C* = 3, *D* = 2 ms

Kuyruk 4'e ulaşmaz; en eski istek 2 ms bekler. *R̄* = 2 + 3,5 = 5,5 ms; *X* = 3/5,5 ms = 545,5 istek/s; *q* = 2/5,5 = 0,364. Pencere verimi %36,4 düşürdü (Şekil 2).

#### Adım 5: iki örnek, batch kapalı, *C* = 8

*X* = 2/2,5 ms = 800 istek/s; *R̄* = 8/800 = 10 ms; *q* = 1 − 2/8 = 0,75 (kuyruk 7,5 ms). Bu hesapta iki örnek birbirini yavaşlatmaz (öğretici varsayım); gerçek GPU'da *t*₂(*B*) > *t*₁(*B*) olur (çıktı 3. bölüm).

#### Adım 6: iki örnek, *B*ₘₐₓ = 4, *C* = 8 = *nB*ₘₐₓ

*X* = 2·4/4 ms = 2000 istek/s; *R̄* = 8/2000 = 4 ms; *q* = 1 − 8/8 = 0. *C* = *nB*ₘₐₓ noktası: kuyruk tam sıfıra iner, verim tavanda.

#### Adım 7: *C*/*X* ayrışımı (ölçülen satır)

Açık, *D* = 2 ms, 1 örnek, *C* = 8 (çıktı 6. bölüm): *X* = 364 istek/s, *C*/*X* = 8/364 = 21,98 ms. Kuyruk 2,00 ms, hesap 19,55 ms: 2,00 + 19,55 = 21,55; fark *ō* = 0,43 ms. Aynı tabloda *D* = 0: 0,02 + 18,68 + *ō* = 19,23 → *ō* = 0,53 ms; *D* = 8: 8,00 + 15,62 + *ō* = 24,10 → *ō* = 0,48 ms. Planlayıcı yükü 0,4-0,5 ms ve *D*'den bağımsız ✓. Ama hesap süresi 18,68, 19,55 ve 15,62 ms: aynı *B* = 8 için yaklaşık %20 oynuyor. Bu, gürültünün işaretidir.

#### Adım 8: iki ortalamanın farkı (*z*)

Açık *D* = 8 ms, 2 örnek, *C* = 32: 4 koşu, *x̄* = 928,0, *s* = 77,3 → SE₁ = 77,3/√4 = 38,7. Açık *D* = 2 ms: *x̄* = 850,0, *s* = 26,4 → SE₂ = 13,2. `SE_(fark) = √(38,7^2 + 13,2^2) = √(1498 + 174) = 40,9` (çıktıda 40,8: yuvarlama). Fark 78,0; `z = 78,0/40,8 = 1,91 < 2`: iki ayar ayrılamaz. Kuram da *C* = 32 ≥ *B*ₘₐₓ iken *D*'nin etkisiz olduğunu söyler.

#### Adım 9: bütçeden *C*

*X* = 720, *k* = 1,11, *b* = 50 ms: *C* ≤ 720·0,05/1,11 = 36/1,11 = 32,4. Tarama değeri 32 (Bölüm 4).

### Kod: sıfırdan ve doğrulama

Dosya: `asama-8/kod/0022_triton_dinamik_batch_olcum.py`. Çalıştırma (cwd: `ml-yol-haritasi`): `asama-8\.venv-gpu\Scripts\python.exe -X utf8 araclar\gpu_calistir.py asama-8\.venv-gpu\Scripts\python.exe -X utf8 asama-8\kod\0022_triton_dinamik_batch_olcum.py > asama-8\kod\cikti\0022_cikti.txt`. Tohum sabit; tek çalıştırma 10 dakikanın altındadır (GPU kilidi sırası hariç). Tepe GPU belleği: tarama boyunca cihaz belleği en çok 10,60 GiB; taban en çok 6,88 GiB; fark 3,72 GiB (6 GiB altında; fark, canlı uygulamanın dalgalanmasını da içerir).

- `ice_aktar`: önceki derslerin işlevlerini betiği *çalıştırmadan* alır (`ast` ile yalnız adı verilen `def` ve sabitleri ayıklar): Ders 0021'den `simule_kapali`, `canli_kapali`, `calistir`, `yeni_oturum`, `pct`, `CONFIG_ORT`, `PERF_KOMUT`; Ders 0020'den `simule` (açık döngü) ve `poisson`. Yeniden yazılan tek şey `simule_kapali_n` (n örnek).
- `simule_kapali_n`: Bölüm 6'nın benzetimi; *n* = 1 iken Ders 0021'in `simule_kapali` işleviyle aynı sayıyı verir (çıktı 1. bölüm).
- `GpuOrnek`: NVML ile cihaz kullanımını ve belleğini 0,1 s aralıkla örnekleyen iş parçacığı.
- `t_olc`: 1 ve 2 örnek için *t*ₙ(*B*) (iş parçacıkları aynı anda çalışır).
- `config_pbtxt`, `perf_analyzer_tarama`, `pa_csv_oku`: `config.pbtxt` metni üretir; `perf_analyzer`'ı `C` başına çağırıp `-f` CSV'lerini birleştirir; CSV'yi okur. `perf_analyzer` bu makinede yok: işlev "bulunamadı: ÇALIŞTIRILMADI" yazıp döner.
- `nokta`: bir (yapılandırma, *C*) noktasını `canli_kapali` ile ölçer ve tüm ölçütleri hesaplar.

```
"""Ders 0022 — Proje: Triton'da dinamik batch ölçümü.

Triton sunucusu ve perf_analyzer bu makinede yok (Docker yok). Betik:
  1. Elle örnek: kapalı döngüde batch kapalı/açık, D = 0 ve D > 0 (t(B) = 2 + 0,5 B ms).
  2. Ders 0020 ve 0021 kodunu İÇE AKTARIR (ast ile yalnız işlevleri alır; betikler çalıştırılmaz):
       0021: simule_kapali, canli_kapali, ozet, calistir, yeni_oturum, pct, CONFIG_ORT, PERF_KOMUT
       0020: simule (açık döngü; kapalı döngüyle özdeşlik denetimi), poisson
  3. t(B): 1 örnek ve 2 örnek (aynı anda çalışan) ONNX Runtime CUDA oturumu.
  4. Deney planı: 8 yapılandırma = {batch kapalı} x {1, 2 örnek} + {açık, D = 0, 2, 8 ms} x {1, 2 örnek};
     her biri için eşzamanlılık C = 1..64 taraması (perf_analyzer'ın kapalı döngü kipi). config.pbtxt ve
     perf_analyzer komutları yalnız metindir (ÇALIŞTIRILMADI).
  5. Canlı ölçüm (asyncio planlayıcısı + gerçek GPU): p50, p95, p99, istek/s, ortalama batch,
     kuyruk/toplam süre oranı, GPU kullanımı (NVML, tüm cihaz) ve hesap doluluğu.
  6. CSV (perf_analyzer -f sütun adlarıyla) ve geri okuma denetimi.
  7. Benzetim karşılaştırması: Ders 0020 kuralı, (a) yalnız ölçülen t(B) ile, (b) canlı koşudan kalibre t(B) ile.
  8. p95 <= 50 ms bütçesinde en iyi yapılandırma ve tekrarlanabilirlik (3 tekrar) ve aynı kuralın iki adla 5 koşusu (gürültü).
  9. Şekiller: 0022_tarama.png, 0022_batch_boyutu.png, 0022_benzetim.png.
Çalıştırma (cwd = ml-yol-haritasi):
  asama-8/.venv-gpu/Scripts/python.exe -X utf8 araclar/gpu_calistir.py asama-8/.venv-gpu/Scripts/python.exe -X utf8 asama-8/kod/0022_triton_dinamik_batch_olcum.py > asama-8/kod/cikti/0022_cikti.txt
"""
import ast
import asyncio
import csv
import gc
import io
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import warnings
from collections import deque
from heapq import heappop, heappush
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import pynvml
    pynvml.nvmlInit()
    NVML = pynvml.nvmlDeviceGetHandleByIndex(0)
except Exception:
    NVML = None

warnings.filterwarnings("ignore")
torch.manual_seed(0)
np.random.seed(0)

KOD = Path(__file__).resolve().parent
KOK = KOD.parent                                        # asama-8
CIKTI = KOD / "cikti"
GECICI = KOK / ".denetim" / "0022_yap"
DEPO = GECICI / "model_repo"
ONNX_KAYNAK = KOK / ".denetim" / "0020_yolo11n.onnx"    # Ders 0020 dışa aktarması
(DEPO / "yolo11n" / "1").mkdir(parents=True, exist_ok=True)
CIKTI.mkdir(exist_ok=True)
if not (DEPO / "yolo11n/1/model.onnx").exists():
    shutil.copy(ONNX_KAYNAK, DEPO / "yolo11n/1/model.onnx")
YAZ = print
BMAX = 16
BUTCE_MS = 50.0
CS = [1, 2, 4, 8, 16, 32, 64]
BLER = [1, 2, 3, 4, 6, 8, 12, 16]
SURE, ATLA = 2.6, 0.6                                   # saniye: koşu süresi, ısınma payı


# ------------------------------------------------------------------ önceki derslerin kodunu içe aktar
def ice_aktar(yol, adlar, ns):
    """Betiği çalıştırmadan yalnız adı verilen işlev ve sabitleri alır (üst düzey FunctionDef/Assign)."""
    agac = ast.parse(Path(yol).read_text(encoding="utf-8"))
    secilen = []
    for n in agac.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in adlar:
            secilen.append(n)
        elif isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in adlar for t in n.targets):
            secilen.append(n)
    bulunan = {n.name if hasattr(n, "name") else n.targets[0].id for n in secilen}
    eksik = set(adlar) - bulunan
    assert not eksik, f"{yol}: bulunamadı {eksik}"
    exec(compile(ast.Module(secilen, []), str(yol), "exec"), ns)


# model tensör adları (0021 de ONNX grafiğinden okur)
import onnx
_m = onnx.load(str(DEPO / "yolo11n/1/model.onnx"))
ADI, CADI = _m.graph.input[0].name, _m.graph.output[0].name
GIRDI = torch.randn(BMAX, 3, 640, 640, device="cuda")
NS = dict(np=np, asyncio=asyncio, time=time, deque=deque, ort=ort, DEPO=DEPO, GIRDI=GIRDI, ADI=ADI, CADI=CADI,
          BMAX=BMAX, YAZ=lambda *a, **k: None)
ice_aktar(KOD / "0021_triton_model_sunumu.py",
          ["pct", "simule_kapali", "calistir", "yeni_oturum", "canli_kapali", "ozet", "CONFIG_ORT", "PERF_KOMUT"], NS)
NS["SESS"] = NS["yeni_oturum"]()
ice_aktar(KOD / "0020_dinamik_batch.py", ["pct", "simule", "poisson"], NS)
pct, simule_kapali, calistir, yeni_oturum = NS["pct"], NS["simule_kapali"], NS["calistir"], NS["yeni_oturum"]
canli_kapali, SESS, simule_acik = NS["canli_kapali"], NS["SESS"], NS["simule"]
NS["rng"] = np.random.default_rng(0)
sys.setswitchinterval(1e-4)


# ------------------------------------------------------------------ yeni benzetimci: n örnek, kapalı döngü
def simule_kapali_n(C, bmax, D, tfn, n_ornek, parti=6000):
    """Ders 0020 kuralı, kapalı döngü, n örnek: boşalan örnek kuyruk >= bmax ise hemen, değilse en eski
    istek D bekleyince bir batch alır. Tamamlanan istek aynı anda yeni istek olarak kuyruğa girer.
    Döner: (gecikme dizisi, batch boyutları, son bitiş)."""
    q = deque([0.0] * C)
    bos = list(range(n_ornek))
    olay = []
    t, son, nb = 0.0, 0.0, 0
    gec, boyut = [], []
    while nb < parti:
        while bos and q and (len(q) >= bmax or t >= q[0] + D):
            k = min(bmax, len(q))
            j = bos.pop(0)
            grup = [q.popleft() for _ in range(k)]
            heappush(olay, (t + tfn(k), j, grup))
            boyut.append(k)
            nb += 1
        aday = []
        if olay:
            aday.append(olay[0][0])
        if bos and q:
            aday.append(q[0] + D)
        t = min(aday)
        while olay and olay[0][0] <= t:
            d, j, grup = heappop(olay)
            gec.extend(d - a for a in grup)
            q.extend([d] * len(grup))
            bos.append(j)
            son = d
    return np.array(gec), np.array(boyut), son


# ------------------------------------------------------------------ 1. elle örnek
YAZ("=== 1. Elle örnek: kapalı döngü, t(B) = 2 + 0,5 B ms, B_max = 4 ===")
te = lambda k: (2.0 + 0.5 * k) / 1000
YAZ(" C   batch    D ms   örnek   batch boyutu   gecikme ms   istek/s   kuyruk/toplam   C/istek-s (Little) ms")
for C, bm, D, n_ in [(8, 1, 0.0, 1), (8, 4, 0.0, 1), (3, 4, 0.0, 1), (3, 4, 2.0, 1), (8, 1, 0.0, 2), (8, 4, 0.0, 2)]:
    g, b, f = simule_kapali_n(C, bm, D / 1000, te, n_, parti=2000)
    X = len(g) / f
    ort_g = float(g.mean())
    kuy = 1 - te(b[-1]) / ort_g                      # tek boyutlu batch: toplam = kuyruk + hesap
    YAZ(f"{C:2d}   {'açık ' if bm > 1 else 'kapalı'}   {D:4.1f}   {n_:5d}   {b[-1]:12d}   {1000 * ort_g:10.2f}   {X:7.1f}   {kuy:13.3f}   {1000 * C / X:21.2f}")
YAZ("elle: C=8 kapalı: t=2,5 ms, X=400, R=C/X=20 ms, kuyruk 1-1/8=0,875; C=8 açık (batch 4): t=4 ms, X=1000, R=8 ms, kuyruk 1-4/8=0,5;")
YAZ("      C=3 D=0: batch 3, t=3,5 ms, X=857,1; C=3 D=2: döngü 2+3,5=5,5 ms, X=545,5, kuyruk 2/5,5=0,364;")
YAZ("      2 örnek, C=8 kapalı: X=2/2,5 ms=800, R=10 ms, kuyruk 1-2/8=0,75; 2 örnek, C=8, B_max=4: X=2x4/4 ms=2000, R=4 ms, kuyruk 0 (C = n B_max)")
g1, b1, f1 = simule_kapali(6, 4, 0.002, te, 3000)
g2, b2, f2 = simule_kapali_n(6, 4, 0.002, te, 1, 3000)
YAZ(f"özdeşlik: simule_kapali (0021) ve simule_kapali_n (n=1): p95 {1000 * pct(g1, 95):.3f} / {1000 * pct(g2, 95):.3f} ms, istek/s {len(g1) / f1:.2f} / {len(g2) / f2:.2f}")
ac = simule_acik(np.arange(1, 2001) * 0.01, 1, 0.0, lambda k: 0.004)
YAZ(f"içe aktarılan 0020 simule (açık döngü, sınama): her 10 ms'de bir varış, hizmet 4 ms -> gecikme {1000 * pct(ac[0], 50):.2f} ms (beklenen 4,00)")

# ------------------------------------------------------------------ 2. ortam
YAZ("\n=== 2. Ortam ===")
if NVML:
    surucu = pynvml.nvmlSystemGetDriverVersion()
    surucu = surucu.decode() if isinstance(surucu, bytes) else surucu
    ad_gpu = pynvml.nvmlDeviceGetName(NVML)
    ad_gpu = ad_gpu.decode() if isinstance(ad_gpu, bytes) else ad_gpu
else:
    surucu, ad_gpu = "?", torch.cuda.get_device_name(0)
YAZ(f"GPU {ad_gpu} | sürücü {surucu} | Python {platform.python_version()} | torch {torch.__version__} | onnx {onnx.__version__} | "
    f"onnxruntime {ort.__version__} | {platform.system()} {platform.release()} | sağlayıcı {SESS.get_providers()[0]}")
YAZ(f"Triton: yok (Docker yok); perf_analyzer: {'var' if shutil.which('perf_analyzer') else 'yok'}; model: YOLO11n FP32 640x640 ONNX, B_max = {BMAX}")


class GpuOrnek(threading.Thread):
    """NVML ile tüm cihazın kullanımını ve belleğini 0,1 s aralıkla örnekler."""

    def __init__(self):
        super().__init__(daemon=True)
        self.dur = False
        self.kayit = []

    def run(self):
        while not self.dur:
            if NVML:
                u = pynvml.nvmlDeviceGetUtilizationRates(NVML).gpu
                m = pynvml.nvmlDeviceGetMemoryInfo(NVML).used
                self.kayit.append((time.perf_counter(), u, m))
            time.sleep(0.1)

    def ortalama(self, a, b):
        s = [u for t, u, m in self.kayit if a <= t <= b]
        return float(np.mean(s)) if s else float("nan")


ornekci = GpuOrnek()
ornekci.start()
time.sleep(3.0)
taban = [(u, m) for t, u, m in ornekci.kayit]
YAZ(f"taban (bizim yük yok, 3 s): GPU kullanımı ortalama {np.mean([u for u, m in taban]):.1f} %, en küçük {min(u for u, m in taban)} %, "
    f"en büyük {max(u for u, m in taban)} %; kullanılan bellek {np.mean([m for u, m in taban]) / 2**30:.2f} GiB (canlı uygulama dahil)")
TABAN_BELLEK = max(m for u, m in taban)

# ------------------------------------------------------------------ 3. t(B): 1 ve 2 örnek
YAZ("\n=== 3. t(B): ONNX Runtime CUDA, 1 örnek ve 2 örnek aynı anda ===")
for k_ in range(1, BMAX + 1):
    for _ in range(2):
        calistir(SESS, GIRDI[:k_])
SESS2 = yeni_oturum()
for k_ in range(1, BMAX + 1):
    for _ in range(2):
        calistir(SESS2, GIRDI[:k_])


def t_olc(B, n_ornek, sure=0.7):
    oturum = [SESS, SESS2][:n_ornek]
    x = GIRDI[:B].contiguous()
    sonuc = [[] for _ in oturum]
    bitis = time.perf_counter() + sure

    def is_(j):
        while time.perf_counter() < bitis:
            a = time.perf_counter()
            calistir(oturum[j], x)
            sonuc[j].append(time.perf_counter() - a)

    ipler = [threading.Thread(target=is_, args=(j,)) for j in range(n_ornek)]
    for p in ipler:
        p.start()
    for p in ipler:
        p.join()
    return np.concatenate([np.array(s[3:]) for s in sonuc])


T1 = {B: float(np.median(t_olc(B, 1))) for B in BLER}
T2 = {B: float(np.median(t_olc(B, 2))) for B in BLER}
YAZ(" B   t1 medyan ms   t1 istek/s   t2 (iki örnek aynı anda) ms   iki örnek toplam istek/s   t2/t1")
for B in BLER:
    YAZ(f"{B:2d}   {1000 * T1[B]:12.3f}   {B / T1[B]:10.1f}   {1000 * T2[B]:27.3f}   {2 * B / T2[B]:24.1f}   {T2[B] / T1[B]:5.2f}")
Bs = np.array(BLER, float)


def tfn_ham(ni):
    Ts = np.array([(T1 if ni == 1 else T2)[b] for b in BLER])
    return lambda k: float(np.interp(k, Bs, Ts))


# ------------------------------------------------------------------ 4. deney planı ve config.pbtxt (yalnız metin)
YAZ("\n=== 4. Deney planı ===")
YAPI = []                                               # (ad, bmax, D s, örnek)
for ni in (1, 2):
    YAPI.append((f"kapalı/{ni}ö", 1, 0.0, ni))
for D in (0.0, 2e-3, 8e-3):
    for ni in (1, 2):
        YAPI.append((f"açık D={1000 * D:g}/{ni}ö", BMAX, D, ni))
YAZ("yapılandırma           dynamic_batching   max_queue_delay_microseconds   instance_group count")
for ad, bm, D, ni in YAPI:
    YAZ(f"{ad:20s}  {'yok' if bm == 1 else 'var':16s}   {'-' if bm == 1 else int(D * 1e6):28}   {ni:3d}")


def config_pbtxt(dinamik, D_us, ornek):
    """0021'deki yolo11n config.pbtxt metninden türetir (örnek sayısı, dinamik batch bloğu)."""
    c = re.sub(r"count: \d+", f"count: {ornek}", NS["CONFIG_ORT"])
    c = re.sub(r"dynamic_batching \{[^}]*\}\n",
               f"dynamic_batching {{ max_queue_delay_microseconds: {D_us} }}\n" if dinamik else "", c)
    return c


YAZ("\nconfig.pbtxt (yalnız metin; Triton ÇALIŞTIRILMADI) — açık, D = 2 ms, 2 örnek:")
YAZ(config_pbtxt(True, 2000, 2).rstrip())
YAZ("config.pbtxt — kapalı, 1 örnek: dynamic_batching bloğu yok; farkı:",
    "dynamic_batching" in config_pbtxt(False, 0, 1) and "VAR (hata)" or "blok yok (doğru)")
PA_TEK = ("perf_analyzer -m yolo11n -u localhost:8100 -i http --shape goruntu:3,640,640 "
          "--concurrency-range {C}:{C} --measurement-interval 5000 --percentile=95 -f {csv}")
YAZ("sunucu (ÇALIŞTIRILMADI): tritonserver --model-repository=/modeller --http-port=8100 --grpc-port=8101 --metrics-port=8102")
YAZ("istemci (ÇALIŞTIRILMADI, C başına bir çağrı):", PA_TEK.format(C="<C>", csv="tarama_<C>.csv"))
PA_SUTUN = ["Concurrency", "Inferences/Second", "Server Queue", "Server Compute Infer", "p50 latency", "p95 latency", "p99 latency"]


def perf_analyzer_tarama(cs, csv_yol, model_url="localhost:8100"):
    """Gerçek perf_analyzer ile C taraması; her C için -f CSV'sini okuyup tek dosyada birleştirir.
    Bu makinede perf_analyzer yok: çağrılırsa FileNotFoundError yerine açık ileti verir."""
    if shutil.which("perf_analyzer") is None:
        YAZ("perf_analyzer bulunamadı: ÇALIŞTIRILMADI")
        return None
    satir = []
    for C in cs:
        gecici = Path(csv_yol).with_name(f"{Path(csv_yol).stem}_{C}.csv")
        komut = PA_TEK.format(C=C, csv=gecici).replace("localhost:8100", model_url).split()
        subprocess.run(komut, check=True, capture_output=True)
        satir.extend(pa_csv_oku(gecici.read_text(encoding="utf-8")))
    return satir


def pa_csv_oku(metin):
    """perf_analyzer -f CSV'sini sözlük listesine çevirir (sütun adları Triton belgesindeki adlardır)."""
    return [{k: float(v) for k, v in s.items() if v not in ("", None)} for s in csv.DictReader(io.StringIO(metin))]


perf_analyzer_tarama(CS, GECICI / "pa.csv")

# ------------------------------------------------------------------ 5. canlı tarama
YAZ(f"\n=== 5. Canlı tarama: kapalı döngü, C = {CS[0]}..{CS[-1]}, B_max = {BMAX}, koşu {SURE} s (ısınma {ATLA} s atılır) ===")
YAZ("her nokta tek koşu; GPU kullanımı NVML'den, tüm cihaz (canlı uygulama dahil); hesap doluluğu = batch hesap sürelerinin toplamı / pencere / örnek sayısı")
SATIR = []                                              # her nokta için sözlük
KAYIT = {}                                              # (ad, C) -> canlı kayıt dizisi


def nokta(ad, bm, D, ni, C, sure=SURE):
    t_a = time.perf_counter()
    k, pen = asyncio.run(canli_kapali(C, bm, D, ni, sure, ATLA))
    w0 = float(k[:, 0].min())
    gec = k[:, 2] - k[:, 0]
    bsiz, idx = np.unique(k[:, 1], return_index=True)
    bk = k[idx]
    kuy = k[:, 1] - k[:, 0]
    return dict(ad=ad, bmax=bm, D=D, ni=ni, C=C, n=len(k), p50=1000 * pct(gec, 50), p95=1000 * pct(gec, 95),
                p99=1000 * pct(gec, 99), ort=1000 * float(gec.mean()), X=len(k) / pen, batch=len(k) / len(bsiz),
                kuyruk_ms=1000 * float(kuy.mean()), hesap_ms=1000 * float(k[:, 4].mean()),
                kuyruk_oran=float(kuy.mean() / gec.mean()), gpu=ornekci.ortalama(w0, w0 + pen),
                doluluk=float(bk[:, 4].sum() / pen / ni), pencere=pen), k


for ad, bm, D, ni in YAPI:
    for C in CS:
        s, k = nokta(ad, bm, D, ni, C)
        SATIR.append(s)
        KAYIT[(ad, C)] = k
        gc.collect()
    print(f"  {ad} tamam", file=sys.stderr)
bellek_tepe = max(m for t, u, m in ornekci.kayit)
YAZ(f"tarama bitti; tepe cihaz belleği {bellek_tepe / 2**30:.2f} GiB (taban en çok {TABAN_BELLEK / 2**30:.2f} GiB; fark {(bellek_tepe - TABAN_BELLEK) / 2**30:.2f} GiB)")

# ------------------------------------------------------------------ 6. benzetim: ham ve kalibre
cal = {1: {}, 2: {}}
for s in SATIR:
    k = KAYIT[(s["ad"], s["C"])]
    bsiz, idx = np.unique(k[:, 1], return_index=True)
    for kk, ic in zip(k[idx, 3], k[idx, 4]):
        cal[s["ni"]].setdefault(int(kk), []).append(ic)
cal_t = {ni: {kk: float(np.median(v)) for kk, v in cal[ni].items()} for ni in (1, 2)}


def tfn_kal(ni):
    ks = np.array(sorted(cal_t[ni]), float)
    ts = np.array([cal_t[ni][int(x)] for x in ks])
    return lambda k: float(np.interp(k, ks, ts))


YAZ("\nkalibre t(B): canlı koşulardaki batch hesap süresi medyanı (ms), batch boyutu başına")
for ni in (1, 2):
    YAZ(f"  {ni} örnek: " + "  ".join(f"{kk}:{1000 * cal_t[ni][kk]:.2f}" for kk in sorted(cal_t[ni])))
for s in SATIR:
    for ad_, tf in (("ham", tfn_ham(s["ni"])), ("kal", tfn_kal(s["ni"]))):
        g, b, f = simule_kapali_n(s["C"], s["bmax"], s["D"], tf, s["ni"], 5000)
        s[f"sim_{ad_}_p95"] = 1000 * pct(g, 95)
        s[f"sim_{ad_}_X"] = len(g) / f
        s[f"sim_{ad_}_batch"] = float(np.mean(b))

# ------------------------------------------------------------------ 7. tablolar
YAZ("\n=== 6. Sonuç tabloları ===")
for ad, bm, D, ni in YAPI:
    YAZ(f"\n-- {ad}: batch {'kapalı' if bm == 1 else 'açık'}, max_queue_delay {int(D * 1e6)} us, {ni} örnek")
    YAZ("   C |   p50 ms   p95 ms   p99 ms | istek/s  C/X ms  ort.batch  kuyruk ms  hesap ms  kuyruk/toplam  GPU %  hesap dol. | benz.ham p95  istek/s | benz.kal p95  istek/s")
    for s in [x for x in SATIR if x["ad"] == ad]:
        YAZ(f"{s['C']:4d} | {s['p50']:8.2f} {s['p95']:8.2f} {s['p99']:8.2f} | {s['X']:7.1f}  {1000 * s['C'] / s['X']:6.2f}  {s['batch']:9.2f}  {s['kuyruk_ms']:9.2f}  {s['hesap_ms']:8.2f}  {s['kuyruk_oran']:13.3f}  {s['gpu']:5.1f}  {s['doluluk']:10.3f} | "
            f"{s['sim_ham_p95']:12.2f} {s['sim_ham_X']:8.1f} | {s['sim_kal_p95']:12.2f} {s['sim_kal_X']:8.1f}")

# ------------------------------------------------------------------ 8. CSV ve geri okuma
YAZ("\n=== 7. CSV (perf_analyzer -f sütun adları + yapılandırma ve benzetim sütunları) ===")
csv_yol = CIKTI / "0022_tarama.csv"
alanlar = ["yapilandirma", "dinamik_batch", "max_queue_delay_us", "ornek_sayisi", *PA_SUTUN, "ort_batch", "kuyruk_toplam_orani",
           "gpu_kullanimi_pct", "hesap_doluluk", "sim_ham_p95_us", "sim_ham_ips", "sim_kal_p95_us", "sim_kal_ips"]
with open(csv_yol, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=alanlar)
    w.writeheader()
    for s in SATIR:
        w.writerow({"yapilandirma": s["ad"], "dinamik_batch": int(s["bmax"] > 1), "max_queue_delay_us": int(s["D"] * 1e6),
                    "ornek_sayisi": s["ni"], "Concurrency": s["C"], "Inferences/Second": round(s["X"], 2),
                    "Server Queue": round(1000 * s["kuyruk_ms"]), "Server Compute Infer": round(1000 * s["hesap_ms"]),
                    "p50 latency": round(1000 * s["p50"]), "p95 latency": round(1000 * s["p95"]), "p99 latency": round(1000 * s["p99"]),
                    "ort_batch": round(s["batch"], 3), "kuyruk_toplam_orani": round(s["kuyruk_oran"], 4),
                    "gpu_kullanimi_pct": round(s["gpu"], 1), "hesap_doluluk": round(s["doluluk"], 4),
                    "sim_ham_p95_us": round(1000 * s["sim_ham_p95"]), "sim_ham_ips": round(s["sim_ham_X"], 2),
                    "sim_kal_p95_us": round(1000 * s["sim_kal_p95"]), "sim_kal_ips": round(s["sim_kal_X"], 2)})
geri = [dict(r) for r in csv.DictReader(open(csv_yol, encoding="utf-8"))]
pa_geri = pa_csv_oku("Concurrency,Inferences/Second,p95 latency\n" + "\n".join(f"{r['Concurrency']},{r['Inferences/Second']},{r['p95 latency']}" for r in geri))
uyum = all(abs(float(g["p95 latency"]) - 1000 * s["p95"]) <= 1 for g, s in zip(geri, SATIR))
YAZ(f"{csv_yol.name}: {len(geri)} satır, {len(alanlar)} sütun; pa_csv_oku ile geri okuma: {len(pa_geri)} satır, p95 değerleri ölçümle uyuşuyor: {uyum}")

# ------------------------------------------------------------------ 9. benzetim karşılaştırması
YAZ("\n=== 8. Ölçüm ile Ders 0020 benzetimcisi ===")
YAZ("bağıl hata = (benzetim - ölçüm) / ölçüm; medyan mutlak bağıl hata, % (n = nokta sayısı)")
YAZ("grup                         n   ham p95   ham istek/s   kalibre p95   kalibre istek/s")
for ad_g, sec in (("1 örnek, tüm C", lambda s: s["ni"] == 1), ("1 örnek, C < 32", lambda s: s["ni"] == 1 and s["C"] < 32),
                  ("1 örnek, C >= 32", lambda s: s["ni"] == 1 and s["C"] >= 32), ("2 örnek, tüm C", lambda s: s["ni"] == 2),
                  ("2 örnek, C < 32", lambda s: s["ni"] == 2 and s["C"] < 32), ("2 örnek, C >= 32", lambda s: s["ni"] == 2 and s["C"] >= 32)):
    S = [s for s in SATIR if sec(s)]
    h = lambda a, b: 100 * float(np.median([abs(x[a] - x[b]) / x[b] for x in S]))
    YAZ(f"{ad_g:26s} {len(S):3d}   {h('sim_ham_p95', 'p95'):7.1f}   {h('sim_ham_X', 'X'):11.1f}   {h('sim_kal_p95', 'p95'):11.1f}   {h('sim_kal_X', 'X'):15.1f}")
for s in SATIR:
    s["hata_ham_X"] = (s["sim_ham_X"] - s["X"]) / s["X"]
ort_h = {ni: 100 * np.mean([s["hata_ham_X"] for s in SATIR if s["ni"] == ni]) for ni in (1, 2)}
YAZ(f"ham benzetimin istek/s işaretli ortalama hatası: 1 örnek {ort_h[1]:+.1f} %, 2 örnek {ort_h[2]:+.1f} % (artı = benzetim iyimser)")

# ------------------------------------------------------------------ 10. karar
YAZ(f"\n=== 9. Karar: p95 <= {BUTCE_MS:.0f} ms bütçesinde en yüksek istek/s ===")
uygun = [s for s in SATIR if s["p95"] <= BUTCE_MS]
sirali = sorted(uygun, key=lambda s: -s["X"])
YAZ(f"bütçeyi sağlayan nokta: {len(uygun)} / {len(SATIR)}")
YAZ("yapılandırma           bütçe altında en yüksek istek/s   o noktada C   p95 ms   ort.batch   bütçe dışı ilk C")
for ad, bm, D, ni in YAPI:
    S = [s for s in SATIR if s["ad"] == ad]
    ok = [s for s in S if s["p95"] <= BUTCE_MS]
    dis = [s["C"] for s in S if s["p95"] > BUTCE_MS]
    if ok:
        b = max(ok, key=lambda s: s["X"])
        YAZ(f"{ad:20s}  {b['X']:30.1f}   {b['C']:11d}   {b['p95']:6.2f}   {b['batch']:9.2f}   {(dis[0] if dis else '-')!s:>14}")
    else:
        YAZ(f"{ad:20s}  {'yok':>30}")
YAZ("\nilk 5 nokta (istek/s'ye göre):")
for s in sirali[:5]:
    YAZ(f"  {s['ad']:20s} C={s['C']:2d}  p95 {s['p95']:6.2f} ms  istek/s {s['X']:7.1f}  ort.batch {s['batch']:5.2f}  kuyruk/toplam {s['kuyruk_oran']:.3f}")
ilk2 = []
for s in sirali:
    if s["ad"] not in [x["ad"] for x in ilk2]:
        ilk2.append(s)
    if len(ilk2) == 2:
        break
YAZ("\ntekrarlanabilirlik: en iyi iki yapılandırmanın noktası 3 kez daha ölçülür (ortalama ± örnek standart sapması, n-1)")
yap = {y[0]: y for y in YAPI}
tekrar_sonuc = []
for s0 in ilk2:
    ad, bm, D, ni = yap[s0["ad"]]
    P95, XX = [s0["p95"]], [s0["X"]]
    for _ in range(3):
        s, _k = nokta(ad, bm, D, ni, s0["C"])
        P95.append(s["p95"])
        XX.append(s["X"])
    tekrar_sonuc.append((ad, s0["C"], P95, XX))
    YAZ(f"  {ad:20s} C={s0['C']:2d}  p95 ort {np.mean(P95):6.2f} ± {np.std(P95, ddof=1):5.2f} ms (en büyük {max(P95):6.2f})  istek/s ort {np.mean(XX):7.1f} ± {np.std(XX, ddof=1):5.1f}  [4 koşu: {', '.join(f'{x:.0f}' for x in XX)}]")
if len(tekrar_sonuc) == 2:
    (a1, c1, p1, x1), (a2, c2, p2, x2) = tekrar_sonuc
    se = np.hypot(np.std(x1, ddof=1) / 2, np.std(x2, ddof=1) / 2)
    YAZ(f"  istek/s farkı {np.mean(x1) - np.mean(x2):.1f}; farkın standart hatası {se:.1f}; z = {(np.mean(x1) - np.mean(x2)) / se:.2f} (n = 4: z < 2 ise fark güvenilir sayılmaz)")
guvenli = [t for t in tekrar_sonuc if max(t[2]) <= BUTCE_MS]
if guvenli:
    sec_ = max(guvenli, key=lambda t: np.mean(t[3]))
    YAZ(f"KARAR (kural: bütçeyi 4 koşuda sağlayan, istek/s ortalaması en yüksek): {sec_[0]}, C = {sec_[1]}: p95 en kötü koşuda {max(sec_[2]):.2f} ms; ortalama {np.mean(sec_[3]):.0f} istek/s")
    base = max([s for s in SATIR if s["ad"] == "kapalı/1ö" and s["p95"] <= BUTCE_MS], key=lambda s: s["X"], default=None)
    if base:
        YAZ(f"  karşılaştırma: batch kapalı, 1 örnek, bütçe altında en iyi tek koşu {base['X']:.0f} istek/s (C={base['C']}); oran x{np.mean(sec_[3]) / base['X']:.2f}")
else:
    YAZ("KARAR: bütçeyi 4 koşuda da sağlayan yapılandırma yok (en iyi iki nokta tekrarda aştı)")

# ------------------------------------------------------------------ 10b. gürültü: aynı kural, C = 1
YAZ("\n=== 10. Gürültü: aynı kural iki adla (C = 1: batch kapalı = açık D=0, çünkü kuyrukta hep 1 istek var), 5 koşu ===")
for ad, bm in (("batch kapalı (B_max=1)", 1), ("batch açık D=0 (B_max=16)", BMAX)):
    xs, ps = [], []
    for _ in range(5):
        s, _k = nokta(ad, bm, 0.0, 1, 1)
        xs.append(s["X"])
        ps.append(s["p95"])
    YAZ(f"  {ad:26s} istek/s: {', '.join(f'{x:.0f}' for x in xs)}  ort {np.mean(xs):.1f} ± {np.std(xs, ddof=1):.1f}   p95 ms: {', '.join(f'{p:.1f}' for p in ps)}")
# ------------------------------------------------------------------ 11. şekiller
renk = {"kapalı": "#555555", "açık D=0": "#1f77b4", "açık D=2": "#2ca02c", "açık D=8": "#d62728"}


def stil(ad):
    ni = int(ad.split("/")[1][0])
    r = [v for k, v in renk.items() if ad.startswith(k)][0]
    return r, "-" if ni == 1 else "--", "o" if ni == 1 else "s"


fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
for ad, *_ in YAPI:
    S = [s for s in SATIR if s["ad"] == ad]
    r, ls, mk = stil(ad)
    ax[0].plot([s["C"] for s in S], [s["p95"] for s in S], ls, color=r, marker=mk, ms=4, label=ad)
    ax[1].plot([s["C"] for s in S], [s["X"] for s in S], ls, color=r, marker=mk, ms=4, label=ad)
ax[0].axhline(BUTCE_MS, color="k", lw=0.8, ls=":")
ax[0].text(1.05, BUTCE_MS * 1.05, "bütçe 50 ms", fontsize=8)
for a_, yl in zip(ax, ("p95 gecikme (ms)", "istek/s")):
    a_.set_xscale("log", base=2)
    a_.set_xticks(CS)
    a_.set_xticklabels(CS)
    a_.set_xlabel("istemci eşzamanlılığı C")
    a_.set_ylabel(yl)
    a_.grid(alpha=0.3)
ax[0].set_yscale("log")
ax[1].legend(fontsize=7, ncol=2)
fig.suptitle("Canlı ölçüm: eşzamanlılık taraması (kapalı döngü, YOLO11n, B_max=16)")
fig.tight_layout()
fig.savefig(CIKTI / "0022_tarama.png", dpi=130)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
for ad, *_ in YAPI:
    S = sorted([s for s in SATIR if s["ad"] == ad], key=lambda s: s["C"])
    r, ls, mk = stil(ad)
    ax[0].plot([s["batch"] for s in S], [s["p95"] for s in S], ls, color=r, marker=mk, ms=4, label=ad)
    ax[1].plot([s["batch"] for s in S], [s["X"] for s in S], ls, color=r, marker=mk, ms=4, label=ad)
ax[0].axhline(BUTCE_MS, color="k", lw=0.8, ls=":")
ax[0].set_yscale("log")
for a_, yl in zip(ax, ("p95 gecikme (ms)", "istek/s")):
    a_.set_xlabel("ölçülen ortalama batch boyutu (istek / çalıştırma)")
    a_.set_ylabel(yl)
    a_.grid(alpha=0.3)
ax[1].legend(fontsize=7, ncol=2)
fig.suptitle("Batch boyutuna göre p95 gecikme ve istek/s (her nokta bir C)")
fig.tight_layout()
fig.savefig(CIKTI / "0022_batch_boyutu.png", dpi=130)
plt.close(fig)

fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
for i, (a_, (anah, ad_)) in enumerate(zip(ax, (("p95", "p95 gecikme (ms)"), ("X", "istek/s")))):
    for ni, mk in ((1, "o"), (2, "s")):
        S = [s for s in SATIR if s["ni"] == ni]
        sk = "sim_ham_p95" if anah == "p95" else "sim_ham_X"
        kk = "sim_kal_p95" if anah == "p95" else "sim_kal_X"
        a_.scatter([s[anah] for s in S], [s[sk] for s in S], marker=mk, s=18, facecolors="none", edgecolors="#d62728",
                   label=f"ham t(B), {ni} örnek")
        a_.scatter([s[anah] for s in S], [s[kk] for s in S], marker=mk, s=14, color="#1f77b4", label=f"kalibre t(B), {ni} örnek")
    tum = [s[anah] for s in SATIR] + [s["sim_ham_" + ("p95" if anah == "p95" else "X")] for s in SATIR]
    lo, hi = min(tum) * 0.8, max(tum) * 1.2
    a_.plot([lo, hi], [lo, hi], "k:", lw=0.8)
    a_.set_xscale("log")
    a_.set_yscale("log")
    a_.set_xlabel("ölçüm: " + ad_)
    a_.set_ylabel("benzetim: " + ad_)
    a_.grid(alpha=0.3)
ax[0].legend(fontsize=7)
fig.suptitle("Ders 0020 benzetimcisi ve canlı ölçüm (köşegen = tam uyum)")
fig.tight_layout()
fig.savefig(CIKTI / "0022_benzetim.png", dpi=130)
plt.close(fig)
YAZ("\nşekiller: 0022_tarama.png, 0022_batch_boyutu.png, 0022_benzetim.png; CSV: 0022_tarama.csv")
ornekci.dur = True
```

#### Yapılandırma ve komut metinleri (ÇALIŞTIRILMADI)

Aşağıdakiler Triton'da denenmedi. Bayrak adları Triton belgesinden bilinen biçimdedir; sürümündeki `perf_analyzer --help` ile denetle. `--measurement-interval` bayrağı ve gRPC bayrakları bu derste doğrulanmadı.

```
# yolo11n/config.pbtxt: dinamik batch açık, D = 2 ms, 2 örnek
name: "yolo11n"
backend: "onnxruntime"
max_batch_size: 16
input [ { name: "goruntu"  data_type: TYPE_FP32  dims: [ 3, 640, 640 ] } ]
output [ { name: "cikti"   data_type: TYPE_FP32  dims: [ 84, 8400 ] } ]
instance_group [ { count: 2  kind: KIND_GPU  gpus: [ 0 ] } ]
dynamic_batching { max_queue_delay_microseconds: 2000 }

# dinamik batch kapalı: dynamic_batching bloğunu sil; instance_group count: 1 ya da 2

# sunucu (8000, 1984, 8554, 8555 bu makinede yasak; yönlendirilmiş portlar 8100 ve üstü)
tritonserver --model-repository=/modeller --http-port=8100 --grpc-port=8101 --metrics-port=8102

# istemci: C başına bir çağrı, p95 için --percentile=95, CSV için -f
perf_analyzer -m yolo11n -u localhost:8100 -i http --shape goruntu:3,640,640 --concurrency-range 32:32 --measurement-interval 5000 --percentile=95 -f tarama_32.csv
```

#### Gerçek çıktı

Aşağıdaki metin `asama-8/kod/cikti/0022_cikti.txt` dosyasıdır; ayrıca `0022_tarama.csv` (56 satır, `perf_analyzer -f` sütun adlarıyla: `Concurrency`, `Inferences/Second`, `Server Queue`, `Server Compute Infer`, `p50 latency`, `p95 latency`, `p99 latency`; süreler µs) yazıldı. Sütun adları belgeden alındı; değerler bu betiğin ölçümüdür.

```
=== 1. Elle örnek: kapalı döngü, t(B) = 2 + 0,5 B ms, B_max = 4 ===
 C   batch    D ms   örnek   batch boyutu   gecikme ms   istek/s   kuyruk/toplam   C/istek-s (Little) ms
 8   kapalı    0.0       1              1        19.97     400.0           0.875                   20.00
 8   açık     0.0       1              4         8.00    1000.0           0.500                    8.00
 3   açık     0.0       1              3         3.50     857.1          -0.000                    3.50
 3   açık     2.0       1              3         5.50     545.5           0.364                    5.50
 8   kapalı    0.0       2              1         9.98     800.0           0.750                   10.00
 8   açık     0.0       2              4         4.00    2000.0           0.000                    4.00
elle: C=8 kapalı: t=2,5 ms, X=400, R=C/X=20 ms, kuyruk 1-1/8=0,875; C=8 açık (batch 4): t=4 ms, X=1000, R=8 ms, kuyruk 1-4/8=0,5;
      C=3 D=0: batch 3, t=3,5 ms, X=857,1; C=3 D=2: döngü 2+3,5=5,5 ms, X=545,5, kuyruk 2/5,5=0,364;
      2 örnek, C=8 kapalı: X=2/2,5 ms=800, R=10 ms, kuyruk 1-2/8=0,75; 2 örnek, C=8, B_max=4: X=2x4/4 ms=2000, R=4 ms, kuyruk 0 (C = n B_max)
özdeşlik: simule_kapali (0021) ve simule_kapali_n (n=1): p95 8.000 / 8.000 ms, istek/s 1000.00 / 1000.00
içe aktarılan 0020 simule (açık döngü, sınama): her 10 ms'de bir varış, hizmet 4 ms -> gecikme 4.00 ms (beklenen 4,00)

=== 2. Ortam ===
GPU NVIDIA GeForce RTX 5070 Ti | sürücü 621.14 | Python 3.12.10 | torch 2.15.0+cu132 | onnx 1.23.2 | onnxruntime 1.32.0 | Windows 11 | sağlayıcı CUDAExecutionProvider
Triton: yok (Docker yok); perf_analyzer: yok; model: YOLO11n FP32 640x640 ONNX, B_max = 16
taban (bizim yük yok, 3 s): GPU kullanımı ortalama 42.1 %, en küçük 36 %, en büyük 52 %; kullanılan bellek 6.69 GiB (canlı uygulama dahil)

=== 3. t(B): ONNX Runtime CUDA, 1 örnek ve 2 örnek aynı anda ===
 B   t1 medyan ms   t1 istek/s   t2 (iki örnek aynı anda) ms   iki örnek toplam istek/s   t2/t1
 1          6.945        144.0                        11.427                      175.0    1.65
 2          7.297        274.1                        13.778                      290.3    1.89
 3          7.288        411.6                        18.443                      325.3    2.53
 4          8.077        495.2                        20.499                      390.3    2.54
 6          8.317        721.4                        19.796                      606.2    2.38
 8          9.993        800.6                        22.630                      707.0    2.26
12         13.950        860.2                        29.761                      806.4    2.13
16         16.538        967.5                        35.823                      893.3    2.17

=== 4. Deney planı ===
yapılandırma           dynamic_batching   max_queue_delay_microseconds   instance_group count
kapalı/1ö             yok                -                                1
kapalı/2ö             yok                -                                2
açık D=0/1ö           var                                           0     1
açık D=0/2ö           var                                           0     2
açık D=2/1ö           var                                        2000     1
açık D=2/2ö           var                                        2000     2
açık D=8/1ö           var                                        8000     1
açık D=8/2ö           var                                        8000     2

config.pbtxt (yalnız metin; Triton ÇALIŞTIRILMADI) — açık, D = 2 ms, 2 örnek:
name: "yolo11n"
backend: "onnxruntime"
max_batch_size: 16
input [ { name: "goruntu"  data_type: TYPE_FP32  dims: [ 3, 640, 640 ] } ]
output [ { name: "cikti"   data_type: TYPE_FP32  dims: [ 84, 8400 ] } ]
instance_group [ { count: 2  kind: KIND_GPU  gpus: [ 0 ] } ]
dynamic_batching { max_queue_delay_microseconds: 2000 }
config.pbtxt — kapalı, 1 örnek: dynamic_batching bloğu yok; farkı: blok yok (doğru)
sunucu (ÇALIŞTIRILMADI): tritonserver --model-repository=/modeller --http-port=8100 --grpc-port=8101 --metrics-port=8102
istemci (ÇALIŞTIRILMADI, C başına bir çağrı): perf_analyzer -m yolo11n -u localhost:8100 -i http --shape goruntu:3,640,640 --concurrency-range <C>:<C> --measurement-interval 5000 --percentile=95 -f tarama_<C>.csv
perf_analyzer bulunamadı: ÇALIŞTIRILMADI

=== 5. Canlı tarama: kapalı döngü, C = 1..64, B_max = 16, koşu 2.6 s (ısınma 0.6 s atılır) ===
her nokta tek koşu; GPU kullanımı NVML'den, tüm cihaz (canlı uygulama dahil); hesap doluluğu = batch hesap sürelerinin toplamı / pencere / örnek sayısı
tarama bitti; tepe cihaz belleği 10.60 GiB (taban en çok 6.88 GiB; fark 3.72 GiB)

kalibre t(B): canlı koşulardaki batch hesap süresi medyanı (ms), batch boyutu başına
  1 örnek: 1:8.14  2:9.88  4:10.43  8:17.54  16:22.53
  2 örnek: 1:11.04  2:12.35  4:11.85  8:16.15  16:33.54

=== 6. Sonuç tabloları ===

-- kapalı/1ö: batch kapalı, max_queue_delay 0 us, 1 örnek
   C |   p50 ms   p95 ms   p99 ms | istek/s  C/X ms  ort.batch  kuyruk ms  hesap ms  kuyruk/toplam  GPU %  hesap dol. | benz.ham p95  istek/s | benz.kal p95  istek/s
   1 |     8.55    13.78    16.41 |   111.5    8.97       1.00       0.01      8.62          0.001   72.3       0.961 |         6.95    144.0 |         8.14    122.8
   2 |    16.31    24.66    30.70 |   115.0   17.39       1.00       8.46      8.33          0.493   71.6       0.958 |        13.89    144.0 |        16.29    122.8
   4 |    34.47    48.72    52.96 |   112.0   35.71       1.00      26.53      8.54          0.749   71.8       0.957 |        27.78    144.0 |        32.57    122.8
   8 |    71.67    87.09    92.13 |   110.5   72.40       1.00      63.23      8.67          0.875   72.1       0.958 |        55.56    144.0 |        65.14    122.8
  16 |   138.01   168.52   172.30 |   116.0  137.93       1.00     128.68      8.21          0.938   71.3       0.952 |       111.13    144.0 |       130.28    122.8
  32 |   271.82   300.95   304.79 |   118.0  271.19       1.00     263.52      8.27          0.969   71.1       0.976 |       222.26    144.0 |       260.57    122.8
  64 |   547.28   578.81   583.58 |   116.5  549.36       1.00     537.00      8.31          0.984   72.5       0.968 |       444.51    144.0 |       521.14    122.8

-- kapalı/2ö: batch kapalı, max_queue_delay 0 us, 2 örnek
   C |   p50 ms   p95 ms   p99 ms | istek/s  C/X ms  ort.batch  kuyruk ms  hesap ms  kuyruk/toplam  GPU %  hesap dol. | benz.ham p95  istek/s | benz.kal p95  istek/s
   1 |     8.93    12.80    19.63 |   107.0    9.35       1.00       0.01      9.07          0.001   71.5       0.485 |        11.43     87.5 |        11.04     90.6
   2 |    12.05    19.33    24.55 |   154.5   12.94       1.00       0.01     12.57          0.000   71.8       0.971 |        11.43    175.0 |        11.04    181.2
   4 |    23.92    33.65    42.80 |   158.5   25.24       1.00      12.37     12.29          0.495   73.2       0.974 |        22.85    175.0 |        22.08    181.2
   8 |    43.41    52.69    59.74 |   180.0   44.44       1.00      33.18     10.82          0.749   71.9       0.974 |        45.71    175.0 |        44.15    181.2
  16 |    87.03    96.13    99.23 |   182.5   87.67       1.00      76.24     10.62          0.875   72.0       0.969 |        91.41    175.0 |        88.30    181.2
  32 |   187.92   212.37   220.98 |   168.5  189.91       1.00     178.58     11.67          0.937   71.2       0.984 |       182.83    175.0 |       176.61    181.2
  64 |   403.84   425.14   429.85 |   156.0  410.26       1.00     390.76     12.22          0.969   72.3       0.953 |       365.66    175.0 |       353.21    181.2

-- açık D=0/1ö: batch açık, max_queue_delay 0 us, 1 örnek
   C |   p50 ms   p95 ms   p99 ms | istek/s  C/X ms  ort.batch  kuyruk ms  hesap ms  kuyruk/toplam  GPU %  hesap dol. | benz.ham p95  istek/s | benz.kal p95  istek/s
   1 |     8.26    11.37    12.47 |   117.5    8.51       1.00       0.01      8.12          0.001   72.4       0.955 |         6.95    144.0 |         8.14    122.8
   2 |     9.20    15.12    23.33 |   202.0    9.90       2.00       0.01      9.47          0.001   74.2       0.956 |         7.30    274.1 |         9.88    202.4
   4 |     9.17    13.74    17.94 |   414.0    9.66       4.00       0.01      9.29          0.001   78.0       0.961 |         8.08    495.2 |        10.43    383.7
   8 |    17.95    27.11    32.01 |   416.0   19.23       8.00       0.02     18.68          0.001   86.7       0.971 |         9.99    800.6 |        17.54    456.2
  16 |    23.02    26.67    29.22 |   696.0   22.99      16.00       0.02     22.61          0.001   90.5       0.983 |        16.54    967.5 |        22.53    710.1
  32 |    43.89    48.70    50.49 |   720.0   44.44      16.00      21.86     21.84          0.497   89.8       0.983 |        33.08    967.5 |        45.06    710.1
  64 |    90.00    98.72   102.04 |   712.0   89.89      16.00      67.47     22.25          0.749   90.0       0.990 |        66.15    967.5 |        90.13    710.1

-- açık D=0/2ö: batch açık, max_queue_delay 0 us, 2 örnek
   C |   p50 ms   p95 ms   p99 ms | istek/s  C/X ms  ort.batch  kuyruk ms  hesap ms  kuyruk/toplam  GPU %  hesap dol. | benz.ham p95  istek/s | benz.kal p95  istek/s
   1 |    17.00    22.86    28.07 |    58.0   17.24       1.00       0.01     16.88          0.000   81.2       0.490 |        11.43     87.5 |        11.04     90.6
   2 |    13.86    19.81    23.26 |   142.0   14.08       2.00       0.01     13.77          0.001   78.7       0.489 |        13.78    145.2 |        12.35    161.9
   4 |    14.11    21.79    30.40 |   270.0   14.81       4.00       0.01     14.53          0.001   79.5       0.490 |        20.50    195.1 |        11.85    337.6
   8 |    18.51    24.44    28.19 |   424.0   18.87       8.00       0.02     18.42          0.001   85.0       0.488 |        22.63    353.5 |        16.15    495.3
  16 |    22.26    24.77    25.73 |   720.0   22.22      16.00       0.02     22.02          0.001   89.7       0.495 |        35.82    446.6 |        33.54    477.1
  32 |    38.33    43.30    44.00 |   832.0   38.46      16.00       0.03     37.84          0.001   93.8       0.984 |        35.82    893.3 |        33.54    954.1
  64 |    74.06    81.88    83.88 |   864.0   74.07      16.00      36.93     36.73          0.499   94.0       0.992 |        71.65    893.3 |        67.08    954.1

-- açık D=2/1ö: batch açık, max_queue_delay 2000 us, 1 örnek
   C |   p50 ms   p95 ms   p99 ms | istek/s  C/X ms  ort.batch  kuyruk ms  hesap ms  kuyruk/toplam  GPU %  hesap dol. | benz.ham p95  istek/s | benz.kal p95  istek/s
   1 |    16.72    28.32    30.19 |    59.5   16.81       1.00       2.01     14.37          0.120   77.1       0.855 |         8.95    111.8 |        10.14     98.6
   2 |    14.06    20.05    21.80 |   140.0   14.29       2.00       2.00     11.92          0.141   71.5       0.834 |         9.30    215.1 |        11.88    168.3
   4 |    14.47    22.18    28.33 |   274.0   14.60       4.00       2.00     12.25          0.138   78.2       0.839 |        10.08    396.9 |        12.43    321.9
   8 |    21.43    27.04    33.35 |   364.0   21.98       8.00       2.00     19.55          0.091   85.3       0.889 |        11.99    667.1 |        19.54    409.5
  16 |    22.21    26.29    29.81 |   712.0   22.47      16.00       0.02     22.03          0.001   90.3       0.980 |        16.54    967.5 |        22.53    710.1
  32 |    49.59    57.15    64.86 |   640.0   50.00      16.00      24.74     24.65          0.497   89.8       0.986 |        33.08    967.5 |        45.06    710.1
  64 |    88.41   100.64   102.01 |   712.0   89.89      16.00      66.85     22.06          0.749   90.5       0.981 |        66.15    967.5 |        90.13    710.1

-- açık D=2/2ö: batch açık, max_queue_delay 2000 us, 2 örnek
   C |   p50 ms   p95 ms   p99 ms | istek/s  C/X ms  ort.batch  kuyruk ms  hesap ms  kuyruk/toplam  GPU %  hesap dol. | benz.ham p95  istek/s | benz.kal p95  istek/s
   1 |    14.69    22.04    26.70 |    68.5   14.60       1.00       2.00     12.36          0.138   70.5       0.423 |        13.43     74.5 |        13.04     76.7
   2 |    13.99    21.50    23.99 |   139.0   14.39       2.00       2.00     12.16          0.139   71.6       0.422 |        15.78    126.8 |        14.35    139.4
   4 |    16.34    21.42    27.93 |   246.0   16.26       4.00       2.00     14.06          0.123   80.3       0.432 |        22.50    177.8 |        13.85    288.8
   8 |    20.35    26.76    30.01 |   388.0   20.62       8.00       1.99     18.36          0.096   84.5       0.445 |        24.63    324.8 |        18.15    440.8
  16 |    22.17    27.42    31.96 |   696.0   22.99      16.00       0.02     22.42          0.001   90.5       0.488 |        35.82    446.6 |        33.54    477.1
  32 |    35.88    42.83    45.48 |   880.0   36.36      16.00       0.02     35.87          0.000   94.2       0.986 |        35.82    893.3 |        33.54    954.1
  64 |    79.40    85.69    86.19 |   816.0   78.43      16.00      39.45     39.36          0.498   93.8       1.004 |        71.65    893.3 |        67.08    954.1

-- açık D=8/1ö: batch açık, max_queue_delay 8000 us, 1 örnek
   C |   p50 ms   p95 ms   p99 ms | istek/s  C/X ms  ort.batch  kuyruk ms  hesap ms  kuyruk/toplam  GPU %  hesap dol. | benz.ham p95  istek/s | benz.kal p95  istek/s
   1 |    18.58    27.20    29.37 |    52.5   19.05       1.00       8.01     10.74          0.420   56.9       0.564 |        14.95     66.9 |        16.14     61.9
   2 |    20.29    28.54    30.68 |    97.0   20.62       2.00       8.00     12.16          0.390   67.7       0.590 |        15.30    130.7 |        17.88    111.9
   4 |    23.70    35.48    38.56 |   166.0   24.10       4.00       8.00     15.80          0.331   78.9       0.656 |        16.08    248.8 |        18.43    217.1
   8 |    23.70    28.89    39.99 |   332.0   24.10       8.00       8.00     15.62          0.334   77.0       0.648 |        17.99    444.6 |        25.54    313.3
  16 |    23.50    29.49    37.90 |   664.0   24.10      16.00       0.02     23.57          0.001   89.5       0.978 |        16.54    967.5 |        22.53    710.1
  32 |    47.52    54.61    55.70 |   672.0   47.62      16.00      23.56     23.51          0.497   90.1       0.987 |        33.08    967.5 |        45.06    710.1
  64 |    94.24   108.08   116.84 |   672.0   95.24      16.00      71.26     23.54          0.749   90.0       0.989 |        66.15    967.5 |        90.13    710.1

-- açık D=8/2ö: batch açık, max_queue_delay 8000 us, 2 örnek
   C |   p50 ms   p95 ms   p99 ms | istek/s  C/X ms  ort.batch  kuyruk ms  hesap ms  kuyruk/toplam  GPU %  hesap dol. | benz.ham p95  istek/s | benz.kal p95  istek/s
   1 |    19.01    26.99    29.53 |    51.0   19.61       1.00       8.01     11.16          0.410   64.0       0.285 |        19.43     51.5 |        19.04     52.5
   2 |    19.58    25.00    28.17 |   105.0   19.05       2.00       8.01     10.86          0.420   62.0       0.285 |        21.78     91.8 |        20.35     98.3
   4 |    17.33    21.11    24.00 |   226.0   17.70       4.00       8.00      9.26          0.457   70.6       0.262 |        28.50    140.4 |        19.85    201.5
   8 |    18.91    21.60    24.81 |   416.0   19.23       8.00       8.00     10.91          0.417   80.8       0.284 |        30.63    261.2 |        24.15    331.3
  16 |    16.28    22.58    24.03 |   920.0   17.39      16.00       0.02     17.01          0.001   89.6       0.489 |        35.82    446.6 |        33.54    477.1
  32 |    33.64    41.84    42.42 |   944.0   33.90      16.00       0.03     33.44          0.001   93.7       0.986 |        35.82    893.3 |        33.54    954.1
  64 |    65.84    70.77    73.00 |   984.0   65.04      16.00      32.52     32.57          0.497   94.1       1.001 |        71.65    893.3 |        67.08    954.1

=== 7. CSV (perf_analyzer -f sütun adları + yapılandırma ve benzetim sütunları) ===
0022_tarama.csv: 56 satır, 19 sütun; pa_csv_oku ile geri okuma: 56 satır, p95 değerleri ölçümle uyuşuyor: True

=== 8. Ölçüm ile Ders 0020 benzetimcisi ===
bağıl hata = (benzetim - ölçüm) / ölçüm; medyan mutlak bağıl hata, % (n = nokta sayısı)
grup                         n   ham p95   ham istek/s   kalibre p95   kalibre istek/s
1 örnek, tüm C              28      41.7          35.8          24.7               6.9
1 örnek, C < 32             20      44.5          35.2          33.6               9.7
1 örnek, C >= 32             8      33.6          35.9          11.9               4.7
2 örnek, tüm C              28      16.4          11.3          22.4              14.2
2 örnek, C < 32             20      29.2          16.5          33.6              14.8
2 örnek, C >= 32             8      14.2           6.4          19.0               9.4
ham benzetimin istek/s işaretli ortalama hatası: 1 örnek +40.5 %, 2 örnek -8.1 % (artı = benzetim iyimser)

=== 9. Karar: p95 <= 50 ms bütçesinde en yüksek istek/s ===
bütçeyi sağlayan nokta: 40 / 56
yapılandırma           bütçe altında en yüksek istek/s   o noktada C   p95 ms   ort.batch   bütçe dışı ilk C
kapalı/1ö                                      115.0             2    24.66        1.00                8
kapalı/2ö                                      158.5             4    33.65        1.00                8
açık D=0/1ö                                    720.0            32    48.70       16.00               64
açık D=0/2ö                                    832.0            32    43.30       16.00               64
açık D=2/1ö                                    712.0            16    26.29       16.00               32
açık D=2/2ö                                    880.0            32    42.83       16.00               64
açık D=8/1ö                                    664.0            16    29.49       16.00               32
açık D=8/2ö                                    944.0            32    41.84       16.00               64

ilk 5 nokta (istek/s'ye göre):
  açık D=8/2ö          C=32  p95  41.84 ms  istek/s   944.0  ort.batch 16.00  kuyruk/toplam 0.001
  açık D=8/2ö          C=16  p95  22.58 ms  istek/s   920.0  ort.batch 16.00  kuyruk/toplam 0.001
  açık D=2/2ö          C=32  p95  42.83 ms  istek/s   880.0  ort.batch 16.00  kuyruk/toplam 0.000
  açık D=0/2ö          C=32  p95  43.30 ms  istek/s   832.0  ort.batch 16.00  kuyruk/toplam 0.001
  açık D=0/1ö          C=32  p95  48.70 ms  istek/s   720.0  ort.batch 16.00  kuyruk/toplam 0.497

tekrarlanabilirlik: en iyi iki yapılandırmanın noktası 3 kez daha ölçülür (ortalama ± örnek standart sapması, n-1)
  açık D=8/2ö          C=32  p95 ort  40.10 ±  3.20 ms (en büyük  43.67)  istek/s ort   928.0 ±  77.3  [4 koşu: 944, 960, 992, 816]
  açık D=2/2ö          C=32  p95 ort  44.76 ±  1.47 ms (en büyük  46.07)  istek/s ort   850.0 ±  26.4  [4 koşu: 880, 848, 816, 856]
  istek/s farkı 78.0; farkın standart hatası 40.8; z = 1.91 (n = 4: z < 2 ise fark güvenilir sayılmaz)
KARAR (kural: bütçeyi 4 koşuda sağlayan, istek/s ortalaması en yüksek): açık D=8/2ö, C = 32: p95 en kötü koşuda 43.67 ms; ortalama 928 istek/s
  karşılaştırma: batch kapalı, 1 örnek, bütçe altında en iyi tek koşu 115 istek/s (C=2); oran x8.07

=== 10. Gürültü: aynı kural iki adla (C = 1: batch kapalı = açık D=0, çünkü kuyrukta hep 1 istek var), 5 koşu ===
  batch kapalı (B_max=1)     istek/s: 58, 57, 87, 80, 80  ort 72.4 ± 13.9   p95 ms: 24.7, 25.3, 16.9, 20.1, 19.5
  batch açık D=0 (B_max=16)  istek/s: 82, 58, 87, 68, 72  ort 73.3 ± 11.2   p95 ms: 19.3, 28.7, 18.6, 24.5, 22.3

şekiller: 0022_tarama.png, 0022_batch_boyutu.png, 0022_benzetim.png; CSV: 0022_tarama.csv
```

#### Çıktıyı oku

- **1. bölüm.** Elle örneğin altı satırı kodla aynı: 400 / 1000 / 857,1 / 545,5 istek/s; 2 örnekte 800 ve 2000. `simule_kapali` ile `simule_kapali_n` aynı sayıyı verir (*p*95 = 8,000 ms; *X* = 1000,00); içe aktarılan 0020 `simule` işlevi basit bir durumda beklenen 4,00 ms'yi verir.
- **3. bölüm.** *t*₁(16) = 16,54 ms, *t*₂(16) = 35,82 ms: iki örnek aynı anda çalışınca her biri 2,17 kat yavaşlar; toplam 893 istek/s, tek örneğin 968 istek/s değerinin altında. Küçük *B*'de (*B* = 1) *t*₂/*t*₁ = 1,65 ve toplam 175 istek/s, tek örneğin 144 değerinin üstünde: ikinci örnek yalnız GPU boşken kazandırır (Ders 0021, Bölüm 4).
- **6. bölüm, batch kapalı.** 1 örnekte *X* 110-118 istek/s ve *C*'ye bağlı değil; *C*/*X* doğrusal artar (8,97 → 549 ms). Kuyruk oranı (4)'ün öngördüğü 1 − 1/*C* ile örtüşüyor (0,493, 0,749, 0,875, 0,938, 0,969, 0,984).
- **6. bölüm, batch açık.** 1 örnek, *D* = 0: *X* *C* = 1'de 117,5, *C* = 4'te 414, *C* = 16'da 696, sonra 720 ve 712: *C* ≈ *B*ₘₐₓ'ta düzleşme. Ortalama batch *C*'ye eşit (2,00; 4,00; 8,00), sonra 16,00'da kalıyor.
- ***D* etkisi.** 1 örnek, *C* = 8: *X* = 416 (*D* = 0), 364 (*D* = 2), 332 (*D* = 8); kuyruk oranı 0,001; 0,091; 0,334. *q* ≈ *D*/*R̄*: 8/24,10 = 0,332 ✓. *C* = 16'da üç *D* için de oran 0,001, *C* = 32'de üçü için de 0,497: *D* etkisiz.
- **2 örnek.** *C* ≤ 16 iken ortalama batch *C*'ye eşit ve hesap doluluğu ≈ 0,49: ikinci örnek boşta (Bölüm 2). *C* = 32'de doluluk 0,98'e çıkar ve kuyruk oranı sıfır, *C* = 64'te 0,50 (1 − 32/64).
- **GPU kullanımı.** Taban %42,1. Batch kapalıda %71-73 (hesap doluluğu 0,95-0,98), açıkta *C* ≥ 16 iken %90-94. Kapalıda "GPU %72 meşgul" iken *X* sadece 115 istek/s: yüzde, verimin ölçütü değildir.
- **8. bölüm.** Benzetimci ham *t*(*B*) ile 1 örnekte *X*'i medyan %35,8 hata ve işaretli ortalama +%40,5 ile şişiriyor; kalibre *t*(*B*) ile medyan %6,9. p95 hatası %41,7 → %24,7; *C* ≥ 32'de %33,6 → %11,9. 2 örnekte kalibre iyileştirmiyor (%11,3 → %14,2): *t*₂ iki örneğin aynı anda çalıştığı durumun süresidir, tek çalışırken farklıdır.
- **9. bölüm ve 10. bölüm.** Karar tablosu ve tekrar koşuları Bölüm "Sonuç ve karar"da. Gürültü: aynı kural (*C* = 1, *D* = 0) 5 koşuda 72,4 ± 13,9 ve 73,3 ± 11,2 istek/s; taramanın *C* = 1 noktalarında aynı kural 111,5 ve 117,5 verdi: iki ölçüm blokları arasında yaklaşık 1,6 kat kayma.

![Eşzamanlılık taraması: p95 gecikme ve istek/s, sekiz yapılandırma](gorsel/k3-sek-03.png)

*Şekil 3. Eşzamanlılık taraması (çıktı 6. bölüm). Solda p95 gecikme (log eksen), noktalı çizgi bütçe 50 ms; sağda *X*. Gri: batch kapalı. Mavi, yeşil, kırmızı: açık, *D* = 0, 2, 8 ms. Düz çizgi 1 örnek, kesikli çizgi 2 örnek. Batch kapalı seri hiçbir *C*'de 200 istek/s'yi geçmez; açık seriler yaklaşık 650-1000 istek/s arasında düzleşir.*

![Ölçülen ortalama batch boyutuna göre p95 gecikme ve istek/s](gorsel/k3-sek-04.png)

*Şekil 4. Aynı noktalar ortalama batch boyutuna göre çizildi. Batch boyutu 16'ya ulaşınca *X* düzleşir ve p95 hızla artar: *C*'yi büyütmek batch'i büyütmez, yalnız kuyruğu büyütür (kapalı seri 1'de kalır, *X* sabit).*

![Ders 0020 benzetimcisi ile canlı ölçümün karşılaştırması](gorsel/k3-sek-05.png)

*Şekil 5. Benzetim (dikey) ve ölçüm (yatay); köşegen tam uyum. Kırmızı boş işaret: ham *t*(*B*); mavi dolu işaret: kalibre *t*(*B*). Daire 1 örnek, kare 2 örnek. Verim grafiğinde 1 örnek, ham *t*(*B*) ile köşegenin üstünde (iyimser).*

### Sonuç ve karar

Karar kuralı: p95 ≤ 50 ms olan noktalar arasında *X* en büyük olan; tablodaki en yüksek iki yapılandırmanın noktası 3 kez daha ölçülür ve bütçeyi 4 koşunun hepsinde sağlayan, *X* ortalaması büyük olan seçilir. Aşağıdaki değerler çıktıdan (9. bölüm) alındı; her yapılandırma satırı *tek koşudur*.

![Tablo](gorsel/k3-tab-01.png)

Tekrar (4 koşu, ortalama ± örnek standart sapması): açık *D* = 8 ms, 2 örnek, *C* = 32: p95 40,10 ± 3,20 ms (en kötü 43,67), *X* = 928,0 ± 77,3 (koşular 944, 960, 992, 816). Açık *D* = 2 ms, 2 örnek, *C* = 32: p95 44,76 ± 1,47 ms (en kötü 46,07), *X* = 850,0 ± 26,4 (880, 848, 816, 856). Fark 78,0; SE = 40,8; *z* = 1,91.

> **Karar.** **Kural çıktısı:** açık, *D* = 8 ms, 2 örnek, *C* = 32: en kötü p95 43,67 ms, ortalama 928 istek/s. Batch kapalı, 1 örnekte bütçe altındaki en iyi tek koşu 115 istek/s: oran ×8,07.
>
> **Yorum.** (1) *D* = 8 ile *D* = 2 ayrılamaz (*z* = 1,91); *C* = 32 ≥ *B*ₘₐₓ iken *D* etkisizdir (Bölüm 3), kuyruk oranı 0,000-0,001. (2) *D* > 0 yalnız `C < 16` iken zarar verir (*C* = 8: 416 → 332 istek/s). Bu yüzden önerilen ayar: **dinamik batch açık, *B*ₘₐₓ = 16, `max_queue_delay` en küçük (0-2 ms)**. (3) Örnek sayısı: *C* = 32'de 2 örnek (832-944 istek/s) 1 örnekten (640-720, *C* = 16 ve *C* = 32 noktaları) yüksek çıktı, ama izole *t*₂(16) bunu açıklamıyor (Çıktı 3. bölüm: iki örnek toplamı 893 < 968). İkinci örneğin kazancı bu ölçümle *doğrulanmadı*; bellek ve karmaşıklık maliyeti var. (4) Bütçe payı: 2 örnek, *C* = 32'de p95 41,8-43,3 ms, yani 6,7-8,2 ms marj. Gecikme payı istenirse *C* = 16 çalışma noktası p95'i 22,6-29,5 ms'ye indirir (tek koşu) ve *X*'in büyük kısmını korur (664-920 istek/s; bu aralık da gürültüdür).

Bu sayılar *bu makinede, bu planlayıcıyla, paylaşımlı GPU'da* ölçüldü. Triton'un HTTP/gRPC işleme süresi, serileştirme ve gerçek `perf_analyzer` ile aynı sayıların çıkacağı doğrulanmadı.

### Sık yapılan hatalar

**Hata 1: Tek koşuyla karar vermek.** Belirti: iki ayar arasında %10-%40 fark görüp birini seçmek. Neden: paylaşımlı GPU'da aynı kural farklı sayı verir. Ölçüldü: *C* = 1, *D* = 0 aynı kural 5 koşuda 82, 58, 87, 68, 72 ve 58, 57, 87, 80, 80 istek/s (ortalama 73,3 ± 11,2 ve 72,4 ± 13,9); taramada aynı nokta 111,5 ve 117,5 çıktı. *D* = 2 ve *D* = 8 farkı (850 ve 928) *z* = 1,91. Düzeltme: en az 3-4 tekrar, *z* ya da yayılım; kuramın "etkisiz" dediği farkı gürültü say.

**Hata 2: GPU kullanımı yüzdesini verim sanmak.** Belirti: "GPU %72 dolu, yetiyor" demek. Neden: NVML çekirdeğin çalıştığı *zaman payını* verir. Ölçüldü: batch kapalı, 1 örnek: NVML %71-73, hesap doluluğu 0,95-0,98, ama *X* = 110-118 istek/s; açık: NVML %90, *X* = 700 istek/s. Aynı GPU, 6 kat fark. Taban (bizim yük yok) %42,1: cihazda başka uygulama var. Düzeltme: verimi istek/s ve ortalama batch ile oku; GPU yüzdesini yalnız "boşta mı" kontrolü için kullan.

**Hata 3: Düşük eşzamanlılıkla tarayıp D'ye karar vermek.** Belirti: *C* ≤ 8 taramasında *D* = 0 hep kazanır, *D*'nin faydası görünmez. Neden: kapalı döngüde `C < B_(max)` iken kuyruk dolamaz; pencere yalnız bekletir (Bölüm 3). Ölçüldü: 1 örnek, *C* = 8: *X* = 416, 364, 332 (*D* = 0, 2, 8). *D*'nin faydası (kuyruğu batch'e doldurma) ancak varışların gelişi dengesiz olduğunda, *açık döngüde* görünür (Ders 0020). Düzeltme: *D* kararı için açık döngü ölçümü (`--request-rate-range`) ekle ya da *D*'yi küçük tut.

**Hata 4: Eşzamanlılığı büyütüp verim beklemek.** Belirti: *C* 32'den 64'e çıktı, verim aynı, gecikme 2 kat. Neden: *C* ≥ *nB*ₘₐₓ iken her batch dolu; fazla istek kuyrukta bekler (4). Ölçüldü: açık, 1 örnek, *D* = 0: *X* = 720 → 712; p95 48,70 → 98,72 ms; kuyruk oranı 0,497 → 0,749. Düzeltme: çalışma noktasını *C* ≈ *nB*ₘₐₓ civarına koy.

**Hata 5: Kapasiteyi ham t(B) tablosundan benzetimle planlamak.** Belirti: benzetim 967 istek/s der, canlı 712 ölçer. Neden: tablo planlayıcı yükü olmadan, ayrı çalışmada alındı; canlı hesap süresi 22,25 ms (tablodaki 16,54 ms'ye karşı %35 uzun). Ölçüldü: ham benzetimin 1 örnekte işaretli ortalama *X* hatası +%40,5. Benzetim p95'i p50'ye yakın verir: açık, 1 örnek, *C* = 32: benzetim 33,08 (ham) ve 45,06 ms (kalibre) ile ölçülen p50 43,89, p95 48,70 ms. Düzeltme: benzetimi şekil kontrolü ve kalibre *t*(*B*) ile kullan; kararı canlı ölçümle ver.

**Hata 6: Sayıları Triton sayısı sanmak.** Belirti: "Triton 928 istek/s verir" demek. Neden: ölçülen planlayıcı bu dersin `canli_kapali` işlevidir; Triton'un istek işleme ve serileştirme ek yükü, gRPC ve çok iş parçacıklı C++ planlayıcısı yok. Düzeltme: Triton kurulabilen bir makinede aynı taramayı `perf_analyzer` ile yinele ve CSV'leri karşılaştır; bu derste `pa_csv_oku` aynı sütun adlarını okur.

**Hata 7: İkinci örneği "bedava hızlanma" saymak.** Belirti: `count: 2` yazıp verimin iki katını beklemek. Neden: GPU zaten doluysa iki örnek aynı GPU'yu paylaşır (*t*₂(16)/*t*₁(16) = 2,17); *C* ≤ *B*ₘₐₓ iken ikinci örnek hiç iş bulmaz (`ρ_g ≈ 0,49`). Düzeltme: *C* ve *B* bölgesine göre ölç; kazanç *z* ile doğrulanmadan bellek harcama.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Kapalı döngü, 1 örnek, *B*ₘₐₓ = 16, *D* = 0, *C* = 64, batch hesap süresi *t*(16) = 22,25 ms. Ortalama gecikme *R* nedir?

a) 22,3 ms

b) 66,8 ms

c) 89,0 ms

d) 44,5 ms

**Soru 2.** Batch kapalı (*B*ₘₐₓ = 1), 2 örnek, *C* = 16. Kuyruk süresinin toplam süreye oranı *q* nedir?

a) 0,125

b) 0,875

c) 0,938

d) 0,500

**Soru 3.** Doymuş bölgede *X* = 832 istek/s ve p95/ortalama oranı *k* = 1,13. Bütçe p95 ≤ 50 ms. Tarama değerleri 1, 2, 4, ..., 64 iken izin verilen en büyük *C* kaçtır?

a) 16

b) 32

c) 36

d) 64

**Soru 4.** 1 örnek, `C = 8 < B_(max)`, *t*(8) = 15 ms, *D* = 5 ms, planlayıcı yükü ihmal. Verim nedir?

a) 400 istek/s

b) 533 istek/s

c) 1600 istek/s

d) 200 istek/s

**Soru 5.** A yapılandırması 4 koşuda 950 ± 80, B yapılandırması 850 ± 40 istek/s (ortalama ± örnek standart sapması). *z* kaçtır ve sonuç nedir?

a) *z* = 0,9: fark yok

b) *z* = 1,1: belirsiz

c) *z* = 2,2: fark güvenilir sayılır

d) *z* = 4,5: kesin

### Kendin yap

1. **Elle hesap.** *t*(*B*) = 3 + 0,4*B* ms, *B*ₘₐₓ = 8, 1 örnek, *D* = 0, *C* = 24. *X*, *R* ve *q* nedir? **Cevap:**  *t*(8) = 3 + 3,2 = 6,2 ms. *C* = 24 ≥ *B*ₘₐₓ: *X* = 8/6,2 ms = 1290,3 istek/s. *R* = *C*/*X* = 24/1290,3 = 18,6 ms (= 3·6,2). *q* = 1 − 8/24 = 0,667: kuyruk 12,4 ms, hesap 6,2 ms. Kod (`simule_kapali_n`) *C* = 24 için ortalama 18,59 ms, *X* = 1290,32 verir.
2. **Bütçeden *C*.** Aynı model, ortalama gecikme ≤ 31 ms. 1 örnekte en büyük *C* kaçtır? 2 örnekte (iki örnek birbirini yavaşlatmıyor varsayımıyla)? **Cevap:**  *R* = *C*/*X* ≤ 31 ms. 1 örnek: *C* ≤ 1290,3·0,031 = 40,0 → 40 (= 5 batch × 6,2 ms = 31,0 ms). 2 örnek: *X* = 2·8/6,2 ms = 2580,6; *C* ≤ 2580,6·0,031 = 80 → 80. Kod: *C* = 40, *n* = 1: ortalama 30,98 ms; *C* = 80, *n* = 2: 30,96 ms. 2 örnek çekişmesiz varsayım; gerçek GPU'da *t*₂ > *t*₁ (çıktı 3. bölüm), yani *C* daha küçük çıkar.
3. **Marj yorumu.** Bir yapılandırma 4 koşuda p95 olarak 40, 44, 48, 44 ms verdi (öğretmek için seçilmiş sayılar). Bütçe 50 ms. Güvenli mi? **Cevap:**  *x̄* = 44, *s* = √((16 + 0 + 16 + 0)/3) = 3,27, SE = 3,27/2 = 1,63. Ortalamanın üst sınırı `44 + 2·1,63 = 47,3 < 50`. Ama tek bir koşunun 50'yi aşma olasılığı: *z* = (50 − 44)/3,27 = 1,84 → normal varsayımla yaklaşık %3. Marj 6 ms ≈ 1,8*s*: kabul edilebilir ama ince; en az 10 koşuyla yinele ya da *C*'yi bir basamak düşür (ör. *C* = 16).

**Medium yazısı fikri.** Başlık: "Dinamik batch ölçerken GPU kullanımı neden yalan söyler?" Üç şekil: (1) batch kapalı ve açık için *X*(*C*); (2) *q* = 1 − *nB*ₘₐₓ/*C* kuramı ve ölçümü üst üste; (3) aynı kuralın 5 koşusu.

## Cevaplar

### Konu 1: Toplu çıkarım ve dinamik batch

#### Önce hatırla

**Soru 1.** Roofline modelinde *I* = FLOP/bayt ve `P = min(P_(tepe), I·B_(bant))`. Ağırlık baytları *W* girdi sayısından bağımsızdır. FLOP ise *B* ile doğrusal artar: *I*(*B*) ≈ *B* *f*/*W* (ağırlık trafiği baskınken). Küçük *B*'de iş bellek sınırlıdır; *B* büyüdükçe *I* artar ve iş hesap sınırına yaklaşır. Bu dersin *t*₀ terimi bu "bir kez ödenen" bedelin kaba bir modelidir.

**Soru 2.** Dışa aktarmada batch eksenini dinamik işaretlersin: `dynamic_axes={"goruntu": {0: "batch"}}` (ya da dinamo yolunda `torch.export.Dim`). Eksen sabit kalırsa motor tek boyut için derlenir; farklı *B* hata verir. Bu derste ekseni *B*, *H*, *W* için dinamik açıyoruz.

**Soru 3.** Geometrik seri: *S* = Σ *ρ*ⁿ için *S* − *ρS* = 1, yani *S* = 1/(1 − *ρ*). Türev: Σ *nρ*ⁿ⁻¹ = 1/(1 − *ρ*)²; *ρ* ile çarp: Σ *nρ*ⁿ = *ρ*/(1 − *ρ*)². Denetim: *ρ* = 1/2 için Σ *n*/2ⁿ = 2; formül 0,5/0,25 = 2. Bölüm 5 bu iki toplamı kullanır.

#### Kendini sına

**Soru 1: b)** Doğru: `B_(1/2) = t_0/c = 6`; oran `B/(B + B_(1/2)) = 24/30 = 0,8` (Bölüm 2). 0,5 *B* = 6 içindir; 0,667 *B* = 12 içindir; 0,9 için *B* = 9·6 = 54 gerekir.

**Soru 2: d)** Doğru: *W* = 1/(*μ* − *λ*) = 1/10 = 100 ms. Gecikme Exp(*μ* − *λ*) olduğundan p95 = ln 20·*W* = 2,996·100 ≈ 300 ms (Bölüm 5, adım 9). 5 ms hizmet süresidir (1/*μ*). Ortalama ile p95'i eşit saymak yanlıştır.

**Soru 3: c)** Doğru: baş istek 5'te geldi; pencere 5 + 2 = 7 ms'de dolar. Batch 8'e ulaşmadı, o zamana dek gelen 3 istek (5; 5,5; 6,5) olduğu gibi gider (Bölüm 3, adım 4). 8 ms'deki dördüncü istek pencereden sonra gelir; sonraki batch'e kalır.

**Soru 4: a)** Doğru: `B^⋆ = λ t_0/(1−λ c) = 1,5·2/(1−0,75) = 12`. Denetim: *t*(12) = 8 ms, 1,5·8 = 12 (Bölüm 4). 3 yalnız payı verir (*λt*₀). Sabit nokta yok yalnız *λc* ≥ 1 için, yani *λ* ≥ 2 için doğrudur.

**Soru 5: b)** Doğru: hesaplanan 4·409 600 = 1 638 400; yararlı 2·409 600 + 2·102 400 = 1 024 000. *η* = 1 − 0,625 = 0,375 (Bölüm 8). %62,5 yararlı orandır. Boşa giden pikselin süreye ne kadar yansıdığı ayrıdır: bu derste ölçülen YOLO11n'de küçük batch'te süre pikselle orantılı artmadı.

### Konu 2: Triton Inference Server ile model sunumu

#### Önce hatırla

**Soru 1.** Sunucu serbestken kuyruktaki en eski istek *D*'den fazla bekletilmez. Kuyruk *B*ₘₐₓ istek tutarsa batch hemen gider; *D* dolarsa batch olduğu gibi gider. Triton'daki karşılıkları `max_batch_size` ve `max_queue_delay_microseconds`'tır. Bu ders bu iki ayarı gerçek bir yapılandırma dosyasına yazar.

**Soru 2.** Motor dinamik şekil için derlenirken en küçük, en sık ve en büyük şekli bilmek zorundadır. Çalışma zamanında bu aralığın dışındaki batch reddedilir. Bu derste plan *B* ∈ [1, 16] için derlenir ve `max_batch_size` bu üst sınırı aşamaz.

**Soru 3.** Kararlı bir sistemde sistemdeki ortalama istek sayısı *L*, varış hızı *λ* ve bir isteğin sistemde geçirdiği ortalama süre *W* için *L* = *λW*. Ders 0020'de M/M/1 için sınadık. Bu derste *L* = eşzamanlılık *C*, *λ* = verim *X* olur: *C* = *X*·*R*.

#### Kendini sına

**Soru 1: b)** Doğru: *C* < *B*ₘₐₓ, kuyruk dolmaz, pencere *D* = 1 ms beklenir; *t*(6) = 2 + 3 = 5 ms. *R* = *D* + *t*(*C*) = 6 ms (Bölüm 3, Durum 1). 5 ms pencereyi unutur. *X* = 6/6 = 1 istek/ms.

**Soru 2: c)** Doğru: `max_batch_size > 0` iken batch ekseni `dims`'te yazılmaz; tam şekil `[−1]+dims` olur (Bölüm 1, adım 2). Diğer seçenekler batch eksenini ikinci kez ekler.

**Soru 3: a)** Doğru: *C* ≥ *B*ₘₐₓ: *X* = 16/10 ms = 1600 istek/s; *R* = *C*/*X* = 48/1600 = 30 ms (Bölüm 3, Durum 2). 10 ms yalnız hesap süresidir; kuyruk payı 1 − 16/48 = 2/3 (20 ms).

**Soru 4: d)** Doğru: *X*₃ = min(3*B*/(*a* + *g*), *B*/*g*) = min(3000, 2000) = 2000 istek/s. 3000 GPU tavanını unutur; 1000 tek örnektir (Bölüm 4).

**Soru 5: b)** Doğru: *B̄* = 1200/100 = 12; kuyruk 3 000 000 *μ*s/1200 = 2500 *μ*s = 2,5 ms (Bölüm 7). 30 ms kuyruğu batch sayısına böler; 100 yürütme sayısıdır.

### Konu 3: Proje: Triton'da dinamik batch ölçümü

#### Önce hatırla

**Soru 1.** Kuyruk hep dolu; her batch *B*ₘₐₓ istek taşır. *X* = *B*ₘₐₓ/*t*(*B*ₘₐₓ). Little yasası *C* = *XR* olduğundan *R* = *C*/*X*. Bu derste bu iki satırı ölçümle sınayacağız.

**Soru 2.** Kuyruk *B*ₘₐₓ'a ulaşamaz; her döngüde en eski istek *D* bekler. *R* = *D* + *t*(*C*), *X* = *C*/(*D* + *t*(*C*)). Pencere yalnız gecikme ve verim kaybı getirir.

**Soru 3.** Ölçülen *t*(*B*) tablosundan (doğrusal ara değer). Süre her batch'te aynıdır; süre değişkenliği yoktur. Kapalı döngüde p95 bu yüzden p50'ye çok yakın çıkar ve benzetim kuyruktaki dalgalanmayı göremez. Bu derste farkı sayıyla göreceğiz.

#### Kendini sına

**Soru 1: c)** Doğru: *X* = 16/22,25 ms = 719 istek/s; *R* = *C*/*X* = 64/719 = 89,0 ms (kimlik (5): *C* *t*/*B*ₘₐₓ = 64·22,25/16 = 89,0). 66,8 ms yalnız kuyruk süresidir (*q* = 0,75); 22,3 ms yalnız hesaptır.

**Soru 2: b)** Doğru: (4): *q* = 1 − *nB*ₘₐₓ/*C* = 1 − 2/16 = 0,875 (ölçülen 0,875). 0,938 tek örneğin değeridir (1 − 1/16); 0,125 hizmetteki payıdır.

**Soru 3: b)** Doğru: *C* ≤ *Xb*/*k* = 832·0,05/1,13 = 36,8. Taranan değerlerden en büyüğü 32. 36 taranan değer değildir; 64 bütçeyi aşar (*R* ≈ 77 ms).

**Soru 4: a)** Doğru: *X* = *C*/(*D* + *t*(*C*)) = 8/(5 + 15) ms = 400 istek/s (Bölüm 3). 533 pencereyi unutur (8/15 ms); 1600 yalnız *D*'ye böler.

**Soru 5: c)** Doğru: `SE_A = 80/2 = 40`, `SE_B = 40/2 = 20`, `SE_(fark) = √(1600 + 400) = 44,7`; *z* = 100/44,7 = 2,24. Standart sapmayı √*m*'ye bölmeyi unutursan *z* = 100/89,4 = 1,1 çıkar (Bölüm 5). *m* = 4 ile bile kesinlik yok; yalnız eşik 2 aşıldı.

## Ders özeti

- Verim V(B) = (1/c)·B/(B + B½), B½ = t₀/c. Verim tavanı 1/c'dir; batch'i yaklaşık 9B½'nin ötesine büyütmek verimi tavanın %10'undan azı kadar artırır ama gecikmeyi artırmaya devam eder. M/M/1'de W = 1/(μ−λ) ve p95 = 2,996·W.
- Kapalı döngüde C ≤ B\_max için R = D + t(C), X = C/(D + t(C)). C ≥ B\_max için X = B\_max/t(B\_max), R = C/X. Bütçe R ≤ R\_max ise C ≤ R\_max·X olan en büyük C seçilir. Triton sunucusu bu makinede çalıştırılmadı; ölçülen ile yalnız metin olan işaretlidir.
- C ≥ nB\_max iken kuyruk oranı q = 1 − nB\_max/C ve X = nB\_max/t\_n(B\_max). Eşzamanlılığı nB\_max'ın ötesine çıkarmak yalnız kuyruk uzatır. Açık, D = 8 ms, 2 örnek, C = 32: en kötü p95 43,67 ms, ortalama 928 istek/s.

## Gezinme

- Önceki ders: Derin Öğrenme 8.3 — ONNX, TensorRT ve OpenVINO (yakında)
- Sonraki ders: Derin Öğrenme 8.5 — Video hattı ve kenar cihazlar (yakında)
- Aşama dizini: [Derin Öğrenme 8 — Üretim, hız ve ML sistemleri: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-8/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [NVIDIA Triton Inference Server belgesi](https://docs.nvidia.com/deeplearning/triton-inference-server/) — Konu 1: . Bu derste kullanılan sayfa: `user-guide/docs/user_guide/batcher.html` (dinamik batcher: `preferred_batch_size`, `max_queue_delay_microseconds`, kuyruk sınırları). Kurala ilişkin iddialar bu sayfadan alındı (2026-12-03'te okundu). Triton bu makinede çalıştırılmadı; Ders 0021'de yapılandırma, Ders 0022'de ölçüm. Konu 2: . Bu derste okunan sayfalar (2026-12-03): `user-guide/docs/user_guide/batcher.html` (dinamik batcher: `preferred_batch_size`, `max_queue_delay_microseconds`), `model_configuration.html` (`max_batch_size` ve `dims`, `instance_group`, `platform: "tensorrt_plan"`), `ensemble_models.html` (`ensemble_scheduling`, `input_map`, `output_map`), `metrics.html` (sayaç adları, `8002/metrics`). Triton bu makinede çalıştırılmadı; sayfaların söylemediği her şey (BLS, `perf_analyzer` bayrakları, arka uç dizeleri `onnxruntime` ve `python`, port bayrakları) genel bilgidir ve metinde işaretlidir. Ders 0022 gerçek sunucuda ölçer. Konu 3: . Ders 0021'de okunan sayfalar (`user-guide/docs/user_guide/batcher.html`: `max_queue_delay_microseconds`; `model_configuration.html`: `max_batch_size`, `dims`, `instance_group`; `metrics.html`: sayaç adları). Bu derste yeni sayfa okunmadı. `perf_analyzer` bayrakları ve CSV sütun adları genel bilgidir, Triton bu makinede çalıştırılmadı ve metinde işaretlidir; `--measurement-interval` doğrulanmadı.

Kaynak 2:  — Konu 1: ONNX Runtime belgesi ([onnxruntime.ai/docs](https://onnxruntime.ai/docs)): CUDA yürütme sağlayıcısı, `IOBinding`. Sürüm kurulu paketten okundu: onnxruntime-gpu 1.32.0. Konu 2: ONNX Runtime belgesi ([onnxruntime.ai/docs](https://onnxruntime.ai/docs)): CUDA yürütme sağlayıcısı, `IOBinding`. Sürüm kurulu paketten okundu: onnxruntime-gpu 1.32.0. Konu 3: ONNX Runtime belgesi ([onnxruntime.ai/docs](https://onnxruntime.ai/docs)): CUDA yürütme sağlayıcısı, `IOBinding`. Sürüm kurulu paketten okundu: onnxruntime-gpu 1.32.0.

Kaynak 3:  — Konu 1: Kuyruk kuramı için kaynak notunda kaynak yoktur. M/M/1 sonuçları bu derste baştan türetildi ve benzetimle sınandı.

Kaynak 4:  — Konu 2: TensorRT Developer Guide ve Python API ([docs.nvidia.com/deeplearning/tensorrt](https://docs.nvidia.com/deeplearning/tensorrt/)): optimizasyon profili ve plan derleme (Ders 0014). Sürüm kurulu paketten: TensorRT 11.5.0.63.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
