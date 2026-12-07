# Derin Öğrenme 8.2 — Model sıkıştırma: nicemleme, PTQ, QAT, FP8, budama ve damıtma

Derin Öğrenme Türkçe · Aşama 8 · Ders 8.2 · Okuma süresi: yaklaşık 292 dk

**Bu dersin sonunda:**

- Afin nicemlemeyi r = s(q − z) olarak kurar, asimetrik ve simetrik ölçek ile sıfır noktasını türetir, s²/12 hata varyansını ispatlar, tamamen tamsayı bir matris çarpımını float sonuçla karşılaştırırsın.
- Eğitim sonrası nicemleme akışını kurar, kalibrasyon kümesini seçer, min-max, yüzdelik, KL ve MSE ile kırpma eşiğini bulur, BatchNorm katlamayı türetir, katman başına duyarlılık tablosu çıkarırsın.
- Sahte nicemleme düğümünü yazar, düz-geçiş tahmincisinin gradyanını ve yanlılığını türetir, LSQ'nun ölçek türevini çıkarır, PTQ ile QAT farkını standart hatasıyla raporlarsın.
- FP16, BF16, E4M3 ve E5M2 biçimlerinin sabitlerini bit düzeninden türetir, INT8 ile FP8'in SQNR'ını karşılaştırır, MXFP4 ve NVFP4'ü elle hesaplar, katman başına hata birikimini ölçersin.
- Büyüklük budamasının neden en küçük çıktı hatasını verdiğini türetir, yapısız, 2:4 ve kanal budamasını uygular, Deep Compression'ın üç aşamasını yapar, seyrekliğin hız kazancını Amdahl yasasıyla sınırlar ve ölçersin.
- Sıcaklıklı softmax'ı ve T² çarpanını türetir, öğrenci modeli damıtmayla eğitir, gecikme bütçesine göre budama ile damıtma arasında karar verirsin.
- Her konunun NumPy ve PyTorch kodunu çalıştırır, sonucu kâğıttaki hesapla karşılaştırırsın.

## Bu derste

- Konu 1: Nicemleme: ölçek ve sıfır noktası
- Konu 2: Eğitim sonrası nicemleme ve kalibrasyon
- Konu 3: Nicemlemeye duyarlı eğitim ve düz-geçiş tahmincisi
- Konu 4: FP16, FP8 ve INT8: doğruluk kaybı
- Konu 5: Budama ve seyreklik
- Konu 6: Bilgi damıtma ve verimli öğrenci mimarisi

## Konu 1: Nicemleme: ölçek ve sıfır noktası

### Önce hatırla

Üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0001).** Aritmetik yoğunluk *I* neyin oranıdır? *I* küçükse çekirdek hangi tavana çarpar?

**Soru 2.** Soru 2 (olasılık): *e* ∼ *U*(−*a*, *a*) ise Var(*e*) nedir?

**Soru 3.** Soru 3 (Aşama 3, Ders 0027): FP16 kaç bit, kaç tanesi mantis? INT8 ile temel fark ne?

### Neden gerekli

Eğitilmiş bir ağ FP32 ağırlık ve aktivasyonla çalışır. Çıkarımda her sayı için iki maliyet ödersin: sayıyı bellekten taşımak ve onunla çarpıp toplamak. Nicemleme (quantization) ikisini de küçültür. Nagel ve diğ. (2021, §2.1) çarpıp-biriktirme işlemi (MAC) ile veri taşımanın çıkarım enerjisinin çoğunu harcadığını yazar; INT8 hem taşınan veriyi hem de MAC biriminin boyutunu ve enerjisini azaltır.

- **Bellek trafiği.** FP32 bir sayı 4 bayttır, INT8 1 bayt. Bellek-bağımlı işlerde (öğe-öğe işlemler, küçük yığın, ağırlık okuma) süre bayt sayısıyla orantılıdır. Kod 9. bölüm: 64 Mi öğelik kopya FP32 için 0,700 ms, INT8 için 0,172 ms; oran 4,07.
- **Tamsayı tensör çekirdeği.** INT8 çarpımı INT32 biriktiriciye toplar. Aynı GPU'da 4096³ matris çarpımı INT8 ile 0,419 ms (328 TOPS), FP16 ile 1,389 ms (99 TFLOPS), FP32 ile 4,088 ms (33,6 TFLOPS) sürdü. Bu işte hız veri baytından değil, birim zamanda yapılan işlem sayısından gelir.

Hızlanma bedavaya gelmez. 256 sayıyla (INT8) sürekli bir aralığı temsil edersin; hata girer. Bu dersin işi iki şeydir: (1) hatayı ölçek *s* ve sıfır noktası *z* ile kontrol etmek; (2) bütün hesabı tamsayıyla yapabilmek için *s* ve *z*'nin matris çarpımında nereye gittiğini kurmak. Aralığı *nasıl seçeceğimiz* (kalibrasyon) Ders 0007'nin, eğitim sırasında öğrenmesi Ders 0008'in konusudur. LLM'e özgü yöntemler (GPTQ, AWQ, NF4) Aşama 7, Ders 0015 ve 0020'dedir.

### Sezgi

Nicemleme bir cetveldir. Gerçel sayı doğrusunda sürekli bir aralığı alır, 256 çentikli bir cetvele çevirirsin. Çentikler arası uzaklık **ölçek** *s*'dir. Cetvelin 0 çentiği gerçel sıfıra denk gelmeyebilir; gerçel 0'ın düştüğü çentik **sıfır noktası** *z*'dir. İki seçim var:

- **Asimetrik:** cetveli verinin [*r*ₘᵢₙ, *r*ₘₐₓ] aralığına oturt. Hiçbir çentik boşa gitmez; *z* ≠ 0 olur.
- **Simetrik:** cetveli [−max |*r*|, max |*r*|]'ye oturt, *z* = 0. Veri tek yana yaslıysa çentiklerin bir kısmı boşa gider. Karşılığında çarpma sadeleşir.

Şekil 1 elle örnekteki *x* = (−1,2; 0; 0,7; 2,5) vektörünü iki cetvelde gösterir.

![Asimetrik ve simetrik INT8 cetveli aynı gerçel eksende](gorsel/k1-sek-01.png)

*Şekil 1. Aynı gerçel eksende iki INT8 cetveli. Asimetrik cetvel veriyi tam kapsar ve gerçel 0, *q* = *z* = −45 çentiğine düşer. Simetrik cetvel 0'ı ortaya koyar; veri −1,2'den başladığı için sol taraftaki 67 kod hiç kullanılmaz ve adım büyür (0,0197 karşı 0,0145).*

### Matematik: adım adım

**Gösterim.** Küçük harf *s* ve *z* bu derste ölçek ve sıfır noktasıdır; Jacob ve diğ. (2018) büyük *S*, *Z* yazar. Gerçel değer *r*, tamsayı değer *q*. Hedef aralık [*q*ₘᵢₙ, *q*ₘₐₓ]: INT8 için [−128, 127], UINT8 için [0, 255]. *r̂* geri nicemlenmiş değerdir. Hata *e* = *r̂* − *r*. Kaynak kısaltmaları: **J** = Jacob ve diğ. 2018 (arXiv 1712.05877); **K** = Krishnamoorthi 2018 (1806.08342); **N** = Nagel ve diğ. 2021 (2106.08295); **W** = Wu ve diğ. 2020 (2004.09602).

#### 1. Afin eşleme

Çıkarım donanımı yalnız tamsayı toplama ve çarpma yapabilmeli. Bu yüzden eşleme tamsayıdan gerçele *afin* olmalıdır (J §2.1):

![Formül: r = s\,(q - z) \qquad \text{(J 1)}](gorsel/k1-form-01.png)

![Türetme kartı: 1. Afin eşleme](gorsel/k1-tur-01.png)

*Türetme kartı: Afin eşleme (adımlar numaralı).*

#### 2. Asimetrik ölçek ve sıfır noktası

İstenen: gerçel aralığın uçları tamsayı aralığın uçlarına gitsin. Yani *r*ₘᵢₙ ↦ *q*ₘᵢₙ ve *r*ₘₐₓ ↦ *q*ₘₐₓ.

![Türetme kartı: 2. Asimetrik ölçek ve sıfır noktası](gorsel/k1-tur-02.png)

*Türetme kartı: Asimetrik ölçek ve sıfır noktası (adımlar numaralı, sonuç kutusu en altta).*

#### 3. Gerçel sıfır tam temsil edilmeli

J §2.1: "gerçel 0 bir nicemlenmiş değerle tam temsil edilsin" koşulu, sinir ağı işleçlerinin sıfır dolgusuna (zero-padding) dayanmasından gelir. K §2.1 aynı nedenle *z*'nin tamsayı olmasını ister.

![Türetme kartı: 3. Gerçel sıfır tam temsil edilmeli](gorsel/k1-tur-03.png)

*Türetme kartı: Gerçel sıfır tam temsil edilmeli (adımlar numaralı).*

#### 4. Simetrik nicemleme

Sıfır noktasını 0'a kilitle: *z* = 0. Aralık [−*α*, *α*], *α* = max |*r*|. K §2.2 bunu "simetrik nicemleyici", W §3.1.2 "ölçek nicemlemesi" (scale quantization) diye anar.

![Türetme kartı: 4. Simetrik nicemleme](gorsel/k1-tur-04.png)

*Türetme kartı: Simetrik nicemleme (adımlar numaralı, sonuç kutusu en altta).*

#### 5. Yuvarlama hatası ile kırpma hatasının ayrıştırılması

Simetrik nicemleyici *r̂* = *s*·clip(round(*r*/*s*), −127, 127) iki ayrı hata üretir. Eşik *α* = 127 *s* olsun.

![Türetme kartı: 5. Yuvarlama hatası ile kırpma hatasının ayrıştırılması](gorsel/k1-tur-05.png)

*Türetme kartı: Yuvarlama hatası ile kırpma hatasının ayrıştırılması (adımlar numaralı).*

![Kırpma eşiğine göre yuvarlama, kırpma ve toplam hata, log ölçek](gorsel/k1-sek-02.png)

*Şekil 2. *x* ∼ *N*(0, 1), simetrik INT8. Eşik *α* arttıkça kırpma hatası hızla düşer, yuvarlama hatası *α*² ile artar. Toplamın en küçüğü max |*x*|'in solundadır.*

#### 6. Yuvarlama hatasının varyansı: *s*²/12

![Türetme kartı: 6. Yuvarlama hatasının varyansı: s²/12](gorsel/k1-tur-06.png)

*Türetme kartı: Yuvarlama hatasının varyansı: s²/12 (adımlar numaralı).*

![Yuvarlama hatası e/s düzgün dağılımın yoğunluğuna oturur](gorsel/k1-sek-03.png)

*Şekil 3. *U*(−1, 1) verisi, 8 bit: ölçülen *e*/*s* histogramı *U*(−1/2, 1/2) yoğunluğuna oturur; var(*e*)/(*s*²/12) = 0,9997.*

#### 7. Tensör başına ve kanal başına

Bir ağırlık tensörü `W ∈ ℝ^(C×K)` (çıkış kanalı × indirgenen eksen). **Tensör başına:** tek *s*ₜ = max |*W*|/127. **Kanal başına:** her satır *c* için `s_c = max_j|W_cj|/127`.

![Türetme kartı: 7. Tensör başına ve kanal başına](gorsel/k1-tur-07.png)

*Türetme kartı: Tensör başına ve kanal başına (adımlar numaralı).*

![ResNet-50 katmanlarında tensör başına ve kanal başına SQNR](gorsel/k1-sek-04.png)

*Şekil 4. ResNet-50, BN katlanmış ağırlıklar, simetrik INT8. Kanal başına ölçek her katmanda tensör başına ölçeğin üstündedir; en büyük kazanç kanal aralıkları çok farklı katmanlarda.*

#### 8. Tamamen tamsayı matris çarpımı (J §2.2-2.4)

*r*₃ = *r*₁*r*₂; *r*₁ ağırlık (*N*×*N*), *r*₂ aktivasyon. Her biri (J 1) ile nicemlenmiş: `r_α = S_α (q_α − Z_α)`, *α* = 1, 2, 3.

![Türetme kartı: 8. Tamamen tamsayı matris çarpımı (J §2.2-2.4)](gorsel/k1-tur-08.png)

*Türetme kartı: Tamamen tamsayı matris çarpımı (J §2.2-2.4) (adımlar numaralı).*

![Tamamen tamsayı matris çarpımı hattı](gorsel/k1-sek-05.png)

*Şekil 5. Kaynaştırılmış nicemlenmiş katman (J §2.4). Üst sıra INT32 biriktirici hattı; alt sıra yeniden nicemleme: sabit nokta çarpımı, yuvarlamalı kaydırma, *Z*₃ ekleme ve kırpma. ReLU/ReLU6 kırpma sınırının daraltılmasından ibarettir.*

#### 9. *M*'nin sabit noktalı gösterimi

![Türetme kartı: 9. M'nin sabit noktalı gösterimi](gorsel/k1-tur-09.png)

*Türetme kartı: M'nin sabit noktalı gösterimi (adımlar numaralı).*

#### 10. Asimetrik ağırlığın maliyeti

(J 7)'de *Z*₁*a*₂⁽ᵏ⁾ terimi aktivasyon sütun toplamına bağlıdır; veriyle değişir, her kare için yeniden hesaplanır. *Z*₂*ā*₁⁽ⁱ⁾ yalnız ağırlığa bağlıdır; çevrim dışı sapmaya katılır. N §2.4.1 denklem (13) aynı sonucu verir: veriye bağlı terim "fazladan bir kanal eklemek gibi" gecikme ve güç yükü getirir; bu yüzden yaygın seçim *asimetrik aktivasyon, simetrik ağırlık*'tır (*Z*₁ = 0). Bizim örnekte (*C* = 64, *K* = 576, *N* = 256) *a*₂ için *KN* = 147 456 toplama gerekir; çekirdek 2*CKN* = 18 874 368 işlemin %0,78'i. Oran 1/(2*C*)'dir: çıkış kanalı azaldıkça büyür. LLM'de ağırlık sıkıştırma yöntemleri (GPTQ, AWQ, NF4) bu terime farklı yanıt verir: Aşama 7, Ders 0015 ve 0020.

### Elle örnek

#### Örnek 1: 4 elemanlı vektörü INT8'e nicemle

*x* = (−1,2; 0; 0,7; 2,5). *r*ₘᵢₙ = −1,2, *r*ₘₐₓ = 2,5. Hedef INT8 [−128, 127].

![Türetme kartı: Örnek 1: 4 elemanlı vektörü INT8'e nicemle](gorsel/k1-tur-10.png)

*Türetme kartı: Örnek 1: 4 elemanlı vektörü INT8'e nicemle (adımlar numaralı).*

**Simetrik karşılık.** *s* = 2,5/127 = 0,01968504. *x*/*s* = (−60,96; 0; 35,56; 127); *q* = (−61; 0; 36; 127). *r̂* = (−1,20079; 0; 0,70866; 2,5), hata (−0,00079; 0; +0,00866; 0). [−128, −62] aralığındaki 67 kod hiç kullanılmadı. SQNR = 50,34 dB: asimetrikten 1,83 dB kötü, çünkü adım 0,0197 karşı 0,0145.

#### Örnek 2: iki terimli tamsayı iç çarpım

Ağırlık *w* = (0,5; −0,3), simetrik INT8: *s*₁ = 0,01, *z*₁ = 0. Aktivasyon *a* = (0,4; 1,0): *s*₂ = 0,02, *z*₂ = −20. Çıkış: *s*₃ = 0,05, *z*₃ = 10. Gerçel sonuç *w*·*a* = 0,2 − 0,3 = −0,1.

![Türetme kartı: Örnek 2: iki terimli tamsayı iç çarpım](gorsel/k1-tur-11.png)

*Türetme kartı: Örnek 2: iki terimli tamsayı iç çarpım (adımlar numaralı).*

### Kod: sıfırdan ve doğrulama

Dosya: `asama-8/kod/0006_nicemleme.py`. CPU kısmı (1-8. bölüm): `asama-8\.venv-gpu\Scripts\python.exe -X utf8 asama-8\kod\0006_nicemleme.py --kisim cpu`. GPU kısmı (9. bölüm): `python araclar\gpu_calistir.py asama-8\.venv-gpu\Scripts\python.exe -X utf8 asama-8\kod\0006_nicemleme.py --kisim gpu`. Tohum sabit (`default_rng(0)`, `manual_seed(0)`). CPU kısmı birkaç saniye, GPU kısmı bir dakikadan kısa. ResNet-50 ağırlıkları `asama-5/agirlik/` altındaki hazır dosyadan okunur.

**Çekirdek işlevler** (dosyanın ilk bölümü; tam dosya diskte):

- `asimetrik_parametre`, `simetrik_parametre`: Bölüm 2 ve 4'ün formülleri. Aralık önce 0'ı kapsayacak biçimde genişler, *z* yuvarlanır ve aralığa kırpılır.
- `nicemle`, `geri_nicemle`: (J 1)'in iki yönü; *s* ve *z* yayınlanabilir (kanal başına ölçek için).
- `kanal_basina_simetrik`, `tensor_basina_simetrik`: Bölüm 7. Sıfır kanalına *s* = 1.
- `carpani_ayir`, `doyuran_yuvarlayan_ikili_yuksek_carpim`, `yuvarlayan_kaydirma`, `yeniden_nicemle`: Bölüm 9. Eşitlikte sıfırdan uzağa yuvarlama (NumPy'nin `round`'u çifte yuvarlar; Hata 4).

```
"""Ders 0006 — Nicemleme: ölçek ve sıfır noktası.

Bölümler:
  1. Elle örnek: 4 elemanlı vektör, asimetrik ve simetrik INT8, gidiş-dönüş
  2. Gerçel sıfırın tam temsili: tamsayı z ile kesirli z, ReLU ve dolgu
  3. Yuvarlama ve kırpma hatasının ayrıştırılması (Gauss veri, simetrik INT8)
  4. Nicemleme hatasının varyansı s^2/12: varsayım tutunca ve tutmayınca
  5. [-127, 127] ile [-128, 127]: hata ve int16 ara toplamda taşma
  6. Tensör başına ve kanal başına ağırlık nicemleme (ResNet-50 ağırlıkları)
  7. Tamamen tamsayı matris çarpımı (Jacob ve diğ. (4), (7), (11)) ve float ile karşılaştırma
  8. M çarpanının sabit noktalı gösterimi ve yuvarlamalı kaydırma
  9. GPU: INT8 tensör çekirdeği (torch._int_mm) ve bellek trafiği ölçümü

Çalıştırma: 1-8. bölüm yalnız CPU kullanır; 9. bölüm GPU kullanır (GPU kuralı):
  python asama-8/kod/0006_nicemleme.py --kisim cpu
  python araclar/gpu_calistir.py asama-8/.venv-gpu/Scripts/python.exe asama-8/kod/0006_nicemleme.py --kisim gpu
"""
import argparse
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
RN50 = KOK.parents[1] / "asama-5" / "agirlik" / "torch" / "hub" / "checkpoints" / "resnet50-0676ba61.pth"
INT32_MIN, INT32_MAX = -(2 ** 31), 2 ** 31 - 1


# ------------------------------------------------------------------ temel işlemler
def asimetrik_parametre(rmin, rmax, qmin=-128, qmax=127):
    """Ölçek s ve tamsayı sıfır noktası z. Aralık önce sıfırı kapsayacak biçimde genişler."""
    rmin, rmax = min(float(rmin), 0.0), max(float(rmax), 0.0)
    s = (rmax - rmin) / (qmax - qmin)
    z = int(np.clip(np.round(qmin - rmin / s), qmin, qmax))
    return s, z


def simetrik_parametre(amax, qmax=127):
    """Simetrik: z = 0, s = max|r| / qmax."""
    return float(amax) / qmax, 0


def nicemle(r, s, z, qmin, qmax):
    """q = clip(round(r/s) + z, qmin, qmax). s ve z yayınlanabilir (kanal başına)."""
    q = np.round(np.asarray(r, dtype=np.float64) / s) + z
    return np.clip(q, qmin, qmax).astype(np.int64)


def geri_nicemle(q, s, z):
    """r_hat = s (q - z)."""
    return s * (np.asarray(q, dtype=np.float64) - z)


def sqnr_db(x, x_hat):
    return 10.0 * math.log10(np.sum(x ** 2) / np.sum((x - x_hat) ** 2))


def kanal_basina_simetrik(W, qmax=127):
    """Çıkış kanalı (eksen 0) başına simetrik ölçek. Sıfır kanalı s=1 alır (0/0'dan kaçın)."""
    W2 = W.reshape(W.shape[0], -1)
    amax = np.abs(W2).max(axis=1)
    s = np.where(amax > 0, amax / qmax, 1.0)
    q = nicemle(W2, s[:, None], 0, -qmax, qmax)
    return geri_nicemle(q, s[:, None], 0).reshape(W.shape), s


def tensor_basina_simetrik(W, qmax=127):
    s, _ = simetrik_parametre(np.abs(W).max(), qmax)
    return geri_nicemle(nicemle(W, s, 0, -qmax, qmax), s, 0), s


# ------------------------------------------------------- gemmlowp tarzı sabit nokta
def carpani_ayir(M):
    """M = 2^-n * M0, M0 in [0.5, 1); M0 int32 olarak round(2^31 M0)."""
    assert 0.0 < M < 1.0
    m, e = math.frexp(M)              # M = m * 2^e, m in [0.5, 1)
    n = -e
    M0_int = int(round(m * 2 ** 31))
    if M0_int == 2 ** 31:             # m 1'e çok yakınsa yuvarlama taşar
        M0_int //= 2
        n -= 1
    return M0_int, n


def doyuran_yuvarlayan_ikili_yuksek_carpim(a, b):
    """SaturatingRoundingDoublingHighMul: round(a*b / 2^31), sıfırdan uzağa yuvarlar."""
    a = np.asarray(a, dtype=np.int64)
    ab = a * np.int64(b)
    nudge = np.where(ab >= 0, 1 << 30, 1 - (1 << 30))
    t = ab + nudge
    sonuc = np.where(t >= 0, t // (1 << 31), -((-t) // (1 << 31)))   # sıfıra doğru kesme (C bölmesi)
    tasma = (a == INT32_MIN) & (b == INT32_MIN)
    return np.where(tasma, INT32_MAX, sonuc).astype(np.int64)


def yuvarlayan_kaydirma(x, us):
    """RoundingDivideByPOT: round(x / 2^us), eşitlikte sıfırdan uzağa."""
    x = np.asarray(x, dtype=np.int64)
    maske = (1 << us) - 1
    kalan = x & maske
    esik = (maske >> 1) + (x < 0)
    return (x >> us) + (kalan > esik)


def yeniden_nicemle(acc, M0_int, n, z3, qmin, qmax):
    y = yuvarlayan_kaydirma(doyuran_yuvarlayan_ikili_yuksek_carpim(acc, M0_int), n)
    return np.clip(y + z3, qmin, qmax)
```

**Çıktı** (`asama-8/kod/cikti/0006_cikti.txt`, olduğu gibi):

```
=== 1. Elle örnek: 4 elemanlı vektör ===
asimetrik INT8: s = 3.7/255 = 0.01450980
  qmin - rmin/s = -128 + 82.7027 = -45.2973 -> z = -45
  x/s           = [-82.7027   0.      48.2432 172.2973]
  round(x/s)    = [-83   0  48 172]
  q             = [-128  -45    3  127]
  x_hat         = [-1.20431  0.       0.69647  2.49569]
  hata x_hat-x  = [-0.00431  0.      -0.00353 -0.00431]   |hata| <= s/2 = 0.00725: True
asimetrik UINT8: z = 83, q = [  0  83 131 255], q_uint8 - q_int8 = [128 128 128 128], x_hat aynı: True
simetrik INT8: s = 2.5/127 = 0.01968504
  x/s = [-60.96   0.    35.56 127.  ], q = [-61   0  36 127]
  x_hat = [-1.20079  0.       0.70866  2.5    ], hata = [-0.00079  0.       0.00866  0.     ]
  kullanılmayan kod: [-128, -62] -> 67 kod boşa
SQNR asimetrik = 52.17 dB, simetrik = 50.34 dB
--- Örnek 2: iki terimli tamsayı iç çarpım (elle seçilmiş parametreler) ---
  q1 = [ 50 -30], q2 = [ 0 30], (4): -500, (7): -500, float w.a = -0.1000
  M = 0.0040, n = 7, M0_int = 1099511628, sabit nokta çarpım = -256, kaydırma = -2
  q3 = 8, r3_hat = -0.1000; sapma 0.05: q_bias = 250, q3 = 9, r3_hat = -0.0500

=== 2. Gerçel sıfırın tam temsili ===
kesirli z = -45.297297: q(0) = -45, r_hat(0) = s*(q - z) = +0.004314  (sıfır değil)
tamsayı z = -45: q(0) = -45, r_hat(0) = +0.000000
tamsayı z ile temsil edilen aralık: [-1.204314, 2.495686] (istenen [-1.2, 2.5])
ReLU, tamsayı z=0: sıfırların payı 0.500, sıfırlarda ortalama hata +0.000000, tüm ortalama hata -0.000019  (s = 0.018557)
ReLU, kesirli z=0.4: sıfırların payı 0.500, sıfırlarda ortalama hata -0.007423, tüm ortalama hata -0.003681  (s = 0.018557)
3x3 toplam süzgecinde köşe çıktısına 5 dolgu pikselinin katkısı (kesirli z=0.4): -0.037113, tamsayı z: 0

=== 3. Yuvarlama ve kırpma hatası (x ~ N(0,1), n = 1e6, simetrik INT8) ===
ayrıştırma özdeşliği: max |toplam - (yuvarlama + kırpma)| = 5.551e-17
 alfa     s        yuvarlama    P(ic)*s^2/12   kırpma        toplam
 1.00  0.007874  3.5372e-06   3.5379e-06    1.5076e-01    1.5076e-01
 2.00  0.015748  1.9737e-05   1.9742e-05    1.1605e-02    1.1624e-02
 3.00  0.023622  4.6412e-05   4.6379e-05    4.1162e-04    4.5803e-04
 4.00  0.031496  8.2718e-05   8.2662e-05    6.8025e-06    8.9521e-05
 6.00  0.047244  1.8592e-04   1.8600e-04    0.0000e+00    1.8592e-04
 8.00  0.062992  3.3123e-04   3.3067e-04    0.0000e+00    3.3123e-04
bu ızgarada toplam hatanın en küçüğü alfa = 4.00 (max|x| = 5.00); aralık seçimi Ders 0007'de

=== 4. Hata varyansı s^2/12 ===
U(-1,1), 4 bit: s = 0.133333, ort(e) = +2.53e-05, var(e) = 1.4823e-03, s^2/12 = 1.4815e-03, oran = 1.0006
U(-1,1), 6 bit: s = 0.031746, ort(e) = -1.36e-05, var(e) = 8.4060e-05, s^2/12 = 8.3984e-05, oran = 1.0009
U(-1,1), 8 bit: s = 0.007843, ort(e) = +9.51e-07, var(e) = 5.1248e-06, s^2/12 = 5.1262e-06, oran = 0.9997
N(0,1), alfa=4, kırpılmayanlar: var(e) / (s^2/12) = 0.9993
ızgara üstündeki veri (x = k*s): var(e) = 0.000e+00  (s^2/12 = 8.333e-06; varsayım bozuk)
s'ye göre çok dar veri (std = 0.1 s): var(e) = 9.986e-07 = var(x) = 9.986e-07; s^2/12 = 8.333e-06

=== 5. [-127, 127] ile [-128, 127] ===
A: s = max/127, [-127,127]: SQNR = 39.540 dB, kırpılan = 0
B: s = max/128, [-128,127]: SQNR = 39.620 dB, kırpılan = 1 öğe
SQNR farkı B - A = +0.080 dB (beklenen 20*log10(128/127) = 0.068 dB)
int16 ara toplam: (-128)(-128) + (-128)(-128) = 32768 -> int16'da -32768 (taşma)
ağırlık -128 almazsa: |w a| <= 127*128 = 16256 < 2^14 = 16384; iki çarpım <= 32512 <= 32767: True

=== 6. Tensör başına ve kanal başına (ResNet-50 ImageNet ağırlıkları, simetrik INT8) ===
dosya: resnet50-0676ba61.pth, katman sayısı (conv + fc): 54
BN katlanmamış: SQNR ortanca tensör = 29.65 dB, kanal = 38.84 dB; en kötü tensör = 16.67 dB, en kötü kanal = 34.45 dB; kanal aralık oranı (max/min) ortanca = 9.2, oranı 100'ü aşan katman = 15
                max|w| < 1e-6 olan (ölü) çıkış kanalı sayısı: 87
                kanal başına her katmanda >= tensör başına: True
BN katlanmış  : SQNR ortanca tensör = 29.07 dB, kanal = 38.83 dB; en kötü tensör = 16.84 dB, en kötü kanal = 34.45 dB; kanal aralık oranı (max/min) ortanca = 11.2, oranı 100'ü aşan katman = 20
                max|w| < 1e-6 olan (ölü) çıkış kanalı sayısı: 219
                kanal başına her katmanda >= tensör başına: True
en kötü katman (katlanmış, tensör başına): layer4.0.downsample.0, SQNR 16.84 -> 36.25 dB, aralık oranı 35.5
  bu katmanda tensör ölçeği s = 3.388e-02; en dar kanalın max|w| = 1.212e-01 -> 3.58 kod kullanır

=== 7. Tamamen tamsayı matris çarpımı (uint8, Jacob ve diğ. 2.2-2.4) ===
S1 = 2.979068e-03 Z1 = 111; S2 = 1.777453e-02 Z2 = 0; S3 = 1.261104e-02 Z3 = 0
(4) ile (7) birebir aynı: True; int32 çekirdek = int64 çekirdek: True
çekirdek toplam aralığı [1539904, 2128182], sınır 255*255*K = 37454400 < 2^31-1: True
M = S1 S2 / S3 = 4.1988230206e-03 = 2^-7 * 1154163684/2^31 (M0 = 0.5374493469)
tamsayı yeniden nicemleme ile float M çarpımı: eşit 99.695%, en büyük fark 1.0 LSB
tamamen tamsayı sonuç ile float64 ReLU(WX+b): en büyük |hata| = 6.8100e-02 = 5.40 S3, ortalama |hata| = 0.799 S3, SQNR = 33.40 dB
simetrik INT8 ağırlık (Z1 = 0): SQNR = 33.56 dB (asimetrik ağırlık: 33.40 dB)
kanal başına simetrik ağırlık (satır başına M_i): SQNR = 39.35 dB
işlem sayısı (C=64, K=576, N=256): çekirdek 2CKN = 18874368; a2 (veriye bağlı) KN = 147456 (0.78%); a1 (çevrim dışı) CK = 36864; birleştirme ~ 4CN = 65536 (0.35%)

=== 8. M'nin sabit noktalı gösterimi ===
10 000 rastgele M: en büyük göreli hata = 4.607e-10 (sınır (1/2) / (2^31 * 0.5) = 2^-31 = 4.657e-10)
M = 1.234560e-02 (n = 6): 1e6 toplayıcıda eşit 99.2133%, en büyük fark 1.0
M = 3.700000e-04 (n = 11): 1e6 toplayıcıda eşit 99.9739%, en büyük fark 1.0
M = 4.198823e-03 (n = 7): 1e6 toplayıcıda eşit 99.6133%, en büyük fark 1.0
yuvarlayan kaydırma /8: [-12 -11  12  11 -13] -> [-2 -1  2  1 -2] (-12/8 = -1.5 -> -2: eşitlikte sıfırdan uzağa)

=== 9. GPU: INT8 tensör çekirdeği ve bellek trafiği ===
GPU: NVIDIA GeForce RTX 5070 Ti, torch 2.15.0+cu132
_int_mm çıktı tipi torch.int32; ilk 64 satır CPU int64 ile birebir: True
4096^3 matris çarpımı (ortanca, ms): INT8->INT32 0.419 (328.4 TOPS), FP16 1.389 (99.0 TFLOPS), FP32 4.088 (33.6 TFLOPS)
hız oranı: FP16/INT8 = 3.32, FP32/INT8 = 9.77
kopya torch.float32     256 MiB: 0.700 ms, 767 GB/s
kopya torch.float16     128 MiB: 0.349 ms, 770 GB/s
kopya torch.int8         64 MiB: 0.172 ms, 780 GB/s
süre oranı FP32/INT8 = 4.07 (bayt oranı 4)
tepe GPU belleği: 512 MiB
```

**Çıktıyı oku:**

- **1. bölüm:** elle örneğin her sayısı çıkar: *z* = −45, *q* = (−128, −45, 3, 127), SQNR 52,17 ve 50,34 dB. İki terimli örnekte (4) ve (7) ikisi de −500; *n* = 7, *M̂*₀ = 1 099 511 628; sapmasız *r̂*₃ = −0,1, sapmalı −0,05.
- **2. bölüm:** tamsayı *z* ile *r̂*(0) = 0; kesirli *z* ile +0,004314. ReLU'da sıfırlarda hata −0,007423 ve dolgu köşesi −0,037113.
- **3. bölüm:** ayrışım özdeşliği 5,6×10⁻¹⁷. Yuvarlama sütunu, `P_iç·s^2/12` sütunuyla üç basamakta uyuşur. Izgarada en iyi *α* = 4, max |*x*| = 5.
- **4. bölüm:** var(*e*)/(*s*²/12): 4 bitte 1,0006, 6 bitte 1,0009, 8 bitte 0,9997; Gauss verisinde (kırpılmayanlar) 0,9993. Izgara üstü veride hata 0; dar veride *s*²/12 tutmaz.
- **5. bölüm:** [−128, 127] için SQNR farkı +0,080 dB; int16 ara toplam taşar.
- **6. bölüm:** kanal başına her katmanda ≥ tensör başına (`True`); BN katlanınca ölü kanal 87'den 219'a çıkar.
- **7. bölüm:** (4) = (7) birebir, int32 çekirdek = int64 çekirdek. *M* = 4,1988×10⁻³ = 2⁻⁷·0,53745. Tamamen tamsayı sonuç, float64 ReLU(*WX* + *b*)'ye göre: SQNR 33,40 dB, ortalama hata 0,799 *S*₃, en büyük 5,40 *S*₃. Simetrik ağırlıkla 33,56 dB; kanal başına simetrik ağırlıkla 39,35 dB. Tamsayı yeniden nicemleme ile gerçel *M* çarpımı %99,695 eşit, en büyük fark 1 LSB.
- **9. bölüm:** `torch._int_mm` sonucu CPU int64 ile birebir. 4096³: INT8 0,419 ms, FP16 1,389 ms, FP32 4,088 ms. Kopya hızı üç türde 767-780 GB/s; süre oranı FP32/INT8 = 4,07.

### Sık yapılan hatalar

**Hata 1: Aralığı sıfırı kapsatmadan seçmek.** Belirti: *z* [*q*ₘᵢₙ, *q*ₘₐₓ] dışına çıkar, ya da ReLU çıktısında en küçük değerler kırpılır. Neden: *z* = *q*ₘᵢₙ − *r*ₘᵢₙ/*s* ve *r*ₘᵢₙ > 0 ise `z < q_(min)` olur (Bölüm 2, adım 5). Düzeltme: *r*ₘᵢₙ = min(*r*ₘᵢₙ, 0), *r*ₘₐₓ = max(*r*ₘₐₓ, 0). Bedel: aşırı tek yanlı veride çözünürlük kaybı (K §2.1).

**Hata 2: Sıfır noktasını kesirli bırakmak ya da yuvarlamamak.** Belirti: ReLU çıktısında ve dolguda sistematik küçük kayma; katman sayısı arttıkça birikebilir. Neden: gerçel 0 tam temsil edilmez (Bölüm 3). Kodda *z* = 0,4 ile ortalama hata −0,003681, tamsayıyla −0,000019. Düzeltme: *z*'yi tamsayıya yuvarla ve [*q*ₘᵢₙ, *q*ₘₐₓ]'e kırp.

**Hata 3: Simetrik ağırlıkta −128 kodunu kullanmak.** Belirti: INT8 çekirdekte nadir, veriye bağlı taşma; sonuç küçük ama yanlış. Neden: (−128)(−128) çiftlerinin toplamı 32 768 olur ve int16 ara toplama sığmaz; kod int16'da −32 768 gösterir (Bölüm 4, adım 4). Düzeltme: ağırlığı [−127, 127]'ye kırp (K denklem 10, W §3.1.2). Kazanç yalnız 0,068 dB.

**Hata 4: Python'un round'unu donanımın yuvarlamasıyla karıştırmak.** Belirti: kendi simülasyonun donanım çıktısından birkaç kodda ayrılır; kalıcı yanlılık yok ama "bit-birebir" testi tutmaz. Neden: NumPy `np.round` eşitlikte çifte yuvarlar (`np.round(2.5) = 2`, `np.round(0.5) = 0`); gemmlowp tarzı çekirdek sıfırdan uzağa yuvarlar. Ayrıca iki yuvarlama (yüksek çarpım, kaydırma) ayrı ayrı yapıldığı için gerçel çarpımdan 2⁻⁽ⁿ⁺¹⁾ olasılıkla 1 LSB ayrılır (Bölüm 9, adım 4). Düzeltme: bit-birebir karşılaştırma için hedef çekirdeğin yuvarlama kuralını yaz; gerçel referansla en çok 1 LSB farkı kabul et.

**Hata 5: Ağırlığı tensör başına, BN katlandıktan sonra nicemlemek.** Belirti: bazı katmanlarda SQNR 17 dB'ye düşer, doğruluk çöker. Neden: BN katlama kanal aralıklarını açar (katmanların 20'sinde oran > 100); en dar kanal birkaç kod kullanır (`layer4.0.downsample.0`: 3,58 kod, 16,84 dB). Düzeltme: ağırlıkta kanal başına ölçek (aynı katmanda 36,25 dB). Sıfır kanalında *s* = 0 vermemeye dikkat: 0/0.

**Hata 6: Aktivasyonu kanal başına nicemlemek ya da sapmayı INT8'e sığdırmak.** Belirti: tamsayı çekirdek yazılamaz; ya da çıktıda sabit bir kayma. Neden: kanal ölçeği indirgenen eksende değişirse toplamdan dışarı çıkamaz (Bölüm 7, adım 3). Sapmayı INT8 yapmak ölçeği *S*₁*S*₂'den çok kaba bırakır ve hata ortalaması sıfırdan sapar (J §2.4). Düzeltme: aktivasyon tensör başına, sapma INT32 ve ölçeği *S*₁*S*₂.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Gerçel aralık [−2, 6], hedef UINT8 [0, 255]. Asimetrik sıfır noktası *z* nedir?

a) 64

b) 63

c) 85

d) 128

**Soru 2.** Bir tensörde max |*r*| = 2,54, simetrik INT8. *r* = 0,333 hangi koda gider ve geri dönen değer nedir?

a) *q* = 16, *r̂* = 0,32

b) *q* = 17, *r̂* = 0,34

c) *q* = 17, *r̂* = 0,333

d) *q* = 33, *r̂* = 0,66

**Soru 3.** Ölçek *s* = 0,05, veri adım boyunca yaklaşık düzgün ve kırpma yok. Yuvarlama hatasının varyansı nedir?

a) 2,08×10⁻⁴

b) 8,33×10⁻⁴

c) 1,04×10⁻⁴

d) 2,5×10⁻³

**Soru 4.** *s*₁ = 0,004, *s*₂ = 0,05, *s*₃ = 0,1. *M* = 2⁻ⁿ*M*₀, *M*₀ ∈ [0,5; 1) için *n* nedir?

a) 7

b) 9

c) 8

d) 10

**Soru 5.** Ağırlık simetrik (*Z*₁ = 0), aktivasyon asimetrik (*Z*₂ ≠ 0). (J 7)'deki hangi ek işlem çalışma zamanında veriye bağlı kalır?

a) Hiçbiri: kalan −*Z*₂*ā*₁ yalnız ağırlığa bağlıdır, çevrim dışı sapmaya katılır

b) *a*₂⁽ᵏ⁾ her kare için yeniden hesaplanır

c) *ā*₁ ve *a*₂ ikisi de

d) *NZ*₁*Z*₂, çünkü *N* veriye bağlı

### Kendin yap

1. **Elle nicemleme.** *x* = (−0,6; 0; 0,5; 1,8) vektörünü asimetrik INT8'e nicemle: *s*, *z*, *q*, *r̂*, hata. Sonra `asimetrik_parametre`, `nicemle`, `geri_nicemle` ile denetle. **Cevap:**  *s* = 2,4/255 = 0,0094118. −*r*ₘᵢₙ/*s* = 0,6/*s* = 63,75; *z* = round(−128 + 63,75) = round(−64,25) = −64. *x*/*s* = (−63,75; 0; 53,125; 191,25), yuvarlama (−64; 0; 53; 191), *z* ekle: *q* = (−128; −64; −11; 127). *r̂* = *s* (*q* + 64) = *s*·(−64; 0; 53; 191) = (−0,602353; 0; 0,498824; 1,797647). Hata (−0,002353; 0; −0,001176; −0,002353); sınır *s*/2 = 0,004706. Kod aynı *q* ve *r̂* değerlerini verir.
2. **Çarpan ve yeniden nicemleme.** *s*₁ = 0,02, *s*₂ = 0,01, *s*₃ = 0,04. *M*, *n*, *M*₀, *M̂*₀'yi bul. Biriktirici *a* = 1234, *z*₃ = 0 için *q*₃'ü iki yoldan hesapla: gerçel *M* ile ve sabit nokta + kaydırma ile. **Cevap:**  *M* = 0,02·0,01/0,04 = 0,005 = 0,64·2⁻⁷. *n* = 7, *M*₀ = 0,64, *M̂*₀ = round(0,64·2³¹) = round(1 374 389 534,72) = 1 374 389 535. Gerçel: 1234·0,005 = 6,17 → 6. Sabit nokta: 1234·*M̂*₀/2³¹ = 789,76 → 790; 790/128 = 6,17 → 6. İkisi aynı; kodda `yeniden_nicemle(1234, ...)` 6 verir.
3. **Kanal başına kazanç.** İki çıkış kanalı: max |*w*| = 0,5 ve 0,01. Tensör başına ve kanal başına ölçekleri, ikinci kanalın kullandığı kod sayısını ve ikinci kanalın hata varyansının oranını (*s*²/12 varsayımıyla) hesapla. Varsayım burada ne kadar güvenilir? **Cevap:**  Tensör: *s*ₜ = 0,5/127 = 0,003937. İkinci kanal: 0,01/*s*ₜ = 2,54 kod (yaklaşık ±2). Kanal başına: *s*₂ = 0,01/127 = 7,87×10⁻⁵ (127 kod). Varyans oranı (*s*ₜ/*s*₂)² = 50² = 2500; 10 log₁₀ 2500 = 33,98 dB. Varsayım burada zayıftır: kanal tensör ölçeğinde yalnız ∼ 5 kod kaplar (−2…2); değerler birkaç ızgara noktasına toplanır ve hata düzgün olmaz (Bölüm 6, adım 5). Gerçek oran ölçülmelidir; bu derste en kötü katmanda ölçülen kazanç 36,25 − 16,84 = 19,41 dB'dir.

## Konu 2: Eğitim sonrası nicemleme ve kalibrasyon

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0006).** [*r*ₘᵢₙ, *r*ₘₐₓ] aralığını 8 bitlik işaretsiz ızgaraya eşleyen ölçek ve sıfır noktası nedir? Yuvarlama hatasının varyansı neye eşittir?

**Soru 2.** Soru 2 (Aşama 3, Ders 0016): BatchNorm çıkarımda (eval kipinde) hangi işlemi yapar? Hangi istatistikleri kullanır?

**Soru 3.** Soru 3 (Aşama 1, Ders 0006): `D_KL (P‖Q) = Σ_j p_j ln(p_j/q_j)` hangi durumda sonsuz olur? Sıfır olması ne demektir?

### Neden gerekli

Ders 0006 tek bir tensörü INT8'e çevirdi: ölçek, sıfır noktası, tamsayı matris çarpımı. Gerçek bir ağda bu işi yüzlerce tensör için yapman gerekir. Ağırlıkların aralığı bellidir: dosyada dururlar. Aktivasyonların aralığı ise girdiye bağlıdır. Hangi *r*ₘᵢₙ, *r*ₘₐₓ'ı seçeceğini bilmek için modeli örnek verilerle çalıştırman gerekir. Bu işe **kalibrasyon (calibration)** denir.

Eğitim sonrası nicemleme (post-training quantization, PTQ) bu işin tamamıdır: eğitilmiş FP32 modeli alır, gradyan hesaplamadan, küçük bir kalibrasyon kümesiyle INT8 modele çevirir. Eğitim hattına, etiketlere ya da GPU saatlerine gerek yoktur. Bu yüzden üretimde ilk denenen yoldur. TensorRT (Ders 0015), ONNX Runtime (Ders 0013) ve OpenVINO (Ders 0017) aynı adımları kendi araçlarıyla yapar. Bu ders adımları sıfırdan yazar; sonraki dersler araçları kullanır.

PTQ'nun iki tuzağı vardır. Birincisi aykırı değerdir (outlier): tek bir büyük aktivasyon ölçeği büyütür ve geri kalan bütün değerlerin çözünürlüğünü düşürür. İkincisi kalibrasyon kümesidir: kümede olmayan bir koşul (gece görüntüsü, başka kamera) sahada aralık dışına taşar. Bu ders ikisini de ölçer. PTQ yetmezse sıradaki adım nicemlemeye duyarlı eğitimdir (Ders 0008).

**Bu makinede.** ImageNet yok ve torchvision'ın ImageNet ResNet-18 ağırlıkları diskte yok. Bu yüzden ders, torchvision ResNet-18 mimarisini CIFAR-10'a uyarlar (ilk evrişim 3×3 adım 1, ilk maksimum havuzlama yok) ve bu makinede 15 epoch sıfırdan eğitir. Doğruluk CIFAR-10 test kümesinin 10 000 görüntüsünde ölçülür. Kalibrasyon görüntüleri eğitim kümesinden alınır (Wu ve ark. 2020, Ek A.1 de kalibrasyonu eğitim kümesinden yapar). Mimari, BN düzeni ve katman sayısı ImageNet ResNet-18 ile aynıdır; mutlak doğruluk değerleri ImageNet'le karşılaştırılamaz.

### Sezgi

PTQ'yu bir boru hattı olarak düşün. Girdi eğitilmiş modeldir. Önce model sadeleşir: BatchNorm önceki evrişimin içine katlanır, Conv+BN+ReLU tek işlem olur. Sonra nicemlenecek her tensörün yanına bir gözlemci (observer) konur. Kalibrasyon görüntüleri modelden geçer; gözlemciler en küçük, en büyük değeri ya da histogramı toplar. Toplanan istatistikten her tensör için bir kırpma eşiği seçilir. Eşikten ölçek ve sıfır noktası çıkar. En sonda doğruluk ölçülür. Kayıp büyükse hassas katmanlar bulunur ve yüksek duyarlıkta bırakılır.

![Eğitim sonrası nicemleme akışı: katlama, gözlemci, kalibrasyon, aralık seçimi, nicemleme, doğrulama ve duyarlılık döngüsü](gorsel/k2-sek-01.png)

*Şekil 1. PTQ akışı. Üst sıra modeli hazırlar ve istatistik toplar; orta sıra eşikleri seçer ve nicemler; alt sıra doğruluğu yetmeyen modeli kısmi nicemlemeyle onarır. Akış Wu ve ark. (2020) Şekil 5 ile Nagel ve ark. (2021) Şekil 8-9'un birleşimidir.*

İkinci sezgi bir ödünleşimdir (trade-off). 8 bit sana 256 düzey verir. Aralığı geniş tutarsan hiçbir değer kırpılmaz ama düzeyler seyrekleşir: her değer daha kaba yuvarlanır. Aralığı daraltırsan düzeyler sıklaşır ama aralık dışındaki değerler sınıra yapışır. Aşağıdaki şekil bunu tek bir aykırı değerle gösterir. Min-max eşiği aykırı değere kadar uzanır; yedi iç değer 8 düzeyin yalnız 3'ünü kullanır. Kırpılmış eşikte aynı yedi değer 7 düzeye yayılır; aykırı değer ise sınıra iner.

![Aykırı değer: min-max ızgarası ile kırpılmış ızgaranın karşılaştırılması](gorsel/k2-sek-02.png)

*Şekil 2. 3 bitlik işaretsiz ızgara (8 düzey, dikey çizgiler) ve Örnek 1'in sekiz değeri (mavi: iç değerler, turuncu: aykırı değer). Üstte min-max eşiği: adım *s* = 2; iç değerler 0, 2 ve 4'e yuvarlanır. Altta *T* = 3,5: adım *s* = 0,5; iç değerler neredeyse kayıpsız, aykırı değer 3,5'e kırpılır. Hangisinin iyi olduğunu aykırı değerin ne kadar sık ve ne kadar önemli olduğu belirler.*

### Matematik: adım adım

#### 1. PTQ'nun girdisi ve çıktısı

Girdi: eğitilmiş FP32 model `f_θ` ve küçük, etiketsiz bir kalibrasyon kümesi `𝒟_c = {x_1, …, x_N}`. Çıktı: aynı mimari; her nicemlenen tensör *t* için bir nicemleyici (*s*ₜ, *z*ₜ, *q*ₘᵢₙ, *q*ₘₐₓ). PTQ gradyan hesaplamaz ve *θ*'yı eğitmez (Nagel ve ark. 2021, §3; Krishnamoorthi 2018, §3.1). Ağırlığa dokunan tek işlem yuvarlamadır.

Nicemleyici Ders 0006'daki afin eşlemedir (Jacob ve ark. 2018, denklem (1); Nagel ve ark. 2021, denklem (7)):

![Formül: \hat x = s\left[\mathrm{clamp}\left(\mathrm{round}\left(\frac{x}{s}\right) + z;\ q_{min}, q_{max}\right) - z\right]](gorsel/k2-form-01.png)

Izgaranın gerçel sınırları *q*ₘᵢₙ ve *q*ₘₐₓ'ın geri eşlenmesidir: *x*ₗₒ = *s*(*q*ₘᵢₙ − *z*), *x*ₕᵢ = *s*(*q*ₘₐₓ − *z*) (Nagel ve ark. 2021, §2.2). Bu aralığın dışındaki her değer sınıra kırpılır. Bu derste "aralık seçmek", "eşik seçmek" ve "ölçek seçmek" aynı işi anlatır: [*x*ₗₒ, *x*ₕᵢ] seçilince *s* ve *z* Ders 0006'daki formüllerle hemen çıkar.

#### 2. Yalnız ağırlık ve ağırlık+aktivasyon

**Yalnız ağırlık (weight-only).** Yalnız *W* nicemlenir; aktivasyonlar FP32 kalır. Ağırlık modelde sabittir, aralığı dosyadan okunur. Bu yüzden veri gerekmez (Krishnamoorthi 2018, §3.1.1). Kazanç bellektir: 32 bitten 8 bite, model boyutu 4 kat küçülür. Hesap yine kayan noktadadır: çekirdek INT8 ağırlığı okur, *s* ile çarpıp FP'ye açar, sonra FP çarpım yapar. Bant genişliği sınırlı işlerde (Ders 0001'deki roofline'ın sol kolu) bu yine hız kazandırır.

**Ağırlık+aktivasyon (W8A8).** Ağırlık ve her hesap katmanının girdisi nicemlenir. Çarpım tamsayıda yapılır, INT32'de birikir (Ders 0006). Tamsayı tensör çekirdeği bu durumda kullanılır. Aktivasyonun aralığı girdiye bağlıdır; bu yüzden kalibrasyon verisi gerekir (Krishnamoorthi 2018, §3.1.2).

**Neyi nicemliyoruz?** Wu ve ark. (2020, §4) hesap yoğun işlemleri nicemler: evrişim, tam bağlı katman, matris çarpımı. Bir işlem, bütün girdileri nicemlenerek nicemlenir. Çıktı INT8'e çevrilmez; sıradaki hesap katmanının girdisinde nicemlenir. Bu derste aynı kuralı izliyoruz: ResNet-18'deki 20 evrişimin ve 1 tam bağlı katmanın girdisine birer nicemleyici koyuyoruz. Toplam 21 aktivasyon nicemleyicisi ve 21 ağırlık nicemleyicisi.

#### 3. Statik ve dinamik nicemleme

Aktivasyonun (*s*, *z*) değerini ne zaman seçtiğine göre iki tür vardır:

- **Statik (static):** (*s*, *z*) kalibrasyonda bir kez seçilir ve modele gömülür. Çıkarımda her girdi aynı ölçekle nicemlenir. Ek hesap yoktur. Derleyici yeniden nicemleme çarpanını *M* = *s*₁*s*₂/*s*₃ (Ders 0006) önceden hesaplar ve Conv+ReLU+nicemleme işlemini tek çekirdekte kaynaştırır. GPU ve hızlandırıcıların tercihi budur.
- **Dinamik (dynamic):** (*s*, *z*) çıkarım anında, her girdi için o girdinin en küçük ve en büyük değerinden hesaplanır. Kalibrasyon gerekmez; aralık her girdiye uyar. Bedeli: her katmanda önce bir azaltma (min/max) işlemi, sonra ölçek hesabı. Bu, çıktının da tamsayı kalmasını zorlaştırır, çünkü sonraki katmanın ölçeği önceden bilinmez. Dinamik nicemleme genelde CPU'da, ağırlığı büyük ve aktivasyon aralığı girdiden girdiye çok değişen katmanlarda (LSTM, Transformer'ın tam bağlı katmanları) kullanılır.

Dinamik nicemlemede aktivasyon aralığı hiçbir zaman kırpılmaz: o girdinin min-max değeri kullanılır. Bu yüzden doğruluğu genelde statik min-max'tan iyi ya da ona eşittir. Kod 6. bölümde ikisini aynı modelde karşılaştırır.

> **Sonuç: dört seçenek.** Yalnız ağırlık: veri yok, bellek 4 kat küçük, hesap FP. W8A8 statik: kalibrasyon gerekir, tamsayı çekirdek, en hızlı. W8A8 dinamik: kalibrasyon yok, çalışma anında min/max yükü. Bu dersin geri kalanı W8A8 statiği konu alır.

#### 4. Kırpma ve yuvarlama hatası: ödünleşimin türetmesi

Negatif olmayan bir aktivasyon (ReLU sonrası) düşün. Yoğunluğu *p*(*x*), *x* ≥ 0. Eşik *T*, *b* bitlik işaretsiz ızgara: *L* = 2ᵇ − 1 adım, *s* = *T*/*L*, *z* = 0. Beklenen kare hata iki parçaya ayrılır:

![Formül: \mathbb{E}[(x - \hat x)^2] = \underbrace{\int_0^T (x - \hat x)^2 p(x)\,dx}_{\text{yuvarlama}} + \underbrace{\int_T^\infty (x - T)^2 p(x)\,dx}_{\text{kırpma}}](gorsel/k2-form-02.png)

![Türetme kartı: 4. Kırpma ve yuvarlama hatası: ödünleşimin türetmesi](gorsel/k2-tur-01.png)

*Türetme kartı: Kırpma ve yuvarlama hatası: ödünleşimin türetmesi (adımlar numaralı).*

**Aykırı değer çözünürlüğü nasıl düşürür?** Değerlerin neredeyse hepsi [0, *a*]'da olsun; tek bir aykırı değer *M* ≫ *a*. Min-max *s* = *M*/*L* verir. İç değerlerin kullandığı düzey sayısı *a*/*s* = *aL*/*M*'dir. Yuvarlama hatasının varyansı *M*²/(12*L*²)'dir: aykırı değer *k* kat büyükse hata varyansı *k*² kat büyür. Örnek: 8 bitte *L* = 255, *a* = 2, *M* = 20: iç değerler 2·255/20 = 25,5, yani yaklaşık 26 düzeye sıkışır. 8 bit fiilen yaklaşık 4,7 bite iner (log₂ 26 ≈ 4,7).

> **Sonuç: ödünleşim.** `E(T) ≈ T^2 F(T)/(12L^2) + ∫_T^(∞) (x − T)^2 p dx`. Min-max kırpmayı sıfırlar ama yuvarlamayı en büyük değerle ölçekler. Her kalibrasyon yöntemi bu iki terim arasında farklı bir denge seçer.

#### 5. Aralık seçme yöntemleri

Kalibrasyon kümesindeki aktivasyonlardan |*x*| değerlerinin histogramını çıkar: *B* = 2048 kutu, [0, *a*ₘₐₓ] aralığı, kutu genişliği *w* = *a*ₘₐₓ/*B*, kutu sayımları `h_0, …, h_(B−1)`. Dört yöntem bu histogramdan bir eşik *T* seçer:

![Türetme kartı: 5. Aralık seçme yöntemleri](gorsel/k2-tur-02.png)

*Türetme kartı: Aralık seçme yöntemleri (adımlar numaralı).*

MSE her değeri eşit ağırlıkla sayar. Sınıflandırmanın son katmanında bu her zaman uygun değildir: en büyük logitin sırası önemlidir. Nagel ve ark. (2021, denklem (17)) bu katman için softmax çıktıları arasında çapraz entropiyi en küçükleyen aralık önerir. Bu derste son katmanın girdisini nicemliyoruz, çıktısını değil; bu yüzden bu seçenek kodda yok.

**Simetrik ve asimetrik aktivasyon.** Histogram |*x*| üzerindedir; eşik *T* bir büyüklüktür. Asimetrik nicemleyicide aralık [max(*x*ₘᵢₙ, −*T*), min(*x*ₘₐₓ, *T*)] olur; 0 her zaman aralıkta kalır. ReLU sonrası *x*ₘᵢₙ = 0: aralık [0, *T*] ve 256 düzeyin hepsi [0, *T*]'ye düşer. Simetrik nicemleyicide aralık [−*T*, *T*], *q* ∈ [−127, 127]: [0, *T*]'ye yalnız 128 düzey düşer, negatif yarı boşa gider. Adım iki kat, hata varyansı dört kat olur (Örnek 4). Bu yüzden KL algoritmasının hedef düzey sayısı `n_q`, [0, *T*]'ye düşen düzey sayısıdır: işaretsiz asimetrikte 2ᵇ, simetrikte ve işaretli girdide 2ᵇ⁻¹. TensorRT simetrik INT8 kullanır: `n_q = 128`.

#### 6. KL kalibrasyonunun histogram algoritması

Fikir: eşiği *T* olan nicemleyici histogramı ne kadar bozar? "Bozulma"yı özgün histogram *P* ile nicemlenmiş histogram *Q* arasındaki KL ile ölç. Wu ve ark. (2020, §3.4) yöntemi "özgün değerler ile nicem biçiminde gösterilebilen değerler arasındaki bilgi kaybını en küçükler" diye tanımlar. İki makale yöntemi adıyla verir, adımlarını vermez. Aşağıdaki adımlar TensorRT'nin entropi kalibratörü olarak yaygın uygulanan histogram algoritmasıdır; bu dersin kodu (`kl_aday`) tam bu adımları izler:

![Türetme kartı: 6. KL kalibrasyonunun histogram algoritması](gorsel/k2-tur-03.png)

*Türetme kartı: KL kalibrasyonunun histogram algoritması (adımlar numaralı).*

![KL kalibrasyonu: histogram, eşik, birleştirme ve geri açma adımları](gorsel/k2-sek-03.png)

*Şekil 3. KL algoritmasının tek aday için adımları (Örnek 3'ün sayıları). Turuncu kutular eşiğin dışındaki kütledir; *P*'de son kutuya eklenir. Yeşil: `n_q = 2` düzeye birleştirilmiş ve geri açılmış *Q*. Gerçek kalibrasyonda *B* = 2048, `n_q = 128` ya da 256 ve yaklaşık 1800-1900 aday vardır.*

**Neden KL, MSE değil?** KL, değerlerin büyüklüğüne değil dağılımın biçimine bakar: *P* ve *Q* normalleştirilir. Kırpılan kütle *P*'nin son kutusunda bir tepe yapar; *Q*'da bu tepe yoktur. Kırpma çoksa bu tepe KL'yi büyütür. Eşik çok büyükse her nicem düzeyi çok sayıda kutuyu birleştirir ve *Q* *P*'nin biçimini kaybeder; bu da KL'yi büyütür. En iyi *i* ikisinin arasındadır. Bölüm 4'teki ödünleşimin dağılım biçimindeki karşılığıdır. KL doğrudan doğruluk ölçüsü değildir; bir vekildir (proxy). Wu ve ark. (2020, Tablo 5) hiçbir yöntemin bütün ağlarda en iyi olmadığını raporlar.

**Maliyet.** Her aday *O*(*i*) iş ister; toplam *O*(*B*²) ≈ 4·10⁶ işlem, katman başına. 21 katmanda bu, Python döngüsüyle birkaç saniye sürer. Histogram ise tek geçişte toplanır; kalibrasyon görüntü sayısı arttıkça yalnız toplama süresi artar.

**Sıfır tepesi sorunu (ReLU çıktısı).** ReLU sonrası değerlerin büyük bir kısmı tam sıfırdır. Bu kütlenin tamamı ilk kutuya (*h*₀) düşer. Sıfır kutusunun payı *π* = *h*₀/Σ *h* olsun; bu derste 21 katmanda %0,2 (`conv1`, girdi görüntüdür, ReLU yok) ile %55,7 (`layer4.1.conv1`) arasındadır; örnek katmanda %52,6 (kod 6. bölüm). Algoritmaya ne olur?

![Türetme kartı: 6. KL kalibrasyonunun histogram algoritması](gorsel/k2-tur-04.png)

*Türetme kartı: KL kalibrasyonunun histogram algoritması (adımlar numaralı).*

**Düzeltme.** Tam sıfırlar her ızgarada hatasız gösterilir: asimetrik ızgarada *z* tamsayıdır ve gerçel 0 tam bir düzeye düşer (Ders 0006; Krishnamoorthi 2018, §2.1). Yani sıfırların nicemleme hatası *T*'den bağımsız olarak sıfırdır; eşik seçimini etkilememelidir. Basit bir yol: KL'den önce *h*₀ ← *h*₁ yap. Sıfır kutusu, komşusunun yoğunluğunu taşıyan sıradan bir kutuya döner; tepe kalkar. Kodda bu sürümün adı `kl0`'dır. Bu düzeltme kaynak notundaki makalelerde yazılı değildir; bu dersin ölçümüyle gerekçelendirilir (kod 6-7. bölüm).

> **Sonuç: KL algoritması.** Her aday *i* için: *P* = ilk *i* kutu + dış kütle son kutuda; *Q* = `n_q` parçaya birleştir, sıfır olmayan kutulara eşit aç; *D*ᵢ = Σ *p* ln(*p*/*q*). *T* = *w* arg minᵢ *D*ᵢ.

#### 7. BatchNorm katlama: türetme

Bir evrişim ve hemen ardından BatchNorm düşün. Çıkış kanalı *c* için evrişim: `y_c = W_c*x + b_c`. Burada `W_c`, *c*. çıkış kanalının çekirdeğidir; \* evrişimdir; `b_c` sapmadır (yoksa `b_c = 0`). BatchNorm çıkarımda (Aşama 3, Ders 0016; Nagel ve ark. 2021, denklem (9)):

![Formül: z_c = \gamma_c \frac{y_c - \mu_c}{\sigma_c} + \beta_c, \qquad \sigma_c = \sqrt{\mathrm{var}_c + \epsilon}](gorsel/k2-form-03.png)

Varsayımlar: (i) model eval kipinde; `μ_c` ve `var_c` hareketli ortalamalardır, sabittir. (ii) BN evrişimden hemen sonra gelir; arada doğrusal olmayan işlem yoktur. (iii) BN kanal başınadır ve kanalları evrişimin çıkış kanallarıyla aynıdır.

![Türetme kartı: 7. BatchNorm katlama: türetme](gorsel/k2-tur-05.png)

*Türetme kartı: BatchNorm katlama: türetme (adımlar numaralı).*

![Formül: W'_c = \frac{\gamma_c\, W_c}{\sigma_c}, \qquad b'_c = \beta_c + \frac{\gamma_c\,(b_c - \mu_c)}{\sigma_c}](gorsel/k2-form-04.png)

Eşitlik her *x* için tam olarak geçerlidir; yaklaşıklık yoktur. `∎` Sapmasız evrişimde (`b_c = 0`, ResNet'te böyledir) `b′_c = β_c − γ_c μ_c/σ_c` olur: Krishnamoorthi (2018) denklem (20)-(21) ve Nagel ve ark. (2021) denklem (11)-(12) tam bu biçimdir. Wu ve ark. (2020, Ek C, denklem (14)-(16)) aynı türetmeyi tam bağlı katman için yapar.

**Nicemlemeye etkisi.** Katlama, kanal *c*'nin ağırlığını `γ_c/σ_c` ile ölçekler. Bu çarpan kanaldan kanala çok değişebilir. Katlanmış ağırlıkta kanalların `max |W′_c|` değerleri birbirinden on, yüz kat farklı olabilir. Tek bir tensör ölçeği en büyük kanala göre seçilir; küçük kanallar birkaç düzeye sıkışır (Örnek 2). Wu ve ark. (2020, Tablo 3) EfficientNet-b0'da tensör başına ağırlık nicemlemesinin BN katlandıktan sonra doğruluğu %76,68'den %12,93'e düşürdüğünü, kanal başına nicemlemenin ise %76,72'de tuttuğunu raporlar. Krishnamoorthi (2018, §3.1.3) aynı nedeni gözlem olarak yazar: katman başına ağırlık nicemlemesindeki büyük kayıp esas olarak BatchNorm'dan gelir. Sıra önemlidir: önce katla, sonra katlanmış ağırlığı nicemle. Çıkarımda çalışacak ağırlık katlanmış ağırlıktır.

#### 8. Katman füzyonu: Conv+BN+ReLU

Katlamadan sonra Conv+BN tek bir evrişimdir. Füzyon (fusion) bir adım daha gider: Conv, sapma ve ReLU tek çekirdekte çalışır; ara sonuç belleğe yazılmaz. Nagel ve ark. (2021, §2.3.2) üç sonuç çıkarır:

![Türetme kartı: 8. Katman füzyonu: Conv+BN+ReLU](gorsel/k2-tur-06.png)

*Türetme kartı: Katman füzyonu: Conv+BN+ReLU (adımlar numaralı).*

ResNet'te artık toplama ReLU'dan önce gelir: Conv+BN, toplama, ReLU. Toplama da kaynaştırılabilir (Conv+BN+Add+ReLU). Bu derste nicemleyici bir sonraki evrişimin girdisinde, yani ReLU'dan sonra durur. Bu, kaynaşmış Conv+Add+ReLU çekirdeğinin çıktısını nicemlemekle aynı noktadır.

#### 9. Krishnamoorthi (2018) önerileri

1. **Ağırlık: kanal başına.** Her çıkış kanalına ayrı ölçek (§2.6). Gerekçe Bölüm 7'deki BN etkisidir. Kanal başına ölçek iç çarpımın dışına çıkar; tamsayı çekirdeği karmaşıklaştırmaz. Aktivasyonda kanal başına ölçek iç çarpımı bozar; bu yüzden aktivasyon tensör (katman) başınadır (§2.6; Nagel ve ark. 2021, §2.4.2).
2. **Simetrik ya da asimetrik ağırlık.** Krishnamoorthi'nin tablolarında (Tablo 2-3) asimetrik kanal başına ağırlık kayan noktaya en yakın sonucu verir. Sonuç bölümü ise başlangıç olarak simetrik kanal başına ağırlığı önerir. Nedeni maliyettir: asimetrik ağırlıkta veriye bağlı bir çapraz terim çıkar (Krishnamoorthi 2018, denklem (4)-(6); Nagel ve ark. 2021, denklem (13)). Nagel ve ark. (2021, §2.4.1) ve Wu ve ark. (2020, §6) aynı sonuca varır: ağırlık simetrik, aktivasyon asimetrik.
3. **Aktivasyon: asimetrik, tensör başına.** ReLU sonrası aktivasyon tek yönlüdür; asimetrik (sıfır noktalı, işaretsiz) ızgara bütün düzeyleri kullanır. Gerçel sıfır tam gösterilir; dolgu ve ReLU hata üretmez (§2.1).
4. **Kalibrasyon miktarı.** "Genelde yaklaşık 100 mini-batch, aktivasyon aralıklarının yakınsaması için yeterlidir" (§3.1.2). Nagel ve ark. (2021, §3.5, dipnot 4): 500-1000 etiketsiz görüntü. Wu ve ark. (2020, Ek A.1): görüntü ağlarında 1024 kalibrasyon örneği.
5. **Hangi katman hassas?** Küçük, az parametreli ağlar (MobileNet) büyük ağlardan (ResNet, Inception) daha hassastır (§3.1.3, gözlem 3). Kayıp çoğunlukla ağırlık nicemlemesinden gelir (gözlem 5). Aktivasyon aralığını kısıtlamamak (ReLU6 yerine ReLU) biraz daha iyi doğruluk verir (mimari önerileri bölümü). Katman başına bit genişliği seçimi önerilir (hızlandırıcı önerileri bölümü, madde 4). Hangi katmanın hassas olduğu ağa göre değişir; bunu ölçmenin yolu Bölüm 10'daki duyarlılık analizidir.

#### 10. Katman başına duyarlılık ve kısmi nicemleme

**Tanım.** Model *M* katmanlı olsun. Katman *l*'nin duyarlılığı (sensitivity), yalnız o katman nicemlenince (ağırlığı ve girdisi) model doğruluğundaki düşüştür (Wu ve ark. 2020, §5.1): `Δ_l = acc_(FP32) − acc(yalnız l nicemli)`. Doğruluk 10 000 görüntüde yaklaşık ±0,28 puan standart hatalıdır; 8 bitte tek katmanın etkisi bu gürültünün altında kalabilir. Bu yüzden ikinci bir ölçü kullanıyoruz: logitlerin sinyal-nicemleme gürültüsü oranı (SQNR, kaynak notundaki tanım):

![Formül: \mathrm{SQNR}_l = 10\log_{10}\frac{\|z\|^2}{\|z - \hat z_l\|^2}\ \text{dB}](gorsel/k2-form-05.png)

Burada *z* FP32 logitleri, *ẑ*ₗ yalnız *l* nicemliyken logitlerdir; toplam bütün test görüntüleri ve sınıflar üzerindedir. SQNR sürekli bir ölçüdür; doğruluktan çok daha az gürültülüdür.

**Kısmi nicemleme (partial quantization).** Katmanları duyarlılığa göre sırala. En hassas *k* katmanı yüksek duyarlıkta bırak (bu derste FP16), gerisini nicemle. *k*'yı doğruluk hedefi tutana kadar artır (Wu ve ark. 2020, §5.1, Şekil 3 ve Tablo 6; Nagel ve ark. 2021, §3.7, Şekil 9).

**Varsayım ve sınır.** Tek tek analiz katmanlar arasındaki etkileşimi yok sayar. Bir katmanın hatası sonraki katmanın hatasıyla toplanabilir ya da birbirini götürebilir. Wu ve ark. (2020) bu yüzden yöntemi "izlenebilir (tractable) bir yaklaşım" diye sunar; 2ᴹ alt kümeyi denemek yerine *M* deneme yapar. Sıralama tam doğru olmayabilir; kısmi nicemlemenin sonucu her *k* için yeniden ölçülmelidir.

#### 11. Kalibrasyon kümesi: boyut ve temsil gücü

**Boyut.** Min-max eşiği kümenin en büyük değeridir. En büyük değer küme büyüdükçe yalnız artabilir: *n* bağımsız örneğin maksimumu *n* ile artan bir rasgele değişkendir. Bu yüzden min-max küme büyüdükçe kötüleşebilir. Yüzdelik ve KL ise dağılımın gövdesine bakar; küme büyüdükçe kararlılaşır.

**Ardışık kareler ve etkin örnek sayısı.** Bir videodan ardışık *n* kare alırsan kareler neredeyse aynıdır. Bir istatistiğin (örneğin bir kanalın ortalama aktivasyonu) kareler boyunca birinci derece özbağlanımlı (AR(1)) olduğunu varsay: ardışık iki karenin korelasyonu *ρ*, *k* kare arayla *ρ*ᵏ. Ortalamanın varyansı:

![Türetme kartı: 11. Kalibrasyon kümesi: boyut ve temsil gücü](gorsel/k2-tur-07.png)

*Türetme kartı: Kalibrasyon kümesi: boyut ve temsil gücü (adımlar numaralı).*

*ρ* = 0,9 ise *n*ₑₜₖᵢₙ = *n*/19: 256 ardışık kare yaklaşık 13 bağımsız görüntü kadar bilgi taşır. Ders: videodan kalibrasyon kümesi seçerken (a) kareleri zamanda seyrek ve eşit aralıkla al; (b) her sahneden, her kameradan, her koşuldan (gündüz, gece, yağmur, kalabalık) kare al; (c) sahne değişimlerini bir fark ölçüsüyle bul ve her sahneden birkaç kare seç; (d) sahada görülmeyecek bozuk kareleri (yanlış ön işleme, siyah kare) çıkar. Tek sınıftan ya da tek sahneden alınan küme dağılımın bir köşesini görür; sahadaki aralık bunun dışına taşar.

#### 12. PyTorch PT2E akışı

PT2E (PyTorch 2 Export quantization) akışı dört adımdır:

1. **Dışa aktar.** `torch.export.export(model, ornek_girdi).module()` modeli ATen işlemlerinden oluşan bir hesap grafına (GraphModule) çevirir. Python denetim akışı izlenir ve düzleşir.
2. **`prepare_pt2e(graf, nicemleyici)`.** Nicemleyici (quantizer) arka uca özgüdür (örneğin `X86InductorQuantizer`). Grafta hangi düğümün hangi kuralla nicemleneceğini işaretler (annotation). `prepare_pt2e` bu işaretlere gözlemci düğümleri ekler. Eval modelde Conv+BN çiftleri bu adımda katlanır.
3. **Kalibrasyon.** Hazırlanmış grafı kalibrasyon verisiyle çalıştır. Gözlemciler (`HistogramObserver`, `MinMaxObserver`, ağırlıkta `PerChannelMinMaxObserver`) istatistik toplar.
4. **`convert_pt2e(graf)`.** Her gözlemci bir nicemle-geri nicemle (quantize-dequantize, Q/DQ) düğüm çiftine dönüşür. Sonuç "başvuru gösterimi"dir (reference representation): hesap hâlâ FP32'de yapılır ama her tensör Q/DQ'dan geçer. Arka uç derleyici (Inductor, TensorRT) DQ→Conv→Q örüntüsünü tanır ve tek bir INT8 çekirdeğe indirir.

Dinamik nicemlemede aktivasyon gözlemcisi yerine `PlaceholderObserver` konur; `convert_pt2e` çalışma anında ölçek hesaplayan `choose_qparams` düğümleri ekler. `X86InductorQuantizer`'ın dinamik ayarı yalnız tam bağlı (linear) katmanları işaretler; evrişim dinamik nicemlenmez (kod 10. bölüm).

**Sürüm notu.** Müfredat `torch.ao.quantization` PT2E akışını anar. Bu makinedeki PyTorch 2.15.0'da `torch.ao.quantization.quantize_pt2e` modülü yok; aynı işlevler `torchao.quantization.pt2e.quantize_pt2e` içinde (kurulu torchao 0.18.0). İşlev adları ve akış aynıdır; yalnız içe aktarma yolu değişti. Kod bunu çalışma anında yazdırır.

### Elle örnek

#### Örnek 1: tek aykırı değer ve 3 bitlik ızgara (Şekil 2)

Sekiz aktivasyon: *x* = (0,2; 0,6; 0,9; 1,4; 2,0; 2,6; 3,1; 14,0). İlk yedisi iç değer, sonuncusu aykırı değer. Izgara işaretsiz 3 bit: *q* ∈ {0, …, 7}, *L* = 7, *z* = 0, *s* = *T*/7.

![Türetme kartı: Örnek 1: tek aykırı değer ve 3 bitlik ızgara (Şekil 2)](gorsel/k2-tur-08.png)

*Türetme kartı: Örnek 1: tek aykırı değer ve 3 bitlik ızgara (Şekil 2) (adımlar numaralı).*

#### Örnek 2: BN katlama ve kanal başına ölçek

İki çıkış kanallı, iki girdili bir "evrişim" (1×1 çekirdek): her iki kanalda `W_c = (0,3; −1,0)`. Sapma *b* = (0,2; 0). BN: *γ* = (2; 0,06), *β* = (0,1; 0), *μ* = (0,4; 0), var + *ε* = 0,25, yani *σ* = 0,5 her kanalda.

![Türetme kartı: Örnek 2: BN katlama ve kanal başına ölçek](gorsel/k2-tur-09.png)

*Türetme kartı: Örnek 2: BN katlama ve kanal başına ölçek (adımlar numaralı).*

#### Örnek 3: KL algoritması, 8 kutu ve 2 düzey (Şekil 3)

Histogram *h* = (8, 6, 4, 2, 1, 0, 0, 1), kutu genişliği *w* = 1, toplam 22. Hedef düzey `n_q = 2`. Aday *i* = 2, …, 8.

![Türetme kartı: Örnek 3: KL algoritması, 8 kutu ve 2 düzey (Şekil 3)](gorsel/k2-tur-10.png)

*Türetme kartı: Örnek 3: KL algoritması, 8 kutu ve 2 düzey (Şekil 3) (adımlar numaralı).*

#### Örnek 4: ReLU sonrası aralıkta asimetrik ve simetrik adım

ReLU çıktısı [0, 6] aralığında. Asimetrik (uint8, *z* = 0): *s* = 6/255 = 0,02353. Simetrik (int8, [−127, 127]): *s* = 6/127 = 0,04724. Adım oranı 255/127 = 2,008; hata varyansı (*s*²/12) oranı 2,008² = 4,03. Simetrik ızgaranın 127 negatif düzeyi hiç kullanılmaz. Aynı hesap ReLU'dan önce nicemlemeye de uyar: aralık [−6, 6] ise asimetrik ızgara bile *s* = 12/255 verir; ReLU'dan sonra 6/255. Füzyonun nicemlemeye etkisi budur (Bölüm 8).

#### Örnek 5: video karelerinin etkin sayısı

256 ardışık kare, ardışık korelasyon *ρ* = 0,9. *n*ₑₜₖᵢₙ = 256·(1 − 0,9)/(1 + 0,9) = 256·0,1/1,9 = 13,5. Kareleri 16'da bir alırsan aradaki korelasyon *ρ*¹⁶ = 0,9¹⁶ = 0,185 olur; 256 seyrek kare için *n*ₑₜₖᵢₙ = 256·0,815/1,185 = 176. Aynı kare sayısı, 13 kat fazla bilgi. Bu hesap yalnız bir sahnedeki zamansal bağımlılığı ölçer. Farklı sahneler (kamera, gece-gündüz) arasındaki çeşitlilik ancak o sahnelerden kare alınarak gelir.

Kodun 1. bölümü Örnek 1-4'ü doğrular: 1a satırları Örnek 1'in *q*, *x̂* ve hata değerlerini; 1b ve 1c Örnek 2'yi; 1d Örnek 3'ün bütün adaylarını; 1e Örnek 4'ün oranını (4,032) basar.

### Kod: PTQ benzetimi, kalibrasyon ve PT2E

Dosya: `asama-8/kod/0007_ptq_kalibrasyon.py`. Çalıştırma (GPU kuralı: tek GPU süreci ve bellek kapısı):

```
asama-8\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-8\.venv-gpu\Scripts\python.exe asama-8\kod\0007_ptq_kalibrasyon.py --egit
```

`--egit` modeli sıfırdan eğitir ve ağırlığı `asama-8/.denetim/0007_resnet18_cifar10.pt` dosyasına yazar. Bayraksız çalıştırma bu dosyayı yükler. Ortam: Python 3.12, PyTorch 2.15.0+cu132, torchvision 0.29.2, torchao 0.18.0, NumPy, Matplotlib; GPU RTX 5070 Ti. TF32 kapalıdır: FP32 başvuru gerçekten FP32'dir, nicemleme hatası TF32 hatasıyla karışmaz. Tohum sabittir (eğitim 0, kalibrasyon seçimi 1, boyut deneyi 100-102, video 7).

**Fonksiyonlar, satır satır.**

- `nicemle_asim(x, lo, hi, bit)`: Ders 0006'nın asimetrik nicemleyicisi. *L* = 2ᵇ − 1; *s* = (*hi* − *lo*)/*L*; *z* = clip(round(−*lo*/*s*), 0, *L*); *q* = clip(round(*x*/*s*) + *z*, 0, *L*); dönüş *s*(*q* − *z*) ve *q*. Elle örneklerde kullanılır.
- `kl_aday(hist, i, nq)`: Bölüm 6'nın 3-7. adımı. `P = hist[:i]` kopyası; `P[i-1] += hist[i:].sum()` dış kütle. `nz = P > 0`. `m = i // nq`; `parca = min(j // m, nq - 1)` her kutunun parça indisidir (kalan kutular son parçaya). `np.bincount(parca, weights=hist[:i])` parça toplamı *S*ₖ; aynı çağrı `weights=nz` ile sıfır olmayan kutu sayısı *n*ₖ. `Q = where(nz, S[parca]/n[parca], 0)`. *p*ⱼ > 0, *q*ⱼ = 0 olan bir kutu varsa `inf` döner. Yoksa normalleştirir ve Σ *p* ln(*p*/*q*)'yu döndürür.
- `yukle`, `norm`: CIFAR-10'un Python sürümünü (`asama-5/veri/cifar-10-batches-py`) okur; `uint8` görüntüleri GPU'da tutar. `norm` [0, 1]'e böler, CIFAR ortalamasını çıkarır, standart sapmaya böler.
- `resnet18_cifar`: `torchvision.models.resnet18(num_classes=10)`; ilk evrişim 3×3, adım 1; `maxpool = Identity`. 20 evrişim, 20 BN, 1 tam bağlı katman.
- `artir`, `egit`: 4 piksel dolgulu rastgele kırpma ve yatay çevirme (GPU'da). SGD (Nesterov, momentum 0,9, ağırlık sönümü 5·10⁻⁴ yalnız 2+ boyutlu parametrelerde), OneCycle öğrenme oranı (tepe 0,1), batch 256, 15 epoch, bfloat16 autocast.
- `cikti_al`, `dogruluk`, `sqnr`: test kümesinde 1000'lik batch'lerle logit; top-1 doğruluk; logit SQNR (Bölüm 10).
- `bn_katla(conv, bn)`: Bölüm 7'nin formülü. `sigma = sqrt(running_var + eps)`; `k = gamma / sigma`; `W' = W * k.view(-1,1,1,1)` (her çıkış kanalı kendi çarpanıyla); `b' = beta + k * (b - mu)`. `modeli_katla` bunu ResNet'in 20 Conv+BN çiftine uygular ve BN'yi `Identity` yapar.
- `fq_agirlik(W, bit, kanal_basina)`: simetrik ağırlık, *q* ∈ [−(2ᵇ⁻¹ − 1), 2ᵇ⁻¹ − 1]. Kanal başına: `amax(dim=1,2,3)`; tensör başına: tek `max`. Dönüş clamp(round(*W*/*s*))·*s*.
- `fq_aktivasyon(x, p)`: afin Q/DQ: `(clamp(round(x/s) + z, qmin, qmax) - z) * s`.
- `Benzetim`: katlanmış modeldeki her `Conv2d` ve `Linear`'a bir ileri-öncesi kanca (forward pre-hook) takar. Kip `"minmax"`: girdinin max |*x*|, min ve max'ını biriktirir. Kip `"hist"`: [0, *a*ₘₐₓ] aralığında 2048 kutulu |*x*| histogramını `torch.histc` ile toplar (bu yüzden kalibrasyon iki geçiştir: önce aralık, sonra histogram). Kip `"nicemle"`: girdiyi `fq_aktivasyon`'dan geçirir; katman `fp16` kümesindeyse girdiyi `half()`'a çevirip geri alır; `"dinamik"` ise her görüntünün kendi min-max'ından ölçek hesaplar. `agirlik(bit, kanal_basina, katmanlar)` ağırlıkları özgün kopyadan yeniden nicemler; böylece hata birikmez.
- `esik(d, yontem, bit, simetrik)`: Bölüm 5. `nq`: [0, *T*]'ye düşen düzey sayısı (işaretsiz asimetrikte 2ᵇ, aksi hâlde 2ᵇ⁻¹). Yüzdelik: `cumsum` ve `searchsorted`; *T* = (*k* + 1)*w*. KL: `kl_aday` ile bütün adaylar; `kl0` önce *h*₀ ← *h*₁ yapar. MSE: 2048 aday × 2048 kutu matrisinde `Σ_j h_j (c_j − Q_T (c_j))^2`; en küçüğü.
- `akt_param(d, T, bit, simetrik)`: eşikten nicemleyici. Asimetrik: *lo* = min(max(*x*ₘᵢₙ, −*T*), 0), *hi* = min(*x*ₘₐₓ, *T*); *s* = (*hi* − *lo*)/*L*, *z* = round(−*lo*/*s*). Simetrik: *s* = *T*/(2ᵇ⁻¹ − 1), *z* = 0.
- `pt2e_calistir(ayar, ad)`: `torch.export.export(...).module()`, `prepare_pt2e`, 512 görüntüyle kalibrasyon, `convert_pt2e`, CPU'da ilk 2000 test görüntüsüyle doğruluk, grafta Q/DQ düğüm sayımı. `blok_ileri` BasicBlock'un hesabını aynen yapar ama iki ayrı ReLU modülü kullanır (Hata 6).

**Bölümler ve doğrulamalar.**

1. Elle örnekler: Örnek 1-4'ün her ara sonucu; BN katlamada iki yolun farkı (eşik 10⁻¹²).
2. Veri ve model: eğitim ya da yükleme; FP32 doğruluğu ve standart hatası √(*a*(100 − *a*)/10⁴).
3. BN katlama: `bn_katla` ile `torch.nn.utils.fusion.fuse_conv_bn_eval` farkı (eşik 10⁻⁶); bütün modelde logit farkı (eşik 10⁻³); katlamadan önce ve sonra kanal absmax oranı.
4. Benzetim denetimi: `fq_agirlik` ve `fq_aktivasyon`'un `torch.fake_quantize_per_channel_affine` ve `torch.fake_quantize_per_tensor_affine` ile farkı (eşik: *s*'nin %1'i). Yalnız ağırlık: W8 ve W4, tensör ve kanal başına.
5. Füzyon: `layer2.0.conv1`'in (katlanmış) çıktısını ReLU'dan önce ve sonra nicemleyip ReLU sonrası SQNR.
6. Kalibrasyon: 512 eğitim görüntüsü; örnek katmanda eşikler, sıfır kutusu payı; 7 yöntem × asimetrik/simetrik × A8/A6/A4 doğruluk ve SQNR tablosu; W8A8 kaybı (eşik 1 puan). Şekil 4.
7. Aykırı değer: kalibrasyon kümesine ön işlemesi bozuk (`/255` unutulmuş) tek kare eklenir.
8. Kalibrasyon kümesi: boyut 8-2048 (3 tohum); tek sınıf; video benzetimi: 64 sahne × 64 kare (kare *t*'de görüntü (⌊*t*/16⌋, ⌊*t*/8⌋) piksel kayar ve parlaklığı 0,9 + 0,2 sin(2*πt*/64) ile çarpılır); ardışık 256 kare (4 sahne) ve 16'da bir alınan 256 kare (64 sahne).
9. Duyarlılık: 21 katmanın her biri tek başına W8A8 ve W4A4; W4A4 logit SQNR'a göre sıralama; kısmi nicemleme *k* = 0..7. Şekil 5.
10. PT2E: statik (`HistogramObserver`), statik (`MinMaxObserver`), dinamik; aynı 2000 görüntüde bizim benzetimimizle karşılaştırma.

```
"""Ders 0007 — Eğitim sonrası nicemleme (PTQ) ve kalibrasyon.

Bölümler:
  1. Elle örnekler: aykırı değer ve ölçek, BN katlama, kanal başına ölçek, KL algoritması
  2. Veri ve model: CIFAR-10, ResNet-18 (CIFAR gövdesi), kısa eğitim
  3. BatchNorm katlama: kendi fonksiyonumuz, torch karşılığı, bütün modelde çıktı farkı
  4. Nicemleme benzetimi (Q/DQ): torch.fake_quantize_* ile denetim; yalnız ağırlık nicemleme
  5. Füzyon: aktivasyonu ReLU'dan önce ya da sonra nicemlemek
  6. Kalibrasyon: min-max, yüzdelik, KL (entropi), MSE; simetrik/asimetrik; statik/dinamik
  7. Aykırı değerli kalibrasyon kümesi
  8. Kalibrasyon kümesi: boyut, temsil gücü, video karelerinden seçim
  9. Katman başına duyarlılık ve kısmi nicemleme (hassas katman FP16'da)
 10. PT2E akışı: torch.export + prepare_pt2e + convert_pt2e (torchao.quantization.pt2e)

Çalıştırma (GPU kuralı):
  python araclar/gpu_calistir.py asama-8/.venv-gpu/Scripts/python.exe asama-8/kod/0007_ptq_kalibrasyon.py
"""
import copy
import os
import pickle
import sys
import time
import types
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

warnings.filterwarnings("ignore")
KOK = Path(__file__).resolve().parents[2]                       # ml-yol-haritasi
CIKTI = Path(__file__).resolve().parent / "cikti"
VERI = KOK / "asama-5" / "veri" / "cifar-10-batches-py"
AGIRLIK = KOK / "asama-8" / ".denetim" / "0007_resnet18_cifar10.pt"
CIHAZ = "cuda"
torch.backends.cudnn.allow_tf32 = False                          # FP32 başvuru gerçekten FP32 olsun
torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(0)
np.set_printoptions(precision=5, suppress=True, linewidth=110)


def gecti(kosul):
    return "GEÇTİ" if kosul else "KALDI"


# =============================================================== 1. elle örnekler
print("=== 1. Elle örnekler ===")


def nicemle_asim(x, lo, hi, bit):
    """Asimetrik (afin) nicemle + geri nicemle. Ders 0006: s=(hi-lo)/(2^b-1), z=round(-lo/s)."""
    L = 2 ** bit - 1
    s = (hi - lo) / L
    z = np.clip(np.round(-lo / s), 0, L)
    q = np.clip(np.round(x / s) + z, 0, L)
    return s * (q - z), q


# 1a. Aykırı değer ölçeği büyütür (3 bit, işaretsiz, z = 0)
x = np.array([0.2, 0.6, 0.9, 1.4, 2.0, 2.6, 3.1, 14.0])
for T in (14.0, 7.0, 3.5):
    xh, q = nicemle_asim(x, 0.0, T, 3)
    e2 = (x - xh) ** 2
    print(f"1a T={T:4.1f} s={T / 7:.4f} q={q.astype(int).tolist()} x^={xh.round(4).tolist()}")
    print(f"     iç değer hata^2 toplamı={e2[:7].sum():.4f} ort={e2[:7].mean():.6f} "
          f"aykırı hata^2={e2[7]:.4f} tüm ort={e2.mean():.4f} iç değerin kullandığı düzey={len(set(q[:7]))}")
print(f"1a s^2/12: T=14 -> {(2.0 ** 2) / 12:.4f}, T=3.5 -> {(0.5 ** 2) / 12:.6f}")

# 1b. BN katlama: iki çıkış kanallı tek nokta "evrişim"
W = np.array([[0.3, -1.0], [0.3, -1.0]])
b = np.array([0.2, 0.0])
gam, bet, mu, var = np.array([2.0, 0.06]), np.array([0.1, 0.0]), np.array([0.4, 0.0]), np.array([0.25, 0.25])
sig = np.sqrt(var)                                              # örnekte eps = 0 alınır
Wk = gam[:, None] * W / sig[:, None]
bk = bet + gam * (b - mu) / sig
xg = np.array([1.0, 0.5])
y_bn = gam * ((W @ xg + b) - mu) / sig + bet
y_k = Wk @ xg + bk
print(f"1b W'={Wk.tolist()} b'={bk.tolist()} BN çıktısı={y_bn.tolist()} katlanmış={y_k.tolist()} "
      f"fark={np.abs(y_bn - y_k).max():.1e} {gecti(np.abs(y_bn - y_k).max() < 1e-12)}")

# 1c. Tensör başına ve kanal başına simetrik INT8 ölçek
s_t = np.abs(Wk).max() / 127
for ad, s in (("tensör başına", np.full(2, s_t)), ("kanal başına", np.abs(Wk).max(1) / 127)):
    q = np.clip(np.round(Wk / s[:, None]), -127, 127)
    wh = q * s[:, None]
    print(f"1c {ad:13s} s={s.round(7).tolist()} kanal-2 q={q[1].astype(int).tolist()} "
          f"x^={wh[1].round(7).tolist()} göreli hata={((wh[1] - Wk[1]) / Wk[1]).round(4).tolist()}")


# 1d. KL (entropi) kalibrasyonu: 8 kutu, 2 nicem düzeyi
def kl_aday(hist, i, nq):
    """i kutuluk aday eşik için D_KL(P || Q). Q, ilk i kutunun nq parçaya birleştirilip geri açılmasıdır."""
    P = hist[:i].astype(float).copy()
    P[i - 1] += hist[i:].sum()                                  # eşik dışı kütle son kutuya
    nz = P > 0
    m = i // nq
    parca = np.minimum(np.arange(i) // m, nq - 1)               # kalan kutular son parçaya
    toplam = np.bincount(parca, weights=hist[:i], minlength=nq)
    say = np.bincount(parca, weights=nz, minlength=nq)
    Q = np.where(nz, toplam[parca] / np.maximum(say[parca], 1), 0.0)
    if np.any(nz & (Q == 0)):
        return np.inf, P, Q
    p, q = P / P.sum(), Q / Q.sum()
    return float(np.sum(p[nz] * np.log(p[nz] / q[nz]))), P, Q


h8 = np.array([8, 6, 4, 2, 1, 0, 0, 1])
for i in range(2, 9):
    k, P, Q = kl_aday(h8, i, 2)
    print(f"1d i={i} P={P.astype(int).tolist()} Q={Q.round(4).tolist()} KL={k:.5f}")
print(f"1d en iyi i = {min(range(2, 9), key=lambda i: kl_aday(h8, i, 2)[0])} -> eşik = 4 kutu genişliği")

# 1e. ReLU çıktısı [0, 6]: asimetrik (uint8) ve simetrik (int8) adım
print(f"1e asimetrik s=6/255={6 / 255:.5f}  simetrik s=6/127={6 / 127:.5f}  "
      f"varyans oranı={(6 / 127) ** 2 / (6 / 255) ** 2:.3f}")


# =============================================================== 2. veri ve model
print("\n=== 2. Veri ve model ===")
print(f"torch {torch.__version__}, torchvision {torchvision.__version__}, GPU {torch.cuda.get_device_name()}")


def yukle(dosyalar):
    X, Y = [], []
    for d in dosyalar:
        with open(VERI / d, "rb") as f:
            s = pickle.load(f, encoding="bytes")
        X.append(s[b"data"].reshape(-1, 3, 32, 32))
        Y += s[b"labels"]
    return torch.tensor(np.concatenate(X)), torch.tensor(Y)


Xtr8, Ytr = yukle([f"data_batch_{i}" for i in range(1, 6)])
Xte8, Yte = yukle(["test_batch"])
Xtr8, Ytr, Xte8, Yte = Xtr8.to(CIHAZ), Ytr.to(CIHAZ), Xte8.to(CIHAZ), Yte.to(CIHAZ)
ORT = torch.tensor([0.4914, 0.4822, 0.4465], device=CIHAZ).view(1, 3, 1, 1)
SS = torch.tensor([0.2470, 0.2435, 0.2616], device=CIHAZ).view(1, 3, 1, 1)


def norm(x8):
    return (x8.float() / 255 - ORT) / SS


Xte = norm(Xte8)
print(f"eğitim {tuple(Xtr8.shape)}  test {tuple(Xte.shape)}")


def resnet18_cifar():
    m = torchvision.models.resnet18(num_classes=10)
    m.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)            # 32x32 için 3x3, adım 1
    m.maxpool = nn.Identity()
    return m


def artir(x, gen):
    """4 piksel dolgu + rastgele 32x32 kırpma + yatay çevirme (GPU'da)."""
    B = x.shape[0]
    xp = F.pad(x, (4, 4, 4, 4))
    i = torch.randint(0, 9, (B,), device=CIHAZ, generator=gen)
    j = torch.randint(0, 9, (B,), device=CIHAZ, generator=gen)
    ar = torch.arange(32, device=CIHAZ)
    sat = (i[:, None] + ar)[:, None, :, None]
    sut = (j[:, None] + ar)[:, None, None, :]
    x = xp[torch.arange(B, device=CIHAZ)[:, None, None, None],
           torch.arange(3, device=CIHAZ)[None, :, None, None], sat, sut]
    cevir = torch.rand(B, device=CIHAZ, generator=gen) < 0.5
    return torch.where(cevir[:, None, None, None], x.flip(3), x)


@torch.no_grad()
def cikti_al(model, X=None, bs=1000):
    X = Xte if X is None else X
    model.eval()
    return torch.cat([model(X[k:k + bs]) for k in range(0, len(X), bs)])


def dogruluk(logit, Y=None):
    Y = Yte if Y is None else Y
    return 100.0 * (logit.argmax(1) == Y).float().mean().item()


def egit(epoch=15, bs=256, lr=0.1):
    torch.manual_seed(0)
    gen = torch.Generator(device=CIHAZ).manual_seed(0)
    model = resnet18_cifar().to(CIHAZ).to(memory_format=torch.channels_last)
    karar = [p for p in model.parameters() if p.ndim >= 2]
    diger = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.SGD([{"params": karar, "weight_decay": 5e-4},
                           {"params": diger, "weight_decay": 0.0}], lr=lr, momentum=0.9, nesterov=True)
    adim = len(Xtr8) // bs
    toplam = epoch * adim
    cizelge = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=toplam, pct_start=0.15)
    bas = time.time()
    for ep in range(epoch):
        model.train()
        sira = torch.randperm(len(Xtr8), device=CIHAZ, generator=gen)
        tk = 0.0
        for k in range(adim):
            idx = sira[k * bs:(k + 1) * bs]
            xb = artir(norm(Xtr8[idx]), gen).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                kayip = F.cross_entropy(model(xb), Ytr[idx])
            opt.zero_grad(set_to_none=True)
            kayip.backward()
            opt.step()
            cizelge.step()
            tk += kayip.item()
        if ep % 5 == 4 or ep == epoch - 1:
            print(f"  epoch {ep + 1:2d} kayıp={tk / adim:.4f} test doğruluğu={dogruluk(cikti_al(model)):.2f}% "
                  f"süre={time.time() - bas:.0f} s")
    return model.to(memory_format=torch.contiguous_format)


if AGIRLIK.exists() and "--egit" not in sys.argv:
    model = resnet18_cifar().to(CIHAZ)
    model.load_state_dict(torch.load(AGIRLIK, map_location=CIHAZ))
    print(f"ağırlık yüklendi: {AGIRLIK.name}")
else:
    model = egit()
    AGIRLIK.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), AGIRLIK)
model.eval()
Z32 = cikti_al(model)
ACC32 = dogruluk(Z32)
print(f"FP32 test doğruluğu: {ACC32:.2f}%  (10 000 görüntü; standart hata ~{np.sqrt(ACC32 * (100 - ACC32) / 1e4):.2f} puan)")


def sqnr(z, z0=None):
    z0 = Z32 if z0 is None else z0
    return 10 * torch.log10((z0 ** 2).sum() / ((z0 - z) ** 2).sum()).item()


# =============================================================== 3. BN katlama
print("\n=== 3. BatchNorm katlama ===")


def bn_katla(conv, bn):
    """W' = gamma W / sigma, b' = beta + gamma (b - mu) / sigma; sigma = sqrt(var + eps)."""
    sigma = torch.sqrt(bn.running_var + bn.eps)
    k = bn.weight / sigma                                       # kanal başına çarpan gamma/sigma
    yeni = copy.deepcopy(conv)
    yeni.weight = nn.Parameter(conv.weight.detach() * k.view(-1, 1, 1, 1))
    b0 = conv.bias.detach() if conv.bias is not None else torch.zeros_like(bn.running_mean)
    yeni.bias = nn.Parameter(bn.bias.detach() + k * (b0 - bn.running_mean))
    return yeni


def modeli_katla(m):
    m = copy.deepcopy(m).eval()
    m.conv1, m.bn1 = bn_katla(m.conv1, m.bn1), nn.Identity()
    for kat in (m.layer1, m.layer2, m.layer3, m.layer4):
        for blok in kat:
            blok.conv1, blok.bn1 = bn_katla(blok.conv1, blok.bn1), nn.Identity()
            blok.conv2, blok.bn2 = bn_katla(blok.conv2, blok.bn2), nn.Identity()
            if blok.downsample is not None:
                blok.downsample = nn.Sequential(bn_katla(blok.downsample[0], blok.downsample[1]))
    return m


from torch.nn.utils.fusion import fuse_conv_bn_eval  # noqa: E402

c_bizim = bn_katla(model.layer2[0].conv1, model.layer2[0].bn1)
c_torch = fuse_conv_bn_eval(copy.deepcopy(model.layer2[0].conv1), copy.deepcopy(model.layer2[0].bn1))
fw = (c_bizim.weight - c_torch.weight).abs().max().item()
fb = (c_bizim.bias - c_torch.bias).abs().max().item()
print(f"layer2.0.conv1: bizim ve fuse_conv_bn_eval farkı W {fw:.1e}, b {fb:.1e} (eşik 1e-6) {gecti(max(fw, fb) < 1e-6)}")
katli = modeli_katla(model)
Zk = cikti_al(katli)
fark = (Zk - Z32).abs().max().item()
n_bn = sum(isinstance(t, nn.BatchNorm2d) for t in model.modules())
print(f"katlanmış model: BN sayısı {n_bn} -> {sum(isinstance(t, nn.BatchNorm2d) for t in katli.modules())}, "
      f"logit en büyük farkı {fark:.2e} (eşik 1e-3) {gecti(fark < 1e-3)}, doğruluk {dogruluk(Zk):.2f}%")
oran = []
for ad, t in katli.named_modules():
    if isinstance(t, nn.Conv2d):
        a = t.weight.detach().abs().amax((1, 2, 3))
        oran.append((ad, (a.max() / a.min()).item()))
oran.sort(key=lambda r: -r[1])
print("katlanmış ağırlıkta kanal absmax oranı (en büyük / en küçük), en yüksek 3: "
      + ", ".join(f"{a} {o:.1f}" for a, o in oran[:3]))
a_once = model.layer1[0].conv1.weight.detach().abs().amax((1, 2, 3))
a_sonra = katli.layer1[0].conv1.weight.detach().abs().amax((1, 2, 3))
print(f"layer1.0.conv1 kanal absmax oranı: katlamadan önce {(a_once.max() / a_once.min()).item():.1f}, "
      f"sonra {(a_sonra.max() / a_sonra.min()).item():.1f}")


# =============================================================== 4. benzetim ve yalnız ağırlık
print("\n=== 4. Nicemleme benzetimi ve yalnız ağırlık nicemleme ===")


def fq_agirlik(W, bit, kanal_basina):
    """Simetrik ağırlık: q in [-(2^(b-1)-1), 2^(b-1)-1], s = max|W| / qmax (kanal başına ya da tek)."""
    qmax = 2 ** (bit - 1) - 1
    if kanal_basina:
        s = W.abs().amax(dim=tuple(range(1, W.ndim)), keepdim=True) / qmax
    else:
        s = W.abs().max() / qmax
    return torch.clamp(torch.round(W / s), -qmax, qmax) * s, s


def fq_aktivasyon(x, p):
    """Afin nicemle-geri nicemle: x^ = s (clamp(round(x/s) + z, qmin, qmax) - z)."""
    return (torch.clamp(torch.round(x / p["s"]) + p["z"], p["qmin"], p["qmax"]) - p["z"]) * p["s"]


# torch karşılıklarıyla denetim
Wt = katli.layer3[1].conv2.weight.detach()
Wb, s_k = fq_agirlik(Wt, 8, True)
Wr = torch.fake_quantize_per_channel_affine(Wt, s_k.flatten(), torch.zeros(Wt.shape[0], dtype=torch.int32,
                                            device=CIHAZ), 0, -127, 127)
xa = torch.relu(torch.randn(4096, device=CIHAZ)) * 3
pa = {"s": 6.0 / 255, "z": 0.0, "qmin": 0, "qmax": 255}
xr = torch.fake_quantize_per_tensor_affine(xa, 6.0 / 255, 0, 0, 255)
d1 = (Wb - Wr).abs().max().item()
d2 = (fq_aktivasyon(xa, pa) - xr).abs().max().item()
print(f"fq_agirlik - fake_quantize_per_channel_affine en büyük fark {d1:.1e}; "
      f"fq_aktivasyon - fake_quantize_per_tensor_affine {d2:.1e} (eşik: s'nin %1'i) "
      f"{gecti(d1 < 0.01 * s_k.min().item() and d2 < 0.01 * 6 / 255)}")


class Benzetim:
    """Katlanmış modelde Conv/Linear girdilerine Q/DQ koyar (Wu ve ark. 2020 §4: hesap katmanının girdileri)."""

    def __init__(self, m):
        self.m = m
        self.kat = [(a, t) for a, t in m.named_modules() if isinstance(t, (nn.Conv2d, nn.Linear))]
        self.ad = [a for a, _ in self.kat]
        self.W0 = {a: t.weight.detach().clone() for a, t in self.kat}
        self.kip, self.aq, self.fp16, self.ist = "kapali", {}, set(), {}
        for a, t in self.kat:
            t.register_forward_pre_hook(self._kanca(a))

    def _kanca(self, a):
        def f(_, args):
            x = args[0]
            if self.kip == "minmax":
                d = self.ist.setdefault(a, {"amax": 0.0, "min": 0.0, "max": 0.0})
                d["amax"] = max(d["amax"], x.abs().max().item())
                d["min"], d["max"] = min(d["min"], x.min().item()), max(d["max"], x.max().item())
            elif self.kip == "hist":
                d = self.ist[a]
                h = torch.histc(x.abs().float(), bins=2048, min=0.0, max=d["amax"]).double().cpu().numpy()
                d["hist"] = d.get("hist", 0) + h
            elif self.kip == "nicemle":
                if a in self.fp16:
                    return (x.half().float(),)
                p = self.aq.get(a)
                if p is None:
                    return None
                if p == "dinamik":                              # görüntü başına çalışma anında min-max
                    lo = torch.clamp(x.amin(dim=tuple(range(1, x.ndim)), keepdim=True), max=0)
                    hi = torch.clamp(x.amax(dim=tuple(range(1, x.ndim)), keepdim=True), min=1e-8)
                    s = (hi - lo) / 255
                    return (fq_aktivasyon(x, {"s": s, "z": torch.round(-lo / s), "qmin": 0, "qmax": 255}),)
                return (fq_aktivasyon(x, p),)
            return None
        return f

    def agirlik(self, bit=None, kanal_basina=True, katmanlar=None):
        for a, t in self.kat:
            W0 = self.W0[a]
            if a in self.fp16:
                t.weight.data = W0.half().float()
            elif bit is None or (katmanlar is not None and a not in katmanlar):
                t.weight.data = W0.clone()
            else:
                t.weight.data = fq_agirlik(W0, bit, kanal_basina)[0]

    @torch.no_grad()
    def kalibre(self, Xc, bs=256):
        self.ist = {}
        for kip in ("minmax", "hist"):
            self.kip = kip
            for k in range(0, len(Xc), bs):
                self.m(Xc[k:k + bs])
        self.kip = "kapali"

    def calistir(self, X=None):
        self.kip = "nicemle"
        z = cikti_al(self.m, X)
        self.kip = "kapali"
        return z


def esik(d, yontem, bit, simetrik=False):
    """|x| histogramından kırpma eşiği T. nq: [0, T] aralığına düşen nicem düzeyi sayısı."""
    h, amax = d["hist"], d["amax"]
    w = amax / len(h)
    isaretli = d["min"] < 0
    nq = 2 ** (bit - 1) if (isaretli or simetrik) else 2 ** bit
    if yontem == "minmax":
        return amax
    if yontem.startswith("p"):                                  # yüzdelik, örn. p99.99
        cdf = np.cumsum(h) / h.sum()
        k = int(np.searchsorted(cdf, float(yontem[1:]) / 100))
        return (k + 1) * w
    if yontem in ("kl", "kl0"):
        if yontem == "kl0":                                     # sıfır tepesi düzeltmesi: h_0 := h_1
            h = h.copy()
            h[0] = h[1]
        kl = [kl_aday(h, i, nq)[0] for i in range(nq, len(h) + 1)]
        return (nq + int(np.argmin(kl))) * w
    if yontem == "mse":                                         # kutu merkezleriyle beklenen kare hata
        c = (np.arange(len(h)) + 0.5) * w
        T = np.arange(1, len(h) + 1)[:, None] * w
        s = T / (nq - 1)
        hata = ((c[None, :] - np.clip(np.round(c[None, :] / s), 0, nq - 1) * s) ** 2 * h[None, :]).sum(1)
        return float(T[int(np.argmin(hata)), 0])
    raise ValueError(yontem)


def akt_param(d, T, bit, simetrik=False):
    if simetrik:
        qm = 2 ** (bit - 1) - 1
        return {"s": T / qm, "z": 0.0, "qmin": -qm, "qmax": qm}
    lo, hi = max(d["min"], -T), min(d["max"], T)
    lo = min(lo, 0.0)                                           # gerçel 0 aralıkta kalsın
    L = 2 ** bit - 1
    s = max(hi - lo, 1e-8) / L
    z = float(np.clip(np.round(-lo / s), 0, L))
    return {"s": s, "z": z, "qmin": 0, "qmax": L}


def aktivasyon_kur(B, yontem, bit, simetrik=False, katmanlar=None):
    B.aq = {}
    for a in B.ad:
        if katmanlar is not None and a not in katmanlar:
            continue
        if yontem == "dinamik":
            B.aq[a] = "dinamik"
            continue
        d = B.ist[a]
        B.aq[a] = akt_param(d, esik(d, yontem, bit, simetrik), bit, simetrik)


B = Benzetim(copy.deepcopy(katli))
print(f"nicemlenen katman sayısı: {len(B.ad)} (evrişim + fc); ilk: {B.ad[0]}, son: {B.ad[-1]}")
print(f"{'yalnız ağırlık':24s} {'doğruluk':>9s} {'logit SQNR (dB)':>16s}")
for bit in (8, 4):
    for kb in (False, True):
        B.agirlik(bit, kb)
        z = B.calistir()
        print(f"W{bit} {'kanal başına' if kb else 'tensör başına':20s} {dogruluk(z):8.2f}% {sqnr(z):15.2f}")
B.agirlik(None)

# =============================================================== 5. füzyon ve ReLU
print("\n=== 5. Füzyon: nicemleyiciyi ReLU'dan önce mi sonra mı koymalı? ===")
with torch.no_grad():
    yakala = {}
    # clone(): torchvision bloğundaki ReLU yerinde (inplace) çalışır ve tensörü değiştirir
    hk = katli.layer2[0].conv1.register_forward_hook(lambda m, i, o: yakala.__setitem__("o", o.clone()))
    katli(Xte[:256])
    hk.remove()
on = yakala["o"]                                                # Conv+BN (katlı) çıktısı, ReLU öncesi
sonra = torch.relu(on)
for ad, t, lo in (("ReLU öncesi (işaretli)", on, on.min().item()), ("ReLU sonrası (füzyon)", sonra, 0.0)):
    hi = t.max().item()
    s = (hi - lo) / 255
    p = {"s": s, "z": round(-lo / s), "qmin": 0, "qmax": 255}
    xh = torch.relu(fq_aktivasyon(t, p))                         # her iki durumda da sonuç ReLU'dan geçer
    print(f"{ad:24s} aralık [{lo:7.3f}, {hi:6.3f}] s={s:.5f}  ReLU sonrası SQNR={10 * torch.log10((sonra ** 2).sum() / ((sonra - xh) ** 2).sum()).item():6.2f} dB")

# =============================================================== 6. kalibrasyon yöntemleri
print("\n=== 6. Kalibrasyon yöntemleri (512 eğitim görüntüsü) ===")
g = torch.Generator(device="cpu").manual_seed(1)
kal_idx = torch.randperm(len(Xtr8), generator=g)[:512].to(CIHAZ)
Xkal = norm(Xtr8[kal_idx])
t0 = time.time()
B.kalibre(Xkal)
print(f"histogram toplama: {time.time() - t0:.2f} s; 2048 kutu, |x| üzerinde")
YONT = ["minmax", "p99.9", "p99.99", "p99.999", "kl", "kl0", "mse"]
ornek = "layer3.0.conv2"
d = B.ist[ornek]
for bit in (8,):
    t0 = time.time()
    es = {y: esik(d, y, bit) for y in YONT}
    print(f"{ornek} girdisi: amax={d['amax']:.3f}, eşikler: " + ", ".join(f"{y}={v:.3f}" for y, v in es.items())
          + f"  (süre {time.time() - t0:.2f} s)")
    for y in ("kl", "kl0"):
        print(f"  {y}: ölçek oranı min-max / {y} = {es['minmax'] / es[y]:.2f}; eşik kutusu i = "
              f"{int(round(es[y] / (d['amax'] / 2048)))}; eşiğin dışında kalan değer oranı = "
              f"{d['hist'][int(round(es[y] / (d['amax'] / 2048))):].sum() / d['hist'].sum() * 100:.4f}%")
    print(f"  sıfır kutusundaki kütle h_0/toplam = {d['hist'][0] / d['hist'].sum():.4f}; "
          f"h_1/toplam = {d['hist'][1] / d['hist'].sum():.5f}")
    sifir = [B.ist[a]["hist"][0] / B.ist[a]["hist"].sum() for a in B.ad]
    print(f"  21 katmanda sıfır kutusu payı: en az {min(sifir):.3f} ({B.ad[int(np.argmin(sifir))]}), "
          f"en çok {max(sifir):.3f} ({B.ad[int(np.argmax(sifir))]})")

SONUC = {}
print(f"{'aktivasyon':22s} " + " ".join(f"{'W8A' + str(b):>16s}" for b in (8, 6, 4)))
B.agirlik(8, True)
for sim in (False, True):
    for y in YONT + (["dinamik"] if not sim else []):
        satir = []
        for bit in (8, 6, 4):
            if y == "dinamik" and bit != 8:
                satir.append(f"{'-':>16s}")
                continue
            aktivasyon_kur(B, y, bit, sim)
            z = B.calistir()
            SONUC[(y, sim, bit)] = (dogruluk(z), sqnr(z))
            satir.append(f"{dogruluk(z):6.2f}% {sqnr(z):6.2f}dB")
        print(f"{y + (' sim' if sim else ' asim'):22s} " + " ".join(satir))
for y in ("minmax", "kl", "kl0", "mse"):
    a8 = SONUC[(y, False, 8)][0]
    print(f"W8A8 {y:6s} asimetrik doğruluk kaybı {ACC32 - a8:5.2f} puan (eşik 1 puan) {gecti(ACC32 - a8 < 1)}")

# Şekil 1: histogram ve eşikler; KL ve MSE eğrisi
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
h = d["hist"]
w = d["amax"] / len(h)
ax[0].bar(np.arange(len(h)) * w, h, width=w, color="#4c72b0", lw=0)
ax[0].set_yscale("log")
renk = {"minmax": "k", "p99.99": "#dd8452", "kl": "#c44e52", "kl0": "#8172b3", "mse": "#55a868"}
for y, r in renk.items():
    ax[0].axvline(es[y], color=r, ls="--", lw=1.4, label=f"{y}: {es[y]:.2f}")
ax[0].set_xlabel("|x| (layer3.0.conv2 girdisi)")
ax[0].set_ylabel("sayım (log)")
ax[0].legend()
ax[0].set_title("Aktivasyon histogramı ve eşikler (A8)")
nq = 256
kl = np.array([kl_aday(h, i, nq)[0] for i in range(nq, len(h) + 1)])
h0 = h.copy()
h0[0] = h0[1]
kl0 = np.array([kl_aday(h0, i, nq)[0] for i in range(nq, len(h) + 1)])
Tx = np.arange(nq, len(h) + 1) * w
c = (np.arange(len(h)) + 0.5) * w
ms = []
for T in Tx:
    s = T / (nq - 1)
    ms.append(((c - np.clip(np.round(c / s), 0, nq - 1) * s) ** 2 * h).sum() / h.sum())
ax[1].plot(Tx, kl, color="#c44e52", label="KL (ham)")
ax[1].plot(Tx, kl0, color="#8172b3", label="KL (h0 := h1)")
ax[1].legend(loc="upper center")
ax[1].set_xlabel("aday eşik T")
ax[1].set_ylabel("KL", color="#c44e52")
ax2 = ax[1].twinx()
ax2.plot(Tx, ms, color="#55a868", label="MSE")
ax2.set_ylabel("ortalama kare hata", color="#55a868")
ax2.set_yscale("log")
ax[1].axvline(es["kl"], color="#c44e52", ls="--", lw=1)
ax[1].axvline(es["kl0"], color="#8172b3", ls="--", lw=1)
ax[1].axvline(es["mse"], color="#55a868", ls=":", lw=1)
ax[1].set_title("Aday eşiğe göre KL ve MSE")
fig.tight_layout()
fig.savefig(CIKTI / "0007_histogram_esikler.png", dpi=130)
plt.close(fig)

# =============================================================== 7. aykırı değerli kalibrasyon
print("\n=== 7. Kalibrasyon kümesinde tek bozuk kare ===")
bozuk = (Xtr8[kal_idx[:1]].float() - ORT) / SS                  # /255 unutulmuş ön işleme
Xkal_b = torch.cat([Xkal, bozuk])
print(f"bozuk karenin girdi aralığı [{bozuk.min().item():.1f}, {bozuk.max().item():.1f}], "
      f"normal kalibrasyon [{Xkal.min().item():.2f}, {Xkal.max().item():.2f}]")
B2 = Benzetim(copy.deepcopy(katli))
B2.kalibre(Xkal_b)
B2.agirlik(8, True)
print(f"{'yöntem':10s} {'temiz A8':>9s} {'bozuk A8':>9s} {'temiz A6':>9s} {'bozuk A6':>9s}  {ornek} eşik temiz -> bozuk")
for y in ("minmax", "p99.99", "p99.999", "kl", "kl0", "mse"):
    sat = []
    for bit in (8, 6):
        aktivasyon_kur(B2, y, bit)
        sat.append((SONUC[(y, False, bit)][0], dogruluk(B2.calistir())))
    print(f"{y:10s} {sat[0][0]:8.2f}% {sat[0][1]:8.2f}% {sat[1][0]:8.2f}% {sat[1][1]:8.2f}%  "
          f"{esik(B.ist[ornek], y, 8):.3f} -> {esik(B2.ist[ornek], y, 8):.3f}")
del B2

# =============================================================== 8. kalibrasyon kümesi
print("\n=== 8. Kalibrasyon kümesi: boyut, temsil gücü, video kareleri ===")


def kume_dene(Xc, yontemler=("minmax", "p99.99", "kl0"), bitler=(8, 4)):
    Bk = Benzetim(copy.deepcopy(katli))
    Bk.kalibre(Xc)
    Bk.agirlik(8, True)
    r = {}
    for y in yontemler:
        for bit in bitler:
            aktivasyon_kur(Bk, y, bit)
            r[(y, bit)] = dogruluk(Bk.calistir())
    return r


boyut_sonuc = {}
print(f"{'boyut':>6s} " + " ".join(f"{y + ' A' + str(b):>14s}" for y in ("minmax", "p99.99", "kl0") for b in (8, 4))
      + "   (3 tohum: ortalama ± std)")
for n in (8, 32, 128, 512, 2048):
    tum = []
    for tohum in range(3):
        gg = torch.Generator(device="cpu").manual_seed(100 + tohum)
        ix = torch.randperm(len(Xtr8), generator=gg)[:n].to(CIHAZ)
        tum.append(kume_dene(norm(Xtr8[ix])))
    anah = [(y, b) for y in ("minmax", "p99.99", "kl0") for b in (8, 4)]
    boyut_sonuc[n] = {k: (np.mean([t[k] for t in tum]), np.std([t[k] for t in tum])) for k in anah}
    print(f"{n:6d} " + " ".join(f"{boyut_sonuc[n][k][0]:7.2f}±{boyut_sonuc[n][k][1]:4.2f}" for k in anah))

# temsil gücü: tek sınıf ve video benzetimi
sinif0 = torch.nonzero(Ytr == 0).flatten()[:256]               # yalnız "uçak"
gv = torch.Generator(device=CIHAZ).manual_seed(7)
taban = torch.randperm(len(Xtr8), device=CIHAZ, generator=gv)[:64]   # 64 sahne (klip)
kareler = []
for t in range(64):                                             # klip başına 64 kare: kayma + parlaklık
    xs = torch.roll(Xtr8[taban].float(), shifts=(t // 16, t // 8), dims=(2, 3))
    kareler.append((xs * (0.9 + 0.2 * np.sin(2 * np.pi * t / 64))).clamp(0, 255))
video = torch.stack(kareler, 1).reshape(-1, 3, 32, 32)          # sıra: klip 0 kare 0..63, klip 1 ...
vnorm = lambda v: (v / 255 - ORT) / SS                          # noqa: E731
secim = {
    "rastgele 256 (eğitim)": norm(Xtr8[kal_idx[:256]]),
    "tek sınıf 256 (uçak)": norm(Xtr8[sinif0]),
    "video ardışık 256 kare": vnorm(video[:256]),
    "video adımlı 256 kare": vnorm(video[::16]),
}
print(f"{'kalibrasyon kümesi':26s} {'sahne':>5s} " + " ".join(f"{y + ' A' + str(b):>11s}" for y in ("minmax", "kl0") for b in (8, 4)))
for ad, Xc in secim.items():
    sahne = {"rastgele 256 (eğitim)": 256, "tek sınıf 256 (uçak)": 256,
             "video ardışık 256 kare": 4, "video adımlı 256 kare": 64}[ad]
    r = kume_dene(Xc, ("minmax", "kl0"))
    print(f"{ad:26s} {sahne:5d} " + " ".join(f"{r[(y, b)]:10.2f}%" for y in ("minmax", "kl0") for b in (8, 4)))

# =============================================================== 9. duyarlılık
print("\n=== 9. Katman başına duyarlılık (yalnız o katman nicemli, kl0, asimetrik) ===")
duy = []
for a in B.ad:
    B.fp16 = set()
    sat = [a]
    for bit in (8, 4):
        B.agirlik(bit, True, katmanlar={a})
        aktivasyon_kur(B, "kl0", bit, katmanlar={a})
        z = B.calistir()
        sat += [dogruluk(z), sqnr(z)]
    duy.append(sat)
print(f"{'katman':24s} {'W8A8 doğr.':>10s} {'SQNR':>7s} {'W4A4 doğr.':>10s} {'SQNR':>7s}")
for a, d8, s8, d4, s4 in duy:
    print(f"{a:24s} {d8:9.2f}% {s8:7.2f} {d4:9.2f}% {s4:7.2f}")
sira = sorted(duy, key=lambda r: r[4])                          # W4A4 SQNR'ı en düşük = en hassas
print("en hassas 5 katman (W4A4 logit SQNR'a göre): " + ", ".join(r[0] for r in sira[:5]))

print("\nKısmi nicemleme: bütün model W4A4 (kanal başına ağırlık, kl0), en hassas k katman FP16")
kismi = []
for k in range(0, 8):
    B.fp16 = {r[0] for r in sira[:k]}
    B.agirlik(4, True)
    aktivasyon_kur(B, "kl0", 4)
    z = B.calistir()
    kismi.append((k, dogruluk(z), sqnr(z)))
    print(f"  k={k} FP16 katman: {', '.join(r[0] for r in sira[:k]) or '-':60s} doğruluk {dogruluk(z):6.2f}%  SQNR {sqnr(z):6.2f} dB")
B.fp16 = set()

fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [2.2, 1]})
xs = np.arange(len(duy))
ax[0].bar(xs - 0.2, [r[2] for r in duy], 0.4, label="W8A8", color="#4c72b0")
ax[0].bar(xs + 0.2, [r[4] for r in duy], 0.4, label="W4A4", color="#c44e52")
ax[0].set_xticks(xs, [r[0].replace("layer", "L").replace(".downsample.0", ".ds") for r in duy], rotation=70, fontsize=8)
ax[0].set_ylabel("logit SQNR (dB), yalnız bu katman nicemli")
ax[0].legend()
ax[0].set_title("Katman başına duyarlılık (düşük SQNR = hassas)")
ax[1].plot([k for k, _, _ in kismi], [a for _, a, _ in kismi], "o-", color="#c44e52", label="W4A4 + k katman FP16")
ax[1].axhline(ACC32, color="k", ls="--", lw=1, label=f"FP32 {ACC32:.2f}%")
ax[1].set_xlabel("FP16'da bırakılan en hassas katman sayısı k")
ax[1].set_ylabel("test doğruluğu (%)")
ax[1].legend()
ax[1].set_title("Kısmi nicemleme")
fig.tight_layout()
fig.savefig(CIKTI / "0007_duyarlilik.png", dpi=130)
plt.close(fig)

# =============================================================== 10. PT2E
print("\n=== 10. PT2E akışı (torch.export + torchao.quantization.pt2e) ===")
import logging  # noqa: E402
logging.disable(logging.WARNING)                                # torchao içe aktarımındaki uyarı satırlarını sustur
import torchao  # noqa: E402
from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_pt2e  # noqa: E402
from torchao.quantization.pt2e.quantizer.x86_inductor_quantizer import (  # noqa: E402
    X86InductorQuantizer, get_default_x86_inductor_quantization_config)
from torchao.quantization.pt2e import MinMaxObserver  # noqa: E402
from torchao.quantization.pt2e.quantizer import QuantizationSpec  # noqa: E402

print(f"torchao {torchao.__version__}; torch.ao.quantization.quantize_pt2e var mı: "
      f"{hasattr(torch.ao.quantization, 'quantize_pt2e')}")
n_pt = 2000                                                     # CPU'da değerlendirme: ilk 2000 test görüntüsü
Xte_c, Yte_c = Xte[:n_pt].cpu(), Yte[:n_pt].cpu()


def blok_ileri(self, x):
    """BasicBlock.forward ile aynı hesap; tek ReLU modülü yerine iki ayrı modül."""
    o = self.relu1(self.bn1(self.conv1(x)))
    o = self.bn2(self.conv2(o))
    k = x if self.downsample is None else self.downsample(x)
    return self.relu2(o + k)


m_cpu = copy.deepcopy(model).cpu().eval()
for kat in (m_cpu.layer1, m_cpu.layer2, m_cpu.layer3, m_cpu.layer4):
    for blok in kat:                                            # X86 nicemleyicisi Conv+Add+ReLU örüntüsünü
        blok.relu1, blok.relu2 = nn.ReLU(), nn.ReLU()           # modül kaynağına göre arar; paylaşılan ReLU
        blok.forward = types.MethodType(blok_ileri, blok)       # iki çıkışlı bölüm verir ve hata atar
with torch.no_grad():
    Z32_c = m_cpu(Xte_c)


def pt2e_calistir(ayar, ad):
    t0 = time.time()
    ep = torch.export.export(copy.deepcopy(m_cpu), (Xte_c[:4],),                  # yığın boyutu dinamik
                             dynamic_shapes=({0: torch.export.Dim("b", min=2, max=4096)},)).module()
    nq = X86InductorQuantizer().set_global(ayar)
    hazir = prepare_pt2e(ep, nq)                                # gözlemciler eklenir, BN katlanır
    with torch.no_grad():
        for k in range(0, 512, 128):
            hazir(Xkal[k:k + 128].cpu())                        # kalibrasyon: 512 görüntü
    son = convert_pt2e(hazir)                                    # gözlemci -> quantize/dequantize düğümü
    with torch.no_grad():
        z = torch.cat([son(Xte_c[k:k + 500]) for k in range(0, n_pt, 500)])
    say = {}
    for n in son.graph.nodes:
        if n.op == "call_function":
            k = str(n.target).split(".")[-2] if "." in str(n.target) else str(n.target)
            if any(t in k for t in ("quantize", "conv", "linear", "batch_norm", "choose_qparams")):
                say[k] = say.get(k, 0) + 1
    print(f"{ad:30s} doğruluk {dogruluk(z, Yte_c):6.2f}% (FP32 {dogruluk(Z32_c, Yte_c):.2f}%), "
          f"logit SQNR {sqnr(z, Z32_c):6.2f} dB, süre {time.time() - t0:5.1f} s")
    print(f"{'':30s} düğümler: {dict(sorted(say.items()))}")
    return son


pt2e_calistir(get_default_x86_inductor_quantization_config(), "statik (HistogramObserver)")
var = get_default_x86_inductor_quantization_config()
mm = QuantizationSpec(dtype=torch.uint8, quant_min=0, quant_max=255, qscheme=torch.per_tensor_affine,
                      is_dynamic=False, observer_or_fake_quant_ctr=MinMaxObserver.with_args(eps=2 ** -12))
var_mm = type(var)(mm, mm, var.weight, var.bias, var.is_qat)
pt2e_calistir(var_mm, "statik (MinMaxObserver)")
pt2e_calistir(get_default_x86_inductor_quantization_config(is_dynamic=True), "dinamik (PlaceholderObserver)")
# Bizim benzetimimizin aynı 2000 görüntüdeki karşılığı
B.agirlik(8, True)
for y in ("minmax", "mse", "kl0"):
    aktivasyon_kur(B, y, 8)
    zb = B.calistir(Xte[:n_pt])
    print(f"{'bizim benzetim W8A8 ' + y:30s} doğruluk {dogruluk(zb, Yte[:n_pt]):6.2f}%, "
          f"logit SQNR {sqnr(zb, Z32[:n_pt]):6.2f} dB")
print(f"\ntepe GPU belleği: {torch.cuda.max_memory_allocated() / 2 ** 20:.0f} MiB")
```

Eğitim çalıştırmasının (`--egit`) eğitim satırları:

```
  epoch  5 kayıp=0.5322 test doğruluğu=77.26% süre=26 s
  epoch 10 kayıp=0.3000 test doğruluğu=87.34% süre=49 s
  epoch 15 kayıp=0.1149 test doğruluğu=91.11% süre=72 s
FP32 test doğruluğu: 91.11%  (10 000 görüntü; standart hata ~0.28 puan)
```

Ağırlık dosyasını yükleyen son çalıştırmanın tam çıktısı:

```
=== 1. Elle örnekler ===
1a T=14.0 s=2.0000 q=[0, 0, 0, 1, 1, 1, 2, 7] x^=[0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 4.0, 14.0]
     iç değer hata^2 toplamı=2.7400 ort=0.391429 aykırı hata^2=0.0000 tüm ort=0.3425 iç değerin kullandığı düzey=3
1a T= 7.0 s=1.0000 q=[0, 1, 1, 1, 2, 3, 3, 7] x^=[0.0, 1.0, 1.0, 1.0, 2.0, 3.0, 3.0, 7.0]
     iç değer hata^2 toplamı=0.5400 ort=0.077143 aykırı hata^2=49.0000 tüm ort=6.1925 iç değerin kullandığı düzey=4
1a T= 3.5 s=0.5000 q=[0, 1, 2, 3, 4, 5, 6, 7] x^=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]
     iç değer hata^2 toplamı=0.0900 ort=0.012857 aykırı hata^2=110.2500 tüm ort=13.7925 iç değerin kullandığı düzey=7
1a s^2/12: T=14 -> 0.3333, T=3.5 -> 0.020833
1b W'=[[1.2, -4.0], [0.036, -0.12]] b'=[-0.7000000000000001, 0.0] BN çıktısı=[-1.5, -0.024] katlanmış=[-1.5, -0.024] fark=0.0e+00 GEÇTİ
1c tensör başına s=[0.0314961, 0.0314961] kanal-2 q=[1, -4] x^=[0.0314961, -0.1259843] göreli hata=[-0.1251, 0.0499]
1c kanal başına  s=[0.0314961, 0.0009449] kanal-2 q=[38, -127] x^=[0.0359055, -0.12] göreli hata=[-0.0026, -0.0]
1d i=2 P=[8, 14] Q=[8.0, 6.0] KL=0.08720
1d i=3 P=[8, 6, 8] Q=[8.0, 5.0, 5.0] KL=0.01996
1d i=4 P=[8, 6, 4, 4] Q=[7.0, 7.0, 3.0, 3.0] KL=0.01582
1d i=5 P=[8, 6, 4, 2, 2] Q=[7.0, 7.0, 2.3333, 2.3333, 2.3333] KL=0.02997
1d i=6 P=[8, 6, 4, 2, 1, 1] Q=[6.0, 6.0, 6.0, 1.0, 1.0, 1.0] KL=0.04738
1d i=7 P=[8, 6, 4, 2, 1, 0, 1] Q=[6.0, 6.0, 6.0, 1.0, 1.0, 0.0, 1.0] KL=0.04738
1d i=8 P=[8, 6, 4, 2, 1, 0, 0, 1] Q=[5.0, 5.0, 5.0, 5.0, 1.0, 0.0, 0.0, 1.0] KL=0.09676
1d en iyi i = 4 -> eşik = 4 kutu genişliği
1e asimetrik s=6/255=0.02353  simetrik s=6/127=0.04724  varyans oranı=4.032

=== 2. Veri ve model ===
torch 2.15.0+cu132, torchvision 0.29.2+cu132, GPU NVIDIA GeForce RTX 5070 Ti
eğitim (50000, 3, 32, 32)  test (10000, 3, 32, 32)
ağırlık yüklendi: 0007_resnet18_cifar10.pt
FP32 test doğruluğu: 91.11%  (10 000 görüntü; standart hata ~0.28 puan)

=== 3. BatchNorm katlama ===
layer2.0.conv1: bizim ve fuse_conv_bn_eval farkı W 7.5e-09, b 2.4e-07 (eşik 1e-6) GEÇTİ
katlanmış model: BN sayısı 20 -> 0, logit en büyük farkı 4.77e-05 (eşik 1e-3) GEÇTİ, doğruluk 91.11%
katlanmış ağırlıkta kanal absmax oranı (en büyük / en küçük), en yüksek 3: conv1 13.1, layer1.0.conv1 3.2, layer3.0.downsample.0 2.9
layer1.0.conv1 kanal absmax oranı: katlamadan önce 1.9, sonra 3.2

=== 4. Nicemleme benzetimi ve yalnız ağırlık nicemleme ===
fq_agirlik - fake_quantize_per_channel_affine en büyük fark 0.0e+00; fq_aktivasyon - fake_quantize_per_tensor_affine 0.0e+00 (eşik: s'nin %1'i) GEÇTİ
nicemlenen katman sayısı: 21 (evrişim + fc); ilk: conv1, son: fc
yalnız ağırlık            doğruluk  logit SQNR (dB)
W8 tensör başına           91.05%           38.88
W8 kanal başına            91.09%           44.74
W4 tensör başına           89.10%           13.97
W4 kanal başına            90.60%           19.27

=== 5. Füzyon: nicemleyiciyi ReLU'dan önce mi sonra mı koymalı? ===
ReLU öncesi (işaretli)   aralık [ -9.197,  9.753] s=0.07432  ReLU sonrası SQNR= 33.20 dB
ReLU sonrası (füzyon)    aralık [  0.000,  9.753] s=0.03825  ReLU sonrası SQNR= 38.97 dB

=== 6. Kalibrasyon yöntemleri (512 eğitim görüntüsü) ===
histogram toplama: 0.21 s; 2048 kutu, |x| üzerinde
layer3.0.conv2 girdisi: amax=8.374, eşikler: minmax=8.374, p99.9=3.741, p99.99=4.923, p99.999=6.051, kl=2.089, kl0=7.262, mse=6.256  (süre 0.22 s)
  kl: ölçek oranı min-max / kl = 4.01; eşik kutusu i = 511; eşiğin dışında kalan değer oranı = 2.3346%
  kl0: ölçek oranı min-max / kl0 = 1.15; eşik kutusu i = 1776; eşiğin dışında kalan değer oranı = 0.0001%
  sıfır kutusundaki kütle h_0/toplam = 0.5262; h_1/toplam = 0.00172
  21 katmanda sıfır kutusu payı: en az 0.002 (conv1), en çok 0.557 (layer4.1.conv1)
aktivasyon                         W8A8             W8A6             W8A4
minmax asim             91.07%  40.40dB  91.05%  28.71dB  88.66%  14.38dB
p99.9 asim              90.98%  22.49dB  91.03%  21.79dB  89.45%  15.03dB
p99.99 asim             91.09%  33.24dB  91.11%  28.58dB  89.44%  15.83dB
p99.999 asim            91.11%  39.84dB  91.13%  29.65dB  89.34%  15.51dB
kl asim                 87.68%   9.35dB  41.51%   1.63dB  10.73%  -0.19dB
kl0 asim                91.13%  40.68dB  91.09%  29.71dB  89.70%  15.94dB
mse asim                91.07%  40.03dB  91.12%  28.56dB  89.45%  15.06dB
dinamik asim            91.07%  41.69dB                -                -
minmax sim              91.05%  37.00dB  91.16%  24.68dB  83.83%   9.63dB
p99.9 sim               90.99%  22.46dB  90.92%  21.55dB  88.11%  13.39dB
p99.99 sim              91.09%  32.85dB  91.06%  26.90dB  87.93%  12.79dB
p99.999 sim             91.16%  37.93dB  90.91%  26.82dB  86.87%  11.60dB
kl sim                  35.83%   1.10dB  29.04%   1.01dB  10.00%  -0.17dB
kl0 sim                 91.11%  38.11dB  91.01%  27.22dB  88.22%  13.60dB
mse sim                 91.08%  36.58dB  91.04%  24.82dB  88.19%  11.82dB
W8A8 minmax asimetrik doğruluk kaybı  0.04 puan (eşik 1 puan) GEÇTİ
W8A8 kl     asimetrik doğruluk kaybı  3.43 puan (eşik 1 puan) KALDI
W8A8 kl0    asimetrik doğruluk kaybı -0.02 puan (eşik 1 puan) GEÇTİ
W8A8 mse    asimetrik doğruluk kaybı  0.04 puan (eşik 1 puan) GEÇTİ

=== 7. Kalibrasyon kümesinde tek bozuk kare ===
bozuk karenin girdi aralığı [6.2, 1045.2], normal kalibrasyon [-1.99, 2.13]
yöntem      temiz A8  bozuk A8  temiz A6  bozuk A6  layer3.0.conv2 eşik temiz -> bozuk
minmax        91.07%    10.71%    91.05%    10.00%  8.374 -> 491.010
p99.99        91.09%    13.54%    91.11%    10.00%  4.923 -> 165.189
p99.999       91.11%    12.68%    91.13%    10.00%  6.051 -> 330.617
kl            87.68%    76.40%    41.51%    75.31%  2.089 -> 122.513
kl0           91.13%    76.40%    91.09%    75.31%  7.262 -> 122.513
mse           91.07%    11.62%    91.12%    10.00%  6.256 -> 358.668

=== 8. Kalibrasyon kümesi: boyut, temsil gücü, video kareleri ===
 boyut      minmax A8      minmax A4      p99.99 A8      p99.99 A4         kl0 A8         kl0 A4   (3 tohum: ortalama ± std)
     8   91.12±0.02   89.22±0.06   91.07±0.02   89.60±0.06   91.07±0.07   89.67±0.07
    32   91.13±0.01   88.88±0.17   91.09±0.02   89.34±0.36   91.12±0.02   89.59±0.07
   128   91.11±0.02   88.84±0.25   91.10±0.02   89.51±0.15   91.13±0.03   89.48±0.10
   512   91.12±0.03   88.28±0.22   91.08±0.01   89.48±0.01   91.12±0.01   89.49±0.08
  2048   91.12±0.02   87.95±0.02   91.08±0.02   89.43±0.04   91.13±0.03   89.55±0.15
kalibrasyon kümesi         sahne   minmax A8   minmax A4      kl0 A8      kl0 A4
rastgele 256 (eğitim)        256      91.17%      88.88%      91.15%      89.49%
tek sınıf 256 (uçak)         256      91.16%      88.98%      91.16%      89.62%
video ardışık 256 kare         4      91.16%      88.67%      91.05%      89.38%
video adımlı 256 kare         64      91.12%      88.22%      91.16%      89.63%

=== 9. Katman başına duyarlılık (yalnız o katman nicemli, kl0, asimetrik) ===
katman                   W8A8 doğr.    SQNR W4A4 doğr.    SQNR
conv1                        91.09%   44.30     89.85%   16.52
layer1.0.conv1               91.08%   54.84     91.09%   30.22
layer1.0.conv2               91.12%   54.26     91.13%   31.93
layer1.1.conv1               91.12%   53.16     91.09%   30.22
layer1.1.conv2               91.09%   56.33     91.10%   31.68
layer2.0.conv1               91.12%   55.95     91.18%   33.41
layer2.0.conv2               91.10%   55.35     91.09%   30.79
layer2.0.downsample.0        91.11%   54.56     91.14%   29.13
layer2.1.conv1               91.09%   56.63     91.22%   30.40
layer2.1.conv2               91.13%   57.65     91.19%   32.36
layer3.0.conv1               91.09%   58.49     91.09%   35.57
layer3.0.conv2               91.10%   56.54     91.24%   33.39
layer3.0.downsample.0        91.10%   55.31     91.14%   32.85
layer3.1.conv1               91.09%   58.10     91.19%   32.10
layer3.1.conv2               91.08%   58.56     91.13%   35.13
layer4.0.conv1               91.11%   60.52     91.00%   37.04
layer4.0.conv2               91.08%   59.36     91.12%   34.72
layer4.0.downsample.0        91.12%   56.94     91.05%   33.00
layer4.1.conv1               91.11%   53.86     91.14%   34.74
layer4.1.conv2               91.10%   61.21     91.07%   38.56
fc                           91.12%   53.52     91.11%   26.58
en hassas 5 katman (W4A4 logit SQNR'a göre): conv1, fc, layer2.0.downsample.0, layer1.1.conv1, layer1.0.conv1

Kısmi nicemleme: bütün model W4A4 (kanal başına ağırlık, kl0), en hassas k katman FP16
  k=0 FP16 katman: -                                                            doğruluk  88.98%  SQNR  14.26 dB
  k=1 FP16 katman: conv1                                                        doğruluk  90.42%  SQNR  19.20 dB
  k=2 FP16 katman: conv1, fc                                                    doğruluk  90.57%  SQNR  20.31 dB
  k=3 FP16 katman: conv1, fc, layer2.0.downsample.0                             doğruluk  90.39%  SQNR  20.14 dB
  k=4 FP16 katman: conv1, fc, layer2.0.downsample.0, layer1.1.conv1             doğruluk  90.52%  SQNR  20.74 dB
  k=5 FP16 katman: conv1, fc, layer2.0.downsample.0, layer1.1.conv1, layer1.0.conv1 doğruluk  90.41%  SQNR  20.77 dB
  k=6 FP16 katman: conv1, fc, layer2.0.downsample.0, layer1.1.conv1, layer1.0.conv1, layer2.1.conv1 doğruluk  90.55%  SQNR  21.33 dB
  k=7 FP16 katman: conv1, fc, layer2.0.downsample.0, layer1.1.conv1, layer1.0.conv1, layer2.1.conv1, layer2.0.conv2 doğruluk  90.70%  SQNR  21.51 dB

=== 10. PT2E akışı (torch.export + torchao.quantization.pt2e) ===
torchao 0.18.0; torch.ao.quantization.quantize_pt2e var mı: False
statik (HistogramObserver)     doğruluk  91.45% (FP32 91.45%), logit SQNR  37.46 dB, süre  12.5 s
                               düğümler: {'conv2d': 20, 'dequantize_per_channel': 21, 'dequantize_per_tensor': 31, 'linear': 1, 'quantize_per_tensor': 23}
statik (MinMaxObserver)        doğruluk  91.35% (FP32 91.45%), logit SQNR  38.82 dB, süre  10.7 s
                               düğümler: {'conv2d': 20, 'dequantize_per_channel': 21, 'dequantize_per_tensor': 31, 'linear': 1, 'quantize_per_tensor': 23}
dinamik (PlaceholderObserver)  doğruluk  91.35% (FP32 91.45%), logit SQNR  39.81 dB, süre  10.1 s
                               düğümler: {'choose_qparams': 23, 'conv2d': 20, 'dequantize_per_channel': 21, 'dequantize_per_tensor': 23, 'linear': 1, 'quantize_per_tensor': 23}
bizim benzetim W8A8 minmax     doğruluk  91.30%, logit SQNR  40.51 dB
bizim benzetim W8A8 mse        doğruluk  91.30%, logit SQNR  40.06 dB
bizim benzetim W8A8 kl0        doğruluk  91.30%, logit SQNR  40.80 dB

tepe GPU belleği: 3622 MiB
```

#### Çıktıyı oku

Aşağıdaki her sayı yukarıdaki çıktıdan gelir. FP32 başvuru: %91,11 (standart hata 0,28 puan). Yöntemler arasındaki 0,1-0,3 puanlık farklar gürültüdür (Hata 7); bu yüzden logit SQNR'a da bak.

- **BN katlama (3. bölüm).** 20 BN sıfıra iner; bütün modelde en büyük logit farkı 4,77×10⁻⁵ (eşik 10⁻³); torch'un `fuse_conv_bn_eval`'ından fark: *W* için 7,5×10⁻⁹, *b* için 2,4×10⁻⁷. Katlama `layer1.0.conv1`'de kanal absmax oranını 1,9'dan 3,2'ye çıkarır; `conv1`'de katlamadan sonra oran 13,1.
- **Yalnız ağırlık (4. bölüm).** W8: tensör başına %91,05 / 38,88 dB, kanal başına %91,09 / 44,74 dB. W4: tensör başına %89,10 / 13,97 dB, kanal başına %90,60 / 19,27 dB. Kanal başına ölçek 8 bitte 5,9 dB, 4 bitte 5,3 dB kazandırır; 4 bitte doğruluğa da yansır (1,5 puan).
- **Füzyon (5. bölüm).** `layer2.0.conv1` çıktısını ReLU'dan önce nicemlemek *s* = 0,07432 verir ve ReLU sonrası SQNR 33,20 dB'dir; ReLU'dan sonra *s* = 0,03825 ve 38,97 dB. Adım yaklaşık yarıya, SQNR 5,77 dB (10 log₁₀ 1,94² = 5,77) artar; Örnek 4'ün öngördüğü yön.
- **Kalibrasyon (6. bölüm).** 8 bitte yöntemlerin çoğu %91,0-91,1 verir; ham KL %87,68 ile düşer. A6'da ham KL %41,51, A4'te %10,73. Sebep: `layer3.0.conv2` girdisinin sıfır kutusu payı 0,5262, *h*₁ payı 0,00172; ham KL eşiği 2,089'a (*a*ₘₐₓ/4; 511. kutu) çeker ve değerlerin %2,3346'sını kırpar. `kl0` (*h*₀ ← *h*₁) eşiği 7,262'ye taşır (kırpılan %0,0001) ve %91,13 / %91,09 / %89,70 verir. 21 katmanda sıfır kutusu payı 0,002 (`conv1`, girdi görüntü) ile 0,557 (`layer4.1.conv1`) arasında. A4'te sıralama: `kl0` %89,70, MSE %89,45, p99,99 %89,44, min-max %88,66. Simetrik A4 min-max %83,83: ReLU sonrası simetrik ızgaranın yarısı boş (Örnek 4). Dinamik (görüntü başına min-max) W8A8: %91,07 ve 41,69 dB; en iyi statik SQNR'dan (40,68 dB, `kl0`) yüksek, ama çalışma anında her görüntüde aralık hesabı gerekir.
- **Bozuk kare (7. bölüm).** 513. kareyle girdi aralığı [6,2; 1045,2] olur. Min-max %10,71, p99,99 %13,54, p99,999 %12,68, MSE %11,62: hepsi şans düzeyi. KL ve `kl0` %76,40 (eşik 122,513): kırpma büyük hatayı sınırlar ama yetmez. Temiz kümede 8,374 olan min-max eşiği 491,010'a çıkar.
- **Küme boyutu ve temsil (8. bölüm).** A8'de 8 görüntü bile yeter (%91,07-91,13). A4'te min-max boyutla kötüleşir (8 görüntüde %89,22, 2048'de %87,95): daha çok görüntü daha büyük bir en büyük değer getirir. p99,99 ve `kl0` boyuttan etkilenmez (%89,3-89,7). Tek sınıf (uçak) ve video benzetimi kümeleri bu veride farkı gürültü düzeyinde bıraktı: `kl0` A4 rastgele %89,49, tek sınıf %89,62, ardışık video %89,38, adımlı video %89,63. Sebep: CIFAR-10'un girdi dağılımı sınıflar ve kayma arasında dar; gece-gündüz gibi gerçek sahne değişimi burada yok. Bu ölçüm "kalibrasyon kümesi önemsiz" demez; yalnız bu veride ölçülen farkın standart hata içinde kaldığını söyler.
- **Duyarlılık (9. bölüm).** Tek katman nicemliyken W8A8 doğruluğu 21 katmanın hepsinde %91,08-91,13; yani 8 bitte hassas katman yok. W4A4'te SQNR'ı en düşük katmanlar: `conv1` 16,52 dB, `fc` 26,58 dB, `layer2.0.downsample.0` 29,13 dB. Bütün model W4A4: %88,98 / 14,26 dB. En hassas katman (`conv1`) FP16'da kalınca %90,42 / 19,20 dB; *k* = 2 (`fc` da) %90,57 / 20,31 dB. Sonraki katmanlar kazancı doyurur: *k* = 7 %90,70. FP32'ye (%91,11) bu yolla da varılmaz; W4A4'ün kalan farkı yaygın ve küçük hatalardan gelir. Tek katmanın doğruluk farkı gürültü içinde olduğundan sıralama SQNR ile yapıldı.
- **PT2E (10. bölüm).** İlk 2000 test görüntüsünde (CPU) FP32 %91,45. Statik `HistogramObserver` %91,45 / 37,46 dB; statik `MinMaxObserver` %91,35 / 38,82 dB; dinamik %91,35 / 39,81 dB. Bizim benzetim aynı 2000 görüntüde %91,30 (min-max, MSE, `kl0`) ve 40,51 / 40,06 / 40,80 dB. Fark en çok 3 görüntü; gürültü. Grafikte 20 `conv2d` ve 1 `linear`; 23 `quantize_per_tensor` (21 hesap girdisi ve kalan bölüm çıkışları), 21 `dequantize_per_channel` (ağırlıklar). Dinamik kipte 23 `choose_qparams` düğümü eklenir: ölçek çalışma anında hesaplanır. Dönüştürme süresi 10-13 s. Tepe GPU belleği 3622 MiB (PT2E kısmı CPU'da).

PT2E'de ikinci bir tuzak: `torch.export` örnek girdinin yığın boyutunu (4) sabitler; 128'lik kalibrasyon ya da 500'lük değerlendirme yığını `AssertionError: Guard failed: x.size()[0] == 4` verir. Çözüm: `dynamic_shapes` ile yığın ekseni `Dim("b", min=2, max=4096)` (kodda `pt2e_calistir`).

![Aktivasyon histogramı ve eşikler; aday eşiğe göre KL ve MSE](gorsel/k2-sek-04.png)

*Şekil 4. Sol: `layer3.0.conv2` girdisinin |*x*| histogramı (log ölçek) ve eşikler. Sağ: aday eşiğe göre KL (ham ve *h*₀ ← *h*₁) ve MSE. Ham KL eğrisinin en küçük değeri küçük *T*'dedir; düzeltilmiş eğri eşiği sağa taşır.*

![Katman başına duyarlılık ve kısmi nicemleme](gorsel/k2-sek-05.png)

*Şekil 5. Sol: her katman tek başına nicemliyken logit SQNR (düşük = hassas). Sağ: W4A4 modelde en hassas *k* katmanı FP16'da bırakmanın doğruluğu.*

### Sık yapılan hatalar

**Hata 1: Kalibrasyon kümesine farklı ön işlemli veri karıştırmak.** Belirti: kalibrasyondan sonra doğruluk şans düzeyine (%10) iner; eşikler beklenenden yüzlerce kat büyüktür. Neden: tek bir kare (`/255` unutulmuş) bütün katmanlarda devasa aktivasyon üretir. Min-max ve MSE doğrudan bu değerlere uyar; yüzdelik de uyar, çünkü tek kare değerlerin %0,2'sidir ve %99,99 eşiği bu karenin içine düşer (kod 7. bölüm: `layer3.0.conv2` eşiği min-max'ta 8,374'ten 491,010'a çıkar, %99,99'da 4,923'ten 165,189'a çıkar). Düzeltme: kalibrasyon girdisini çıkarımdaki ön işleme fonksiyonunun kendisiyle üret; kalibrasyondan önce girdinin aralığını ve ortalamasını denetle; katman başına eşikleri bir önceki sürümle karşılaştır.

**Hata 2: BN'yi katlamadan nicemlemek ya da katlanmış ağırlığı tensör başına nicemlemek.** Belirti: benzetimde iyi görünen model çalışma zamanında kötüleşir; ya da W4/W8 tensör başına doğruluk beklenmedik düşer. Neden: çalışma zamanında BN katlanır ve kanal ağırlıkları `γ_c/σ_c` ile yeniden ölçeklenir; nicemlenmesi gereken ağırlık bu ağırlıktır. Katlama, kanallar arası aralık farkını büyütür (kod 3. bölüm: `layer1.0.conv1`'de kanal absmax oranı katlamadan önce 1,9, sonra 3,2; `conv1`'de katlamadan sonra 13,1). Düzeltme: önce katla, sonra katlanmış ağırlığı kanal başına nicemle (Wu ve ark. 2020, Tablo 3).

**Hata 3: KL kalibrasyonunu sıfır tepesini düşünmeden kullanmak.** Belirti: KL ile kalibre edilmiş model min-max'tan çok daha kötüdür; düşük bitte çöker (kod 6. bölüm: ham KL ile W8A8 %87,68, W8A6 %41,51 (kl0: %91,09)). Neden: ReLU çıktısının tam sıfırları ilk kutuda büyük bir tepe yapar; parça genişliği 2'ye çıkınca bu tepe dağılır ve KL sıçrar; algoritma eşiği *a*ₘₐₓ/4'ün altında tutar (Bölüm 6). Düzeltme: *h*₀ ← *h*₁ (kodda `kl0`) ya da sıfırları histogramdan çıkar. Her kalibrasyon yönteminin sonucunu min-max ile karşılaştır; Wu ve ark. (2020, §6) da birden çok yöntemi denemeyi önerir.

**Hata 4: Kalibrasyonu ardışık video karelerinden ya da tek sahneden yapmak.** Belirti: kalibrasyon kümesinde iyi, sahada kötü sonuç; eşikler sahne değişince yetersiz kalır. Neden: ardışık kareler neredeyse aynıdır; 256 kare birkaç bağımsız görüntü kadar bilgi taşır (Bölüm 11, Örnek 5). Kod 8. bölümde bu veride fark ölçülemedi: `kl0` A4 doğruluğu ardışık 256 karede %89,38, adımlı 256 karede %89,63; min-max A4 %88,67 ve %88,22. Farklar standart hatanın (0,28 puan) içinde. Sebep: CIFAR-10 girdi dağılımı dar ve benzetilen "video" yalnız kayma ve parlaklık değiştirir. Gerçek video sahne, ışık ve kamera çeşitliliği taşır; riski bu ölçüm yok saymaz, yalnız bu veride görünmediğini söyler. Düzeltme: zamanda seyrek ve eşit aralıklı kare al; her sahneyi, kamerayı, ışık koşulunu kapsa.

**Hata 5: Benzetimdeki nicemleme noktasını çalışma zamanından farklı koymak.** Belirti: benzetim doğruluğu ile motorun doğruluğu tutmaz. Neden: çalışma zamanı Conv+BN+ReLU'yu kaynaştırır ve ReLU'dan sonra nicemler; benzetim ReLU'dan önce Q/DQ koyarsa negatif yarıya düzey harcar (kod 5. bölüm: aynı katmanda adım 0,07432 yerine 0,03825, SQNR 33,20 dB yerine 38,97 dB). Düzeltme: Q/DQ'yu hedef çalışma zamanının füzyon kurallarına göre yerleştir (Nagel ve ark. 2021, §2.3.2). Yan tuzak: torchvision ResNet bloğundaki ReLU yerinde (inplace) çalışır; kanca ile yakalanan tensör `clone()` edilmezse ReLU sonrası değeri görürsün.

**Hata 6: PT2E'de paylaşılan ReLU modülü.** Belirti: `prepare_pt2e`, `X86InductorQuantizer` ile `ValueError: Input partition has more than one output node` atar. Neden: torchvision `BasicBlock` aynı `self.relu` modülünü iki kez çağırır. Nicemleyici Conv+Add+ReLU örüntüsünü kaynak modüle göre bölümlere ayırır; aynı modülden gelen iki ReLU düğümü tek bölüm olur ve bölümün iki çıkışı olur. Düzeltme: her ReLU için ayrı modül (kodda `blok_ileri`). İkinci tuzak: PyTorch 2.15'te `torch.ao.quantization.quantize_pt2e` yoktur; içe aktarma `torchao.quantization.pt2e`'den yapılır.

**Hata 7: Gürültü içindeki doğruluk farkını yorumlamak.** Belirti: "p99,999 min-max'tan 0,04 puan iyi" gibi sonuçlar çıkarılır. Neden: 10 000 görüntüde doğruluğun standart hatası yaklaşık 0,28 puandır; 8 bitte yöntemler arasındaki fark bunun altında kalır. Düzeltme: logit SQNR gibi sürekli bir ölçü kullan; düşük bitte (A4) farkları büyüt; birkaç tohumla tekrarla ve standart sapmayı yaz.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bir ReLU çıktısının değerlerinin %99,99'u [0, 2] aralığında; en büyük değer 40. Asimetrik 8 bit (*z* = 0) min-max ile nicemlenirse [0, 2] aralığındaki değerler yaklaşık kaç düzey kullanır?

a) 6

b) 13

c) 128

d) 256

**Soru 2.** Sapmasız bir evrişim kanalının ardından BN geliyor: *γ* = 3, *β* = 1, *μ* = 2, *σ* = √(var + *ε*) = 0,5. Katlanmış ağırlık ve sapma nedir?

a) *W*′ = 1,5 *W*, *b*′ = −5

b) *W*′ = 6 *W*, *b*′ = 1

c) *W*′ = 6 *W*, *b*′ = −11

d) *W*′ = 6 *W*, *b*′ = 13

**Soru 3.** KL kalibrasyonunda aday eşiğin dışında kalan histogram kütlesi *P*'nin son kutusuna eklenir. Neden?

a) Kırpma, eşiğin üstündeki her değeri eşiğe taşır; nicemleyicinin gördüğü dağılım budur

b) *P*'nin toplamını 1 yapmak için

c) KL'nin sonsuz olmasını önlemek için

d) Son kutu en çok değeri içerdiği için

**Soru 4.** Statik ve dinamik nicemleme için hangisi doğrudur?

a) Dinamik nicemleme kalibrasyon kümesi ister

b) Statik nicemlemede ölçek her girdi için yeniden hesaplanır

c) Dinamik nicemleme aktivasyonu kırpar; bu yüzden statik min-max'tan her zaman kötüdür

d) Statik nicemlemede yeniden nicemleme çarpanı önceden bilinir; Conv+ReLU+nicemleme tek çekirdekte kaynaşabilir

**Soru 5.** Bir videonun ardışık karelerinin korelasyonu *ρ* = 0,8. 90 ardışık kare kaç bağımsız kareye denktir (AR(1) varsayımı)?

a) 5

b) 10

c) 18

d) 72

### Kendin yap

1. **KL algoritmasını elle yürüt.** Histogram *h* = (10, 6, 3, 1, 0, 1, 0, 1), *w* = 1, `n_q = 2`. *i* = 3 için *P*, *Q* ve *D*₃'ü hesapla. Sonra koddaki `kl_aday` fonksiyonuyla *i* = 2, …, 8'i yürüt ve en iyi eşiği bul. **Cevap:**  *i* = 3: dış kütle 1 + 0 + 1 + 0 + 1 = 3; *P* = (10, 6, 3 + 3) = (10, 6, 6), toplam 22. *m* = ⌊3/2⌋ = 1; parça indisleri min(*j*, 1): {0} ve {1, 2} (kalan kutu son parçaya). *S* = (10; 6 + 3) = (10; 9); *Q* = (10; 4,5; 4,5), toplam 19. *p* = (0,4545; 0,2727; 0,2727), *q* = (0,5263; 0,2368; 0,2368). *D*₃ = 0,4545 ln(0,8636) + 2·0,2727 ln(1,1515) = −0,06663 + 0,07694 = 0,01031. Bütün adaylar: *D*₂ = 0,0596, *D*₃ = 0,0103, *D*₄ = 0,0382, *D*₅ = 0,0620, *D*₆ = 0,1075, *D*₇ = 0,0998, *D*₈ = 0,2220. En iyi *i*\* = 3, *T* = 3. Bu histogramın kuyruğu Örnek 3'tekinden ağır değil ama tepesi daha sivri; iki düzey için daha dar bir aralık seçildi.
2. **Aykırı değer ne zaman aykırıdır?** Örnek 1'deki 3 bitlik ızgarayı kullan. [0, 3,1] aralığında düzgün dağılmış *N* iç değer ve 14'te tek bir aykırı değer olsun. *T* = 14 ve *T* = 3,5 için toplam kare hatayı *N*'nin fonksiyonu olarak yaz (iç değerlerde *s*²/12 yaklaşımını kullan). Hangi *N*'den sonra kırpmak daha iyidir? NumPy ile *N* = 100 ve *N* = 1000 için doğrula. **Cevap:**  *T* = 14: *s* = 2, iç değer başına 4/12 = 0,333; aykırı değer tam gösterilir (14 ızgarada). Toplam *E*₁₄ ≈ 0,333*N*. *T* = 3,5: *s* = 0,5, iç değer başına 0,25/12 = 0,0208; aykırı değer (14 − 3,5)² = 110,25. `E_(3,5) ≈ 0,0208N + 110,25`. Eşitlik: *N*(0,333 − 0,0208) = 110,25 ⇒ *N* ≈ 353. *N* > 353 iç değer için kırpmak toplam MSE'yi de azaltır. Yani aykırı değerin oranı yaklaşık 1/354 = %0,28'in altına inince MSE ölçütü bile kırpmayı seçer. NumPy denetimi: `x = np.r_[rng.uniform(0, 3.1, N), 14.0]`; `nicemle_asim(x, 0, T, 3)` ile iki *T* için `((x - xh)**2).sum()`. Bu makinede üç tohumla (0, 1, 2): *N* = 100'de toplam kare hata *T* = 14 için 32-37, *T* = 3,5 için 112; *N* = 353'te 122-126 ve 117-118; *N* = 1000'de 346-373 ve 130-131. Yani *N* = 100'de min-max, *N* = 1000'de kırpma kazanır; kesişim 353'ün biraz altındadır. Fark *s*²/12 yaklaşımından gelir: *s* = 2 adımı [0, 3,1] aralığında yalnız bir buçuk adım kaplar ve hata düzgün dağılmaz.
3. **Tam bağlı katman + BatchNorm1d katlama.** *y* = *Wx* + *b*, *W* ∈ ℝ²ˣ³, ardından BatchNorm1d. `W = [[1; 0; −1], [2; 1; 0]]`, *b* = (0; 1), *γ* = (1; 0,5), *β* = (0; 2), *μ* = (1; 0), var + *ε* = (4; 1). Katlanmış *W*′ ve *b*′'yi bul; *x* = (1, 1, 1) ile iki yoldan aynı çıktıyı aldığını göster. Sonra koddaki `bn_katla`'yı `nn.Linear` ve `nn.BatchNorm1d` için uyarla (ipucu: `view(-1, 1, 1, 1)` yerine `view(-1, 1)`). **Cevap:**  *σ* = (2; 1); çarpan *γ*/*σ* = (0,5; 0,5). `W' = [[0,5; 0; −0,5], [1; 0,5; 0]]`. *b*′₁ = 0 + 1·(0 − 1)/2 = −0,5; *b*′₂ = 2 + 0,5·(1 − 0)/1 = 2,5. Denetim: *Wx* + *b* = (0; 3 + 1) = (0; 4); BN: 1·(0 − 1)/2 + 0 = −0,5 ve 0,5·(4 − 0)/1 + 2 = 4. Katlanmış: *W*′*x* + *b*′ = (0 − 0,5; 1,5 + 2,5) = (−0,5; 4). Aynı. Bu, Wu ve ark. (2020) Ek C denklem (16)'nın sayısal örneğidir. Kodda çarpanı `k.view(-1, 1)` ile satırlara uygula; sapma formülü değişmez.

**Medium yazısı fikri.** Başlık: "Bir kare bütün INT8 modeli bozdu: kalibrasyonun görünmeyen tuzakları." Üç şekil: (1) Şekil 2 gibi aykırı değerle seyrekleşen ızgara; (2) kod 7. bölümdeki tek bozuk karenin min-max, yüzdelik ve MSE doğruluğunu %10'a indirdiği tablo; (3) 0007\_histogram\_esikler.png'deki sıfır tepeli KL eğrisi ve düzeltmesi.

## Konu 3: Nicemlemeye duyarlı eğitim ve düz-geçiş tahmincisi

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 0006).** Afin nicemlemede *q* ve *x̂* nasıl hesaplanır? Yuvarlama hatası hangi aralıktadır?

**Soru 2 (Ders 0007).** BatchNorm katlama formülü nedir? Hangi istatistikler kullanılır?

**Soru 3 (Ders 0007).** Ağırlıkta tensör başına nicemleme neden kanal başına nicemlemeden kötüdür?

### Neden gerekli

Eğitim sonrası nicemleme (post-training quantization, PTQ; Ders 0007) hızlıdır: etiket istemez, eğitim istemez. Çoğu 8 bitlik CNN'de doğruluğu korur. Ama üç durumda çöker:

- **Küçük model.** Jacob ve diğ. (2017) §3 bunu açıkça yazar: kayan noktada eğitip sonra nicemlemek büyük modellerde yeterli, küçük modellerde ciddi doğruluk kaybı verir. İki neden sayar: aynı katmanın çıktı kanalları arasında 100 kattan büyük aralık farkı ve bütün ağırlıkların çözünürlüğünü düşüren aykırı değerler.
- **Düşük bit.** 4 bit simetrik ağırlıkta yalnız 15 seviye vardır (−7'den 7'ye). Yuvarlama hatası 8 bite göre 16 kat büyür (*s* yaklaşık 16 kat). Nagel ve diğ. (2021) §4: PTQ teknikleri 4 bit ve altında yetmeyebilir; o zaman QAT gerekir.
- **Derinlik ayrık evrişim (depthwise separable convolution).** MobileNet ailesi bu yapıyı kullanır. Krishnamoorthi (2018) §3.1: katman başına nicemlemede MobileNet doğruluğu çöker; neden BN'dir: katlamadan sonra çekirdekler arasında dinamik aralık çok değişir. Derinlik evrişiminde her kanalın yalnız 9 ağırlığı vardır; tek bir kanalın aralığı bütün katmanın ölçeğini belirleyebilir. Wu ve diğ. (2020) §2 de, Krishnamoorthi'ye atıfla, MobileNet gibi ağların kanal başına nicemlemeyle bile INT8 PTQ ile taban doğruluğa ulaşmadığını ve QAT gerektirdiğini yazar.

Çare: nicemleme hatasını eğitimin ileri geçişine koy ve ağın ona uyum sağlamasına izin ver. Buna nicemlemeye duyarlı eğitim (quantization-aware training, QAT) denir. Tek bir engel var: yuvarlamanın türevi hemen her yerde sıfırdır. Geri yayılım (backpropagation) bu düğümden geçemez. Bu dersin merkezi, bu engeli aşan hiledir: düz-geçiş tahmincisi (straight-through estimator, STE).

Aşama sınırı: LLM'lere özgü ağırlık nicemleme yöntemleri (GPTQ, AWQ, NF4, QLoRA) Aşama 7, Ders 0015 ve 0020'dedir. FP8 ve INT8 donanım biçimleri Ders 0009'dadır. Bu ders CNN'de QAT'ı işler.

### Sezgi

Sahte nicemleme (fake quantization) düğümü bir merdivendir. İleri geçişte girdiyi en yakın ızgara noktasına iter. Merdivenin basamakları düzdür; eğimi sıfırdır. Basamak kenarlarında ise sıçrar; orada türev tanımsızdır. Gradyan iniş bu fonksiyonla hiçbir şey öğrenemez: ya sıfır ya sonsuz.

STE'nin fikri basittir: ileri geçişte merdiveni kullan, geri geçişte merdiveni görmezden gel. Geri geçişte düğümü özdeşlik (identity) say; yalnız kırpma aralığının dışında gradyanı kes. Ağ, nicemlenmiş değerlerle hesaplanan kaybı görür. Gradyan ise kayan noktalı bir "gölge" ağırlığa akar. Gölge ağırlık küçük adımlarla değişir. Bir basamak kenarını geçtiğinde nicemlenmiş değer bir seviye atlar.

![Sahte nicemleme merdiveni ve STE türevi](gorsel/k3-sek-01.png)

*Şekil 1. Solda sahte nicemlemenin ileri geçişi: merdiven, kenarlarda kırpma. Sağda türev. Gerçek türev basamaklarda 0 (turuncu düz çizgi), basamak kenarlarında tanımsızdır (kesikli dikey çizgiler). STE (yeşil) bunun yerine kırpılmayan bölgede 1, kırpılan bölgede 0 kullanır; bu, kırpma fonksiyonu clamp(*x*)'in türevidir.*

İkinci sezgi BatchNorm ile ilgilidir. Çıkarımda BN ağırlığa katlanır ve nicemlenen şey *katlanmış* ağırlıktır (Ders 0007). Eğitimde BN'yi ayrı bırakıp yalnız *W*'yi nicemlersen, ağ yanlış gürültüye uyum sağlar. Bu yüzden QAT, katlamayı eğitim grafiğinin içinde benzetir. Sorun şu: eğitimde BN batch istatistiği kullanır, çıkarımda uzun dönem istatistiği. Krishnamoorthi'nin çözümü: ağırlığı her zaman uzun dönem *σ* ile ölçekle, farkı çıktıda bir düzeltme çarpanıyla geri al ve eğitimin sonunda istatistikleri dondur (Şekil 2).

![QAT'ta evrişim ve BatchNorm katlama grafiği](gorsel/k3-sek-02.png)

*Şekil 2. QAT'ta evrişim + BN. Ağırlık uzun dönem *σ* ile katlanır ve nicemlenir; böylece batch'ten batch'e nicem ağırlık titremez. Dondurmadan önce çıktı batch istatistikleriyle normalleştirilir (düzeltme); dondurduktan sonra grafik birebir çıkarım grafiğidir. Turuncu kesikli ok geri geçişi gösterir: STE sayesinde gradyan Q/DQ düğümünü atlayarak gölge ağırlığa ulaşır.*

### Matematik: adım adım

#### 1. Sahte nicemleme düğümü: nicemle-geri nicemle (Q/DQ)

Gösterim Ders 0006 ile aynıdır. *s* > 0 ölçek, *z* tamsayı sıfır noktası, [*q*ₘᵢₙ, *q*ₘₐₓ] tamsayı aralığıdır. Sahte nicemleme, nicemle (Q) ve geri nicemle (DQ) işlemlerinin art arda uygulanmasıdır:

![Formül: \hat x = \mathrm{DQ}(\mathrm{Q}(x)) = s\left[\mathrm{clamp}\!\left(\left\lfloor \tfrac{x}{s} \right\rceil + z;\; q_{min},\, q_{max}\right) - z\right]](gorsel/k3-form-01.png)

Burada ⌊·⌉ en yakın tamsayıya yuvarlamadır. Bu, Nagel ve diğ. (2021) Denklem (7)'dir. Girdi ve çıktı kayan noktalıdır; yalnız değer kümesi ızgaraya sıkışır. Wu ve diğ. (2020) Denklem (12) aynı işlemi *x̂* = dequantize(quantize(*x*)) diye yazar. Jacob ve diğ. (2017) Denklem (12) aynı düğümü aralık [*a*; *b*] ve seviye sayısı *n* ile yazar:

![Formül: s(a,b,n) = \frac{b-a}{n-1}, \qquad q(r; a,b,n) = \left\lfloor \frac{\mathrm{clamp}(r; a, b) - a}{s(a,b,n)} \right\rceil s(a,b,n) + a](gorsel/k3-form-02.png)

İki biçim aynıdır. Kanıt: *a* = −*sz* seç (gerçel sıfır ızgarada; Jacob §3.1 aralığı bu yüzden "iter"). O zaman (*r* − *a*)/*s* = *r*/*s* + *z* olur. Kırpmayı içeride ya da dışarıda yapmak, sınırlar ızgara noktası olduğu için sonucu değiştirmez. Çıktı *s* (⌊*r*/*s*⌉ + *z*) − *sz* = *s*⌊*r*/*s*⌉, kırpılmışsa sınır değeridir. Bu, yukarıdaki formülün ta kendisidir.

**Düğüm nereye konur?** Jacob ve diğ. §3: (1) ağırlıklar evrişimden önce nicemlenir; BN varsa önce katlanır; (2) aktivasyonlar çıkarımda nicemlenecekleri yerde nicemlenir: aktivasyon fonksiyonundan sonra, artık bağlantının toplamından sonra. Sapma nicemlenmez; çıkarımda INT32 tutulur (Ders 0006). Krishnamoorthi §3.2.1 bir kural ekler: çıkarımda kaynaşacak işlemlerin arasına düğüm koyma. Örneğin toplama + ReLU kaynaşıyorsa düğüm ReLU'dan sonra gelir, aralarına girmez.

> **Sonuç: Q/DQ.** *x̂* = *s*[clamp(⌊*x*/*s*⌉ + *z*; *q*ₘᵢₙ, *q*ₘₐₓ) − *z*]. İleri geçiş çıkarımdaki yuvarlama ve kırpmayı kayan noktada birebir benzetir.

#### 2. Yuvarlamanın türevi hemen her yerde sıfırdır

*R*(*u*) = ⌊*u*⌉ olsun. Sav: *R*, ℝ ∖ {*k* + 1/2: *k* ∈ ℤ} üzerinde türevlidir ve türevi 0'dır; *u* = *k* + 1/2 noktalarında süreksizdir, türev yoktur.

![Türetme kartı: 2. Yuvarlamanın türevi hemen her yerde sıfırdır](gorsel/k3-tur-01.png)

*Türetme kartı: Yuvarlamanın türevi hemen her yerde sıfırdır (adımlar numaralı).*

Sonuç: kayıp *L*(*x̂*) olsun. ∂*L*/∂*x* = *L*′(*x̂*)·0 = 0. Gradyan iniş gölge ağırlığı hiç değiştirmez. Sayısal türev de bunu görür: kodun 3. bölümünde merkezi fark (*ε* = 10⁻⁶) basamak içinde tam 0 verir; basamak sınırında (*x*/*s* = 2,5) ise *s*/(2*ε*) = 50 000 verir. Nagel ve diğ. §4.1 bunu şöyle özetler: yuvarlamanın gradyanı her yerde ya sıfır ya tanımsızdır; gradyan tabanlı eğitim imkânsız olur.

> **Sonuç: türev.** ∂⌊*u*⌉/∂*u* = 0 h.h.y.; *u* = *k* + 1/2'de tanımsız. Sahte nicemleme düğümü gerçek gradyanı tamamen keser.

#### 3. Düz-geçiş tahmincisi (STE)

**Kaynak.** Bengio, Léonard ve Courville (2013) §4, Hinton'un (2012) ders notundaki bir fikre ad verir: eşik fonksiyonundan geri yayılımı, sanki özdeşlik fonksiyonuymuş gibi yap. Bengio ve diğ. açıkça şunu yazar: bu tahmin yanlıdır (biased); tek katmanda gradyanın işareti doğrudur, ama daha çok katmanda bu garanti kalkar.

**Tanım.** Nagel ve diğ. Denklem (36): ∂⌊*y*⌉/∂*y* ≈ 1. Bunu Denklem (7)'ye zincir kuralıyla uygula (*z* sabit, *z* = 0 alınabilir; sonuç aynıdır):

![Türetme kartı: 3. Düz-geçiş tahmincisi (STE)](gorsel/k3-tur-02.png)

*Türetme kartı: Düz-geçiş tahmincisi (STE) (adımlar numaralı).*

**Vekil fonksiyon yorumu.** Krishnamoorthi Denklem (14), türev hesabı için nicemleyiciyi *x*ₒᵤₜ = clamp(*x*ₘᵢₙ, *x*ₘₐₓ, *x*) diye modeller. Bu fonksiyonun gerçek türevi aralıkta 1, dışında 0'dır: STE'nin verdiği değerle aynı. Yani STE, "ileri geçişte merdiven, geri geçişte kırpma rampası" demektir. Kodun 3. bölümü bunu gösterir: STE türevi ile `clamp`'in otomatik türevi birebir aynıdır (`True`).

**Maske sınırında bir ayrıntı.** Krishnamoorthi (15) ve Nagel (37) maskeyi gerçel aralıkla yazar: *s*(*q*ₘᵢₙ − *z*) ≤ *x* ≤ *s*(*q*ₘₐₓ − *z*). PyTorch'un `fake_quantize_per_tensor_affine`'ı ise yuvarlanmış tamsayıyla yazar: ⌊*x*/*s*⌉ + *z* ∈ [*q*ₘᵢₙ, *q*ₘₐₓ]. Fark yarım basamak genişliğinde bir banttadır: *x*/*s* = 7,4 ve *q*ₘₐₓ = 7 için tamsayı maskesi 1 (değer 7'ye yuvarlanır, kırpılmaz), gerçel maske 0'dır. Bu derste PyTorch'un tanımını kullanıyoruz; kod onunla birebir aynı sonucu verir (kodun 2. bölümü).

**Gölge ağırlık.** Krishnamoorthi §3.2, Denklem (16)-(17): ağırlıklar kayan noktada tutulur ve SGD ile güncellenir:

![Formül: w_{float} \leftarrow w_{float} - \eta\,\frac{\partial L}{\partial w_{out}}\,\mathbb{1}_{w_{out}\in(w_{min}, w_{max})}, \qquad w_{out} = \mathrm{SimQuant}(w_{float})](gorsel/k3-form-03.png)

Neden kayan nokta? Tek adımın güncellemesi çoğu zaman bir basamaktan (*s*) çok küçüktür. Ağırlık doğrudan ızgarada tutulsaydı her güncelleme yuvarlanıp sıfırlanırdı (underflow). Gölge ağırlık küçük adımları biriktirir. Jacob ve diğ. §3 de aynı şeyi söyler: ağırlıklar ve sapmalar kayan noktada saklanır ki küçük miktarlarla itilebilsin.

> **Sonuç: STE.** İleri: *x̂* = Q/DQ(*x*). Geri: ∂*L*/∂*x* = (∂*L*/∂*x̂*)·𝟙[kırpılmadı]. Gradyan, kırpma vekilinin gerçek gradyanıdır ve kayan noktalı gölge ağırlığa uygulanır.

#### 4. STE gradyanı neden yanlıdır

"Yanlı" kelimesi iki anlamda doğrudur.

**(a) Gerçek gradyana göre.** Bölüm 2'ye göre gerçek gradyan h.h.y. 0'dır. STE ise genelde 0 olmayan bir sayı verir. Tahmin, tahmin ettiği şeye eşit değildir. Ama 0'ı tahmin etmenin bir yararı da yoktur; asıl soru, STE'nin "işe yarar" bir hedefe göre ne kadar saptığıdır.

**(b) Yumuşatılmış kayba göre.** İşe yarar bir hedef kuralım. Tek bir skaler *x* ve türevlenebilir kayıp *g*(*x̂*) olsun; kırpma olmasın, *z* = 0. Yumuşatılmış kayıp: girdiye bir basamak genişliğinde düzgün gürültü ekle ve ortalamasını al.

![Formül: F(x) = \mathbb{E}_{u\sim U(-s/2,\, s/2)}\big[g(Q(x+u))\big] = \frac1s\int_{x-s/2}^{x+s/2} g(Q(v))\,dv, \qquad Q(v) = s\lfloor v/s\rceil](gorsel/k3-form-04.png)

*F* süreklidir ve türevlenebilir; gerçek bir eğim taşır. Türevini alalım.

![Türetme kartı: 4. STE gradyanı neden yanlıdır](gorsel/k3-tur-03.png)

*Türetme kartı: STE gradyanı neden yanlıdır (adımlar numaralı).*

**Yorum.** (1) Yanlılık *s* ile orantılıdır: 8 bitte küçük, 4 bitte 16 kat büyük. Düşük bitte STE daha kaba bir pusuladır. (2) İşaret, *x*'in basamağın hangi yarısında olduğuna bağlıdır. STE bunu hiç görmez: aynı basamaktaki bütün *x*'lere aynı gradyanı verir. (3) *g* ikinci dereceden ise (*g*′′ = 2) *O*(*s*²) terimi yoktur ve fark tam ±*s*'dir. Kodun 4. bölümü bunu *s* = 0,25 için altı noktada ölçer: fark her noktada ±0,2500; tahminden en büyük sapma 10⁻¹³ düzeyindedir. (4) Çok katmanlı ağda hata bileşir; Bengio ve diğ. §4'ün dediği gibi işaret bile garanti değildir. QAT yine de çalışır, çünkü bir epoch boyunca *δ* değerleri basamak içinde dağılır ve ± terimler kısmen birbirini götürür; ama bu bir garanti değil, gözlemdir.

> **Sonuç: yanlılık.** STE gradyanı *g*′(*Q*(*x*)), yumuşatılmış kaybın gradyanından sign(*δ*) (*s*/2) *g*′′ kadar sapar. Sapma basamak genişliği *s* ile büyür.

#### 5. Öğrenilebilir ölçek: LSQ'da ∂*x̂*/∂*s*

Erken QAT'ta ölçek her adımda min-max ile yeniden hesaplanırdı (Nagel §4.1, Krishnamoorthi'ye atıfla). Sonraki çalışmalar (LSQ: Esser ve diğ., 2020; Nagel'deki atıf) ölçeği de gradyanla öğrenir. Gerekli tek şey ∂*x̂*/∂*s*'dir. *z* = 0 (simetrik) alalım; *z* sabitse sonuç *q* − *z* ile aynen geçerlidir.

![Türetme kartı: 5. Öğrenilebilir ölçek: LSQ'da ∂x̂/∂s](gorsel/k3-tur-04.png)

*Türetme kartı: Öğrenilebilir ölçek: LSQ'da ∂x̂/∂s (adımlar numaralı).*

**Gerçek türevle karşılaştır.** Kırpılmayan bölgede ⌊*x*/*s*⌉, *s*'nin küçük değişiminde sabittir (sınırda değilse). Gerçek türev h.h.y. ∂(*s* *q*)/∂*s* = *q*'dur. LSQ ondan *x*/*s*'yi çıkarır: kalan *q* − *x*/*s* ∈ [−1/2, 1/2], yani eksi işaretli ve *s*'ye bölünmüş yuvarlama hatasıdır. Kodun 3. bölümü *x* = 0,37, *s* = 0,1 için sayısal türevi 4,0 (= *q*), LSQ türevini 0,3 (= *q* − *x*/*s*) bulur; `gradcheck` ölçekte de başarısız olur. Bu bir hata değildir: LSQ bilerek STE'yi kullanır, çünkü gerçek türev *q* bir elemanın basamak içindeki konumunu hiç görmez.

**Ne yapar?** Kırpılmayan bir elemanın katkısı yuvarlama hatasına duyarlıdır: *x* basamağın üst yarısındaysa (*q* < *x*/*s*) terim negatiftir. Kırpılan elemanın katkısı büyüktür (|*q*ₘₐₓ| = 7). Böylece ölçek, yuvarlama hatası ile kırpma hatası arasında gradyanla bir denge arar; bu, Ders 0007'deki MSE aralık seçiminin eğitim içi karşılığıdır.

**Sıfır noktası.** Nagel Denklem (39)-(40): *z* gerçel bir parametreye dönüştürülür ve kullanılırken yuvarlanır; STE bir kez daha uygulanır. Gradyan kırpılmayan bölgede 0, kırpılan bölgede −*s*'dir. Bu derste aktivasyon *z*'si gözlemciden gelir ve öğrenilmez.

**Öğrenme oranı.** Nagel §4.4: SGD tipi eniyileyicide (optimizer) nicemleme parametrelerinin öğrenme oranı ağın geri kalanından küçük olmalıdır; Adam gibi uyarlanabilir eniyileyicide bu ayar gerekmez. Neden: ∂*L*/∂*s*, ölçeği paylaşan *N* elemanın toplamıdır; büyüklüğü kabaca √*N* ile büyür. Bu derste ölçeğin öğrenme oranı 1/√(*N* *q*ₘₐₓ) ile çarpıldı. Bu çarpan LSQ makalesinin gradyan ölçeğidir; makalenin kendisi bu dersin kaynak listesinde yoktur, Nagel yalnız atıf yapar. Bu yüzden bunu bir sezgisel seçim olarak oku.

> **Sonuç: LSQ.** ∂*x̂*/∂*s* ≈ *q* − (*x*/*s*) 𝟙[kırpılmadı]. Gerçek türev *q*'dur; fark STE'den gelir. Ölçeğin öğrenme oranını SGD'de küçült.

#### 6. Eğitimde BatchNorm katlama, düzeltme ve dondurma

**Jacob ve diğ. §3.2.** Çıkarım grafiğinde BN ağırlığa katlanır. Nicemleme etkisini doğru benzetmek için ağırlık, BN ile ölçeklendikten *sonra* nicemlenmelidir. Denklem (14):

![Formül: w_{fold} = \frac{\gamma\, w}{\sqrt{\mathrm{EMA}(\sigma_B^2) + \varepsilon}}](gorsel/k3-form-05.png)

Burada EMA, batch varyansının üstel hareketli ortalamasıdır. Bu dersin gösterimiyle `σ = √(EMA(σ_B^2) + ε)` ve *k* = *γ*/*σ* (kanal başına).

**Sorun.** Eğitimde BN, batch istatistikleriyle normalleştirir (Krishnamoorthi Denklem (18)): `x_bn = γ (x − μ_B)/σ_B + β`. Çıkarımda uzun dönem istatistikleriyle (Denklem (19)). Ağırlığı `γ/σ_B` ile katlarsan nicem ağırlık her batch'te değişir ve titrer; Krishnamoorthi §3.2.2 bunun doğruluğu bozduğunu gösterir (Şekil 14-15'teki yeşil eğri).

**Çözüm, 1. evre: düzeltme.** Krishnamoorthi Denklem (22)-(27). `c = σ_B/σ` olsun.

![Türetme kartı: 6. Eğitimde BatchNorm katlama, düzeltme ve dondurma](gorsel/k3-tur-05.png)

*Türetme kartı: Eğitimde BatchNorm katlama, düzeltme ve dondurma (adımlar numaralı).*

Yani eğitimin ilk evresinde ağ normal BN gibi davranır; tek fark, nicemleme gürültüsünün doğru (katlanmış) ağırlığa eklenmesidir.

**Çözüm, 2. evre: dondurma.** Krishnamoorthi Denklem (28)-(31). Yeterli eğitimden sonra batch istatistiklerinden uzun dönem ortalamalarına geçilir ve uzun dönem ortalamaları dondurulur. Artık `y_(corrected) = y` ve toplam sapma `β − γμ_B/σ_B + γ(μ_B/σ_B − μ/σ) = β − γμ/σ`. Çıktı:

![Formül: \mathrm{conv}(Q(\gamma W/\sigma), x) + \beta - \gamma\mu/\sigma](gorsel/k3-form-06.png)

Bu, Ders 0007'deki çıkarım grafiğiyle aynıdır: katlanmış nicem ağırlık ve katlanmış sapma. Eğitimin son epoch'ları artık dağıtılacak modelin kendisini eğitir. Krishnamoorthi'nin deneylerinde dondurma 200 000 (MobileNet v1) ve 300 000 (MobileNet v2) adımda yapılmıştır; donduktan sonra doğruluk artar ve titreme kalkar (Şekil 14-15).

**Bu dersteki uygulama.** Krishnamoorthi'nin grafiği batch istatistiklerini nicemsiz evrişimden alır; bunun için ikinci bir evrişim gerekir (Nagel §4.2 buna "çift ileri geçiş" der). PyTorch'un QAT grafiği (aşağıda PT2E grafiğinde görülür) ve bu dersin kodu tek ileri geçiş kullanır: *y*/*k*'nın batch istatistiklerini alır; *y* nicem ağırlıkla hesaplanmıştır. Nicemleme yoksa ikisi aynıdır; kodun 6. bölümü bunu 10⁻⁶ düzeyinde doğrular. Nicemleme varsa `μ_B, σ_B` nicemleme gürültüsünü de içerir.

**Basit alternatifler.** Nagel §4.2: önceden eğitilmiş, yakınsamış bir modelden başlanıyorsa BN'yi statik katlamak (BN'yi ağdan tamamen kaldırmak) da çok etkilidir; Tablo 7'de çift ileri geçiş kadar ya da daha iyi sonuç verir. Kanal başına ağırlık nicemlemede BN ölçeği kanal ölçeğine emilebilir (Denklem (41)): `s̃_(w,k) = γ_k s_(w,k)/√(σ_k^2 + ε)`; o zaman BN eğitimde olduğu gibi bırakılır ve sonra katlanır.

> **Sonuç: BN.** Ağırlığı hep *γ*/*σ* (uzun dönem) ile katla ve nicemle. Dondurmadan önce çıktıyı `σ/σ_B` ile düzelt ve batch istatistiğiyle sapma ekle (eğitim BN'si). Dondurduktan sonra *y* + *β* − *γμ*/*σ* (çıkarım grafiği).

#### 7. QAT tarifi: ilklendirme, öğrenme oranı, epoch, dondurma

- **Önceden eğitilmiş modelden başla.** Krishnamoorthi §4, madde 2: kayan noktalı bir denetim noktasından ince ayar, sıfırdan nicem eğitimden daha iyi doğruluk verir (Şekil 13). Jacob ve diğ. Algoritma 1 ve Nagel §4.3 aynı uygulamayı izler.
- **PTQ ile ilklendir.** Nagel §4.3, Tablo 8: 4 bit ağırlıkta PTQ doğruluğu min-max ile %0,12, MSE ile %18,58'dir (ResNet-18); 20 epoch QAT'tan sonra ikisi %69,61 ve %69,76'ya çıkar. Daha iyi ilklendirme ilk epoch'larda belirgin avantaj verir; fark eğitim uzadıkça kapanır. Tablo 9: PTQ'su çok kötü olan modelde (MobileNetV2) gelişmiş PTQ (CLE) olmadan QAT hiç eğitilemez. Wu ve diğ. §6: en iyi kalibre edilmiş modelden başla.
- **Öğrenme oranı ve epoch.** Wu ve diğ. §6: QAT'ı özgün eğitim çizelgesinin yaklaşık %10'u kadar sürdür; azalan (annealing) bir çizelgeyle, özgün başlangıç öğrenme oranının %1'inden başla. Krishnamoorthi §3.2.3: SGD ile 10⁻⁵ adım boyu. Gerekçe: model zaten iyi bir minimumdadır; QAT yalnız nicemleme gürültüsüne uyum için küçük düzeltmeler yapar. Büyük öğrenme oranı modeli minimumdan atar. Bu dersin kodu 20 epoch FP32'nin ardından 4 epoch QAT (%20) çalıştırır ve başlangıç öğrenme oranını %0,1, %1 ve %10 olarak dener.
- **Gözlemcileri dondur.** Gözlemci (observer), aktivasyon aralığını izleyen birimdir. Jacob ve diğ. §3.1: aktivasyon aralıkları eğitim boyunca EMA ile toplanır; EMA katsayısı 1'e yakındır. Aralık hızla değişirken EMA geride kalır; bu yüzden eğitimin başında aktivasyon nicemlemesi bir süre kapalı tutulabilir. Eğitimin sonunda ise aralıklar dondurulur: son epoch'larda ağ, çıkarımda kullanılacak sabit ölçeklere uyum sağlar. PyTorch tarifleri de dondurmayı son epoch'lara koyar. Bu dersin çizelgesi: 4 epoch; 2. epoch sonunda BN dondurulur, 3. epoch sonunda gözlemciler dondurulur; 4. epoch tamamen çıkarım grafiğiyle geçer (Şekil 3).
- **Ağırlık EMA'sına dikkat.** Krishnamoorthi §4, madde 4: kayan noktalı eğitimde ağırlıkların hareketli ortalaması doğruluğu artırır. QAT'ta ise gölge ağırlıklar nicemleme karar sınırlarına yakınsar; anlık ağırlıkla ortalaması arasındaki küçük fark nicem ağırlığı bir seviye değiştirebilir ve doğruluğu düşürebilir.
- **Rastgele (stokastik) nicemleme kullanma.** Krishnamoorthi §4, madde 1: eğitimde rastgele yuvarlama, çıkarımda belirlenimci yuvarlamayla uyuşmaz; belirlenimci nicemlemeden kötü sonuç verir.

![QAT çizelgesi: PTQ ilklendirme, BN dondurma, gözlemci dondurma](gorsel/k3-sek-03.png)

*Şekil 3. Bu dersteki QAT çizelgesi. PTQ kalibrasyonu ölçekleri ilklendirir. Öğrenme oranı kosinüsle sıfıra iner. 2. epoch sonunda BN istatistikleri, 3. epoch sonunda gözlemciler dondurulur. Son epoch'ta eğitim grafiği çıkarım grafiğiyle aynıdır.*

#### 8. PTQ ile QAT doğruluk farkının raporlanması

Bir "QAT +3 puan" cümlesi tek başına bir şey söylemez. Raporda şunlar bulunur:

1. **Aynı taban.** FP32, PTQ ve QAT aynı test kümesinde ve aynı ön işlemeyle ölçülür. FP32 farkı da yazılır.
2. **Yapılandırma.** Ağırlık ve aktivasyon biti (W4A8 gibi), tensör ya da kanal başına, simetrik ya da asimetrik, hangi katmanların nicemlendiği (ilk ve son katman dahil mi), PTQ'nun aralık yöntemi ve kalibrasyon boyutu.
3. **QAT bütçesi.** Epoch sayısı, öğrenme oranı ve çizelgesi, dondurma zamanları. QAT ek eğitimdir; PTQ'ya göre kazancın bir kısmı salt ince ayardan gelebilir. Wu ve diğ. §5.2 tam bu noktayı vurgular: FP32 ince ayarı bile doğruluğu değiştirir ve bazı farklar çalıştırmadan çalıştırmaya oynamanın içindedir.
4. **Belirsizlik.** *n* test örneğinde doğruluk *p* ise binom standart hatası SH = √(*p*(1 − *p*)/*n*)'dir. *n* = 10 000, *p* = 0,85 için √(0,85·0,15/10⁴) = 0,0036, yani 0,36 puan. İki doğruluğun farkının standart hatası, bağımsızlık varsayımıyla √(SH₁² + SH₂²)'dir. Aynı test kümesinde iki model ilişkilidir; bu formül ihtiyatlıdır (gerçek belirsizlik genelde daha küçüktür). Tohum değişkenliği bundan ayrıdır; güvenilir bir rapor birkaç tohumun ortalamasını ve yayılımını da verir (Nagel'in tabloları 3 çalıştırmanın ortalamasıdır).

#### 9. PyTorch PT2E QAT akışı

PT2E (PyTorch 2 Export) nicemlemesi modeli önce `torch.export` ile aten işlemlerinden oluşan bir grafiğe çevirir. Sonra bir *nicemleyici* (Quantizer) nesnesi, grafiğin hangi düğümlerinin nasıl nicemleneceğini işaretler. QAT akışı dört adımdır:

```
ex = torch.export.export(model, (ornek_girdi,)).module()     # 1. aten grafiği
p = prepare_qat_pt2e(ex, nicemleyici)                         # 2. sahte nicemleme düğümleri + BN katlama deseni
move_exported_model_to_train(p); egit(p)                      # 3. QAT (BN ve gözlemci dondurma burada)
move_exported_model_to_eval(p); q = convert_pt2e(p)           # 4. Q/DQ işlemli çıkarım grafiği
```

**Paket yeri (bu makinede denendi).** PyTorch 2.15'te `torch.ao.quantization.quantize_pt2e` modülü yoktur (`ModuleNotFoundError`). PT2E nicemleme torchao paketine taşınmıştır: `torchao.quantization.pt2e.quantize_pt2e` içinde `prepare_qat_pt2e` ve `convert_pt2e`. torchao 0.18.0 bu ortama `pip install torchao==0.18.0 --no-deps` ile kuruldu. torchao'da gelen nicemleyiciler X86, ARM ve XPU Inductor nicemleyicileridir; eski `XNNPACKQuantizer` burada yoktur. Kod, X86 nicemleyicisinin QAT yapılandırmasını (`get_default_x86_inductor_quantization_config(is_qat=True)`: 8 bit asimetrik aktivasyon, kanal başına simetrik ağırlık) alır ve yalnız ağırlık özelliğini (QuantizationSpec) 4 bitlik [−7, 7] ile değiştirir.

**Hazırlanan grafikte BN.** `prepare_qat_pt2e`, conv + BN desenini bulur ve Bölüm 6'daki tek ileri geçişli düzeltmeyi kurar. Duman testinde basılan grafikten bir blok (düğüm adları kısaltıldı):

```
sqrt   = sqrt(running_var + 1e-05)
div    = bn.weight / sqrt                         # k = gamma / sigma
mul    = conv.weight * div.reshape(-1, 1, 1, 1)   # w_fold
fq_w   = activation_post_process_1(mul)           # 4 bit sahte nicemleme
conv2d = conv2d(fq_x, fq_w, None, ...)            # y
div_1  = conv2d / div.reshape(1, -1, 1, 1)        # y / k
bn     = batch_norm(div_1, gamma, beta, running_mean, running_var, True, 0.1, 1e-05)
```

Bu, Bölüm 6'daki formülün aten grafiğidir. `batch_norm`'un altıncı argümanı (`True`) eğitim bayrağıdır. BN'yi dondurmak için bu argüman `False` yapılır ve grafik yeniden derlenir (`recompile`); o zaman BN uzun dönem istatistiğini kullanır ve onları güncellemez. Gözlemciler `p.apply(disable_observer)` ile dondurulur. Dikkat: `move_exported_model_to_train` BN düğümlerini yeniden eğitim kipine alır; kod her epoch başında dondurmayı yeniden uygular.

### Elle örnek

#### Örnek 1: tek ağırlık için ileri ve STE geri geçişi

4 bit simetrik nicemleme: *q*ₘᵢₙ = −7, *q*ₘₐₓ = 7, *z* = 0, *s* = 0,1. Tek ağırlıklı model *y* = *ŵ* *x*, girdi *x* = 2, hedef *t* = 1, kayıp *L* = (1/2)(*y* − *t*)².

**Durum A: *w* = 0,37.**

![Türetme kartı: Örnek 1: tek ağırlık için ileri ve STE geri geçişi](gorsel/k3-tur-06.png)

*Türetme kartı: Örnek 1: tek ağırlık için ileri ve STE geri geçişi (adımlar numaralı).*

**Durum B: *w* = 0,93 (kırpma).**

![Türetme kartı: Örnek 1: tek ağırlık için ileri ve STE geri geçişi](gorsel/k3-tur-07.png)

*Türetme kartı: Örnek 1: tek ağırlık için ileri ve STE geri geçişi (adımlar numaralı).*

Kodun 1. bölümü bu sayıları float64 ile verir: *ŵ* = 0,4000, *L* = 0,0200, ∂*L*/∂*w* = −0,4000, ∂*L*/∂*s* = −0,1200, güncel *w* = 0,4100; ve B için ∂*L*/∂*w* = 0,0000, ∂*L*/∂*s* = 5,6000.

#### Örnek 2: STE yanlılığı, tek nokta

*g*(*v*) = (*v* − 0,3)², *s* = 0,25, *x* = 0,55.

![Türetme kartı: Örnek 2: STE yanlılığı, tek nokta](gorsel/k3-tur-08.png)

*Türetme kartı: Örnek 2: STE yanlılığı, tek nokta (adımlar numaralı).*

Aynı basamaktaki iki nokta için STE aynı gradyanı (0,4) verir; yumuşatılmış kaybın gradyanı ise 0,65 ve 0,15'tir. Kodun 4. bölümü bu iki satırı ve dört satır daha verir.

### Kod: STE'yi sıfırdan yaz, sına ve küçük CNN'de PTQ ile QAT'ı karşılaştır

Dosya: `asama-8/kod/0008_qat_ste.py`. Çalıştırma (GPU kuralı: tek GPU süreci ve bellek kapısı):

```
asama-1\.venv\Scripts\python.exe araclar\gpu_calistir.py asama-8\.venv-gpu\Scripts\python.exe -X utf8 asama-8\kod\0008_qat_ste.py > asama-8\kod\cikti\0008_cikti.txt
```

Ortam: Python 3.12.10, PyTorch 2.15.0+cu132, torchao 0.18.0, NumPy, Matplotlib; GPU RTX 5070 Ti. Veri: CIFAR-10 (`asama-5/veri`). Tohum 0. `cudnn.benchmark` açıktır; bu yüzden iki çalıştırma arasında epoch doğrulukları birkaç puan oynayabilir. Aşağıdaki çıktı tek bir çalıştırmanındır. Duman testi için `D0008_CIHAZ=cpu` verilebilir. Toplam süre 236 s, tepe GPU belleği 2085 MiB.

**Ana parçalar.**

- `SahteNicemle` (`autograd.Function`): ileri geçişte *x̂* = *s* clamp(⌊*x*/*s*⌉) (simetrik durumda *z* = 0). Geri geçişte girdi gradyanı kırpılmayan bölgede 1, dışında 0 (STE). Ölçek gradyanı LSQ: aralıkta *q* − *x*/*s*, dışında *q*.
- `AgirlikNicem`: simetrik ağırlık nicemleyici, [−7, 7] (4 bit). Yöntemler: `minmax` (her adımda max |*w*|/*q*ₘₐₓ, gradyansız), `mse` (kanal başına *α* max |*w*| adayları, *α* ∈ [0,30; 1,00], 71 aday) ve `lsq` (`mse` ile ilklenen, öğrenilen ölçek). `AktNicem`: 8 bit aktivasyon nicemleyici; ölçek gözlemciden gelir.
- `ConvBNReLU`: Şekil 2'deki grafik. Ağırlık *γW*/*σ* (uzun dönem *σ*) ile katlanır ve nicemlenir. BN donmamışken eğitimde çıktı *k* = *γ*/*σ*'ya bölünüp batch istatistikleriyle normalleştirilir (düzeltme). BN donunca *y* + (*β* − *kμ*) kalır; bu, çıkarım grafiğidir.
- `KucukAg`: giriş 3×3 evrişimi (32 kanal), ardından 5 çift (derinlik 3×3 + nokta 1×1); çift çıkış kanalları 64, 128, 128, 256, 256; küresel ortalama ve `QLinear` (256 → 10). 11 `ConvBNReLU` bloğu, 136 778 parametre.
- `nicemli_kopya`, `gozlemci`, `bn_dondur`, `kalibre`: FP32 modelden nicemlemeli kopya; gözlemci ve BN dondurma; PTQ kalibrasyonu (20 batch × 250 = 5000 görüntü, gözlemci açık).
- `egit`: SGD (Nesterov, momentum 0,9), ağırlık sönümü 5·10⁻⁴ yalnız 2+ boyutlu parametrelerde (QAT'ta 0), 1 epoch doğrusal ısınma (yalnız FP32) sonra kosinüs; veri artırma: 4 piksel yansıma dolgusu, rastgele kırpma, yatay çevirme. LSQ ölçeğinin öğrenme oranı 1/√(*n* *q*ₘₐₓ) ile küçültülür (Nagel §4.4); *n* ölçeği paylaşan eleman sayısıdır.
- `qat_calistir`: PTQ ile ilkle, 4 epoch eğit; 2. epoch sonunda BN, 3. epoch sonunda gözlemciler donar. `pt2e_qat`: aynı çizelge, torchao `prepare_qat_pt2e` ve `convert_pt2e` ile.

**Bölümler.** 1: elle örnek. 2: `SahteNicemle` ile PyTorch'un yerleşik işlemleri. 3: `gradcheck` sınırı. 4: STE yanlılığı. 5: Şekil 4. 6: BN katlama eşdeğerliği. 7: CIFAR-10 ve FP32 eğitimi. 8: kanal aralığı oranı. 9: PTQ. 10: QAT karşılaştırması. 11: PT2E QAT. 12: özet ve Şekil 5.

```
"""Ders 0008 — Nicemlemeye duyarlı eğitim (QAT) ve düz-geçiş tahmincisi (STE).

Bölümler:
  1. Elle örnek: tek ağırlık için ileri geçiş, STE geri geçişi ve LSQ ölçek gradyanı
  2. Sahte nicemleme autograd.Function'ı: PyTorch'un yerleşik işlemleriyle karşılaştırma
  3. gradcheck sınırı: sahte nicemleme geçemez, kırpma vekili geçer; ölçek türevinin iki hâli
  4. STE neden yanlı: ikinci dereceden kayıpta STE ile yumuşatılmış kaybın türevi
  5. Şekil: basamak, STE türevi, LSQ ölçek türevi (cikti/0008_ste_lsq.png)
  6. Eğitimde BatchNorm katlama: düzeltme, dondurma ve çıkarım grafiğiyle eşdeğerlik
  7. CIFAR-10 ve derinlik ayrık evrişimli küçük CNN: FP32 eğitimi
  8. Katlanmış ağırlıkta kanal aralığı oranı (PTQ neden zorlanır)
  9. PTQ, 4 bit ağırlık + 8 bit aktivasyon: tensör başına, kanal başına, MSE
 10. QAT: STE (min-max ölçek) ve LSQ (öğrenilen ölçek); öğrenme oranı ve dondurma
 11. PyTorch PT2E QAT akışı (torchao: prepare_qat_pt2e, convert_pt2e), 4 bit ağırlık
 12. Özet tablo, PTQ-QAT farkı ve standart hata; şekil (cikti/0008_qat_egri.png)

Çalıştırma (GPU kuralı):
  python araclar/gpu_calistir.py asama-8/.venv-gpu/Scripts/python.exe asama-8/kod/0008_qat_ste.py
"""
import copy
import os
import dataclasses
import math
import pickle
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

warnings.filterwarnings("ignore")
KOK = Path(__file__).resolve().parent
CIKTI = KOK / "cikti"
VERI = KOK.parent.parent / "asama-5" / "veri" / "cifar-10-batches-py"
CIHAZ = os.environ.get("D0008_CIHAZ", "cuda")      # duman testi için "cpu" verilebilir
TOHUM = 0
B = 250                       # batch: 50 000 / 250 = 200 adım; 10 000 / 250 = 40 adım
torch.manual_seed(TOHUM)
np.random.seed(TOHUM)


# ============================================================ 2. sahte nicemleme + STE
class SahteNicemle(torch.autograd.Function):
    """x_hat = s * (clamp(round(x/s) + z, qmin, qmax) - z).

    Geri geçiş:
      d x_hat / d x = 1  (round(x/s)+z aralıktaysa), 0 (kırpıldıysa)        -> STE
      d x_hat / d s = (q - z) - (x/s) * 1[aralıkta]                           -> LSQ (Nagel (38))
    z sabittir (öğrenilmez). s tensör başına (skaler) ya da kanal başına (C,1,1,1) olabilir.
    """

    @staticmethod
    def forward(ctx, x, s, z, qmin, qmax):
        v = x / s                                   # ölçeklenmiş girdi
        r = torch.round(v) + z                      # tamsayı ızgarasında konum (kırpmadan önce)
        aralikta = (r >= qmin) & (r <= qmax)        # STE maskesi
        q = torch.clamp(r, qmin, qmax)              # nicemlenmiş tamsayı (float olarak)
        ctx.save_for_backward(v, q, aralikta, s, z)
        return s * (q - z)                          # geri nicemle

    @staticmethod
    def backward(ctx, g):
        v, q, aralikta, s, z = ctx.saved_tensors
        gx = g * aralikta                            # STE: aralıkta 1, dışında 0
        ds = (q - z) - v * aralikta                  # her eleman için d x_hat / d s
        gs = (g * ds).sum_to_size(s.shape) if ctx.needs_input_grad[1] else None
        return gx, gs, None, None, None


def sahte(x, s, z=None, qmin=-7, qmax=7):
    if z is None:
        z = torch.zeros_like(s)
    return SahteNicemle.apply(x, s, z, qmin, qmax)


# ============================================================ nicemleyiciler
class AgirlikNicem(nn.Module):
    """Simetrik ağırlık nicemleyici, b bit, [-(2^(b-1)-1), 2^(b-1)-1].
    yontem: 'minmax' (her adımda max|w|'den), 'mse' (ızgara araması), 'lsq' (öğrenilen s)."""

    def __init__(self, bit=4, kanal_basi=True, yontem="minmax"):
        super().__init__()
        self.qmax = 2 ** (bit - 1) - 1
        self.kanal_basi, self.yontem = kanal_basi, yontem
        self.donuk = False                                # gözlemci dondurma bayrağı
        self.s = None                                     # ölçek (lsq'da Parameter)

    def _maks(self, w):
        if self.kanal_basi:
            return w.detach().abs().amax(dim=tuple(range(1, w.dim())), keepdim=True)
        return w.detach().abs().max().reshape([1] * w.dim())

    def mse_olcek(self, w):
        """Her kanal için alfa*max|w| adayları arasından ||w - Q(w)||^2'yi en küçükleyen ölçek."""
        m = self._maks(w)
        en_iyi, en_iyi_hata = None, None
        for a in torch.linspace(0.30, 1.00, 71, device=w.device):
            s = (a * m / self.qmax).clamp_min(1e-12)
            hata = (w - s * torch.clamp(torch.round(w / s), -self.qmax, self.qmax)) ** 2
            hata = hata.sum(dim=tuple(range(1, w.dim())), keepdim=True) if self.kanal_basi else hata.sum().reshape(m.shape)
            if en_iyi is None:
                en_iyi, en_iyi_hata = s.clone(), hata
            else:
                daha_iyi = hata < en_iyi_hata
                en_iyi = torch.where(daha_iyi, s, en_iyi)
                en_iyi_hata = torch.where(daha_iyi, hata, en_iyi_hata)
        return en_iyi

    def baslat(self, w):
        """PTQ ilklendirmesi: ölçeği ağırlıktan hesapla (gerekirse Parameter yap)."""
        s = self.mse_olcek(w) if self.yontem in ("mse", "lsq") else (self._maks(w) / self.qmax).clamp_min(1e-12)
        self.s = nn.Parameter(s) if self.yontem == "lsq" else s

    def forward(self, w):
        if self.yontem == "minmax" and not self.donuk:
            self.s = (self._maks(w) / self.qmax).clamp_min(1e-12)   # her adımda min-max (gradyansız)
        return sahte(w, self.s, None, -self.qmax, self.qmax)


class AktNicem(nn.Module):
    """Asimetrik 8 bit aktivasyon nicemleyici [0, 255]; aralık üstel hareketli ortalamayla (EMA)."""

    def __init__(self, bit=8, momentum=0.01):
        super().__init__()
        self.qmin, self.qmax = 0, 2 ** bit - 1
        self.momentum = momentum
        self.gozle = True                       # gözlemci açık mı
        self.register_buffer("rmin", torch.tensor(float("nan")))
        self.register_buffer("rmax", torch.tensor(float("nan")))

    def olcek(self):
        lo = torch.clamp(self.rmin, max=0.0)    # gerçel sıfır temsil edilsin (Ders 0006)
        hi = torch.clamp(self.rmax, min=0.0)
        s = ((hi - lo) / (self.qmax - self.qmin)).clamp_min(1e-8)
        z = torch.round(self.qmin - lo / s)
        return s, z

    def forward(self, x):
        if self.gozle:
            lo, hi = x.detach().min(), x.detach().max()
            if torch.isnan(self.rmin):
                self.rmin.copy_(lo); self.rmax.copy_(hi)
            else:
                self.rmin.mul_(1 - self.momentum).add_(self.momentum * lo)
                self.rmax.mul_(1 - self.momentum).add_(self.momentum * hi)
        s, z = self.olcek()
        return SahteNicemle.apply(x, s, z, self.qmin, self.qmax)


# ============================================================ katmanlar ve model
class ConvBNReLU(nn.Module):
    """Conv (sapmasız) + BatchNorm + ReLU. wq verilirse eğitimde BN katlanır (Jacob (14), Krishnamoorthi (22)-(31))."""

    def __init__(self, cin, cout, k, adim=1, grup=1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, adim, k // 2, groups=grup, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.wq = None                # ağırlık nicemleyici (None: FP32)
        self.aq = None                # çıktı aktivasyon nicemleyici
        self.bn_donuk = False         # BN istatistikleri donduruldu mu

    def katsayi(self):
        sigma = torch.sqrt(self.bn.running_var + self.bn.eps)        # uzun dönem sigma
        return self.bn.weight / sigma                                # gamma / sigma

    def forward(self, x):
        if self.wq is None:
            y = self.bn(self.conv(x))
        else:
            k = self.katsayi()
            w_kat = self.conv.weight * k.view(-1, 1, 1, 1)           # w_fold = gamma W / sigma
            y = F.conv2d(x, self.wq(w_kat), None, self.conv.stride, self.conv.padding, 1, self.conv.groups)
            if self.training and not self.bn_donuk:
                # düzeltme: y / (gamma/sigma) eski ölçeğe döner; BN batch istatistiğiyle normalleştirir
                y = F.batch_norm(y / k.view(1, -1, 1, 1), self.bn.running_mean, self.bn.running_var,
                                 self.bn.weight, self.bn.bias, True, self.bn.momentum, self.bn.eps)
            else:
                # dondurulmuş ya da çıkarım: y + (beta - gamma mu / sigma) = çıkarım grafiği
                y = y + (self.bn.bias - k * self.bn.running_mean).view(1, -1, 1, 1)
        y = F.relu(y)
        return self.aq(y) if self.aq is not None else y


class QLinear(nn.Linear):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.wq = None

    def forward(self, x):
        w = self.wq(self.weight) if self.wq is not None else self.weight
        return F.linear(x, w, self.bias)


class KucukAg(nn.Module):
    """Derinlik ayrık evrişimli (depthwise separable) küçük CNN, CIFAR-10."""
    PLAN = [(32, 64, 1), (64, 128, 2), (128, 128, 1), (128, 256, 2), (256, 256, 1)]

    def __init__(self):
        super().__init__()
        self.giris_q = None                                   # girdi nicemleyici
        katman = [ConvBNReLU(3, 32, 3)]
        for cin, cout, adim in self.PLAN:
            katman += [ConvBNReLU(cin, cin, 3, adim, grup=cin),   # derinlik (depthwise) 3x3
                       ConvBNReLU(cin, cout, 1)]                   # nokta (pointwise) 1x1
        self.govde = nn.Sequential(*katman)
        self.fc = QLinear(256, 10)

    def forward(self, x):
        if self.giris_q is not None:
            x = self.giris_q(x)
        x = self.govde(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)


def bloklar(m):
    return [b for b in m.govde]


def nicemli_kopya(m, yontem, kanal_basi=True, wbit=4, abit=8):
    """FP32 modelin sahte nicemlemeli kopyası: her conv ve fc'ye ağırlık, her ReLU çıktısına aktivasyon nicemleyici."""
    q = copy.deepcopy(m)
    q.giris_q = AktNicem(abit).to(CIHAZ)
    for b in bloklar(q):
        b.wq = AgirlikNicem(wbit, kanal_basi, yontem)
        b.wq.baslat(b.conv.weight * b.katsayi().view(-1, 1, 1, 1))
        b.aq = AktNicem(abit).to(CIHAZ)
    q.fc.wq = AgirlikNicem(wbit, kanal_basi, yontem)
    q.fc.wq.baslat(q.fc.weight)
    return q


def gozlemci(m, acik):
    for mod in m.modules():
        if isinstance(mod, AktNicem):
            mod.gozle = acik
        if isinstance(mod, AgirlikNicem):
            mod.donuk = not acik


def bn_dondur(m):
    for b in bloklar(m):
        b.bn_donuk = True


# ============================================================ veri
def cifar_yukle():
    def oku(ad):
        with open(VERI / ad, "rb") as f:
            d = pickle.load(f, encoding="bytes")
        return d[b"data"].reshape(-1, 3, 32, 32), np.array(d[b"labels"])
    parca = [oku(f"data_batch_{i}") for i in range(1, 6)]
    xe = np.concatenate([p[0] for p in parca]); ye = np.concatenate([p[1] for p in parca])
    xt, yt = oku("test_batch")
    t = lambda a: torch.from_numpy(a).to(CIHAZ)
    return t(xe), t(ye), t(xt), t(yt)


ORT = torch.tensor([0.4914, 0.4822, 0.4465], device=CIHAZ).view(1, 3, 1, 1)
SS = torch.tensor([0.2470, 0.2435, 0.2616], device=CIHAZ).view(1, 3, 1, 1)


def hazirla(x8, artir, gen=None):
    x = x8.float() / 255.0
    if artir:                                                     # 4 piksel dolgu + rastgele kırpma + yatay çevirme
        n = x.shape[0]
        p = F.pad(x, (4, 4, 4, 4), mode="reflect")
        i = torch.randint(0, 9, (n,), device=CIHAZ, generator=gen)
        j = torch.randint(0, 9, (n,), device=CIHAZ, generator=gen)
        ar = torch.arange(32, device=CIHAZ)
        satir = (i.view(n, 1) + ar.view(1, 32))[:, None, :, None]
        sutun = (j.view(n, 1) + ar.view(1, 32))[:, None, None, :]
        x = p[torch.arange(n, device=CIHAZ)[:, None, None, None], torch.arange(3, device=CIHAZ)[None, :, None, None], satir, sutun]
        cevir = torch.rand(n, device=CIHAZ, generator=gen) < 0.5
        x = torch.where(cevir.view(n, 1, 1, 1), x.flip(3), x)
    return (x - ORT) / SS


@torch.no_grad()
def dogruluk(m, xt, yt):
    """Test doğruluğu. Aktivasyon gözlemcileri ölçüm boyunca kapalı: test verisi aralığa sızmasın."""
    m.eval()
    akt = [a for a in m.modules() if isinstance(a, AktNicem)]
    eski = [a.gozle for a in akt]
    for a in akt:
        a.gozle = False
    dogru = 0
    for k in range(0, xt.shape[0], B):
        dogru += (m(hazirla(xt[k:k + B], False)).argmax(1) == yt[k:k + B]).sum().item()
    for a, e in zip(akt, eski):
        a.gozle = e
    return 100.0 * dogru / xt.shape[0]


@torch.no_grad()
def kalibre(m, xe, adim=20):
    """PTQ kalibrasyonu: gözlemci açık, eğitim kipinde değil (BN uzun dönem istatistikle)."""
    m.eval()
    gozlemci(m, True)
    for k in range(min(adim, xe.shape[0] // B)):
        m(hazirla(xe[k * B:(k + 1) * B], False))
    gozlemci(m, False)


def egit(m, xe, ye, xt, yt, epoch, lr0, wd=5e-4, isinma=0, olay=None, s_grubu=False, ad=""):
    """SGD + Nesterov momentum; isinma epoch doğrusal, sonra kosinüs. olay(epoch_sonu) dondurma vb. için."""
    adim_ep = xe.shape[0] // B
    toplam = epoch * adim_ep
    agirlik, diger, olcek = [], [], []
    for ad_, p in m.named_parameters():
        if ad_.endswith(".s"):
            olcek.append((ad_, p))
        elif p.ndim >= 2:
            agirlik.append(p)
        else:
            diger.append(p)
    gruplar = [{"params": agirlik, "weight_decay": wd, "olcek": 1.0},
               {"params": diger, "weight_decay": 0.0, "olcek": 1.0}]
    for ad_, p in olcek:                     # LSQ: ölçeğin öğrenme oranını küçült (Nagel §4.4)
        mod = m.get_submodule(ad_[:-2])
        n_el = (mod_agirlik_sayisi(m, ad_[:-5]) // p.numel())
        gruplar.append({"params": [p], "weight_decay": 0.0, "olcek": 1.0 / math.sqrt(n_el * mod.qmax)})
    opt = torch.optim.SGD(gruplar, lr=lr0, momentum=0.9, nesterov=True)
    gen = torch.Generator(device=CIHAZ); gen.manual_seed(TOHUM + 1)
    gecmis = []
    t = 0
    for ep in range(epoch):
        m.train()
        sira = torch.randperm(xe.shape[0], device=CIHAZ, generator=gen)
        for k in range(adim_ep):
            if t < isinma * adim_ep:
                lr = lr0 * (t + 1) / (isinma * adim_ep)
            else:
                u = (t - isinma * adim_ep) / max(1, toplam - isinma * adim_ep)
                lr = 0.5 * lr0 * (1 + math.cos(math.pi * u))
            for g in opt.param_groups:
                g["lr"] = lr * g["olcek"]
            idx = sira[k * B:(k + 1) * B]
            kayip = F.cross_entropy(m(hazirla(xe[idx], True, gen)), ye[idx])
            opt.zero_grad(set_to_none=True)
            kayip.backward()
            opt.step()
            t += 1
        if olay is not None:
            olay(ep + 1, m)
        acc = dogruluk(m, xt, yt)
        gecmis.append(acc)
        print(f"  {ad:<28s} epoch {ep + 1:2d}/{epoch}  son kayıp {kayip.item():.4f}  test doğruluğu {acc:6.2f}")
    return gecmis


def mod_agirlik_sayisi(m, mod_adi):
    """'govde.3' -> o bloğun conv ağırlığı; 'fc' -> fc ağırlığı. Eleman sayısı."""
    mod = m.get_submodule(mod_adi)
    w = mod.conv.weight if isinstance(mod, ConvBNReLU) else mod.weight
    return w.numel()


# ============================================================ bölümler
def bolum1():
    print("=== 1. Elle örnek: tek ağırlık, 4 bit simetrik, s = 0.1, [-7, 7] ===")
    for w0 in (0.37, 0.93):
        w = torch.tensor([w0], dtype=torch.float64, requires_grad=True)
        s = torch.tensor([0.1], dtype=torch.float64, requires_grad=True)
        x, hedef = 2.0, 1.0
        wh = sahte(w, s)
        y = wh * x
        L = 0.5 * (y - hedef) ** 2
        L.sum().backward()
        print(f"  w = {w0}: w/s = {w0 / 0.1:.4f}, q = {wh.item() / 0.1:.0f}, w_hat = {wh.item():.4f}, "
              f"y = {y.item():.4f}, L = {L.item():.4f}")
        print(f"           dL/dw_hat = {(y.item() - hedef) * x:.4f}, dL/dw (STE) = {w.grad.item():.4f}, "
              f"dL/ds (LSQ) = {s.grad.item():.4f}, SGD (eta=0.1) sonrası w = {w0 - 0.1 * w.grad.item():.4f}")


def bolum2():
    print("\n=== 2. SahteNicemle ile PyTorch yerleşik işlemleri (float32) ===")
    g = torch.Generator().manual_seed(1)
    x = torch.randn(16, 8, 3, 3, generator=g) * 0.5
    up = torch.randn(x.shape, generator=g)
    # tensör başına
    s = torch.tensor(0.07)
    a = x.clone().requires_grad_(); sa = s.clone().reshape(1, 1, 1, 1).requires_grad_()
    ya = sahte(a, sa, None, -8, 7); ya.backward(up)
    b = x.clone().requires_grad_(); sb = s.clone().reshape(1).requires_grad_()
    yb = torch._fake_quantize_learnable_per_tensor_affine(b, sb, torch.zeros(1), -8, 7, 1.0); yb.backward(up)
    yc = torch.fake_quantize_per_tensor_affine(x, 0.07, 0, -8, 7)
    print(f"  tensör başına: ileri fark {(ya - yc).abs().max().item():.2e}, "
          f"dL/dx fark {(a.grad - b.grad).abs().max().item():.2e}, dL/ds bizim {sa.grad.item():.6f} PyTorch {sb.grad.item():.6f}")
    # kanal başına
    sk = (x.abs().amax(dim=(1, 2, 3)) / 7)
    a = x.clone().requires_grad_(); sa = sk.clone().view(-1, 1, 1, 1).requires_grad_()
    ya = sahte(a, sa); ya.backward(up)
    b = x.clone().requires_grad_(); sb = sk.clone().requires_grad_()
    yb = torch._fake_quantize_learnable_per_channel_affine(b, sb, torch.zeros(16), 0, -7, 7, 1.0); yb.backward(up)
    fark_s = (sa.grad.view(-1) - sb.grad).abs().max().item()
    print(f"  kanal başına:  ileri fark {(ya - yb).abs().max().item():.2e}, "
          f"dL/dx fark {(a.grad - b.grad).abs().max().item():.2e}, dL/ds en büyük fark {fark_s:.2e}")
    esik = 1e-5
    tamam = (ya - yb).abs().max().item() < esik and fark_s < 1e-4
    print(f"  eşik: ileri < {esik:.0e}, ölçek gradyanı < 1e-04 -> {'GEÇTİ' if tamam else 'KALDI'}")


def bolum3():
    print("\n=== 3. gradcheck sınırı (float64, eps = 1e-6) ===")
    s = torch.tensor([0.1], dtype=torch.float64)
    x = torch.tensor([0.23, 0.42, 0.51, -0.36, 0.95], dtype=torch.float64, requires_grad=True)
    ok = torch.autograd.gradcheck(lambda t: sahte(t, s), (x,), eps=1e-6, atol=1e-4, raise_exception=False)
    print(f"  gradcheck(sahte nicemleme, x)        -> {ok}")
    # sayısal ve analitik türev, eleman eleman
    eps = 1e-6
    with torch.no_grad():
        sayisal = (sahte(x + eps, s) - sahte(x - eps, s)) / (2 * eps)
    xx = x.detach().clone().requires_grad_()
    sahte(xx, s).sum().backward()
    for xi, si, ai in zip(x.tolist(), sayisal.tolist(), xx.grad.tolist()):
        print(f"    x = {xi:5.2f}  sayısal türev {si:10.4f}  STE türevi {ai:.1f}")
    # sınırda: x/s = 2.5 -> yuvarlama sıçraması
    xs = torch.tensor([0.25 + 1e-9], dtype=torch.float64)
    with torch.no_grad():
        sicrama = ((sahte(xs + eps, s) - sahte(xs - eps, s)) / (2 * eps)).item()
    print(f"    x = 0.25 (x/s = 2.5, basamak sınırı)  sayısal türev {sicrama:.1f}  (= s / (2 eps))")
    # vekil: clamp(x, s*qmin, s*qmax) -> STE'nin türevi bunun gerçek türevidir
    vekil = lambda t: torch.clamp(t, -0.7, 0.7)
    ok2 = torch.autograd.gradcheck(vekil, (x,), eps=1e-6, atol=1e-4, raise_exception=False)
    xx2 = x.detach().clone().requires_grad_(); vekil(xx2).sum().backward()
    print(f"  gradcheck(kırpma vekili, x)          -> {ok2};  STE türevi = vekil türevi: {torch.equal(xx.grad, xx2.grad)}")
    # ölçeğe göre türev: gerçek (q) ile LSQ (q - x/s)
    print("  ölçeğe göre türev, x = 0.37, s = 0.1:")
    xs = torch.tensor([0.37], dtype=torch.float64)
    sv = torch.tensor([0.1], dtype=torch.float64, requires_grad=True)
    sahte(xs, sv).sum().backward()
    with torch.no_grad():
        say_s = ((sahte(xs, sv + eps) - sahte(xs, sv - eps)) / (2 * eps)).item()
    print(f"    sayısal d x_hat/ds = {say_s:.4f} (= q)   LSQ d x_hat/ds = {sv.grad.item():.4f} (= q - x/s)")
    ok3 = torch.autograd.gradcheck(lambda t: sahte(xs, t), (sv,), eps=1e-6, atol=1e-4, raise_exception=False)
    print(f"  gradcheck(sahte nicemleme, s)        -> {ok3}")


def bolum4():
    print("\n=== 4. STE neden yanlı: g(v) = (v - t)^2, t = 0.3, s = 0.25, kırpma yok ===")
    s, t = 0.25, 0.3
    Q = lambda v: s * np.round(v / s)
    g = lambda v: (v - t) ** 2
    def F_yum(x):
        """Yumuşatılmış kayıp E_u[g(Q(x+u))], u ~ U(-s/2, s/2): aralığı hücre sınırlarından
        (s(k+1/2)) parçala; her parçada g(Q) sabit; uzunluk x değer topla, s'ye böl (tam integral)."""
        a, b = x - s / 2, x + s / 2
        sinirlar = [a] + [s * (k + 0.5) for k in range(math.floor(a / s) - 2, math.ceil(b / s) + 2)
                          if a < s * (k + 0.5) < b] + [b]
        return sum((sag - sol) * g(Q(0.5 * (sol + sag))) for sol, sag in zip(sinirlar[:-1], sinirlar[1:])) / s
    print("     x     Q(x)   STE: g'(Q(x))   yumuşatılmış F'(x) (sayısal)   formül [g(Q(x+s/2))-g(Q(x-s/2))]/s   fark   ±s")
    en_buyuk = 0.0
    for x in (0.55, 0.45, 0.80, 0.70, -0.20, -0.30):
        ste = 2 * (Q(x) - t)
        h = 1e-4
        say = (F_yum(x + h) - F_yum(x - h)) / (2 * h)
        formul = (g(Q(x + s / 2)) - g(Q(x - s / 2))) / s
        d = x / s - np.round(x / s)
        tahmin = s * np.sign(d)
        en_buyuk = max(en_buyuk, abs((say - ste) - tahmin))
        print(f"  {x:6.2f}  {Q(x):6.2f}  {ste:12.4f}  {say:24.4f}  {formul:30.4f}  {say - ste:8.4f}  {tahmin:6.2f}")
    print(f"  fark = s * sign(x/s - round(x/s)) tahmininden en büyük sapma {en_buyuk:.1e} (eşik 1e-3) -> "
          f"{'GEÇTİ' if en_buyuk < 1e-3 else 'KALDI'}")


def bolum5():
    print("\n=== 5. Şekil: 0008_ste_lsq.png ===")
    s, qmax = 0.1, 7
    x = np.linspace(-1.0, 1.0, 4001)
    v = x / s
    r = np.round(v)
    ar = (r >= -qmax) & (r <= qmax)
    q = np.clip(r, -qmax, qmax)
    xh = s * q
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].plot(x, x, "--", color="gray", lw=1, label="özdeşlik")
    ax[0].plot(x, xh, color="#1f5fbf", lw=1.6, label=r"$\hat x = s\,\mathrm{clamp}(\mathrm{round}(x/s))$")
    ax[0].set_title("İleri: sahte nicemleme (4 bit, s = 0,1)"); ax[0].legend(fontsize=8); ax[0].set_xlabel("x")
    ax[1].plot(x, np.zeros_like(x), color="#c2571a", lw=1.6, label="gerçek türev (h.h.y. 0)")
    ax[1].plot(x, ar.astype(float), color="#1a7f37", lw=1.6, label="STE türevi")
    ax[1].set_ylim(-0.2, 1.3); ax[1].set_title(r"Geri: $\partial \hat x/\partial x$"); ax[1].legend(fontsize=8); ax[1].set_xlabel("x")
    ax[2].plot(x, q, color="#c2571a", lw=1.4, label=r"gerçek: $q$")
    ax[2].plot(x, q - v * ar, color="#7a3fb5", lw=1.4, label="LSQ: q - x/s (aralıkta), q (dışında)")
    ax[2].set_title(r"Ölçek türevi $\partial \hat x/\partial s$"); ax[2].legend(fontsize=8); ax[2].set_xlabel("x")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(CIKTI / "0008_ste_lsq.png", dpi=130)
    plt.close(fig)
    print("  yazıldı")


def bolum6():
    print("\n=== 6. Eğitimde BN katlama: eşdeğerlik denetimi ===")
    torch.manual_seed(TOHUM)
    blok = ConvBNReLU(8, 16, 3).to(CIHAZ)
    with torch.no_grad():
        blok.bn.weight.uniform_(0.5, 1.5); blok.bn.bias.uniform_(-0.2, 0.2)
        blok.bn.running_mean.uniform_(-0.5, 0.5); blok.bn.running_var.uniform_(0.5, 2.0)
    x = torch.randn(32, 8, 12, 12, device=CIHAZ)
    duz = copy.deepcopy(blok); kat = copy.deepcopy(blok)
    kat.wq = lambda w: w                                    # nicemleme yok: yalnız katlama formülü
    duz.train(); kat.train()
    f1 = (duz(x) - kat(x)).abs().max().item()
    f1b = (duz.bn.running_mean - kat.bn.running_mean).abs().max().item()
    duz.eval(); kat.eval()
    f2 = (duz(x) - kat(x)).abs().max().item()
    # dondurulmuş eğitim kipi = çıkarım kipi
    kat.train(); kat.bn_donuk = True
    f3 = (kat(x) - duz(x)).abs().max().item()
    # nicemli blok, çıkarım: tek conv (W_q katlanmış, sapma beta - gamma mu / sigma) ile aynı
    qb = copy.deepcopy(blok); qb.wq = AgirlikNicem(4, True, "minmax"); qb.eval()
    with torch.no_grad():
        k = qb.katsayi()
        wq = qb.wq(qb.conv.weight * k.view(-1, 1, 1, 1))
        tek = F.relu(F.conv2d(x, wq, qb.bn.bias - k * qb.bn.running_mean, 1, 1))
        f4 = (tek - qb(x)).abs().max().item()
        q_tam = wq / qb.wq.s
        tamsayi = (q_tam - q_tam.round()).abs().max().item() < 1e-4
    print(f"  eğitim kipi, katlama+düzeltme ile Conv+BN(train): en büyük fark {f1:.2e}; running_mean farkı {f1b:.2e}")
    print(f"  çıkarım kipi, katlanmış ile Conv+BN(eval):         en büyük fark {f2:.2e}")
    print(f"  BN dondurulmuş eğitim kipi ile Conv+BN(eval):      en büyük fark {f3:.2e}")
    print(f"  4 bit nicemli blok ile tek conv (W_q, b_kat):        en büyük fark {f4:.2e}; W_q/s tamsayı: {tamsayi}, "
          f"aralık [{int(q_tam.round().min())}, {int(q_tam.round().max())}]")
    tamam = max(f1, f2, f3, f4) < 1e-4
    print(f"  eşik 1e-4 -> {'GEÇTİ' if tamam else 'KALDI'}")


def kanal_orani(m):
    print("\n=== 8. Katlanmış ağırlıkta kanal aralığı oranı max_c(max|w|) / min_c(max|w|) ===")
    for i, b in enumerate(bloklar(m)):
        w = (b.conv.weight * b.katsayi().view(-1, 1, 1, 1)).detach()
        r = w.abs().amax(dim=(1, 2, 3))
        tur = "derinlik 3x3" if b.conv.groups > 1 else ("nokta 1x1" if b.conv.kernel_size[0] == 1 else "giriş 3x3")
        print(f"  blok {i:2d} {tur:<13s} kanal {r.numel():4d}  oran {(r.max() / r.min()).item():10.1f}")


def ptq_tablo(fp, xe, xt, yt):
    print("\n=== 9. PTQ (BN katlanmış, aktivasyon 8 bit, kalibrasyon 20 batch = 5000 görüntü) ===")
    sonuc = {}
    for ad, yontem, kb, wb in [("W8 kanal başına min-max", "minmax", True, 8),
                               ("W4 tensör başına min-max", "minmax", False, 4),
                               ("W4 kanal başına min-max", "minmax", True, 4),
                               ("W4 kanal başına MSE", "mse", True, 4)]:
        q = nicemli_kopya(fp, yontem, kb, wb)
        kalibre(q, xe)
        sonuc[ad] = dogruluk(q, xt, yt)
        print(f"  {ad:<28s} test doğruluğu {sonuc[ad]:6.2f}")
    return sonuc


def qat_calistir(fp, xe, ye, xt, yt, yontem, lr0, epoch=4, bn_ep=2, gozlem_ep=3, ad=""):
    q = nicemli_kopya(fp, yontem, True, 4)
    kalibre(q, xe)                                  # PTQ ilklendirmesi
    gozlemci(q, True)                               # QAT başında gözlemciler yeniden açık
    baslangic = dogruluk(q, xt, yt)
    print(f"  {ad:<28s} başlangıç (PTQ) test doğruluğu {baslangic:6.2f}")
    def olay(ep, m):
        if bn_ep is not None and ep == bn_ep:
            bn_dondur(m); print(f"  {ad:<28s} epoch {ep} sonu: BN istatistikleri donduruldu")
        if gozlem_ep is not None and ep == gozlem_ep:
            gozlemci(m, False); print(f"  {ad:<28s} epoch {ep} sonu: gözlemciler donduruldu")
    t0 = time.time()
    gecmis = egit(q, xe, ye, xt, yt, epoch, lr0, wd=0.0, olay=olay, ad=ad)
    print(f"  {ad:<28s} süre {time.time() - t0:.1f} s")
    return [baslangic] + gecmis, q


def pt2e_qat(fp, xe, ye, xt, yt, lr0, epoch=4):
    print("\n=== 11. PT2E QAT (torchao): 4 bit kanal başına ağırlık, 8 bit aktivasyon ===")
    import torchao
    from torchao.quantization.pt2e import (FakeQuantize, MovingAveragePerChannelMinMaxObserver,
                                           allow_exported_model_train_eval, disable_observer, enable_observer,
                                           move_exported_model_to_eval, move_exported_model_to_train)
    from torchao.quantization.pt2e.quantize_pt2e import convert_pt2e, prepare_qat_pt2e
    from torchao.quantization.pt2e.quantizer import QuantizationSpec
    from torchao.quantization.pt2e.quantizer.x86_inductor_quantizer import (
        X86InductorQuantizer, get_default_x86_inductor_quantization_config)
    print(f"  torchao {torchao.__version__}")
    temel = get_default_x86_inductor_quantization_config(is_qat=True)
    w4 = QuantizationSpec(dtype=torch.int8, quant_min=-7, quant_max=7, qscheme=torch.per_channel_symmetric,
                          ch_axis=0, is_dynamic=False,
                          observer_or_fake_quant_ctr=FakeQuantize.with_args(
                              observer=MovingAveragePerChannelMinMaxObserver, quant_min=-7, quant_max=7,
                              dtype=torch.int8, qscheme=torch.per_channel_symmetric, ch_axis=0))
    nicemleyici = X86InductorQuantizer().set_global(dataclasses.replace(temel, weight=w4))
    m = copy.deepcopy(fp)
    ornek = hazirla(xe[:B], False)
    ex = torch.export.export(m, (ornek,)).module()
    p = prepare_qat_pt2e(ex, nicemleyici)
    allow_exported_model_train_eval(p)
    sayim = {}
    for n in p.graph.nodes:
        if n.op == "call_module" and n.target.startswith("activation_post_process"):
            sayim["sahte nicemleme düğümü"] = sayim.get("sahte nicemleme düğümü", 0) + 1
        if n.op == "call_function" and n.target == torch.ops.aten.batch_norm.default:
            sayim["batch_norm (eğitim)"] = sayim.get("batch_norm (eğitim)", 0) + 1
    print(f"  hazırlanan graf: {sayim}")
    bn_donuk = [False]

    def bn_dugum_dondur(g):
        for n in g.graph.nodes:
            if n.op == "call_function" and n.target == torch.ops.aten.batch_norm.default:
                a = list(n.args); a[5] = False; n.args = tuple(a)
        g.recompile()

    adim_ep = xe.shape[0] // B
    toplam = epoch * adim_ep
    opt = torch.optim.SGD(p.parameters(), lr=lr0, momentum=0.9, nesterov=True, weight_decay=0.0)
    gen = torch.Generator(device=CIHAZ); gen.manual_seed(TOHUM + 1)

    gozlem_acik = [True]

    def deg(model):
        """Test doğruluğu; gözlemciler ölçüm boyunca kapalı (test verisi aralığa sızmasın)."""
        move_exported_model_to_eval(model)
        model.apply(disable_observer)
        dogru = 0
        with torch.no_grad():
            for k in range(0, xt.shape[0], B):
                dogru += (model(hazirla(xt[k:k + B], False)).argmax(1) == yt[k:k + B]).sum().item()
        if gozlem_acik[0]:
            model.apply(enable_observer)
        return 100.0 * dogru / xt.shape[0]

    # PTQ ilklendirmesi: çıkarım kipinde 20 eğitim batch'i, gözlemciler açık (bölüm 9 ile aynı)
    move_exported_model_to_eval(p)
    with torch.no_grad():
        for k in range(min(20, xe.shape[0] // B)):
            p(hazirla(xe[k * B:(k + 1) * B], False))
    gecmis = [deg(p)]
    print(f"  {'PT2E QAT':<28s} başlangıç (PTQ) test doğruluğu {gecmis[0]:6.2f}")
    t = 0
    t0 = time.time()
    for ep in range(epoch):
        move_exported_model_to_train(p)
        if bn_donuk[0]:
            bn_dugum_dondur(p)
        sira = torch.randperm(xe.shape[0], device=CIHAZ, generator=gen)
        for k in range(adim_ep):
            lr = 0.5 * lr0 * (1 + math.cos(math.pi * t / toplam))
            for g in opt.param_groups:
                g["lr"] = lr
            idx = sira[k * B:(k + 1) * B]
            kayip = F.cross_entropy(p(hazirla(xe[idx], True, gen)), ye[idx])
            opt.zero_grad(set_to_none=True); kayip.backward(); opt.step()
            t += 1
        if ep + 1 == 2:
            bn_donuk[0] = True; print("  PT2E: epoch 2 sonu: batch_norm düğümleri eğitim=False (BN donduruldu)")
        if ep + 1 == 3:
            gozlem_acik[0] = False
            p.apply(disable_observer); print("  PT2E: epoch 3 sonu: disable_observer")
        gecmis.append(deg(p))
        print(f"  {'PT2E QAT':<28s} epoch {ep + 1:2d}/{epoch}  son kayıp {kayip.item():.4f}  test doğruluğu {gecmis[-1]:6.2f}")
    print(f"  süre {time.time() - t0:.1f} s")
    move_exported_model_to_eval(p)
    c = convert_pt2e(p)
    hedefler = {}
    for n in c.graph.nodes:
        if n.op == "call_function":
            ad = str(n.target).split(".")[-2] if "quantized_decomposed" in str(n.target) else None
            if ad:
                hedefler[ad] = hedefler.get(ad, 0) + 1
    print(f"  convert_pt2e sonrası Q/DQ işlemleri: {hedefler}")
    with torch.no_grad():
        xb = hazirla(xt[:B], False)
        fark = (c(xb) - p(xb)).abs().max().item()
    with torch.no_grad():
        acc_c = 100.0 * sum((c(hazirla(xt[k:k + B], False)).argmax(1) == yt[k:k + B]).sum().item()
                            for k in range(0, xt.shape[0], B)) / xt.shape[0]
    print(f"  dönüştürülmüş model test doğruluğu {acc_c:6.2f}; sahte nicemlemeli modelle logit farkı {fark:.2e}")
    return gecmis, acc_c


def main():
    t_bas = time.time()
    print(f"torch {torch.__version__}, GPU {torch.cuda.get_device_name(0)}, tohum {TOHUM}")
    bolum1(); bolum2(); bolum3(); bolum4(); bolum5(); bolum6()

    print("\n=== 7. CIFAR-10 ve FP32 eğitim ===")
    torch.backends.cudnn.benchmark = True
    xe, ye, xt, yt = cifar_yukle()
    print(f"  eğitim {tuple(xe.shape)}, test {tuple(xt.shape)}")
    torch.manual_seed(TOHUM)
    fp = KucukAg().to(CIHAZ)
    print(f"  parametre sayısı {sum(p.numel() for p in fp.parameters()):,}")
    LR_FP = 0.1
    t0 = time.time()
    gecmis_fp = egit(fp, xe, ye, xt, yt, epoch=20, lr0=LR_FP, isinma=1, ad="FP32")
    print(f"  FP32 süre {time.time() - t0:.1f} s")
    acc_fp = gecmis_fp[-1]

    kanal_orani(fp)
    ptq = ptq_tablo(fp, xe, xt, yt)

    print("\n=== 10. QAT (W4 kanal başına + A8), PTQ ile ilklendirilmiş, 4 epoch, kosinüs ===")
    kos = {}
    for ad, yontem, lr in [("QAT STE lr=1e-3 (%1)", "minmax", 1e-3),
                           ("QAT STE lr=1e-2 (%10)", "minmax", 1e-2),
                           ("QAT STE lr=1e-4 (%0,1)", "minmax", 1e-4),
                           ("QAT LSQ lr=1e-3 (%1)", "lsq", 1e-3)]:
        torch.manual_seed(TOHUM)
        kos[ad], _ = qat_calistir(fp, xe, ye, xt, yt, yontem, lr, ad=ad)
    torch.manual_seed(TOHUM)
    kos["QAT STE, dondurma yok"], _ = qat_calistir(fp, xe, ye, xt, yt, "minmax", 1e-3, bn_ep=None, gozlem_ep=None,
                                                   ad="QAT STE, dondurma yok")

    torch.manual_seed(TOHUM)
    pt2e_gecmis, pt2e_son = pt2e_qat(fp, xe, ye, xt, yt, 1e-3)

    print("\n=== 12. Özet (test: 10 000 görüntü) ===")
    se = lambda p: 100 * math.sqrt((p / 100) * (1 - p / 100) / 10000)
    ptq_en = max(v for k, v in ptq.items() if k.startswith("W4"))
    print(f"  {'yöntem':<30s} {'doğruluk':>9s} {'FP32 farkı':>11s} {'std. hata':>10s}")
    print(f"  {'FP32':<30s} {acc_fp:9.2f} {0.0:11.2f} {se(acc_fp):10.2f}")
    for k, v in ptq.items():
        print(f"  {'PTQ ' + k:<30s} {v:9.2f} {v - acc_fp:11.2f} {se(v):10.2f}")
    for k, g in kos.items():
        print(f"  {k:<30s} {g[-1]:9.2f} {g[-1] - acc_fp:11.2f} {se(g[-1]):10.2f}")
    print(f"  {'PT2E QAT (dönüştürülmüş)':<30s} {pt2e_son:9.2f} {pt2e_son - acc_fp:11.2f} {se(pt2e_son):10.2f}")
    en_iyi_ad = max(kos, key=lambda k: kos[k][-1])
    fark = kos[en_iyi_ad][-1] - ptq_en
    se_fark = math.sqrt(se(kos[en_iyi_ad][-1]) ** 2 + se(ptq_en) ** 2)
    print(f"  en iyi W4 PTQ {ptq_en:.2f} -> en iyi QAT ({en_iyi_ad}) {kos[en_iyi_ad][-1]:.2f}: "
          f"fark {fark:+.2f} puan, farkın std. hatası (bağımsız varsayımıyla) {se_fark:.2f}")

    fig, ax = plt.subplots(figsize=(8, 4.4))
    ep = np.arange(0, 5)
    renk = ["#1f5fbf", "#c2571a", "#7a8590", "#7a3fb5", "#1a7f37"]
    for (k, g), r in zip(kos.items(), renk):
        ax.plot(ep, g, "o-", color=r, label=k)
    ax.plot(ep, pt2e_gecmis, "s--", color="black", label="PT2E QAT (torchao)")
    ax.axhline(acc_fp, color="black", lw=1, ls=":", label=f"FP32 {acc_fp:.2f}")
    ax.axhline(ptq["W4 kanal başına MSE"], color="#c2571a", lw=1, ls=":", label="PTQ W4 kanal başına MSE")
    ax.set_xlabel("QAT epoch (0 = PTQ başlangıcı)"); ax.set_ylabel("test doğruluğu (%)")
    ax.set_xticks(ep); ax.grid(alpha=0.3); ax.legend(fontsize=7, loc="lower right")
    lo = min(min(min(g) for g in kos.values()), min(pt2e_gecmis))
    ax.set_ylim(max(0, lo - 3), acc_fp + 2)
    fig.tight_layout(); fig.savefig(CIKTI / "0008_qat_egri.png", dpi=130); plt.close(fig)
    print("  şekil yazıldı: 0008_qat_egri.png")
    print(f"\ntoplam süre {time.time() - t_bas:.0f} s, tepe GPU belleği {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")


if __name__ == "__main__":
    main()
```

Bu makinedeki gerçek çıktı (`stdout`; torch'un `stderr` uyarıları çıkarılmıştır):

```
torch 2.15.0+cu132, GPU NVIDIA GeForce RTX 5070 Ti, tohum 0
=== 1. Elle örnek: tek ağırlık, 4 bit simetrik, s = 0.1, [-7, 7] ===
  w = 0.37: w/s = 3.7000, q = 4, w_hat = 0.4000, y = 0.8000, L = 0.0200
           dL/dw_hat = -0.4000, dL/dw (STE) = -0.4000, dL/ds (LSQ) = -0.1200, SGD (eta=0.1) sonrası w = 0.4100
  w = 0.93: w/s = 9.3000, q = 7, w_hat = 0.7000, y = 1.4000, L = 0.0800
           dL/dw_hat = 0.8000, dL/dw (STE) = 0.0000, dL/ds (LSQ) = 5.6000, SGD (eta=0.1) sonrası w = 0.9300

=== 2. SahteNicemle ile PyTorch yerleşik işlemleri (float32) ===
  tensör başına: ileri fark 0.00e+00, dL/dx fark 0.00e+00, dL/ds bizim 10.777107 PyTorch 10.777115
  kanal başına:  ileri fark 0.00e+00, dL/dx fark 0.00e+00, dL/ds en büyük fark 3.22e-06
  eşik: ileri < 1e-05, ölçek gradyanı < 1e-04 -> GEÇTİ

=== 3. gradcheck sınırı (float64, eps = 1e-6) ===
  gradcheck(sahte nicemleme, x)        -> False
    x =  0.23  sayısal türev     0.0000  STE türevi 1.0
    x =  0.42  sayısal türev     0.0000  STE türevi 1.0
    x =  0.51  sayısal türev     0.0000  STE türevi 1.0
    x = -0.36  sayısal türev     0.0000  STE türevi 1.0
    x =  0.95  sayısal türev     0.0000  STE türevi 0.0
    x = 0.25 (x/s = 2.5, basamak sınırı)  sayısal türev 50000.0  (= s / (2 eps))
  gradcheck(kırpma vekili, x)          -> True;  STE türevi = vekil türevi: True
  ölçeğe göre türev, x = 0.37, s = 0.1:
    sayısal d x_hat/ds = 4.0000 (= q)   LSQ d x_hat/ds = 0.3000 (= q - x/s)
  gradcheck(sahte nicemleme, s)        -> False

=== 4. STE neden yanlı: g(v) = (v - t)^2, t = 0.3, s = 0.25, kırpma yok ===
     x     Q(x)   STE: g'(Q(x))   yumuşatılmış F'(x) (sayısal)   formül [g(Q(x+s/2))-g(Q(x-s/2))]/s   fark   ±s
    0.55    0.50        0.4000                    0.6500                          0.6500    0.2500    0.25
    0.45    0.50        0.4000                    0.1500                          0.1500   -0.2500   -0.25
    0.80    0.75        0.9000                    1.1500                          1.1500    0.2500    0.25
    0.70    0.75        0.9000                    0.6500                          0.6500   -0.2500   -0.25
   -0.20   -0.25       -1.1000                   -0.8500                         -0.8500    0.2500    0.25
   -0.30   -0.25       -1.1000                   -1.3500                         -1.3500   -0.2500   -0.25
  fark = s * sign(x/s - round(x/s)) tahmininden en büyük sapma 2.6e-13 (eşik 1e-3) -> GEÇTİ

=== 5. Şekil: 0008_ste_lsq.png ===
  yazıldı

=== 6. Eğitimde BN katlama: eşdeğerlik denetimi ===
  eğitim kipi, katlama+düzeltme ile Conv+BN(train): en büyük fark 3.34e-06; running_mean farkı 0.00e+00
  çıkarım kipi, katlanmış ile Conv+BN(eval):         en büyük fark 1.43e-06
  BN dondurulmuş eğitim kipi ile Conv+BN(eval):      en büyük fark 1.43e-06
  4 bit nicemli blok ile tek conv (W_q, b_kat):        en büyük fark 0.00e+00; W_q/s tamsayı: True, aralık [-7, 7]
  eşik 1e-4 -> GEÇTİ

=== 7. CIFAR-10 ve FP32 eğitim ===
  eğitim (50000, 3, 32, 32), test (10000, 3, 32, 32)
  parametre sayısı 136,778
  FP32                         epoch  1/20  son kayıp 1.3025  test doğruluğu  54.10
  FP32                         epoch  2/20  son kayıp 0.9821  test doğruluğu  64.87
  FP32                         epoch  3/20  son kayıp 0.8928  test doğruluğu  64.18
  FP32                         epoch  4/20  son kayıp 0.6756  test doğruluğu  72.29
  FP32                         epoch  5/20  son kayıp 0.6246  test doğruluğu  74.13
  FP32                         epoch  6/20  son kayıp 0.5289  test doğruluğu  77.28
  FP32                         epoch  7/20  son kayıp 0.5990  test doğruluğu  78.98
  FP32                         epoch  8/20  son kayıp 0.6063  test doğruluğu  82.16
  FP32                         epoch  9/20  son kayıp 0.4640  test doğruluğu  80.91
  FP32                         epoch 10/20  son kayıp 0.5034  test doğruluğu  83.48
  FP32                         epoch 11/20  son kayıp 0.3367  test doğruluğu  82.67
  FP32                         epoch 12/20  son kayıp 0.3619  test doğruluğu  81.85
  FP32                         epoch 13/20  son kayıp 0.4806  test doğruluğu  85.13
  FP32                         epoch 14/20  son kayıp 0.3321  test doğruluğu  85.07
  FP32                         epoch 15/20  son kayıp 0.3320  test doğruluğu  86.20
  FP32                         epoch 16/20  son kayıp 0.3405  test doğruluğu  86.51
  FP32                         epoch 17/20  son kayıp 0.3702  test doğruluğu  87.35
  FP32                         epoch 18/20  son kayıp 0.2071  test doğruluğu  87.64
  FP32                         epoch 19/20  son kayıp 0.2792  test doğruluğu  87.80
  FP32                         epoch 20/20  son kayıp 0.2213  test doğruluğu  87.85
  FP32 süre 44.7 s

=== 8. Katlanmış ağırlıkta kanal aralığı oranı max_c(max|w|) / min_c(max|w|) ===
  blok  0 giriş 3x3     kanal   32  oran        4.6
  blok  1 derinlik 3x3  kanal   32  oran        8.1
  blok  2 nokta 1x1     kanal   64  oran        2.8
  blok  3 derinlik 3x3  kanal   64  oran        5.0
  blok  4 nokta 1x1     kanal  128  oran        3.3
  blok  5 derinlik 3x3  kanal  128  oran        6.5
  blok  6 nokta 1x1     kanal  128  oran        3.7
  blok  7 derinlik 3x3  kanal  128  oran        4.2
  blok  8 nokta 1x1     kanal  256  oran        3.3
  blok  9 derinlik 3x3  kanal  256  oran        5.2
  blok 10 nokta 1x1     kanal  256  oran        2.5

=== 9. PTQ (BN katlanmış, aktivasyon 8 bit, kalibrasyon 20 batch = 5000 görüntü) ===
  W8 kanal başına min-max      test doğruluğu  87.86
  W4 tensör başına min-max     test doğruluğu  73.15
  W4 kanal başına min-max      test doğruluğu  84.00
  W4 kanal başına MSE          test doğruluğu  83.60

=== 10. QAT (W4 kanal başına + A8), PTQ ile ilklendirilmiş, 4 epoch, kosinüs ===
  QAT STE lr=1e-3 (%1)         başlangıç (PTQ) test doğruluğu  84.00
  QAT STE lr=1e-3 (%1)         epoch  1/4  son kayıp 0.3355  test doğruluğu  86.75
  QAT STE lr=1e-3 (%1)         epoch 2 sonu: BN istatistikleri donduruldu
  QAT STE lr=1e-3 (%1)         epoch  2/4  son kayıp 0.2942  test doğruluğu  87.20
  QAT STE lr=1e-3 (%1)         epoch 3 sonu: gözlemciler donduruldu
  QAT STE lr=1e-3 (%1)         epoch  3/4  son kayıp 0.2804  test doğruluğu  87.38
  QAT STE lr=1e-3 (%1)         epoch  4/4  son kayıp 0.2855  test doğruluğu  87.60
  QAT STE lr=1e-3 (%1)         süre 18.7 s
  QAT STE lr=1e-2 (%10)        başlangıç (PTQ) test doğruluğu  84.00
  QAT STE lr=1e-2 (%10)        epoch  1/4  son kayıp 0.3620  test doğruluğu  83.65
  QAT STE lr=1e-2 (%10)        epoch 2 sonu: BN istatistikleri donduruldu
  QAT STE lr=1e-2 (%10)        epoch  2/4  son kayıp 0.3189  test doğruluğu  86.25
  QAT STE lr=1e-2 (%10)        epoch 3 sonu: gözlemciler donduruldu
  QAT STE lr=1e-2 (%10)        epoch  3/4  son kayıp 0.3730  test doğruluğu  86.02
  QAT STE lr=1e-2 (%10)        epoch  4/4  son kayıp 0.2941  test doğruluğu  86.73
  QAT STE lr=1e-2 (%10)        süre 18.4 s
  QAT STE lr=1e-4 (%0,1)       başlangıç (PTQ) test doğruluğu  84.00
  QAT STE lr=1e-4 (%0,1)       epoch  1/4  son kayıp 0.3499  test doğruluğu  86.88
  QAT STE lr=1e-4 (%0,1)       epoch 2 sonu: BN istatistikleri donduruldu
  QAT STE lr=1e-4 (%0,1)       epoch  2/4  son kayıp 0.2899  test doğruluğu  87.13
  QAT STE lr=1e-4 (%0,1)       epoch 3 sonu: gözlemciler donduruldu
  QAT STE lr=1e-4 (%0,1)       epoch  3/4  son kayıp 0.2786  test doğruluğu  87.13
  QAT STE lr=1e-4 (%0,1)       epoch  4/4  son kayıp 0.2830  test doğruluğu  87.11
  QAT STE lr=1e-4 (%0,1)       süre 19.9 s
  QAT LSQ lr=1e-3 (%1)         başlangıç (PTQ) test doğruluğu  83.60
  QAT LSQ lr=1e-3 (%1)         epoch  1/4  son kayıp 0.3412  test doğruluğu  86.11
  QAT LSQ lr=1e-3 (%1)         epoch 2 sonu: BN istatistikleri donduruldu
  QAT LSQ lr=1e-3 (%1)         epoch  2/4  son kayıp 0.3249  test doğruluğu  86.44
  QAT LSQ lr=1e-3 (%1)         epoch 3 sonu: gözlemciler donduruldu
  QAT LSQ lr=1e-3 (%1)         epoch  3/4  son kayıp 0.2981  test doğruluğu  87.09
  QAT LSQ lr=1e-3 (%1)         epoch  4/4  son kayıp 0.2796  test doğruluğu  87.31
  QAT LSQ lr=1e-3 (%1)         süre 19.7 s
  QAT STE, dondurma yok        başlangıç (PTQ) test doğruluğu  84.00
  QAT STE, dondurma yok        epoch  1/4  son kayıp 0.3356  test doğruluğu  87.35
  QAT STE, dondurma yok        epoch  2/4  son kayıp 0.2927  test doğruluğu  85.34
  QAT STE, dondurma yok        epoch  3/4  son kayıp 0.2738  test doğruluğu  87.52
  QAT STE, dondurma yok        epoch  4/4  son kayıp 0.2731  test doğruluğu  87.49
  QAT STE, dondurma yok        süre 26.5 s

=== 11. PT2E QAT (torchao): 4 bit kanal başına ağırlık, 8 bit aktivasyon ===
  torchao 0.18.0
  hazırlanan graf: {'sahte nicemleme düğümü': 33, 'batch_norm (eğitim)': 11}
  PT2E QAT                     başlangıç (PTQ) test doğruluğu  84.00
  PT2E QAT                     epoch  1/4  son kayıp 0.3360  test doğruluğu  87.26
  PT2E: epoch 2 sonu: batch_norm düğümleri eğitim=False (BN donduruldu)
  PT2E QAT                     epoch  2/4  son kayıp 0.2974  test doğruluğu  86.90
  PT2E: epoch 3 sonu: disable_observer
  PT2E QAT                     epoch  3/4  son kayıp 0.3003  test doğruluğu  86.96
  PT2E QAT                     epoch  4/4  son kayıp 0.2814  test doğruluğu  87.43
  süre 40.6 s
  convert_pt2e sonrası Q/DQ işlemleri: {'quantize_per_tensor': 22, 'dequantize_per_tensor': 22, 'dequantize_per_channel': 11}
  dönüştürülmüş model test doğruluğu  87.43; sahte nicemlemeli modelle logit farkı 7.06e-02

=== 12. Özet (test: 10 000 görüntü) ===
  yöntem                          doğruluk  FP32 farkı  std. hata
  FP32                               87.85        0.00       0.33
  PTQ W8 kanal başına min-max        87.86        0.01       0.33
  PTQ W4 tensör başına min-max       73.15      -14.70       0.44
  PTQ W4 kanal başına min-max        84.00       -3.85       0.37
  PTQ W4 kanal başına MSE            83.60       -4.25       0.37
  QAT STE lr=1e-3 (%1)               87.60       -0.25       0.33
  QAT STE lr=1e-2 (%10)              86.73       -1.12       0.34
  QAT STE lr=1e-4 (%0,1)             87.11       -0.74       0.34
  QAT LSQ lr=1e-3 (%1)               87.31       -0.54       0.33
  QAT STE, dondurma yok              87.49       -0.36       0.33
  PT2E QAT (dönüştürülmüş)           87.43       -0.42       0.33
  en iyi W4 PTQ 84.00 -> en iyi QAT (QAT STE lr=1e-3 (%1)) 87.60: fark +3.60 puan, farkın std. hatası (bağımsız varsayımıyla) 0.49
  şekil yazıldı: 0008_qat_egri.png

toplam süre 236 s, tepe GPU belleği 2085 MiB
```

#### Çıktıyı oku

Aşağıdaki her sayı yukarıdaki çıktıdan gelir.

- **Elle örnek (1. bölüm).** *w* = 0,37: *w*/*s* = 3,7, *q* = 4, *ŵ* = 0,4, *y* = 0,8, *L* = 0,02. ∂*L*/∂*ŵ* = −0,4 ve STE ile ∂*L*/∂*w* = −0,4; ∂*L*/∂*s* = −0,12; bir SGD adımı (*η* = 0,1) *w*'yu 0,41'e taşır. *w* = 0,93: *w*/*s* = 9,3, kırpılır (*q* = 7, *ŵ* = 0,7); STE gradyanı 0, ölçek gradyanı 0,8·7 = 5,6; *w* yerinde kalır (0,93), yalnız *s* hareket eder.
- **Yerleşik işlemle karşılaştırma (2. bölüm).** İleri geçiş ve ∂*L*/∂*x* farkı tam 0. Tensör başına ∂*L*/∂*s*: bizim 10,777107, PyTorch 10,777115 (float32 yuvarlama farkı, 8·10⁻⁶). Kanal başına en büyük ölçek gradyanı farkı 3,22·10⁻⁶. Eşikler (ileri < 10⁻⁵, ölçek < 10⁻⁴) geçti.
- **`gradcheck` (3. bölüm).** Sahte nicemleme için `False`: sayısal türev basamak içinde 0, STE 1 verir. Basamak sınırında (*x*/*s* = 2,5) sayısal türev 50 000 (= *s*/(2*ε*)). Kırpma vekili clamp(*x*) için `True` ve STE türevi vekil türeviyle aynı. Ölçekte: sayısal ∂*x̂*/∂*s* = 4,0 (= *q*), LSQ 0,3 (= *q* − *x*/*s* = 4 − 3,7); `gradcheck` yine `False`. Bu, Hata 4'ün ve Sınav Soru 2'nin sayılarıdır.
- **STE yanlılığı (4. bölüm).** *g*(*v*) = (*v* − 0,3)², *s* = 0,25. Yumuşatılmış kaybın türevi ile STE türevi arasındaki fark her satırda ±0,25 = ±*s*; işareti *x*/*s* − ⌊*x*/*s*⌉'in işaretidir. *s* sign(*x*/*s* − ⌊*x*/*s*⌉) tahmininden en büyük sapma 2,6·10⁻¹³.
- **BN katlama (6. bölüm).** Eğitim kipinde katlama ve düzeltme, Conv+BN(train) ile en büyük farkı 3,34·10⁻⁶ verir; `running_mean` farkı 0. Çıkarım kipinde ve dondurulmuş eğitim kipinde fark 1,43·10⁻⁶. 4 bit nicemli blok ile tek evrişim farkı 0; `W_q/s` tamsayı ve aralık [−7, 7]. Eşik 10⁻⁴ geçti.
- **FP32 (7. bölüm).** 136 778 parametreli ağ 20 epoch'ta %87,85 test doğruluğuna ulaşır (standart hata 0,33 puan); 44,7 s.
- **Kanal aralığı oranı (8. bölüm).** Katlanmış ağırlıkta `max_c (max |w|)/min_c (max |w|)`: derinlik 3×3 bloklarda 4,2-8,1; nokta 1×1 bloklarda 2,5-3,7; giriş bloğunda 4,6. En büyük oran 8,1 (blok 1). Tensör başına nicemlemede ölçeği en geniş kanal belirler; oran 8,1 ise en dar kanalın en büyük ağırlığı yalnız 7/8,1 ≈ 0,86 basamağa düşer.
- **PTQ (9. bölüm).** W8 kanal başına: %87,86 (FP32'den 0,01 puan fazla; gürültü). W4 tensör başına %73,15; W4 kanal başına min-max %84,00; W4 kanal başına MSE %83,60. Tensör başına W4, kanal başına W4'ten 10,85 puan kötüdür; bu fark standart hatanın (0,37-0,44) çok üstündedir. Min-max ile MSE arasındaki 0,40 puan gürültü düzeyindedir.
- **QAT, öğrenme oranı (10. bölüm).** PTQ başlangıcı %84,00. STE 10⁻³ (%1): 87,60. STE 10⁻⁴ (%0,1): 87,11. STE 10⁻² (%10): ilk epoch'ta 83,65 ile PTQ'nun altına düşer (Hata 2'nin belirtisi), sonunda 86,73. %1 en iyisidir; ama %1 ile %0,1 arasındaki 0,49 puan, tek tohumla, standart hata (0,33) düzeyindedir.
- **STE ve LSQ, dondurma.** LSQ 10⁻³: başlangıç %83,60 (MSE ile ilklendi), son 87,31; STE'den 0,29 puan düşük: gürültü düzeyi, üstünlük iddia edilmez. Dondurmasız STE: 87,49, dondurmalıdan 0,11 puan düşük; ama dondurmasızda epoch 2'de 85,34'e iniş görülür (dondurmalıda 87,20), yani eğri daha oynaktır. Dondurmanın son sayıya etkisi bu denemede ölçülemez.
- **PT2E QAT (11. bölüm).** Hazırlanan grafta 33 sahte nicemleme düğümü ve 11 eğitim kipi `batch_norm` var. Son doğruluk %87,43; `convert_pt2e` sonrası doğruluk aynı (87,43), grafikte 22 `quantize_per_tensor`, 22 `dequantize_per_tensor`, 11 `dequantize_per_channel`. Sahte nicemlemeli modelle logit farkı 7,06·10⁻². Elle yazdığımız QAT (STE, 87,60) ile fark 0,17 puan: gürültü.
- **Özet (12. bölüm).** En iyi W4 PTQ %84,00; en iyi QAT %87,60; fark +3,60 puan, farkın standart hatası 0,49; yani yaklaşık 7 standart hata. QAT, FP32'ye 0,25 puan yaklaşır (standart hata 0,33). Sonuç tek tohum ve tek küçük ağ içindir; yöntem sıralamaları (STE ile LSQ, dondurma, PT2E) için kanıt yetmez. Yalnız PTQ-QAT farkı ve tensör-kanal farkı gürültünün üstündedir.

![Sahte nicemleme, STE türevi ve LSQ ölçek türevi](gorsel/k3-sek-04.png)

*Şekil 4. Sol: 4 bit, *s* = 0,1 sahte nicemleme. Orta: gerçek türev (hemen her yerde 0) ve STE türevi (aralıkta 1, dışında 0). Sağ: ölçek türevi; gerçek türev *q*, LSQ aralıkta *q* − *x*/*s*, dışında *q*.*

![QAT epoch'larına göre test doğruluğu](gorsel/k3-sek-05.png)

*Şekil 5. PTQ başlangıcından (epoch 0) 4 QAT epoch'unda test doğruluğu. Noktalı çizgiler: FP32 (87,85) ve W4 kanal başına MSE PTQ (83,60). %10 öğrenme oranı ilk epoch'ta geriye gider; diğerleri 86-87,5 aralığına çıkar.*

### Sık yapılan hatalar

**Hata 1: QAT'ta BN'yi katlamadan bırakıp tensör başına nicemlemek.** Belirti: sahte nicemlemeli eğitim modeli iyi görünür; dağıtılan (BN katlanmış) model kötü çıkar. Neden: eğitimde nicemlenen *W*, çıkarımda nicemlenen *γW*/*σ*'dır; ağ yanlış gürültüye uyum sağlamıştır. Nagel §4.2 bu iki durumu sayar. Düzeltme: BN katlamayı eğitim grafiğinde benzet (Bölüm 6) ya da kanal başına nicemlemede BN ölçeğini kanal ölçeğine em (Nagel Denklem (41)).

**Hata 2: QAT'ı FP32 öğrenme oranıyla çalıştırmak.** Belirti: ilk epoch'ta doğruluk PTQ'nun da altına düşer; sonra yavaş toparlanır ya da hiç toparlanmaz. Neden: model zaten iyi bir minimumdadır; büyük adım onu oradan atar. Düzeltme: özgün başlangıç öğrenme oranının yaklaşık %1'iyle ve azalan çizelgeyle başla; özgün çizelgenin yaklaşık %10'u kadar eğit (Wu ve diğ. §6). Kodun 10. bölümü %0,1, %1 ve %10'u karşılaştırır.

**Hata 3: Gözlemcileri ve BN'yi hiç dondurmamak ya da test verisiyle güncellemek.** Belirti: değerlendirme doğruluğu epoch'tan epoch'a zıplar; dağıtılan modelin ölçekleri eğitimdekilerden farklıdır. Neden: gözlemci her ileri geçişte aralığı günceller; PyTorch'ta `eval()` gözlemciyi kapatmaz (gözlemci bayrağı ayrıdır). Test verisiyle güncellenen aralık sızıntıdır. Düzeltme: son epoch'larda `disable_observer` ve BN dondurma uygula; değerlendirme sırasında gözlemcileri kapat (kodda `dogruluk` ve `deg` fonksiyonları bunu yapar).

**Hata 4: gradcheck başarısız diye STE'yi "hatalı" sanmak.** Belirti: özel `autograd.Function` yazıp `gradcheck` çalıştırırsın; `False` döner. Neden: `gradcheck` analitik gradyanı sayısal türevle karşılaştırır. Sahte nicemlemenin sayısal türevi basamakta 0, sınırda *s*/(2*ε*)'dur; STE ise bilerek 1 verir. Düzeltme: STE'yi kırpma vekili clamp(*x*)'e karşı denetle (gradcheck onu geçer) ve yerleşik `torch.fake_quantize_per_tensor_affine` ile karşılaştır (kodun 2. ve 3. bölümü).

**Hata 5: Ölçek parametresini ağırlıkla aynı SGD öğrenme oranında öğrenmek.** Belirti: LSQ ölçekleri ilk yüz adımda büyük sıçramalar yapar; kayıp patlar ya da çok sayıda ağırlık kırpılır. Neden: ∂*L*/∂*s*, ölçeği paylaşan bütün elemanların toplamıdır. Düzeltme: SGD'de ölçeğin öğrenme oranını küçült (Nagel §4.4) ya da ölçekleri Adam gibi uyarlanabilir bir eniyileyiciyle öğren.

**Hata 6: QAT kazancını tek tohum ve tek sayıyla raporlamak.** Belirti: "QAT +0,4 puan" denir; tekrarında fark kaybolur. Neden: 10 000 örnekli testte standart hata 0,3-0,4 puandır; tohum değişkenliği buna eklenir. Düzeltme: FP32, PTQ, QAT'ı aynı tabloda, standart hata ve yapılandırmayla ver; küçük farklar için birkaç tohum çalıştır (Bölüm 8).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** 4 bit simetrik, *s* = 0,2, [−7, 7]. *w* = 1,55 ve ∂*L*/∂*ŵ* = 0,5. STE ile ∂*L*/∂*w* kaçtır?

a) 0,5, çünkü STE türevi her zaman 1'dir

b) 0,1, çünkü gradyan *s* ile çarpılır

c) 0, çünkü ⌊7,75⌉ = 8 aralık dışında kırpılır

d) 0,25, çünkü sınırda yarım gradyan geçer

**Soru 2.** *x* = 0,37, *s* = 0,1, kırpma yok. Sayısal türev ∂*x̂*/∂*s* = 4, LSQ türevi 0,3 çıkıyor. Hangisi doğru açıklamadır?

a) Kodda hata var; iki değer aynı olmalı

b) Gerçek türev *q* = 4'tür; LSQ, iç yuvarlamaya STE uygulayıp *x*/*s*'yi çıkarır: 4 − 3,7

c) Sayısal türev yanlıştır, çünkü *ε* çok küçüktür

d) LSQ türevi *q*² − *x*/*s* olmalıydı

**Soru 3.** Krishnamoorthi'nin düzeltmeli katlamasında ağırlık neden `γ/σ_B` yerine *γ*/*σ* (uzun dönem) ile ölçeklenir?

a) Hesap daha ucuz olduğu için; sonuç aynıdır

b) `σ_B` eğitimde hesaplanamadığı için

c) BN'nin eğitimde hiç batch istatistiği kullanmaması için

d) Nicem ağırlık batch'ten batch'e titremesin ve çıkarımdakiyle aynı olsun diye

**Soru 4.** FP32 modeli 90 epoch, başlangıç öğrenme oranı 0,1 ile eğitildi. Wu ve diğ. (2020) önerisine göre QAT için makul başlangıç ne olur?

a) Yaklaşık 9 epoch, öğrenme oranı 10⁻³'ten başlayıp azalan

b) 90 epoch, öğrenme oranı 0,1 sabit

c) 1 epoch, öğrenme oranı 0,1'den başlayıp azalan

d) 9 epoch, öğrenme oranı 1 (nicemleme gürültüsünü aşmak için)

**Soru 5.** PTQ %62,0, QAT %64,5 doğruluk; ikisi de 10 000 örnekli test kümesinde. Farkın standart hatası (bağımsızlık varsayımıyla) yaklaşık kaçtır?

a) 0,05 puan

b) 2,5 puan

c) 0,68 puan

d) 0,48 puan

### Kendin yap

1. **Öğrenilebilir sıfır noktası.** `SahteNicemle`'yi Nagel Denklem (39)-(40)'a göre genişlet: *z* gerçel parametre olsun ve ileri geçişte ⌊*z*⌉ kullanılsın. ∂*x̂*/∂*z*'yi türet ve kodla. 8 bit asimetrik bir tensörde `torch._fake_quantize_learnable_per_tensor_affine`'ın sıfır noktası gradyanıyla karşılaştır. **Cevap:**  *x̂* = *s*[clamp(⌊*x*/*s*⌉ + ⌊*z*⌉; *q*ₘᵢₙ, *q*ₘₐₓ) − ⌊*z*⌉]. Kırpılmayan bölgede *x̂* = *s*⌊*x*/*s*⌉; *z* sadeleşir, türev 0'dır. Kırpılan bölgede *x̂* = *s* (*q*ₘₐₓ − ⌊*z*⌉); ∂⌊*z*⌉/∂*z* ≈ 1 (STE) ile ∂*x̂*/∂*z* = −*s*. Kodda: `dz = -s * (~aralikta)`, sonra `(g * dz).sum_to_size(z.shape)`. PyTorch'un işlevi gradyanı ayrıca `grad_factor` ile çarpar; 1,0 ver. Karşılaştırmada float32 için 10⁻⁵ düzeyinde fark beklenir.
2. **Yanlılığı bitle ölç.** Kodun 4. bölümünü *s* = 2⁻ᵇ (*b* = 2, 4, 6, 8) ve *g*(*v*) = sin(3*v*) için tekrarla. Basamak içinde düzgün dağılmış 1000 *x* için |*F*′(*x*) − *g*′(*Q*(*x*))|'in ortalamasını *s*'ye karşı log-log çiz. Eğim kaçtır? **Cevap:**  Bölüm 4'e göre fark sign(*δ*) (*s*/2) *g*′′(*sk*) + *O*(*s*²). *g*′′ = −9 sin(3*v*) olduğundan ortalama mutlak fark yaklaşık `s/2·9 ortalama(|sin(3v)|)`'dir; *s* ile doğrusal. Log-log grafikte eğim 1 çıkar. 8 bitte sapma 2 bite göre 2⁶ = 64 kat küçüktür. Not: *F*'yi kodda olduğu gibi parçalı tam integralle hesapla; trapez kuralı basamaklı fonksiyonda türev için yeterince doğru değildir.
3. **Statik katlama ile düzeltmeli katlamayı karşılaştır.** `ConvBNReLU`'ya üçüncü bir kip ekle: QAT başında BN'yi *W*′ = *γW*/*σ*, *b*′ = *β* − *γμ*/*σ* ile tamamen katla ve BN'yi kaldır (Nagel §4.2 statik katlama). Aynı 4 epoch çizelgesiyle eğit; sonucu tablodaki STE satırıyla karşılaştır. **Cevap:**  Statik katlamada BN yoktur; eğitimde de çıkarım grafiği kullanılır, dondurulacak istatistik kalmaz. Kodda: `conv.weight`'i `w_kat` ile değiştir, ayrı bir `bias` parametresi ekle, `forward`'da yalnız `F.conv2d(x, wq(w), bias)`. Nagel Tablo 7'de ResNet-18 ve MobileNetV2 için statik katlama, çift ileri geçişle aynı ya da daha iyi sonuç verir; yakınsamış bir modelden başladığın için bu küçük CNN'de de farkın standart hata düzeyinde kalmasını bekle. Kayıp gürültüsü artarsa öğrenme oranını yarıya indir: BN'nin normalleştirme etkisi artık yoktur.

**Medium yazısı fikri.** Başlık: "Türevi sıfır olan bir fonksiyonla nasıl eğitim yapılır? Düz-geçiş tahmincisi ve 4 bit CNN". Üç şekil: (1) Şekil 1 gibi merdiven ve STE türevi; (2) Bölüm 4'teki "aynı basamak, iki farklı gerçek eğim" örneği; (3) `0008_qat_egri.png`: PTQ'dan başlayan QAT eğrileri ve FP32 çizgisi.

## Konu 4: FP16, FP8 ve INT8: doğruluk kaybı

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 (Aşama 3, Ders 0027): FP16 ve BF16'nın bit düzeni nedir? Hangisinin aralığı geniş, hangisinin duyarlığı yüksektir?

**Soru 2 (Ders 0006).** Simetrik INT8'de ölçek *s* nasıl seçilir ve yuvarlama hatasının varyansı nedir?

**Soru 3 (Ders 0007).** SQNR neyi ölçer ve max kalibrasyonu neyi seçer?

### Neden gerekli

Ders 0006-0008 tamsayı biçimleri işledi. Donanım bugün üç şey daha sunuyor: FP16/BF16 (zaten her yerde), FP8 (Ada, Hopper, Blackwell) ve 4 bitlik blok ölçekli kayan nokta (Blackwell). Hangisini seçeceğin doğruluk kaybına bağlıdır, doğruluk kaybı ise *hata dağılımının* şekline:

- **INT8 düzgün ızgaradır.** Mutlak hata en çok *s*/2'dir ve değerden bağımsızdır. *s* en büyük değerden gelir. Tek bir aykırı değer bütün tensörün hatasını büyütür.
- **FP8 logaritmik ızgaradır.** Göreli hata en çok 2⁻⁽ᵖ⁺¹⁾'dir ve değerden bağımsızdır. Büyük değerin mutlak hatası büyüktür, küçüğünki küçüktür. Aykırı değer küçük değerleri bozmaz.
- **FP16 aralık sınırı vardır.** En büyük değer 65504. Softmax öncesi büyük bir logit, ya da 2048 elemanlı bir iç çarpım bu sınırı aşabilir. Sonuç ∞ ve ardından NaN'dır. Doğruluk "azalmaz"; model çöker.

Bu ders dört soruya cevap verir: (1) hangi biçimde ne kadar hata var (kuram ve ölçüm); (2) o hata ağın çıktısına nasıl yansır (kosinüs, SQNR, top-1); (3) katmanlarda nasıl birikir; (4) hangi donanım hangi biçimi çalıştırır. Aşama sınırı: LLM'e özgü FP8 eğitimi (Transformer Engine) ve 4 bitli ağırlık yöntemleri (GPTQ, AWQ) Aşama 7'dedir. Bu derste CNN çıkarımı ve biçimlerin kendisi işlenir.

### Sezgi

Sayı doğrusunu bir cetvel gibi düşün. INT8 cetveli eşit aralıklı çentiklidir; çentik aralığı en büyük değere göre ayarlanır. FP8 cetveli ise ikili basamak (binade) başına aynı sayıda çentik koyar: [1, 2) aralığında 8 çentik (E4M3), [2, 4) aralığında yine 8, [4, 8) aralığında yine 8. Çentik aralığı her basamakta ikiye katlanır. Küçük değerler ince, büyük değerler kaba ölçülür; göreli hata sabit kalır.

Şekil 1 bunu 4 bitte gösterir; 8 bitte çentik sayısı çizilemeyecek kadar çoktur. Her iki ızgara da 0 ve yedi pozitif değer içerir ve en büyük değeri 6'ya oturtur.

![INT4 düzgün ızgara ve E2M1 logaritmik ızgara](gorsel/k4-sek-01.png)

*Şekil 1. Aynı 4 bit ve aynı en büyük değer (6) için iki ızgara. Üstte simetrik INT4 (*s* = 6/7): düzgün aralık. Altta E2M1: 0, 0,5, 1, 1,5, 2, 3, 4, 6. Küçük değerlerde FP ızgarası sıktır, büyük değerlerde seyrektir. Değerler kodun 4. bölümünün E2M1 listesinden gelir.*

İkinci sezgi bit düzenidir. FP8'in 8 biti iki yerde harcanabilir: üste (aralık) ya da mantise (duyarlık). E4M3 duyarlığı seçer, E5M2 aralığı seçer. İleri geçişte ağırlık ve aktivasyonun değerleri tensör ölçeğiyle zaten sıkıştırılabilir; duyarlık işe yarar. Geri geçişte gradyanlar çok geniş bir aralığa yayılır; makale bunun için E5M2'nin 32 basamaklık aralığını önerir (Micikevicius ve diğ., 2022, §3 ve §3.1).

![FP16, BF16, E4M3 ve E5M2 bit düzenleri](gorsel/k4-sek-02.png)

*Şekil 2. Bit düzenleri. Mavi: üs, yeşil: mantis, turuncu: işaret. E5M2, FP16'nın ilk 8 bitidir (aynı üs, mantisin yalnız ilk 2 biti); bu yüzden FP16 ile E5M2 arası dönüşüm kolaydır (Micikevicius ve diğ., 2022, §3).*

Üçüncü sezgi: ölçek bir "kaydırma"dır. Tensörü *s*'ye böleriz; böylece tensörün en büyük değeri biçimin en büyük değerine oturur. FP8'in aralığı INT8'den çok geniş olduğu için ölçekleme INT8'deki kadar kritik değildir, ama gereklidir: *σ* = 10⁻⁵ olan bir tensör E4M3'te tamamen sıfıra düşer (Bölüm 5).

### Matematik: adım adım

#### 1. İkili kayan nokta: değer formülü ve FP8 sabitlerinin türetilmesi

Bir biçim (*e*, *p*, *b*) üçlüsüyle verilir: *e* üs biti, *p* mantis biti, *b* üs yanlılığı. Bit alanları: işaret *S*, üs alanı *E* ∈ {0, …, 2ᵉ − 1}, mantis alanı *M* ∈ {0, …, 2ᵖ − 1}. IEEE 754 kuralları (Micikevicius ve diğ., 2022, §3):

![Formül: x = \begin{cases} (-1)^S\, 2^{E-b}\,\bigl(1 + M/2^p\bigr) & E \ne 0 \quad\text{(normal)} \\[2mm] (-1)^S\, 2^{1-b}\,\bigl(M/2^p\bigr) & E = 0 \quad\text{(altnormal)} \end{cases}](gorsel/k4-form-01.png)

![Türetme kartı: 1. İkili kayan nokta: değer formülü ve FP8 sabitlerinin türetilmesi](gorsel/k4-tur-01.png)

*Türetme kartı: İkili kayan nokta: değer formülü ve FP8 sabitlerinin türetilmesi (adımlar numaralı, sonuç kutusu en altta).*

#### 2. Yuvarlama hatası: göreli sınır ve altnormal bölgede mutlak sınır

Normal bölgede *x* ∈ [2ᴱ, 2ᴱ⁺¹) için komşu iki biçim değeri arasındaki adım Δ = 2ᴱ⁻ᵖ'dir (mantis *p* bit). En yakına yuvarlamada mutlak hata en çok Δ/2 = 2ᴱ⁻ᵖ⁻¹. Göreli hata:

![Formül: \frac{|x - \hat x|}{|x|} \le \frac{2^{E-p-1}}{2^E} = 2^{-(p+1)} =: u](gorsel/k4-form-02.png)

![Türetme kartı: 2. Yuvarlama hatası: göreli sınır ve altnormal bölgede mutlak sınır](gorsel/k4-tur-02.png)

*Türetme kartı: Yuvarlama hatası: göreli sınır ve altnormal bölgede mutlak sınır (adımlar numaralı).*

Karşılaştırma için INT8: mutlak hata en çok *s*/2 = *a*ₘₐₓ/254. Göreli hata *a*ₘₐₓ/(254|*x*|); |*x*| = *a*ₘₐₓ/100 için %39'a ulaşır. FP8'de bu |*x*|'te göreli sınır hâlâ *u* = 0,0625'tir (altnormale düşmedikçe).

**Doyma ve taşma.** Aralığı aşan değer iki şekilde ele alınır. Doyurmalı kipte en büyük değere kırpılır (Micikevicius ve diğ. §2: "values that overflow are saturated"). Doyurmasız kipte taşan değer E4M3'te NaN, E5M2'de ∞ olur (§2). PyTorch'un iki dönüşümü farklıdır; bu makinede ölçüldü: `.to(torch.float8_e4m3fn)` doyurur (450, 464, 470 ve 1 000 000 değerleri 448 oldu), `.to(torch.float8_e5m2)` doyurmaz (61440 ve 1 000 000 ∞ oldu; 57344 ve 61439 doydu: 61440 orta nokta olduğu için 57344 ile 2¹⁶ arasında çifte gider ve ∞'a yuvarlanır). Ayrıntı için "Sık yapılan hatalar"a bak.

#### 3. INT8 ve FP için SQNR kuramı

**INT8, Gauss tensör.** Hata düzgün dağılırsa 𝔼[*e*²] = *s*²/12, *s* = *a*ₘₐₓ/127. Sinyal gücü *σ*². *c* = *a*ₘₐₓ/*σ* tanımla:

![Formül: \mathrm{SQNR}_{INT8} = 10\log_{10}\frac{\sigma^2}{s^2/12} = 10\log_{10}\frac{12\cdot 127^2\,\sigma^2}{a_{max}^2} = 10\log_{10}\frac{12\cdot 127^2}{c^2}](gorsel/k4-form-03.png)

![Türetme kartı: 3. INT8 ve FP için SQNR kuramı](gorsel/k4-tur-03.png)

*Türetme kartı: INT8 ve FP için SQNR kuramı (adımlar numaralı).*

**FP, bölge içinde.** *x*'i *x* = *m*·2ᴱ, *m* ∈ [1, 2) yaz. Adım Δ = 2ᴱ⁻ᵖ; hata varyansı Δ²/12 = 2²ᴱ⁻²ᵖ/12; sinyal gücü *m*²2²ᴱ:

![Formül: \mathrm{SQNR}_{FP} = 10\log_{10}\frac{\mathbb{E}[m^2]\,2^{2E}}{2^{2E-2p}/12} = 10\log_{10}\bigl(12\cdot 4^{p}\;\mathbb{E}[m^2]\bigr)](gorsel/k4-form-04.png)

2²ᴱ sadeleşir: SQNR *ölçekten ve aralıktan bağımsızdır*, yalnız *p*'ye ve *m*'in dağılımına bağlıdır. Basamak içinde log-düzgün dağılım (yoğunluk 1/(*m* ln 2)) alırsak 𝔼[*m*²] = ∫₁² *m*²·(1/*m* ln 2) *dm* = (2² − 1)/2 ln 2 = 3/2 ln 2 = 2,1640.

![Türetme kartı: 3. INT8 ve FP için SQNR kuramı](gorsel/k4-tur-04.png)

*Türetme kartı: INT8 ve FP için SQNR kuramı (adımlar numaralı).*

**Başa baş noktası.** INT8, E4M3'ten iyidir ancak 12·127²/*c*² > 1662 ise: *c*² < 193 548/1662 = 116,5, yani *c* < 10,8. Gauss tensörde *a*ₘₐₓ/*σ* yaklaşık 5,35 (10⁶ örnek); INT8 kazanır (38,3 dB'ye karşı 31,5 dB). Aykırı değerli ya da ağır kuyruklu tensörde *c* > 10,8 olur ve E4M3 kazanır. Bu hesap kuramdır; çıktıda ayrı bir satır olarak yoktur, ama iki uç noktası (38,30 ve 17,45 dB) ölçülmüştür.

![Dört tensörde INT8, E4M3 ve E5M2 SQNR çubukları](gorsel/k4-sek-03.png)

*Şekil 3. Dört tensörde tensör başına ölçekli SQNR (dB): INT8 mavi, E4M3 turuncu, E5M2 yeşil. INT8, *c* arttıkça düşer; FP8 çubukları yaklaşık sabittir. Değerler kodun 3. bölümünün tablosundandır.*

> **Sonuç: hangi biçim ne zaman.** INT8 SQNR'ı *c* = *a*ₘₐₓ/*σ*'ya bağlıdır; FP8'in SQNR'ı ise *p*'ye bağlıdır ve neredeyse sabittir (E4M3 ≈ 32 dB, E5M2 ≈ 26 dB). *c* < 10,8 iken INT8, *c* > 10,8 iken E4M3 daha iyidir.

#### 4. Tensör başına ölçek, kanal başına ölçek ve gecikmeli ölçekleme

Ölçek *s*, tensörün en büyük mutlak değerini biçimin en büyük değerine oturtur (Micikevicius ve diğ. §2):

![Formül: s = \frac{a_{max}}{f_{max}}, \qquad \hat x = s\cdot \mathrm{FP8}(x/s), \qquad f_{max} = 448\ (\text{E4M3}),\ 57344\ (\text{E5M2})](gorsel/k4-form-05.png)

![Türetme kartı: 4. Tensör başına ölçek, kanal başına ölçek ve gecikmeli ölçekleme](gorsel/k4-tur-05.png)

*Türetme kartı: Tensör başına ölçek, kanal başına ölçek ve gecikmeli ölçekleme (adımlar numaralı).*

Gecikmeli ölçekleme Transformer Engine'in yöntemidir; Micikevicius ve diğ. (2022) ölçek seçiminin ayrıntısını kapsam dışı bırakır (§2: "heuristics ... beyond the scope") ve yalnız ilkeyi verir. Bu derste yöntem benzetimle gösterilir; ayrıntı için kaynak notunda birincil kaynak yoktur.

![Gecikmeli ölçekleme: sıçrama adımında doyma ve SQNR düşüşü](gorsel/k4-sek-04.png)

*Şekil 4. Gecikmeli ölçekleme (pencere 16). Solda adımın *a*ₘₐₓ'ı ile ölçeğin kullandığı *a*ₘₐₓ; sağda SQNR. 50. adımdaki sıçramada gecikmeli ölçek doyar (SQNR 17,72 dB); sonraki adımlarda ölçek büyük kalır.*

#### 5. Blok ölçekli 4 bit: E2M1, MXFP4, NVFP4

4 bitte tek tensör ölçeği yetmez: INT4'te 15 seviye vardır. Çare: tensörü küçük bloklara böl, her bloğa kendi ölçeğini ver. Eleman biçimi E2M1 (*e* = 2, *p* = 1, *b* = 1): pozitif değerler 0, 0,5, 1, 1,5, 2, 3, 4, 6. Çözüm (formül 1): *E* = 0 altnormal: 2⁰·*M*/2 ∈ {0; 0,5}; *E* = 1: 2⁰(1 + *M*/2) ∈ {1; 1,5}; *E* = 2: 2¹{1; 1,5} = {2; 3}; *E* = 3: 2²{1; 1,5} = {4; 6}. En büyük 6.

- **MXFP4** (OCP Microscaling): blok 32 eleman; blok ölçeği 8 bit, 2'nin kuvveti `X = 2^(⌊log_2 a_(max)⌋ - 2)` (2 = E2M1'in en büyük üssü). Eleman başına 4 + 8/32 = 4,25 bit.
- **NVFP4** (NVIDIA): blok 16 eleman; blok ölçeği E4M3 (8 bit), ayrıca tensör başına bir FP32 ölçek *s*ₜ = *a*ₘₐₓ/(6·448). Blok ölçeği `E4M3(a_(blok)/6/s_t)·s_t`. Eleman başına 4 + 8/16 = 4,5 bit (+ tensör başına 32 bit).

Fark: MXFP4 ölçeği yalnız 2'nin kuvvetidir; blok ölçeği en büyük değeri 6'ya tam oturtamaz (tek elemanı 6'nın üstüne taşabilir ve doyar; elle örnekte −7,4 → −6). NVFP4'ün E4M3 ölçeği 3 mantis bitine sahiptir; en büyük değer 6'ya yakın oturur. Kod, 2²⁰ elemanlı Gauss tensörde ve ResNet-50 ağırlığında şunu ölçtü: INT4 tensör başına 13,72 / 6,58 dB; INT4 blok 32: 20,27 / 20,14 dB; MXFP4: 18,79 / 18,60 dB; NVFP4: 20,44 / 20,19 dB; E4M3 tensör başına 31,54 / 31,53 dB. Not: MXFP4'ün INT4 blok 32'nin altında kalması, bu veride, 2'nin kuvveti ölçeğinin kaba oturmasıyla uyumludur (yorum; ayrıca bir deneyle ayrıştırılmadı). Bu iki biçimin birincil kaynakları (OCP MX belirtimi, NVIDIA NVFP4 belgesi) kaynak notunda yoktur; tanımlar kodun uyguladığı biçimdedir.

#### 6. FP16 taşması ve softmax

exp(*x*) FP16'da *x* > ln 65504 = 11,09 için ∞ olur. Softmax'ı elle `e^(z_i)/Σ e^(z_j)` yazarsan ∞/∞ = NaN çıkar.

![Türetme kartı: 6. FP16 taşması ve softmax](gorsel/k4-tur-06.png)

*Türetme kartı: FP16 taşması ve softmax (adımlar numaralı).*

#### 7. SQNR ile kosinüs benzerliği

Çıktı *y*, nicemlenmiş çıktı *ŷ* = *y* + *e*. Hata *e* sinyale dik varsayılırsa (*y*·*e* = 0; rastgele yuvarlama hatası için ortalamada doğru):

![Türetme kartı: 7. SQNR ile kosinüs benzerliği](gorsel/k4-tur-07.png)

*Türetme kartı: SQNR ile kosinüs benzerliği (adımlar numaralı).*

Anlam: her 10 dB, 1 − cos'u 10 kat küçültür. Kosinüs 0,9999 ise SQNR yaklaşık 37 dB'dir (1 − cos = 10⁻⁴ ⇒ SNR = 5000 ⇒ 37 dB). Kosinüs tek başına küçük hataları ayırt etmez: 0,9999 ile 0,99999 arası 10 dB'dir. SQNR'ı rapora ekle.

**Tespitte mAP.** Sınıflandırmada top-1 tek bir argmax'a bakar; küçük hata sınıfı çevirmedikçe görünmez. Tespitte (mAP@0,5 ve mAP@0,5:0,95) kutu koordinatı regresyonla, sınıf skoru sigmoid ile gelir; ikisi de çıktı tensörünün hatasına duyarlıdır ve mAP@0,5:0,95 sıkı IoU eşiklerinde kutu kaymasını da cezalandırır. Bu yüzden tespit modelinde top-1 yerine mAP kaybı, yanında çıktı tensörü kosinüsü ve SQNR raporlanır. Bu derste tespit modeli ölçülmedi (yalnız ResNet-50 sınıflandırma); mAP kaybı ölçümü Ders 0019'daki YOLO projesindedir.

#### 8. Katman başına hata birikimi

*L* katmanlı bir ağda *l*. katmanın nicemleme hatası çıktıya *e*ₗ olarak yansır. Bağımsız, sıfır ortalamalı ve çarpımsal olmayan (birinci mertebe) hatalar için varyanslar toplanır: ‖*e*‖² ≈ Σₗ ‖*e*ₗ‖². Her iki tarafı ‖*y*‖²'ye bölersek 1/SNRₜₒₚₗₐₘ ≈ Σₗ 1/SNRₗ:

![Formül: \mathrm{SQNR}_{toplam} \approx -10\log_{10}\sum_{l=1}^{L} 10^{-\mathrm{SQNR}_l/10}](gorsel/k4-form-06.png)

Tek katmanı nicemleyip geri kalanı FP32 bırakarak her SQNRₗ'yi ölç; sonra toplam öngörüyü tüm ağın ölçümüyle karşılaştır. ResNet-50'de 54 GEMM katmanı (53 evrişim + 1 tam bağlı) için: INT8 öngörü 29,27 dB, ölçülen 28,33 dB (fark −0,94 dB); E4M3 öngörü 22,16 dB, ölçülen 20,99 dB (fark −1,17 dB). Öngörü iyimserdir: hatalar tam bağımsız değildir (ardışık katmanlar önceki hatayı büyütür). Öngörünün işe yaradığı yer sıralamadır: en duyarlı katmanı bulur. INT8'de en duyarlı üçü: `layer1.0.downsample.0` (34,3 dB), `layer1.0.conv1` (38,6 dB), `layer2.0.downsample.0` (39,9 dB). E4M3'te ilk evrişim `conv1` (24,4 dB) en kötüdür.

![Blok çıkışlarında SQNR: INT8 ve E4M3, derinlik boyunca](gorsel/k4-sek-05.png)

*Şekil 5. Blok çıkışlarında SQNR (FP32'ye göre). SQNR derinlikle düşer, son bloklarda (yakın softmax) yeniden yükselir; kesikli çizgiler tek katman ölçümlerinden öngörülen logit SQNR'ıdır.*

#### 9. Hangi donanım hangi biçimi destekler

![Tablo](gorsel/k4-tab-01.png)

Bu makinede yalnız son satır doğrulandı: RTX 5070 Ti, hesap yeteneği sm\_120; `torch._scaled_mm` ile gerçek E4M3 × E4M3 matris çarpımı çalıştı (Bölüm 10). Diğer satırlar NVIDIA mimari belgelerinden genel bilgidir; kaynak notunda yoktur ve bu makinede denenmemiştir. Jetson Orin için pratik sonuç: FP8 yok; INT8 ya da FP16 ile çalış. Eski kuşakta FP8 verisi yine saklanabilir; ama matris çarpımı FP16'ya açılarak yapılır ve hız kazancı olmaz.

### Elle örnek

#### Örnek 1: E4M3 ve E5M2 yuvarlama, beş değer

Her değer için basamağı bul, adımı yaz, yuvarla.

![Türetme kartı: Örnek 1: E4M3 ve E5M2 yuvarlama, beş değer](gorsel/k4-tur-08.png)

*Türetme kartı: Örnek 1: E4M3 ve E5M2 yuvarlama, beş değer (adımlar numaralı).*

Kod (Bölüm 2) bu beş çifti basar ve hepsi elle sonuçla aynıdır. Aynı bölümdeki ek örnek: *x* = 200 E4M3'te iki komşuya 192 ve 208 eşit uzaktır; "en yakın çift" kuralı mantis alanı çift olanı seçer: 192.

#### Örnek 2: aynı vektör, INT8 ve E4M3, aykırı değerle

*v* = [0,02; −1,5; 3,1; 120], *a*ₘₐₓ = 120. Sinyal enerjisi ‖*v*‖² = 0,0004 + 2,25 + 9,61 + 14400 = 14411,86.

**INT8.**

![Türetme kartı: Örnek 2: aynı vektör, INT8 ve E4M3, aykırı değerle](gorsel/k4-tur-09.png)

*Türetme kartı: Örnek 2: aynı vektör, INT8 ve E4M3, aykırı değerle (adımlar numaralı).*

**E4M3.**

![Türetme kartı: Örnek 2: aynı vektör, INT8 ve E4M3, aykırı değerle](gorsel/k4-tur-10.png)

*Türetme kartı: Örnek 2: aynı vektör, INT8 ve E4M3, aykırı değerle (adımlar numaralı).*

Aykırı değer (120) ölçeği büyüttü. INT8 küçük üç değeri kaba bir ızgaraya zorladı (0,02 sıfıra düştü); E4M3 onları göreli hata sınırında tuttu. SQNR farkı 12 dB. Dikkat: bu 4 elemanlı bir oyuncak örnektir; gerçek tensörde *c* ve SQNR yukarıdaki kuramla ilişkilidir.

#### Örnek 3: bir blok MXFP4 ve NVFP4

Blok (8 eleman; gerçek blok 32 ya da 16 olurdu): *x* = [0,1; −0,4; 0,9; 2,5; −3,7; 0,05; 1,2; −0,7], *a*ₘₐₓ = 3,7, ‖*x*‖² = 22,8525.

**MXFP4.**

![Türetme kartı: Örnek 3: bir blok MXFP4 ve NVFP4](gorsel/k4-tur-11.png)

*Türetme kartı: Örnek 3: bir blok MXFP4 ve NVFP4 (adımlar numaralı).*

**NVFP4** (tensör = bu blok, bu yüzden *s*ₜ = 3,7/(6·448) = 0,00137649).

![Türetme kartı: Örnek 3: bir blok MXFP4 ve NVFP4](gorsel/k4-tur-12.png)

*Türetme kartı: Örnek 3: bir blok MXFP4 ve NVFP4 (adımlar numaralı).*

### Kod: FP8 yuvarlama, SQNR, taşma ve ResNet-50 karşılaştırması

Dosya: `asama-8/kod/0009_fp8_int8_dogruluk.py`. Çalıştırma (GPU kuralı: tek GPU süreci ve bellek kapısı):

```
asama-8\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-8\.venv-gpu\Scripts\python.exe asama-8\kod\0009_fp8_int8_dogruluk.py
```

Ortam: Python 3.12, PyTorch 2.15.0+cu132, torchvision 0.29.2, NumPy 2.4.6, Matplotlib; GPU RTX 5070 Ti (sm\_120). Tohum sabit (0). Toplam süre 421 s; tepe GPU belleği ince ayarda 1995 MiB. ResNet-50 ağırlığı `IMAGENET1K_V1`'dir (ImageNet doğrulama kümesi bu makinede yok; doğruluk CIFAR-10'da ölçülür, aşağıda). Çıktı `asama-8/kod/cikti/0009_cikti.txt` dosyasına yazılır.

**Çekirdek işlev: `fp_yuvarla`.** *x* = *f*·2ᵘ, *f* ∈ [0,5, 1) (`np.frexp`); basamak *E* = *u* − 1; altnormalde *E* = 1 − *b* sabit; adım 2ᴱ⁻ᵖ; `np.rint` en yakın çifte yuvarlar.

```
def fp_yuvarla(x, bicim, doygun=True):
    """x'i verilen küçük kayan nokta biçimine en yakın-çift kuralıyla yuvarlar.

    Normal sayı: |x| = (1 + m/2^p) 2^E, adım 2^(E-p).
    Altnormal: üs E_min = 1 - yanlılık'ta sabit kalır, adım 2^(E_min - p).
    doygun=True: en büyük değeri aşan sonuç en büyük değere kırpılır (FP8 makalesi §2).
    doygun=False: aşan sonuç sonsuz olur (IEEE taşması).
    """
    e_bit, p, yanlilik, enbuyuk = bicim
    x = np.asarray(x, dtype=np.float64)
    isaret = np.sign(x)
    a = np.abs(x)
    _, us = np.frexp(a)                     # a = f * 2^us, f in [0.5, 1)
    E = (us - 1).astype(np.float64)         # a in [2^E, 2^(E+1))
    E = np.maximum(E, 1 - yanlilik)         # altnormal bölgede üs sabit
    adim = np.exp2(E - p)
    y = np.rint(a / adim) * adim            # np.rint: en yakına, eşitlikte çifte
    if doygun:
        y = np.minimum(y, enbuyuk)
    else:
        y = np.where(y > enbuyuk, np.inf, y)
    return isaret * y
```

Ölçekleme (Bölüm 4 formülü) ve blok ölçekli biçimler:

```
def fp8_olcekli(x, bicim, amax):
    """Tensör başına ölçek s = amax / en_büyük; x^ = s * FP8(x / s)."""
    s = amax / bicim[3]
    return fp_yuvarla(x / s, bicim) * s
```

```
def mxfp4(x, blok=32):
    """OCP MX: ortak ölçek X = 2^(floor(log2 amax) - emax_eleman), emax(E2M1) = 2; eleman E2M1."""
    x = x.reshape(-1, blok)
    amax = np.abs(x).max(1, keepdims=True)
    us = np.floor(np.log2(np.where(amax > 0, amax, 1.0))) - 2
    X = np.exp2(us)
    return (fp_yuvarla(x / X, E2M1) * X).ravel(), X.ravel()


def nvfp4(x, blok=16):
    """NVFP4: blok ölçeği E4M3 = FP8(amax_blok / 6 / s_t), tensör ölçeği s_t = amax / (6 * 448)."""
    s_t = np.abs(x).max() / (6.0 * 448.0)
    x = x.reshape(-1, blok)
    amax = np.abs(x).max(1, keepdims=True)
    s_b = fp_yuvarla(amax / 6.0 / s_t, E4M3) * s_t
    s_b = np.where(s_b > 0, s_b, 1.0)
    return (fp_yuvarla(x / s_b, E2M1) * s_b).ravel(), s_b.ravel()
```

**Fonksiyonlar, satır satır.**

- `fp8_coz(bayt, bicim, ad)`: bit alanlarını ayırır (`s`, `e`, `m`); E4M3'te *S*.1111.111 NaN; E5M2'de üs hepsi 1 ise *m* = 0 sonsuz, aksi NaN; `e == 0` altnormal; aksi normal. Bölüm 1'in formülü.
- `int_nicemle(x, bit, amax)`: *s* = *a*ₘₐₓ/(2ᵇ⁻¹ − 1), `clip(rint(x/s))`, *s* *q*. Ders 0006'nın simetrik nicemleyicisi.
- `sqnr_db`, `kosinus`: float64 ile SQNR ve kosinüs; hata sıfırsa SQNR ∞.
- Bölüm 2: 256 deseni çözüp `torch.float8_*` ile karşılaştırır; 10⁶ rastgele değeri ve her iki biçimde bütün orta noktaları (125 ve 122 adet) yuvarlar; aralık dışı davranışı yazdırır.
- Bölüm 3: log-düzgün, Gauss, aykırılı Gauss ve ResNet-50 `layer3.0.conv2` ağırlığında INT8, E4M3, E5M2 SQNR; kuramla fark eşikleri (0,1 dB; 0,3 dB). Şekil `0009_hata_dagilimi.png`.
- Bölüm 4-5: blok ölçekli biçimler; ölçeksiz, ölçekli, gecikmeli ölçekleme.
- Bölüm 6: FP16 taşma örnekleri, üç çözüm (kayma, FP32 son katman, girdi ölçekleme) ve autocast denetimi.
- Bölüm 8: `ince_ayar` ImageNet ağırlıklı ResNet-50'nin `fc`'sini 10 sınıfa çevirir, CIFAR-10 eğitim kümesinde 2 epoch (görüntüler 32'den 128 piksele büyütülür; SGD, OneCycle) ince ayar yapar. `kalibre_et`: her GEMM girdisinin *a*ₘₐₓ'ı (1024 eğitim görüntüsü, max yöntemi). `nicemle_kur`: benzetimli W8A8 (aktivasyon tensör başına, ağırlık çıkış kanalı başına; hesap FP32). `t_fp8`: `(x/s).to(float8).float()*s`.
- Bölüm 9: blok çıkışlarında SQNR ve tek katman nicemlemeden öngörü. Bölüm 10: `torch._scaled_mm` gerçek donanım FP8 GEMM'i ile benzetim farkı.

**Çıktı** (`0009_cikti.txt`, birebir). Ortam ve FP8 biçimleri (Bölüm 1-2):

```
Python 3.12.10, torch 2.15.0+cu132, torchvision 0.29.2+cu132, numpy 2.4.6
GPU: NVIDIA GeForce RTX 5070 Ti, hesap yeteneği sm_120
float8 türleri: torch.float8_e4m3fn, torch.float8_e5m2; float4_e2m1fn_x2 var mı: True
```

```
E4M3: yanlılık 7, en büyük 448 (formül 448), en küçük normal 0.015625 = 2^-6, en küçük altnormal 0.00195312 = 2^-9
      NaN deseni sayısı 2, sonsuz 0, sonlu değer 254 (iki sıfır dahil), pozitif farklı değer 126
      1'in hemen üstü 1.125  (ulp(1) = 2^-3 = 0.125), göreli yuvarlama sınırı u = 2^-4 = 0.0625
      dinamik aralık en_büyük / en_küçük_altnormal = 229376 (2 tabanında 17.807 ikili basamak)
  [GEÇTİ] E4M3 256 desen çözümü PyTorch ile aynı (uyuşmayan sayısı): 0 <= 0
  [GEÇTİ] E4M3 10^6 değerde yuvarlama PyTorch ile farklı olan sayısı: 0 <= 0
  [GEÇTİ] E4M3 125 orta noktada (eşitlikte çifte) farklı olan sayısı: 0 <= 0
E5M2: yanlılık 15, en büyük 57344 (formül 57344), en küçük normal 6.10352e-05 = 2^-14, en küçük altnormal 1.52588e-05 = 2^-16
      NaN deseni sayısı 6, sonsuz 2, sonlu değer 248 (iki sıfır dahil), pozitif farklı değer 123
      1'in hemen üstü 1.25  (ulp(1) = 2^-2 = 0.25), göreli yuvarlama sınırı u = 2^-3 = 0.125
      dinamik aralık en_büyük / en_küçük_altnormal = 3.7581e+09 (2 tabanında 31.807 ikili basamak)
  [GEÇTİ] E5M2 256 desen çözümü PyTorch ile aynı (uyuşmayan sayısı): 0 <= 0
  [GEÇTİ] E5M2 10^6 değerde yuvarlama PyTorch ile farklı olan sayısı: 0 <= 0
  [GEÇTİ] E5M2 122 orta noktada (eşitlikte çifte) farklı olan sayısı: 0 <= 0
Aralık dışı: x = [450.0, 464.0, 470.0, 1000000.0, 57344.0, 61439.0, 61440.0, 1000000.0]
  torch E4M3 : [448.0, 448.0, 448.0, 448.0]
  torch E5M2 : [57344.0, 57344.0, inf, inf]
  bizim E4M3 (doygun): [448.0, 448.0, 448.0, 448.0]
  bizim E5M2 (IEEE)  : [57344.0, 57344.0, inf, inf]
Elle örnek değerleri:
  x=0.3      E4M3 -> 0.3125       E5M2 -> 0.3125      
  x=300      E4M3 -> 288          E5M2 -> 320         
  x=0.004    E4M3 -> 0.00390625   E5M2 -> 0.00390625  
  x=5.6      E4M3 -> 5.5          E5M2 -> 6           
  x=0.0001   E4M3 -> 0            E5M2 -> 0.000106812 
  v = [0.02, -1.5, 3.1, 120.0]
  INT8 s = 120/127 = 0.944882; v/s = [0.0212, -1.5875, 3.2808, 127.0]
       x^ = [0.0, -1.889764, 2.834646, 120.0], hata = [0.02, 0.389764, 0.265354, 0.0], SQNR = 48.109 dB
  E4M3 s = 120/448 = 0.267857; v/s = [0.0747, -5.6, 11.5733, 448.0]
       FP8(v/s) = [0.078125, -5.5, 12.0, 448.0]
       x^ = [0.020926, -1.473214, 3.214286, 120.0], hata = [-0.000926, -0.026786, -0.114286, 0.0], SQNR = 60.195 dB
```

INT8 ve FP8 SQNR, blok ölçekli 4 bit (Bölüm 3-4):

```
Kuram E4M3: 10 log10(12 * 4^3 * 2.1640) = 32.21 dB
Kuram E5M2: 10 log10(12 * 4^2 * 2.1640) = 26.19 dB
Gauss n=1000000: amax/sigma = c = 5.350; INT8 kuramı 10 log10(12*127^2/c^2) = 38.30 dB
Gauss + 10 aykırı (±60): INT8 kuramı (c=60) = 17.30 dB
tensör                                INT8 dB  E4M3 dB  E5M2 dB  (tensör başına, amax ölçeği)
log-düzgün [2^-4, 2^4]                  42.34    31.73    25.69
Gauss N(0,1)                            38.30    31.54    25.56
Gauss + 10 aykırı (±60)                 17.45    31.68    25.73
ResNet-50 layer3.0.conv2 ağırlığı       31.61    31.53    25.52
aynı ağırlık, kanal başına ölçek        37.47    31.59
log-düzgün, ölçek 1 (tam ikili basamaklar): E4M3 32.19 dB, E5M2 26.19 dB
  [GEÇTİ] log-düzgün (ölçek 1) E4M3 SQNR ile kuram farkı (dB): 0.0125474 <= 0.1
  [GEÇTİ] log-düzgün (ölçek 1) E5M2 SQNR ile kuram farkı (dB): 0.00221713 <= 0.1
  [GEÇTİ] Gauss'ta INT8 SQNR ile kuram farkı (dB): 0.00471082 <= 0.3
  [GEÇTİ] aykırı değer INT8'i E4M3'ün altına iter (E4M3 - INT8, dB): 14.2279 >= 5
Şekil: kod/cikti/0009_hata_dagilimi.png
```

```
E2M1 pozitif değerler: [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
Elle örnek blok (8 eleman): [0.1, -0.4, 0.9, 2.5, -3.7, 0.05, 1.2, -0.7]
  MXFP4: X = 0.5; x/X = [0.2, -0.8, 1.8, 5.0, -7.4, 0.1, 2.4, -1.4]
         E2M1 = [0.0, -1.0, 2.0, 4.0, -6.0, 0.0, 2.0, -1.5]; x^ = [0.0, -0.5, 1.0, 2.0, -3.0, 0.0, 1.0, -0.75]; SQNR 14.48 dB
  NVFP4: s_t = 0.00137649; amax/6/s_t = 448; blok ölçeği = 0.616667; x/s = [0.1622, -0.6486, 1.4595, 4.0541, -6.0, 0.0811, 1.9459, -1.1351]
         E2M1 = [0.0, -0.5, 1.5, 4.0, -6.0, 0.0, 2.0, -1.0]; x^ = [0.0, -0.30833333333333335, 0.925, 2.466666666666667, -3.7, 0.0, 1.2333333333333334, -0.6166666666666667]; SQNR 28.72 dB
tensör                       INT4 tensör INT4 blok32   MXFP4   NVFP4 E4M3 tensör
Gauss N(0,1), 2^20                 13.72       20.27   18.79   20.44       31.54
ResNet-50 layer3.0.conv2            6.58       20.14   18.60   20.19       31.53
Eleman başına bit: MXFP4 4 + 8/32 = 4.25; NVFP4 4 + 8/16 = 4.5 (+ tensör başına 32 bit)
```

Ölçekleme, FP16 taşması, kosinüs (Bölüm 5-7):

```
sigma=0.01   amax=  0.04732: ölçeksiz SQNR   24.95 dB (sıfıra düşen %  7.8, 448'i aşan % 0.0); ölçekli SQNR  31.57 dB
sigma=1e-05  amax= 4.38e-05: ölçeksiz SQNR    0.00 dB (sıfıra düşen %100.0, 448'i aşan % 0.0); ölçekli SQNR  31.54 dB
sigma=30     amax=      137: ölçeksiz SQNR   31.51 dB (sıfıra düşen %  0.0, 448'i aşan % 0.0); ölçekli SQNR  31.57 dB
Gecikmeli ölçekleme (pencere 16, 80 adım):
  sıçrama dışı ortalama SQNR: güncel 31.56 dB, gecikmeli 31.55 dB
  sıçrama adımı (t=50): amax 18.10, ölçeğin amax'ı 7.53, doyan değer %6.04, SQNR güncel 31.61 dB, gecikmeli 17.72 dB
  sıçramadan sonra (t=51..66) ölçek amax'ı 18.10; o adımlarda ortalama SQNR gecikmeli 31.54 dB
  pencere dolunca (t=67) ölçek amax'ı 8.36, SQNR 31.57 dB
Şekil: kod/cikti/0009_gecikmeli_olcek.png
```

```
FP16 en büyük 65504; ln(65504) = 11.0899
(a) logit [12, 10, 3], elle softmax FP16: exp = [inf, 22032.0, 20.078125] -> p = [nan, 0.0, 0.0]
    max çıkararak FP16: [0.88037109375, 0.11920166015625, 0.00010865926742553711]
    F.softmax FP16    : [0.880859375, 0.11920166015625, 0.00010865926742553711]
    FP32 başvuru      : [0.8807013630867004, 0.11918996274471283, 0.00010868717799894512]
(b) d=2048, h=6, w0=6: logit FP32 = [73728.0, 72499.1953125, 12288.0]
    logit FP16 = [inf, inf, 12288.0]  (36*2048 = 73728 > 65504)
    F.softmax(FP16 logit) = [nan, nan, nan]
    çözüm 1, son katman FP32: [1.0, 0.0, 0.0]
    çözüm 2, girdiyi 1/sqrt(d) ile ölçekle (FP16): logit [1629.0, 1601.0, 271.5]; softmax [1.0, 0.0, 0.0]
    autocast: logit dtype torch.float16, değer [inf, inf, 12288.0]; softmax dtype torch.float32
  [GEÇTİ] çözüm 1'de NaN sayısı: 0 <= 0
```

```
SNR 20 dB: ölçülen 1-cos = 4.983e-03; 1/sqrt(1+1/SNR) formülü 4.963e-03; 1/(2 SNR) = 5.000e-03
SNR 30 dB: ölçülen 1-cos = 5.006e-04; 1/sqrt(1+1/SNR) formülü 4.996e-04; 1/(2 SNR) = 5.000e-04
SNR 40 dB: ölçülen 1-cos = 5.022e-05; 1/sqrt(1+1/SNR) formülü 5.000e-05; 1/(2 SNR) = 5.000e-05
```

ResNet-50 karşılaştırması, hata birikimi, donanım FP8 (Bölüm 8-10):

```
Yöntem: torchvision resnet50 IMAGENET1K_V1 ağırlıkları; fc 10 sınıfa değiştirildi;
CIFAR-10 eğitim kümesinde 2 epoch ince ayar (32 -> 128 piksel büyütme, SGD, OneCycle).
  epoch 1: ortalama eğitim kaybı 0.4407, geçen 167 s
  epoch 2: ortalama eğitim kaybı 0.1495, geçen 334 s
Tepe GPU belleği (ince ayar): 1995 MiB
FP32 top-1: %95.67
Kalibrasyon: 54 GEMM katmanı, 1024 eğitim görüntüsü, max yöntemi
FP32 (başvuru)         top-1 % 95.67  Δ  +0.00  FP32 ile uyuşma %100.00  cos ort 1.000000 min 1.000000  SQNR    inf dB  NaN 0
FP16 (model.half)      top-1 % 95.67  Δ  +0.00  FP32 ile uyuşma % 99.99  cos ort 1.000000 min 0.999990  SQNR  61.66 dB  NaN 0
BF16 (model.bfloat16)  top-1 % 95.67  Δ  +0.00  FP32 ile uyuşma % 99.84  cos ort 0.999979 min 0.998579  SQNR  43.99 dB  NaN 0
W8A8 INT8 (benzetim)   top-1 % 95.74  Δ  +0.07  FP32 ile uyuşma % 99.30  cos ort 0.999176 min 0.974103  SQNR  28.06 dB  NaN 0
W8A8 E4M3 (benzetim)   top-1 % 95.43  Δ  -0.24  FP32 ile uyuşma % 98.62  cos ort 0.995982 min 0.738939  SQNR  21.19 dB  NaN 0
W8A8 E5M2 (benzetim)   top-1 % 93.44  Δ  -2.23  FP32 ile uyuşma % 95.66  cos ort nan min nan  SQNR    nan dB  NaN 1160
E4M3 ölçeksiz          top-1 % 95.61  Δ  -0.06  FP32 ile uyuşma % 98.65  cos ort 0.996278 min 0.816902  SQNR  21.54 dB  NaN 0
  [GEÇTİ] FP16 kosinüs ortalaması: 1 >= 0.9999
  [GEÇTİ] BF16 kosinüs ortalaması: 0.999979 >= 0.999
  [GEÇTİ] FP16 top-1 kaybı (puan): 0 <= 0.1
  [GEÇTİ] E4M3 top-1 kaybı (puan): 0.240004 <= 1
Tepe GPU belleği (değerlendirme): 1197 MiB
```

```
int8: blok çıkışı SQNR (dB): 27.8 24.1 19.8 19.5 19.2 18.3 18.2 18.1 18.3 18.3 18.2 17.9 17.6 17.9 19.0 21.2 28.3
e4m3: blok çıkışı SQNR (dB): 19.9 17.2 14.2 13.5 13.1 12.4 12.2 11.9 12.0 12.0 11.9 11.6 11.3 12.1 13.0 15.4 21.0
int8: 54 katman tek tek; en duyarlı 3: layer1.0.downsample.0 (34.3 dB), layer1.0.conv1 (38.6 dB), layer2.0.downsample.0 (39.9 dB)
int8: öngörü -10 log10(Σ 10^(-SQNR_l/10)) = 29.27 dB; ölçülen (hepsi birlikte) = 28.33 dB; fark -0.94 dB
  [GEÇTİ] int8 öngörü ile ölçüm farkı (dB, mutlak): 0.941151 <= 3
e4m3: 54 katman tek tek; en duyarlı 3: conv1 (24.4 dB), layer1.0.downsample.0 (29.3 dB), layer1.0.conv1 (36.7 dB)
e4m3: öngörü -10 log10(Σ 10^(-SQNR_l/10)) = 22.16 dB; ölçülen (hepsi birlikte) = 20.99 dB; fark -1.17 dB
  [GEÇTİ] e4m3 öngörü ile ölçüm farkı (dB, mutlak): 1.17308 <= 3
Şekil: kod/cikti/0009_katman_birikimi.png
```

```
_scaled_mm E4M3 x E4M3 -> FP32, şekil (256, 512)
  benzetimle en büyük göreli fark: 2.535e-07
  FP32 gerçek çarpıma göre SQNR: donanım 28.54 dB, benzetim 28.54 dB
  [GEÇTİ] donanım FP8 GEMM ile benzetim farkı (göreli): 2.53539e-07 <= 0.0001

Toplam süre 421 s; tepe GPU belleği 1197 MiB (son sıfırlamadan beri)
```

**Çıktıyı oku.**

- **FP32 başvuru:** CIFAR-10 test (10 000 görüntü) top-1 %95,67; standart hata √(0,9567·0,0433/10⁴) = 0,20 puan.
- **FP16:** top-1 aynı; FP32 ile tahmin uyuşması %99,99; kosinüs ortalaması 1,000000, en kötü örnek 0,999990; SQNR 61,66 dB. NaN yok.
- **BF16:** top-1 aynı; uyuşma %99,84; en kötü örnek kosinüsü 0,998579; SQNR 43,99 dB. FP16'dan 17,67 dB kötü. Kuram: 3 mantis biti ×6,02 = 18,06 dB. Mutlak SQNR değerleri kuramın (74,4 ve 56,3 dB) altındadır; çünkü hata katmanlarda birikir (Bölüm 8).
- **W8A8 INT8:** top-1 %95,74 (+0,07, standart hatanın çok altında); uyuşma %99,30; kosinüs ortalaması 0,999176; en kötü örnek 0,974103; SQNR 28,06 dB. INT8'in E4M3'ten iyi çıkması Bölüm 3'ün kuramıyla uyumludur (aktivasyonda ve kanal başına ağırlıkta *c* küçükse INT8 kazanır); bu ağda *c* ayrıca ölçülmedi.
- **W8A8 E4M3:** top-1 %95,43 (−0,24); uyuşma %98,62; kosinüs ortalaması 0,995982, en kötü örnek 0,738939; SQNR 21,19 dB. INT8'den 6,87 dB kötü. Kosinüs ortalaması 0,996'dır ama bir örnekte 0,74'e iner: ortalama bu kuyruğu gizler.
- **W8A8 E5M2:** top-1 %93,44 (−2,23); çıktıda 1160 NaN değeri var, bu yüzden kosinüs ve SQNR hesaplanamadı (`nan`). NaN'ın nedeni bu derste ayrıca ayrıştırılmadı. Bildiğimiz şu: PyTorch'un E5M2 dönüşümü doyurmaz (Bölüm 2 çıktısı: 61440 ve üstü ∞ olur), E4M3 dönüşümü doyurur ve E4M3 satırında NaN yoktur; kalibrasyon yalnız 1024 eğitim görüntüsünün *a*ₘₐₓ'ından gelir; test görüntülerinde bu sınır aşılırsa ∞ oluşur ve ardından NaN'a döner. Bu açıklama olasıdır, doğrulanmadı.
- **E4M3 ölçeksiz** (*s* = 1): top-1 %95,61, SQNR 21,54 dB; ölçekli (21,19 dB) ile aynı düzeyde. Bu ağda aktivasyonlar zaten E4M3 aralığındadır; Bölüm 5'in küçük *σ* tehlikesi burada görünmez. Bu, ölçeksiz kullanımın genel olarak güvenli olduğu anlamına gelmez.
- **Hata birikimi:** blok çıkışı SQNR'ı INT8'de 27,8 dB'den 17,6 dB'ye kadar iner, sonra son bloklarda 28,3 dB'ye çıkar (Şekil 5). Öngörü ile ölçüm farkı INT8'de −0,94 dB, E4M3'te −1,17 dB.
- **Donanım FP8:** `_scaled_mm` ile benzetim farkı 2,5·10⁻⁷ (göreli; eşik 10⁻⁴); FP32 gerçek çarpıma göre SQNR ikisinde de 28,54 dB. Yani bu GPU'da benzetim, donanımın sayısal sonucunu temsil eder.

Hız ölçümü bu derste yoktur: bu kod doğruluğu ölçer; FP8 ve INT8'in gecikmesi TensorRT derslerindedir (Ders 0014 ve sonrası).

![INT8 ve FP8 hata dağılımı: mutlak ve göreli hata](gorsel/k4-sek-06.png)

*Şekil 6. Aynı tensörde INT8 ve FP8 hata dağılımı (kodun 3. bölümü). INT8 mutlak hatası değerden bağımsızdır; FP8 göreli hatası basamak içinde sınırlıdır.*

### Sık yapılan hatalar

**Hata 1: İki FP8 dönüşümünün aynı taşma davranışı olduğunu sanmak.** Belirti: nicemlenmiş ağın çıktısında NaN ya da ∞ çıkar. Bu derste W8A8 E5M2'de 1160 NaN değeri ölçüldü; aynı kodda E4M3'te 0. Neden: PyTorch'ta `.to(torch.float8_e4m3fn)` doyurur (470 → 448), `.to(torch.float8_e5m2)` doyurmaz (61440 → inf; Bölüm 2 çıktısı). Micikevicius ve diğ. (§2) doyurmayı kural olarak tarif eder; hangi dönüşümün doyurduğunu sürüme bakarak sen denetlersin. Düzeltme: dönüşümden önce `x.clamp(-f_max, f_max)`; kalibrasyon verisi dışındaki görüntüde *a*ₘₐₓ aşılabileceği için bunu daima yap. NaN'ı top-1 ile yakalamak zordur (`argmax` NaN satırında bir sınıf döndürür); çıktıda `isnan` say.

**Hata 2: Ölçek olmadan FP8'e dökmek.** Belirti: küçük ölçekli tensörde (ağırlık, gradyan) çıktı sıfır ya da çok gürültülüdür. Neden: E4M3'te 2⁻¹⁰'dan küçük değer sıfır olur. *σ* = 10⁻⁵ için ölçeksiz SQNR 0,00 dB, %100 sıfır (Bölüm 5). Düzeltme: *s* = *a*ₘₐₓ/*f*ₘₐₓ kullan. Büyük tensörde de (*a*ₘₐₓ > 448) taşma vardır.

**Hata 3: INT8'i tek ölçekle aykırı değerli tensöre uygulamak.** Belirti: INT8 doğruluğu çöker, FP8 hâlâ iyidir. Neden: SQNR 10 log₁₀(12·127²/*c*²); *c* = *a*ₘₐₓ/*σ*. On aykırı değer (±60) SQNR'ı 38,30 dB'den 17,45 dB'ye indirdi; E4M3 31,68 dB'de kaldı. Düzeltme: kanal başına ölçek (ağırlık: 31,61 → 37,47 dB), kırpma eşiği seçimi (Ders 0007) ya da FP8.

**Hata 4: Logit'i FP16'da hesaplayıp softmax'ı FP32'ye "kurtarmak".** Belirti: `autocast` altında model bazen NaN verir; softmax FP32'dir, yine de NaN. Neden: taşma softmax'tan önce, FP16 matris çarpımının çıktısında olur (36·2048 = 73728 > 65504). Softmax'ta max çıkarmak sonsuzu kurtarmaz (∞ − ∞). Düzeltme: son katmanı FP32'de çalıştır ya da girdiyi 1/√*d* ile ölçekle.

**Hata 5: Yalnız ortalama kosinüse bakmak.** Belirti: ortalama kosinüs 0,996, "iyi" denir; bazı görüntüler yanlış sınıflanır. Neden: E4M3 satırında ortalama 0,995982, en kötü örnek 0,738939. Ortalama kuyruğu gizler. Düzeltme: ortalamanın yanında en küçük kosinüs, SQNR ve FP32 ile tahmin uyuşma oranını raporla; top-1 farkını standart hatayla karşılaştır (10 000 örnekte ≈ 0,2 puan).

**Hata 6: BF16'yı "kayıpsız FP16" saymak.** Belirti: BF16 çıkarımında kosinüs ortalaması 0,99998 kalır, ama en kötü örnek 0,9999'un altına düşer (0,998579). Neden: BF16'nın 7 mantis biti var; FP16'dan 3 bit az; SQNR yaklaşık 18 dB düşer (ölçüm: 61,66 dB'ye karşı 43,99 dB). Aralık geniştir, duyarlık değil. Düzeltme: çıkarımda aralık sorunu yoksa FP16 daha duyarlıdır; BF16'yı taşma riski olduğunda seç.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Gauss benzeri bir tensörde *a*ₘₐₓ/*σ* = 12. Tensör başına simetrik INT8 ile E4M3 (ölçekli) karşılaştırılırsa hangisi daha yüksek SQNR verir?

a) INT8: yaklaşık 34,8 dB, E4M3: 32,2 dB

b) E4M3: yaklaşık 32,2 dB, INT8: yaklaşık 31,3 dB

c) İkisi de aynı, çünkü ikisi de 8 bit

d) INT8: 38,3 dB, çünkü Gauss'ta *c* hep 5,35'tir

**Soru 2.** E4M3'te *x* = 200 nereye yuvarlanır?

a) 200, çünkü tam temsil edilir

b) 208, çünkü eşitlikte yukarı yuvarlanır

c) 192, çünkü *E* = 7 için adım 16'dır ve 200 tam orta noktadır; çift mantis (*M* = 4) seçilir

d) 196, çünkü adım 8'dir

**Soru 3.** Bir katmanın çıktı SQNR'ı 40 dB ölçüldü. Hata sinyale diktir. 1 − cos yaklaşık kaçtır?

a) 10⁻²

b) 10⁻⁴

c) 2·10⁻⁴

d) 5·10⁻⁵

**Soru 4.** Gecikmeli ölçeklemede (pencere 16) aktivasyon *a*ₘₐₓ'ı bir adımda 2,4 kat artıyor. Bu adımda ne olur ve sonrasında ne olur?

a) Fazla değerler biçimin en büyük değerine doyar; sonraki adımlarda ölçek yeni *a*ₘₐₓ'a uyar ve pencere dolana kadar geniş kalır

b) NaN çıkar, çünkü E4M3'te doyma yoktur

c) Hiçbir şey olmaz, çünkü FP8'in aralığı geniştir

d) Ölçek aynı adımda güncellenir, doyma olmaz

**Soru 5.** Blok boyutu 16, blok ölçeği 8 bit, eleman 4 bit. Tensör başına ölçeği yok sayarak eleman başına kaç bit gerekir? MXFP4 (blok 32, 8 bit ölçek) için aynı hesap?

a) 4,5 ve 4,5

b) 4,5 ve 4,25

c) 4,25 ve 4,5

d) 8,5 ve 4,25

### Kendin yap

1. **Altnormal bölge.** *x* = 0,003 ve *x* = 0,0009 değerlerini E4M3 ve E5M2'de elle yuvarla. Sonra `fp_yuvarla` ile doğrula. **Cevap:**  E4M3: 0,003 < 2⁻⁶, altnormal, adım 2⁻⁹ = 0,001953; 0,003/0,001953 = 1,536 → 2; *x̂* = 0,00390625. 0,0009 < 2⁻¹⁰ = 0,000977: sıfır. E5M2: 0,003 ∈ [2⁻⁹, 2⁻⁸), adım 2⁻¹¹ = 0,000488; 6,144 → 6; *x̂* = 0,0029297. 0,0009 ∈ [2⁻¹¹, 2⁻¹⁰), adım 2⁻¹³ = 0,000122; 7,373 → 7; *x̂* = 0,00085449. Kod aynı dört sayıyı verir. Ders: E5M2 küçük değeri korur (aralık), E4M3 ise 0'a atar.
2. **Gecikmeli ölçekleme, elle.** Pencere 4; geçmiş *a*ₘₐₓ değerleri [2; 3; 2; 2]; yeni adımda tensörün *a*ₘₐₓ'ı 6. E4M3 ve *f*ₘₐₓ = 448. Ölçek ve 6 değerinin sonucu nedir? Güncel ölçekle fark ne olur? **Cevap:**  Gecikmeli: *s* = 3/448 = 0,006696 (geçmişin en büyüğü 3). 6/*s* = 896 > 448: doyar, 448; *x̂* = 448·*s* = 3. Hata 6 − 3 = 3 (%50). Güncel ölçek: *s* = 6/448, 6/*s* = 448, *x̂* = 6; hata 0. Gecikmeli ölçeklemenin bedeli budur: ani artışta doyma. Tensörün çoğu değeri *a*ₘₐₓ'a yakın olmadığı için SQNR kaybı daha küçüktür (kodda sıçrama adımında %6 doyma, 31,61 dB'den 17,72 dB).
3. **Katman birikimi.** Dört katmanın tek tek SQNR'ı 30, 30, 27 ve 24 dB. Bağımsız hata varsayımıyla ağın toplam SQNR'ı kaçtır? Hangi katmanı 6 dB iyileştirmek en çok kazandırır? **Cevap:**  Ters SNR'lar: `10^(−3) + 10^(−3) + 10^(−2,7) + 10^(−2,4) = 0,001 + 0,001 + 0,001995 + 0,003981 = 0,007976`. Toplam = −10 log₁₀(0,007976) = 20,98 dB. 24 dB'lik katman ters SNR'a en çok katkı yapar (0,003981, toplamın yarısı). 6 dB iyileşirse 0,000996 olur; toplam 0,004991 yani 23,02 dB (kazanç 2,04 dB). 30 dB'lik bir katmanı 6 dB iyileştirmek yalnız 0,00075 kazandırır. Ders: en zayıf halkayı iyileştir; kodda bu, en duyarlı katmanları tek tek ölçmenin amacıdır.

**Medium yazısı fikri.** Başlık: "INT8 mi FP8 mi? Cevap tensörünün aykırı değerinde saklı". Üç şekil: (1) Şekil 1 gibi iki ızgara; (2) Şekil 3: biçime göre SQNR çubukları; (3) `0009_katman_birikimi.png`.

## Konu 5: Budama ve seyreklik

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 (Aşama 3, Ders 0023): Lottery ticket deneyinde (Frankle ve Carbin) hangi dört adım var ve hangi kontrol deneyi ilk ilklendirmenin önemini gösterir?

**Soru 2.** Soru 2 (Aşama 3, Ders 0021): BatchNorm'dan sonra bir evrişim filtresinin ölçeği çıktıyı neden değiştirmez?

**Soru 3 (Ders 0001 ve 0009).** Bir matris çarpımında sıfır ağırlıkları saklamak ya da atlamak ne zaman süreyi kısaltır?

### Neden gerekli

Eğitilmiş bir CNN'de ağırlıkların büyük bölümü sonuca çok az katkı verir. Bunları silmek modeli küçültür; ama "küçültmek" üç ayrı şeydir ve birbirine dönüşmez:

- **Parametre sayısı (depolama).** Sıfır ağırlıkları saklamamak depolamayı düşürür. Seyrek biçim (CSR, 2:4 üstverisi) indis bedeli getirir.
- **FLOP (işlem sayısı).** Yalnız çekirdek sıfırları atlarsa ya da tensör küçülürse düşer.
- **Gecikme (süre).** Donanımın bellek hiyerarşisine ve çekirdek verimine bağlıdır. FLOP'un düşmesi süreyi aynı oranda düşürmeyebilir; Bölüm 5 ölçümü bunu gösterir.

Üç tür budama bu üçlüyü farklı etkiler:

- **Yapısız (unstructured):** tek tek ağırlıklar. En yüksek doğruluk, en yüksek seyreklik (%90 ve üstü). Yoğun GPU çekirdeğinde hız kazancı yok.
- **Yapısal (structured):** kanal, filtre ya da blok. Tensör fiziksel olarak küçülür, her çekirdek hızlanır. Aynı doğruluk için daha az seyreklik.
- **Yarı yapısal (2:4):** her 4 ardışık ağırlıktan 2'si sıfır. Ampere'den beri tensör çekirdeği bu deseni 2 kat hızlı çarpabilir. Seyreklik sabit %50.

Karar sorusu mühendis için şudur: hedef bellek mi, FLOP mı, gecikme mi, ve hedef donanım hangi deseni hızlandırıyor? Bu ders her cevabı ölçümle verir. Aşama sınırı: öğrenci ağı eğitimi (damıtma) Ders 0011'de; LLM'ler için tek atış yöntemleri Aşama 7'dedir.

### Sezgi

**Büyüklük ölçütü.** Çıktıya *wx* katkı verir. Küçük |*w*| küçük katkıdır; silmek çıktıyı az bozar. Kalan bozulmayı ağın geri kalanı telafi edebilir: bu yüzden budamadan sonra yeniden eğitim (ince ayar) gelir.

**Bağımlılık.** Bir kanalı silmek yalnız o kanalı üreten evrişimi değil, onu tüketen her katmanı da etkiler. ResNet'te iş daha zordur: artık akış (residual stream) toplama ile birleştiği için bir kanal indisi birden çok katmanda aynı anda yaşar. Aşağıdaki şekil ResNet-18'in bir aşamasını gösterir.

![ResNet-18 artık akışında bağımlılık grubu: üreticiler ve tüketiciler](gorsel/k5-sek-01.png)

*Şekil 1. Bağımlılık grupları. Turuncu ve yeşil kutuların hepsi aynı kanal kümesini paylaşır; bir kanalı silmek için hepsinde (ve tüketicilerin girişinde) aynı indis silinmelidir. Mavi kutu yalnız blok içidir ve bağımsız budanır. Kodda 12 grup vardır: 8 iç, 4 akış.*

**Neden yapısız budama hızlanmaz.** %90 seyrek bir matris 4096 × 4096 yoğun çekirdekte yine 2·4096³ FLOP yapar. Seyrek çekirdek ise indis çözme ve düzensiz bellek erişimi yüzünden, düşük seyrekte yoğun GEMM'den çok yavaştır (Bölüm 7 ölçümü). Yarı yapısal 2:4 bu ikisinin arasındadır: desen sabit olduğu için donanım indisi ucuz çözer.

![Yapısız, 2:4 ve kanal budaması maskeleri](gorsel/k5-sek-02.png)

*Şekil 2. Üç budama deseni. Yapısız maske ağırlık başına karar verir; 2:4 maske yerel bir kısıt koyar; kanal maskesi bütün bir satırı (filtreyi) siler. Kısıt arttıkça aynı seyreklikte doğruluk düşer, uygulanabilir hız kazancı artar.*

### Matematik

Gösterim: *W* bir katmanın ağırlığı, *M* ∈ {0, 1} aynı şekilde maske, ⊙ eleman çarpımı, *s* = 1 − ‖*M*‖₀/*n* seyreklik (*n* ağırlık sayısı). Kaynaklar: Han ve diğ. (2015), arXiv 1506.02626 ("Learning both Weights and Connections", bundan sonra Han-A); Han ve diğ. (2015), arXiv 1510.00149 ("Deep Compression", Han-B); Frankle ve Carbin (2018), arXiv 1803.03635; Mishra ve diğ. (2021), arXiv 2104.08378.

#### 1. Büyüklük ölçütü neden doğru

![Türetme kartı: 1. Büyüklük ölçütü neden doğru](gorsel/k5-tur-01.png)

*Türetme kartı: Büyüklük ölçütü neden doğru (adımlar numaralı, sonuç kutusu en altta).*

#### 2. Eğit-buda-yeniden eğit (Han-A)

![Türetme kartı: 2. Eğit-buda-yeniden eğit (Han-A)](gorsel/k5-tur-02.png)

*Türetme kartı: Eğit-buda-yeniden eğit (Han-A) (adımlar numaralı).*

#### 3. Kademeli seyreklik çizelgesi

![Türetme kartı: 3. Kademeli seyreklik çizelgesi](gorsel/k5-tur-03.png)

*Türetme kartı: Kademeli seyreklik çizelgesi (adımlar numaralı).*

#### 4. Kanal budaması: bağımlılık ve eşdeğerlik

![Türetme kartı: 4. Kanal budaması: bağımlılık ve eşdeğerlik](gorsel/k5-tur-04.png)

*Türetme kartı: Kanal budaması: bağımlılık ve eşdeğerlik (adımlar numaralı, sonuç kutusu en altta).*

#### 5. Küresel ve katman başına budama

![Türetme kartı: 5. Küresel ve katman başına budama](gorsel/k5-tur-05.png)

*Türetme kartı: Küresel ve katman başına budama (adımlar numaralı).*

#### 6. Deep Compression (Han-B)

![Türetme kartı: 6. Deep Compression (Han-B)](gorsel/k5-tur-06.png)

*Türetme kartı: Deep Compression (Han-B) (adımlar numaralı).*

#### 7. Lottery ticket ve yeniden sarma

![Türetme kartı: 7. Lottery ticket ve yeniden sarma](gorsel/k5-tur-07.png)

*Türetme kartı: Lottery ticket ve yeniden sarma (adımlar numaralı).*

#### 8. 2:4 seyreklik: depolama ve hız sınırı

![Türetme kartı: 8. 2:4 seyreklik: depolama ve hız sınırı](gorsel/k5-tur-08.png)

*Türetme kartı: 2:4 seyreklik: depolama ve hız sınırı (adımlar numaralı, sonuç kutusu en altta).*

### Elle örnek

Aşağıdaki dokuz örneğin her ara sayısı kodun 1. bölümünde yeniden hesaplanır (aşağıdaki "Çıktı" bloğu).

**Örnek 1: yapısız ve 2:4 maske, korunan enerji.** `W = [[0,8; −0,7; 0,6; −0,5], [0,3; −0,02; 0,1; −0,04]]`. Hedef seyreklik %50: 8 ağırlıktan 4'ü silinir.

![Türetme kartı: ](gorsel/k5-tur-09.png)

*Türetme kartı:  (adımlar numaralı).*

**Örnek 2: filtre L1 ve *γ* ölçütü.** Üç 2×2 filtre: *F*₀ = [[0,5, −0,2], [0,1, 0,3]], *F*₁ = [[0,05, 0,1], [−0,05, 0]], *F*₂ = [[−0,4, 0,6], [0,2, −0,1]]. ‖*F*₀‖₁ = 1,1; ‖*F*₁‖₁ = 0,2; ‖*F*₂‖₁ = 1,3. L1'e göre en az önemli: filtre 1. |*γ*| = [0,9; 0,6; 0,02]: *γ* ölçütü kanal 2'yi seçer. İki ölçüt farklı kanalı işaret edebilir: filtre 2'nin L1'i büyük ama *γ*'sı 0,02; BN çıktıyı neredeyse sıfıra çarpıyor. Filtre 1'in L1'i küçük ama *γ* = 0,6: BN küçük bir filtreyi büyüterek telafi ediyor. İkisi de tam doğru değildir.

**Örnek 3: BN sızıntısı.** Filtre sıfır; BN: *γ* = 0,6, *β* = 0,4, *μ* = 0,1, *σ*² = 0,25, *ε* = 0. *c* = 0,6·(0 − 0,1)/√(0,25) + 0,4 = 0,6·(−0,2) + 0,4 = 0,28. ReLU sonrası 0,28. Yani sıfır filtre sıfır kanal değildir; kanalı yalnız filtreyi sıfırlayarak "silmek" ile fiziksel silmek farklı işlevlerdir.

**Örnek 4: ResNet-18 `layer1` bloğunda iç kanalların yarısı.** *C* = 64, *C*′ = 32, *k* = 3. conv1: 32·64·9 = 18432; bn1: *γ*, *β* için 2·32 = 64; conv2: 64·32·9 = 18432. Silinen toplam 36928. FLOP (girdi 224, *H* = *W* = 56): bir evrişim 2·56·56·64·64·9 = 231,2 M; iki evrişim 462,4 M. Sonra: conv1 2·3136·64·32·9 = 115,6 M, conv2 aynı: 231,2 M. Tam yarı.

**Örnek 5: kademeli çizelge.** *s*ᵢ = 0, `s_f = 0,9`, *n* = 4, *t*₀ = 0, Δ*t* = 1. *s*ₜ = 0,9 − 0,9(1 − *t*/4)³. *t* = 1: (0,75)³ = 0,421875, *s* = 0,9 − 0,3797 = 0,5203. *t* = 2: 0,5³ = 0,125, *s* = 0,7875. *t* = 3: 0,25³ = 0,015625, *s* = 0,8859. *t* = 4: 0,9. Kalanın budanan kesri: 0,5203; (0,7875 − 0,5203)/(1 − 0,5203) = 0,557; (0,8859 − 0,7875)/(1 − 0,7875) = 0,4632; (0,9 − 0,8859)/(1 − 0,8859) = 0,1233. Sabit oranda `p = 1 − 0,1^(1/4) = 1 − 0,5623 = 0,4377`. Küp çizelge ilk turda 0,52, son turda 0,12 budar; sabit oran hep 0,44.

**Örnek 6: Deep Compression Şekil 3.** 4×4 ağırlık `W=[[2,09; −0,98; 1,48; 0,09], [0,05; −0,14; −1,08; 2,12], [−0,91; 1,92; 0; −1,03], [1,87; 0; 1,53; 1,49]]`, *k* = 4 küme, doğrusal ilklendirme [min, max] = [−1,08; 2,12] aralığında. K-means yakınsayınca merkezler [−1,0; 0,0; 1,5; 2,0] (makalede 2,00; 1,50; 0,00; -1,00). İndis matrisi: [[3, 0, 2, 1], [1, 1, 0, 3], [0, 3, 1, 0], [3, 1, 2, 2]]. Gradyan matrisi *G* (makale Şekil 3) aynı indislere göre gruplanıp toplanır: merkez gradyanı [−0,03; 0,04; 0,02; 0,04] (ör. merkez 0'a bağlı dört konumun gradyanı −0,01; −0,02; −0,01; +0,01; toplam −0,03; merkez −1,0 − (−0,03) = −0,97); autograd aynı sonucu verir. *η* = 1 ile güncel merkezler [−0,97; −0,04; 1,48; 1,96] (Han-B Şekil 3 ile aynı). Sıkıştırma oranı: *n* = 16, *b* = 32, *k* = 4, log₂ 4 = 2: 512/(16·2 + 4·32) = 512/160 = 3,2.

**Örnek 7: Huffman.** Simge sayımı *A*: 8, *B*: 4, *C*: 2, *D*: 2 (16 simge). En az iki ağırlığı birleştir: *C* + *D* = 4; *B* + (*CD*) = 8; *A* + (*BCD*) = 16. Uzunluklar *A*: 1, *B*: 2, *C*: 3, *D*: 3. Toplam bit 8·1 + 4·2 + 2·3 + 2·3 = 28 (sabit 2 bitle 32). Ortalama 1,75 bit = entropi 0,5 + 0,5 + 0,375·2 = 1,75: olasılıklar 2⁻ⁱ olduğunda Huffman entropiye tam ulaşır. Han-B Şekil 3'ün indisleri (sayım 4, 5, 3, 4) neredeyse düzgündür: dört uzunluk da 2, toplam 32 bit, kazanç yok. Huffman ancak dağılım eğri olduğunda kazandırır.

**Örnek 8: göreli indis.** Sıfır olmayan konumlar [1, 4, 15], *b* = 3 (en büyük fark 2³ = 8). Önceki konum −1: fark 1 − (−1) = 2, 4 − 1 = 3, 15 − 4 = 11. 11 > 8: bir dolgu sıfırı (fark 8, değer yok), kalan 3. Akış: (2, değer), (3, değer), (8, dolgu), (3, değer). CSR karşılaştırması: 3 sıfır olmayan, 1 satır: 2·3 + 1 + 1 = 8 sayı.

**Örnek 9: 2:4 depolama ve Amdahl.** FP16: yoğun 64 bit, 2:4 36 bit, tasarruf 0,4375, üstveri payı 4/32 = 0,125. INT8: 32 ve 20 bit, tasarruf 0,375, üstveri 0,25. Amdahl: *f* = 0,8, *s* = 2: 1/(0,2 + 0,4) = 1,667; *s* = ∞ olsa bile 1/0,2 = 5. Katmanın 2 kat hızlanması modeli 2 kat hızlandırmaz.

### Kod: budama, kanal budaması, 2:4 ve Deep Compression

Dosya: `asama-8/kod/0010_budama_seyreklik.py`. Çalıştırma (GPU kuralı: tek GPU süreci ve bellek kapısı):

```
asama-8\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-8\.venv-gpu\Scripts\python.exe asama-8\kod\0010_budama_seyreklik.py
```

Ortam: Python 3.12, PyTorch 2.15.0+cu132, torchvision 0.29.2, TensorRT 11.5 (Python API), Matplotlib; GPU RTX 5070 Ti (sm\_120), canlı bir uygulamayla paylaşılır (gecikme ölçümleri bu yüzden gürültülüdür). Tohum sabittir (0). Veri: CIFAR-10 (50 000 eğitim görüntüsünün 45 000'i eğitim, 5 000'i doğrulama; 10 000 test), görüntüler 64 piksele büyütülür. Model: ImageNet ağırlıklı (`IMAGENET1K_V1`) ResNet-18, `fc` katmanı 10 sınıfa çevrilmiş. "Temel model" bu ağın 5 epoch ince ayarıdır. Toplam süre 4-9 dakika (GPU paylaşımına göre; son çalıştırma 4 dk 26 sn); tepe GPU belleği 2534 MiB. `--bolum 5` gibi bir bayrakla bölümler tek tek çalışır. Kararlar:

- Doğruluk farkı yorumu: 10 000 test örneğinde standart hata √(0,9·0,1/10⁴) = 0,003. Bundan küçük farklar (örneğin 0,9140 ve 0,9173) tek tohumla ayırt edilemez.
- Bütün conv ve `fc` ağırlıkları budanabilir (BN, yanlılık hariç): 11 172 032 ağırlık.
- Kanal budamasında ölçüt, hiçbir kesme yapılmadan özgün modelden hesaplanır (`kanal_secim`). Önceki bir denemede önem, kesme sırasında hesaplanıyordu; bir grubu kesmek, onu tüketen evrişimin L1 normunu da küçülttüğü için maskeli ve fiziksel ağlar farklı kanalları seçiyordu ve eşdeğerlik testi bu yüzden başarısız oluyordu.

**Çekirdek işlev 1: 2:4 maskesi ve kademeli çizelge.** Her ardışık 4 ağırlıkta mutlak değeri en küçük iki elemanı sil; çizelge Bölüm 3'teki küp biçimidir.

```
def iki_dort_maske(w):
    """Son eksende ardışık 4'lük gruplarda en büyük 2 mutlak değeri tut."""
    g = w.reshape(-1, 4)
    sil = g.abs().argsort(dim=1)[:, :2]                       # en küçük iki
    m = torch.ones_like(g, dtype=torch.bool)
    m.scatter_(1, sil, False)
    return m.reshape(w.shape)
```

```
def kubik(t, t0, n, dt, s_i, s_f):
    """Kademeli seyreklik: s_t = s_f + (s_i - s_f)(1 - (t - t0)/(n dt))^3."""
    tau = min(max((t - t0) / (n * dt), 0.0), 1.0)
    return s_f + (s_i - s_f) * (1 - tau) ** 3
```

**Çekirdek işlev 2: Deep Compression bileşenleri.** Bir boyutlu k-means (doğrusal ilklendirme), Huffman uzunlukları ve göreli indis (dolgu sıfırı).

```
def kmeans_1b(w, k, iterasyon=30):
    """1 boyutlu k-means, doğrusal ilklendirme (Deep Compression §3.2)."""
    c = torch.linspace(w.min().item(), w.max().item(), k, device=w.device, dtype=w.dtype)
    for _ in range(iterasyon):
        idx = (w[:, None] - c[None, :]).abs().argmin(1)
        top = torch.zeros(k, device=w.device, dtype=w.dtype).index_add_(0, idx, w)
        say = torch.zeros(k, device=w.device, dtype=w.dtype).index_add_(0, idx, torch.ones_like(w))
        c = torch.where(say > 0, top / say.clamp(min=1), c)     # boş küme merkezini koru
    idx = (w[:, None] - c[None, :]).abs().argmin(1)
    return c, idx
```

```
def huffman_uzunluk(sayim):
    """Huffman kod uzunlukları. sayim: {simge: adet}. Dönüş: {simge: bit}."""
    if len(sayim) == 1:
        return {s: 1 for s in sayim}
    yigin = [(n, i, [s]) for i, (s, n) in enumerate(sorted(sayim.items()))]
    heapq.heapify(yigin)
    uzunluk = {s: 0 for s in sayim}
    sira = len(yigin)
    while len(yigin) > 1:
        n1, _, s1 = heapq.heappop(yigin)      # en az iki ağırlığı birleştir
        n2, _, s2 = heapq.heappop(yigin)
        for s in s1 + s2:
            uzunluk[s] += 1                     # birleşen her yaprak bir düzey derinleşir
        heapq.heappush(yigin, (n1 + n2, sira, s1 + s2))
        sira += 1
    return uzunluk
```

```
def goreli_indis(konumlar, bit):
    """Deep Compression göreli indis: fark > 2^bit ise dolgu sıfırı ekle."""
    ust = 2 ** bit
    akis, onceki = [], -1
    for p in konumlar:
        d = p - onceki
        while d > ust:                 # sığmıyor: ust kadar ilerle, dolgu sıfırı yaz
            akis.append((ust, "dolgu"))
            d -= ust
        akis.append((d, "deger"))
        onceki = p
    return akis
```

**Çekirdek işlev 3: küresel büyüklük budaması.** `kthvalue` ile eşik; `prune.global_unstructured` ile maske karşılaştırması Bölüm 3'tedir.

```
def kuresel_maske(model, s):
    """Küresel büyüklük budaması: bütün budanabilir ağırlıkların en küçük s kesrini sil."""
    ps = budanabilir(model)
    tum = torch.cat([p.detach().abs().flatten() for _, p in ps])
    k = int(round(s * tum.numel()))
    if k == 0:
        return {ad: torch.ones_like(p) for ad, p in ps}
    esik = tum.kthvalue(k).values
    return {ad: (p.detach().abs() > esik).to(p.dtype) for ad, p in ps}
```

**Çekirdek işlev 4: kanal budaması.** `gruplar` ResNet-18'in 12 bağımlılık grubunu kurar (8 iç, 4 akış). `kanal_secim` önemi özgün modelden hesaplar; `grup_kes` üreticilerin çıkış kanalını (BN dahil) ve tüketicilerin giriş kanalını fiziksel siler; `grup_maskele` eşdeğerlik testi için silinecek kanalın filtresini, *γ*'yı ve *β*'yı sıfırlar.

```
def gruplar(m):
    """ResNet-18 (BasicBlock) bağımlılık grupları.
    Her grup: uretici = [(conv, bn)] (çıkış kanalı silinir), tuketici = [conv | linear] (giriş kanalı silinir)."""
    G = []
    asamalar = [m.layer1, m.layer2, m.layer3, m.layer4]
    for si, asama in enumerate(asamalar):
        for bi, blok in enumerate(asama):
            G.append(dict(ad=f"layer{si + 1}.{bi}.ic", tur="ic",
                          uretici=[(blok.conv1, blok.bn1)], tuketici=[blok.conv2]))
    for si, asama in enumerate(asamalar):
        if si == 0:
            uretici = [(m.conv1, m.bn1)]                     # gövde akışı = layer1 akışı (kısayol özdeş)
            tuketici = [asama[0].conv1]
        else:
            uretici = [(asama[0].downsample[0], asama[0].downsample[1])]
            tuketici = []
        uretici += [(b.conv2, b.bn2) for b in asama]
        tuketici += [asama[1].conv1]
        if si < 3:
            tuketici += [asamalar[si + 1][0].conv1, asamalar[si + 1][0].downsample[0]]
        else:
            tuketici += [m.fc]
        G.append(dict(ad=f"layer{si + 1}.akis", tur="akis", uretici=uretici, tuketici=tuketici))
    return G
```

```
def kanal_secim(m, oranlar, olcut="l1", tohum=0):
    """Her grup için tutulacak kanallar. Önem, HİÇBİR kesme yapılmadan, özgün modelden hesaplanır:
    kesme sırası seçimi değiştirmesin (bir grubu kesmek, onu tüketen evrişimin L1'ini küçültür)."""
    gen = torch.Generator().manual_seed(tohum)
    return {g["ad"]: tutulacak(g, oranlar[g["ad"]], olcut, gen)
            for g in gruplar(m) if oranlar.get(g["ad"], 0.0) > 0}
```

```
def grup_kes(grup, tut):
    """Kanalları fiziksel olarak sil (yerinde)."""
    for conv, bn in grup["uretici"]:
        conv.weight = nn.Parameter(conv.weight.data[tut].clone())
        conv.out_channels = len(tut)
        bn.weight = nn.Parameter(bn.weight.data[tut].clone())
        bn.bias = nn.Parameter(bn.bias.data[tut].clone())
        bn.running_mean = bn.running_mean[tut].clone()
        bn.running_var = bn.running_var[tut].clone()
        bn.num_features = len(tut)
    for t in grup["tuketici"]:
        t.weight = nn.Parameter(t.weight.data[:, tut].clone())
        if isinstance(t, nn.Conv2d):
            t.in_channels = len(tut)
        else:
            t.in_features = len(tut)
```

```
def grup_maskele(grup, tut, beta_da=True):
    """Fiziksel silme yerine sıfırlama: filtre (ve istenirse BN gamma, beta) sıfır."""
    C = grup["uretici"][0][0].out_channels
    sil = torch.ones(C, dtype=torch.bool, device=CIHAZ)
    sil[tut] = False
    with torch.no_grad():
        for conv, bn in grup["uretici"]:
            conv.weight[sil] = 0
            if beta_da:
                bn.weight[sil] = 0
                bn.bias[sil] = 0
```

**Çıktı** (`0010_cikti.txt`, birebir; süreler her çalıştırmada değişir). Bölüm 1: elle örnekler. Her satır Elle örnek bölümündeki bir sayıdır.

```
1. ELLE ÖRNEKLER
Ö1 eşik=0.30  yapısız maske=[[1, 1, 1, 1], [0, 0, 0, 0]]
   2:4 maske=[[1, 1, 0, 0], [1, 0, 1, 0]]
   korunan enerji: toplam=1.8420 yapısız=1.7400 (0.9446)  2:4=1.2300 (0.6678)
   yapısız: ölçülen E||e||^2=0.1022  formül ||W(1-M)||_F^2=0.1020
   2:4: ölçülen E||e||^2=0.6087  formül ||W(1-M)||_F^2=0.6120
Ö2 filtre L1=[1.1, 0.2, 1.3]  en küçük: filtre 1  |gamma|=[0.9, 0.6, 0.02]  en küçük: kanal 2
Ö3 sıfır filtrenin BN çıktısı = 0.28, ReLU sonrası = 0.28
Ö4 silinen parametre: conv1 18432 + bn1 64 + conv2 18432 = 36928
   FLOP conv1+conv2 (224 girdi, 56x56): önce 462.4 M, sonra 231.2 M
Ö5 s_t = [0.0, 0.5203, 0.7875, 0.8859, 0.9]  kalanın budanan kesri = [0.5203, 0.557, 0.4632, 0.1233]  sabit oran p = 0.4377
Ö6 merkezler: [-1.0, 0.0, 1.5, 2.0]  indis: [[3, 0, 2, 1], [1, 1, 0, 3], [0, 3, 1, 0], [3, 1, 2, 2]]
   merkez gradyanı elle: [-0.03, 0.04, 0.02, 0.04]  autograd: [-0.03, 0.04, 0.02, 0.04]  lr=1 sonrası: [-0.97, -0.04, 1.48, 1.96]
   sıkıştırma oranı r = nb/(n log2 k + kb) = 512/(32+128) = 3.20
Ö7 Huffman uzunlukları={'A': 1, 'B': 2, 'C': 3, 'D': 3}  toplam bit=28 (sabit 2 bit: 32)  ortalama=1.750  entropi=1.750
   Şekil 3 indisleri: sayım={0: 4, 1: 5, 2: 3, 3: 4} uzunluk={0: 2, 1: 2, 2: 2, 3: 2} toplam=32 bit
Ö8 konumlar [1, 4, 15], 3 bit: [(2, 'deger'), (3, 'deger'), (8, 'dolgu'), (3, 'deger')]
   CSR sayı adedi 2a+n+1 = 8
Ö9 FP16: 4 değer yoğun 64 bit, 2:4 36 bit, tasarruf 0.4375, üstveri payı 0.125
Ö9 INT8: 4 değer yoğun 32 bit, 2:4 20 bit, tasarruf 0.3750, üstveri payı 0.250
   Amdahl: f=0.8, s=2.0 -> toplam hızlanma 1.667
[bölüm 1: 0.0 s]
```

**Bölüm 2: veri ve temel model.** θ0 = ImageNet ağırlıkları + rastgele `fc`: rastgele tahmin düzeyi (0,1167). Beş epoch ince ayardan sonra test doğruluğu 0,9142.

```
2. VERİ VE TEMEL MODEL
eğitim (45000, 3, 32, 32), doğrulama (5000, 3, 32, 32), test (10000, 3, 32, 32); çözünürlük 64
θ0 (ince ayarsız) test doğruluğu: 0.1167
  epoch 1: doğrulama 0.7982
  epoch 2: doğrulama 0.8516
  epoch 3: doğrulama 0.8834
  epoch 4: doğrulama 0.9144
  epoch 5: doğrulama 0.9212
temel ince ayar 5 epoch: 11.8 s
temel model test doğruluğu: 0.9142  parametre: 11181642
[bölüm 2: 13.0 s]
```

**Bölüm 3: `torch.nn.utils.prune`.** Okunacak beş şey:

- `prune.l1_unstructured` parametreyi `weight_orig`'e taşır, `weight_mask` tamponunu ekler ve bir ileri-öncesi kancası (`L1Unstructured`) koyar; `weight` her ileri geçişte `weight_orig * weight_mask` olarak yeniden hesaplanır (satır 6-8). `prune.remove` maskeyi kalıcılaştırır ve kancayı kaldırır.
- `channels_last` bellek düzeninde `prune` hata verir (ağırlığı `.view(-1)` ile düzleştirir). Betik bu bölümde modeli `contiguous_format`'a çevirir.
- Kendi `kuresel_maske`'miz `prune.global_unstructured` ile aynı maskeyi üretir; yalnız *s* = 0,9'da 11 milyon elemanın *birinde* fark var (eşik değerinde eşitlik: `kthvalue` eşitleri atar, `topk` birini seçer). Bu bir hata değil, bağların çözümüdür.
- Küresel budama ince ayarsız doğruluğu çok daha iyi korur (%70'te 0,8959 ve 0,6988; %90'da 0,3928 ve 0,1005). Küresel eşik katman başına seyrekliği kendisi seçer: `conv1` %42, `layer4.1.conv2` %98 (Matematik 5).
- %90 budanmış modelin `state_dict` boyutu yoğunla aynıdır (44 765 128 bayt) ve gecikme aynıdır: sıfırlar yoğun tensörde yer tutar ve yoğun çekirdekte işlenir.

```
3. torch.nn.utils.prune
channels_last ağırlıkta prune hatası: view size is not compatible with input tensor's size and str
temel test doğruluğu 0.9142
parametreler: ['weight_orig']  tamponlar: ['weight_mask']
ileri-öncesi kancalar: ['L1Unstructured']
weight == weight_orig * weight_mask: True; seyreklik 0.5000
remove sonrası parametreler: ['weight']  tamponlar: []
s=0.30: küresel maske = kendi maskemiz: True (farklı eleman 0); ince ayarsız doğruluk küresel 0.9153, katman başına 0.9132
s=0.50: küresel maske = kendi maskemiz: True (farklı eleman 0); ince ayarsız doğruluk küresel 0.9137, katman başına 0.9009
s=0.70: küresel maske = kendi maskemiz: True (farklı eleman 0); ince ayarsız doğruluk küresel 0.8959, katman başına 0.6988
s=0.80: küresel maske = kendi maskemiz: True (farklı eleman 0); ince ayarsız doğruluk küresel 0.8151, katman başına 0.3614
s=0.90: küresel maske = kendi maskemiz: False (farklı eleman 1); ince ayarsız doğruluk küresel 0.3928, katman başına 0.1005
s=0.95: küresel maske = kendi maskemiz: True (farklı eleman 0); ince ayarsız doğruluk küresel 0.2494, katman başına 0.1000
küresel %90'da katman başına seyreklik (seçme):
   conv1                        9408 ağırlık, seyreklik 0.4249
   layer1.0.conv1              36864 ağırlık, seyreklik 0.6368
   layer2.0.downsample.0        8192 ağırlık, seyreklik 0.4904
   layer3.0.conv1             294912 ağırlık, seyreklik 0.7631
   layer4.1.conv2            2359296 ağırlık, seyreklik 0.9776
   fc                           5120 ağırlık, seyreklik 0.5195
state_dict bayt: yoğun 44765128, %90 budanmış 44765128; seyreklik 0.9000
gecikme B=32, 224, FP16: yoğun 2.599 ms, %90 sıfırlı 2.606 ms
[bölüm 3: 5.1 s]
```

**Bölüm 4: eğit-buda-yeniden eğit.** Küresel %90 maske temel modelden alınır; altı yeniden eğitim düzeni aynı maskeyle:

- **Tek atış, ince ayarsız:** 0,3929.
- **Tek atış + ince ayar, lr/10 (4 epoch):** 0,9063. Aynı bütçe, özgün öğrenme oranıyla: 0,9140 (temel 0,9142). Yeniden eğitimde küçük öğrenme oranı fazla temkinlidir: budama büyük bir sarsıntıdır ve ağın yeniden öğrenmesi için yeterince büyük adım gerekir.
- **Kademeli küp çizelge** (aynı 4 epoch içinde 0'dan 0,9'a, maske her 50 adımda): 0,9015. Bu denemede tek atıştan iyi değil: bütçe kısa (4 epoch) ve fark, tek tohumla ayırt edilemez (standart hata 0,003). Kademeli budamanın avantajı daha uzun bütçede ve daha yüksek seyrekliklerde beklenir (Han-A §3.4: AlexNet'te 5×'ten 9×'e); bu ölçüm onu doğrulamaz.
- **Yeniden sarma** (ağırlıklar epoch 1 noktasına, çizelge oradan devam): 0,9140. **θ0'a sıfırlama** (5 epoch, tam çizelge): 0,9173. Üçü (özgün lr ile tek atış, yeniden sarma, θ0) 0,914-0,917 aralığındadır ve tek tohumla ayırt edilemez. Sonuç: aktarım öğrenmesinde, maske temel modelden gelirken, hangisinin "kazanan bilet" olduğunu bu deney ayıramaz.
- **Rastgele ilklendirme** (aynı maske, ImageNet ağırlığı yok, 5 epoch): 0,7804. Dikkat: bu denetim iki etkiyi karıştırır: önceden eğitimin değeri ve maskenin ilklendirmeyle uyumu. Lottery ticket'in ayırt edici iddiası (maske + *özgün* ilklendirme) bu deneyde yalnız "θ0'a sıfırlama 0,9173 > rastgele 0,7804" olarak okunur; farkın büyük bölümü ImageNet ön eğitiminden gelir. Sıfırdan eğitilen bir ağda aynı denetim (Frankle ve Carbin) bu derste yapılmadı.

```
4. EĞİT-BUDA-YENİDEN EĞİT, KADEMELİ, YENİDEN SARMA
   kademeli sonunda seyreklik 0.8999
temel (yoğun) test doğruluğu 0.9142; hedef seyreklik 0.9
   tek atış, ince ayarsız               0.3929
   tek atış + ince ayar (lr/10)         0.9063
   kademeli kübik (lr/10)               0.9015
   yeniden sarma epoch 1 (özgün lr)     0.9140
   θ0'a sıfırlama (5 epoch)             0.9173
   rastgele ilklendirme (5 epoch)       0.7804
   tek atış + ince ayar (özgün lr)      0.9140
[bölüm 4: 58.9 s]
```

**Bölüm 5: sıfırdan kanal budaması.** Sırayla: (1) 12 bağımlılık grubu (iç gruplar: üretici 1, tüketici 1; akış grupları: üretici 3, tüketici 2-4). (2) Eşdeğerlik testi: fiziksel olarak silinmiş ağ, filtre + *γ* + *β* sıfırlanmış maskeli ağla aynı çıktıyı verir; yalnız filtresi sıfırlanmış maskeli ağla verirse fark büyüktür (BN sızıntısı). (3) Duyarlılık taraması: her grup tek başına 0,25, 0,5 ve 0,75 oranında budanır. (4) Ölçüt karşılaştırması. (5) *δ* = 0,1 ile oran seçimi ve aynı parametre bütçesinde tek biçim oran. (6) 4 epoch ince ayar ve tablo.

![Kanal budaması duyarlılık taraması: iç gruplar ve akış grupları](gorsel/k5-sek-03.png)

*Şekil 3. Duyarlılık taraması (ince ayarsız doğrulama doğruluğu). Solda iç gruplar: `layer4` neredeyse dayanıklı, `layer2.0` en duyarlı. Sağda akış grupları: `layer1.akis` %50'de 0,2540'a çöker. Akış gruplarının bütün üreticileri tek bir kanal kümesini paylaştığı için bir kanalı silmek üç katmanı birden etkiler.*

```
5. KANAL BUDAMASI (SIFIRDAN)
   layer1.0.ic    kanal  64  üretici 1  tüketici 1
   layer1.1.ic    kanal  64  üretici 1  tüketici 1
   layer2.0.ic    kanal 128  üretici 1  tüketici 1
   layer2.1.ic    kanal 128  üretici 1  tüketici 1
   layer3.0.ic    kanal 256  üretici 1  tüketici 1
   layer3.1.ic    kanal 256  üretici 1  tüketici 1
   layer4.0.ic    kanal 512  üretici 1  tüketici 1
   layer4.1.ic    kanal 512  üretici 1  tüketici 1
   layer1.akis    kanal  64  üretici 3  tüketici 4
   layer2.akis    kanal 128  üretici 3  tüketici 3
   layer3.akis    kanal 256  üretici 3  tüketici 3
   layer4.akis    kanal 512  üretici 3  tüketici 2
eşdeğerlik: |fiziksel - maskeli(gamma,beta=0)| en büyük = 7.15e-07 (eşik 1e-3) -> GEÇTİ
           |fiziksel - yalnız filtre sıfır| en büyük = 2.87e+00  (beta sızıntısı)
duyarlılık taraması (doğrulama, ince ayarsız, L1); temel 0.9212
   layer1.0.ic    r=0.25: 0.9196  r=0.50: 0.8866  r=0.75: 0.7184
   layer1.1.ic    r=0.25: 0.9182  r=0.50: 0.9016  r=0.75: 0.7980
   layer2.0.ic    r=0.25: 0.8826  r=0.50: 0.7904  r=0.75: 0.5778
   layer2.1.ic    r=0.25: 0.9156  r=0.50: 0.8848  r=0.75: 0.7746
   layer3.0.ic    r=0.25: 0.9088  r=0.50: 0.8698  r=0.75: 0.7388
   layer3.1.ic    r=0.25: 0.9176  r=0.50: 0.9116  r=0.75: 0.8870
   layer4.0.ic    r=0.25: 0.9232  r=0.50: 0.9150  r=0.75: 0.9012
   layer4.1.ic    r=0.25: 0.9180  r=0.50: 0.9058  r=0.75: 0.8428
   layer1.akis    r=0.25: 0.7216  r=0.50: 0.2540  r=0.75: 0.1412
   layer2.akis    r=0.25: 0.7894  r=0.50: 0.5332  r=0.75: 0.4332
   layer3.akis    r=0.25: 0.8740  r=0.50: 0.8260  r=0.75: 0.4148
   layer4.akis    r=0.25: 0.9146  r=0.50: 0.8818  r=0.75: 0.7648
   ölçüt l1      : iç gruplar %50, ince ayarsız doğrulama 0.2390
   ölçüt gamma   : iç gruplar %50, ince ayarsız doğrulama 0.1650
   ölçüt rastgele: iç gruplar %50, ince ayarsız doğrulama 0.1844
seçilen oranlar (delta=0.1): {'layer1.0.ic': 0.5, 'layer1.1.ic': 0.5, 'layer2.0.ic': 0.25, 'layer2.1.ic': 0.5, 'layer3.0.ic': 0.5, 'layer3.1.ic': 0.75, 'layer4.0.ic': 0.75, 'layer4.1.ic': 0.75, 'layer1.akis': 0.0, 'layer2.akis': 0.0, 'layer3.akis': 0.5, 'layer4.akis': 0.5}
tek biçim oran (aynı parametre bütçesi): 0.59
kanal, duyarlılık seçimi: ince ayarsız 0.1929 -> ince ayarlı 0.8995
kanal, tek biçim: ince ayarsız 0.1000 -> ince ayarlı 0.8460

model                            test doğr.  parametre sıfır olmayan   GFLOP  B=1 ms  B=32 ms
   [temel (yoğun)] çıkış kanalı 8'in katı olmayan evrişim sayısı: 0 / 20
temel (yoğun)                        0.9142   11181642      11181642   3.627   1.560    2.616
   [yapısız %90 (yoğun çekirdek)] çıkış kanalı 8'in katı olmayan evrişim sayısı: 0 / 20
yapısız %90 (yoğun çekirdek)         0.9063   11181642       1126812   3.627   2.052    2.623
   [kanal, duyarlılık seçimi] çıkış kanalı 8'in katı olmayan evrişim sayısı: 0 / 20
kanal, duyarlılık seçimi             0.8995    1935754       1935754   1.487   1.598    2.082
   [kanal, tek biçim] çıkış kanalı 8'in katı olmayan evrişim sayısı: 20 / 20
kanal, tek biçim                     0.8460    1884201       1884201   0.661   2.677    2.071
[bölüm 5: 37.7 s]
```

Tablonun okunuşu:

- **Parametre ve FLOP.** Duyarlılığa göre seçim: parametre 11,18 M → 1,94 M (5,8 kat), FLOP 3,627 → 1,487 G (2,4 kat), ince ayarlı doğruluk 0,8995 (temel 0,9142). Tek biçim oran 0,59 (aynı parametre bütçesi): FLOP 0,661 G, ama doğruluk 0,8460. Aynı parametre sayısında, katman duyarlılığına bakmak doğruluğu yaklaşık 5 puan iyileştirir.
- **Gecikme.** Yapısız %90 modelin B=32 gecikmesi yoğunla aynıdır (2,623 ve 2,616 ms). Duyarlılık seçimiyle budanan model 2,082 ms: FLOP 2,4 kat azaldı, gecikme yalnız 1,26 kat. Tek biçim oranlı model FLOP'ta 5,5 kat azalır (0,661 G) ama gecikmesi 2,071 ms'dir: duyarlılık seçimiyle aynı. Yani FLOP'taki 2,3 katlık ek fark gecikmede hiç görünmedi. Nedeni bu ölçümle ayrılmadı; eager PyTorch'ta BN ve ReLU gibi bellek bağlı işlemlerin ve çekirdek başlatma bedelinin evrişim FLOP'u kadar düşmemesi olası bir açıklamadır. Başka bir uyarı: önceki iki çalıştırmada (GPU canlı bir uygulamayla paylaşımlıyken) tek biçim modelin B=32 gecikmesi 4,5 ms çıkmıştı, yani yoğundan yavaş; bu çalıştırmada görülmedi. Bu modelin 20 evrişiminin hepsinde çıkış kanalı 8'in katı değil (satır başındaki sayım: 20 / 20; duyarlılık seçiminde 0 / 20) ve Mishra ve diğ. iç boyutu 16'nın katı olmayan katmanları budamaz; ama hizalamanın gecikmeyi bozup bozmadığını tek değişkenli bir deneyle ayırmadım.
- **B=1 satırı yorumlanmaz:** aynı mimarideki iki satır (temel ve yapısız %90) 1,560 ve 2,052 ms çıkar; paylaşılan GPU'da B=1 gürültüsü %30'a varır.
- **Ölçüt karşılaştırması** (iç gruplar %50, ince ayarsız): L1 0,2390, *γ* 0,1650, rastgele 0,1844. Üçü de çöker ve birbirinden anlamlı ayrılmaz. Ölçüt farkı ancak ince ayardan sonra sınanabilir; bu derste yapılmadı. BN'li ağlarda filtre L1 normu ve *γ* işlevsel önemi zayıf temsil eder (Matematik 4).

**Bölüm 6: 2:4 yarı yapısal seyreklik.** Kapsam %99,92: yalnız `conv1` (iç boyut 3·49 = 147, 16'nın katı değil) kapsam dışı; `fc` (iç boyut 512) kapsamda. İnce ayarsız 2:4 doğruluğu 0,7988; aynı seyreklikte küresel yapısız 0,9141. Yani aynı sayıda ağırlığı silmek, 2:4 kısıtıyla çok daha pahalıdır (Elle örnek 1'in gerçek ağdaki karşılığı). 4 epoch maskeli ince ayar (lr/10) 0,9148'e getirir, yoğun modelin düzeyine. TensorRT ile aynı 2:4 ağırlık iki motora derlenir: `SPARSE_WEIGHTS` bayrağı olmadan (yoğun) ve ile (seyrek). ResNet-18, B=32, FP16'da seyrek motor yoğundan %8-13 hızlıdır (üç çalıştırmada 1,079; 1,106; 1,134; bu çalıştırma 1,134); Amdahl'ın öngördüğü gibi 2 değil. `torch.sparse.to_sparse_semi_structured` bu makinede çalışmadı (`cuSPARSELt not supported on your machine`); bu yüzden PyTorch tarafında 2:4 çekirdeği ölçülmedi. İki TensorRT motorunun çıktıları (rastgele gürültü girdisi) en çok 0,5 farklıdır (logit ölçeği 3); sınıf uyuşması 0,969. Bu farkın kaynağını (FP16 çekirdek seçimi mi, seyrek çekirdeğin sayısal davranışı mı) ayrıca incelemedim; bu ölçüm hız içindir, doğruluk için değil.

```
6. 2:4 YARI YAPISAL SEYREKLİK
2:4 maskeli ağırlık kapsamı 0.9992; desen denetimi: True; seyreklik 0.4996
ince ayarsız: temel 0.9142, 2:4 0.7988, aynı seyreklikte küresel yapısız 0.9141
2:4 + ince ayar (4 epoch, lr/10): 0.9148; desen korundu: True
TensorRT B=32 224 FP16, yoğun  motor: 1.065 ms
TensorRT B=32 224 FP16, seyrek motor: 0.940 ms
   logit ölçeği: en büyük |y| yoğun 3.03, sınıf (argmax) uyuşması 0.969
TensorRT seyrek/yoğun hızlanma 1.134; çıktı farkı en büyük 5.017e-01
torch to_sparse_semi_structured: RuntimeError('cuSPARSELt not supported on your machine.')
[bölüm 6: 56.5 s]
```

**Bölüm 7: seyrek çarpımın gerçek hızı.** 4096×4096 matris çarpımı. Dört sütun: yoğun FP32 (4,87 ms, 28,3 TFLOP/s), yoğun FP16 (1,42 ms, 97,2 TFLOP/s), "sıfırlı yoğun FP16" (aynı matris, ağırlıkların %s'i sıfır), CSR FP32 (`torch.sparse_csr`, cuSPARSE).

![Seyreklik ve hızlanma: CSR ve sıfırlı yoğun FP16](gorsel/k5-sek-04.png)

*Şekil 4. Seyreklik arttıkça hızlanma (yoğun FP32'ye göre; turuncu: yoğun FP16, sıfırlı ya da değil). Sıfırlı yoğun çarpım seyreklikten bağımsız sabittir. CSR %99 seyreklikte yoğun FP32 ile başa baş, %99,9'da 7,7 kat hızlıdır; %90'da 10 kat yavaştır.*

```
7. SEYREK ÇARPIMIN GERÇEK HIZI
yoğun 4096^3: FP32 4.865 ms (28.3 TFLOP/s), FP16 1.415 ms (97.2 TFLOP/s)
s=0.500: sıfırlı yoğun FP16   1.400 ms | CSR FP32  244.708 ms (yoğun FP32'ye oran   0.02) | CSR hata 2.9e-04
s=0.750: sıfırlı yoğun FP16   1.388 ms | CSR FP32  123.046 ms (yoğun FP32'ye oran   0.04) | CSR hata 1.7e-04
s=0.900: sıfırlı yoğun FP16   1.403 ms | CSR FP32   49.047 ms (yoğun FP32'ye oran   0.10) | CSR hata 6.1e-05
s=0.950: sıfırlı yoğun FP16   1.391 ms | CSR FP32   24.185 ms (yoğun FP32'ye oran   0.20) | CSR hata 3.4e-05
s=0.990: sıfırlı yoğun FP16   1.390 ms | CSR FP32    5.032 ms (yoğun FP32'ye oran   0.97) | CSR hata 8.6e-06
s=0.999: sıfırlı yoğun FP16   1.391 ms | CSR FP32    0.629 ms (yoğun FP32'ye oran   7.73) | CSR hata 2.9e-06
TensorRT 4x Linear(4096), batch 4096, FP16, yoğun : 3.125 ms (175.9 TFLOP/s yoğun eşdeğeri)
TensorRT 4x Linear(4096), batch 4096, FP16, seyrek: 2.988 ms (184.0 TFLOP/s yoğun eşdeğeri)
   seyrek/yoğun hızlanma 1.046
[bölüm 7: 29.8 s]
```

Okuma: (1) sıfırları yoğun çekirdeğe vermek süreyi değiştirmez (1,39-1,40 ms her seyreklikte). (2) CSR süresi (1 − *s*) ile doğrusal düşer: *s* = 0,5'te 245 ms, *s* = 0,9'da 49 ms; yoğun FP32'yi ancak *s* ≈ 0,99'da yakalar. Tensör çekirdekli FP16 GEMM'e göre başa baş seyreklik ≈ 0,997'dir. (3) TensorRT'nin seyrek ağırlık motoru, 4 katman 4096×4096 doğrusal modelde yalnız %1-5 hızlıdır (1,012 ve 1,046): Sparse Tensor Core'un 2 kat tavanı gerçek modelde Amdahl yasasıyla ve çekirdek seçimiyle ezilir.

**Bölüm 8: Deep Compression.** %90 budanmış model (0,9063) üzerinde: her katmanın sıfır olmayan ağırlıkları *k* merkezde paylaştırılır. 8 bit (256 merkez): 0,9053; 5 bit: 0,8962; 4 bit: 0,8879; 3 bit: 0,8408; 2 bit: 0,2480. Han-B'nin AlexNet'te bulduğu gibi (conv için 8, fc için 5 bit kayıpsız), burada da 5-8 bit kayıpsıza yakındır ve 2 bite inince çöker. 4 bit için merkez ince ayarı (Denklem 3; 2 epoch, yalnız merkezler öğrenilir, gradyan küme boyutuna bölünür) 0,8878'i 0,8992'ye çıkarır. Depolama hesabı katman başına en iyi göreli indis bitini seçer (2-8 bit; dolgu sıfırları dahil), kod kitabı 32 bit/merkez sayılır:

![Budama ve k-means paylaşımı: ağırlık dağılımı ve 16 merkez](gorsel/k5-sek-05.png)

*Şekil 5. `layer3.1.conv1`: solda yoğun ağırlıklar (çan eğrisi); sağda %90 budama ve ince ayardan sonra kalan ağırlıklar (sıfır çevresi boş: küçükler silindi) ve 16 k-means merkezi (dikey çizgiler). Doğrusal ilklendirme merkezleri [min, max] aralığına yayar; yoğunluğun olduğu yerde merkezler daha seyrektir.*

```
8. DEEP COMPRESSION: BUDAMA + PAYLAŞIM + HUFFMAN
budanmış model (%90.0 seyrek) test doğruluğu 0.9063; budanabilir ağırlık 11172032
   paylaşım 8 bit (256 merkez), merkez ince ayarı yok: test 0.9053
   paylaşım 5 bit (32 merkez), merkez ince ayarı yok: test 0.8962
   paylaşım 4 bit (16 merkez), merkez ince ayarı yok: test 0.8879
   paylaşım 3 bit (8 merkez), merkez ince ayarı yok: test 0.8408
   paylaşım 2 bit (4 merkez), merkez ince ayarı yok: test 0.2480
4 bit: merkez ince ayarı öncesi 0.8878, sonrası (2 epoch) 0.8992
dolgu sıfırı toplam 86950
   P (CSR, FP32 değer + göreli indis)      5.519 MB  sıkıştırma   8.10x
   P+Q (4 bit indis + kod kitabı)          1.306 MB  sıkıştırma  34.21x
   P+Q+H (Huffman)                         0.985 MB  sıkıştırma  45.36x
   yoğun FP32 budanabilir ağırlıklar        44.688 MB
[bölüm 8: 19.3 s]
```

Okuma: seyrek biçimin kendisi (P: FP32 değer + göreli indis) 8,1 kat; 4 bit paylaşım eklenince (P+Q) 34,2 kat; Huffman (P+Q+H) 45,4 kat sıkıştırma. Han-B'nin AlexNet için bildirdiği 35× bu mertebededir (ağlar ve kurulumlar farklıdır; karşılaştırma yalnız büyüklük mertebesi içindir). Huffman'ın ek kazancı 1,306 MB'tan 0,985 MB'a (%25), makalenin bildirdiği %20-30 aralığındadır (Han-B §4). Sıkıştırılan boyut depolamadır: çıkarım yine açılmış (yoğun ya da seyrek) ağırlıkla çalışır; hız kazancı değildir.

### Sık yapılan hatalar

**Hata 1: sıfırlanmış filtreyi silinmiş kanal saymak.** Belirti: kanalı fiziksel silince çıktı değişir (maskeli ve fiziksel ağ arasında en büyük logit farkı 2,87e+00), oysa filtre zaten sıfırdı. Neden: sıfır filtreden sonra BN çıktısı *β* − *γμ*/√(*σ*² + *ε*) sabitidir (Elle örnek 3: 0,28) ve sonraki katman bunu girdi olarak görür. Düzeltme: eşdeğerlik testinde filtreyle birlikte *γ* ve *β* sıfırlanır (7,15e-07 fark); ya da kanal, filtre ve BN birlikte silinir.

**Hata 2: yapısız %90 seyreklikten hız beklemek.** Belirti: model %90 sıfır, ama B=32 gecikmesi yoğunla aynı (2,599 ms yoğun, 2,606 ms sıfırlı) ve `state_dict` bayt sayısı değişmez (44 765 128). Neden: sıfırlar yoğun tensörde durur ve yoğun GEMM onları da çarpar; CSR ise yoğun FP32'den ancak *s* ≈ 0,99'da hızlıdır. Düzeltme: hız hedefi varsa yapısal budama ya da 2:4 (ve donanım desteği) seç; yapısız seyreklik depolama hedefi içindir.

**Hata 3: bütün katmanlara aynı oranı uygulamak.** Belirti: aynı parametre bütçesinde tek biçim oranlı kanal budaması 0,8460 doğruluk verir, duyarlılık taramalı seçim 0,8995. Yapısızda katman başına %90: 0,1005 (küresel: 0,3928, ince ayarsız). Neden: katmanlar eşit duyarlı değildir (`layer1.akis` %25'te 0,7216, `layer4.0.ic` %75'te 0,9012). Düzeltme: duyarlılık taraması ya da küresel eşik; akış gruplarına ayrı, daha düşük oran ver.

**Hata 4: FLOP'u gecikme saymak.** Belirti: tek biçim oranlı model FLOP'ta 5,5 kat azalır (3,627 → 0,661 G) ama B=32 gecikmesi yoğundan yalnız 1,26 kat hızlıdır (2,616 ve 2,071 ms) ve 2,4 kat az FLOP'lu duyarlılık seçimli modelle aynıdır. Önceki iki çalıştırmada aynı model yoğundan *yavaştı* (4,5 ms). Neden: gecikme yalnız evrişim FLOP'una bağlı değildir (BN, ReLU, başlatma bedeli, kanal hizası olası paylardır; ayrıştırılmadı); ölçüm paylaşımlı GPU'da kararsızdır. Düzeltme: FLOP'u karar ölçütü yapma; hedef donanımda, hedef batch'te, birkaç tekrarla gecikmeyi ölç ve sapmayı raporla.

**Hata 5: ölçütü ince ayarsız doğrulukla seçmek.** Belirti: iç gruplar %50 budanınca L1 0,2390, *γ* 0,1650, rastgele 0,1844: sıralama anlamsız. Neden: ince ayarsız doğruluk çöküştür; üç ölçüt de aynı bölgededir ve fark gürültüdür. BN ardından filtre L1'i ölçek tesadüfünü ölçer. Düzeltme: ölçütleri ince ayardan sonra ve birkaç tohumla karşılaştır; ince ayarsız taramayı yalnız katman *duyarlılığını* sıralamak için kullan.

**Hata 6: 2:4 hızlanmasını model hızlanması sanmak.** Belirti: "2:4 ile 2 kat hız" beklentisi, ResNet-18 B=32'de TensorRT'de yaklaşık 1,1 kat. Neden: Amdahl (Elle örnek 9): hızlanan GEMM payı *f* ve katman hızlanması *s* toplam kazancı sınırlar; ayrıca `conv1` (iç boyut 147) kapsam dışıdır. TensorRT yalnız seyrek çekirdeğin daha hızlı olduğu katmanlarda seyrek çekirdeği seçer. Düzeltme: motoru yoğun ve seyrek olarak derleyip gecikmeyi kendi modelinde ölç; kazanç yoksa 2:4'ü depolama için kullan.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** FP16 ağırlıklı 4096×4096 bir matris 2:4 desenine budanıp seyrek biçimde saklanıyor (değerler + 2 bitlik konum üstverisi). Yoğun boyut 32 MiB. Seyrek boyut ve tasarruf nedir?

a) 16 MiB, çünkü ağırlıkların yarısı silinir

b) 20 MiB, çünkü üstveri her özgün elemana 2 bit ekler

c) 18 MiB; tasarruf 0,4375

d) 24 MiB, çünkü FP16 değerler 24 bit olur

**Soru 2.** Bir kanalın filtresi sıfırlandı. Sonrasında BN (eval) var: *γ* = 0,5, *β* = 0,3, *μ* = 0,2, *σ*² = 0,16, *ε* = 0. ReLU sonrası bu kanalın sabit değeri nedir ve bu neden önemlidir?

a) 0,05; kanalı yalnız filtreyi sıfırlayarak "silmek" ile fiziksel silmek farklı işlevdir

b) 0; sıfır filtre her zaman sıfır çıktı verir

c) 0,3; BN yalnız *β*'yı çıktıya taşır

d) −0,25; ReLU öncesi değerdir ve negatif olduğu için kanal ölür

**Soru 3.** Bir katmanda *n* = 10⁶ sıfır olmayan ağırlık var, her biri *b* = 32 bit. Deep Compression ağırlık paylaşımı *k* = 16 merkez kullanıyor (indis 4 bit). Yalnız bu aşamanın sıkıştırma oranı yaklaşık kaçtır?

a) 2

b) 4

c) 7,2 (merkez tablosu büyük bedel taşır)

d) ≈ 8,0 (32·10⁶/(4·10⁶ + 512) = 7,999)

**Soru 4.** Bir modelin süresinin %60'ı 2:4 seyrekliğe uygun GEMM katmanlarında geçiyor. Bu katmanlar tam 2 kat hızlanırsa uçtan uca hızlanma nedir?

a) 2,0 kat

b) 1,6 kat (1 + 0,6)

c) 1,2 kat

d) 1/(0,4 + 0,3) ≈ 1,43 kat

**Soru 5.** Kademeli budamada hedef seyreklik `s_f = 0,9375`, 4 tur ve her turda kalanın aynı *p* kesri budanıyor. *p* kaçtır?

a) 0,2344 (0,9375/4)

b) 0,5: (1 − *p*)⁴ = 0,0625

c) 0,25

d) 0,75

### Kendin yap

1. **2:4 ile yapısızı elle karşılaştır.** `W = [[0,9; 0,8; 0,7; 0,05], [0,3; 0,2; 0,1; 0,15]]`. (a) %50 yapısız maske ve (b) 2:4 maske ile korunan enerji oranını hesapla. Hangisi daha iyi ve fark neden bu kadar? **Cevap:**  Kareler: üst satır 0,81 + 0,64 + 0,49 + 0,0025 = 1,9425; alt satır 0,09 + 0,04 + 0,01 + 0,0225 = 0,1625; toplam 2,105. (a) Yapısız: mutlak değere göre sıra 0,05; 0,1; 0,15; 0,2; 0,3; 0,7; 0,8; 0,9. En küçük 4 silinir: 0,0025 + 0,01 + 0,0225 + 0,04 = 0,075. Korunan (2,105 − 0,075)/2,105 = 0,9644. (b) 2:4: üst satırda 0,9; 0,8 kalır, 0,7 ve 0,05 silinir (0,49 + 0,0025 = 0,4925); alt satırda 0,3; 0,2 kalır, 0,1 ve 0,15 silinir (0,01 + 0,0225 = 0,0325). Silinen 0,525; korunan 0,7506. Yapısız 7 kat az enerji kaybeder (0,075 ve 0,525). Neden: üst satırda üç büyük ağırlık var; 2:4 kısıtı birini silmeye zorlar (0,7). Yapısız maske satır dengesine bakmaz. 2:4'ün bedeli bu zorlama; gerçek ağlarda büyük ağırlıklar daha dengeli dağıldığı için ince ayarla kapanır.
2. **Kanal budamasının sayımı.** ResNet-18 `layer3.1` bloğunda (*C* = 256, 14×14 harita, *k* = 3) iç kanalların yarısı siliniyor (conv1 çıkışı 256'dan 128'e). Silinen parametre sayısını ve iki evrişimin FLOP'unu önce ve sonra hesapla. FLOP yarıya iniyorsa gecikme de yarıya iner mi? **Cevap:**  conv1: 128·256·9 = 294 912 ağırlık silinir; bn1: 2·128 = 256; conv2 girişi: 256·128·9 = 294 912. Toplam 590 080. FLOP: bir evrişim 2·14·14·256·256·9 = 231,2 M (layer1 ile aynı: ResNet'te haritanın alanı 4 kat düşerken kanal çarpımı 4 kat artar). İki evrişim 462,4 M; sonra conv1 2·196·256·128·9 = 115,6 M ve conv2 aynı: 231,2 M. Yarıya iner. Gecikme yarıya inmeyebilir: çekirdek verimi kanal sayısının 8'in (FP16 tensör çekirdeği için tercihen 16'nın) katı olmasına, küçük tensörlerde başlatma bedeline ve bellek bant genişliğine bağlıdır. Bu derste ölçüm: FLOP'u 2,4 kat azalan modelde B=32 gecikmesi azalmadı; kanal sayıları 8'in katı olmayan modelde arttı (Bölüm 5 tablosu).
3. **Ölçümü oku.** Bölüm 7'deki çıktıya bak. (a) CSR çarpımının yoğun FP32 GEMM ile başa baş olduğu seyrekliği doğrusal modelle tahmin et (CSR süresi ∝ (1 − *s*) varsay). (b) Aynı seyreklikte yoğun FP16 GEMM'in neden hâlâ çok önde olduğunu iki maddeyle açıkla. **Cevap:**  (a) *s* = 0,5'te CSR 244,7 ms; doğrusal modelle birim yoğunluk (1 − *s* = 1) için 244,7/0,5 = 489,4 ms. Yoğun FP32 4,865 ms'ye eşitlemek için yoğunluk 4,865/489,4 = 0,00994, yani *s* ≈ 0,9901. Ölçüm doğrular: *s* = 0,99'da CSR 5,032 ms (oran 0,97). Yoğun FP16 1,415 ms ile eşitlemek için yoğunluk 1,415/489,4 = 0,00289, *s* ≈ 0,9971; *s* = 0,999'da CSR 0,629 ms ve yoğun FP16'dan hızlıdır. (b) İki neden: (1) yoğun FP16 GEMM tensör çekirdeğinde 97,2 TFLOP/s çalışır, yoğun FP32 28,3 TFLOP/s; taban 3,4 kat daha hızlıdır, bu yüzden başa baş noktası daha seyrek bir matrise kayar. (2) CSR çekirdeği her sıfır olmayan değer için indisi okur ve girdi satırlarına düzensiz erişir; veri yeniden kullanımı ve birleştirilmiş erişim yoktur, tensör çekirdeği kullanılmaz. Sıfırlı yoğun FP16 ise seyreklikten bağımsız 1,39-1,40 ms'de kalır: sıfırlar atlanmaz.

**Blog yazısı fikri.** Başlık: "%90 seyrek model neden daha yavaş çalışıyor?". Üç şekil: (1) Şekil 2 gibi üç maske; (2) Bölüm 7 CSR ve yoğun süre grafiği (`0010_seyrek_hiz.png`); (3) `0010_duyarlilik.png`. Ana mesaj: sıfır depolamak ile sıfırı atlamak farklıdır.

## Konu 6: Bilgi damıtma ve verimli öğrenci mimarisi

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** Soru 1 (Aşama 1, Ders 0006): Çapraz entropi *H*(*p*, *q*) ile KL sapması `D_KL (p‖q)` arasındaki bağıntı nedir? *p* sabitse ikisinin *q*'ya göre gradyanı neden aynıdır?

**Soru 2 (Ders 0010).** Ağırlıkların %90'ını yapısal olmayan biçimde sıfırlamak bir ResNet'i GPU'da neden hızlandırmaz?

**Soru 3 (Ders 0001).** Derinlik evrişiminin aritmetik yoğunluğu neden kanal sayısından bağımsızdır ve bu ne anlama gelir?

### Neden gerekli

Sahada çalışan model, eğitimde en iyi sonucu veren modelden çoğu zaman küçüktür. Kamera başına 25 kare/s, kenar cihazı ya da tek GPU'da onlarca akış, büyük modele yer bırakmaz. Önceki üç ders büyük modeli küçültmenin iki yolunu gösterdi: sayıları daraltmak (nicemleme, Ders 0006-0009) ve ağırlık ya da kanal silmek (budama, Ders 0010). Üçüncü yol başka bir sorudan başlar: *baştan küçük bir mimari seçsem, büyük modelin bildiğini ona nasıl öğretirim?*

Cevap bilgi damıtmadır (knowledge distillation). Büyük model (öğretmen, teacher) eğitilir. Küçük model (öğrenci, student) yalnız etiketten değil, öğretmenin olasılık dağılımından da öğrenir. Hinton, Vinyals ve Dean (2015) bunu sıcaklıklı softmax ile genelleştirdi. Bugün DistilBERT'ten tespit modellerine kadar birçok küçük modelin eğitim tarifinde damıtma vardır.

Damıtma tek başına hız vermez. Hızı öğrenci mimarisi belirler. Bu yüzden dersin ikinci yarısı öğrenciyi seçmektir: FLOP, parametre ve gecikmenin farklı şeyler olduğunu ölçmek, bileşik ölçeklemeyle boyut seçmek ve MobileNetV4'ün donanıma duyarlı bloğunu tanımak.

### Sezgi

Eğitilmiş bir sınıflandırıcı "kedi" görüntüsüne şu olasılıkları verebilir: kedi 0,90, köpek 0,08, kamyon 0,0001. Etiket yalnız "kedi" der. Öğretmenin çıktısı fazlasını söyler: bu kedi köpeğe benziyor, kamyona hiç benzemiyor. Yanlış sınıfların *göreli* olasılıkları, modelin nasıl genelleştiğini taşır. Hinton ve diğ. buna "karanlık bilgi" (dark knowledge) der (§1: bir BMW'nin çöp kamyonuyla karıştırılma olasılığı küçüktür, ama havuçla karıştırılmasından yine de çok büyüktür).

Sorun şudur: bu bilgi çok küçük olasılıklarda saklıdır (10⁻⁶ ile 10⁻⁹ gibi). Çapraz entropide bu terimlerin etkisi neredeyse sıfırdır. Çözüm sıcaklıktır (temperature): logitleri softmax'tan önce *T* > 1'e bölmek dağılımı düzleştirir. Küçük olasılıklar büyür; sıralama değişmez. Şekil 1 elle örnekteki öğretmenin iki sıcaklıktaki çıktısıdır.

![T eşittir 1 ve T eşittir 4 için öğretmenin olasılık dağılımı](gorsel/k6-sek-01.png)

*Şekil 1. Sıcaklığın etkisi. T = 1'de sınıf 2'nin olasılığı 0,0159'dur; kayıpta neredeyse görünmez. T = 4'te 0,1863 olur. Sıralama aynı kalır: 0 > 1 > 2. Değişen, yanlış sınıflar arasındaki farkın kayba ne kadar yansıdığıdır.*

Öğrenci aynı sıcaklıkta öğretmenin yumuşak dağılımına yaklaştırılır. Yanına gerçek etiketle olağan çapraz entropi eklenir (*T* = 1). Eğitim bitince öğrenci *T* = 1 ile çalışır; çıkarımda öğretmen yoktur. Şekil 2 bütün akışı gösterir.

![Öğretmen öğrenci damıtma akışı](gorsel/k6-sek-02.png)

*Şekil 2. Damıtma eğitimi. Aynı girdi iki modelden geçer. Öğretmen donmuştur; gradyan yalnız öğrenciye akar. Öğrencinin aynı logitleri iki kez kullanılır: T sıcaklığında KL terimine, T = 1'de çapraz entropiye. Çıkarımda yalnız öğrenci ve softmax(z) kalır.*

Neden işe yarar? Hinton ve diğ. (§1) iki neden verir. (1) Yumuşak hedefin entropisi yüksektir: her örnek, tek bir etiketten çok daha fazla bilgi taşır. (2) Örnekler arası gradyan varyansı düşüktür: öğrenci daha az veriyle ve daha büyük öğrenme oranıyla eğitilebilir. Makalenin §6'sı bunu çarpıcı biçimde gösterir: verinin %3'üyle sert etiketle eğitilen konuşma modeli %44,5 çerçeve doğruluğunda aşırı öğrenir; aynı %3 ile yumuşak hedefle eğitilen model %57,0'a ulaşır (tam veriyle %58,9; Tablo 5). Kodun 8. bölümü aynı etkiyi CIFAR-10'da ölçer.

### Matematik: adım adım

**Gösterim.** *C* sınıf sayısıdır. Öğrencinin logitleri `z ∈ ℝ^C`, öğretmeninki `v ∈ ℝ^C`. *T* sıcaklıkta öğrencinin olasılığı `q_i = p_(s,i)^T`, öğretmeninki `p_i = p_(t,i)^T`. Hinton ve diğ. öğrenci için *q*, öğretmen için *p* yazar; sınıf sayısını *N* ile gösterir. Biz Aşama 3 gösterimine uyarak *C* yazıyoruz. *y* gerçek etiket, `e_y` onun tek-sıcak (one-hot) vektörü, *δ*ᵢⱼ Kronecker deltasıdır.

#### 1. Sıcaklıklı softmax ve özellikleri

Tanım (Hinton ve diğ., Denklem 1):

![Formül: q_i = \frac{\exp(z_i/T)}{\sum_{j=1}^{C} \exp(z_j/T)}, \qquad T > 0](gorsel/k6-form-01.png)

*T* = 1 olağan softmax'tır. Dört özelliği ispatlayalım.

![Türetme kartı: 1. Sıcaklıklı softmax ve özellikleri](gorsel/k6-tur-01.png)

*Türetme kartı: Sıcaklıklı softmax ve özellikleri (adımlar numaralı, sonuç kutusu en altta).*

#### 2. Damıtma kaybı

Müfredattaki biçim:

![Formül: L = \alpha\, L_{CE}(y, p_s) + (1-\alpha)\, T^2\, \mathrm{KL}(p_t^T \,\|\, p_s^T)](gorsel/k6-form-02.png)

- `L_CE (y, p_s) = −ln p_(s,y)^1`: öğrencinin *T* = 1'deki olasılığıyla olağan çapraz entropi (Hinton ve diğ. §2: "the same logits ... at a temperature of 1").
- KL(*p*‖*q*) = Σᵢ *p*ᵢ ln(*p*ᵢ/*q*ᵢ): öğretmenin ve öğrencinin *aynı* *T*'deki dağılımları. Yön önemlidir: hedef *p* (öğretmen) solda.
- *α* ∈ [0, 1]: sert etiketin ağırlığı. *α* = 1 damıtmasız eğitimdir. Hinton ve diğ. "sert hedefe çok daha düşük ağırlık" önerir; yani küçük *α*. Konuşma deneyinde sert hedefin göreli ağırlığı 0,5'tir (§4).
- Makale KL yerine yumuşak hedefle çapraz entropi *H*(*p*, *q*) yazar. *H*(*p*, *q*) = *H*(*p*) + KL(*p*‖*q*) ve *H*(*p*) öğrenciye bağlı değildir (Önce hatırla, Soru 1). İkisi aynı gradyanı verir. KL'nin avantajı: öğrenci öğretmene tam uyunca değeri 0 olur; kayıp eğrisini okumak kolaylaşır.

PyTorch'ta: `F.kl_div(F.log_softmax(z/T, 1), F.softmax(v/T, 1), reduction="batchmean")`. İlk argüman öğrencinin *log* olasılığı, ikincisi öğretmenin olasılığıdır. `"batchmean"` toplamı batch boyutuna böler; bu, KL'nin matematik tanımının batch ortalamasıdır.

#### 3. KL teriminin gradyanı

Amaç: ∂ KL(*p*‖*q*)/∂*z*ᵢ. *p* öğretmenden gelir; *z*'ye bağlı değildir.

![Türetme kartı: 3. KL teriminin gradyanı](gorsel/k6-tur-02.png)

*Türetme kartı: KL teriminin gradyanı (adımlar numaralı).*

![Formül: \frac{\partial\,\mathrm{KL}(p\|q)}{\partial z_i} = \frac{1}{T}\,(q_i - p_i)](gorsel/k6-form-03.png)

Bu, Hinton ve diğ.'nin Denklem 2'sidir. Aynı yoldan *T* = 1'de sert etiket için `∂L_CE/∂z_i = q_i^1 − (e_y)_i` çıkar (*p* yerine `e_y` koy).

#### 4. *T*² çarpanı: gradyan büyüklüğünden türetme

Soru: *T* büyüdükçe yumuşak terimin gradyanı ne kadar küçülür? 5. adımda ispatlanacak açılımı kullanıyoruz: |*z*ᵢ|/*T* ve |*v*ᵢ|/*T* küçükken, ortalaması sıfırlanmış logitler için

![Formül: q_i - p_i = \frac{z_i - v_i}{C\,T} + O\!\left(\frac{1}{T^2}\right)](gorsel/k6-form-04.png)

![Türetme kartı: 4. T² çarpanı: gradyan büyüklüğünden türetme](gorsel/k6-tur-03.png)

*Türetme kartı: T² çarpanı: gradyan büyüklüğünden türetme (adımlar numaralı).*

Hinton ve diğ. (§2) bunu tek cümleyle söyler: yumuşak hedeflerin ürettiği gradyanlar 1/*T*² ile ölçeklenir; sert ve yumuşak hedefin göreli katkısının sıcaklık değişince aşağı yukarı aynı kalması için *T*² ile çarpmak gerekir. Kodun 2. bölümü bunu ölçer: *T* = 1…64 için |∇KL| yaklaşık *T*⁻² ile düşer, *T*²|∇KL| sabite yaklaşır.

Not: *T*² çarpanı küçük *T*'de de tanımlıdır ve KL teriminin minimumunu değiştirmez; yalnız onun gradyanını ölçekler (etkin öğrenme oranı ve sert terime göre ağırlık). *T* = 1'de çarpan 1'dir.

> **Sonuç: T².** `∇_z KL = (q − p)/T = O(1/T^2)`. *T*² ile çarpınca yumuşak gradyan *O*(1) olur ve sert gradyanla aynı ölçeğe gelir. Böylece *α*, *T* değişse de aynı anlamı taşır.

#### 5. Yüksek sıcaklıkta logit eşleştirmeye indirgeme

Varsayım: |*z*ᵢ| ≪ *T* ve |*v*ᵢ| ≪ *T* (bütün *i* için). Hinton ve diğ. §2.1'i adım adım izliyoruz.

![Türetme kartı: 5. Yüksek sıcaklıkta logit eşleştirmeye indirgeme](gorsel/k6-tur-04.png)

*Türetme kartı: Yüksek sıcaklıkta logit eşleştirmeye indirgeme (adımlar numaralı).*

**Düşük sıcaklıkta ne olur?** Taylor açılımı geçmez. Çok negatif logitler *q*ᵢ ≈ *p*ᵢ ≈ 0 verir; gradyana katkıları sıfıra iner. Damıtma bu logitleri "umursamaz". Makaleye göre (§2.1) bu yararlı olabilir: öğretmenin eğitim kaybı çok negatif logitleri neredeyse hiç sınırlamaz; bunlar gürültülü olabilir. Ama yararlı bilgi de taşıyabilirler. Hangisinin baskın olduğu deneyseldir. MNIST deneyinde (§3) gizli katman başına 300 ya da daha fazla birimli öğrencide 8'in üstündeki bütün sıcaklıklar benzer sonuç verdi; 30 birimli çok küçük öğrencide 2,5 ile 4 arası belirgin biçimde daha iyiydi.

> **Sonuç: logit eşleştirme.** *T* ≫ |*z*|, |*v*| iken `∇_z KL ≈ [(z − z̄) − (v − v̄)]/(C T^2)`: damıtma, ortalanmış logitlerin kare farkını en küçükler. Düşük *T* çok negatif logitleri yok sayar; küçük öğrenci için ara sıcaklık daha iyi olabilir.

#### 6. Öznitelik damıtma: ara katman eşleştirme ve izdüşüm katmanı

Logit damıtma yalnız son katmanı denetler. Öğretmenin ara temsilleri de bilgi taşır. Öznitelik damıtma (feature distillation) öğrencinin bir ara katmanını öğretmenin bir ara katmanına yaklaştırır.

![Öznitelik damıtmada izdüşüm katmanı](gorsel/k6-sek-03.png)

*Şekil 3. Öznitelik damıtma. Öğrencinin layer3 çıktısı 256 kanallı, öğretmeninki 1024 kanallıdır; uzamsal boyut ikisinde de 8 × 8'dir (CIFAR gövdesi). Öğrenilen 1×1 izdüşüm kanal sayısını eşitler. İzdüşüm yalnız eğitimde vardır; çıkarım maliyeti eklemez.*

Kayıp:

![Formül: L_{\text{öz}} = \frac{1}{C_t H W}\,\big\| r_\phi(F_s) - F_t \big\|_2^2, \qquad L_{\text{top}} = L + \beta\, L_{\text{öz}}](gorsel/k6-form-05.png)

- `F_s ∈ ℝ^(C_s×H×W)`, `F_t ∈ ℝ^(C_t×H×W)`: öğrenci ve öğretmenin seçilen katmandaki öznitelik haritaları (bir örnek için; batch üstünden ortalama alınır).
- `r_ϕ`: izdüşüm (projection) katmanı, öğrenilen parametresi *ϕ*. Neden gerekli: (1) kanal sayıları farklıdır (256 ve 1024); doğrudan fark tanımsızdır. (2) Kanal sayısı eşit olsa bile iki ağın *k*. kanalı aynı şeyi kodlamak zorunda değildir; izdüşüm bir eşleme öğrenir. Uzamsal boyut farklıysa havuzlama ya da aradeğerleme de eklenir.
- İzdüşüm öğrenciye eklenir, öğretmene değil: öğretmen donmuştur. Eğitimden sonra `r_ϕ` atılır.
- *β*: öznitelik teriminin ağırlığı. Öznitelik ölçeği katmana göre değişir; *β* kayıp değerlerine bakılarak ayarlanır.
- Bir sınır: izdüşüm çok güçlüyse (örneğin derin bir ağ) eşlemeyi kendisi öğrenir; öğrencinin temsili değişmeden kayıp düşer. 1×1 evrişim gibi zayıf izdüşüm, işi öğrenciye bırakır.

Birincil kaynaktan örnek: DistilBERT (Sanh ve diğ., 2019, §2) üçlü kayıp kullanır: yumuşak hedefle damıtma `L_ce`, maskeli dil modeli kaybı *L*ₘₗₘ ve öğretmenle öğrencinin gizli durum vektörlerinin yönünü hizalayan kosinüs kaybı `L_cos`. `L_cos` bir öznitelik damıtmasıdır; gizli boyut ikisinde aynı (768) olduğu için izdüşüm gerekmez. Tablo 4'teki ablasyonda GLUE makro puanı `L_ce` çıkarılınca 2,96, `L_cos` çıkarılınca 1,46, *L*ₘₗₘ çıkarılınca 0,31 puan düşer. Öğrenciyi öğretmenin katmanlarından biri atlanarak ilklendirmek yerine rastgele ilklendirmek 3,69 puan kaybettirir.

#### 7. Tespitte damıtma: sınıf, kutu ve öznitelik düzeyi

Sınıflandırmada her görüntü için tek bir dağılım vardır. Tespitte (Aşama 5'in tespit dersleri) her konum ya da çapa (anchor) için bir sınıf dağılımı ve bir kutu vardır. Damıtma üç düzeyde yapılır. Bu bölüm genel uygulamayı özetler; kaynak notunda tespit damıtmasına özgü bir birincil kaynak yoktur.

- **Sınıf düzeyi.** Her konumun sınıf puanlarına 2.–4. bölümdeki sıcaklıklı KL uygulanır. Sorun: konumların büyük çoğunluğu arka plandır. Düz ortalama alınırsa kaybı arka plan yönetir. Çare: kaybı nesne konumlarında (öğretmenin güvenine ya da eşleşen gerçek kutulara göre) ağırlıklandırmak. Sigmoid çıkışlı başlıklarda (sınıf başına bağımsız ikili olasılık) softmax yerine sınıf başına ikili çapraz entropi kullanılır.
- **Kutu düzeyi.** Öğrencinin kutusu öğretmenin kutusuna yaklaştırılır. Öğretmenin kutusu gerçek kutudan kötüyse onu kopyalamak zarar verir; bu yüzden terim çoğu zaman yalnız öğretmenin daha iyi olduğu yerlerde ya da bir üst sınırla uygulanır. Kutu kenarlarını olasılık dağılımı olarak tahmin eden başlıklarda (kenar başına ayrık dağılım) kutu düzeyinde de sıcaklıklı KL kullanılabilir.
- **Öznitelik düzeyi.** Omurga ya da öznitelik piramidi (FPN) çıktıları 6. bölümdeki gibi izdüşümle eşleştirilir. Yine arka plan baskındır; kayıp çoğu zaman nesne çevresindeki bir maskeyle sınırlanır.
- **Eşleme sorunu.** Sınıf ve kutu düzeyinde öğretmenle öğrencinin *aynı* konumu karşılaştırması gerekir. Aynı çapa düzeni ve aynı adımlı (stride) çıkış haritaları bunu kolaylaştırır. Küme tahmini yapan modellerde (eşleştirme ile atanan sorgular) öğrencinin *k*. sorgusu öğretmenin *k*. sorgusuyla aynı nesneye bakmaz; önce eşleme gerekir.

#### 8. Öğretmen-öğrenci kapasite farkı ve ara öğretmen

Daha iyi öğretmen her zaman daha iyi öğrenci vermez. Öğrenci öğretmenin fonksiyonunu temsil edemeyecek kadar küçükse, yumuşak hedefe uyamaz. Hinton ve diğ. (§1) bunu öngörür: küçük model yumuşak hedefe tam uyamaz; doğru cevaba doğru yanılmak yararlıdır (bu yüzden sert etiket terimi eklenir). MNIST deneyi (§3) kapasitenin sıcaklık seçimini de değiştirdiğini gösterir: çok küçük öğrencide ara sıcaklık (2,5–4) daha iyidir; 5. bölümdeki yorumla, küçük öğrenci çok negatif logitleri eşleştirmeye kapasite harcamamalıdır.

Fark çok büyükse iki pratik çare vardır:

- **Ara öğretmen (teacher assistant).** Büyük öğretmen önce orta boy bir modele, o da küçük öğrenciye damıtılır. Her adımda kapasite farkı küçüktür.
- **Öğretmenden ilklendirme.** Mimariler uyumluysa öğrenci öğretmenin ağırlıklarının bir alt kümesiyle başlatılır. DistilBERT her iki katmandan birini alır (§3, "Student initialization"); rastgele ilklendirme 3,69 GLUE puanı kaybettirir (Tablo 4).

#### 9. Öğrenci mimarisi: FLOP, parametre ve gecikme farklı şeylerdir

Damıtma öğrencinin doğruluğunu artırır; hızını değiştirmez. Hız mimarinin, donanımın ve çalışma biçiminin (batch, duyarlık) sonucudur. Üç ölçünün farkı Aşama 5, Ders 0006 §9'da işlendi; burada öğrenci seçimi açısından kısa tekrar:

- **Parametre** depolama ve ağırlık belleğini belirler. Batch 1'de ağırlık okuma bellek trafiğinin büyük kısmı olabilir; büyük batch'te ağırlık bir kez okunur, etkisi azalır.
- **FLOP** aritmetik işi belirler. Hesap sınırlı katmanda süreyle orantılıdır; bellek sınırlı katmanda değildir (Ders 0001, roofline).
- **Gecikme** ölçülür, hesaplanmaz. Batch 1'de çekirdek sayısı ve başlatma yükü (Ders 0004) baskın olabilir: derinlik (katman sayısı) genişlikten daha pahalıdır.

Birincil kaynaktan bir gözlem: DistilBERT yazarları (§3) gizli boyuttaki değişikliklerin, sabit parametre bütçesinde, hesap verimine katman sayısındaki değişikliklerden daha az etki ettiğini bulur; bu yüzden katman sayısını yarıya indirir. Sonuç: %40 daha az parametre, CPU'da batch 1 ile %60 daha hızlı çıkarım (§4.1, Tablo 3). Parametre %40 azalırken gecikme kazancı daha büyüktür; çünkü kesilen şey ardışık katmanlardır. Kodun 5. bölümü ResNet-50 ile ResNet-18'in üç ölçüsünü yan yana koyar.

#### 10. Bileşik ölçekleme ile öğrenci boyutu seçimi

EfficientNet (Tan ve Le, 2019) bir taban ağı derinlik, genişlik ve çözünürlükte birlikte ölçekler: `d = α^ϕ`, `w = β^ϕ`, `r = γ^ϕ`. FLOP yaklaşık *d* *w*²*r*² ile ölçeklenir; *αβ*²*γ*² ≈ 2 kısıtı her *ϕ* adımında FLOP'u iki katına çıkarır. Bu kısıtın türetmesi Aşama 5, Ders 0006'dadır. (Bu bölümdeki *α*, damıtma kaybının *α*'sı değildir; EfficientNet'in derinlik tabanıdır. Karışmasın diye bu bölümün dışında *α* yalnız damıtma ağırlığıdır.)

Öğrenci için soru tersidir: taban ağın FLOP'unun `ρ < 1` katı bir model istiyoruz. *ϕ*'yi bulalım:

![Türetme kartı: 10. Bileşik ölçekleme ile öğrenci boyutu seçimi](gorsel/k6-tur-05.png)

*Türetme kartı: Bileşik ölçekleme ile öğrenci boyutu seçimi (adımlar numaralı).*

Dikkat: makale *ϕ*'yi yalnız artı yönde (B1–B7) kullanır. Negatif *ϕ* bir dış değerlemedir (extrapolation): katsayılar küçük taban ağda büyütme için arandı. Ayrıca blok ve kanal sayıları tamsayıya yuvarlanır; Aşama 5, Ders 0006'da yuvarlamanın küçük ağda gerçek FLOP oranını kuramdan saptırdığı görüldü. Bileşik ölçekleme ilk aday boyutu verir; son karar ölçülen gecikmeyle verilir.

#### 11. MobileNetV4: evrensel ters darboğaz (UIB) ve donanıma duyarlı tasarım

Derinlik ayrık evrişim Aşama 5, Ders 0002'de; MobileNetV1-V3 ve ters artık blok Aşama 5, Ders 0006'da işlendi. MobileNetV4 (Qin ve diğ., 2024) ters darboğazı genelleştirir. Evrensel ters darboğaz (Universal Inverted Bottleneck, UIB) bloğunda iki *isteğe bağlı* derinlik evrişimi vardır: biri genişletmeden önce (başlangıç DW), biri genişletme ile izdüşüm arasında (orta DW). İkisinin var/yok durumu dört biçim verir:

![UIB bloğunun dört biçimi](gorsel/k6-sek-04.png)

*Şekil 4. UIB'nin dört biçimi. Turuncu kutular isteğe bağlı derinlik evrişimleridir. IB, MobileNetV2'nin ters darboğazıdır. FFN iki 1×1 evrişimdir (dönüştürücüdeki ileri beslemeli katmanın evrişim karşılığı). ExtraDW iki derinlik evrişimini de taşır.*

Giriş ve çıkış *C* kanal, genişleme *e*, çekirdek *k*, adım 1 olsun. Piksel başına çarpma-toplama (MAC) sayısını parça parça yazalım:

- 1×1 genişletme: her çıkış kanalı *C* girdiyi toplar, *eC* çıkış kanalı var: *eC*².
- 1×1 izdüşüm: *eC* girdi, *C* çıkış: *eC*².
- Orta DW: *eC* kanalın her birinde *k*²: *eCk*².
- Başlangıç DW: *C* kanalın her birinde *k*²: *Ck*².

![Formül: \text{FFN}: 2eC^2,\quad \text{IB}: 2eC^2 + eCk^2,\quad \text{ConvNext}: 2eC^2 + Ck^2,\quad \text{ExtraDW}: 2eC^2 + eCk^2 + Ck^2](gorsel/k6-form-06.png)

*C* = 96, *e* = 4, *k* = 3: 2*eC*² = 73 728, *eCk*² = 3 456, *Ck*² = 864. İki derinlik evrişiminin toplam MAC payı yaklaşık %5,5'tir (4 320 / 78 048); ama alıcı alanı (receptive field) büyütürler. ExtraDW, bir bloğa iki derinlik evrişimiyle ucuz biçimde daha geniş alıcı alan ve derinlik ekler. Derinlik evrişiminin bedeli MAC değil, bellek trafiği ve ayrı çekirdektir (Önce hatırla, Soru 3). Kodun 4. bölümü dört biçimin parametre, FLOP ve batch 1 gecikmesini ölçer.

**Donanıma duyarlı tasarım.** MobileNetV4 tek bir cihaz için değil, birçok cihaz (mobil CPU, DSP, GPU, hızlandırıcılar) için aynı anda iyi olmayı hedefler. Araç roofline modelidir (Ders 0001): bir katmanın süresi kabaca max(MAC/*P*ₜₑₚₑ, bayt/*B*). Kırılma noktası düşük cihazda (CPU) MAC baskındır; yüksek cihazda (hızlandırıcı) bellek trafiği baskındır. Bu yüzden ağın erken katmanları (büyük çözünürlük, az kanal) yoğun evrişim ya da genişletme ile derinlik evrişimini birleştiren "kaynaşmış" (fused) ters darboğazla, geç katmanları UIB ile kurulur. Her katmanda dört biçimden hangisinin kullanılacağını mimari arama seçer. Bu dersin dersi şudur: öğrenciyi seçerken hedef donanımda ölç; MAC sayısı yalnız ön elemedir.

#### 12. Budama mı damıtma mı: gecikme bütçesine göre karar

Gecikme bütçesi `t_b`, elindeki eğitilmiş model *M*, ölçülen gecikmesi `t_M` olsun.

![Tablo](gorsel/k6-tab-01.png)

Yöntemler birbirini dışlamaz. Yaygın sıra: öğrenciyi seç → damıt → yapısal buda (isteğe bağlı) → nicemle. Kanal budamasından sonraki ince ayar da damıtma kaybıyla yapılabilir; öğretmen budanmamış modeldir. Tablodaki eşikler kesin kural değildir; başlangıç noktasıdır. Karar her zaman hedef donanımda ölçülen gecikmeyle doğrulanır.

### Elle örnek: üç sınıf, iki sıcaklık

*C* = 3. Gerçek etiket *y* = 0. Öğretmen logitleri *v* = (2; 0; −2), öğrenci logitleri *z* = (1; 0; −1). İkisinin ortalaması 0'dır; 5. bölümdeki koşul baştan sağlanır. *α* = 0,1. Sayılar 4–5 basamağa yuvarlanmıştır; kodun 1. bölümü tam değerleri basar.

#### Adım 1: *T* = 1

- Öğretmen: *e*² = 7,3891, *e*⁰ = 1, *e*⁻² = 0,1353. Toplam 8,5244. *p* = (0,8668; 0,1173; 0,0159).
- Öğrenci: *e*¹ = 2,7183, 1, *e*⁻¹ = 0,3679. Toplam 4,0862. *q* = (0,6652; 0,2447; 0,0900).
- KL terimleri *p*ᵢ ln(*p*ᵢ/*q*ᵢ): 0,8668·ln(1,3030) = 0,22942; 0,1173·ln(0,4793) = −0,08626; 0,0159·ln(0,1767) = −0,02755. Toplam KL = 0,11561. Tek tek terimler eksi olabilir; toplam her zaman ≥ 0'dır (Gibbs eşitsizliği, Aşama 1, Ders 0006).
- Gradyan (*q* − *p*)/*T* = (−0,20157; 0,12742; 0,07415). Bileşenlerin toplamı 0'dır: softmax gradyanı her zaman toplamı sıfır olan bir vektördür (Σ *q* = Σ *p* = 1).

#### Adım 2: *T* = 4

- Öğretmen: *v*/4 = (0,5; 0; −0,5). `e^(0,5) = 1,6487`, 1, `e^(−0,5) = 0,6065`. Toplam 3,2553. *p* = (0,5065; 0,3072; 0,1863).
- Öğrenci: *z*/4 = (0,25; 0; −0,25). 1,2840, 1, 0,7788. Toplam 3,0628. *q* = (0,4192; 0,3265; 0,2543).
- KL terimleri: 0,09576; −0,01872; −0,05793. KL = 0,01911. Değer *T* = 1'dekinin yaklaşık altıda biri: dağılımlar yumuşayınca birbirine yaklaşır.
- Gradyan (*q* − *p*)/4 = (−0,02181; 0,00482; 0,01699). *T* = 1'dekinin yaklaşık onda biri.
- *T*² = 16 ile çarpılmış gradyan: (−0,34901; 0,07720; 0,27181). Büyüklük yeniden *T* = 1'deki düzeye çıkar (4. bölüm).
- Logit eşleştirme yaklaşımı (5. bölüm): (*z* − *v*)/(*C* *T*²) = (−1; 0; 1)/48 = (−0,02083; 0; 0,02083). Gerçek gradyana yakın; fark *T* = 4'ün logitlere göre henüz çok büyük olmamasından gelir. *T* büyüdükçe fark kapanır (kodun 2. bölümü).

#### Adım 3: karanlık bilgi gradyanda

Sınıf 2'nin gradyanının sınıf 0'ınkine oranına bak. *T* = 1'de 0,07415/0,20157 = 0,37. *T* = 4'te 0,27181/0,34901 = 0,78. Yüksek sıcaklıkta öğrenci, öğretmenin "sınıf 2'ye sınıf 1'den az benzer" bilgisine çok daha fazla ağırlık verir. Bu bilgi *T* = 1'de 0,0159'luk olasılıkta saklıydı.

#### Adım 4: birleşik kayıp (*T* = 4, *α* = 0,1)

- Sert terim: `L_CE = −ln q_0^1 = −ln 0,66524 = 0,40761`.
- Yumuşak terim: *T*² KL = 16·0,01911 = 0,30576.
- *L* = 0,1·0,40761 + 0,9·0,30576 = 0,04076 + 0,27518 = 0,31594. Kod 0,31591 basar; 0,00003'lük fark, KL değerinin yuvarlanmasından gelir.
- Gradyan: sert kısım `α (q^1 − e_y) = 0,1·(−0,33476; 0,24473; 0,09003) = (−0,03348; 0,02447; 0,00900)`. Yumuşak kısım 0,9·(−0,34901; 0,07720; 0,27181) = (−0,31411; 0,06948; 0,24463). Toplam ∂*L*/∂*z* = (−0,34758; 0,09395; 0,25363).

Okuma: *α* = 0,1 ile gradyanın büyük kısmı yumuşak terimden gelir. Sert terim yine de sınıf 0'ı (doğru cevap) yukarı iter. Hinton ve diğ.'nin dediği gibi öğrenci yumuşak hedefe tam uyamazsa "doğru cevaba doğru yanılmak" yararlıdır.

### Kod: damıtma kaybı, T ve α taraması, UIB, öğretmen-öğrenci ölçümü

Dosya: `asama-8/kod/0011_damitma.py`. Her aşama ayrı süreçtir; hepsi GPU kuralıyla (tek GPU süreci ve bellek kapısı) çalışır:

```
asama-8\.venv-gpu\Scripts\python.exe araclar\gpu_calistir.py asama-8\.venv-gpu\Scripts\python.exe -X utf8 asama-8\kod\0011_damitma.py --asama denetim ogretmen
(sonra) ... --asama tarama
(sonra) ... --asama ek1
(sonra) ... --asama ek2
(sonra) ... --asama ciz
```

Ortam: PyTorch 2.15.0+cu132, torchvision 0.29.2, Matplotlib; GPU RTX 5070 Ti, canlı bir uygulamayla paylaşılır (gecikme ölçümleri bu yüzden gürültülüdür; UIB ölçümünün iki koşusunda p50 değerleri %30–40 oynadı, sıralama aynı kaldı). Veri: CIFAR-10 (50 000 eğitim, 10 000 test; GPU'da veri artırma: 4 piksel dolgu, rastgele kırpma, yatay çevirme). Modeller torchvision ResNet-50 ve ResNet-18 iskeletidir; 32×32 girdi için ilk evrişim 3×3 adım 1, maxpool yok, ImageNet ağırlığı yok. Öğretmen 30 epoch, öğrenci 15 epoch eğitilir: SGD (Nesterov, momentum 0,9, ağırlık sönümü 5×10⁻⁴), OneCycle, bf16 karma duyarlık. Tohum sabittir. Doğruluk 10 000 test örneğinde ölçülür; standart hata √(0,925·0,075/10⁴) = 0,0026, yani 0,26 puandır. Bundan küçük farklar tek koşuda ayırt edilemez.

Ders 0005'in ölçüm yardımcısı (`0005_cikarim_profili.py`: `olc`, `ozet`) içe aktarılır; yeniden yazılmadı.

**Çekirdek işlev 1: sıcaklıklı softmax ve damıtma kaybı.** Matematik 1–3 ve 5. bölümler. `kl_div`'in argüman sırasına ve `batchmean`'e dikkat (Hata 1, 2).

```
def sicak_softmax(z, T):
    """p_i = exp(z_i/T) / sum_j exp(z_j/T); en büyük logit çıkarılarak (taşma önlemi)."""
    u = z / T
    u = u - u.max(dim=-1, keepdim=True).values
    e = torch.exp(u)
    return e / e.sum(dim=-1, keepdim=True)
```

```
def damitma_kaybi(z_s, z_t, y, T, alfa):
    """L = alfa * CE(y, p_s) + (1 - alfa) * T^2 * KL(p_t^T || p_s^T); batch ortalaması."""
    ce = F.cross_entropy(z_s, y)                              # sert hedef, T = 1
    log_q = F.log_softmax(z_s / T, dim=1)                     # öğrencinin log olasılığı, sıcaklık T
    p = F.softmax(z_t / T, dim=1)                             # öğretmenin yumuşak hedefi
    kl = F.kl_div(log_q, p, reduction="batchmean")            # sum p (ln p - ln q) / B
    return alfa * ce + (1 - alfa) * T * T * kl, ce, kl
```

**Çekirdek işlev 2: UIB bloğu.** Matematik 11. bölüm. Başlangıç ve orta derinlik evrişimi isteğe bağlıdır; dört biçim iki bayraktan çıkar.

```
class UIB(nn.Module):
    """MobileNetV4 evrensel ters darboğaz: [isteğe bağlı başlangıç DW] -> 1x1 genişlet ->
    [isteğe bağlı orta DW] -> 1x1 izdüşüm. Adım: orta DW varsa onda, yoksa başlangıç DW'de."""

    def __init__(self, c_in, c_out, genis, k_bas=None, k_orta=None, adim=1):
        super().__init__()
        c_ara = c_in * genis
        kat = []
        if k_bas:
            s = adim if not k_orta else 1
            kat += [nn.Conv2d(c_in, c_in, k_bas, s, k_bas // 2, groups=c_in, bias=False),
                    nn.BatchNorm2d(c_in)]                     # başlangıç DW: aktivasyon yok
        kat += [nn.Conv2d(c_in, c_ara, 1, bias=False), nn.BatchNorm2d(c_ara), nn.ReLU(inplace=True)]
        if k_orta:
            kat += [nn.Conv2d(c_ara, c_ara, k_orta, adim, k_orta // 2, groups=c_ara, bias=False),
                    nn.BatchNorm2d(c_ara), nn.ReLU(inplace=True)]
        kat += [nn.Conv2d(c_ara, c_out, 1, bias=False), nn.BatchNorm2d(c_out)]
        self.govde = nn.Sequential(*kat)
        self.artik = adim == 1 and c_in == c_out

    def forward(self, x):
        y = self.govde(x)
        return x + y if self.artik else y
```

**Çekirdek işlev 3: eğitim adımı.** Öğretmen donmuş ve `no_grad` içinde; aynı artırılmış batch iki modelden geçer (Hata 4, 5). `beta > 0` ise öznitelik damıtma terimi eklenir (Matematik 6. bölüm). Özet gösterim; tam hâli dosyadaki `egit` işlevindedir.

```
with torch.autocast("cuda", torch.bfloat16):
    z = m(normalle(xte[i:i + bs]))
dogru += (z.argmax(1) == yte[i:i + bs]).sum().item()
rn dogru / len(xte)


o_grad()
t_topla(m, xte, bs=1000):
al()
= []
i in range(0, len(xte), bs):
with torch.autocast("cuda", torch.bfloat16):
    out.append(m(normalle(xte[i:i + bs])).float())
rn torch.cat(out)


(ogrenci, xtr, ytr, xte, yte, epoch, tohum, ogretmen=None, T=4.0, alfa=0.1,
 beta=0.0, izdusum=None, bs=256, lr=0.1, etiket=""):
GD (Nesterov, momentum 0,9, wd 5e-4) + OneCycle. ogretmen verilirse damıtma kaybı;
 > 0 ise layer3 öznitelik damıtma (izdüşüm 1x1 evrişim + BN)."""
torch.Generator(device=CIHAZ).manual_seed(tohum)
ms = list(ogrenci.parameters()) + (list(izdusum.parameters()) if izdusum else [])
= torch.optim.SGD(params, lr=lr, momentum=0.9, nesterov=True, weight_decay=5e-4)
_say = epoch * (len(xtr) // bs)
= torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=adim_say, pct_start=0.15)
 time.perf_counter()
ep in range(epoch):
ogrenci.train()
if izdusum:
    izdusum.train()
sira = torch.randperm(len(xtr), device=CIHAZ, generator=g)
for i in range(len(xtr) // bs):
    idx = sira[i * bs:(i + 1) * bs]
    x, y = artir(xtr[idx], g), ytr[idx]
    with torch.autocast("cuda", torch.bfloat16):
        if ogretmen is None:
            z_s = ogrenci(x)
            kayip = F.cross_entropy(z_s.float(), y)
        else:
            with torch.no_grad():
                f_t, z_t = ileri_ozellikli(ogretmen, x) if beta > 0 else (None, ogretmen(x))
            if beta > 0:
                f_s, z_s = ileri_ozellikli(ogrenci, x)
            else:
                z_s = ogrenci(x)
            kayip, _, _ = damitma_kaybi(z_s.float(), z_t.float(), y, T, alfa)
            if beta > 0:
                kayip = kayip + beta * F.mse_loss(izdusum(f_s).float(), f_t.float())
```

**Çıktı** (`kod/cikti/0011_cikti.txt`, birebir; Python uyarı satırları alınmadı, aşama başlıkları eklendi; süreler her çalıştırmada değişir). Önce Bölüm 1–5: elle örnek, *T*² denetimi, bileşik ölçekleme, UIB, öğretmen-öğrenci ölçümü.

```
torch 2.15.0+cu132, torchvision 0.29.2+cu132, GPU NVIDIA GeForce RTX 5070 Ti
=== 1. Elle örnek: C = 3, y = 0, alfa = 0.1 ===
T=1: p_t=[0.8668 0.1173 0.0159]  p_s=[0.6652 0.2447 0.09  ]  KL=0.11561
     dKL/dz autograd=[-0.20157  0.12742  0.07415]  (q-p)/T=[-0.20157  0.12742  0.07415]  logit eşleştirme (z-v)/(C T^2)=[-0.33333  0.       0.33333]
     T^2 * dKL/dz = [-0.20157  0.12742  0.07415]
T=4: p_t=[0.5065 0.3072 0.1863]  p_s=[0.4192 0.3265 0.2543]  KL=0.01911
     dKL/dz autograd=[-0.02181  0.00482  0.01699]  (q-p)/T=[-0.02181  0.00482  0.01699]  logit eşleştirme (z-v)/(C T^2)=[-0.02083  0.       0.02083]
     T^2 * dKL/dz = [-0.34901  0.0772   0.27181]
T=4, alfa=0.1: CE=0.40761  KL=0.01911  L = 0.1*CE + 0.9*16*KL = 0.31591
     dL/dz = [-0.34758  0.09395  0.25363]
sıfırdan KL - F.kl_div (batchmean), T=1: fark 4.77e-07 (eşik 1e-5: GEÇTİ)
sıfırdan KL - F.kl_div (batchmean), T=4: fark 5.96e-08 (eşik 1e-5: GEÇTİ)
reduction='mean' / 'batchmean' = 0.1000 (= 1/C = 0.1)

=== 2. Gradyan büyüklüğü ve T^2; yüksek T'de logit eşleştirme ===
sert CE gradyanı |q - y| ortalama normu: 1.0701
   T    |dKL/dz|  T^2*|dKL/dz|  logit eşl. göreli hata
   1    0.728788       0.72879                 0.75278
   2    0.207687       0.83075                 0.50388
   4    0.052003       0.83205                 0.29774
   8    0.012890       0.82496                 0.15680
  16    0.003213       0.82245                 0.07948
  32    0.000803       0.82178                 0.03989
  64    0.000201       0.82161                 0.01996
T^2*|grad| oranı T=64/T=32: 0.9998 (1'e yakın; eşik |1-oran| < 0.01: GEÇTİ)
logit eşleştirme göreli hatası: T=64'te 0.01996; hata*T oranı T=64/T=32: 1.001 (O(1/T) ise 1; eşik |1-oran| < 0.01: GEÇTİ)
hata*T: T=4: 1.191  T=8: 1.254  T=16: 1.272  T=32: 1.276  T=64: 1.278

=== 3. Bileşik ölçekleme ile öğrenci boyutu (alfa=1.2, beta=1.1, gamma=1.15) ===
alfa*beta^2*gamma^2 = 1.9203
FLOP oranı 0.500: phi=-1.062  d=0.824  w=0.904  r=0.862  r*224=193  d*w^2*r^2=0.5000
FLOP oranı 0.250: phi=-2.125  d=0.679  w=0.817  r=0.743  r*224=166  d*w^2*r^2=0.2500
FLOP oranı 0.125: phi=-3.187  d=0.559  w=0.738  r=0.641  r*224=143  d*w^2*r^2=0.1250

=== 4. UIB dört biçim: C=96, 28x28, genişleme 4, k=3 (FP32, batch 1) ===
biçim             parametre     MFLOP   p50 ms
ExtraDW              79,968    122.38    0.208
IB                   78,912    121.02    0.197
ConvNext-benzeri     75,744    116.96    0.127
FFN                  74,688    115.61    0.121

=== 5. Öğretmen ve öğrenci: parametre, FLOP, gecikme (FP32, 32x32) ===
resnet50: parametre 23,520,842  GFLOP/görüntü 2.596  evrişim 53  batch1 p50 4.079 ms (p95 8.850)  batch256 p50 61.011 ms -> 4,196 görüntü/s
resnet18: parametre 11,173,962  GFLOP/görüntü 1.111  evrişim 20  batch1 p50 1.418 ms (p95 3.363)  batch256 p50 11.760 ms -> 21,768 görüntü/s
oranlar (öğretmen/öğrenci): parametre 2.10  FLOP 2.34  batch1 gecikme 2.88  batch256 gecikme 5.19

tepe GPU belleği: 3701 MiB
```

- **Bölüm 1.** Elle örnek bölümündeki her sayıyı tekrarlar. Sıfırdan KL ile `F.kl_div` farkı 10⁻⁷ düzeyindedir. `reduction="mean"` ile `"batchmean"` oranı tam 0,1000 = 1/*C* (Hata 2, Sınav 3).
- **Bölüm 2.** |∇KL|, *T* = 1'den 64'e 0,7288'den 0,000201'e düşer (3 600 kat; *T*² = 4096'ya yakın). *T*²|∇KL| ise *T* ≥ 2 için 0,83–0,82'de kalır. Sert CE gradyanının normu 1,07'dir: *T*² çarpanıyla iki terim aynı ölçekte kalır (Matematik 4). Logit eşleştirme göreli hatası 1/*T* gibi düşer; hata×*T* 1,19, 1,25, 1,27, 1,276, 1,278 ile *T* = 64'te yatay kalır (Matematik 5, adım 8). Önceki bir denemede eşik "*T* = 64'te hata < 0,01" idi; hata 0,02 çıktı. Eşik yanlış kuruluydu: *O*(1/*T*) bir hata için doğru sınama hata×*T*'nin sabitliğidir; kod artık onu sınar.
- **Bölüm 3.** Dörtte bir FLOP için *ϕ* = −2,125, *d* = 0,679, *w* = 0,817, *r* = 0,743 (224 piksel 166'ya iner). Kontrol: *d* *w*²*r*² = 0,2500.
- **Bölüm 4.** UIB'nin dört biçimi. FFN'den ExtraDW'ye FLOP yalnız %5,9 artar (115,61 → 122,38 MFLOP); parametre %7,1 artar (74 688 → 79 968). Batch 1 gecikmesi ise 0,121'den 0,208 ms'ye çıkar (1,7 kat). Derinlik evrişimi az FLOP'tur ama ayrı bir çekirdek ve bellek trafiğidir (Matematik 9 ve 11). Sayılar bu GPU'ya ve ölçüm anına bağlıdır.
- **Bölüm 5.** ResNet-50 öğretmen 23 520 842 parametre ve 2,596 GFLOP/görüntü; ResNet-18 öğrenci 11 173 962 parametre ve 1,111 GFLOP. Oranlar: parametre 2,10; FLOP 2,34; batch 1 gecikme 2,88; batch 256 gecikme 5,19. Üç ölçü üç farklı oran verir. Evrişim sayısı oranı 53/20 = 2,65'tir ve batch 1 gecikme oranına FLOP oranından yakındır; büyük batch'te hesap ve bellek trafiği öne çıkar. (FLOP sayacı çarpma ve toplamı ayrı sayar: 1 MAC = 2 FLOP.)

**Bölüm 6–9: öğretmen, *T* taraması, *α* taraması, öznitelik damıtma, az veri, şekiller.** Öğretmen ayrı bir süreçte 485 s'de eğitildi. `tarama` aşaması ağırlığı yükleyince doğruluğu 93,46 ölçtü (0,01 puanlık fark: bf16 çekirdeklerinin sıralaması deterministik değildir).

```
=== 6. Öğretmen: ResNet-50 (CIFAR gövdesi), 30 epoch, sıfırdan ===
öğretmen ResNet-50                 test doğruluğu  93.47%   süre  485.0 s

tepe GPU belleği: 3701 MiB
```

```
torch 2.15.0+cu132, torchvision 0.29.2+cu132, GPU NVIDIA GeForce RTX 5070 Ti
=== 7. Öğrenci ResNet-18, 15 epoch: taban ve T taraması (alfa = 0.1) ===
öğretmen test doğruluğu (yüklenen): 93.46%
taban (yalnız CE), tohum 0         test doğruluğu  91.60%   süre   66.7 s
taban (yalnız CE), tohum 1         test doğruluğu  91.33%   süre   65.0 s
damıtma T=1, alfa=0.1              test doğruluğu  91.33%   süre  138.1 s
damıtma T=2, alfa=0.1              test doğruluğu  92.13%   süre  141.3 s
damıtma T=4, alfa=0.1              test doğruluğu  92.57%   süre  139.8 s
damıtma T=8, alfa=0.1              test doğruluğu  92.77%   süre  139.8 s

tepe GPU belleği: 2033 MiB
```

```
torch 2.15.0+cu132, torchvision 0.29.2+cu132, GPU NVIDIA GeForce RTX 5070 Ti
=== 8a. alfa taraması (T = 4) ve ikinci tohum ===
damıtma T=4, alfa=0.0              test doğruluğu  92.50%   süre  140.0 s
damıtma T=4, alfa=0.5              test doğruluğu  92.59%   süre  135.8 s
damıtma T=4, alfa=0.9              test doğruluğu  91.77%   süre  136.4 s
damıtma T=4, alfa=0.1, tohum 1     test doğruluğu  92.45%   süre  136.6 s

tepe GPU belleği: 1166 MiB
```

```
torch 2.15.0+cu132, torchvision 0.29.2+cu132, GPU NVIDIA GeForce RTX 5070 Ti
=== 8b. öznitelik damıtma ve az veri ===
logit + öznitelik (beta=1), T=4    test doğruluğu  92.57%   süre  147.7 s
az veri (%10), yalnız CE           test doğruluğu  77.39%   süre   63.4 s
az veri (%10), damıtma T=4         test doğruluğu  86.17%   süre  133.0 s

tepe GPU belleği: 1377 MiB
```

```
torch 2.15.0+cu132, torchvision 0.29.2+cu132, GPU NVIDIA GeForce RTX 5070 Ti
=== 9. Özet tablo ===
öğretmen ResNet-50: 93.47%
taban ResNet-18 (tohum 0, 1): 91.60%, 91.33%  ortalama 91.47%
damıtma T=1, alfa=0.1: 91.33%  (taban ortalamasına göre -0.13)
damıtma T=2, alfa=0.1: 92.13%  (taban ortalamasına göre +0.67)
damıtma T=4, alfa=0.1: 92.57%  (taban ortalamasına göre +1.11)
damıtma T=8, alfa=0.1: 92.77%  (taban ortalamasına göre +1.31)
damıtma T=4, alfa=0.0: 92.50%
damıtma T=4, alfa=0.5: 92.59%
damıtma T=4, alfa=0.9: 91.77%
damıtma T=4, alfa=0.1, tohum 1: 92.45%
logit + öznitelik: 92.57%
az veri: yalnız CE 77.39%  damıtma 86.17%  fark +8.78
görüntü 0 (gerçek: kedi), T=1: kedi=0.9579 köpek=0.0421 kurbağa=0.0000 otomobil=0.0000
görüntü 0 (gerçek: kedi), T=4: kedi=0.6326 köpek=0.2896 kurbağa=0.0190 otomobil=0.0147
görüntü 0 (gerçek: kedi), T=16: kedi=0.2181 köpek=0.1794 kurbağa=0.0908 otomobil=0.0852
şekiller: 0011_tarama.png, 0011_sicaklik.png

tepe GPU belleği: 478 MiB
```

![T taraması ve alfa taraması: test doğruluğu](gorsel/k6-sek-05.png)

*Şekil 5. Sol: *T* taraması (*α* = 0,1). *T* = 1'de damıtma tabandan ayırt edilemez; *T* = 2, 4, 8 ile doğruluk artar. Sağ: *α* taraması (*T* = 4). *α* ≤ 0,5 için düz bir plato; *α* = 0,9 (sert etiket baskın) 0,8 puan geride.*

![Öğretmenin yumuşak hedefi ve T kare çarpanı gradyan eğrisi](gorsel/k6-sek-06.png)

*Şekil 6. Sol: öğretmenin bir test görüntüsü (gerçek sınıf kedi) için üç sıcaklıktaki çıktısı, log ölçekte. Sağ: Bölüm 2'nin eğrisi. |∇KL|, *T*⁻² ile düşer; *T*² çarpanı eğriyi yatay yapar ve sert CE gradyanıyla aynı büyüklüğe getirir.*

**Sonuç tablosu** (test doğruluğu; ResNet-18, CIFAR-10, 15 epoch; öğretmen 30 epoch):

![Tablo](gorsel/k6-tab-02.png)

**Okuma.**

- İki tohum arasındaki fark 0,27 puandır (taban 91,60 ve 91,33; damıtma *T* = 4 için 92,57 ve 92,45: 0,12). *T* = 1 damıtma tabandan ayırt edilemez. *T* ≥ 2 kazançları (+0,67, +1,11, +1,31) bu gürültünün üstündedir. *T* = 4 ile *T* = 8 arasındaki 0,20 puan gürültü düzeyindedir: eğilim artandır, ama bu veriyle sıralama kanıtlanmaz.
- Damıtma öğretmen-taban açığının (2,00 puan) yaklaşık yarısını kapatır: *T* = 4 için 1,11/2,00 = 0,55. Öğretmenin 93,47'sine ulaşılmaz.
- *α* taramasında *α* ∈ {0; 0,1; 0,5} için doğruluk 92,50–92,59'da düz kalır; farklar gürültü içindedir. *α* = 0,9 belirgin geride (91,77). Bu görevde ve bu öğretmenle sert etiket terimi çok az katkı verir; Hinton ve diğ.'nin "sert hedefe düşük ağırlık" önerisiyle uyumludur. Başka veri kümesine taşınacağı varsayılmaz.
- Öznitelik damıtma (layer3, izdüşüm 256 → 1024, *β* = 1) bu ayarda ek kazanç vermedi (92,57; yalnız logit için de 92,57). *β* ve katman seçimi ayarlanmadı; "işe yaramaz" sonucu çıkarılmaz.
- Etki en büyüğü az veride: %10 veriyle (5 000 görüntü, aynı adım sayısı) damıtma 8,78 puan kazandırır. Bu, Hinton ve diğ.'nin §6'sındaki düzenlileştirme etkisinin CIFAR-10'daki karşılığıdır. Öğretmen tam veride eğitilmiştir; bu deney öğretmenin bilgisinin aktarımını ölçer, etiketsiz veri deneyi değildir.
- Maliyet: damıtma eğitimi tabandan yaklaşık 2,1 kat uzundur (139,8 s ve 66,7 s). Öğretmenin ileri geçişi her adımda çalışır. Çıkarımda ek maliyet yoktur.
- Gecikme ve doğruluk birlikte: ResNet-18 öğrenci öğretmenden batch 1'de 2,88, batch 256'da 5,19 kat hızlıdır (Bölüm 5). Damıtmayla 0,90 puan geridedir (92,57 ve 93,47); damıtmasız 2,00 puan geride. Hız mimariden gelir; doğruluk açığının yarısı damıtmayla kapanır.

Bu sayılar tek öğretmenle, 15 epoch'luk kısa çizelgeyle ve CIFAR-10 ile alındı. Uzun çizelgede damıtmanın kazancı küçülebilir. Sonucu başka veri kümesine ya da tespite ölçmeden taşıma.

### Sık yapılan hatalar

**Hata 1: F.kl\_div argümanlarını yanlış vermek.** Belirti: kayıp eksi çıkar ya da öğrenci hiçbir şey öğrenmez. Neden: `F.kl_div(girdi, hedef)` girdinin *log olasılık*, hedefin *olasılık* olmasını bekler ve Σ hedef·(ln hedef − girdi) hesaplar. Öğrencinin olasılığını (log değil) ya da öğretmeni ilk argümana vermek başka bir nicelik hesaplar. Düzeltme: `F.kl_div(F.log_softmax(z/T, 1), F.softmax(v/T, 1), reduction="batchmean")`.

**Hata 2: reduction="mean" kullanmak.** Belirti: damıtma terimi beklenenden *C* kat zayıf; *α* ayarı başka veri kümesine taşınmaz. Neden: `"mean"` toplamı batch × sınıf sayısına böler; KL'nin tanımı ise batch ortalamasıdır. Kodun 1. bölümünde oran tam 1/*C* = 0,1 çıktı. Düzeltme: `reduction="batchmean"`.

**Hata 3: T² çarpanını unutmak ya da T'yi iki tarafa farklı uygulamak.** Belirti: *T* büyütülünce damıtmanın etkisi kaybolur; en iyi *α* her *T*'de değişir. Neden: yumuşak gradyan 1/*T*² ile küçülür (4. bölüm). Öğretmeni *T* ile, öğrenciyi *T* = 1 ile yumuşatmak da yanlıştır: 5. bölümdeki eşleşme bozulur, öğrenciden imkânsız bir keskinlik farkı istenir. Düzeltme: KL'yi *T*² ile çarp; aynı *T*'yi iki modele uygula; sert terimde *T* = 1.

**Hata 4: Öğretmeni eğitim kipinde ya da gradyanla çalıştırmak.** Belirti: öğretmenin doğruluğu eğitim sırasında düşer; bellek iki katına çıkar. Neden: `train()` kipinde BatchNorm hareketli ortalamaları öğrencinin batch'leriyle güncellenir ve dropout açıktır. `no_grad` yoksa öğretmenin aktivasyonları geri geçiş için saklanır. Düzeltme: `ogretmen.eval()` ve `with torch.no_grad():`; öğretmen parametrelerini eniyileyiciye verme.

**Hata 5: Öğretmene artırılmamış, öğrenciye artırılmış girdi vermek.** Belirti: damıtma tabandan kötü çıkar. Neden: yumuşak hedef başka bir görüntü içindir; kırpılmış bir görüntü için öğretmenin söyleyeceği şey farklıdır. Önceden hesaplanmış öğretmen logitleri ile her epoch değişen artırma da aynı hataya düşer. Düzeltme: aynı artırılmış batch'i iki modelden geçir (bu dersin kodu böyle yapar) ya da artırmayı kapatıp logitleri bir kez hesapla.

**Hata 6: Tek tohumla küçük farkı "kazanç" diye raporlamak.** Belirti: başka tohumla yeniden koşunca sıralama değişir. Neden: CIFAR-10'da aynı ayarın iki tohum arasındaki farkı birkaç onda bir puandır; bu dersin kodunda taban iki tohumla koşuldu. Düzeltme: en az iki-üç tohum, aynı epoch ve aynı veri artırma; farkı tohum farkıyla karşılaştır.

**Hata 7: Öğrenciyi FLOP ya da parametreyle seçmek.** Belirti: "4 kat az FLOP" olan öğrenci hedef cihazda yalnız biraz hızlı çıkar. Neden: batch 1'de katman sayısı ve çekirdek başlatma yükü, bellek sınırlı derinlik evrişimleri baskındır (9. ve 11. bölüm). Düzeltme: aday öğrencileri hedef donanımda, hedef batch ve duyarlıkla ölç; sonra damıt.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Öğretmen logitleri *v* = (3; 1; 0). Sıcaklığı *T* = 1'den *T* = 10'a çıkarınca hangisi *değişmez*?

a) En büyük olasılığın değeri

b) Dağılımın entropisi

c) Sınıfların olasılık sırası (argmax dahil)

d) *q*₀/*q*₁ oranı

**Soru 2.** KL teriminin öğrenci logitine göre gradyanı (*q*ᵢ − *p*ᵢ)/*T*'dir. Yüksek *T*'de bu gradyan *T*'nin hangi kuvvetiyle küçülür ve neden?

a) 1/*T*²: *q*ᵢ − *p*ᵢ kendisi *O*(1/*T*)'dir, bir 1/*T* da dıştan gelir

b) 1/*T*: yalnız dıştaki 1/*T* çarpanı yüzünden

c) 1/*T*³: üç ayrı 1/*T* çarpanı vardır

d) Küçülmez: softmax olasılıkları her *T*'de toplamı 1 olan vektördür

**Soru 3.** PyTorch'ta `F.kl_div(log_q, p, reduction="mean")` ile `reduction="batchmean"` arasındaki oran, 10 sınıflı bir problemde nedir?

a) 1; iki seçenek aynı sonucu verir

b) 10; "mean" sonucu 10 kat büyütür

c) Batch boyutuna bağlıdır; sabit değildir

d) 0,1; "mean" ayrıca sınıf sayısına da böler

**Soru 4.** Öğrencinin layer3 çıktısı 256 × 8 × 8, öğretmeninki 1024 × 8 × 8. Öznitelik damıtmada izdüşüm katmanı için en doğru ifade hangisidir?

a) Öğretmenin çıktısına eklenir ve öğretmenle birlikte eğitilir

b) Öğrenciye eklenen 256 → 1024 kanallı 1×1 evrişimdir; eğitimden sonra atılır

c) Gerekmez; MSE farklı boyutlu tensörleri yayınlayarak (broadcast) karşılaştırır

d) Çıkarımda da kalır; öğrencinin doğruluğu ona bağlıdır

**Soru 5.** EfficientNet katsayıları *αβ*²*γ*² = 1,92 ile taban ağın FLOP'unun yaklaşık 1/2'si olan bir öğrenci için *ϕ* kaçtır?

a) *ϕ* ≈ −1,06

b) *ϕ* = −0,5

c) *ϕ* = −2

d) *ϕ* ≈ −0,52

### Kendin yap

1. **Elle türet ve doğrula.** *C* = 4, *v* = (3; 1; −1; −3), *z* = (1; 1; −1; −1), *T* = 2 için *p*, *q*, KL ve (*q* − *p*)/*T*'yi elle hesapla. Sonra `damitma_kaybi` ile autograd gradyanını karşılaştır. **Cevap:**  *v*/2 = (1,5; 0,5; −0,5; −1,5): üsler 4,4817; 1,6487; 0,6065; 0,2231, toplam 6,9600; *p* = (0,6439; 0,2369; 0,0871; 0,0321). *z*/2 = (0,5; 0,5; −0,5; −0,5): üsler 1,6487; 1,6487; 0,6065; 0,6065, toplam 4,5105; *q* = (0,3655; 0,3655; 0,1345; 0,1345). KL = 0,6439 ln(1,7617) + 0,2369 ln(0,6481) + 0,0871 ln(0,6476) + 0,0321 ln(0,2387) ≈ 0,3647 − 0,1028 − 0,0379 − 0,0460 = 0,178. Gradyan (*q* − *p*)/2 ≈ (−0,1392; 0,0643; 0,0237; 0,0512); bileşenler toplamı 0. Küçük yuvarlama farkları beklenir; autograd ile fark 10⁻⁶ düzeyinde olmalı.
2. **Ara öğretmen deneyi.** Bu dersin kodunu genişlet: ResNet-50 öğretmenden önce ResNet-34'e (ara öğretmen), ondan ResNet-18'e damıt. Doğrudan damıtma ile karşılaştır. Aynı epoch ve iki tohum kullan. Ayrıca öğrenciyi daha da küçült (genişliği yarıya indirilmiş bir ResNet-18 ya da `resnet18` ile sadece `layer1-2`) ve hangi kapasitede ara öğretmenin fark yarattığını ölç. **Cevap:**  Beklenen: ResNet-18 ile ResNet-50 arasındaki fark küçük olduğu için ara öğretmen belirgin kazanç vermez (fark tohum gürültüsü düzeyinde kalır). Öğrenci çok küçüldükçe (ör. yarım genişlik, iki aşama) doğrudan damıtmanın kazancı azalır ve ara öğretmen ile ara sıcaklık (*T* = 2–4) daha iyi olabilir; Hinton ve diğ. §3'teki 30 birimli öğrenci sonucuyla aynı yön. Sonucu ölçmeden yazma; tohum farkını tabloya ekle.
3. **Medium yazısı.** Başlık: "Karanlık bilgi: *T*² çarpanı nereden geliyor?". İçerik: sıcaklıklı softmax, KL gradyanı (*q* − *p*)/*T*, Taylor açılımıyla logit eşleştirme, *T*² ile gradyanın sabitlenmesi; bu dersin taraması ve az veri deneyi. **Cevap (şekil önerisi):**  Üç şekil: (1) Şekil 1 gibi aynı logitlerin *T* = 1 ve *T* = 4'teki çubukları; (2) `0011_sicaklik.png`'nin sağ paneli: |∇KL| ve *T*²|∇KL| eğrileri; (3) az veri deneyinde yalnız CE ile damıtmanın doğruluk farkı. Her şeklin altına ölçüm koşulunu (GPU, epoch, tohum) yaz.

## Cevaplar

### Konu 1: Nicemleme: ölçek ve sıfır noktası

#### Önce hatırla

**Soru 1.** *I* = FLOP / bayt. Roofline modeli: *P* = min(*P*ₜₑₚₑ, *I*·*B*). *I* küçükse *I*·*B* terimi küçük kalır; çekirdek bellek bant genişliğine *B* çarpar (bellek-bağımlı). Aynı işi daha az baytla yaparsan *I* büyür. Nicemlemenin ilk hızlanma nedeni budur (Neden gerekli bölümü).

**Soru 2.** Yoğunluk 1/(2*a*), ortalama 0. Var(*e*) = ∫₋ₐᵃ *e*²(1/2*a*) *de* = 1/2*a*·2*a*³/3 = *a*²/3. *a* = *s*/2 koyarsan *s*²/12 çıkar. Bölüm 6 bunu yuvarlama hatasına uygular.

**Soru 3.** FP16: 1 işaret, 5 üs, 10 mantis biti. Değer üsle ölçeklenir; yani değerler logaritmik aralıklıdır. INT8 ise 256 eşit aralıklı noktadır; aralığı sen bir ölçekle seçersin. Bu derste o ölçeğin nasıl seçildiğini kuruyoruz.

#### Kendini sına

**Soru 1: a)** Doğru: *s* = 8/255 = 0,031373; *z* = round(0 − (−2)/*s*) = round(63,75) = 64. 63, yukarı yuvarlamak yerine tabana kırpmaktır. 85 bir tuzaktır: −*r*ₘᵢₙ/*r*ₘₐₓ = 1/3 oranını 255'e uygulamak (255/3); ölçeği hesaba katmaz. 128 simetrik ortadır; veri simetrik değil.

**Soru 2: b)** Doğru: *s* = 2,54/127 = 0,02. *r*/*s* = 16,65 → 17; *r̂* = 17·0,02 = 0,34, hata +0,007 ≤ *s*/2 = 0,01. 16 aşağı yuvarlamadır. *r̂* ızgara noktası olduğundan 0,333 olamaz. 33 ölçeği ikiye bölmüş olur (*s* = 0,01).

**Soru 3: a)** Doğru: *s*²/12 = 0,0025/12 = 2,08×10⁻⁴ (Bölüm 6). *s*²/3 hatayı *U*(−*s*, *s*) sanmaktır. *s*²/24 yarım adım sanmaktır. *s*² hatanın sınırıdır, varyansı değil.

**Soru 4: c)** Doğru: *M* = 0,004·0,05/0,1 = 0,002 = 0,512·2⁻⁸; *M*₀ = 0,512 ∈ [0,5; 1). *n* = 7 *M*₀ = 0,256 verir (aralık dışı). *n* = 9 *M*₀ = 1,024 verir (aralık dışı). *n* = 10 *M*₀ = 2,048.

**Soru 5: a)** Doğru: *Z*₁ = 0 ise *NZ*₁*Z*₂ ve *Z*₁*a*₂ sıfırlanır; kalan *Z*₂*ā*₁ yalnız ağırlık satır toplamıdır (Bölüm 10). Tersi (*Z*₁ ≠ 0, *Z*₂ = 0) olsaydı *Z*₁*a*₂⁽ᵏ⁾ kalırdı ve her giriş için hesaplanırdı. *N* katman boyutudur, sabit.

### Konu 2: Eğitim sonrası nicemleme ve kalibrasyon

#### Önce hatırla

**Soru 1.** *s* = (*r*ₘₐₓ − *r*ₘᵢₙ)/(*q*ₘₐₓ − *q*ₘᵢₙ) = (*r*ₘₐₓ − *r*ₘᵢₙ)/255, *z* = round(*q*ₘᵢₙ − *r*ₘᵢₙ/*s*). Aralığın içindeki bir değerin yuvarlama hatası [−*s*/2, *s*/2] aralığındadır. Hata bu aralıkta düzgün dağılırsa varyansı *s*²/12 olur. Bu derste bu iki formülü her yerde kullanacağız: aralık büyürse *s* büyür, hata varyansı *s*² ile büyür.

**Soru 2.** Her kanal için *y* = *γ* (*x* − *μ*)/√(*σ*² + *ε*) + *β*. Burada *μ* ve *σ*² eğitimde biriktirilen hareketli ortalamalardır (running mean, running var). Çıkarımda bunlar sabittir. Yani BatchNorm çıkarımda kanal başına bir afin dönüşümdür: *y* = *ax* + *c*. Bu ders bu gözlemden BN katlama formülünü türetecek.

**Soru 3.** Bir *j* için *p*ⱼ > 0 ve *q*ⱼ = 0 ise terim sonsuzdur: *Q*, *P*'nin gördüğü bir olaya sıfır olasılık verir. *p*ⱼ = 0 olan terimler toplama katılmaz (0 ln 0 = 0 kuralı). KL sıfırdır ancak ve ancak *P* = *Q* ise (Gibbs eşitsizliği). KL kalibrasyonu bu ölçüyü özgün histogram (*P*) ile nicemlenmiş histogram (*Q*) arasında kullanır.

#### Kendini sına

**Soru 1: b)** Doğru: *s* = 40/255 = 0,157; [0, 2] aralığı 2/0,157 = 2·255/40 = 12,75, yani yaklaşık 13 düzey kaplar (Bölüm 4: *aL*/*M*). 8 bit fiilen 3,7 bite iner. 6, *L* = 127 (simetrik ızgara) ile bulunurdu; 128 ve 256 aykırı değeri yok sayar.

**Soru 2: c)** Doğru: *W*′ = *γW*/*σ* = 6*W*; *b*′ = *β* + *γ*(*b* − *μ*)/*σ* = 1 + 3·(0 − 2)/0,5 = 1 − 12 = −11. *b*′ = 1 yalnız *β*'yı alır, *μ*'yü unutur. *b*′ = 13 *μ*'nün işaretini ters alır. 1,5*W*, *σ* ile bölmek yerine çarpmaktır.

**Soru 3: a)** Doğru: nicemleyici *T*'den büyük her değeri *T*'ye kırpar. Başvuru dağılımı *P* bu kırpılmış değişkenin dağılımıdır; kırpma ne kadar çoksa son kutuda o kadar büyük bir tepe olur ve *Q* bu tepeyi taşımaz. Normalleştirme ayrı bir adımdır. Sonsuzluk *q*ⱼ = 0, *p*ⱼ > 0 olunca çıkar ve bu ekleme onu önlemez, hatta doğurabilir (Bölüm 6, adım 7).

**Soru 4: d)** Doğru: statikte (*s*, *z*) sabittir; *M* = *s*₁*s*₂/*s*₃ derlemede hesaplanır (Bölüm 3). Dinamik nicemleme kalibrasyon istemez, ölçeği her girdinin kendi min-max'ından çalışma anında hesaplar ve hiç kırpmaz. Bu derste dinamik W8A8 statik min-max'la aynı doğruluğu verdi (91,07%) ve daha yüksek logit SQNR'ı (41,69 dB) verdi.

**Soru 5: b)** Doğru: *n*ₑₜₖᵢₙ = *n*(1 − *ρ*)/(1 + *ρ*) = 90·0,2/1,8 = 10 (Bölüm 11). 72, *n*(1 − *ρ*) yerine *nρ* almaktır; 18, *n*(1 − *ρ*)'dur ve paydadaki 1 + *ρ*'yu unutur.

### Konu 3: Nicemlemeye duyarlı eğitim ve düz-geçiş tahmincisi

#### Önce hatırla

**Soru 1.** *q* = clip(round(*x*/*s*) + *z*, *q*ₘᵢₙ, *q*ₘₐₓ) ve *x̂* = *s* (*q* − *z*) (Jacob ve diğ., Denklem (1)). Kırpılmayan bir değerde hata *x* − *x̂*, [−*s*/2, *s*/2] aralığındadır. Hata düzgün dağılırsa varyansı *s*²/12'dir. Bu derste aynı işlemi eğitimin içine koyacağız.

**Soru 2.** *W*′ = *γW*/*σ* ve *b*′ = *β* + *γ* (*b* − *μ*)/*σ*. Burada *μ* ve *σ* uzun dönem (hareketli ortalama) istatistikleridir; *σ* = √(Var + *ε*). Çıkarımda BN ayrı bir işlem olarak kalmaz. Bu derste aynı katlamayı eğitim sırasında yapacağız; o zaman batch istatistikleri işe karışır.

**Soru 3.** Tensör başına nicemlemede bütün kanallar tek ölçeği paylaşır. Ölçek, en geniş kanala göre seçilir. Dar aralıklı kanallar birkaç seviyeye sıkışır ve göreli hataları büyür. BN katlandıktan sonra kanal aralıkları çok farklılaşabilir (*γ*/*σ* kanal kanal değişir). Kanal başına ölçek her kanala kendi ızgarasını verir.

#### Kendini sına

**Soru 1: c)** Doğru: *w*/*s* = 7,75, yuvarlanınca 8 olur; 8 > 7 olduğu için kırpılır. Kırpılan bölgede *ŵ* = 0,2·7 = 1,4 sabittir; STE maskesi 0'dır ve gradyan geçmez. STE türevi yalnız kırpılmayan bölgede 1'dir; *s* ile çarpma yoktur (*s*·1/*s* = 1).

**Soru 2: b)** Doğru: *x̂* = *s*⌊*x*/*s*⌉. *s*'nin küçük değişiminde ⌊*x*/*s*⌉ = 4 sabit kalır; gerçek türev 4'tür. LSQ, ∂⌊*u*⌉/∂*u* ≈ 1 alır ve *s*·(−*x*/*s*²) = −*x*/*s* terimini ekler: 4 − 3,7 = 0,3. Fark bir hata değil, bilinçli bir STE seçimidir (Nagel Denklem (38)).

**Soru 3: d)** Doğru: `γ/σ_B` her batch'te değişir; nicemlenmiş katlanmış ağırlık da titrer ve çıkarımdaki ağırlıktan farklı olur. *γ*/*σ* ile katlayıp çıktıyı `σ/σ_B` ile düzeltince ağ yine eğitim BN'si gibi davranır (Denklem (22)-(26)), ama nicemlenen ağırlık sabit ölçekli olur.

**Soru 4: a)** Doğru: öneri, özgün çizelgenin yaklaşık %10'u (9 epoch) ve özgün başlangıç öğrenme oranının %1'i (10⁻³) ile azalan bir çizelgedir. Büyük öğrenme oranı önceden eğitilmiş minimumu bozar.

**Soru 5: c)** Doğru: SH₁ = √(0,62·0,38/10⁴) = 0,00485, SH₂ = √(0,645·0,355/10⁴) = 0,00479. Fark: √(0,00485² + 0,00479²) = 0,00682, yani 0,68 puan. 2,5 puanlık fark bunun yaklaşık 3,7 katıdır. 0,48 tek bir doğruluğun standart hatasıdır.

### Konu 4: FP16, FP8 ve INT8: doğruluk kaybı

#### Önce hatırla

**Soru 1.** FP16: 1 işaret, 5 üs, 10 mantis biti; üs yanlılığı 15; en büyük değer 65504. BF16: 1 işaret, 8 üs, 7 mantis biti; FP32 ile aynı üs aralığı (en büyük yaklaşık 3,4·10³⁸). FP16 duyarlıdır (göreli yuvarlama sınırı 2⁻¹¹), BF16 geniştir (2⁻⁸). Karma duyarlıklı eğitimde (Micikevicius ve diğ., 2017) FP32 ana kopya tutulur, kayıp ölçeklenir; çünkü FP16'da gradyan sıfıra düşer. Bu derste aynı sınırın çıkarımdaki yüzü var: taşma.

**Soru 2.** *s* = *a*ₘₐₓ/127, *q* = clip(round(*x*/*s*), −127, 127), *x̂* = *s* *q*. Kırpılmayan değerde hata [−*s*/2, *s*/2] aralığında düzgün dağılırsa varyans *s*²/12'dir. Hata mutlak olarak sabittir; değer küçüldükçe göreli hata büyür. Bu derste bu davranışı FP8'in göreli hatasıyla karşılaştıracağız.

**Soru 3.** SQNR = 10 log₁₀(‖*x*‖²/‖*x* − *x̂*‖²) dB'dir. Max kalibrasyonu *a*ₘₐₓ'ı kalibrasyon verisindeki en büyük mutlak değer yapar: kırpma olmaz, ama tek bir aykırı değer ölçeği büyütür ve kalan değerlerin çözünürlüğünü düşürür.

#### Kendini sına

**Soru 1: b)** Doğru: INT8 için 10 log₁₀(12·127²/144) = 10 log₁₀(1344) = 31,28 dB. E4M3 için 12·4³·2,164 = 1662 yani 32,21 dB (ölçekten bağımsız). Başa baş *c* ≈ 10,8; *c* = 12 bunun üstündedir. 34,8 dB, *c* = 8 içindir; 38,3 dB ise *c* = 5,35 içindir.

**Soru 2: c)** Doğru: 200 ∈ [128, 256), *E* = 7, adım 2⁷⁻³ = 16. Komşular 192 (*M* = 4) ve 208 (*M* = 5); 200 tam ortadadır. En yakın-çift kuralı çift mantisi seçer: 192. Adım 8 olsaydı 3 mantis biti yetmezdi: [128, 256) aralığında yalnız 8 ızgara noktası vardır.

**Soru 3: d)** Doğru: 40 dB için SNR = 10⁴. 1 − cos ≈ 1/(2 SNR) = 1/(2·10⁴) = 5·10⁻⁵. Kodun ölçümü: 5,022e-05. 10⁻⁴ yarım dB'yle karıştırılan değerdir; 2 çarpanı Taylor açılımından gelir (`(1 + u)^(−1/2) ≈ 1 − u/2`).

**Soru 4: a)** Doğru: ölçek yalnız önceki adımların *a*ₘₐₓ'ından hesaplanır; sıçramadaki değerlerin bir kısmı *f*ₘₐₓ'ı aşıp doyar (kodda %6,04, SQNR 31,61'den 17,72 dB'ye). Sonraki adımlarda ölçek sıçramanın *a*ₘₐₓ'ını içerir; 16 adım sonra pencereden çıkar. NaN, doyurmasız dönüşümde olurdu; gecikmeli ölçeklemenin tanımı doyurmalıdır.

**Soru 5: b)** Doğru: 4 + 8/16 = 4,5 (NVFP4 düzeni) ve 4 + 8/32 = 4,25 (MXFP4). Blok küçüldükçe ölçeğin bedeli eleman başına artar, ama ölçek bloğa daha iyi uyar (NVFP4 20,44 dB, MXFP4 18,79 dB).

### Konu 5: Budama ve seyreklik

#### Önce hatırla

**Soru 1.** (1) *θ*₀ rastgele ilklendirilir; (2) ağ *j* adım eğitilip *θ*ⱼ elde edilir; (3) en küçük büyüklüklü *p*% ağırlık budanır, maske *m* çıkar; (4) kalanlar *θ*₀ değerlerine sıfırlanır: *f*(*x*; *m*⊙*θ*₀). Kontrol: aynı maske, yeni rastgele ilklendirme. Makalede yeniden ilklendirilen biletler çok daha kötü öğrenir. Bu derste aynı deneyi ResNet-18'de çalıştırıp "sıfırlama hedefi nereye olmalı" sorusunu ölçeceğiz.

**Soru 2.** BatchNorm *z*'yi ortalama *μ* ve standart sapma *σ* ile normalleştirir: *γ*(*z* − *μ*)/*σ* + *β*. *z* yerine *cz* gelirse (*c* > 0) *μ* ve *σ* da *c* kat büyür; oran değişmez. Bu dersin sonucu: filtrenin L1 normu, ardından BN gelen filtrenin işlevsel önemi hakkında zayıf bir sinyaldir.

**Soru 3.** Yoğun bir GEMM çekirdeği sıfır ile çarpmayı da yapar; süre FLOP ve bayt sayısına bağlıdır, sıfırlara değil (roofline: *P* = min(*P*ₜₑₚₑ, *I*·*B*)). Sıfırların işe yaraması için ya çekirdeğin onları atlaması (seyrek çekirdek, seyrek tensör çekirdeği) ya da dizilimin küçülmesi (daha küçük yoğun matris) gerekir. Bu dersin ana sonucu bu cümledir; sayısı ölçümle verilecek.

#### Kendini sına

**Soru 1: c)** Doğru: tutulan değer sayısı 2²⁴/2 = 2²³. Değerler: 2²³·2 B = 16 MiB. Üstveri: tutulan değer başına 2 bit = 2²³·2/8 B = 2 MiB. Toplam 18 MiB; 1 − 18/32 = 0,4375 (Mishra ve diğ.: 4 değer için 64 bit yerine 36 bit). Üstveri özgün eleman başına olsaydı 4 MiB ve toplam 20 MiB olurdu; öyle değildir. Üstveri yok sayılırsa 16 MiB çıkar: sıkça yapılan hata.

**Soru 2: a)** Doğru: *c* = *γ*(0 − *μ*)/√(*σ*²) + *β* = 0,5·(−0,2)/0,4 + 0,3 = −0,25 + 0,3 = 0,05; pozitif, ReLU geçirir. Bir sonraki katman sabit 0,05 kanalı görür. Fiziksel silme bu sabiti de kaldırır; eşdeğer olması için maskeli referansta *γ* ve *β* da sıfırlanır. −0,25 yalnız *γ* terimidir; *β* eklenmeyi unutmuştur.

**Soru 3: d)** Doğru: *r* = *nb*/(*n* log₂ *k* + *kb*) = 32·10⁶/(4·10⁶ + 16·32) = 32·10⁶/4 000 512 = 7,999. Merkez tablosu 512 bit, *n* yanında ihmal edilir: *r* ≈ *b*/log₂ *k* = 32/4 = 8. Seyrek indis bedeli bu oranda yoktur; o ayrı bir kalemdir (Han-B Şekil 11: değer ve indis yarı yarıya).

**Soru 4: d)** Doğru: Amdahl: *S* = 1/((1 − *f*) + *f*/*s*) = 1/(0,4 + 0,6/2) = 1/0,7 = 1,4286. 1,6, hızlanan payı toplam sanmaktır. 2,0, bütün modelin hızlandığı varsayımıdır. En iyi durumda (*s* → ∞) 1/0,4 = 2,5 kat.

**Soru 5: b)** Doğru: kalan `1 − s_f = 0,0625 = 2^(−4)`. (1 − *p*)⁴ = 2⁻⁴ için 1 − *p* = 0,5, *p* = 0,5. Turlar: kalan 0,5; 0,25; 0,125; 0,0625. 0,9375/4 eşit *toplam* adımdır, kalan kesre göre değil: ilk turda 0,2344 buda, ikincide 0,2344 daha; ama kalan kesre oranı 0,2344/0,7656 = 0,306'dır, sabit değildir.

### Konu 6: Bilgi damıtma ve verimli öğrenci mimarisi

#### Önce hatırla

**Soru 1.** `H(p, q) = H(p) + D_KL (p‖q)`. *H*(*p*) yalnız *p*'ye bağlıdır. *p* sabitken (öğretmenin çıktısı gibi) bu terimin *q*'ya göre türevi sıfırdır. Bu yüzden iki kayıp aynı gradyanı verir; yalnız değerleri sabit bir miktar farklıdır. Bu derste Hinton ve diğ. "yumuşak hedefle çapraz entropi" der, müfredat KL yazar: ikisi aynı eğitimi verir.

**Soru 2.** Yoğun evrişim çekirdeği sıfırları da çarpar. Sıfırların yeri düzensiz olduğu için tensör çekirdeği onları atlayamaz. Hız için ya yapısal budama (kanal silme) ya 2:4 gibi donanımın tanıdığı bir desen gerekir. Bu dersin sorusu: daha küçük bir mimariyi baştan seçip büyük modelin bilgisini ona aktarmak bir alternatif midir?

**Soru 3.** *k*×*k* derinlik evrişimi her girdi elemanı için yalnız *k*² çarpma-toplama yapar. Kanal artınca iş ve bellek trafiği aynı oranda artar; oran (FLOP/bayt) yaklaşık *k*²/4 kalır (FP32). Bu değer roofline'ın kırılma noktasının çok altındadır: derinlik evrişimi bellek sınırlıdır. Az FLOP, az gecikme demek değildir. Öğrenci mimarisi seçerken bu sonucu kullanacağız.

#### Kendini sına

**Soru 1: c)** Doğru: *z*ᵢ > *z*ⱼ ⇒ *z*ᵢ/*T* > *z*ⱼ/*T*; sıra korunur. Oran *q*₀/*q*₁ = exp((3 − 1)/*T*): *T* = 1'de *e*² = 7,39, *T* = 10'da `e^(0,2) = 1,22`. Entropi `dH/dT = Var_q (z)/T^3 > 0` ile artar; en büyük olasılık düşer.

**Soru 2: a)** Doğru: Taylor açılımıyla *q*ᵢ − *p*ᵢ = (*z*ᵢ − *v*ᵢ)/(*C* *T*) + *O*(1/*T*²). Dıştaki 1/*T* ile çarpınca *O*(1/*T*²). Bu yüzden KL *T*² ile çarpılır. Toplamın 1 olması fark vektörünün büyüklüğü hakkında bir şey söylemez.

**Soru 3: d)** Doğru: "mean" toplamı *B*·*C* elemana böler; "batchmean" yalnız *B*'ye. Oran 1/*C* = 0,1. Kodun 1. bölümü tam 0,1000 basar. "mean" ile yumuşak terim 10 kat zayıflar; *α* ayarı yanıltıcı olur.

**Soru 4: b)** Doğru: öğretmen donmuştur; izdüşüm öğrenci tarafında öğrenilir ve yalnız kaybı tanımlamak içindir. 256 ile 1024 kanal yayınlanamaz. Çıkarımda öğrenci logitleri layer4 ve fc'den gelir; izdüşüm yolda değildir.

**Soru 5: a)** Doğru: *ϕ* = ln(1/2)/ln 1,92 = −0,6931/0,6523 = −1,063. *αβ*²*γ*² tam 2 olsaydı *ϕ* = −1 olurdu. −2, dörtte bir FLOP'a yakındır. Negatif *ϕ* makalenin dışında bir dış değerlemedir; sonucu ölçerek doğrula.

## Ders özeti

- Asimetrik nicemlemede s = (r\_max − r\_min)/(q\_max − q\_min), z = round(q\_min − r\_min/s). Simetrikte z = 0, s = max|r|/127, kodlar [−127, 127]; veri tek yanlıysa kodların yarısı boşa gider.
- Dört seçenek var: yalnız ağırlık (bellek 4 kat küçük), W8A8 statik (kalibrasyon gerekir, en hızlı), W8A8 dinamik. Min-max kırpmayı sıfırlar ama yuvarlamayı en büyük değerle ölçekler; her kalibrasyon yöntemi bu iki terim arasında denge seçer.
- Yuvarlamanın türevi hemen her yerde sıfırdır; düz-geçiş tahmincisi gradyanı kırpılmayan değerlerde geçirir. STE gradyanı basamak genişliği s ile büyüyen bir yanlılık taşır. BatchNorm'da ağırlığı hep γ/σ ile katla ve nicemle.
- E4M3: yanlılık 7, en büyük 448. E5M2: yanlılık 15, en büyük 57344. Kod 256 bit deseninin hepsini çözer ve PyTorch ile karşılaştırır: uyuşmayan 0. INT8 SQNR'ı c = a\_max/σ'ya bağlıdır; c < 10,8 iken INT8, c > 10,8 iken E4M3 daha iyidir.
- Beyaz girdide E‖e‖² = ‖W⊙(1−M)‖²\_F; silinen enerji en küçükken hata en küçüktür. Yapısal kanal budamasında bağımlılık grubu ve BN birlikte silinir. Yoğun çekirdekte yapısız seyreklik hız kazandırmaz; 2:4 tavanı Amdahl yasasıyla sınırlıdır.
- T sıralamayı korur, olasılık oranlarını exp((z\_i − z\_j)/T) ile küçültür. T² çarpanı yumuşak gradyanı O(1) yapar ve α'nın anlamını T'den bağımsız kılar. Yüksek T'de damıtma ortalanmış logitlerin kare farkını en küçükler.

## Gezinme

- Önceki ders: Derin Öğrenme 8.1 — GPU, CUDA ve profil çıkarma (yakında)
- Sonraki ders: Derin Öğrenme 8.3 — ONNX, TensorRT ve OpenVINO (yakında)
- Aşama dizini: [Derin Öğrenme 8 — Üretim, hız ve ML sistemleri: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-8/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Jacob ve diğ. — Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877) — Konu 1: (arXiv 1712.05877, CVPR 2018). §2.1 denklem (1); §2.2 denklem (2)-(6); §2.3 denklem (7)-(9); §2.4 denklem (10)-(11); Ek B (yuvarlamalı kaydırma). Konu 2: denklem (1): afin eşleme *r* = *S*(*q* − *Z*). Konu 3: §3: PTQ'nun küçük modellerde başarısızlığı, sahte nicemleme düğümünün yeri, Denklem (12) (nicemleme fonksiyonu *q*(*r*; *a*, *b*, *n*)), Denklem (13), Algoritma 1; §3.1: ağırlık aralığı ve aktivasyon aralığının EMA ile öğrenilmesi, eğitim başında aktivasyon nicemlemesini kapatma; §3.2, Denklem (14): eğitimde BN katlama. Konu 4: Denklem (1): afin nicemleme, INT8 başvurusu (Ders 0006'dan).

Kaynak 2: [Krishnamoorthi — Quantizing deep convolutional networks for efficient inference: A whitepaper](https://arxiv.org/abs/1806.08342) — Konu 1: (arXiv 1806.08342, 2018). §2.1 afin nicemleyici ve denklem (1)-(6); §2.2 simetrik nicemleyici, denklem (7)-(11); §2.6 nicemleme ayrıntı düzeyi. Konu 2: §2.1 afin nicemleyici, denklem (1)-(3); §2.2 simetrik nicemleyici, denklem (7)-(11); §2.5 nicemleyici parametrelerinin seçimi (TensorRT'nin KL yöntemi); §2.6 tensör ve kanal başına; §3.1.1 yalnız ağırlık; §3.1.2 ağırlık ve aktivasyon, yaklaşık 100 mini-batch; §3.1.3 deneyler, Tablo 2-3 ve gözlemler; BatchNorm alt bölümü, denklem (20)-(21); mimari önerileri (ReLU, ReLU6); hızlandırıcı önerileri (katman başına bit, kanal başına ağırlık); sonuçlar. Konu 3: §2.4, Denklem (12)-(15): benzetilmiş nicemleyici ve STE; §3.1: MobileNet'te katman başına nicemlemenin çöküşü; §3.2, Denklem (16)-(17): gölge ağırlıkla güncelleme; §3.2.1: işlem dönüşümleri ve kaynaşma; §3.2.2, Denklem (18)-(31): BN düzeltmesi ve dondurma; §4: eğitim önerileri (stokastik nicemleme, FP denetim noktasından başlama, BN eşleme, ağırlık EMA'sı).

Kaynak 3: [Nagel ve diğ. — A White Paper on Neural Network Quantization](https://arxiv.org/abs/2106.08295) — Konu 1: (arXiv 2106.08295, 2021). §2.1 enerji ve veri taşıma; §2.4.1 denklem (13) asimetrik ağırlığın veriye bağlı terimi; §2.4.2 tensör ve kanal başına. Konu 2: §2.2 denklem (4)-(7), kırpma ve yuvarlama hatası; §2.3.1 BN katlama, denklem (9)-(12); §2.3.2 aktivasyon füzyonu; §2.4.1 simetrik ve asimetrik, denklem (13); §2.4.2 kanal başına; §3.1 aralık seçimi: min-max (14)-(15), MSE (16), çapraz entropi (17), BN tabanlı (18)-(19), Tablo 1-2; §3.5 standart PTQ akışı (Şekil 8, dipnot 4: 500-1000 görüntü); §3.7 hata ayıklama (Şekil 9). Konu 3: §2.2, Denklem (4)-(7): afin nicemleyici; §4.1, Denklem (36)-(40): STE, girdi gradyanı, ölçek gradyanı (LSQ), sıfır noktası gradyanı; §4.2, Tablo 7, Denklem (41): QAT'ta BN katlama seçenekleri; §4.3, Tablo 8-9: PTQ ile ilklendirme; §4.4, Şekil 12: standart QAT hattı ve ölçeğin öğrenme oranı.

Kaynak 4: [Wu ve diğ. — Integer Quantization for Deep Learning Inference: Principles and Empirical Evaluation](https://arxiv.org/abs/2004.09602) — Konu 1: (arXiv 2004.09602, 2020). §3.1.1 afin, §3.1.2 ölçek (simetrik) nicemleme ve [−127, 127] aralığı. Konu 2: §3.4 kalibrasyon (Max, Entropy, Percentile; Şekil 2); §4 PTQ (nicemlenen işlemler); §4.1 Tablo 3 (BN katlama ile tensör ve kanal başına); §4.2 Tablo 5 (aktivasyon kalibrasyonu); §5.1 kısmi nicemleme ve duyarlılık (Şekil 3, Tablo 6); §6 önerilen akış (Şekil 5); Ek A.1 kalibrasyon örnek sayısı; Ek C BN katlama, denklem (14)-(16). Konu 3: §5.2, Denklem (12)-(13): sahte nicemleme ve STE; §5.3: öğrenilen aralıklar (PACT); §6: önerilen iş akışı (QAT süresi ve öğrenme oranı).

Kaynak 5: [ONNX Runtime belgesi: Quantize ONNX models](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html) — Konu 2: statik ve dinamik nicemleme (`quantize_static`, `quantize_dynamic`) ve kalibrasyon yöntemleri; Ders 0013'te kullanılır.

Kaynak 6: [TensorRT belgesi](https://docs.nvidia.com/deeplearning/tensorrt/) — Konu 2: INT8 kalibrasyonu ve entropi kalibratörü; Ders 0015'te ayrıntılı.

Kaynak 7: [torchao belgesi](https://docs.pytorch.org/ao/stable/) — Konu 2: PT2E nicemleme: `prepare_pt2e`, `convert_pt2e`, `X86InductorQuantizer`. Sürüm bu makinede kurulu paketten okunur: torch 2.15.0, torchao 0.18.0.

Kaynak 8:  — Konu 2: Ders 0006 ([Nicemleme: ölçek ve sıfır noktası](0006-nicemleme-olcek-sifir-noktasi.html)), Aşama 3 Ders 0016 ([BatchNorm](../../asama-3/lessons/0016-batchnorm.html)), Aşama 1 Ders 0006 ([Entropi ve KL sapması](../../asama-1/lessons/0006-bilgi-kurami-entropi-kl.html)).

Kaynak 9: [Bengio, Léonard ve Courville (2013), Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation](https://arxiv.org/abs/1308.3432) — Konu 3: §4: düz-geçiş tahmincisi, yanlılığı ve tek katmanda işaret doğruluğu.

Kaynak 10:  — Konu 3: Ders 0006 ([Nicemleme: ölçek ve sıfır noktası](0006-nicemleme-olcek-sifir-noktasi.html)) ve Ders 0007 ([Eğitim sonrası nicemleme ve kalibrasyon](0007-ptq-kalibrasyon.html)) — afin eşleme, BN katlama, kalibrasyon yöntemleri.

Kaynak 11: [Micikevicius ve diğ. (2022), FP8 Formats for Deep Learning](https://arxiv.org/abs/2209.05433) — Konu 4: §2: ölçekleme, doyma ve doyurmasız kip, dönüşüm kuralları; §3, Tablo 1: E4M3 ve E5M2 bit düzeni, yanlılık, en büyük, en küçük normal ve altnormal değerler; §3.1: özel değerler (E4M3'te tek NaN, sonsuz yok); §3.2: üs yanlılığı ve tensör başına ölçek; §4.3: tensör başına ölçek ihtiyacı (LLM, FP8 çıkarım).

Kaynak 12: [Han, Pool, Tran, Dally (2015), Learning both Weights and Connections for Efficient Neural Networks](https://arxiv.org/abs/1506.02626) — Konu 5: §3: üç adımlı budama, L1 ve L2 düzenlileştirme (§3.1), dropout oranı ayarı (§3.2, Denklem 1-2), yerel budama ve birlikte uyum (§3.3), yinelemeli budama (§3.4), nöron budaması (§3.5); §4: eşik, katman ağırlıklarının standart sapmasının katıdır.

Kaynak 13: [Han, Mao, Dally (2015), Deep Compression](https://arxiv.org/abs/1510.00149) — Konu 5: §2: göreli indis ve dolgu sıfırı (Şekil 2); §3: ağırlık paylaşımı (Şekil 3), sıkıştırma oranı (Denklem 1), merkez ilklendirme (Şekil 4: doğrusal ilklendirme), ileri-geri geçiş ve merkez gradyanı (Denklem 3); §4: Huffman kodlama; §6.4: değer, indis ve kod kitabı payları.

Kaynak 14: [Frankle ve Carbin (2018), The Lottery Ticket Hypothesis](https://arxiv.org/abs/1803.03635) — Konu 5: §1: kazanan bilet, *θ*₀'a sıfırlama algoritması (dört adım), tek atış ve yinelemeli budama (`p^(1/n)%`), yeniden rastgele ilklendirmede başarısızlık, derin ağlarda ısınma gereksinimi.

Kaynak 15: [Mishra ve diğ. (2021), Accelerating Sparse Deep Neural Networks](https://arxiv.org/abs/2104.08378) — Konu 5: §3: 2:4 deseni, sıkıştırılmış biçim ve 2 bit üstveri (depolama yükü %12,5 ve %25), Sparse Tensor Core; §4: üç adımlı iş akışı (yoğun eğit, 2:4 buda, aynı hiperparametrelerle yeniden eğit); budanacak katmanlar (iç boyut 16 ve 32'nin katı).

Kaynak 16: [Hinton, Vinyals, Dean — Distilling the Knowledge in a Neural Network (2015)](https://arxiv.org/abs/1503.02531) — Konu 6: §1: karanlık bilgi, yumuşak hedef, etiketsiz aktarım kümesi; §2, Denklem 1: sıcaklıklı softmax; *T*² çarpanı; §2.1, Denklem 2–4: KL gradyanı ve yüksek sıcaklıkta logit eşleştirme; §3: MNIST, öğrenci boyutu ve sıcaklık; §4: konuşma deneyi (*T* ∈ {1, 2, 5, 10}, sert hedef ağırlığı 0,5); §6, Tablo 5: yumuşak hedefin düzenlileştirici etkisi (%3 veri).

Kaynak 17: [Sanh, Debut, Chaumond, Wolf — DistilBERT (2019)](https://arxiv.org/abs/1910.01108) — Konu 6: §2: damıtma kaybı ve sıcaklık; üçlü kayıp (`L_ce`, *L*ₘₗₘ, `L_cos`); §3: öğrenci mimarisi (katman sayısını yarıya indirme gerekçesi) ve öğretmenden ilklendirme; §4.1, Tablo 3: parametre ve gecikme; §4.2, Tablo 4: ablasyon.

Kaynak 18:  — Konu 6: EfficientNet (Tan ve Le, 2019) ve MobileNetV4 (Qin ve diğ., 2024) müfredatta adıyla anılır; metinleri bu aşamanın kaynak notunda yoktur. Bileşik ölçeklemenin türetmesi ve kaynak bölümleri için Aşama 5, Ders 0006'ya bak. UIB bloğu burada makalenin tanımına göre yeniden kodlandı; sayılar bu makinede ölçüldü.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
