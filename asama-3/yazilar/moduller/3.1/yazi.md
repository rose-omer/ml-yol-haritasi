# Derin Öğrenme 3.1 — Yapı taşları: nöron, aktivasyon, kayıp ve zincir kuralı

Derin Öğrenme Türkçe · Aşama 3 · Ders 3.1 · Okuma süresi: yaklaşık 90 dk

**Bu dersin sonunda:**

- Bir doğrusal katmanın her tensörünün şeklini yazarsın, parametre sayısını elle hesaplarsın ve doğrusal katmanları üst üste koymanın neden bir şey kazandırmadığını ispatlarsın.
- Altı aktivasyon fonksiyonunun formülünü ve türevini türetirsin; doygunluğu ve ölü ReLU'yu sayıyla gösterirsin.
- MSE'yi ve çapraz entropiyi olasılık modelinden türetirsin; softmax'ın özelliklerini ispatlar, kararlı log-softmax'ı sıfırdan kodlarsın.
- Bir ifadenin hesap grafını çizer, her düğümün değerini ve gradyanını elle hesaplar, ileri ve geri modu karşılaştırır, sayısal türevin adım büyüklüğünü seçersin.
- Her konunun NumPy kodunu çalıştırır, çıktısını elle hesapla karşılaştırırsın.

## Bu derste

- Konu 1: Nöron ve doğrusal katman
- Konu 2: Aktivasyon fonksiyonları
- Konu 3: Kayıp fonksiyonları ve olabilirlik
- Konu 4: Türev, zincir kuralı ve hesap grafı

## Konu 1: Nöron ve doğrusal katman

### Önce hatırla

Bu ilk ders. Önceki ders yok; üç ön bilgi sorusu var. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** *f*(*x*) = *x*² fonksiyonunun türevi nedir? *x* = 3 noktasında bu sayı ne anlatır?

**Soru 2.** *A* matrisi 2×3, *B* matrisi 3×4 ise *AB* tanımlı mıdır? Şekli nedir? *BA* tanımlı mıdır?

**Soru 3.** Adil bir zarı iki kez atıyoruz. İkisinde de 6 gelme olasılığı nedir? Neden?

### Neden gerekli

Bir görüntü sınıflandırıcı yazmak istiyorsun. Girdi: 3 kanallı 224×224 görüntü. Çıktı: 1000 sınıf için 1000 sayı. Bu fonksiyonun içinde ne var? Ağırlıklar nerede duruyor ve hangi şekilde?

Derin öğrenmede bütün sayılar **tensör** (tensor) denen çok eksenli dizilerde yaşar. Sinir ağı (neural network), bu tensörleri birbirine bağlayan bir hesap zinciridir. Zincirin en küçük parçası doğrusal katmandır (linear layer).

Pratikte en sık hata türü şekil hatasıdır. Şekil hatalarının bir kısmı hata mesajı verir; bir kısmı vermez ve model sessizce yanlış öğrenir. Bu ders üç şeyi sağlam yerleştirir:

- Gösterim: her simgenin şekli bellidir. 30 dersin tamamı bu gösterimi kullanır.
- Doğrusal katman: kodda ve kâğıtta aynı şeyi hesaplayan tek formül.
- Sınır: doğrusal katman tek başına neyi yapamaz? Bu soru Konu 2'ye (aktivasyon fonksiyonları) kapıyı açar.

### Sezgi

#### Tensör: eksenleri olan sayı tablosu

Dört kavramı ayır. Bunlar sık karışır.

- **Eksen sayısı** (rank, `ndim`): tablonun kaç yönü var.
- **Şekil** (shape): her eksenin uzunluğu. Örnek: `(2, 3)`.
- **Eleman sayısı** (size): şeklin çarpımı. `(2, 3)` için 6.
- **Boyut** sözcüğünden kaçın: bazen eksen sayısı, bazen bir eksenin uzunluğu anlamına gelir. Bu derslerde "eksen" ve "uzunluk" diyeceğiz.

![Skaler, vektör, matris ve üç eksenli tensör; her birinin eksen sayısı ve şekli](gorsel/k1-sek-01.png)

*Şekil 1. Skaler (0 eksen), vektör (1 eksen), matris (2 eksen), tensör (3 ve daha çok eksen). Şekil, her eksenin uzunluğunu listeler.*

Bu derslerde "tensör", çok eksenli sayı dizisi demektir. Fizikteki tensör kavramı değildir. Örnekler:

- Tek bir RGB görüntü: `(3, 224, 224)` (PyTorch düzeni: kanal, yükseklik, genişlik). OpenCV ve NumPy görüntüleri genelde `(224, 224, 3)` (yükseklik, genişlik, kanal) olur. Bu fark, şekil hatalarının sık kaynağıdır.
- 8 görüntülük bir yığın (batch): `(8, 3, 224, 224)`. Birinci eksen örnek sayısıdır.

#### Tek nöron: ağırlıklı oy toplamı

Nöron (neuron), girdi sayılarının ağırlıklı toplamını alıp bir sapma ekleyen küçük bir fonksiyondur. Her girdinin bir **ağırlığı** (weight) vardır. Ağırlık büyükse o girdi sonuca çok etki eder. Ağırlık negatifse girdi sonucu düşürür. **Sapma** (bias) ise sonuca sabit bir kayma ekler.

![Tek nöron: üç girdi, üç ağırlık, bir sapma, toplama ve çıkış](gorsel/k1-sek-02.png)

*Şekil 2. Tek nöron: üç girdi, üç ağırlık (mavi oklar), bir sapma (turuncu ok). Σ düğümü hepsini toplar.*

Öğrenme, bu ağırlıkları ve sapmayı veriden bulma işidir. Nöronun kendisi yalnızca bir iç çarpımdır (dot product).

### Matematik: adım adım

#### 1. Gösterim ve ön hatırlatma

- Skaler: tek sayı. *a* ∈ ℝ ("*a*, gerçel sayılar kümesinden bir sayıdır").
- Vektör: *D* sayının sıralı listesi. *x* ∈ ℝᴰ, elemanları `x_1, …, x_D`. Matematikte sütun vektörü kabul edilir (şekil *D*×1). NumPy'da şekli `(D,)` olan tek eksenli dizidir.
- Matris: *A* ∈ ℝᵐˣⁿ, *m* satır, *n* sütun. *A*ᵢⱼ: *i*. satır, *j*. sütundaki eleman.
- Devrik (transpose): (*A*ᵀ)ᵢⱼ = *A*ⱼᵢ. Satırlar sütun olur. Şekil *m*×*n*'den *n*×*m*'ye döner.
- Matris çarpımı: *A* ∈ ℝᵐˣⁿ, *B* ∈ ℝⁿˣᵖ ise (*AB*)ᵢⱼ = Σₖ₌₁ⁿ *A*ᵢₖ*B*ₖⱼ ve *AB* ∈ ℝᵐˣᵖ.

Bu derste kullanacağımız büyüklükler:

![Tablo](gorsel/k1-tab-01.png)

#### 2. Tek nöron

Girdi `x ∈ ℝ^(D_in)`, ağırlık vektörü `w ∈ ℝ^(D_in)`, sapma *b* ∈ ℝ. Nöronun çıkışı:

![Formül: y = \sum_{i=1}^{D_{in}} w_i x_i + b = w^\top x + b](gorsel/k1-form-01.png)

Burada *w*ᵀ şekli 1×*D*ᵢₙ olan satır vektörüdür; *x* şekli *D*ᵢₙ×1 olan sütun vektörüdür. Çarpımları 1×1, yani bir skalerdir. Sayısal örnek: *w* = (1, 0, −1), *x* = (1, 2, 3), *b* = 0,5 için *y* = 1·1 + 0·2 + (−1)·3 + 0,5 = −1,5.

Not: Matematikçiler *w*ᵀ*x* + *b* için "afin" (affine) der; "doğrusal" yalnızca *b* = 0 olunca kesindir. Derin öğrenmede *b* dahil katmana "doğrusal katman" denir. Biz de öyle diyeceğiz.

Konu 2'de nöron çıkışına bir aktivasyon (activation) fonksiyonu *φ* uygulayacağız: *y* = *φ*(*z*). Bu derste *y* = *z* alıyoruz; yani aktivasyon yok.

#### 3. Geometrik anlam: *w* bir düzlemin normalidir

*z*(*x*) = *w*ᵀ*x* + *b* olsun ve *w* ≠ 0 olsun. *z*(*x*) = 0 kümesi `ℝ^(D_in)` içinde bir hiper düzlemdir (2B'de doğru). Bir *x*₀ noktasının düzleme işaretli uzaklığını bulalım.

![Türetme kartı: 3. Geometrik anlam: w bir düzlemin normalidir](gorsel/k1-tur-01.png)

*Türetme kartı: Geometrik anlam: w bir düzlemin normalidir (adımlar numaralı, sonuç kutusu en altta).*

#### 4. Doğrusal katman: *D*ₒᵤₜ nöronu yan yana koymak

*j*. nöronun ağırlık vektörü `w_j ∈ ℝ^(D_in)`, sapması *b*ⱼ olsun (*j* = 1, …, *D*ₒᵤₜ). Bütün ağırlık vektörlerini *satır* olarak üst üste dizelim:

![Formül: W\in\mathbb{R}^{D_{out}\times D_{in}},\qquad W_{ji} = (w_j)_i](gorsel/k1-form-02.png)

Yani *W*'nin *j*. satırı *j*. nöronun ağırlığıdır. Sapmaları `b ∈ ℝ^(D_out)` vektörüne topla. Tek örnek *x* (sütun vektörü) için:

![Formül: z_j = \sum_{i=1}^{D_{in}} W_{ji}x_i + b_j \quad\Longleftrightarrow\quad z = Wx + b](gorsel/k1-form-03.png)

Şekiller: (*D*ₒᵤₜ×*D*ᵢₙ)(*D*ᵢₙ×1) = (*D*ₒᵤₜ×1), sonra *b* ile aynı şekil. Uyuşuyor.

#### 5. Batch biçimi: *Y* = *XW*ᵀ + *b*

Kodda *N* örneği aynı anda işleriz. Her örnek *X*'in bir *satırı* olsun: `X ∈ ℝ^(N×D_in)`, *X*ₙᵢ = (*x*ₙ)ᵢ. İstediğimiz çıktı `Y ∈ ℝ^(N×D_out)` ve *Y*ₙⱼ, *n*. örneğin *j*. nöronundaki değerdir.

![Türetme kartı: 5. Batch biçimi: Y = XWᵀ + b](gorsel/k1-tur-02.png)

*Türetme kartı: Batch biçimi: Y = XWᵀ + b (adımlar numaralı, sonuç kutusu en altta).*

![Doğrusal katmanın şekilleri: X çarpı W devrik artı b eşittir Y](gorsel/k1-sek-03.png)

*Şekil 3. Doğrusal katmanın şekil akışı (N=4, D\_in=3, D\_out=2). Kesik çerçeveler, broadcast ile oluşan sanal kopyalardır.*

İki önemli sonuç:

- **Örnekler birbirini etkilemez.** *Y*'nin *n*. satırı yalnız *X*'in *n*. satırına bağlıdır. Batch boyutu *N*, sonucu değiştirmez; yalnız hız ve bellek kullanımını etkiler. (Ders 3.4'te BatchNorm bu kuralı bozar; orada dikkat edeceğiz.)
- ***N* parametre sayısına girmez.** *W* ve *b*, *N*'den bağımsızdır.

Not: `X @ W.T` işlemi, *X*'in başında birden çok eksen varsa da (`(B, T, D_giris)` gibi) son eksen üzerinde çalışır. Katman yalnızca son ekseni *D*ᵢₙ'den *D*ₒᵤₜ'a çevirir.

#### 6. Broadcast kuralı

Yukarıda *b*'yi *N* satıra ekleyen işlem **broadcast** adını taşır. NumPy ve PyTorch iki tensörün şeklini şöyle uyuşturur:

1. İki şekli *sağa* hizala. Kısa olanın soluna uzunluğu 1 olan eksenler ekle.
2. Her eksen çifti için: uzunluklar eşitse tamam. Biri 1 ise o tensör, o eksende kopyalanarak diğerinin uzunluğuna genişler. İkisi farklı ve hiçbiri 1 değilse hata verir: NumPy'da `ValueError`, PyTorch'ta `RuntimeError`.
3. Sonuç şeklinin her ekseni, ikisinin büyüğüdür.

Kopyalama gerçekte bellekte yapılmaz; sanaldır. Şekil 4 iki örnek gösterir.

![Broadcast örnekleri: satır vektörünün kopyalanması ve sütunla satırın dış toplamı](gorsel/k1-sek-04.png)

*Şekil 4. A: satır vektörü her satıra eklenir. B: bir sütun ile bir satırın toplamı tam bir tablo üretir.*

Örnekler:

- `(4,3) + (3,)`: (3,) → (1, 3) → (4, 3). Sonuç `(4,3)`. Bu, sapma toplamıdır.
- `(4,1) + (1,3)`: sonuç `(4,3)`.
- `(4,3) + (4,)`: sağdan hizalayınca 3 ile 4 karşılaşır; hata.
- `(5,1) - (5,)`: `(5,)` önce `(1,5)` olur; sonuç `(5,5)`. Hata vermez ama anlamsızdır. Bu, kayıp hesaplarında klasik sessiz hatadır (bkz. "Sık yapılan hatalar").

#### 7. Parametre sayısı

*W* için *D*ₒᵤₜ×*D*ᵢₙ ağırlık, *b* için *D*ₒᵤₜ sapma var:

![Formül: \text{parametre sayısı} = D_{out}D_{in} + D_{out} = D_{out}(D_{in}+1)](gorsel/k1-form-04.png)

Birden çok katman zincirinde toplam, katmanların toplamıdır. Örnek: 784 → 128 → 10 için (784·128 + 128) + (128·10 + 10) = 100 480 + 1 290 = 101 770.

Büyük girdi, ağı hemen ağırlaştırır: 3×224×224 görüntüyü düzleştirirsen *D*ᵢₙ = 150 528 olur. Tek bir 150 528 → 1000 katman 150 528·1000 + 1000 = 150 529 000 parametre taşır. float32 için ≈ 602 MB eder (parametre başına 4 bayt). Aşama 5'te evrişimli katman bu sorunu paylaşılan ağırlıkla çözecek.

#### 8. Doğrusal katmanları üst üste koymak neden hâlâ doğrusaldır

İki katman düşün. Birinci: *h* = *W*₁*x* + *b*₁ (`W_1 ∈ ℝ^(H×D_in)`). İkinci: *y* = *W*₂*h* + *b*₂ (`W_2 ∈ ℝ^(D_out×H)`). Aralarında aktivasyon yok.

![Türetme kartı: 8. Doğrusal katmanları üst üste koymak neden hâlâ doğrusaldır](gorsel/k1-tur-03.png)

*Türetme kartı: Doğrusal katmanları üst üste koymak neden hâlâ doğrusaldır (adımlar numaralı, sonuç kutusu en altta).*

![İki doğrusal katman, W2 W1 ağırlıklı tek doğrusal katmana eşdeğerdir](gorsel/k1-sek-05.png)

*Şekil 5. İki doğrusal katman, W′ = W₂W₁ ve b′ = W₂b₁ + b₂ ile tek katmana çöker.*

İki ek not. Birincisi: çökmüş katmanın parametresi daha azdır. 5→4→3 için iki katmanda 24 + 15 = 39 parametre var; çökmüş 5→3 katmanda 18. Fazla parametre yeni bir şey öğretmez. İkincisi: rank(*W*₂*W*₁) ≤ min(rank *W*₂, rank *W*₁). Yani dar bir gizli katman (*H* küçük), *W*′*x* değerlerini en çok *H* boyutlu bir alt uzaya sıkıştırır; *b*′ eklenince bu alt uzay yalnız kayar.

#### 9. XOR: doğrusal modelin sınırı

XOR (özel veya) fonksiyonu iki ikili girdi alır; girdiler farklıysa 1, aynıysa 0 verir:

![Tablo](gorsel/k1-tab-02.png)

Doğrusal model *z* = *w*₁*x*₁ + *w*₂*x*₂ + *b* hesaplar. Karar kuralı: *z* > 0 ise sınıf 1, değilse sınıf 0. Dört noktayı doğru sınıflayan *w*₁, *w*₂, *b* var mı? **Yok.** İspat (çelişki ile):

![Türetme kartı: 9. XOR: doğrusal modelin sınırı](gorsel/k1-tur-04.png)

*Türetme kartı: XOR: doğrusal modelin sınırı (adımlar numaralı).*

![XOR dört noktası ve iki aday doğru; hiçbir doğru sınıfları ayıramaz](gorsel/k1-sek-06.png)

*Şekil 6. XOR'un dört noktası ve iki aday doğru. Doğrunun bir yanı sınıf 1'dir; her doğru en iyi yönüyle bile bir noktayı yanlış sınıflar. Hiçbir doğru iki turuncu noktayı iki mavi noktadan ayıramaz.*

> **Sonuç.** Doğrusal bir model, girdi uzayını tek bir düzlemle ikiye böler. Sınıflar bu düzlemle ayrılamıyorsa model ne kadar eğitilirse eğitilsin yapamaz. Derinlik de çare değildir (bölüm 8).

#### 10. Çıkış yolu: doğrusal olmayan bir adım ekle

İki katman arasına *φ*(*z*) = max(0, *z*) (ReLU, Konu 2) koyalım. Gizli katman: *h*₁ = max(0, *x*₁ + *x*₂), *h*₂ = max(0, *x*₁ + *x*₂ − 1). Çıkış: *y* = *h*₁ − 2*h*₂. Dört girdi için (*h*₁, *h*₂, *y*):

- (0, 0): *h* = (0, 0), *y* = 0.
- (0, 1): *h* = (1, 0), *y* = 1.
- (1, 0): *h* = (1, 0), *y* = 1.
- (1, 1): *h* = (2, 1), *y* = 2 − 2 = 0.

Dördü de doğru. Neden çalıştı? Gizli katman noktaları yeni bir uzaya taşıdı: (0, 1) ve (1, 0) aynı noktaya (1, 0) düştü. Yeni uzayda *h*₁ − 2*h*₂ = 0,5 doğrusu sınıfları ayırır (Şekil 7). Katmanlar arasındaki doğrusal olmayan adım, uzayı büküp doğrusal ayrımı mümkün kıldı.

![Gizli katmandan sonra XOR noktaları bir doğruyla ayrılır](gorsel/k1-sek-07.png)

*Şekil 7. Gizli katmandan sonra noktalar (h₁, h₂) uzayında. İki turuncu nokta çakıştı; yeşil doğru sınıfları ayırır.*

### Elle örnek

#### Bir doğrusal katman, iki örnek

*N* = 2, *D*ᵢₙ = 3, *D*ₒᵤₜ = 2:

![Formül: X=\begin{bmatrix}1&2&3\\0&-1&1\end{bmatrix},\quad W=\begin{bmatrix}1&0&-1\\2&1&0\end{bmatrix},\quad b=\begin{bmatrix}0{,}5\\-1\end{bmatrix}](gorsel/k1-form-05.png)

Şekiller: *X*: (2, 3), *W*: (2, 3), *b*: (2,). *W* devrik alınır:

![Formül: W^\top=\begin{bmatrix}1&2\\0&1\\-1&0\end{bmatrix}\ \ (3,2)](gorsel/k1-form-06.png)

**Adım 1: *XW*ᵀ, (2, 3)(3, 2) = (2, 2).**

- (satır 1, sütun 1): 1·1 + 2·0 + 3·(−1) = 1 + 0 − 3 = −2
- (satır 1, sütun 2): 1·2 + 2·1 + 3·0 = 2 + 2 + 0 = 4
- (satır 2, sütun 1): 0·1 + (−1)·0 + 1·(−1) = 0 + 0 − 1 = −1
- (satır 2, sütun 2): 0·2 + (−1)·1 + 1·0 = 0 − 1 + 0 = −1

![Formül: XW^\top=\begin{bmatrix}-2&4\\-1&-1\end{bmatrix}](gorsel/k1-form-07.png)

**Adım 2: sapmayı her satıra ekle.** *b*ᵀ = [0,5, − 1]:

![Formül: Y=\begin{bmatrix}-2+0{,}5&4-1\\-1+0{,}5&-1-1\end{bmatrix}=\begin{bmatrix}-1{,}5&3\\-0{,}5&-2\end{bmatrix}](gorsel/k1-form-08.png)

**Adım 3: denetle.** Birinci örnek, birinci nöron: *w*₁ᵀ*x* = 1·1 + 0·2 + (−1)·3 = −2, artı sapma 0,5 → −1,5. Bu sayı bölüm 2'deki tek nöron örneğiyle aynıdır, çünkü aynı *w*, *x*, *b* kullandık. Kod çıktısı da aynıdır.

#### Parametre sayısı

784 → 128 → 10: 784·128 = 100 352; +128 = 100 480. 128·10 = 1 280; +10 = 1 290. Toplam 101 770. Kod çıktısı: `101770`.

### Kod: sıfırdan

Aşağıdaki betik tek dosyadır, yalnız NumPy ister. Tensör şekillerini, tek nöronu, doğrusal katmanı, parametre sayısını, broadcast'i, katman çökmesini ve XOR'u kapsar.

```
import itertools
import numpy as np

# ---------- 1. Tensör türleri: eksen sayısı, şekil, eleman sayısı ----------
skaler = np.array(3.0)                        # 0 eksen: tek sayı
vektor = np.array([1.0, 2.0, 3.0])            # 1 eksen: (3,)
matris = np.array([[1.0, 2.0, 3.0],
                   [4.0, 5.0, 6.0]])          # 2 eksen: (2, 3)
tensor3 = np.zeros((2, 3, 4))                 # 3 eksen: (2, 3, 4)
goruntu_batch = np.zeros((8, 3, 32, 32))      # 4 eksen: (N, C, H, W)
for ad, t in [("skaler", skaler), ("vektör", vektor), ("matris", matris),
              ("3 eksenli", tensor3), ("görüntü batch", goruntu_batch)]:
    print(f"{ad:14s} ndim={t.ndim} shape={str(t.shape):15s} size={t.size}")

# ---------- 2. Tek nöron: y = w^T x + b ----------
w = np.array([1.0, 0.0, -1.0])    # ağırlık vektörü, şekil (3,)
b = 0.5                           # sapma, skaler
x = np.array([1.0, 2.0, 3.0])     # tek örnek, şekil (3,)
y = w @ x + b                     # iç çarpım: 1*1 + 0*2 + (-1)*3 + 0,5
print("\ntek nöron y =", y)

# ---------- 3. Doğrusal katman: Y = X W^T + b ----------
class Dogrusal:
    def __init__(self, d_giris, d_cikis, rng):
        self.W = rng.standard_normal((d_cikis, d_giris)) * 0.1  # (D_out, D_in)
        self.b = np.zeros(d_cikis)                              # (D_out,)

    def __call__(self, X):
        # Şekil denetimi: X iki eksenli olmalı ve son ekseni D_in olmalı
        assert X.ndim == 2, f"X 2 eksenli olmalı, gelen shape={X.shape}"
        assert X.shape[1] == self.W.shape[1], (
            f"D_in uyuşmuyor: X {X.shape}, W {self.W.shape}")
        Y = X @ self.W.T + self.b          # (N,D_in)@(D_in,D_out) + (D_out,)
        assert Y.shape == (X.shape[0], self.W.shape[0])
        return Y

    def parametre_sayisi(self):
        return self.W.size + self.b.size   # D_out*D_in + D_out

rng = np.random.default_rng(0)
katman = Dogrusal(3, 2, rng)
# Elle örnekteki sayıları yerleştir
katman.W = np.array([[1.0, 0.0, -1.0],
                     [2.0, 1.0, 0.0]])
katman.b = np.array([0.5, -1.0])
X = np.array([[1.0, 2.0, 3.0],
              [0.0, -1.0, 1.0]])
Y = katman(X)
print("\nX", X.shape, "W", katman.W.shape, "b", katman.b.shape, "-> Y", Y.shape)
print(Y)

# Her satır, tek nöron formülünün bir kez uygulanması olmalı
for n in range(X.shape[0]):
    for j in range(katman.W.shape[0]):
        assert np.isclose(Y[n, j], katman.W[j] @ X[n] + katman.b[j])
print("Y[n,j] = w_j . x_n + b_j  denetimi geçti")

# ---------- 4. Parametre sayısı ----------
def mlp_parametre(boyutlar):
    return sum(a * c + c for a, c in zip(boyutlar[:-1], boyutlar[1:]))
print("\n784->128->10 parametre:", mlp_parametre([784, 128, 10]))
print("150528->1000 parametre:", mlp_parametre([150528, 1000]))

# ---------- 5. Broadcast ----------
A = np.zeros((4, 3))
print("\n(4,3)+(3,)  ->", (A + np.zeros(3)).shape)
print("(4,1)+(1,3) ->", (np.zeros((4, 1)) + np.zeros((1, 3))).shape)
try:
    A + np.zeros(4)                 # son eksenler 3 ve 4: uyuşmaz
except ValueError as e:
    print("(4,3)+(4,)  -> ValueError:", e)
kare = np.zeros((3, 3)) + np.arange(3)   # (3,3)+(3,): hata vermez ama satır/sütun karışabilir
print("(3,3)+(3,)  ->", kare.shape, "(sessiz hata riski)")
tahmin = np.zeros((5, 1))                # model çıkışı (N,1)
hedef = np.zeros(5)                      # etiketler (N,)
print("(5,1)-(5,)  ->", (tahmin - hedef).shape, " beklenen (5,) ya da (5,1) idi!")

# ---------- 6. Üst üste doğrusal katman = tek doğrusal katman ----------
rng = np.random.default_rng(1)
K1, K2 = Dogrusal(5, 4, rng), Dogrusal(4, 3, rng)
K1.b = rng.standard_normal(4)
K2.b = rng.standard_normal(3)
Xr = rng.standard_normal((6, 5))
iki_katman = K2(K1(Xr))
W_tek = K2.W @ K1.W                  # (3,4)@(4,5) = (3,5)
b_tek = K2.W @ K1.b + K2.b           # (3,4)@(4,) + (3,) = (3,)
tek_katman = Xr @ W_tek.T + b_tek
print("\niki katman = tek katman mı?", np.allclose(iki_katman, tek_katman))
print("iki katman parametresi:", K1.parametre_sayisi() + K2.parametre_sayisi(),
      " tek katman:", W_tek.size + b_tek.size)

# ---------- 7. XOR: doğrusal model 4/4 yapamaz ----------
XOR_X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
XOR_y = np.array([0, 1, 1, 0])
izgara = np.arange(-2.0, 2.01, 0.25)      # w1, w2, b için aday değerler
en_iyi, deneme = 0, 0
for w1, w2, bb in itertools.product(izgara, izgara, izgara):
    tahmin = (XOR_X @ np.array([w1, w2]) + bb > 0).astype(int)   # z>0 ise sınıf 1
    en_iyi = max(en_iyi, int((tahmin == XOR_y).sum()))
    deneme += 1
print(f"\n{deneme} doğrusal aday denendi, en iyi doğru sayısı: {en_iyi}/4")

# Elle kurulmuş iki katmanlı ağ (ReLU ile): h1=relu(x1+x2), h2=relu(x1+x2-1), y=h1-2*h2
relu = lambda z: np.maximum(z, 0.0)
W1 = np.array([[1.0, 1.0], [1.0, 1.0]])
b1 = np.array([0.0, -1.0])
W2 = np.array([[1.0, -2.0]])
H = relu(XOR_X @ W1.T + b1)
cikis = (H @ W2.T).ravel()
print("gizli katman H:\n", H)
print("ağ çıkışı:", cikis, " hedef:", XOR_y)
```

Beklenen çıktı (bu makinede çalıştırıldı, NumPy 2.5.5):

```
skaler         ndim=0 shape=()              size=1
vektör         ndim=1 shape=(3,)            size=3
matris         ndim=2 shape=(2, 3)          size=6
3 eksenli      ndim=3 shape=(2, 3, 4)       size=24
görüntü batch  ndim=4 shape=(8, 3, 32, 32)  size=24576

tek nöron y = -1.5

X (2, 3) W (2, 3) b (2,) -> Y (2, 2)
[[-1.5  3. ]
 [-0.5 -2. ]]
Y[n,j] = w_j . x_n + b_j  denetimi geçti

784->128->10 parametre: 101770
150528->1000 parametre: 150529000

(4,3)+(3,)  -> (4, 3)
(4,1)+(1,3) -> (4, 3)
(4,3)+(4,)  -> ValueError: operands could not be broadcast together with shapes (4,3) (4,) 
(3,3)+(3,)  -> (3, 3) (sessiz hata riski)
(5,1)-(5,)  -> (5, 5)  beklenen (5,) ya da (5,1) idi!

iki katman = tek katman mı? True
iki katman parametresi: 39  tek katman: 18

4913 doğrusal aday denendi, en iyi doğru sayısı: 3/4
gizli katman H:
 [[0. 0.]
 [1. 0.]
 [1. 0.]
 [2. 1.]]
ağ çıkışı: [0. 1. 1. 0.]  hedef: [0 1 1 0]
```

Çıktıyı okuma:

- Son satırlardaki "3/4": 4913 doğrusal aday arasında hiçbiri dört noktayı birden doğru sınıflayamadı. Bu bir ispat değildir (ızgara sonludur); ispat bölüm 9'daki çelişkidir. Kod yalnız ispatı doğrular.
- "iki katman = tek katman mı? True": bölüm 8'in cebiri sayısal olarak doğrulandı.
- Elle kurulan ReLU ağı `[0. 1. 1. 0.]` verdi, hedefle aynı.

### Sık yapılan hatalar

**Hata 1.** Belirti: kayıp garip derecede büyük, eğitim öğrenmiyor, ama hata mesajı yok. Neden: `tahmin` şekli `(N,1)`, `hedef` şekli `(N,)`. `tahmin - hedef` broadcast ile `(N,N)` olur ve kayıp *N*² terimin ortalaması çıkar. Düzeltme: iki tarafın şeklini baştan eşitle (`hedef.reshape(-1,1)` ya da `tahmin.squeeze(1)`) ve kayıp öncesi `assert` yaz.

**Hata 2.** Belirti: `X @ W` şekil hatası verir. Ya da *D*ᵢₙ = *D*ₒᵤₜ iken hata vermez ama sonuç yanlıştır. Neden: *W*'nin şekli `(D_out, D_in)`; çarpımda devriği (`W.T`) gerekir. Düzeltme: formülü her zaman şekil denklemiyle yaz: `(N,D_in)@(D_in,D_out)`.

**Hata 3.** Belirti: tek örneği ağa verince `(D,)` ile `(N,D)` karışır, çıktı yanlış eksenden toplanır. Düzeltme: tek örnek bile olsa `(1,D)` şeklini kullan; batch ekseni her zaman var olsun.

**Hata 4.** Belirti: parametre sayısı elle hesapla uyuşmuyor. Neden: sapmalar unutulmuş ya da *N* hesaba katılmış. Düzeltme: *D*ₒᵤₜ(*D*ᵢₙ + 1). *N* hiçbir zaman girmez.

**Hata 5.** Belirti: 10 katmanlı ağ, 1 katmanlı ağdan iyi değil. Neden: aralarında aktivasyon yok; ağ tek doğrusal katmana çöker (bölüm 8). Düzeltme: Konu 2.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** `X` şekli `(32, 100)`; `W` şekli `(10, 100)`; `b` şekli `(10,)`. `X @ W.T + b` sonucunun şekli nedir?

a) (10, 32): her nöron için bir satır

b) (32, 100): girdi şekli korunur

c) (32, 10): her örnek için 10 çıkış

d) (100, 10): devrik ağırlık şekli

**Soru 2.** 20 girdili, 5 nöronlu, sapmalı bir doğrusal katman kaç parametre taşır?

a) 105: ağırlık için 100, sapma için 5

b) 100: yalnız ağırlık matrisi sayılır

c) 125: ağırlık ile girdi sayısı çarpılır

d) 25: yalnız eksen uzunlukları toplanır

**Soru 3.** `a` şekli `(8, 1)`, `c` şekli `(8,)`. `a - c` sonucunun şekli nedir?

a) (8,): eksik eksen silinir ve fark alınır

b) (8, 1): ilk operand şekli korunur

c) ValueError: şekiller uyuşmaz

d) (8, 8): c, (1, 8) olur ve her yöne genişler

**Soru 4.** Aralarında aktivasyon olmayan iki katman: 5→4 ve 4→3. Hangi ifade doğrudur?

a) Eşdeğeri yoktur; iki katman daha çok işlev öğrenir

b) Eşdeğeri tek bir 5→3 katmandır; *W*′ = *W*₂*W*₁

c) Eşdeğeri tek bir 5→4 katmandır; ikinci katman silinir

d) Eşdeğeri *W*₁*W*₂'dir; çarpım sırası fark etmez

**Soru 5.** XOR için *w*₁ = 1, *w*₂ = 1, *b* = −0,5 ve karar kuralı *z* > 0 ⇒ 1 olsun. Dört noktadan kaçı doğru sınıflanır?

a) 4: model XOR'u çözer

b) 2: sınıf 1 noktaları yanlış

c) 3: (1,1) noktası yanlış

d) 1: yalnız (0,0) doğru

### Kendin yap

1. **Kaynağa bakmadan yaz.** NumPy ile `Dogrusal` sınıfı yaz: `__init__(d_giris, d_cikis)`, `__call__(X)`, `parametre_sayisi()`. `__call__` içinde iki `assert` olsun (eksen sayısı ve son eksen uzunluğu). Beklenen çıktı: `X (2,3)` girdisi için `Y (2,2)`; elle örnekteki sayılarla `[[-1.5, 3], [-0.5, -2]]`.
2. **Bozup ölç.** (a) `(N,1)` tahmin ile `(N,)` hedefin farkını al; `N=1000` için sonucun `nbytes` değerini yazdır (yaklaşık 8 MB) ve doğru şekildeki farkın 8 KB olduğunu göster. (b) 2 nöronlu ReLU gizli katmanın *W*₁, *b*₁, *W*₂ değerlerini rastgele ata; XOR'u dört doğru yapan ağı kaç denemede bulursun? Say ve yazdır.
3. **Medium yazısı.** Başlık: "Yüz doğrusal katman neden tek bir katmandır? Şekillerle sinir ağının ilk dersi". Üç şekil fikri: (a) 784→128→10 ağında şekil akış şeması, her okun üstünde tensör şekli; (b) XOR'un giriş uzayı ile gizli katman uzayını yan yana gösteren çift panel; (c) `(N,1)-(N,)` hatasında oluşan `(N,N)` farkın ısı haritası ile doğru `(N,)` farkının yan yana çizimi.

## Konu 2: Aktivasyon fonksiyonları

### Önce hatırla

Önceki dersten üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** `X` şekli `(N, D_in)` ise doğrusal katmanın `W`, `b` ve `Y` şekilleri nedir?

**Soru 2.** İki doğrusal katmanın arasına hiçbir şey koymazsan ağ ne olur? Kanıtın ana adımı nedir?

**Soru 3.** Doğrusal bir model XOR'u neden öğrenemez?

### Neden gerekli

Konu 1'de gördük: doğrusal katmanlar üst üste konunca yine doğrusal kalır. XOR bunun somut bedeliydi. Çıkış yolunu da gördük: katmanlar arasına max(0, *z*) gibi doğrusal olmayan bir adım koymak.

Bu adıma **aktivasyon fonksiyonu** (activation function) denir. Her nöron önce *z* = *w*ᵀ*x* + *b* hesaplar. Sonra *y* = *φ*(*z*) uygular. Burada *φ* eleman bazlı çalışır: tensörün her elemanına ayrı ayrı uygulanır, şekil değişmez.

Aktivasyon seçimi eğitimin hızını ve başarısını doğrudan etkiler. Üç soru sorarız:

- Çıkış aralığı ne? (Sınırlı mı, sınırsız mı?)
- Türev ne yapar? Büyük |*z*| için sıfıra gider mi? Gradyan (gradient) geri geçişte bu türevle çarpılır; sıfırsa öğrenme durur.
- Çıkış sıfır merkezli mi?

Konu 4 ve Ders 3.2'de geri yayılım (backpropagation) öğrenilecek. Şimdilik bilmen yeterli: bir aktivasyonun türevi geri geçişteki gradyanı çarpar. Bu yüzden her aktivasyon için türevi de türeteceğiz.

### Sezgi

Altı fonksiyon, iki aile:

- **S biçimli (sigmoidal)**: sigmoid ve tanh. İki uçta yataylaşır; çıkış sınırlıdır.
- **ReLU ailesi**: ReLU, Leaky ReLU, GELU, SiLU. İlk ikisi parçalı doğrusaldır; GELU ve SiLU pürüzsüzdür. Pozitif tarafta (yaklaşık) *y* = *z* gibi davranır; sınırsızdır.

![Sigmoid ve tanh eğrileri; ikisi de uçlarda yataylaşır](gorsel/k2-sek-01.png)

*Şekil 1. Sigmoid ve tanh. Değerler formülden hesaplandı. Uçlarda eğri yataylaşır.*

![ReLU, Leaky ReLU, GELU ve SiLU eğrileri](gorsel/k2-sek-02.png)

*Şekil 2. ReLU ailesi. GELU ve SiLU, ReLU'nun köşesini yumuşatır ve negatif tarafta küçük bir çukur oluşturur.*

Şekil 2'de dikkat et: GELU ve SiLU monoton değildir. Sıfırın solunda eksi değerlere iner, bir en küçük değerden geçer; *z* → −∞ giderken yeniden sıfıra yaklaşır. ReLU monotondur.

![Aktivasyonların türevleri; sigmoid türevi en çok 0,25](gorsel/k2-sek-03.png)

*Şekil 3. Türevler. Sigmoid ve tanh türevi uçlarda sıfıra gider. ReLU türevi pozitifte 1, negatifte 0'dır.*

### Matematik: adım adım

#### 1. Doğrusal olmama neden gerekir (özet)

Konu 1, bölüm 8: *M* doğrusal katman tek doğrusal katmana çöker. Aralara *φ* koyunca *y* = *W*₂ *φ*(*W*₁*x* + *b*₁) + *b*₂ olur. *φ* doğrusal değilse bu ifade *Wx* + *b* biçiminde yazılamaz. Derinlik anlam kazanır. Konu 1'in XOR örneğinde *φ* = ReLU idi.

#### 2. Sigmoid

![Formül: \sigma(z) = \frac{1}{1+e^{-z}}](gorsel/k2-form-01.png)

Çıkış aralığı (0, 1). *z* → +∞ için *e*⁻ᶻ → 0, *σ* → 1. *z* → −∞ için *e*⁻ᶻ → ∞, *σ* → 0. *σ*(0) = 1/2.

**Simetri:** 1 − *σ*(*z*) = (1 + *e*⁻ᶻ − 1)/(1 + *e*⁻ᶻ) = *e*⁻ᶻ/(1 + *e*⁻ᶻ) = 1/(*e*ᶻ + 1) = *σ*(−*z*). Son adımda pay ve paydayı *e*ᶻ ile çarptık.

**Türev.**

![Türetme kartı: 2. Sigmoid](gorsel/k2-tur-01.png)

*Türetme kartı: Sigmoid (adımlar numaralı, sonuç kutusu en altta).*

#### 3. tanh

![Formül: \tanh(z)=\frac{e^{z}-e^{-z}}{e^{z}+e^{-z}}](gorsel/k2-form-02.png)

Aralık (−1, 1). Tek fonksiyondur: tanh(−*z*) = −tanh(*z*). tanh(0) = 0. Sigmoid ile ilişki:

![Formül: 2\sigma(2z)-1 = \frac{2}{1+e^{-2z}}-1 = \frac{1-e^{-2z}}{1+e^{-2z}} = \frac{e^{z}-e^{-z}}{e^{z}+e^{-z}} = \tanh(z)](gorsel/k2-form-03.png)

(Son eşitlikte pay ve paydayı *e*ᶻ ile çarptık.) Yani tanh, ölçeklenmiş ve kaydırılmış sigmoiddir.

**Türev.** *u* = *e*ᶻ − *e*⁻ᶻ ve *v* = *e*ᶻ + *e*⁻ᶻ olsun. *u*′ = *e*ᶻ + *e*⁻ᶻ = *v*, *v*′ = *e*ᶻ − *e*⁻ᶻ = *u*.

![Türetme kartı: 3. tanh](gorsel/k2-tur-02.png)

*Türetme kartı: tanh (adımlar numaralı).*

Çapraz denetim: tanh(*z*) = 2*σ*(2*z*) − 1 ifadesinin türevi 4 *σ*′(2*z*), yani 4*σ*(2*z*)(1 − *σ*(2*z*)). *σ*(2*z*) = (1 + *t*)/2 (*t* = tanh *z*) koyarsak 4·(1 + *t*)/2·(1 − *t*)/2 = 1 − *t*². Aynı sonuç.

> **Sonuç.**
>
> ![Formül: \tanh'(z) = 1-\tanh^2(z)\in(0,1]](gorsel/k2-form-04.png)
>
> tanh ′(0) = 1. Sigmoid'in en çok 0,25'lik türevine göre dört kat büyük başlar.

#### 4. ReLU ve Leaky ReLU

![Formül: \mathrm{ReLU}(z)=\max(0,z)=\begin{cases} z & z>0\\ 0 & z\le0\end{cases}\qquad \mathrm{ReLU}'(z)=\begin{cases} 1 & z>0\\ 0 & z<0\end{cases}](gorsel/k2-form-05.png)

Aralık [0, ∞). *z* = 0'da türev tanımsızdır (sol eğim 0, sağ eğim 1). Pratikte bir değer seçilir; PyTorch'ta ReLU'nun *z* = 0 noktasındaki gradyanı 0'dır. Gerçek sayılarla tam 0 gelme olasılığı çok düşüktür; önemli değildir.

Leaky ReLU, negatif tarafa küçük bir eğim *α* verir:

![Formül: \mathrm{LeakyReLU}(z)=\begin{cases} z & z>0\\ \alpha z & z\le0\end{cases}\qquad \mathrm{LeakyReLU}'(z)=\begin{cases} 1 & z>0\\ \alpha & z<0\end{cases}](gorsel/k2-form-06.png)

Tipik *α* = 0,01 (PyTorch varsayılanı). Aralık (−∞, ∞).

#### 5. GELU

Φ(*z*), standart normal dağılımın birikimli dağılım fonksiyonudur (CDF): Φ(*z*) = *P*(*Z* ≤ *z*), *Z* ∼ 𝒩(0, 1). Yoğunluğu `ϕ(z) = (1/√(2π)) e^(−z^2/2)`; Φ′(*z*) = *ϕ*(*z*) (CDF'nin türevi yoğunluktur). Kapalı biçimi: Φ(*z*) = (1/2)(1 + erf(*z*/√2)).

![Formül: \mathrm{GELU}(z)=z\,\Phi(z)](gorsel/k2-form-07.png)

Sezgi: girdiyi *z*'nin standart normalde ne kadar "büyük" olduğuyla çarpar. *z* çok pozitifse Φ ≈ 1, çıkış ≈ *z*. *z* çok negatifse Φ ≈ 0, çıkış ≈ 0. Arada yumuşak bir geçiş var.

**Türev.** Çarpım kuralı: (*z* Φ(*z*))′ = 1·Φ(*z*) + *z* Φ′(*z*) = Φ(*z*) + *z* *ϕ*(*z*).

> **Sonuç.**
>
> ![Formül: \mathrm{GELU}'(z)=\Phi(z)+z\,\phi(z)](gorsel/k2-form-08.png)
>
> Pratikte yaygın bir yaklaşık biçim vardır: 0,5 *z*(1 + tanh(√(2/*π*) (*z* + 0,044715 *z*³))). Kodda erf'li tam biçimle farkı en çok 4,7×10⁻⁴ çıktı (z ∈ [−5, 5]).

Not: GELU, *z* ≈ −0,752'de en küçük değeri olan −0,170'i alır (kodla hesaplandı). Sonra sıfıra döner. Bu monoton olmayan çukur ReLU'da yoktur.

#### 6. SiLU (Swish)

![Formül: \mathrm{SiLU}(z)=z\,\sigma(z)](gorsel/k2-form-09.png)

Ad notu: Ramachandran, Zoph ve Le (2017, "Searching for Activation Functions") Swish'i *z* *σ*(*βz*) olarak tanımlar; *β* sabit ya da öğrenilen bir parametredir. *β* = 1 hâli SiLU'dur. PyTorch'ta karşılığı `nn.SiLU`'dur.

**Türev.** Çarpım kuralı ve *σ*′ = *σ*(1 − *σ*):

![Türetme kartı: 6. SiLU (Swish)](gorsel/k2-tur-03.png)

*Türetme kartı: SiLU (Swish) (adımlar numaralı, sonuç kutusu en altta).*

#### 7. Çıkış aralıkları (özet tablo)

![Tablo](gorsel/k2-tab-01.png)

#### 8. Doygunluk ve türevin sıfıra gitmesi

**Doygunluk** (saturation): girdi büyüdükçe çıkışın değişmeyip yataylaştığı bölge. Sigmoid ve tanh için |*z*| büyükken eğri düzdür; eğim sıfıra yakındır.

Sigmoid için sınır: *z* ≥ 0 iken *σ*′(*z*) = *e*⁻ᶻ/((1 + *e*⁻ᶻ)²) ≤ *e*⁻ᶻ, çünkü payda ≥ 1. *σ*′ çift fonksiyondur (*σ*′(−*z*) = *σ*′(*z*), simetriden). O hâlde `σ′(z) ≤ e^(−|z|)`: türev, |*z*| ile üstel olarak sıfıra iner. Kodun çıktısı: *σ*′(5) = 0,0066; *σ*′(10) = 4,5×10⁻⁵.

Neden sorun? Geri geçişte bir nörondan önceki gradyan, sonraki gradyanın *φ*′(*z*) ile çarpımıdır. *φ*′ ≈ 0 ise gradyan o nörondan geçemez; ağırlıklar güncellenmez. Daha da kötüsü: katman katman çarpılır. Yalnızca sigmoid türevlerinin en iyi hâlini (0,25) alsak ve ağırlık çarpanlarını yok sayarsak, 10 katmanda gradyan en çok 0,25¹⁰ ≈ 9,5×10⁻⁷ ile çarpılır. Bu "kaybolan gradyan" sorunudur; Ders 3.4'te ağırlıkları da hesaba katarak işleyeceğiz.

#### 9. Sıfır merkezli çıkış neden önemli

Bir nöron girdileri `x_1, …, x_D` (önceki katmanın çıkışları) alsın. *z* = Σᵢ *w*ᵢ*x*ᵢ + *b*. Kayıp *L* için zincir kuralı:

![Formül: \frac{\partial L}{\partial w_i}=\frac{\partial L}{\partial z}\cdot\frac{\partial z}{\partial w_i}=\delta\,x_i,\qquad \delta:=\frac{\partial L}{\partial z}](gorsel/k2-form-10.png)

*δ* tek bir sayıdır; bütün *i* için aynıdır. Önceki katman sigmoid ise tüm *x*ᵢ > 0. O zaman bütün *δx*ᵢ aynı işaretlidir (*δ*'nın işareti). Güncelleme Δ*w*ᵢ = −*η* *δ* *x*ᵢ olduğundan tüm ağırlıklar birlikte artar ya da birlikte azalır. Güncelleme vektörü yalnız "hepsi artı" ya da "hepsi eksi" bölgelere gidebilir. İdeal yön "*w*₁ artsın, *w*₂ azalsın" ise yol zikzak çizer (Şekil 4).

![Girdiler pozitifken ağırlık güncellemesi yalnız birinci ve üçüncü bölgeye gider; hedefe zikzakla varılır](gorsel/k2-sek-04.png)

*Şekil 4. Tüm girdiler pozitifken Δ*w* yalnız turuncu bölgelere gider. Sağ-alttaki hedefe zikzakla varılır. Şema; sayılar örnektir.*

Bu argüman tek örnek için kesindir. Batch ortalamasında farklı örneklerin *δ*'ları farklı işaret taşıyabilir; etki hafifler ama yok olmaz. Tanh çıkışı 0 etrafındadır (kodda ortalama +0,001); sigmoid ortalaması 0,501. Dürüst bir not: ReLU çıkışı da negatif olmaz (kodda ortalama +0,548); ReLU bu sorunu taşır ama başka avantajları (türevi doymaz, ucuzdur) bunu aşar.

#### 10. Ölü ReLU

Bir ReLU nöronu için bütün eğitim örneklerinde *z* < 0 olursa: çıkış hep 0, türev hep 0. Ağırlık gradyanı *δx*ᵢ içinde *δ* = 0 çıkar (türev çarpanı sıfır). Ağırlık hiç güncellenmez; nöron "ölür". Girdileri sabit veri olan ilk katmanda bu kalıcıdır. Daha derin katmanda girdiler önceki katmanların çıkışıdır; onlar değişince nöron nadiren yeniden *z* > 0 bölgesine dönebilir. Tipik neden: büyük bir öğrenme oranı tek adımda sapmayı çok negatif yapar. Kod örneğinde *b* = −10 ve girdiler [0, 1] aralığında olduğundan 1000 örneğin hiçbirinde *z* > 0 olmadı.

Çare: Leaky ReLU (negatif tarafta türev *α* ≠ 0; nöron yeniden canlanabilir), daha küçük öğrenme oranı, GELU/SiLU gibi yumuşak seçenekler ve iyi ilklendirme (Ders 3.4).

#### 11. Hangisi nerede kullanılır

![Tablo](gorsel/k2-tab-02.png)

Bu liste bir eğilimdir, kural değildir. Şüphen varsa mimarinin orijinal makalesindeki seçimi kullan.

#### 12. Evrensel yaklaşım teoreminin sezgisi

**Teorem (özet).** *K* ⊂ ℝᴰ kompakt (kapalı ve sınırlı) bir küme olsun, örneğin [*a*, *b*] aralığı ya da bir küp. *f*: *K* → ℝ sürekli olsun. Ağ şu yapıda olsun: tek gizli katman, gizli katmanda aktivasyon *φ*, doğrusal çıkış katmanı. *φ* polinom değilse her *ε* > 0 için `max_(x∈K) |g(x) − f(x)| < ε` sağlayan, yeterince geniş (yeterince çok nöronlu) bir *g* ağı vardır. Tarihçe: Cybenko (1989) ve Hornik, Stinchcombe ve White (1989) sigmoid türü ("sıkıştıran", squashing) aktivasyonlar için; Leshno vd. (1993) ReLU'yu da kapsayan bütün polinom olmayan aktivasyonlar için (yerel sınırlı, parçalı sürekli *φ*; bu sınıfta "polinom olmama" koşulu gereklidir de). Polinom aktivasyon neden yetmez: *φ* derecesi *k* olan bir polinomsa, nöron sayısı ne olursa olsun ağ derecesi en çok *k* olan bir polinom üretir. Bu polinomlar sabit bir sonlu boyutlu uzaydır; ör. [−1, 1] üzerinde |*x*|'e belli bir hatanın altına inemez. Kompaktlık da gereklidir: (0, 1) açık aralığındaki 1/*x* gibi sınırsız bir fonksiyona tek tip yaklaşım yapılamaz. Teorem varlık söyler: kaç nöron gerektiğini ve ağın eğitimle bulunup bulunamayacağını söylemez.

ReLU için sezgi şöyle kurulur. Tek girdili bir gizli nöron ReLU(*wx* + *b*), *x* = −*b*/*w* noktasında bir köşe olan "dirsek" şeklindedir. Üç dirseği toplayalım:

![Formül: \mathrm{ReLU}(x)-2\,\mathrm{ReLU}(x-1)+\mathrm{ReLU}(x-2)](gorsel/k2-form-11.png)

*x* ≤ 0 için 0. 0 ≤ *x* ≤ 1 için *x*. 1 ≤ *x* ≤ 2 için *x* − 2(*x* − 1) = 2 − *x*. *x* ≥ 2 için *x* − 2(*x* − 1) + (*x* − 2) = 0. Sonuç: [0, 2] üzerinde, tepesi 1 olan bir üçgen (Şekil 5). Üçgenleri kaydırıp ölçekleyip toplamak istediğin parçalı doğrusal eğriyi verir.

![Üç ReLU'nun toplamı bir üçgen (hat) fonksiyonu oluşturur](gorsel/k2-sek-05.png)

*Şekil 5. Üç ReLU'nun toplamı (kesik çizgi) bir üçgen kurar. Bileşenler çizim alanından taşar; çerçeve dışı kısımlar kesilmiştir.*

**Genel kurulum.** [*a*, *b*] üzerinde *f*'yi *n* parçalı doğruyla yaklaşıklayalım. Düğümler *x*ₖ = *a* + *k* (*b* − *a*)/*n*, *k* = 0, …, *n*. Parça eğimleri *s*ₖ = (*f*(*x*ₖ₊₁) − *f*(*x*ₖ))/(*x*ₖ₊₁ − *x*ₖ), *k* = 0, …, *n* − 1. Şu ağ bu parçalı doğrusal eğrinin aynısıdır:

![Formül: g(x)=f(x_0)+\sum_{k=0}^{n-1}c_k\,\mathrm{ReLU}(x-x_k),\qquad c_0=s_0,\quad c_k=s_k-s_{k-1}\ (k\ge1)](gorsel/k2-form-12.png)

Doğrulama, *x* ∈ [*a*, *b*] için üç adımda:

![Türetme kartı: 12. Evrensel yaklaşım teoreminin sezgisi](gorsel/k2-tur-04.png)

*Türetme kartı: Evrensel yaklaşım teoreminin sezgisi (adımlar numaralı).*

Ağ olarak okunuşu: giriş ağırlığı 1, gizli sapma −*x*ₖ, çıkış ağırlığı *c*ₖ, çıkış sapması *f*(*x*₀); tek gizli katman, *n* nöron.

Hata: *f* iki kez türevlenebilirse parçalı doğrusal interpolasyon hatası en çok (*h*²/8) max |*f*′′|'dür; *h* düğüm aralığıdır (standart sonuç). sin *x* için *h* = 2*π*/*n*, max |*f*′′| = 1. *n* = 32 için 0,19635²/8 ≈ 0,0048. Kodun ölçtüğü hata: 0,0048. Uyuyor.

![ReLU toplamıyla sinüs eğrisinin parçalı doğrusal yaklaşımı; ReLU sayısı artınca hata azalır](gorsel/k2-sek-06.png)

*Şekil 6. sin *x*, 4 ve 8 ReLU ile. Düğümler sin üzerinde; ReLU sayısı artınca hata düşer (kodun ölçtüğü en büyük hata 0,2105 ve 0,0704).*

> **Sonuç.** *n* ReLU nöronu, tek girdili bir fonksiyonda en çok *n* + 1 doğru parçası verir. Nöron sayısı arttıkça sürekli bir fonksiyona istenen kadar yaklaşılır. Teorem yalnız "temsil edilebilir" der; derinliğin aynı işi çok daha az nöronla yapabildiği ise Goodfellow vd. bölüm 6.4.1'de tartışılır; bu derste kanıtlanmadı.

### Elle örnek

İki girdi için aktivasyon ve türev değerlerini kendin hesapla: *z* = 1 ve *z* = −2. Gerekli sabitler: *e*⁻¹ = 0,367879, *e*² = 7,389056, Φ(1) = 0,841345, *ϕ*(1) = 0,241971, Φ(−2) = 0,022750, *ϕ*(−2) = 0,053991.

#### *z* = 1

- sigmoid: *σ*(1) = 1/(1 + 0,367879) = 0,731059. Türev: 0,731059×0,268941 = 0,196612.
- tanh: tanh(1) = 0,761594. Türev: 1 − 0,761594² = 1 − 0,580026 = 0,419974.
- ReLU: 1; türev 1. Leaky ReLU: 1; türev 1.
- GELU: 1×0,841345 = 0,841345. Türev: 0,841345 + 1×0,241971 = 1,083316 (kod: 1,083315; son hane yuvarlama).
- SiLU: 1×0,731059 = 0,731059. Türev: 0,731059 (1 + 1×0,268941) = 0,731059×1,268941 = 0,927671.

#### *z* = −2

- sigmoid: *σ*(−2) = 1/(1 + 7,389056) = 0,119203. Türev: 0,119203×0,880797 = 0,104994.
- tanh: tanh(−2) = −0,964028. Türev: 1 − 0,964028² = 1 − 0,929350 = 0,070650 (kod: 0,070651; son hane yuvarlama).
- ReLU: 0; türev 0. Leaky ReLU (*α* = 0,01): −0,02; türev 0,01.
- GELU: −2×0,022750 = −0,045500. Türev: 0,022750 + (−2)(0,053991) = 0,022750 − 0,107982 = −0,085232.
- SiLU: −2×0,119203 = −0,238406. Türev: 0,119203 (1 + (−2)(0,880797)) = 0,119203×(1 − 1,761594) = −0,090784.

Gözlem: *z* = −2'de ReLU türevi 0'dır; Leaky ReLU, GELU ve SiLU küçük de olsa sıfırdan farklı bir gradyan geçirir. GELU ve SiLU türevi bu noktada negatiftir: negatif bölgenin çukur kısmında çıkış *z* arttıkça azalır.

### Kod: sıfırdan

Betik altı aktivasyonu ve türevini NumPy ile yazar; merkezi farkla doğrular; doygunluğu, sıfır merkezli çıkışı, ölü ReLU'yu ve ReLU ile sin kurmayı gösterir. Sayısal türev yöntemi Konu 4'te ayrıntılı işlenecek; burada (*f*(*z* + *h*) − *f*(*z* − *h*))/2*h* kullanıyoruz.

```
import math
import numpy as np

# ---------- Aktivasyonlar ve türevleri (z: NumPy dizisi) ----------
def sigmoid(z):
    # Kararlı biçim: z>=0 için 1/(1+e^-z), z<0 için e^z/(1+e^z); taşma olmaz
    out = np.empty_like(z)
    p = z >= 0
    out[p] = 1.0 / (1.0 + np.exp(-z[p]))
    e = np.exp(z[~p])
    out[~p] = e / (1.0 + e)
    return out
def d_sigmoid(z):
    s = sigmoid(z)
    return s * (1.0 - s)                      # sigma' = sigma (1 - sigma)

def tanh(z): return np.tanh(z)
def d_tanh(z): return 1.0 - np.tanh(z) ** 2   # tanh' = 1 - tanh^2

def relu(z): return np.maximum(z, 0.0)
def d_relu(z): return (z > 0).astype(float)   # z=0 için 0 seçildi

def leaky_relu(z, a=0.01): return np.where(z > 0, z, a * z)
def d_leaky_relu(z, a=0.01): return np.where(z > 0, 1.0, a)

erf = np.vectorize(math.erf)
def Phi(z): return 0.5 * (1.0 + erf(z / math.sqrt(2.0)))            # standart normal CDF
def phi(z): return np.exp(-0.5 * z ** 2) / math.sqrt(2.0 * math.pi)  # standart normal yoğunluk
def gelu(z): return z * Phi(z)
def d_gelu(z): return Phi(z) + z * phi(z)      # (z Phi)' = Phi + z phi
def gelu_tanh(z):                              # tanh yaklaşığı
    return 0.5 * z * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (z + 0.044715 * z ** 3)))

def silu(z): return z * sigmoid(z)
def d_silu(z):
    s = sigmoid(z)
    return s * (1.0 + z * (1.0 - s))           # sigma + z sigma (1 - sigma)

ETKINLER = {
    "sigmoid": (sigmoid, d_sigmoid), "tanh": (tanh, d_tanh), "relu": (relu, d_relu),
    "leaky_relu": (leaky_relu, d_leaky_relu), "gelu": (gelu, d_gelu), "silu": (silu, d_silu),
}

# ---------- 1. Sayısal türevle karşılaştırma (merkezi fark) ----------
z = np.linspace(-6, 6, 241)
z = z[np.abs(z) > 1e-9]                 # ReLU'nun köşesi olan 0'ı dışarıda bırak
h = 1e-5
print("Analitik türev ile merkezi fark arasındaki en büyük mutlak fark:")
for ad, (fn, dfn) in ETKINLER.items():
    sayisal = (fn(z + h) - fn(z - h)) / (2 * h)
    print(f"  {ad:11s} {np.max(np.abs(sayisal - dfn(z))):.2e}")

# ---------- 2. Çıkış aralığı ve türevin değeri ----------
print("\nz        sigmoid'   tanh'     relu'  silu'    gelu'")
for v in [-10.0, -5.0, -1.0, 0.5, 1.0, 5.0, 10.0]:
    a = np.array([v])
    print(f"{v:6.1f}  {d_sigmoid(a)[0]:.6f}  {d_tanh(a)[0]:.6f}  {d_relu(a)[0]:.0f}  {d_silu(a)[0]:+.4f}  {d_gelu(a)[0]:+.4f}")
print("sigmoid' en büyük değeri (z=0):", d_sigmoid(np.array([0.0]))[0])
print("0,25'in 10. kuvveti:", 0.25 ** 10)

# ---------- 3. Özdeşlikler ----------
zz = np.linspace(-5, 5, 101)
print("\ntanh(z) = 2 sigmoid(2z) - 1 :", np.allclose(np.tanh(zz), 2 * sigmoid(2 * zz) - 1))
print("max |gelu - gelu_tanh|      :", f"{np.max(np.abs(gelu(zz) - gelu_tanh(zz))):.2e}")
ince = np.linspace(-4, 4, 800001)
for ad, fn in [("gelu", gelu), ("silu", silu)]:
    y = fn(ince)
    i = int(np.argmin(y))
    print(f"{ad} en küçük değeri: {y[i]:.4f}  (z = {ince[i]:.3f})")

# ---------- 4. Sıfır merkezli çıkış ----------
rng = np.random.default_rng(0)
girdi = rng.standard_normal((1000, 4))
w = rng.standard_normal(4)
for ad, fn in [("sigmoid", sigmoid), ("tanh", tanh), ("relu", relu)]:
    print(f"{ad:8s} çıkış ortalaması: {fn(girdi @ w).mean():+.3f}")

# ---------- 5. Ölü ReLU ----------
x = rng.uniform(0.0, 1.0, size=(1000, 2))           # girdiler [0,1] aralığında
wn, bn = np.array([0.5, -0.3]), -10.0               # sapma çok negatif
zn = x @ wn + bn
print("\nölü nöron: z>0 olan örnek sayısı:", int((zn > 0).sum()), "/ 1000")
print("ReLU türevi toplamı  :", d_relu(zn).sum(), " -> w ve b için gradyan 0")
print("Leaky ReLU türevi min:", d_leaky_relu(zn).min(), " -> gradyan sıfır olmaz")

# ---------- 6. ReLU ile eğri kurmak: sin(x) ----------
def parcali_dogrusal_relu(f, a, b, n):
    """[a,b] aralığında f'yi n parçalı doğru ile kurar:
       g(x) = f(a) + e0 (x-a) + sum_k (e_k - e_{k-1}) ReLU(x - x_k)"""
    xs = np.linspace(a, b, n + 1)
    ys = f(xs)
    egim = np.diff(ys) / np.diff(xs)                 # parça eğimleri
    c = ys[0]
    e = np.concatenate(([egim[0]], np.diff(egim)))   # ReLU katsayıları = eğim değişimleri
    def g(x):
        out = c + np.zeros_like(x)
        for k in range(n):
            out = out + e[k] * relu(x - xs[k])       # her ReLU bir köşe ekler
        return out
    return g, xs, e
xt = np.linspace(0, 2 * math.pi, 2001)
print("\nsin(x) için ReLU sayısı ve en büyük hata:")
for n in [2, 4, 8, 16, 32]:
    g, xs, e = parcali_dogrusal_relu(np.sin, 0, 2 * math.pi, n)
    print(f"  {n:2d} ReLU  max hata = {np.max(np.abs(g(xt) - np.sin(xt))):.4f}")
```

Beklenen çıktı (bu makinede çalıştırıldı, NumPy 2.5.5):

```
Analitik türev ile merkezi fark arasındaki en büyük mutlak fark:
  sigmoid     1.13e-11
  tanh        3.29e-11
  relu        3.79e-11
  leaky_relu  3.79e-11
  gelu        7.22e-11
  silu        9.81e-11

z        sigmoid'   tanh'     relu'  silu'    gelu'
 -10.0  0.000045  0.000000  0  -0.0004  -0.0000
  -5.0  0.006648  0.000182  0  -0.0265  -0.0000
  -1.0  0.196612  0.419974  0  +0.0723  -0.0833
   0.5  0.235004  0.786448  1  +0.7400  +0.8675
   1.0  0.196612  0.419974  1  +0.9277  +1.0833
   5.0  0.006648  0.000182  1  +1.0265  +1.0000
  10.0  0.000045  0.000000  1  +1.0004  +1.0000
sigmoid' en büyük değeri (z=0): 0.25
0,25'in 10. kuvveti: 9.5367431640625e-07

tanh(z) = 2 sigmoid(2z) - 1 : True
max |gelu - gelu_tanh|      : 4.73e-04
gelu en küçük değeri: -0.1700  (z = -0.752)
silu en küçük değeri: -0.2785  (z = -1.278)
sigmoid  çıkış ortalaması: +0.501
tanh     çıkış ortalaması: +0.001
relu     çıkış ortalaması: +0.548

ölü nöron: z>0 olan örnek sayısı: 0 / 1000
ReLU türevi toplamı  : 0.0  -> w ve b için gradyan 0
Leaky ReLU türevi min: 0.01  -> gradyan sıfır olmaz

sin(x) için ReLU sayısı ve en büyük hata:
   2 ReLU  max hata = 1.0000
   4 ReLU  max hata = 0.2105
   8 ReLU  max hata = 0.0704
  16 ReLU  max hata = 0.0188
  32 ReLU  max hata = 0.0048
```

Çıktıyı okuma:

- Altı fonksiyonun da analitik türevi, merkezi farktan en çok 10⁻¹⁰ mertebesinde ayrılıyor; türev formülleri doğru.
- *σ*′(±10) = 4,5×10⁻⁵, tanh ′(±10) ≈ 0: doygunluk.
- ReLU ailesi için büyük pozitif *z*'de türev tam 1 (ya da yaklaşık 1): gradyan geçer.
- Ölü nöron: 1000 örneğin hiçbirinde *z* > 0 yok; ReLU türevi toplamı 0.
- ReLU sayısı 2'den 32'ye çıkınca hata 1,0'dan 0,0048'e düşüyor.

### Sık yapılan hatalar

**Hata 1.** Belirti: sigmoid'i doğrudan `1/(1+np.exp(-z))` yazınca büyük negatif *z*'de uyarı (overflow). Neden: *e*⁻ᶻ taşar. Düzeltme: *z* ≥ 0 ve *z* < 0 için ayrı formül kullan (koddaki `sigmoid`).

**Hata 2.** Belirti: derin ağ, gizli katmanlarda sigmoid ile öğrenmiyor; ilk katmanların gradyanı ≈ 0. Neden: doygunluk ve 0,25 sınırı. Düzeltme: gizli katmanda ReLU ailesi; sigmoid yalnız ikili çıkışta.

**Hata 3.** Belirti: bir ReLU ağında nöronların büyük kısmı hep 0 veriyor. Neden: ölü ReLU (büyük öğrenme oranı, kötü ilklendirme). Düzeltme: öğrenme oranını düşür, Leaky ReLU dene, nöron başına "hiç etkinleşmeyen" oranı ölç (Ders 3.6).

**Hata 4.** Belirti: GELU'yu elle yazıp Φ yerine *ϕ* kullanmak, ya da türevde *zϕ*(*z*) terimini unutmak. Düzeltme: türevi her zaman sayısal türevle karşılaştır (kodun 1. bölümü).

**Hata 5.** Belirti: çıkış katmanına ReLU konmuş; negatif hedefler öğrenilemiyor. Neden: ReLU çıkışı ≥ 0. Düzeltme: regresyonda çıkışta aktivasyon kullanma (doğrusal çıkış); sınıflandırmada logit ver, kayıp içindeki softmax/sigmoid dönüşümü işini yapar (Konu 3).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Sekiz sigmoid katmanı arka arkaya. Ağırlık çarpanları yok sayılırsa, yalnızca aktivasyon türevlerinden gelen gradyan çarpanı en çok kaçtır?

a) 0,25×8 = 2: türevler toplanır

b) 0,25⁸ ≈ 1,5×10⁻⁵

c) 1: sigmoid türevi en çok 1'dir

d) 0,5⁸ ≈ 3,9×10⁻³

**Soru 2.** Bir ReLU nöronun bütün eğitim örnekleri için *z* < 0 olduğunu düşün. Ne olur?

a) Çıkış sıfırdır ama gradyan akar, nöron yavaşça düzelir

b) Çıkış negatif olur ve sonraki katmanı bozar

c) Gradyan patlar çünkü türev tanımsızdır

d) Türev sıfırdır; ağırlıklar güncellenmez, nöron ölür

**Soru 3.** *z* = 0 noktasında SiLU'nun türevi kaçtır? (SiLU′(*z*) = *σ*(*z*)(1 + *z*(1 − *σ*(*z*))))

a) 0,5: *σ*(0) = 0,5 ve parantez 1

b) 0: *z* = 0 olduğundan çarpım sıfırlanır

c) 1: pozitif tarafta türev hep 1'dir

d) 0,25: sigmoid türevinin en büyük değeri

**Soru 4.** Bir nöronda tanh(*z*) = 0,6 bulundu. tanh ′(*z*) nedir?

a) 0,36: tanh değerinin karesi

b) 0,40: 1 − 0,6 hesabı

c) 0,64: 1 − 0,6² hesabı

d) 0,60: türev, fonksiyon değerine eşittir

**Soru 5.** Tek girdili bir ağın tek gizli katmanında 5 ReLU nöronu var. Çıkış, gizli çıkışların ağırlıklı toplamı artı sabit. En çok kaç doğru parçası elde edilir?

a) 5: her nöron bir parça ekler

b) 6: 5 köşe, 6 parça verir

c) 10: her nöron iki taraf ekler

d) 4: ilk nöron parça sayılmaz

### Kendin yap

1. **Kaynağa bakmadan yaz.** Altı aktivasyonu ve türevlerini NumPy ile yaz. Sayısal türevle karşılaştır; her fonksiyon için en büyük fark 10⁻⁸'den küçük çıkmalı. Beklenen: *z* = 1'de sigmoid türevi 0,196612, tanh türevi 0,419974, GELU türevi 1,0833.
2. **Bozup ölç.** 10 katmanlı, genişliği 50, tüm katmanlarda sigmoid olan rastgele bir MLP kur (ilk ağırlıklar 𝒩(0, 0,1²)). Çıkıştan geriye doğru her katmanda ∏ *σ*′(*z*) çarpımını yazdır. Aynı ağı ReLU ile yap ve karşılaştır. Çarpımın katman başına nasıl azaldığını sayılarla yaz.
3. **Medium yazısı.** Başlık: "Altı aktivasyon, altı türev, bir ölü nöron: hangi eğri neden seçilir?". Üç şekil fikri: (a) altı aktivasyonun ve altı türevin üst üste çizildiği iki panel; (b) 1000 örneğin *z* dağılımı ile ölü ReLU nöronunun histogramı; (c) 2, 4, 8, 16 ReLU ile sin yaklaşımının tek şekilde yan yana çizimi ve hata değerleri.

## Konu 3: Kayıp fonksiyonları ve olabilirlik

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** 10 sınıflı bir sınıflandırıcının son doğrusal katmanına `(32, 128)` şekilli bir batch girerse çıktının şekli nedir?

**Soru 2.** *σ*′(*z*) formülü nedir ve en büyük değeri kaçtır?

**Soru 3.** Bir ReLU nöron neden "ölür"?

### Neden gerekli

Bir sinir ağı (neural network) sayılar üretir. Sayının "iyi" ya da "kötü" olduğunu söyleyen bir ölçü gerekir. Bu ölçüye **kayıp** (loss) denir. Eğitim, kaybı küçülten ağırlıkları (weight) bulma işidir.

Neden doğruluk (accuracy) kayıp olarak kullanılmaz? Doğruluk sayma işlemidir: ağırlığı biraz değiştirirsen tahmin ya aynı kalır ya da bir anda değişir. Türev ya 0'dır ya tanımsızdır. Gradyan (gradient) yoksa öğrenme yok. Kaybın türevlenebilir ve pürüzsüz olması gerekir.

Ama "pürüzsüz herhangi bir ölçü" yeterli değil. Doğru kayıp seçimi, problemin olasılık modelinden çıkar. Bu derste bir kural öğreneceksin: *modelin veriye verdiği olasılığı büyüt* (en büyük olabilirlik). Bu kuraldan üç tanıdık kayıp doğar: MSE, ikili çapraz entropi, çok sınıflı çapraz entropi. Aynı zamanda bu kayıpları bilgisayarda nasıl *doğru hesaplayacağını* da göreceksin: yanlış hesaplanan bir softmax, float32'de NaN üretir.

### Sezgi

#### Model bir sayı değil, bir dağılım söyler

Regresyonda ağ *f*(*x*) çıkarır. Gerçek *y* bu değerin tam üstünde değildir; gürültü vardır. Gürültüyü Gauss (normal) çan eğrisiyle modelleriz. Çan eğrisinin tepesi *f*(*x*)'tedir. Gözlenen *y* tepeye ne kadar yakınsa, modelin o veriye verdiği olasılık yoğunluğu o kadar yüksektir.

![Doğru etrafında Gauss gürültüsü: her x için y'nin dağılımı bir çan eğrisidir](gorsel/k3-sek-01.png)

*Şekil 1. Doğru *f*(*x*) = 2*x* + 1 etrafında Gauss gürültüsü. Yeşil çanlar iki örnek *x* için *p*(*y* | *x*)'i gösterir. Noktalar örnek veridir.*

#### Sınıflandırmada: doğru sınıfa verilen olasılık

Sınıflandırmada ağ olasılık söyler. Kayıp, *doğru sınıfa verilen olasılığın* −ln'idir. Olasılık 1'e yakınsa kayıp 0'a yakındır. Olasılık 0'a yakınsa kayıp sonsuza gider. Şekil 2, −ln *p*'nin bu davranışını gösterir.

![İkili çapraz entropi: doğru sınıfa verilen olasılık azalınca kayıp sınırsız artar](gorsel/k3-sek-02.png)

*Şekil 2. İkili çapraz entropi. Mavi: gerçek etiket 1 iken kayıp. Turuncu: gerçek etiket 0 iken kayıp. Değerler formülden hesaplandı.*

#### Softmax: skorları olasılığa çevirmek

Ağın son katmanı ham skorlar üretir (logitler). Softmax bunları önce *e*ᶻ ile pozitif yapar, sonra toplamla bölerek toplamı 1 olan olasılıklara çevirir (Şekil 3).

![Softmax adımları: logitler, üstel değerler, toplama bölme sonucu olasılıklar](gorsel/k3-sek-03.png)

*Şekil 3. Logitler *z* = (2,0; 1,0; 0,1) için softmax. Çubuk yükseklikleri hesaplanan değerlerdir.*

### Matematik: adım adım

#### 1. Kayıp nedir

Eğitim kümesi {(*x*ₙ, *y*ₙ)}ₙ₌₁ᴺ. Model *f*(*x*; *θ*); *θ* bütün ağırlıkları ve sapmaları (bias) taşır. **Örnek kaybı** ℓ(*f*(*x*ₙ; *θ*), *y*ₙ) tek örneğin ne kadar yanlış olduğunu söyleyen bir sayıdır. **Kayıp** bunların ortalamasıdır:

![Formül: L(\theta)=\frac1N\sum_{n=1}^{N}\ell\bigl(f(x_n;\theta),y_n\bigr)](gorsel/k3-form-01.png)

Öğrenme `min_θ L(θ)` problemidir. Kayıp (eğitimde optimize edilen, türevlenebilir ölçü) ile *metrik* (doğruluk, F1 gibi, sonucu raporlamak için kullanılan ölçü) aynı şey değildir. Kayıp optimize edilir; metrik raporlanır.

#### 2. Olabilirlik fikri

Modelin her *x* için *y* üzerinde bir olasılık dağılımı *p*(*y* | *x*; *θ*) verdiğini varsay. Örnekler bağımsız olsun. Veri kümesinin olabilirliği (likelihood), her örneğin olasılığının çarpımıdır (Konu 1, Soru 3'ün genellemesi):

![Formül: \mathcal{L}(\theta)=\prod_{n=1}^{N}p(y_n\mid x_n;\theta)](gorsel/k3-form-02.png)

**En büyük olabilirlik** (maximum likelihood) ilkesi: ℒ'yi en büyük yapan *θ*'yı seç. Üç düzeltme yaparız:

![Türetme kartı: 2. Olabilirlik fikri](gorsel/k3-tur-01.png)

*Türetme kartı: Olabilirlik fikri (adımlar numaralı, sonuç kutusu en altta).*

#### 3. MSE: Gauss varsayımından

Model: *y*ₙ = *f*(*x*ₙ; *θ*) + *ε*ₙ; gürültü *ε*ₙ ∼ 𝒩(0, *σ*²), bağımsız, *σ*² sabit. Bu bölümde *σ* gürültünün standart sapmasıdır; sigmoid fonksiyonu değildir. Normal dağılımın yoğunluğu:

![Formül: p(y_n\mid x_n;\theta)=\frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\Bigl(-\frac{(y_n-f_n)^2}{2\sigma^2}\Bigr),\qquad f_n:=f(x_n;\theta)](gorsel/k3-form-03.png)

![Türetme kartı: 3. MSE: Gauss varsayımından](gorsel/k3-tur-02.png)

*Türetme kartı: MSE: Gauss varsayımından (adımlar numaralı).*

***σ*²'nin kendisi.** *σ*² de bilinmiyorsa *S* = Σₙ *r*ₙ² (*r*ₙ = *y*ₙ − *f*ₙ) olsun. NLL'yi *v* = *σ*²'ye göre türevle: (*d*/*dv*)[(*N*/2) ln *v* + *S*/2*v*] = *N*/2*v* − *S*/2*v*². Sıfıra eşitle: *Nv* = *S* ⇒ *v* = *S*/*N*.

> **Sonuç.**
>
> ![Formül: L_{\text{MSE}}=\frac1N\sum_{n=1}^{N}(y_n-f_n)^2,\qquad \hat\sigma^2_{ML}=L_{\text{MSE}}(\hat\theta)](gorsel/k3-form-04.png)
>
> MSE, "sabit varyanslı Gauss gürültüsü" varsayımının olabilirlik kaybıdır. En küçük MSE, tahmin edilen gürültü varyansıdır. Kare, büyük hataları çok cezalandırır; aykırı değerlere (outlier) duyarlıdır.

#### 4. İkili çapraz entropi: Bernoulli'den

İkili sınıflandırma: *y* ∈ {0, 1}. Model *p* = *P*(*y* = 1 | *x*) verir. Ağ *p*'yi doğrudan değil, bir **logit** *z* ∈ ℝ olarak üretir ve *p* = *σ*(*z*) alınır. (Logit: istatistikte logit(*p*) = ln(*p*/(1 − *p*)); bu, sigmoid'in tersidir: *p* = 1/(1 + *e*⁻ᶻ) ⇒ 1/*p* − 1 = *e*⁻ᶻ ⇒ *z* = ln(*p*/(1 − *p*)). Derin öğrenmede "logit" kısaca son sigmoid/softmax'tan önceki ham skora denir.)

Bernoulli dağılımı: *P*(*y* | *x*) = *p*ʸ(1 − *p*)¹⁻ʸ. Denetle: *y* = 1 için *p*; *y* = 0 için 1 − *p*.

![Türetme kartı: 4. İkili çapraz entropi: Bernoulli'den](gorsel/k3-tur-03.png)

*Türetme kartı: İkili çapraz entropi: Bernoulli'den (adımlar numaralı).*

**Logit cinsinden kararlı biçim.** softplus(*a*) = ln(1 + *e*ᵃ) tanımla.

![Türetme kartı: 4. İkili çapraz entropi: Bernoulli'den](gorsel/k3-tur-04.png)

*Türetme kartı: İkili çapraz entropi: Bernoulli'den (adımlar numaralı, sonuç kutusu en altta).*

#### 5. Softmax ve özellikleri

*C* sınıf. Ağ `z = (z_1, …, z_C)` logitlerini üretir. **Softmax**:

![Formül: p_k=\operatorname{softmax}(z)_k=\frac{e^{z_k}}{\sum_{j=1}^{C}e^{z_j}}](gorsel/k3-form-05.png)

![Türetme kartı: 5. Softmax ve özellikleri](gorsel/k3-tur-05.png)

*Türetme kartı: Softmax ve özellikleri (adımlar numaralı).*

Özellik 3 şunu söyler: *C* logitten yalnız *C* − 1 tanesi bağımsızdır; hepsine eklenen bir sabit modeli değiştirmez.

#### 6. Çok sınıflı çapraz entropi: kategorik dağılımdan

Etiket tek-sıcak (one-hot) vektör *y*: doğru sınıf *c* için `y_c = 1`, diğerleri 0. Kategorik dağılım: `P(y | x) = ∏_(k=1)^C p_k^(y_k)`. Tek-sıcak olduğundan çarpımdaki tek sıfırdan farklı kuvvet `p_c^1`'dir; yani `P(y | x) = p_c`.

![Türetme kartı: 6. Çok sınıflı çapraz entropi: kategorik dağılımdan](gorsel/k3-tur-06.png)

*Türetme kartı: Çok sınıflı çapraz entropi: kategorik dağılımdan (adımlar numaralı, sonuç kutusu en altta).*

İlk adım için bir not: bütün logitler eşitse (*z* = 0) *p*ₖ = 1/*C*, kayıp ln *C* olur. 10 sınıflı bir problemde rastgele başlayan ağın çıkış logitleri küçükse (*z* ≈ 0) kaybı ln 10 ≈ 2,303 civarında olmalıdır. Bu, Ders 3.4 ve 3.6'da bir sağlama testi olacak.

#### 7. Entropi, çapraz entropi, KL ve aralarındaki ilişki

*P* ve *Q*, *C* sınıf üzerinde iki olasılık dağılımı olsun (*P* gerçek, *Q* model). Tanımlar (doğal logaritma; birim nat):

![Formül: H(P)=-\sum_kP_k\ln P_k,\qquad H(P,Q)=-\sum_kP_k\ln Q_k,\qquad \mathrm{KL}(P\Vert Q)=\sum_kP_k\ln\frac{P_k}{Q_k}](gorsel/k3-form-06.png)

(*P*ₖ = 0 terimleri için 0 ln 0 = 0 kabul edilir.) İlişki: KL = Σₖ *P*ₖ ln *P*ₖ − Σₖ *P*ₖ ln *Q*ₖ = −*H*(*P*) + *H*(*P*, *Q*):

![Formül: H(P,Q)=H(P)+\mathrm{KL}(P\Vert Q)](gorsel/k3-form-07.png)

**KL negatif olamaz (Gibbs eşitsizliği).** ln *u* ≤ *u* − 1 (eşitlik yalnız *u* = 1 için). *u* = *Q*ₖ/*P*ₖ al (*P*ₖ > 0 olan *k* için):

![Türetme kartı: 7. Entropi, çapraz entropi, KL ve aralarındaki ilişki](gorsel/k3-tur-07.png)

*Türetme kartı: Entropi, çapraz entropi, KL ve aralarındaki ilişki (adımlar numaralı).*

**Bağ.** Veri dağılımı *P* modelden bağımsızdır; *H*(*P*) *θ*'ya bağlı değildir. `H(P, Q_θ) = H(P) + KL(P‖Q_θ)` olduğundan çapraz entropiyi küçültmek, KL'yi küçültmekle aynıdır. Etiketler tek-sıcak ise *H*(*P*) = 0 (tek sınıf olasılığı 1; 1 ln 1 = 0), dolayısıyla `H(P, Q) = −ln Q_c`, yani bölüm 6'daki NLL'dir. Batch ortalamasında *P*, eğitim verisinin deneysel (empirical) dağılımıdır. Böylece dört hedef aynı *θ*'yı verir:

> **Sonuç.** En büyük olabilirlik ⇔ NLL'yi küçültmek ⇔ çapraz entropiyi küçültmek ⇔ `KL(P_(veri)‖Q_θ)`'yı küçültmek.

KL simetrik değildir: KL(*P*‖*Q*) ≠ KL(*Q*‖*P*) (sayı örneği: 0,0851 ve 0,0920).

![İki dağılımın çubuk grafiği ve entropi, çapraz entropi, KL değerleri](gorsel/k3-sek-04.png)

*Şekil 4. *P* = (0,7; 0,2; 0,1) ve *Q* = (0,5; 0,3; 0,2). Çapraz entropi = entropi + KL.*

#### 8. Sayısal kararlılık: log-sum-exp

Bilgisayarda float32'nin en büyük sayısı yaklaşık 3,4×10³⁸'dir. *e*ᶻ bu sınırı *z* ≈ 88,7'de aşar ve `inf` olur; float64 için sınır *z* ≈ 709,8. float32'de orta büyüklükte bir logit (örneğin 100) bile naif softmax'ı bozar: inf/inf = nan.

**Log-sum-exp hilesi.** *m* = maxⱼ *z*ⱼ olsun.

![Türetme kartı: 8. Sayısal kararlılık: log-sum-exp](gorsel/k3-tur-08.png)

*Türetme kartı: Sayısal kararlılık: log-sum-exp (adımlar numaralı).*

**Neden ln(softmax(*z*)) ayrı hesaplanmaz?** İki sebep.

- *Alt taşma.* Softmax'ın küçük çıkışı gerçekte temsil edilemeyecek kadar küçük olabilir. Logitler (0, 120) ise sınıf 0 için gerçek olasılık *e*⁻¹²⁰ ≈ 7,7×10⁻⁵³'tür. float32'nin en küçük pozitif sayısı yaklaşık 1,4×10⁻⁴⁵ olduğundan bu değer 0 olarak saklanır; ln 0 = −∞. Oysa gerçek log-olasılık −120'dir, sonlu bir sayıdır. Kodda logitler (0, 200, 100) için *e*⁻¹⁰⁰ ≈ 3,7×10⁻⁴⁴ denormal sayı olarak saklanır ve log −99,98 çıkar (gerçek −100): duyarlılık kaybı.
- *Gereksiz iş.* ln *p*ₖ = *z*ₖ − LSE(*z*) tek adımdır. Önce üstel alıp bölmek, sonra log almak iki yuvarlama hatası ve olası alt taşma ekler.

> **Sonuç.**
>
> ![Formül: \ln p_k=z_k-m-\ln\sum_je^{z_j-m},\qquad \ell=-\ln p_c](gorsel/k3-form-08.png)
>
> Çapraz entropi daima log-softmax üzerinden, ham logitlerle hesaplanır. PyTorch'ta `F.cross_entropy` ve `nn.CrossEntropyLoss` ham logit ister; içinde log-softmax uygular.

![Naif ve kararlı log-softmax hesabının akış karşılaştırması](gorsel/k3-sek-05.png)

*Şekil 5. Naif hesap iki yerde bozulur (taşma ve alt taşma). Kararlı hesap en büyük logiti çıkarır.*

### Elle örnek

#### Üç sınıflı çapraz entropi

Logitler *z* = (2,0; 1,0; 0,1), doğru sınıf *c* = 0.

![Türetme kartı: Üç sınıflı çapraz entropi](gorsel/k3-tur-09.png)

*Türetme kartı: Üç sınıflı çapraz entropi (adımlar numaralı).*

#### İkili çapraz entropi

*z* = 2: *σ*(2) = 0,880797. *y* = 1 ise ℓ = −ln 0,880797 = 0,126928. *y* = 0 ise ℓ = −ln(1 − 0,880797) = −ln 0,119203 = 2,126928. Kararlı formülle: max(2, 0) − *y*·2 + ln(1 + *e*⁻²); ln(1 + 0,135335) = 0,126928. *y* = 1: 2 − 2 + 0,126928 = 0,126928. *y* = 0: 2 − 0 + 0,126928 = 2,126928. Aynı.

#### MSE

Tahminler (2,5; 0), hedefler (3; 1). Hatalar (−0,5; −1). Kareler (0,25; 1). Ortalama 0,625.

#### Entropi, çapraz entropi, KL

*P* = (0,7; 0,2; 0,1), *Q* = (0,5; 0,3; 0,2). *H*(*P*) = 0,7·0,356675 + 0,2·1,609438 + 0,1·2,302585 = 0,249672 + 0,321888 + 0,230259 = 0,801819. *H*(*P*, *Q*) = 0,7·0,693147 + 0,2·1,203973 + 0,1·1,609438 = 0,485203 + 0,240795 + 0,160944 = 0,886942. KL = 0,886942 − 0,801819 = 0,085123.

### Kod: sıfırdan

Betik, kararlı `logsumexp`, `log_softmax`, çapraz entropi ve ikili çapraz entropiyi yazar; MSE'nin Gauss olabilirliğinin en küçüğüyle aynı eğimi verdiğini gösterir; naif ve kararlı hesabı float32'de karşılaştırır.

```
import numpy as np

# ---------- Kararlı yapı taşları ----------
def logsumexp(z, eksen=-1):
    m = np.max(z, axis=eksen, keepdims=True)          # en büyük logit
    return (m + np.log(np.sum(np.exp(z - m), axis=eksen, keepdims=True))).squeeze(eksen)

def log_softmax(z):
    # log p_i = z_i - LSE(z); softmax'ı ayrıca hesaplamadan
    return z - logsumexp(z)[..., None]

def softmax(z):
    return np.exp(log_softmax(z))

def capraz_entropi(z, y):
    # z: (N,C) logit, y: (N,) tamsayı etiket; ortalama negatif log-olabilirlik
    lp = log_softmax(z)
    return -np.mean(lp[np.arange(len(y)), y])

def ikili_capraz_entropi_logit(z, y):
    # BCE = softplus(z) - y z = max(z,0) - y z + log(1+e^{-|z|}), taşma yok
    return np.mean(np.maximum(z, 0) - y * z + np.log1p(np.exp(-np.abs(z))))

def mse(tahmin, y):
    return np.mean((tahmin - y) ** 2)

# ---------- 1. Elle örnek: 3 sınıf ----------
z = np.array([[2.0, 1.0, 0.1]])
p = softmax(z)
print("softmax([2,1,0.1])   :", np.round(p[0], 4), " toplam =", round(float(p.sum()), 6))
print("sınıf 0 için kayıp   :", round(float(capraz_entropi(z, np.array([0]))), 4), " (= -ln 0.6590)")
print("sınıf 2 için kayıp   :", round(float(capraz_entropi(z, np.array([2]))), 4))
print("kaydırma (+100) sonrası aynı mı:", np.allclose(softmax(z + 100.0), p))

# ---------- 2. İkili çapraz entropi: tanım ile kararlı biçim ----------
zb = np.array([-3.0, -0.5, 0.0, 2.0])
yb = np.array([0.0, 1.0, 1.0, 1.0])
s = 1.0 / (1.0 + np.exp(-zb))
tanim = -np.mean(yb * np.log(s) + (1 - yb) * np.log(1 - s))
print("\nBCE tanımdan:", round(float(tanim), 6), " kararlı biçim:", round(float(ikili_capraz_entropi_logit(zb, yb)), 6))
print("tek örnek z=0, y=1 :", round(float(ikili_capraz_entropi_logit(np.array([0.0]), np.array([1.0]))), 4), "(= ln 2)")

# ---------- 3. MSE = Gauss varsayımı altında en büyük olabilirlik ----------
rng = np.random.default_rng(0)
x = rng.uniform(-1, 1, 50)
y = 2.0 * x + 1.0 + rng.normal(0, 0.3, 50)         # gerçek eğim 2, sapma 1, gürültü 0.3
egimler = np.linspace(0.0, 4.0, 401)               # b=1 sabit; yalnız eğimi tara
sigma = 0.3
def nll_gauss(w):                                  # negatif log-olabilirlik
    r = y - (w * x + 1.0)
    return np.sum(0.5 * np.log(2 * np.pi * sigma ** 2) + r ** 2 / (2 * sigma ** 2))
nll = np.array([nll_gauss(w) for w in egimler])
mse_ = np.array([mse(w * x + 1.0, y) for w in egimler])
print("\nNLL en küçük eğim:", egimler[nll.argmin()], " MSE en küçük eğim:", egimler[mse_.argmin()])
r = y - (egimler[nll.argmin()] * x + 1.0)
print("sigma^2 için ML tahmini (= MSE):", round(float(np.mean(r ** 2)), 4))

# ---------- 4. Entropi, çapraz entropi, KL ----------
P = np.array([0.7, 0.2, 0.1])
Q = np.array([0.5, 0.3, 0.2])
H = -np.sum(P * np.log(P))
CE = -np.sum(P * np.log(Q))
KL = np.sum(P * np.log(P / Q))
print("\nH(P)=%.4f  H(P,Q)=%.4f  KL(P||Q)=%.4f  H+KL=%.4f" % (H, CE, KL, H + KL))
print("KL(Q||P)=%.4f  (KL simetrik değil)" % np.sum(Q * np.log(Q / P)))
onehot = np.array([1.0, 0.0, 0.0])
ce_oh = -np.sum(onehot[onehot > 0] * np.log(Q[onehot > 0]))
print("one-hot P için H=0, CE = -ln q_doğru = %.4f" % ce_oh)

# ---------- 5. Sayısal kararlılık (float32) ----------
zf = np.array([0.0, 200.0, 100.0], dtype=np.float32)   # sınıf 0'ın logiti çok küçük
with np.errstate(all="ignore"):
    naif_softmax = np.exp(zf) / np.sum(np.exp(zf))     # exp(200) float32'de sonsuz
    print("\nnaif softmax float32 :", naif_softmax)
    p_dar = np.exp(zf - zf.max())
    p_dar = p_dar / p_dar.sum()                        # kaydırılmış ama sonra log alınıyor
    print("kaydırılmış softmax  :", p_dar, "-> log:", np.log(p_dar))
print("log_softmax (LSE)    :", log_softmax(zf).astype(np.float32))
print("sınıf 0 için kayıp   :", float(-log_softmax(zf)[0]))
zb2 = np.array([[1000.0, 0.0]])
print("z=[1000,0] kayıp (sınıf 1):", float(capraz_entropi(zb2, np.array([1]))))
with np.errstate(over="ignore"):
    print("float32 exp(88)=%.3e  exp(89)=%s" % (np.exp(np.float32(88)), np.exp(np.float32(89))))
```

Beklenen çıktı (bu makinede çalıştırıldı, NumPy 2.5.5):

```
softmax([2,1,0.1])   : [0.659  0.2424 0.0986]  toplam = 1.0
sınıf 0 için kayıp   : 0.417  (= -ln 0.6590)
sınıf 2 için kayıp   : 2.317
kaydırma (+100) sonrası aynı mı: True

BCE tanımdan: 0.460685  kararlı biçim: 0.460685
tek örnek z=0, y=1 : 0.6931 (= ln 2)

NLL en küçük eğim: 2.08  MSE en küçük eğim: 2.08
sigma^2 için ML tahmini (= MSE): 0.0894

H(P)=0.8018  H(P,Q)=0.8869  KL(P||Q)=0.0851  H+KL=0.8869
KL(Q||P)=0.0920  (KL simetrik değil)
one-hot P için H=0, CE = -ln q_doğru = 0.6931

naif softmax float32 : [ 0. nan nan]
kaydırılmış softmax  : [0.0e+00 1.0e+00 3.8e-44] -> log: [     -inf   0.      -99.98309]
log_softmax (LSE)    : [-200.    0. -100.]
sınıf 0 için kayıp   : 200.0
z=[1000,0] kayıp (sınıf 1): 1000.0
float32 exp(88)=1.652e+38  exp(89)=inf
```

Çıktıyı okuma:

- İlk blok elle örneği doğrular: *p* = (0,659; 0,2424; 0,0986), kayıp 0,417 ve 2,317.
- NLL'nin ve MSE'nin en küçüğü aynı eğimde (2,08). *σ*² için ML tahmini MSE'ye eşit (0,0894; gerçek 0,09).
- *H* + KL = *H*(*P*, *Q*): 0,8018 + 0,0851 = 0,8869.
- Naif softmax float32'de `[0, nan, nan]`; kaydırılmış softmax'ın log'u `-inf` ve duyarlılığı bozuk (`-99.98`). LSE yolu tam sayıları verir: `[-200, 0, -100]`.
- Logitler [1000, 0] iken bile kayıp 1000 çıkar; taşma yok.

### Sık yapılan hatalar

**Hata 1.** Belirti: kayıp beklenenden yavaş düşüyor, olasılıklar "yumuşak". Neden: modelin son katmanında softmax uygulanmış ve ardından `CrossEntropyLoss` (içinde yine log-softmax var) çağrılmış; softmax iki kez uygulandı. Düzeltme: modelden ham logit çıkar; softmax'ı yalnız çıkarımda olasılık göstermek için uygula.

**Hata 2.** Belirti: kayıp `nan` ya da `inf`. Neden: `np.log(softmax(z))` ya da `np.log(sigmoid(z))` elle yazılmış; olasılık 0 oldu. Düzeltme: log-softmax ve `BCEWithLogitsLoss`; olasılıkla uğraşmak gerekiyorsa `log(p + 1e-12)` gibi yama yerine LSE kullan.

**Hata 3.** Belirti: ikili çıkışta `BCELoss` kullanıldı ve sigmoid taşıyor / kayıp kararsız. Düzeltme: `BCEWithLogitsLoss` (logit alır, bölüm 4'teki kararlı formülü kullanır).

**Hata 4.** Belirti: etiketlerin dtype'ı ya da şekli yanlış (ör. one-hot ile tamsayı sınıf karışıklığı). Düzeltme: `F.cross_entropy` için etiketler `(N,)` şeklinde sınıf numarasıdır (`int64`); logit `(N,C)`. PyTorch 2.15 (CPU) ile denendi: `int32` etiket hata verir (Long gerekir); `(N,C)` şekilli ondalıklı etiket olasılık hedefi sayılır. `F.cross_entropy` ile elle örnekteki kayıplar (0,4170 ve 2,3170) ve `BCEWithLogitsLoss` ile ikili kayıplar (0,1269; 2,1269) aynı çıktı.

**Hata 5.** Belirti: farklı batch boyutlarında aynı öğrenme oranı farklı davranıyor. Neden: kayıp toplamla (sum) ya da ortalamayla (mean) alınmış olabilir; toplam batch boyutuyla ölçeklenir. Düzeltme: hangisini kullandığını bil; varsayılan genelde ortalamadır.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Dört sınıflı bir problemde ağın bütün logitleri 0. Doğru sınıf için çapraz entropi kaybı nedir?

a) 0: logitler eşit olduğundan hata yoktur

b) 4: kayıp sınıf sayısına eşittir

c) ln 4 ≈ 1,386: her sınıfa 1/4 olasılık

d) 0,25: doğru sınıfın olasılığı

**Soru 2.** Softmax([3, 1]) ile aynı olasılıkları hangi logit vektörü verir?

a) [103, 101]: her ikisine +100

b) [6, 2]: her ikisi iki katı

c) [1, 3]: sıra değişmiş

d) [−3, − 1]: işaret değişmiş

**Soru 3.** İkili sınıflandırmada *z* = −2 ve gerçek etiket *y* = 1. İkili çapraz entropi kaybı kaçtır?

a) 0,127: −ln *σ*(2)

b) 0,119: *σ*(−2)

c) −2: logitin kendisi

d) 2,127: −ln *σ*(−2)

**Soru 4.** Veri dağılımı *P* sabit. Model `Q_θ` için `H(P, Q_θ)`'yı küçültmek neye eşdeğerdir?

a) *H*(*P*)'yi küçültmek: veri entropisi azalır

b) `KL(P‖Q_θ)`'yı küçültmek

c) `KL(Q_θ‖P)`'yı küçültmek

d) `H(Q_θ)`'yı en büyütmek

**Soru 5.** float32 ile logitler [0, 120]. Sınıf 0 için log-olasılığı `np.log(softmax(z))` ile hesaplarsak ne çıkar? Doğru değer nedir?

a) −120: naif hesap da doğru çıkar

b) 0: sınıf 0'ın olasılığı 1'dir

c) −∞; doğru değer −120

d) nan çıkar; doğru değer 0'dır

### Kendin yap

1. **Kaynağa bakmadan yaz.** `logsumexp`, `log_softmax` ve `capraz_entropi(z, y)` fonksiyonlarını NumPy ile yaz. Beklenen: *z* = (2, 1, 0,1), *c* = 0 için 0,4170; *c* = 2 için 2,3170. *z* ye +1000 ekleyince sonuç değişmemeli.
2. **Bozup ölç.** Naif `-np.log(np.exp(z)/np.exp(z).sum())` ile kararlı sürümü float32'de logit ölçeğini büyüterek karşılaştır: *z* = (0, *s*) için *s* = 10, 30, 60, 90, 120 deneyip naifin hangi *s*'de bozulduğunu (nan ya da inf) tabloya yaz.
3. **Medium yazısı.** Başlık: "Neden çapraz entropi? Kayıp fonksiyonlarını olasılıktan türetmek". Üç şekil fikri: (a) Şekil 1'in genişletilmesi: aynı veriyle *σ* küçük ve büyük iken çanlar; (b) −ln *p* eğrisi ve üzerinde modelin kendinden emin yanlış tahminini gösteren nokta; (c) float32'de naif ve kararlı log-softmax'ın logit ölçeğine göre hata grafiği.

## Konu 4: Türev, zincir kuralı ve hesap grafı

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1.** MSE kaybı hangi olasılık varsayımından çıkar?

**Soru 2.** Softmax'ın girdisine her logite aynı *c* eklersek çıktı ne olur? Neden işe yarar?

**Soru 3.** Konu 2'de *σ*′(*z*) = *σ*(*z*)(1 − *σ*(*z*)) sonucunu hangi kuralla türettin?

### Neden gerekli

Konu 3'te bir kayıp *L*(*θ*) tanımladık. Eğitim için *L*'nin her parametreye göre türevi lazım: ∂*L*/∂*θ*ᵢ. Parametre sayısı milyonlarca olabilir. Bu türevleri nasıl bulursun?

- **Elle türet ve kodla.** Küçük ağda olur. 100 katmanlı ağda hata kaçınılmaz; her mimari değişikliğinde yeniden yazman gerekir.
- **Sayısal türev.** *θ*ᵢ'yi biraz oynat, kaybın değişimine bak. İleri farkla *n* + 1, merkezi farkla 2*n* ileri geçiş ister (*n*: parametre sayısı). *n* = 10⁶ ise bir adım için bir ya da iki milyon ileri geçiş; çok yavaş.
- **Otomatik türev.** Ağın hesabını bir graf olarak kaydet, zincir kuralını makineye uygulat. Bir geri geçiş, bütün *n* türevi, tek bir ileri geçişin birkaç katı maliyetle verir.

Bu ders otomatik türevin kuramını kurar: türev, zincir kuralı, hesap grafı, ileri ve geri mod. Sayısal türevi de öğreniriz, çünkü onu eğitimde kullanmayız ama *doğrulamada* her zaman kullanırız. Ders 3.2'de bu kuramı sıfırdan kodlayacağız.

### Sezgi

#### Türev: yerel eğim

Bir eğrinin bir noktasına çok yakından bakınca eğri neredeyse düz görünür. Bu düz çizginin eğimi türevdir. Kesen doğrunun eğimi, iki nokta birbirine yaklaştıkça teğetin eğimine yaklaşır.

![Kesen doğruların eğimi h sıfıra giderken teğetin eğimine yaklaşır](gorsel/k4-sek-01.png)

*Şekil 1. *f*(*x*) = *x*² için kesenler ve teğet. Noktalar formülden hesaplandı: (1 + *h*)². Kesen eğimi 2 + *h*.*

#### Gradyan: çok değişkenli eğim

İki girdili *f*(*x*, *y*) bir yüzeydir. Her noktada "en dik yukarı" bir yön vardır. Bu yönü gösteren vektöre gradyan (gradient) denir. Seviye eğrilerine (aynı *f* değerli noktalar) diktir.

![Seviye eğrileri ve gradyan okları; gradyan eğrilere diktir ve en dik artış yönünü gösterir](gorsel/k4-sek-02.png)

*Şekil 2. *f* = *x*² + 3*y*²: seviye eğrileri (elipsler) ve üç noktada gradyan oku. Eksenler aynı ölçekte çizildi; okların eğrilere dikliği görsel olarak doğrudur.*

#### Hesap grafı: ifadeyi parçalara bölmek

*L* = (*wx* + *b* − *y*)² ifadesi tek hamlede hesaplanmaz; küçük adımlara bölünür: çarp, topla, çıkar, kare al. Her adımın sonucu bir *düğümdür*. Her düğüm yalnız basit bir işlemin sonucudur ve basit işlemin türevini biliriz. Zincir kuralı, bu basit türevleri çarparak bütünün türevini verir.

![L = (wx + b − y)² hesap grafı: her düğümün değeri ve gradyanı](gorsel/k4-sek-03.png)

*Şekil 3. *L* = (*wx* + *b* − *y*)² grafı; *x* = 2, *y* = 5, *w* = 3, *b* = 1. Her kutuda düğümün değeri (ileri geçiş) ve *L*'nin ona göre türevi (geri geçiş). Değerler Elle örnek bölümünde adım adım hesaplanıyor.*

### Matematik: adım adım

#### 1. Türev tanımı

*f*: ℝ → ℝ için *x* noktasındaki türev, limit varsa:

![Formül: f'(x)=\lim_{h\to0}\frac{f(x+h)-f(x)}{h}](gorsel/k4-form-01.png)

Burada *h* küçük bir artımdır. Pay, *f*'nin değişimidir; payda, girdinin değişimidir. Oran, ortalama eğimdir (kesenin eğimi). Limit, anlık eğimdir.

**Örnek: *f*(*x*) = *x*².** ((*x* + *h*)² − *x*²)/*h* = (*x*² + 2*xh* + *h*² − *x*²)/*h* = (2*xh* + *h*²)/*h* = 2*x* + *h*. *h* → 0 için 2*x*. Yani *f*′(*x*) = 2*x*. Şekil 1'de *x* = 1: kesen eğimi 2 + *h*; *h* = 1,5 için 3,5; *h* = 0,75 için 2,75; limit 2.

**Yerel doğrusal yaklaşım.** Türev var ise küçük *h* için *f*(*x* + *h*) ≈ *f*(*x*) + *f*′(*x*) *h*. Daha kesin yazılışı: *f*(*x* + *h*) = *f*(*x*) + *f*′(*x*)*h* + *o*(*h*); burada *o*(*h*), *h*'ya bölününce 0'a giden bir artık anlamına gelir. Bu ders boyunca "türev = en iyi doğrusal yaklaşım" bilgisini kullanacağız.

Temel kurallar: (*f* + *g*)′ = *f*′ + *g*′; (*fg*)′ = *f*′*g* + *fg*′; (*cf*)′ = *cf*′. Üs ve sık fonksiyonlar: (*x*ⁿ)′ = *nx*ⁿ⁻¹, (*e*ˣ)′ = *e*ˣ, (ln *x*)′ = 1/*x*, (tanh *x*)′ = 1 − tanh² *x* (Konu 2).

#### 2. Kısmi türev ve gradyan

*f*: ℝⁿ → ℝ olsun, *x* = (*x*₁, …, *x*ₙ). **Kısmi türev** (partial derivative) ∂*f*/∂*x*ᵢ, diğer bütün girdileri sabit tutup yalnız *x*ᵢ'yi oynatmaktır:

![Formül: \frac{\partial f}{\partial x_i}=\lim_{h\to0}\frac{f(x_1,\dots,x_i+h,\dots,x_n)-f(x_1,\dots,x_n)}{h}](gorsel/k4-form-02.png)

*f*(*x*, *y*) = *x*² + 3*y*² için ∂*f*/∂*x* = 2*x* (*y* sabit sayı gibi), ∂*f*/∂*y* = 6*y*. **Gradyan**, bütün kısmi türevlerin vektörüdür:

![Formül: \nabla f(x)=\Bigl(\frac{\partial f}{\partial x_1},\dots,\frac{\partial f}{\partial x_n}\Bigr)\in\mathbb{R}^n](gorsel/k4-form-03.png)

Örnekte ∇*f*(1, 1) = (2, 6).

**Yerel doğrusal yaklaşım (çok değişkenli).** *f* türevlenebilir ise *f*(*x* + *h*) = *f*(*x*) + ∇*f*(*x*)ᵀ*h* + *o*(‖*h*‖), *h* ∈ ℝⁿ. Türevlenebilirlik budur: yerel olarak doğrusal bir fonksiyon bütün yönlerde yaklaşıklık sağlar. (Kısmi türevlerin varlığı tek başına buna yetmez; sinir ağlarındaki fonksiyonlar parçalı düzgün olduğundan pratikte bu sorun çıkmaz.)

#### 3. Gradyan, en dik artış yönüdür

*u* birim vektör olsun (‖*u*‖ = 1); bu bir yön. *x*'ten *u* yönünde küçük bir adım *t* at: *h* = *tu*.

![Türetme kartı: 3. Gradyan, en dik artış yönüdür](gorsel/k4-tur-01.png)

*Türetme kartı: Gradyan, en dik artış yönüdür (adımlar numaralı, sonuç kutusu en altta).*

#### 4. Zincir kuralı

**Tek değişkenli.** *y* = *f*(*g*(*x*)). Amaç *dy*/*dx*.

![Türetme kartı: 4. Zincir kuralı](gorsel/k4-tur-02.png)

*Türetme kartı: Zincir kuralı (adımlar numaralı).*

Leibniz yazımı: *dy*/*dx* = *dy*/*du*·*du*/*dx*. Örnek: *y* = (3*x* + 1)²; *u* = 3*x* + 1, *y* = *u*²: 2*u*·3 = 6(3*x* + 1).

**Çok değişkenli.** *z* = *f*(*u*₁, …, *u*ₖ) ve her *u*ᵢ bir *x*'in fonksiyonu olsun.

![Türetme kartı: 4. Zincir kuralı](gorsel/k4-tur-03.png)

*Türetme kartı: Zincir kuralı (adımlar numaralı).*

![Formül: \frac{dz}{dx}=\sum_{i=1}^{k}\frac{\partial f}{\partial u_i}\,\frac{du_i}{dx}](gorsel/k4-form-04.png)

Girdi birden çoksa (*u*ᵢ = *u*ᵢ(*x*₁, …, *x*ₘ)) her *x*ⱼ için aynı kural, kısmi türevlerle: ∂*z*/∂*x*ⱼ = Σᵢ(∂*f*/∂*u*ᵢ)∂*u*ᵢ/∂*x*ⱼ.

#### 5. Bir değişken iki yoldan etkilerse türevler toplanır

*z* = *x*·*x* ifadesini *a* = *x*, *b* = *x*, *z* = *a*·*b* diye iki düğümle yaz. *x*, *z*'yi iki ayrı yoldan etkiler (*x* → *a* → *z* ve *x* → *b* → *z*; Şekil 4). Zincir kuralının çok değişkenli biçimi, tam olarak iki yolun toplamıdır:

![Formül: \frac{dz}{dx}=\underbrace{\frac{\partial z}{\partial a}\frac{da}{dx}}_{b\cdot1}+\underbrace{\frac{\partial z}{\partial b}\frac{db}{dx}}_{a\cdot1}=b+a=2x](gorsel/k4-form-05.png)

![Bir değişken iki yoldan z'yi etkiler: iki yolun türevleri toplanır](gorsel/k4-sek-04.png)

*Şekil 4. *z* = *a*·*b* ve *a* = *b* = *x*. İki yolun katkısı toplanır: *x* = 3 için 3 + 3 = 6, beklenen 2*x* = 6.*

Bu, otomatik türevin en önemli kuralıdır: **bir düğüm birden fazla düğümde kullanılıyorsa, ona gelen gradyanlar toplanır.** Ders 3.2'de bunu `+=` ile kodlayacağız.

Örnek: *z* = *a*·*b*, *a* = *x*², *b* = *x* + 1, *x* = 2 için. *a* = 4, *b* = 3. *dz*/*dx* = *b*·2*x* + *a*·1 = 3·4 + 4·1 = 16. Denetle: *z* = *x*²(*x* + 1) = *x*³ + *x*², *z*′ = 3*x*² + 2*x* = 12 + 4 = 16. ✓

#### 6. Hesap grafı

**Hesap grafı** (computational graph), bir hesabı adım adım gösteren yönlü, döngüsüz bir graftır:

- **Düğüm** (node): bir ara değer (skaler ya da tensör). Girdiler ve parametreler yaprak düğümdür.
- **Kenar** (edge): *a* → *c*, *c*'nin hesabında *a*'nın kullanıldığını söyler.
- **Yerel türev**: kenar üzerindeki ∂*c*/∂*a*. Yalnız tek bir basit işlemin türevidir ve işlemin girdi değerlerinden hesaplanır.

Temel işlemlerin yerel türevleri:

![Tablo](gorsel/k4-tab-01.png)

**Geri geçiş kuralı.** Çıktı düğümü *L* olsun. Her düğüm *a* için "adjoint" *ā*: = ∂*L*/∂*a* tanımla. Başlangıç: *L̄* = 1. Bir *a* düğümünü kullanan düğümler *c*₁, …, *c*ᵣ ise bölüm 4'ün çok değişkenli zincir kuralından:

![Formül: \bar a=\frac{\partial L}{\partial a}=\sum_{j=1}^{r}\frac{\partial L}{\partial c_j}\,\frac{\partial c_j}{\partial a}=\sum_{j=1}^{r}\bar c_j\,\frac{\partial c_j}{\partial a}](gorsel/k4-form-06.png)

Bu formülü, *a*'yı kullanan bütün düğümlerin *c̄*ⱼ değerleri hazır olunca uygulayabiliriz. O yüzden çıktıdan girdiye, grafın ters topolojik sırasıyla ilerleriz (Ders 3.2).

Eşdeğer ifade: ∂*L*/∂*a*, *a*'dan *L*'ye giden *bütün yolların* (yerel türev çarpımlarının) toplamıdır. Geri geçiş bu yol toplamını paylaşımlı hesaplar; aynı alt yolları tekrar tekrar çarpmaz.

#### 7. İleri mod ve geri mod

Fonksiyon *f*: ℝⁿ → ℝᵐ olsun. Jacobian *J* ∈ ℝᵐˣⁿ, *J*ₖᵢ = ∂*f*ₖ/∂*x*ᵢ (Ders 3.2'de ayrıntılı).

**İleri mod** (forward mode). Bir girdi yönünü seç: *ẋ* = *e*ᵢ (yalnız *x*ᵢ birim hızla oynar). Her düğümle birlikte onun *teğetini* *ċ* = ∂*c*/∂*x*ᵢ taşı. Kural: *c* düğümü *a* ve *b*'den hesaplanıyorsa *ċ* = (∂*c*/∂*a*)*ȧ* + (∂*c*/∂*b*)*ḃ*. Bir ileri geçiş, *J*'nin *i*. sütununu (bütün çıktıların *x*ᵢ'ye göre türevini) verir. Tüm *J* için *n* geçiş gerekir. İkili sayılarla (dual numbers, *a* + *ȧ* *ε*, *ε*² = 0) kolayca kodlanır.

**Geri mod** (reverse mode). Bir çıktı seç: *f̄* = *e*ₖ. Adjoint'leri çıktıdan girdiye taşı (bölüm 6). Bir geri geçiş, *J*'nin *k*. satırını (*f*ₖ'nin bütün girdilere göre türevini) verir. Tüm *J* için *m* geçiş gerekir.

![Jacobian'ın bir sütununu ileri mod, bir satırını geri mod bulur](gorsel/k4-sek-05.png)

*Şekil 5. Bir ileri geçiş Jacobian'ın bir sütununu, bir geri geçiş bir satırını verir. Örnek Jacobian 3 çıktı × 6 girdi.*

![Tablo](gorsel/k4-tab-02.png)

**Sinir ağında:** çıktı tek sayı olan kayıptır (*m* = 1); girdi sayısı parametre sayısıdır (*n* milyonlar, yüz milyonlar). Geri mod 1 geçişle bütün gradyanı verir; ileri mod *n* geçiş ister. Kod çıktısı: *n* = 10⁶ için ileri mod 10⁶ geçiş, geri mod 1.

**Maliyet.** Geri geçişin maliyeti, ileri geçişin sabit bir katıdır (tipik olarak birkaç kat; bu "ucuz gradyan ilkesi"dir; sabit işleme göre değişir ve bu derste ölçmedik). Bedeli bellektir: geri geçiş, ileri geçişte hesaplanan ara değerlere (aktivasyonlar) ihtiyaç duyar; bu yüzden eğitim belleği ağın derinliğiyle büyür.

> **Sonuç.** Derin öğrenme geri modu kullanır (reverse-mode automatic differentiation); adı "geri yayılım"dır (backpropagation). Çünkü kayıp skalerdir (*m* = 1) ve parametre çoktur (*n* büyük).

#### 8. Sayısal türev, hata mertebesi ve adım büyüklüğü

Türev tanımındaki limiti küçük bir *h* ile taklit edebiliriz.

- **İleri fark:** (*f*(*x* + *h*) − *f*(*x*))/*h*.
- **Merkezi fark:** (*f*(*x* + *h*) − *f*(*x* − *h*))/2*h*.

**Kesme hatası (Taylor).** *f*(*x* + *h*) = *f* + *hf*′ + (*h*²/2)*f*′′ + (*h*³/6)*f*′′′ + … (tüm türevler *x*'te).

![Türetme kartı: 8. Sayısal türev, hata mertebesi ve adım büyüklüğü](gorsel/k4-tur-04.png)

*Türetme kartı: Sayısal türev, hata mertebesi ve adım büyüklüğü (adımlar numaralı).*

**Yuvarlama hatası.** Bilgisayar *f*'yi göreli *ε* kadar yanlış hesaplar (float64 için *ε* ≈ 2,2×10⁻¹⁶, makine epsilonu). Pay iki yakın sayının farkıdır; her değer en çok *ε*|*f*| kadar yanlış olduğundan farkın hatası en çok ≈ 2*ε*|*f*|'dir. İleri farkta bu *h*'ye bölünür: yuvarlama hatası ≈ 2*ε*|*f*|/*h*. Merkezi farkta 2*h*'ye bölünür: ≈ *ε*|*f*|/*h*. İkisi de *h* küçüldükçe büyür.

![Türetme kartı: 8. Sayısal türev, hata mertebesi ve adım büyüklüğü](gorsel/k4-tur-05.png)

*Türetme kartı: Sayısal türev, hata mertebesi ve adım büyüklüğü (adımlar numaralı).*

![Sayısal türev hatası adım büyüklüğüne göre: V biçimli eğri, en iyi h ileri farkta yaklaşık 1e-8, merkezi farkta 1e-5](gorsel/k4-sek-06.png)

*Şekil 6. sin *x* için *x* = 1'de gerçek hata (float64, kodla hesaplandı). Sol tarafta yuvarlama, sağ tarafta kesme hatası baskın: V biçimi. Yeşil noktalar en iyi *h*.*

> **Sonuç.** Float64'te merkezi fark kullan; *h* ≈ 10⁻⁵ (girdinin ölçeğine göre ayarla). İleri fark için *h* ≈ 10⁻⁸. *h* çok küçük olursa (10⁻¹⁵) hata büyür; *x* + *h* = *x* olursa türev 0 çıkar. Float32'de *ε* ≈ 1,2×10⁻⁷; en iyi hata yalnız ≈ 10⁻⁵ olur: gradyan denetimini float64'te yap. Merkezi farkla sayısal gradyan 2*n* değerlendirme ister; eğitimde kullanılmaz, yalnız otomatik türevi doğrulamak içindir.

### Elle örnek

*L* = (*wx* + *b* − *y*)² ve *x* = 2, *y* = 5, *w* = 3, *b* = 1. Ara düğümleri adlandır: *p* = *w*·*x*, *z* = *p* + *b*, *e* = *z* − *y*, *L* = *e*² (Şekil 3).

#### İleri geçiş (değerler)

- *p* = 3·2 = 6
- *z* = 6 + 1 = 7
- *e* = 7 − 5 = 2
- *L* = 2² = 4

#### Yerel türevler (değerler yerine konmuş)

![Tablo](gorsel/k4-tab-03.png)

#### Geri geçiş (gradyanlar), çıktıdan girdiye

![Türetme kartı: Geri geçiş (gradyanlar), çıktıdan girdiye](gorsel/k4-tur-06.png)

*Türetme kartı: Geri geçiş (gradyanlar), çıktıdan girdiye (adımlar numaralı).*

Her düğüm yalnız bir kez kullanıldığından toplanacak ikinci yol yoktur.

#### Üç denetim

- **Yol çarpımı.** *w* → *p* → *z* → *e* → *L* tek yoldur: *x*·1·1·2*e* = 2·1·1·4 = 8. ✓
- **Elle türev.** *L* = (*wx* + *b* − *y*)². ∂*L*/∂*w* = 2(*wx* + *b* − *y*) *x* = 2·2·2 = 8. ∂*L*/∂*b* = 2·2·1 = 4. ∂*L*/∂*x* = 2·2·3 = 12. ✓
- **Sayısal (merkezi fark, *h* = 10⁻⁶).** ∂*L*/∂*w* = 8,000000, ∂*L*/∂*b* = 4,000000, ∂*L*/∂*x* = 12,000000 (kod çıktısı). ✓

#### İleri mod ile aynı sonuç

*w* yönünde teğet taşı: *ẇ* = 1, *ẋ* = *ḃ* = *ẏ* = 0. *ṗ* = *ẇ* *x* + *w* *ẋ* = 1·2 + 0 = 2. *ż* = *ṗ* + *ḃ* = 2. *ė* = *ż* − *ẏ* = 2. *L̇* = 2*e* *ė* = 4·2 = 8. Sonuç ∂*L*/∂*w* = 8: aynı. Ama *b* için ikinci bir geçiş gerekir (*ḃ* = 1 ile: *L̇* = 4). Geri mod ikisini tek geçişte verdi.

#### Bir değişken iki yoldan: *z* = *x*·*x*, *x* = 3

*a* = *b* = 3, *z* = 9. ∂*z*/∂*a* = *b* = 3, ∂*z*/∂*b* = *a* = 3. *x̄* = *ā* + *b̄* = 3 + 3 = 6 (= 2*x*).

### Kod: sıfırdan

Betik şunları yapar: elle örnek grafında ileri ve geri geçiş; sayısal denetim; ikili sayılarla ileri mod; iki yollu örnek; gradyanın en dik artış yönü olduğunun açı taramasıyla doğrulanması; ileri ve merkezi farkın hata tablosu.

```
import math
import numpy as np

# ---------- 1. Elle örnek: L = (w*x + b - y)^2, hesap grafı ----------
x, y = 2.0, 5.0
w, b = 3.0, 1.0

# İleri geçiş: her ara değer bir düğüm
p = w * x          # p = w*x
z = p + b          # z = p + b
e = z - y          # e = z - y  (hata)
L = e ** 2         # L = e^2
print("ileri:  p=%g  z=%g  e=%g  L=%g" % (p, z, e, L))

# Geri geçiş: dL/düğüm = (üst düğümün gradyanı) * (yerel türev)
dL = 1.0                 # dL/dL
de = dL * 2 * e          # L = e^2        -> yerel türev 2e
dz = de * 1.0            # e = z - y      -> d e/d z = 1
dy = de * (-1.0)         #                -> d e/d y = -1
dp = dz * 1.0            # z = p + b      -> d z/d p = 1
db = dz * 1.0            #                -> d z/d b = 1
dw = dp * x              # p = w*x        -> d p/d w = x
dx = dp * w              #                -> d p/d x = w
print("geri :  dL/de=%g dL/dz=%g dL/dy=%g dL/dp=%g" % (de, dz, dy, dp))
print("        dL/dw=%g dL/db=%g dL/dx=%g" % (dw, db, dx))

def kayip(w, b, x, y):
    return (w * x + b - y) ** 2

# Sayısal denetim: merkezi fark
h = 1e-6
sayisal_w = (kayip(w + h, b, x, y) - kayip(w - h, b, x, y)) / (2 * h)
sayisal_b = (kayip(w, b + h, x, y) - kayip(w, b - h, x, y)) / (2 * h)
sayisal_x = (kayip(w, b, x + h, y) - kayip(w, b, x - h, y)) / (2 * h)
print("sayısal: dL/dw=%.6f dL/db=%.6f dL/dx=%.6f" % (sayisal_w, sayisal_b, sayisal_x))

# ---------- 2. İleri mod: ikili sayılar (değer, teğet) ----------
class Ikili:
    """a + a' eps, eps^2 = 0. t: seçilen girdi yönündeki türev."""
    def __init__(self, v, t=0.0): self.v, self.t = v, t
    def __add__(s, o): o = o if isinstance(o, Ikili) else Ikili(o); return Ikili(s.v + o.v, s.t + o.t)
    def __sub__(s, o): o = o if isinstance(o, Ikili) else Ikili(o); return Ikili(s.v - o.v, s.t - o.t)
    def __mul__(s, o): o = o if isinstance(o, Ikili) else Ikili(o); return Ikili(s.v * o.v, s.v * o.t + s.t * o.v)

def ileri_mod_L(w, b, x, y, hangisi):
    # hangisi: 'w' ise w'nin teğeti 1, diğerlerininki 0 (tek geçiş = tek girdi yönü)
    W = Ikili(w, 1.0 if hangisi == "w" else 0.0)
    B = Ikili(b, 1.0 if hangisi == "b" else 0.0)
    E = W * x + B - y
    return (E * E).t
gecis = 0
for ad in ["w", "b"]:
    gecis += 1
    print("ileri mod, geçiş %d: dL/d%s = %g" % (gecis, ad, ileri_mod_L(w, b, x, y, ad)))
print("geri mod: 1 geçişte dL/dw=%g ve dL/db=%g" % (dw, db))

n, m = 1_000_000, 1
print("n=%d girdi, m=%d çıktı: ileri mod %d geçiş, geri mod %d geçiş" % (n, m, n, m))

# ---------- 3. Bir değişken iki yoldan etkiler: z = x*x ----------
xv = 3.0
a_, b_ = xv, xv                 # düğüm a ve b, ikisi de x
zz = a_ * b_
dz_da, dz_db = b_, a_           # yerel türevler
dz_dx = dz_da * 1.0 + dz_db * 1.0   # iki yolun toplamı
print("\nz=x*x, x=3: dz/dx = %g (iki yol: %g + %g), beklenen 2x = %g" % (dz_dx, dz_da, dz_db, 2 * xv))

# ---------- 4. Gradyan en dik artış yönüdür ----------
def f2(px, py): return px ** 2 + 3 * py ** 2
gx, gy = 2 * 1.0, 6 * 1.0       # (1,1) noktasında gradyan
acilar = np.deg2rad(np.arange(0, 360, 1.0))
adim = 1e-6
artis = np.array([(f2(1 + adim * np.cos(a), 1 + adim * np.sin(a)) - f2(1, 1)) / adim for a in acilar])
print("\ngradyan = (%g, %g), yönü %.2f derece" % (gx, gy, math.degrees(math.atan2(gy, gx))))
print("en çok artış veren açı: %d derece, artış hızı %.4f (|grad| = %.4f)" % (
    np.rad2deg(acilar[artis.argmax()]), artis.max(), math.hypot(gx, gy)))

# ---------- 5. Sayısal türev: hata ve adım büyüklüğü ----------
x0 = 1.0
gercek = math.cos(x0)              # d/dx sin x = cos x
print("\n   h        ileri fark hatası   merkezi fark hatası")
en_iyi_ileri, en_iyi_merkez = (1, None), (1, None)
for k in range(1, 16):
    hh = 10.0 ** (-k)
    ileri = (math.sin(x0 + hh) - math.sin(x0)) / hh
    merkez = (math.sin(x0 + hh) - math.sin(x0 - hh)) / (2 * hh)
    ei, em = abs(ileri - gercek), abs(merkez - gercek)
    if ei < en_iyi_ileri[0]: en_iyi_ileri = (ei, hh)
    if em < en_iyi_merkez[0]: en_iyi_merkez = (em, hh)
    print("1e-%02d   %.3e           %.3e" % (k, ei, em))
print("en iyi ileri fark : h=%g hata=%.2e (kuram: h ~ sqrt(eps) = %.1e)" % (en_iyi_ileri[1], en_iyi_ileri[0], math.sqrt(2.2e-16)))
print("en iyi merkezi fark: h=%g hata=%.2e (kuram: h ~ eps^(1/3) = %.1e)" % (en_iyi_merkez[1], en_iyi_merkez[0], 2.2e-16 ** (1 / 3)))
```

Beklenen çıktı (bu makinede çalıştırıldı, NumPy 2.5.5):

```
ileri:  p=6  z=7  e=2  L=4
geri :  dL/de=4 dL/dz=4 dL/dy=-4 dL/dp=4
        dL/dw=8 dL/db=4 dL/dx=12
sayısal: dL/dw=8.000000 dL/db=4.000000 dL/dx=12.000000
ileri mod, geçiş 1: dL/dw = 8
ileri mod, geçiş 2: dL/db = 4
geri mod: 1 geçişte dL/dw=8 ve dL/db=4
n=1000000 girdi, m=1 çıktı: ileri mod 1000000 geçiş, geri mod 1 geçiş

z=x*x, x=3: dz/dx = 6 (iki yol: 3 + 3), beklenen 2x = 6

gradyan = (2, 6), yönü 71.57 derece
en çok artış veren açı: 72 derece, artış hızı 6.3244 (|grad| = 6.3246)

   h        ileri fark hatası   merkezi fark hatası
1e-01   4.294e-02           9.001e-04
1e-02   4.216e-03           9.005e-06
1e-03   4.208e-04           9.005e-08
1e-04   4.207e-05           9.004e-10
1e-05   4.207e-06           1.114e-11
1e-06   4.207e-07           2.772e-11
1e-07   4.183e-08           1.943e-10
1e-08   2.970e-09           2.581e-09
1e-09   5.254e-08           2.970e-09
1e-10   5.848e-08           5.848e-08
1e-11   1.169e-06           1.169e-06
1e-12   4.324e-05           1.227e-05
1e-13   7.339e-04           1.788e-04
1e-14   3.707e-03           3.707e-03
1e-15   1.481e-02           1.481e-02
en iyi ileri fark : h=1e-08 hata=2.97e-09 (kuram: h ~ sqrt(eps) = 1.5e-08)
en iyi merkezi fark: h=1e-05 hata=1.11e-11 (kuram: h ~ eps^(1/3) = 6.0e-06)
```

Çıktıyı okuma:

- İleri ve geri değerler Elle örnekle birebir aynı: *L* = 4, ∂*L*/∂*w* = 8, ∂*L*/∂*b* = 4, ∂*L*/∂*x* = 12.
- İleri mod iki geçişte iki türev verdi; geri mod tek geçişte.
- Açı taramasında en dik artış 72° (1° adımlı ızgara; kuramsal 71,57°).
- Hata tablosu V biçimli. İleri farkta en iyi *h* = 10⁻⁸ (hata 3×10⁻⁹). Merkezi farkta en iyi *h* = 10⁻⁵ (hata 1×10⁻¹¹). *h* = 10⁻¹⁵'te hata 10⁻² mertebesine çıkıyor.

### Sık yapılan hatalar

**Hata 1.** Belirti: birden çok yerde kullanılan düğümün gradyanı eksik çıkıyor (*z* = *x*·*x*'te yarısı). Neden: bir düğüm iki yerde kullanılırken gradyanlar toplanmadı, sonuncusu öncekinin üstüne yazıldı. Düzeltme: gradyanlar toplanır (*ā* = Σⱼ *c̄*ⱼ∂*c*ⱼ/∂*a*). Ders 3.2'de `+=`.

**Hata 2.** Belirti: sayısal türev anlamsız (0 ya da gürültü). Neden: *h* çok küçük (10⁻¹⁵) ya da float32 kullanıldı. Düzeltme: float64 ve merkezi fark, *h* ≈ 10⁻⁵.

**Hata 3.** Belirti: sayısal ve analitik gradyan arasında küçük ama düzenli fark. Neden: ileri fark kullanıldı (hata *O*(*h*)). Düzeltme: merkezi fark (hata *O*(*h*²)).

**Hata 4.** Belirti: kayıp artıyor. Neden: gradyanın *yönünde* adım atıldı; gradyan artış yönüdür. Düzeltme: *θ* ← *θ* − *η*∇*L* (eksi işareti).

**Hata 5.** Belirti: sayısal gradyan denetiminde ReLU gibi köşeli fonksiyon uyuşmuyor. Neden: köşe noktasında türev tanımsız; *x* ± *h* köşenin iki yanına düşebilir. Düzeltme: köşeden uzak rastgele noktada denetle; tek tek eleman için 10⁻⁴'ü aşan göreli farkı incele (Ders 3.2).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** *f*(*x*, *y*) = *x*²*y* için (2, 3) noktasında gradyan nedir?

a) (4, 12): sıra yer değiştirmiş

b) (12, 12): iki kısmi türev aynı

c) (12, 4): (2*xy*, *x*²) değerleri

d) (6, 2): yarı değerler

**Soru 2.** *z* = *a*·*b*, *a* = *x*², *b* = *x* + 1. *x* = 2 için *dz*/*dx* nedir?

a) 12: yalnız *a* yolu, *b*·2*x*

b) 4: yalnız *b* yolu, *a*·1

c) 7: *a* + *b* = 4 + 3, değerlerin toplamı

d) 16: iki yolun toplamı, 12 + 4

**Soru 3.** Bir ağın *n* = 10⁶ parametresi ve tek bir skaler kaybı (*m* = 1) var. Bütün gradyanı bulmak için hangi mod, kaç geçiş gerektirir?

a) Geri mod; 1 geçiş

b) İleri mod; 1 geçiş

c) İleri mod; 10⁶ geçiş

d) Geri mod; 10⁶ geçiş

**Soru 4.** Float64'te sin *x* için merkezi farkın en küçük hatayı veren adımı yaklaşık hangisidir?

a) 10⁻¹⁶: makine epsilonu kadar küçük

b) 10⁻⁵: kesme ve yuvarlama dengelenir

c) 10⁻¹: büyük adım daha kararlıdır

d) 10⁻¹²: ne kadar küçükse o kadar iyi

**Soru 5.** *f* = *x*² + 3*y*², (1, 1) noktası. *f*'yi en hızlı azaltan birim yön hangisidir?

a) (0,316; 0,949): gradyan yönü

b) (−0,949; −0,316): bileşenler yer değiştirmiş

c) (−0,316; −0,949): −∇*f*/‖∇*f*‖

d) (−2; −6): eksi gradyan, uzunluğu 1 değil

### Kendin yap

1. **Kaynağa bakmadan yaz.** `sayisal_gradyan(f, x, h=1e-5)` yaz: *x* bir NumPy vektörü; her eleman için merkezi fark. *f*(*x*) = *x*₀²*x*₁ + sin *x*₂, *x* = (2, 3, 0) için beklenen: (12, 4, 1).
2. **Bozup ölç.** *f*(*x*) = *e*ˣ, *x* = 1 için *h* = 10⁻¹, …, 10⁻¹⁵ hata tablosunu hem `float64` hem `float32` ile çıkar. Her ikisinde en iyi *h*'yi ve hatayı yaz; kuramla (`ε^(1/3)`) karşılaştır.
3. **Medium yazısı.** Başlık: "Geri yayılım neden geriye doğru çalışır? Hesap grafı üzerinde ileri ve geri mod". Üç şekil fikri: (a) bir ifadenin hesap grafı; ileri geçiş mavi, geri geçiş turuncu oklarla; (b) Jacobian matrisinin sütun ve satır taraması (Şekil 5'in kendi sürümün); (c) sayısal türevin V biçimli hata grafiği, en iyi *h* işaretli.

## Cevaplar

### Konu 1: Nöron ve doğrusal katman

#### Önce hatırla

**Soru 1.** *f*′(*x*) = 2*x*. *x* = 3 için *f*′(3) = 6. Anlamı: *x* çok az artarsa *f* yaklaşık 6 katı kadar artar. Türev, o noktadaki teğetin eğimidir. Konu 4'te bunu limitle tanımlayacağız.

**Soru 2.** *AB* tanımlıdır, şekli 2×4. Kural: (*m*×*n*)(*n*×*p*) = (*m*×*p*); ortadaki iki sayı eşit olmalı. Eleman formülü: *C*ᵢⱼ = Σₖ *A*ᵢₖ*B*ₖⱼ. *BA* için ortadaki sayılar 4 ve 2'dir; eşit değil, tanımsız.

**Soru 3.** 1/6×1/6 = 1/36. Atışlar birbirinden bağımsız olduğu için ortak olayın olasılığı olasılıkların çarpımıdır. Konu 3'te veri kümesinin olabilirliğini (likelihood) bu çarpımla kuracağız.

#### Kendini sına

**Soru 1: c)** Doğru: `(32, 10)`. Çarpım `(32,100)@(100,10) = (32,10)`. `b` (10,) şekli sağdan hizalanır ve 32 satıra kopyalanır. (10,32) yer değiştirmiş eksenlerdir; (32,100) çarpımın iç ekseni silindiğini unutur; (100,10) yalnız `W.T`'nin şeklidir.

**Soru 2: a)** Doğru: 5·20 + 5 = 105. 100 sapmayı unutur. 125 yanlış bir çarpım kurar (5·(20 + 5)). 25 şekil uzunluklarını toplar ama parametre sayısı elemanların sayısıdır.

**Soru 3: d)** Doğru: `(8, 8)`. Sağa hizalama: `(8,1)` ve `(1,8)`. Her çiftte biri 1 olduğundan hata yoktur; sonuç eksen başına büyük olan, yani `(8,8)`. Bu sessiz hata klasik bir kayıp hesabı bozukluğudur.

**Soru 4: b)** Doğru: *y* = *W*₂(*W*₁*x* + *b*₁) + *b*₂ = (*W*₂*W*₁)*x* + (*W*₂*b*₁ + *b*₂). *W*₂*W*₁ şekli (3, 5). Bu, 18 parametreli tek katmandır. Seçenek 4 yanlış: *W*₁*W*₂ şekli (4, 5)(3, 4) için tanımsızdır; matris çarpımı sıra değiştirmez.

**Soru 5: c)** Doğru: 3. *z* değerleri: (0, 0) → −0,5 (sınıf 0, doğru), (0, 1) → 0,5 (sınıf 1, doğru), (1, 0) → 0,5 (sınıf 1, doğru), (1, 1) → 1,5 (sınıf 1; hedef 0, yanlış). Hiçbir *w*, *b* dördünü birden doğru yapamaz (bölüm 9).

### Konu 2: Aktivasyon fonksiyonları

#### Önce hatırla

**Soru 1.** *W*: (*D*ₒᵤₜ, *D*ᵢₙ), *b*: (*D*ₒᵤₜ,), *Y* = *XW*ᵀ + *b*: (*N*, *D*ₒᵤₜ). *b* her satıra kopyalanır (broadcast).

**Soru 2.** Tek bir doğrusal katmana çöker: *W*₂(*W*₁*x* + *b*₁) + *b*₂ = (*W*₂*W*₁)*x* + (*W*₂*b*₁ + *b*₂). Derinlik ifade gücü katmaz.

**Soru 3.** Dört koşuldan (*b* ≤ 0, *w*₂ + *b* > 0, *w*₁ + *b* > 0, *w*₁ + *w*₂ + *b* ≤ 0) ikincisi ile üçüncüsünün toplamı *w*₁ + *w*₂ + 2*b* > 0, birincisi ile dördüncünün toplamı *w*₁ + *w*₂ + 2*b* ≤ 0 verir. Çelişki.

#### Kendini sına

**Soru 1: b)** Doğru: 0,25⁸ = 1,526×10⁻⁵. Zincir kuralında türevler çarpılır, toplanmaz. Sigmoid türevinin en büyük değeri 0,25'tir (1 değil). 0,5, sigmoid'in *z* = 0'daki değeridir, türevi değil.

**Soru 2: d)** Doğru: ReLU′(*z*) = 0 olduğundan bu nöronun ağırlık gradyanı sıfır çıkar. Güncelleme olmadığı için *z* negatif kalır. Çıkış negatif olamaz (ReLU çıkışı ≥ 0). *z* ≠ 0 olduğundan türev tanımlıdır.

**Soru 3: a)** Doğru: *σ*(0) = 0,5; parantez 1 + 0·0,5 = 1; türev 0,5. Seçenek 2: yalnız *z* çarpanı sıfırlanır, *σ* çarpanı sıfırlanmaz. Seçenek 3: ReLU türevi gibi düşünür; SiLU pozitifte bile 1'e yalnız uzakta ulaşır. Seçenek 4: *σ*′(0) değeri, SiLU türevi değil.

**Soru 4: c)** Doğru: tanh ′(*z*) = 1 − tanh²(*z*) = 1 − 0,36 = 0,64. Karenin kendisi (0,36) formülün yalnız bir parçasıdır. 0,40 için 1 − 0,6 hesabı yanlış: kare alınmadı. Türevi fonksiyon değerine eşit olan fonksiyon *e*ᶻ'dir, tanh değil.

**Soru 5: b)** Doğru: 6. Her ReLU *x* = −*b*/*w* noktasında tam bir köşe (eğim değişimi) ekler. 5 köşe doğruyu 6 parçaya böler (ilk parça, her köşeden sonra bir parça daha). 5 yalnız köşe sayısıdır.

### Konu 3: Kayıp fonksiyonları ve olabilirlik

#### Önce hatırla

**Soru 1.** `(32, 10)`. *W*: (10, 128), *Y* = *XW*ᵀ + *b*. Bu 10 sayı bu derste "logit" adını alacak.

**Soru 2.** *σ*′(*z*) = *σ*(*z*)(1 − *σ*(*z*)); en büyük değeri *z* = 0'da 0,25.

**Soru 3.** Bütün örnekler için *z* < 0 olursa türev 0 olur; ağırlık gradyanı 0 çıkar, ağırlık hiç güncellenmez.

#### Kendini sına

**Soru 1: c)** Doğru: *z* = 0 ise *p*ₖ = 1/4, kayıp −ln(1/4) = ln 4 ≈ 1,386. 0,25 olasılıktır, kayıp değil. 4 sınıf sayısıdır. Eşit logit "hata yok" demek değildir; "hiçbir şey bilmiyorum" demektir.

**Soru 2: a)** Doğru: aynı sabiti eklemek softmax'ı değiştirmez (özellik 3). İki katı almak ölçeklemedir; *σ*(2) yerine *σ*(4) olur, olasılıklar değişir. Sırayı değiştirmek olasılıkları yer değiştirir. İşaret değiştirmek sırayı tersine çevirir.

**Soru 3: d)** Doğru: *σ*(−2) = 0,1192; model doğru sınıfa (1) yalnız 0,119 olasılık verdi; kayıp −ln 0,1192 = 2,127. Kararlı formül: max(−2, 0) − 1·(−2) + ln(1 + *e*⁻²) = 2 + 0,127. 0,127, *z* = +2 için kayıptır. 0,119 olasılıktır, kayıp değildir.

**Soru 4: b)** Doğru: *H*(*P*, *Q*) = *H*(*P*) + KL(*P*‖*Q*) ve *H*(*P*) *θ*'ya bağlı değil. KL'nin yönü önemlidir (simetrik değil): çapraz entropi KL(*P*‖*Q*)'yı verir. *H*(*P*) model parametresiyle değişmez.

**Soru 5: c)** Doğru: *e*⁻¹²⁰ ≈ 7,7×10⁻⁵³ float32'de 0 olarak saklanır (en küçük pozitif yaklaşık 1,4×10⁻⁴⁵); ln 0 = −∞. Gerçek log-olasılık 0 − LSE = −120'dir. Naif hesap doğru değildir. Olasılığı yaklaşık 1 olan sınıf 0 değil, sınıf 1'dir. nan yerine −∞ çıkar.

### Konu 4: Türev, zincir kuralı ve hesap grafı

#### Önce hatırla

**Soru 1.** Gürültünün sabit varyanslı Gauss (normal) olması varsayımından. Negatif log-olabilirlikteki Σ(*y*ₙ − *f*ₙ)² terimi MSE'dir (Konu 3).

**Soru 2.** Değişmez; *e*ᶜ pay ve paydadan sadeleşir. Bu özellik, en büyük logiti çıkararak taşmayı önlemeyi (log-sum-exp hilesi) mümkün kılar.

**Soru 3.** Zincir kuralıyla: *σ* = (1 + *e*⁻ᶻ)⁻¹; dış fonksiyon *u*⁻¹, iç fonksiyon *u* = 1 + *e*⁻ᶻ. Bu derste kuralı baştan, ispatıyla ve grafla kuracağız.

#### Kendini sına

**Soru 1: c)** Doğru: ∂*f*/∂*x* = 2*xy* = 2·2·3 = 12; ∂*f*/∂*y* = *x*² = 4. Gradyan (12, 4). (4, 12) sırayı karıştırır. (12, 12) ve (6, 2) formül kaynaklı değil.

**Soru 2: d)** Doğru: *b*·2*x* + *a*·1 = 3·4 + 4·1 = 16. *z* = *x*³ + *x*² olduğundan *z*′ = 3*x*² + 2*x* = 16 ile uyuşur. Tek yol almak eksik; iki yolun toplanması gerekir. 7 yanlış türev formülüdür.

**Soru 3: a)** Doğru: geri mod bir satırı (skaler çıktının tüm girdilere türevini) bir geçişte verir. İleri mod parametre başına bir geçiş ister (10⁶); bu yüzden derin öğrenmede kullanılmaz. Geri mod *m* geçiş ister; burada *m* = 1.

**Soru 4: b)** Doğru: `h* ≈ ε^(1/3) ≈ 6×10⁻⁶`. *h* çok küçükse yuvarlama hatası *ε*|*f*|/*h* baskındır (10⁻¹²'de hata 10⁻⁵ mertebesinde, tablo). *h* = 10⁻¹'de kesme hatası 9×10⁻⁴.

**Soru 5: c)** Doğru: ∇*f* = (2, 6), ‖∇*f*‖ = √(40) = 6,325. Eksisi, normalize: (−0,316; − 0,949). Seçenek 1 artış yönüdür. Seçenek 4 doğru yönde ama birim değil (uzunluk 6,32).

## Ders özeti

- Doğrusal katman *Y* = *XW*ᵀ + *b* hesaplar; parametre sayısı *D*ₒᵤₜ(*D*ᵢₙ + 1) olur. Aralarında aktivasyon olmayan doğrusal katmanlar tek katmana çöker ve XOR çözülemez.
- Aktivasyon, katmanlar arasındaki doğrusal olmayan adımdır. Sigmoid türevi en çok 0,25'tir ve uçlarda sıfıra gider; ReLU ailesi pozitif tarafta türevi 1 tutar. Ölü ReLU'da türev hep 0'dır.
- Kayıp, modelin veriye verdiği olasılığın negatif logaritmasıdır. MSE Gauss gürültüsünden, çapraz entropi Bernoulli ve kategorik dağılımdan çıkar; çapraz entropi ham logitlerle, log-sum-exp üzerinden hesaplanır.
- Gradyan en dik artış yönünü gösterir; zincir kuralı yerel türevleri çarpar, iki yoldan gelen gradyanlar toplanır. Kayıp skaler olduğundan geri mod bütün gradyanı tek geçişte verir.
- Sayısal türevde merkezi farkı kullan; float64'te *h* ≈ 10⁻⁵. Sayısal türev eğitimde değil, doğrulamada kullanılır.

## Gezinme

- Önceki ders: yok
- Sonraki ders: Derin Öğrenme 3.2 — Geri yayılım (yakında)
- Aşama dizini: [Derin Öğrenme 3 — Derin öğrenme çekirdeği: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-3/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [Deep Learning (Goodfellow, Bengio, Courville)](https://www.deeplearningbook.org/) — Konu 1: Bölüm 6 (Deep Feedforward Networks), 6.1 "Example: Learning XOR". Aynı XOR problemini ve ReLU'lu çözümü verir. Konu 2: Bölüm 6.3 (Hidden Units: ReLU, sigmoid, tanh) ve 6.4.1 (Universal Approximation Properties and Depth). Konu 3: Bölüm 3 (olasılık ve bilgi kuramı: entropi, KL) ve Bölüm 6.2.1 (olabilirlik ile öğrenme, çapraz entropi). Konu 4: Bölüm 6.5 (Back-Propagation and Other Differentiation Algorithms): hesap grafı ve zincir kuralı.

Kaynak 2: [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/) — Konu 1: Bölüm 3 (Shallow neural networks) ve Bölüm 4 (Deep neural networks): katmanlar ve doğrusal olmayan adım. Konu 2: Bölüm 3 (Shallow neural networks): aktivasyon fonksiyonları ve evrensel yaklaşım teoremi, parçalı doğrusal yorum. Konu 3: Bölüm 5 (Loss functions): en büyük olabilirlik, MSE, ikili ve çok sınıflı çapraz entropi, KL ile ilişki. Konu 4: Bölüm 7 (Gradients and initialization): geri yayılımın türetilmesi.

Kaynak 3: [Dive into Deep Learning](https://d2l.ai/) — Konu 1: 2. bölüm "Linear Regression", 2.5 "Concise Implementation of Linear Regression": doğrusal katmanın PyTorch karşılığı. Konu 2: 4.1 "Multilayer Perceptrons" (Activation Functions başlığı): grafikler ve PyTorch karşılıkları. Konu 3: 3. bölüm "Linear Classification", 3.1 "Softmax Regression": softmax, log-sum-exp hilesi ve çapraz entropi. Konu 4: 1.5 "Automatic Differentiation"; hesap grafı ve geri yayılım.

Kaynak 4: [Neural Networks: Zero to Hero (Karpathy)](https://karpathy.ai/zero-to-hero.html) — Konu 1: ilk ders (micrograd): nöron modeli. Türev kısmını Konu 4 ve Ders 3.2'de işleyeceğiz. Konu 2: micrograd videosu: tanh nöronunun türevi. Ders 3.2'de kodlayacağız. Konu 3: makemore videoları: negatif log-olabilirlik kaybı ve softmax. Konu 4: ilk video (micrograd): başlangıçtaki türev sezgisi ve hesap grafı bölümleri.

Kaynak 5: [CMU 10-414/714 Deep Learning Systems](https://dlsyscourse.org/) — Konu 4: otomatik türev dersi: ileri ve geri mod, hesap grafı.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
