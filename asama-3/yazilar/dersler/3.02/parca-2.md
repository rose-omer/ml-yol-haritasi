# Derin Öğrenme 3.02 · 2/2 — Aktivasyon fonksiyonları: elle örnek, NumPy kodu, hatalar ve sınav

Derin Öğrenme Türkçe · Aşama 3 · Ders 02 · Parça 2/2 · Okuma süresi: yaklaşık 11 dk

**Ön koşul: **Bu dersin 1. parçası: altı aktivasyonun formülü ve türevi.

## Bu parçada

- İki girdi için (*z* = 1 ve *z* = −2) altı aktivasyonu ve türevini elle hesaplarsın.
- Dersin NumPy kodunu okur ve çıktısını yorumlarsın: türev denetimi, doygunluk, sıfır merkez, ölü nöron, ReLU ile sin(*x*).
- Beş sık hatayı tanır ve beş soruluk sınavla kendini yoklarsın.

## Elle örnek

İki girdi için aktivasyon ve türev değerlerini kendin hesapla: *z* = 1 ve *z* = −2. Gerekli sabitler: *e*⁻¹ = 0,367879, *e*² = 7,389056, Φ(1) = 0,841345, *ϕ*(1) = 0,241971, Φ(−2) = 0,022750, *ϕ*(−2) = 0,053991.

### *z* = 1

- sigmoid: *σ*(1) = 1/(1 + 0,367879) = 0,731059. Türev: 0,731059×0,268941 = 0,196612.
- tanh: tanh(1) = 0,761594. Türev: 1 − 0,761594² = 1 − 0,580026 = 0,419974.
- ReLU: 1; türev 1. Leaky ReLU: 1; türev 1.
- GELU: 1×0,841345 = 0,841345. Türev: 0,841345 + 1×0,241971 = 1,083316 (kod: 1,083315; son hane yuvarlama).
- SiLU: 1×0,731059 = 0,731059. Türev: 0,731059 (1 + 1×0,268941) = 0,731059×1,268941 = 0,927671.

### *z* = −2

- sigmoid: *σ*(−2) = 1/(1 + 7,389056) = 0,119203. Türev: 0,119203×0,880797 = 0,104994.
- tanh: tanh(−2) = −0,964028. Türev: 1 − 0,964028² = 1 − 0,929350 = 0,070650 (kod: 0,070651; son hane yuvarlama).
- ReLU: 0; türev 0. Leaky ReLU (*α* = 0,01): −0,02; türev 0,01.
- GELU: −2×0,022750 = −0,045500. Türev: 0,022750 + (−2)(0,053991) = 0,022750 − 0,107982 = −0,085232.
- SiLU: −2×0,119203 = −0,238406. Türev: 0,119203 (1 + (−2)(0,880797)) = 0,119203×(1 − 1,761594) = −0,090784.

Gözlem: *z* = −2'de ReLU türevi 0'dır; Leaky ReLU, GELU ve SiLU küçük de olsa sıfırdan farklı bir gradyan geçirir. GELU ve SiLU türevi bu noktada negatiftir: negatif bölgenin çukur kısmında çıkış *z* arttıkça azalır.

## Kod: sıfırdan

Betik altı aktivasyonu ve türevini NumPy ile yazar; merkezi farkla doğrular; doygunluğu, sıfır merkezli çıkışı, ölü ReLU'yu ve ReLU ile sin kurmayı gösterir. Sayısal türev yöntemi Ders 4'te ayrıntılı işlenecek; burada (*f*(*z* + *h*) − *f*(*z* − *h*))/2*h* kullanıyoruz.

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

## Sık yapılan hatalar

**Hata 1.** Belirti: sigmoid'i doğrudan `1/(1+np.exp(-z))` yazınca büyük negatif *z*'de uyarı (overflow). Neden: *e*⁻ᶻ taşar. Düzeltme: *z* ≥ 0 ve *z* < 0 için ayrı formül kullan (koddaki `sigmoid`).

**Hata 2.** Belirti: derin ağ, gizli katmanlarda sigmoid ile öğrenmiyor; ilk katmanların gradyanı ≈ 0. Neden: doygunluk ve 0,25 sınırı. Düzeltme: gizli katmanda ReLU ailesi; sigmoid yalnız ikili çıkışta.

**Hata 3.** Belirti: bir ReLU ağında nöronların büyük kısmı hep 0 veriyor. Neden: ölü ReLU (büyük öğrenme oranı, kötü ilklendirme). Düzeltme: öğrenme oranını düşür, Leaky ReLU dene, nöron başına "hiç etkinleşmeyen" oranı ölç (Ders 26).

**Hata 4.** Belirti: GELU'yu elle yazıp Φ yerine *ϕ* kullanmak, ya da türevde *zϕ*(*z*) terimini unutmak. Düzeltme: türevi her zaman sayısal türevle karşılaştır (kodun 1. bölümü).

**Hata 5.** Belirti: çıkış katmanına ReLU konmuş; negatif hedefler öğrenilemiyor. Neden: ReLU çıkışı ≥ 0. Düzeltme: regresyonda çıkışta aktivasyon kullanma (doğrusal çıkış); sınıflandırmada logit ver, kayıp içindeki softmax/sigmoid dönüşümü işini yapar (Ders 3).

## Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar bu parçanın sonundaki Cevaplar bölümünde.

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

## Kendin yap

1. **Kaynağa bakmadan yaz.** Altı aktivasyonu ve türevlerini NumPy ile yaz. Sayısal türevle karşılaştır; her fonksiyon için en büyük fark 10⁻⁸'den küçük çıkmalı. Beklenen: *z* = 1'de sigmoid türevi 0,196612, tanh türevi 0,419974, GELU türevi 1,0833.
2. **Bozup ölç.** 10 katmanlı, genişliği 50, tüm katmanlarda sigmoid olan rastgele bir MLP kur (ilk ağırlıklar 𝒩(0, 0,1²)). Çıkıştan geriye doğru her katmanda ∏ *σ*′(*z*) çarpımını yazdır. Aynı ağı ReLU ile yap ve karşılaştır. Çarpımın katman başına nasıl azaldığını sayılarla yaz.
3. **Medium yazısı.** Başlık: "Altı aktivasyon, altı türev, bir ölü nöron: hangi eğri neden seçilir?". Üç şekil fikri: (a) altı aktivasyonun ve altı türevin üst üste çizildiği iki panel; (b) 1000 örneğin *z* dağılımı ile ölü ReLU nöronunun histogramı; (c) 2, 4, 8, 16 ReLU ile sin yaklaşımının tek şekilde yan yana çizimi ve hata değerleri.

## Parça özeti

- Altı aktivasyonun analitik türevi, merkezi farktan en çok 10⁻¹⁰ mertebesinde ayrılır: formüller doğrudur.
- Sigmoid'i taşmadan yazmak için *z* ≥ 0 ve *z* < 0 durumlarına ayrı formül kullanılır.
- Ölü nöron örneğinde 1000 örneğin hiçbirinde *z* > 0 yoktur; Leaky ReLU türevi 0,01 kalır. ReLU sayısı 2'den 32'ye çıkınca sin(*x*) hatası 1,0'dan 0,0048'e düşer.

## Cevaplar

### Kendini sına

**Soru 1: b)** Doğru: 0,25⁸ = 1,526×10⁻⁵. Zincir kuralında türevler çarpılır, toplanmaz. Sigmoid türevinin en büyük değeri 0,25'tir (1 değil). 0,5, sigmoid'in *z* = 0'daki değeridir, türevi değil.

**Soru 2: d)** Doğru: ReLU′(*z*) = 0 olduğundan bu nöronun ağırlık gradyanı sıfır çıkar. Güncelleme olmadığı için *z* negatif kalır. Çıkış negatif olamaz (ReLU çıkışı ≥ 0). *z* ≠ 0 olduğundan türev tanımlıdır.

**Soru 3: a)** Doğru: *σ*(0) = 0,5; parantez 1 + 0·0,5 = 1; türev 0,5. Seçenek 2: yalnız *z* çarpanı sıfırlanır, *σ* çarpanı sıfırlanmaz. Seçenek 3: ReLU türevi gibi düşünür; SiLU pozitifte bile 1'e yalnız uzakta ulaşır. Seçenek 4: *σ*′(0) değeri, SiLU türevi değil.

**Soru 4: c)** Doğru: tanh ′(*z*) = 1 − tanh²(*z*) = 1 − 0,36 = 0,64. Karenin kendisi (0,36) formülün yalnız bir parçasıdır. 0,40 için 1 − 0,6 hesabı yanlış: kare alınmadı. Türevi fonksiyon değerine eşit olan fonksiyon *e*ᶻ'dir, tanh değil.

**Soru 5: b)** Doğru: 6. Her ReLU *x* = −*b*/*w* noktasında tam bir köşe (eğim değişimi) ekler. 5 köşe doğruyu 6 parçaya böler (ilk parça, her köşeden sonra bir parça daha). 5 yalnız köşe sayısıdır.

## Gezinme

- Önceki parça: Derin Öğrenme 3.02 · 1/2 — Aktivasyon fonksiyonları: altı fonksiyon, türevleri, doygunluk (yakında)
- Sonraki ders: Derin Öğrenme 3.03 — Kayıp fonksiyonları (yakında)
- Aşama dizini: [Derin Öğrenme 3 — Derin öğrenme çekirdeği: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-3/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Birincil kaynak

Kaynak 1: [Deep Learning (Goodfellow, Bengio, Courville)](https://www.deeplearningbook.org/) — Bölüm 6.3 (Hidden Units: ReLU, sigmoid, tanh) ve 6.4.1 (Universal Approximation Properties and Depth).

Kaynak 2: [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/) — Bölüm 3 (Shallow neural networks): aktivasyon fonksiyonları ve evrensel yaklaşım teoremi, parçalı doğrusal yorum.

Kaynak 3: [Dive into Deep Learning](https://d2l.ai/) — 4.1 "Multilayer Perceptrons" (Activation Functions başlığı): grafikler ve PyTorch karşılıkları.

Kaynak 4: [Neural Networks: Zero to Hero (Karpathy)](https://karpathy.ai/zero-to-hero.html) — micrograd videosu: tanh nöronunun türevi. Ders 5'te kodlayacağız.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
