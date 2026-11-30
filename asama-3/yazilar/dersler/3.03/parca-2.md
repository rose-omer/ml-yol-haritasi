# Derin Öğrenme 3.03 · 2/2 — Kayıp fonksiyonları ve olabilirlik: elle örnek, kod, hatalar ve sınav

Derin Öğrenme Türkçe · Aşama 3 · Ders 03 · Parça 2/2 · Okuma süresi: yaklaşık 10 dk

**Ön koşul: **Bu dersin 1. parçası: çapraz entropi, softmax ve log-sum-exp formülleri.

## Bu parçada

- Üç sınıflı çapraz entropiyi, ikili çapraz entropiyi, MSE'yi ve KL'yi elle hesaplarsın.
- Dersin NumPy kodunu okur ve çıktısını yorumlarsın: kararlı log-softmax, MSE ile olabilirlik, float32 taşması.
- Beş sık hatayı tanır ve beş soruluk sınavla kendini yoklarsın.

## Elle örnek

### Üç sınıflı çapraz entropi

Logitler *z* = (2,0; 1,0; 0,1), doğru sınıf *c* = 0.

![Türetme kartı: Üç sınıflı çapraz entropi](gorsel/tur-09.png)

*Türetme kartı: Üç sınıflı çapraz entropi (adımlar numaralı).*

### İkili çapraz entropi

*z* = 2: *σ*(2) = 0,880797. *y* = 1 ise ℓ = −ln 0,880797 = 0,126928. *y* = 0 ise ℓ = −ln(1 − 0,880797) = −ln 0,119203 = 2,126928. Kararlı formülle: max(2, 0) − *y*·2 + ln(1 + *e*⁻²); ln(1 + 0,135335) = 0,126928. *y* = 1: 2 − 2 + 0,126928 = 0,126928. *y* = 0: 2 − 0 + 0,126928 = 2,126928. Aynı.

### MSE

Tahminler (2,5; 0), hedefler (3; 1). Hatalar (−0,5; −1). Kareler (0,25; 1). Ortalama 0,625.

### Entropi, çapraz entropi, KL

*P* = (0,7; 0,2; 0,1), *Q* = (0,5; 0,3; 0,2). *H*(*P*) = 0,7·0,356675 + 0,2·1,609438 + 0,1·2,302585 = 0,249672 + 0,321888 + 0,230259 = 0,801819. *H*(*P*, *Q*) = 0,7·0,693147 + 0,2·1,203973 + 0,1·1,609438 = 0,485203 + 0,240795 + 0,160944 = 0,886942. KL = 0,886942 − 0,801819 = 0,085123.

## Kod: sıfırdan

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

## Sık yapılan hatalar

**Hata 1.** Belirti: kayıp beklenenden yavaş düşüyor, olasılıklar "yumuşak". Neden: modelin son katmanında softmax uygulanmış ve ardından `CrossEntropyLoss` (içinde yine log-softmax var) çağrılmış; softmax iki kez uygulandı. Düzeltme: modelden ham logit çıkar; softmax'ı yalnız çıkarımda olasılık göstermek için uygula.

**Hata 2.** Belirti: kayıp `nan` ya da `inf`. Neden: `np.log(softmax(z))` ya da `np.log(sigmoid(z))` elle yazılmış; olasılık 0 oldu. Düzeltme: log-softmax ve `BCEWithLogitsLoss`; olasılıkla uğraşmak gerekiyorsa `log(p + 1e-12)` gibi yama yerine LSE kullan.

**Hata 3.** Belirti: ikili çıkışta `BCELoss` kullanıldı ve sigmoid taşıyor / kayıp kararsız. Düzeltme: `BCEWithLogitsLoss` (logit alır, bölüm 4'teki kararlı formülü kullanır).

**Hata 4.** Belirti: etiketlerin dtype'ı ya da şekli yanlış (ör. one-hot ile tamsayı sınıf karışıklığı). Düzeltme: `F.cross_entropy` için etiketler `(N,)` şeklinde sınıf numarasıdır (`int64`); logit `(N,C)`. PyTorch 2.15 (CPU) ile denendi: `int32` etiket hata verir (Long gerekir); `(N,C)` şekilli ondalıklı etiket olasılık hedefi sayılır. `F.cross_entropy` ile elle örnekteki kayıplar (0,4170 ve 2,3170) ve `BCEWithLogitsLoss` ile ikili kayıplar (0,1269; 2,1269) aynı çıktı.

**Hata 5.** Belirti: farklı batch boyutlarında aynı öğrenme oranı farklı davranıyor. Neden: kayıp toplamla (sum) ya da ortalamayla (mean) alınmış olabilir; toplam batch boyutuyla ölçeklenir. Düzeltme: hangisini kullandığını bil; varsayılan genelde ortalamadır.

## Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar bu parçanın sonundaki Cevaplar bölümünde.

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

## Kendin yap

1. **Kaynağa bakmadan yaz.** `logsumexp`, `log_softmax` ve `capraz_entropi(z, y)` fonksiyonlarını NumPy ile yaz. Beklenen: *z* = (2, 1, 0,1), *c* = 0 için 0,4170; *c* = 2 için 2,3170. *z* ye +1000 ekleyince sonuç değişmemeli.
2. **Bozup ölç.** Naif `-np.log(np.exp(z)/np.exp(z).sum())` ile kararlı sürümü float32'de logit ölçeğini büyüterek karşılaştır: *z* = (0, *s*) için *s* = 10, 30, 60, 90, 120 deneyip naifin hangi *s*'de bozulduğunu (nan ya da inf) tabloya yaz.
3. **Medium yazısı.** Başlık: "Neden çapraz entropi? Kayıp fonksiyonlarını olasılıktan türetmek". Üç şekil fikri: (a) Şekil 1'in genişletilmesi: aynı veriyle *σ* küçük ve büyük iken çanlar; (b) −ln *p* eğrisi ve üzerinde modelin kendinden emin yanlış tahminini gösteren nokta; (c) float32'de naif ve kararlı log-softmax'ın logit ölçeğine göre hata grafiği.

## Parça özeti

- Elle hesap ile kod aynı sayıları verir: *p* = (0,659; 0,2424; 0,0986); kayıp 0,417 (*c* = 0) ve 2,317 (*c* = 2).
- float32'de naif softmax logitler büyüyünce `nan` verir; log-sum-exp yolu `[-200, 0, -100]` verir ve logitler [1000, 0] iken kayıp 1000 çıkar.
- Sık hata: modelin çıkışına softmax koyup `CrossEntropyLoss` kullanmak. Ham logit ver; ikili çıkışta `BCEWithLogitsLoss` kullan.

## Cevaplar

### Kendini sına

**Soru 1: c)** Doğru: *z* = 0 ise *p*ₖ = 1/4, kayıp −ln(1/4) = ln 4 ≈ 1,386. 0,25 olasılıktır, kayıp değil. 4 sınıf sayısıdır. Eşit logit "hata yok" demek değildir; "hiçbir şey bilmiyorum" demektir.

**Soru 2: a)** Doğru: aynı sabiti eklemek softmax'ı değiştirmez (özellik 3). İki katı almak ölçeklemedir; *σ*(2) yerine *σ*(4) olur, olasılıklar değişir. Sırayı değiştirmek olasılıkları yer değiştirir. İşaret değiştirmek sırayı tersine çevirir.

**Soru 3: d)** Doğru: *σ*(−2) = 0,1192; model doğru sınıfa (1) yalnız 0,119 olasılık verdi; kayıp −ln 0,1192 = 2,127. Kararlı formül: max(−2, 0) − 1·(−2) + ln(1 + *e*⁻²) = 2 + 0,127. 0,127, *z* = +2 için kayıptır. 0,119 olasılıktır, kayıp değildir.

**Soru 4: b)** Doğru: *H*(*P*, *Q*) = *H*(*P*) + KL(*P*‖*Q*) ve *H*(*P*) *θ*'ya bağlı değil. KL'nin yönü önemlidir (simetrik değil): çapraz entropi KL(*P*‖*Q*)'yı verir. *H*(*P*) model parametresiyle değişmez.

**Soru 5: c)** Doğru: *e*⁻¹²⁰ ≈ 7,7×10⁻⁵³ float32'de 0 olarak saklanır (en küçük pozitif yaklaşık 1,4×10⁻⁴⁵); ln 0 = −∞. Gerçek log-olasılık 0 − LSE = −120'dir. Naif hesap doğru değildir. Olasılığı yaklaşık 1 olan sınıf 0 değil, sınıf 1'dir. nan yerine −∞ çıkar.

## Gezinme

- Önceki parça: Derin Öğrenme 3.03 · 1/2 — Kayıp fonksiyonları ve olabilirlik: MSE, çapraz entropi, softmax ve KL (yakında)
- Sonraki ders: Derin Öğrenme 3.04 — Türev, zincir kuralı ve hesap grafı (yakında)
- Aşama dizini: [Derin Öğrenme 3 — Derin öğrenme çekirdeği: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-3/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Birincil kaynak

Kaynak 1: [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/) — Bölüm 5 (Loss functions): en büyük olabilirlik, MSE, ikili ve çok sınıflı çapraz entropi, KL ile ilişki.

Kaynak 2: [Deep Learning (Goodfellow, Bengio, Courville)](https://www.deeplearningbook.org/) — Bölüm 3 (olasılık ve bilgi kuramı: entropi, KL) ve Bölüm 6.2.1 (olabilirlik ile öğrenme, çapraz entropi).

Kaynak 3: [Dive into Deep Learning](https://d2l.ai/) — 3. bölüm "Linear Classification", 3.1 "Softmax Regression": softmax, log-sum-exp hilesi ve çapraz entropi.

Kaynak 4: [Neural Networks: Zero to Hero (Karpathy)](https://karpathy.ai/zero-to-hero.html) — makemore videoları: negatif log-olabilirlik kaybı ve softmax.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
