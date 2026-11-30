# Derin Öğrenme 3.07 · 2/2 — Softmax ve çapraz entropinin gradyanı: elle örnek, kod, hatalar ve sınav

Derin Öğrenme Türkçe · Aşama 3 · Ders 07 · Parça 2/2 · Okuma süresi: yaklaşık 11 dk

**Ön koşul: **Bu dersin 1. parçası: softmax Jacobian'ı, ∂*L*/∂*z* = *p* − *y*, batch ortalaması ve etiket yumuşatma.

## Bu parçada

- Üç sınıflı tek örnekte *p* − *y*'yi elle hesaplar, aynı sonucu Jacobian yolundan bulursun; batch (*N* = 2) ve etiket yumuşatma örneklerini çözersin.
- Dersin NumPy kodunu okur ve çıktısını yorumlarsın: sayısal Jacobian, gradyan denetimi, saf yolun `NaN` üretmesi, CE ile MSE gradyanı.
- Beş sık hatayı tanır ve beş soruluk sınavla kendini yoklarsın.

## Elle örnek

### Üç sınıflı tek örnek

*z* = (2, 1, 0,1), doğru sınıf 1: *y* = (1, 0, 0).

![Türetme kartı: Üç sınıflı tek örnek](gorsel/tur-01.png)

*Türetme kartı: Üç sınıflı tek örnek (adımlar numaralı).*

### Aynı sonucu Jacobian yolundan bul

∂*L*/∂*p* = −*y*/*p* = (−1/0,659001, 0, 0) = (−1,51745, 0, 0). *J* simetrik olduğu için *J*ᵀ*v* = *Jv* ve *v*'nin yalnız ilk elemanı sıfırdan farklı: sonuç *J*'nin ilk sütununun −1,51745 katıdır. İlk sütun (Şekil 1'den): (0,2247, −0,1598, −0,0650). Çarpım:

- 0,224719×(−1,51745) = −0,340999
- −0,159764×(−1,51745) = 0,242433
- −0,064955×(−1,51745) = 0,098566

Aynı vektör: *p* − *y*. Birleşik formül, *J*'yi kurmadan bu sonucu verir.

### Batch: *N* = 2

İkinci örnek: *z* = (0,5, 2,5, −1), doğru sınıf 2. Üstel değerler: 1,648721, 12,182494, 0,367879; toplam 14,199094. *p* = (0,116115, 0,857977, 0,025909). Kayıp −ln 0,857977 = 0,153178. Batch ortalaması: *L* = (0,417030 + 0,153178)/2 = 0,285104.

Gradyan *G* = (*P* − *Y*)/*N*:

- Örnek 1: (−0,340999, 0,242433, 0,098566)/2 = (−0,170499, 0,121216, 0,049283).
- Örnek 2: (0,116115, 0,857977 − 1, 0,025909)/2 = (0,058057, −0,071012, 0,012954).

### Etiket yumuşatma: *ε* = 0,1, *C* = 3

Yumuşak hedef: *ỹ*₁ = 0,9 + 0,1/3 = 0,933333; *ỹ*₂ = *ỹ*₃ = 0,1/3 = 0,033333. Gradyan *p* − *ỹ* = (0,659001 − 0,933333, 0,242433 − 0,033333, 0,098566 − 0,033333) = (−0,274332, 0,209100, 0,065233). Sert hedefe göre doğru sınıfın itme gücü 0,341'den 0,274'e düştü. Yumuşak kayıp: 0,933333×0,417030 + 0,033333×1,417030 + 0,033333×2,317030 = 0,5137.

Kodun çıktısı aşağıda bu sayıların hepsini verir.

## Kod: sıfırdan

Kod yedi bölümden oluşur: (1) softmax Jacobian'ı ve sayısal Jacobian; (2) tek örnekte *p* − *y* ve Jacobian yolu; (3) batch ve 1/*N*; (4) etiket yumuşatma; (5) sigmoid + BCE; (6) saf yolun `NaN` üretmesi; (7) sigmoid + MSE ile çapraz entropi gradyanı karşılaştırması. `softmax` ve `log_softmax` kararlı yazılır: önce en büyük logit çıkarılır.

```
import numpy as np
np.set_printoptions(precision=6, suppress=True)

def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)         # kaydırma: sonucu değiştirmez, taşmayı önler
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)

def log_softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=-1, keepdims=True))   # log-sum-exp

def ce_loss(z, y):
    # z: (N, C) logit; y: (N, C) hedef dağılım (one-hot ya da yumuşatılmış)
    return -(y * log_softmax(z)).sum(axis=-1).mean()          # örnek başına kayıp, sonra batch ortalaması

def ce_grad(z, y):
    # dL/dz = (p - y) / N   (1/N: ortalama alındığı için)
    return (softmax(z) - y) / z.shape[0]

def sayisal_grad(f, P, h=1e-6):
    g = np.zeros_like(P)
    for i in np.ndindex(*P.shape):
        eski = P[i]
        P[i] = eski + h; fp = f()
        P[i] = eski - h; fm = f()
        P[i] = eski
        g[i] = (fp - fm) / (2 * h)
    return g

# ---------- 1) Softmax Jacobian'ı: diag(p) - p p^T ----------
z = np.array([2.0, 1.0, 0.1])
p = softmax(z)
J = np.diag(p) - np.outer(p, p)                   # i=j: p_i(1-p_i); i!=j: -p_i p_j
J_say = np.zeros((3, 3))
for j in range(3):                                # sayısal Jacobian: sütun j = softmax'ın z_j'ye türevi
    zp, zm = z.copy(), z.copy()
    zp[j] += 1e-6; zm[j] -= 1e-6
    J_say[:, j] = (softmax(zp) - softmax(zm)) / 2e-6
print("p =", p)
print("J =\n", J)
print("sayısal J ile en büyük fark:", np.abs(J - J_say).max())
print("J @ 1 =", J @ np.ones(3), "(sıfır: kaydırmaya değişmezlik)")

# ---------- 2) Tek örnek: gradyan p - y ----------
y = np.array([[1.0, 0.0, 0.0]])
Z = z[None, :]
print("L =", ce_loss(Z, y))
print("p - y =", ce_grad(Z, y)[0])
print("sayısal =", sayisal_grad(lambda: ce_loss(Z, y), Z)[0])
v = -y[0] / p                                     # dL/dp
print("J^T v (Jacobian yolu) =", J.T @ v)

# ---------- 3) Batch (N=2): 1/N çarpanı ----------
Zb = np.array([[2.0, 1.0, 0.1], [0.5, 2.5, -1.0]])
Yb = np.array([[1.0, 0, 0], [0, 1.0, 0]])
print("P =\n", softmax(Zb))
print("L (ortalama) =", ce_loss(Zb, Yb))
print("G = (P - Y)/N =\n", ce_grad(Zb, Yb))
print("sayısal G =\n", sayisal_grad(lambda: ce_loss(Zb, Yb), Zb))

# ---------- 4) Etiket yumuşatma ----------
eps, C = 0.1, 3
ys = (1 - eps) * y + eps / C                      # yumuşatılmış hedef; toplam hâlâ 1
print("yumuşak hedef =", ys[0], " toplam =", ys.sum())
print("p - y_yumuşak =", ce_grad(Z, ys)[0])
print("sayısal       =", sayisal_grad(lambda: ce_loss(Z, ys), Z)[0])
print("ek terim eps*(y - 1/C) =", eps * (y[0] - 1 / C))
C10, g = 10, np.log((1 - eps + eps / 10) / (eps / 10))
print(f"C=10, eps=0.1: gradyanın sıfırlandığı logit farkı = {g:.4f}")

# ---------- 5) Sigmoid + ikili çapraz entropi: aynı sadelik ----------
sig = lambda t: 1 / (1 + np.exp(-t))
zz, yy = np.array([0.7]), 1.0
bce = lambda: float(-(yy * np.log(sig(zz)) + (1 - yy) * np.log(1 - sig(zz)))[0])
print("BCE gradyanı sigmoid(z)-y =", (sig(zz) - yy)[0], " sayısal =", sayisal_grad(bce, zz)[0])

# ---------- 6) Sayısal kararlılık: p'yi önce hesaplayan saf yol ----------
zk = np.array([-1000.0, 0.0])                     # doğru sınıf 0, ama logit çok küçük
yk = np.array([1.0, 0.0])
with np.errstate(all="ignore"):
    e = np.exp(zk); pk = e / e.sum()              # p = [0, 1]; exp(-1000) alttan taşar: 0
    dLdp = -yk / pk                               # -1/0 = -inf
    Jk = np.diag(pk) - np.outer(pk, pk)
    print("saf yol: p =", pk, " dL/dp =", dLdp, " dL/dz =", Jk.T @ dLdp)
print("p - y yolu: dL/dz =", softmax(zk) - yk, " L =", -(yk * log_softmax(zk)).sum())

# ---------- 7) Sigmoid + MSE ile CE'nin gradyan karşılaştırması (y=1, z=-10) ----------
zq = -10.0
pq = sig(zq)
print(f"z=-10: CE gradyanı = {pq - 1:.6f};  MSE gradyanı = {(pq - 1) * pq * (1 - pq):.3e}")
```

Beklenen çıktı:

```
p = [0.659001 0.242433 0.098566]
J =
 [[ 0.224719 -0.159764 -0.064955]
 [-0.159764  0.183659 -0.023896]
 [-0.064955 -0.023896  0.088851]]
sayısal J ile en büyük fark: 7.943584678926641e-11
J @ 1 = [0. 0. 0.] (sıfır: kaydırmaya değişmezlik)
L = 0.41703001627783354
p - y = [-0.340999  0.242433  0.098566]
sayısal = [-0.340999  0.242433  0.098566]
J^T v (Jacobian yolu) = [-0.340999  0.242433  0.098566]
P =
 [[0.659001 0.242433 0.098566]
 [0.116115 0.857977 0.025909]]
L (ortalama) = 0.2851041117000609
G = (P - Y)/N =
 [[-0.170499  0.121216  0.049283]
 [ 0.058057 -0.071012  0.012954]]
sayısal G =
 [[-0.170499  0.121216  0.049283]
 [ 0.058057 -0.071012  0.012954]]
yumuşak hedef = [0.933333 0.033333 0.033333]  toplam = 1.0
p - y_yumuşak = [-0.274332  0.2091    0.065233]
sayısal       = [-0.274332  0.2091    0.065233]
ek terim eps*(y - 1/C) = [ 0.066667 -0.033333 -0.033333]
C=10, eps=0.1: gradyanın sıfırlandığı logit farkı = 4.5109
BCE gradyanı sigmoid(z)-y = -0.33181222783183384  sayısal = -0.331812227805095
saf yol: p = [0. 1.]  dL/dp = [-inf  -0.]  dL/dz = [nan nan]
p - y yolu: dL/dz = [-1.  1.]  L = 1000.0
z=-10: CE gradyanı = -0.999955;  MSE gradyanı = -4.539e-05
```

Çıktıyı oku:

- Jacobian ile sayısal Jacobian arasındaki fark 10⁻¹⁰ mertebesi: formül doğru. *J***1** = 0.
- *p* − *y*, sayısal gradyan ve *J*ᵀ*v* yolu üç basamaktan fazla aynı sayıları verir.
- Batch gradyanında her satır 1/2 ile ölçeklenmiş; sayısal gradyan bunu doğrular.
- Yumuşak hedef gradyanı elle hesapla aynı; `ek terim` *ε*(*y* − 1/*C*) farkı verir: −0,340999 + 0,066667 = −0,274332.
- Saf yol *z* = (−1000, 0) için `NaN` üretir. *p* − *y* yolu (−1, 1) verir; kayıp 1000: doğru sınıfın logit'i diğerinden 1000 geridedir ve `log_softmax` bunu eksi sonsuz üretmeden hesaplar.
- *z* = −10, *y* = 1: çapraz entropi gradyanı −0,99996; sigmoid + MSE gradyanı −4,5·10⁻⁵.

## Sık yapılan hatalar

**Hata 1.** Modelin sonuna `softmax` koyup `nn.CrossEntropyLoss` kullanmak → kayıp iki kez softmax görür; olasılıklar düzleşir, gradyan zayıflar, eğitim yavaşlar ama hata vermez. Düzeltme: `CrossEntropyLoss`'a ham logit ver. Softmax'ı yalnız çıkarımda ve olasılık göstermek için uygula.

**Hata 2.** *p* üzerinde `log` alıp ayrı yazmak (`np.log(softmax(z))`) → *p* = 0 olunca `-inf`, ardından `NaN`. Düzeltme: `log_softmax` kullan (log-sum-exp).

**Hata 3.** Σ *y* ≠ 1 olan hedefle *p* − *y* kullanmak (çok etiketli, hatalı yumuşatma) → gerçek gradyan *p* Σ *y* − *y*'dir; *p* − *y* yanlış çıkar. Düzeltme: hedefi normalleştir ya da çok etiketli görevde sigmoid + BCE kullan.

**Hata 4.** 1/*N* çarpanını atlamak ya da iki kez uygulamak → gradyan *N* kat büyük ya da küçük; öğrenme oranı yanlış ayarlanmış gibi görünür. Düzeltme: `reduction` modunu bil ve gradyan denetimiyle doğrula.

**Hata 5.** Etiket yumuşatmalı kaybı doğrulama kaybı olarak raporlamak → kaybın alt sınırı sıfır değil, *ỹ* dağılımının entropisidir; bu yüzden sert etiketli kayıpla kıyaslanamaz. Düzeltme: doğrulamada *ε* = 0 ile ölç ya da bunu açıkça yaz.

## Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar bu parçanın sonundaki Cevaplar bölümünde.

**Soru 1.** Softmax çıktısı *p* = (0,5, 0,3, 0,2) ise ∂*p*₁/∂*z*₂ kaçtır?

a) +0,15: *p*₁*p*₂ çarpımının kendisi

b) +0,35: *p*₁(1 − *p*₂) ifadesi

c) −0,15: −*p*₁*p*₂ ifadesi

d) −0,35: −*p*₁(1 − *p*₂) ifadesi

**Soru 2.** *N* = 4 örneklik batch'te, ortalama kayıpla, bir örneğin softmax çıktısı *p* = (0,7, 0,2, 0,1) ve doğru sınıf 3'tür. Bu örneğin logit gradyanı nedir?

a) (0,175; 0,05; −0,225): (*p* − *y*)/*N*

b) (0,7; 0,2; −0,9): *p* − *y*, *N*'e bölünmeden

c) (0,175; 0,05; 0,025): *p*/*N*, hedef çıkarılmadan

d) (−0,175; −0,05; 0,225): (*y* − *p*)/*N*, işaret ters

**Soru 3.** *C* = 5, *ε* = 0,1 etiket yumuşatma kullanılıyor. Doğru sınıfa `p_c = 0,9` verilmiş. Doğru sınıf logit'ine gradyan kaçtır?

a) −0,10: sert hedefle gradyan 0,9 − 1

b) 0,00: model hedefe tam ulaşmış sayılır

c) +0,02: `ỹ_c − p_c` ters işaretle

d) −0,02: `p_c − ỹ_c`, `ỹ_c = 0,92`

**Soru 4.** Logit'ler *z* = (−1000, 0), doğru sınıf 0. *p* hesaplanıp −*y*/*p* ve Jacobian ile zincirlenirse ne olur? *p* − *y* kullanılırsa ne olur?

a) İkisi de (−1, 1) verir; *e*⁻¹⁰⁰⁰ küçük ama pozitiftir

b) Zincir yolu `NaN` verir; *p* − *y* yolu (−1, 1) verir

c) Zincir yolu (−1, 1) verir; *p* − *y* yolu `NaN` verir

d) İkisi de `NaN` verir; çünkü logit çok negatiftir

**Soru 5.** Tek örnekte ∂*L*/∂*z* = *p* − *y* gradyanının iki bileşeni 0,3 ve −0,1 ise üçüncü bileşen kaçtır? (*C* = 3, Σ *y* = 1)

a) 0,2: ilk iki bileşenin toplamı

b) 0,0: gradyan yalnız iki sınıfta olur

c) −0,2: bileşenlerin toplamı sıfırdır

d) 0,8: 1 − 0,3 + 0,1 ifadesi

## Kendin yap

1. **Kaynağa bakmadan yaz.** `log_softmax`, `ce_loss` ve `ce_grad` fonksiyonlarını sıfırdan yaz. Girdi: *N* = 6, *C* = 4 rastgele logit ve rastgele etiket. Beklenen: analitik gradyan ile merkezi fark gradyanı arasında göreli hata 10⁻⁸'in altında; her satırın gradyan toplamı 10⁻¹⁵ mertebesinde sıfır.
2. **Bozup ölç.** Logit'leri *z*·*k* ile ölçekle (*k* = 1, 10, 100, 1000) ve saf yolu (önce softmax, sonra −*y*/*p* ile zincir) ve *p* − *y* yolunu karşılaştır. Hangi *k*'de saf yol `NaN` verir? *p* − *y* yolunda gradyan normu ne olur? Sonuçları tabloya yaz.
3. **Medium yazısı.** Başlık: "Neden softmax + çapraz entropinin gradyanı sadece p − y?" Şekil fikirleri: (1) renk kodlu 3×3 softmax Jacobian'ı ve satır toplamlarının sıfır olması; (2) çapraz entropi ve sigmoid + MSE gradyanının logit'e göre eğrileri (Şekil 3'ün kendi hesabınla yeniden çizimi); (3) etiket yumuşatmada sert ve yumuşak hedefin gradyan eğrisinin sıfır noktası.

## Parça özeti

- *z* = (2, 1, 0,1) ve doğru sınıf 1 için gradyan (−0,340999, 0,242433, 0,098566) çıkar; Jacobian yolu ve sayısal türev aynı sayıyı verir.
- Saf yol *z* = (−1000, 0) için `NaN` üretir; *p* − *y* yolu (−1, 1) verir. *z* = −10'da CE gradyanı −0,99996, sigmoid + MSE gradyanı −4,5·10⁻⁵ olur.
- Modelin sonuna softmax koyup `CrossEntropyLoss` kullanma; `log_softmax` kullan ve 1/*N* çarpanını bir kez uygula.

## Cevaplar

### Kendini sına

**Soru 1: c)** Doğru: −0,15. *i* = 1 ≠ *j* = 2 durumunda ∂*p*ᵢ/∂*z*ⱼ = −*p*ᵢ*p*ⱼ = −0,5·0,3 = −0,15. İşaret negatiftir: başka sınıfın logit'i artarsa bu sınıfın olasılığı azalır. *p*₁(1 − *p*₂) yanlış bir birleşmedir; köşegen formülü *p*ᵢ(1 − *p*ᵢ) yalnız *i* = *j* içindir.

**Soru 2: a)** Doğru: (0,175; 0,05; −0,225). *p* − *y* = (0,7, 0,2, 0,1 − 1) = (0,7, 0,2, −0,9); ortalama kayıpta her satır 1/*N* = 1/4 ile çarpılır. İşareti ters çevirmek gradyanı değil, gradyanın eksilisini (iniş yönünü) verir.

**Soru 3: d)** Doğru: −0,02. `ỹ_c = 1 − ε + ε/C = 0,9 + 0,02 = 0,92`. Gradyan `p_c − ỹ_c = 0,9 − 0,92 = −0,02`. Sert hedefle bu −0,10 olurdu. Gradyanın sıfır olduğu nokta `p_c = 0,92`'dir; 0,9 ona çok yakındır, ama henüz değildir.

**Soru 4: b)** Doğru: zincir yolu NaN, *p* − *y* yolu (−1, 1). float64'te *e*⁻¹⁰⁰⁰ alttan taşar ve 0 olur: *p*₀ = 0. Zincir yolunda −1/0 = −∞ ile *p*₀(1 − *p*₀) = 0 çarpılır, sonuç −∞·0 = NaN. *p* − *y* hiçbir bölme içermez: *p* = (0, 1), *y* = (1, 0), fark (−1, 1).

**Soru 5: c)** Doğru: −0,2. Σⱼ(*p*ⱼ − *y*ⱼ) = Σⱼ *p*ⱼ − Σⱼ *y*ⱼ = 1 − 1 = 0. 0,3 + (−0,1) + *x* = 0 ise *x* = −0,2. Bu, softmax'ın kaydırmaya değişmezliğinin gradyandaki izidir.

## Gezinme

- Önceki parça: Derin Öğrenme 3.07 · 1/2 — Softmax ve çapraz entropinin gradyanı: Jacobian, p − y, etiket yumuşatma (yakında)
- Sonraki ders: Derin Öğrenme 3.08 — MLP'yi sıfırdan eğitmek (yakında)
- Aşama dizini: [Derin Öğrenme 3 — Derin öğrenme çekirdeği: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-3/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Birincil kaynak

Kaynak 1: [Neural Networks: Zero to Hero (Karpathy)](https://karpathy.ai/zero-to-hero.html) — "Building makemore Part 4: Becoming a Backprop Ninja" videosu; logit gradyanının softmax çıkarılmış hâlini elle türetir. [Video listesi](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ).

Kaynak 2: [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/) — kayıp fonksiyonları bölümü (çok sınıflı sınıflandırma, çapraz entropi).

Kaynak 3: [Deep Learning (Goodfellow, Bengio, Courville)](https://www.deeplearningbook.org/) — Bölüm 4'te sayısal hesap (softmax taşma ve alt taşma), Bölüm 6'da softmax çıkış birimleri.

Kaynak 4: [Dive into Deep Learning](https://d2l.ai/) — 3.1 "Softmax Regression"; kayıp ve türev alt başlığı aynı *p* − *y* sonucunu verir.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
