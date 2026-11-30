# Derin Öğrenme 3.01 · 2/2 — Nöron ve doğrusal katman: elle örnek, NumPy kodu, sık hatalar ve sınav

Derin Öğrenme Türkçe · Aşama 3 · Ders 01 · Parça 2/2 · Okuma süresi: yaklaşık 11 dk

**Ön koşul: **Bu dersin 1. parçası: *Y* = *XW*ᵀ + *b* formülü ve şekil kuralları.

## Bu parçada

- İki örnekli bir doğrusal katmanı elle hesaplarsın ve her ara değeri denetlersin.
- Dersin tek dosyalık NumPy kodunu okur ve çıktısını yorumlarsın: şekiller, broadcast, katman çökmesi, XOR.
- Beş sık hatayı tanırsın ve beş soruluk sınavla kendini yoklarsın.

## Elle örnek

### Bir doğrusal katman, iki örnek

*N* = 2, *D*ᵢₙ = 3, *D*ₒᵤₜ = 2:

![Formül: X=\begin{bmatrix}1&2&3\\0&-1&1\end{bmatrix},\quad W=\begin{bmatrix}1&0&-1\\2&1&0\end{bmatrix},\quad b=\begin{bmatrix}0{,}5\\-1\end{bmatrix}](gorsel/form-05.png)

Şekiller: *X*: (2, 3), *W*: (2, 3), *b*: (2,). *W* devrik alınır:

![Formül: W^\top=\begin{bmatrix}1&2\\0&1\\-1&0\end{bmatrix}\ \ (3,2)](gorsel/form-06.png)

**Adım 1: *XW*ᵀ, (2, 3)(3, 2) = (2, 2).**

- (satır 1, sütun 1): 1·1 + 2·0 + 3·(−1) = 1 + 0 − 3 = −2
- (satır 1, sütun 2): 1·2 + 2·1 + 3·0 = 2 + 2 + 0 = 4
- (satır 2, sütun 1): 0·1 + (−1)·0 + 1·(−1) = 0 + 0 − 1 = −1
- (satır 2, sütun 2): 0·2 + (−1)·1 + 1·0 = 0 − 1 + 0 = −1

![Formül: XW^\top=\begin{bmatrix}-2&4\\-1&-1\end{bmatrix}](gorsel/form-07.png)

**Adım 2: sapmayı her satıra ekle.** *b*ᵀ = [0,5, − 1]:

![Formül: Y=\begin{bmatrix}-2+0{,}5&4-1\\-1+0{,}5&-1-1\end{bmatrix}=\begin{bmatrix}-1{,}5&3\\-0{,}5&-2\end{bmatrix}](gorsel/form-08.png)

**Adım 3: denetle.** Birinci örnek, birinci nöron: *w*₁ᵀ*x* = 1·1 + 0·2 + (−1)·3 = −2, artı sapma 0,5 → −1,5. Bu sayı bölüm 2'deki tek nöron örneğiyle aynıdır, çünkü aynı *w*, *x*, *b* kullandık. Kod çıktısı da aynıdır.

### Parametre sayısı

784 → 128 → 10: 784·128 = 100 352; +128 = 100 480. 128·10 = 1 280; +10 = 1 290. Toplam 101 770. Kod çıktısı: `101770`.

## Kod: sıfırdan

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

## Sık yapılan hatalar

**Hata 1.** Belirti: kayıp garip derecede büyük, eğitim öğrenmiyor, ama hata mesajı yok. Neden: `tahmin` şekli `(N,1)`, `hedef` şekli `(N,)`. `tahmin - hedef` broadcast ile `(N,N)` olur ve kayıp *N*² terimin ortalaması çıkar. Düzeltme: iki tarafın şeklini baştan eşitle (`hedef.reshape(-1,1)` ya da `tahmin.squeeze(1)`) ve kayıp öncesi `assert` yaz.

**Hata 2.** Belirti: `X @ W` şekil hatası verir. Ya da *D*ᵢₙ = *D*ₒᵤₜ iken hata vermez ama sonuç yanlıştır. Neden: *W*'nin şekli `(D_out, D_in)`; çarpımda devriği (`W.T`) gerekir. Düzeltme: formülü her zaman şekil denklemiyle yaz: `(N,D_in)@(D_in,D_out)`.

**Hata 3.** Belirti: tek örneği ağa verince `(D,)` ile `(N,D)` karışır, çıktı yanlış eksenden toplanır. Düzeltme: tek örnek bile olsa `(1,D)` şeklini kullan; batch ekseni her zaman var olsun.

**Hata 4.** Belirti: parametre sayısı elle hesapla uyuşmuyor. Neden: sapmalar unutulmuş ya da *N* hesaba katılmış. Düzeltme: *D*ₒᵤₜ(*D*ᵢₙ + 1). *N* hiçbir zaman girmez.

**Hata 5.** Belirti: 10 katmanlı ağ, 1 katmanlı ağdan iyi değil. Neden: aralarında aktivasyon yok; ağ tek doğrusal katmana çöker (bölüm 8). Düzeltme: Ders 2.

## Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar bu parçanın sonundaki Cevaplar bölümünde.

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

## Kendin yap

1. **Kaynağa bakmadan yaz.** NumPy ile `Dogrusal` sınıfı yaz: `__init__(d_giris, d_cikis)`, `__call__(X)`, `parametre_sayisi()`. `__call__` içinde iki `assert` olsun (eksen sayısı ve son eksen uzunluğu). Beklenen çıktı: `X (2,3)` girdisi için `Y (2,2)`; elle örnekteki sayılarla `[[-1.5, 3], [-0.5, -2]]`.
2. **Bozup ölç.** (a) `(N,1)` tahmin ile `(N,)` hedefin farkını al; `N=1000` için sonucun `nbytes` değerini yazdır (yaklaşık 8 MB) ve doğru şekildeki farkın 8 KB olduğunu göster. (b) 2 nöronlu ReLU gizli katmanın *W*₁, *b*₁, *W*₂ değerlerini rastgele ata; XOR'u dört doğru yapan ağı kaç denemede bulursun? Say ve yazdır.
3. **Medium yazısı.** Başlık: "Yüz doğrusal katman neden tek bir katmandır? Şekillerle sinir ağının ilk dersi". Üç şekil fikri: (a) 784→128→10 ağında şekil akış şeması, her okun üstünde tensör şekli; (b) XOR'un giriş uzayı ile gizli katman uzayını yan yana gösteren çift panel; (c) `(N,1)-(N,)` hatasında oluşan `(N,N)` farkın ısı haritası ile doğru `(N,)` farkının yan yana çizimi.

## Parça özeti

- Elle hesap ile kod aynı sayıları verir: kod çıktısı `[[-1.5, 3.0], [-0.5, -2.0]]`.
- En sinsi hata (*N*, 1) ile (*N*,) şekillerinin farkıdır; hata vermez, (*N*, *N*) üretir.
- Her katmanın şeklini `assert` ile denetle; aktivasyonsuz derinlik bir şey kazandırmaz.

## Cevaplar

### Kendini sına

**Soru 1: c)** Doğru: `(32, 10)`. Çarpım `(32,100)@(100,10) = (32,10)`. `b` (10,) şekli sağdan hizalanır ve 32 satıra kopyalanır. (10,32) yer değiştirmiş eksenlerdir; (32,100) çarpımın iç ekseni silindiğini unutur; (100,10) yalnız `W.T`'nin şeklidir.

**Soru 2: a)** Doğru: 5·20 + 5 = 105. 100 sapmayı unutur. 125 yanlış bir çarpım kurar (5·(20 + 5)). 25 şekil uzunluklarını toplar ama parametre sayısı elemanların sayısıdır.

**Soru 3: d)** Doğru: `(8, 8)`. Sağa hizalama: `(8,1)` ve `(1,8)`. Her çiftte biri 1 olduğundan hata yoktur; sonuç eksen başına büyük olan, yani `(8,8)`. Bu sessiz hata klasik bir kayıp hesabı bozukluğudur.

**Soru 4: b)** Doğru: *y* = *W*₂(*W*₁*x* + *b*₁) + *b*₂ = (*W*₂*W*₁)*x* + (*W*₂*b*₁ + *b*₂). *W*₂*W*₁ şekli (3, 5). Bu, 18 parametreli tek katmandır. Seçenek 4 yanlış: *W*₁*W*₂ şekli (4, 5)(3, 4) için tanımsızdır; matris çarpımı sıra değiştirmez.

**Soru 5: c)** Doğru: 3. *z* değerleri: (0, 0) → −0,5 (sınıf 0, doğru), (0, 1) → 0,5 (sınıf 1, doğru), (1, 0) → 0,5 (sınıf 1, doğru), (1, 1) → 1,5 (sınıf 1; hedef 0, yanlış). Hiçbir *w*, *b* dördünü birden doğru yapamaz (bölüm 9).

## Gezinme

- Önceki parça: Derin Öğrenme 3.01 · 1/2 — Nöron ve doğrusal katman: tensör şekilleri, tek nöron ve katmanın matematiği (yakında)
- Sonraki ders: Derin Öğrenme 3.02 — Aktivasyon fonksiyonları (yakında)
- Aşama dizini: Derin Öğrenme 3 — Derin öğrenme çekirdeği: dizin (yakında)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Birincil kaynak

- [Deep Learning (Goodfellow, Bengio, Courville)](https://www.deeplearningbook.org/) — Bölüm 6 (Deep Feedforward Networks), 6.1 "Example: Learning XOR". Aynı XOR problemini ve ReLU'lu çözümü verir.
- [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/) — Bölüm 3 (Shallow neural networks) ve Bölüm 4 (Deep neural networks): katmanlar ve doğrusal olmayan adım.
- [Dive into Deep Learning](https://d2l.ai/) — 2. bölüm "Linear Regression", 2.5 "Concise Implementation of Linear Regression": doğrusal katmanın PyTorch karşılığı.
- [Neural Networks: Zero to Hero (Karpathy)](https://karpathy.ai/zero-to-hero.html) — ilk ders (micrograd): nöron modeli. Türev kısmını Ders 4 ve 5'te işleyeceğiz.

Takıldığın yeri Claude'a sor: "Ders 01, şu adımı anlamadım". Öğretmenin o; istediğin kadar soru sor.
