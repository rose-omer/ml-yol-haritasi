# Derin Öğrenme 3.08 · 2/2 — MLP'yi sıfırdan eğitmek: elle örnek, NumPy kodu, hatalar ve sınav

Derin Öğrenme Türkçe · Aşama 3 · Ders 08 · Parça 2/2 · Okuma süresi: yaklaşık 15 dk

**Ön koşul: **Bu dersin 1. parçası: ileri ve geri geçiş tabloları, gradyan denetimi, eğitim döngüsü.

## Bu parçada

- 2-2-2 boyutlu küçük bir ağda tam bir eğitim adımını elle yaparsın: ileri geçiş, geri geçiş, güncelleme ve yeni kayıp.
- Dersin NumPy kodunu okur ve çıktısını yorumlarsın: iki ay verisi, gradyan denetimi, 354 parametreli ağın eğitimi ve elle örneğin kodu.
- Altı sık hatayı tanır ve beş soruluk sınavla kendini yoklarsın.

## Elle örnek

Küçük bir ağda tam bir eğitim adımı yapalım: 2 girdi, 2 gizli birim (ReLU), 2 logit. Tek örnek (*N* = 1), *x* = (1, 2), doğru sınıf 0 (*y* = (1, 0)). Parametreler:

![Formül: W_1 = \begin{pmatrix} 0.5 & -1 \\ 1 & 0.5\end{pmatrix},\ b_1 = \begin{pmatrix} 0.5 \\ 0\end{pmatrix},\quad W_2 = \begin{pmatrix} 1 & 0.5 \\ -1 & 1\end{pmatrix},\ b_2 = \begin{pmatrix}0\\0\end{pmatrix},\quad \eta = 0.5.](gorsel/form-06.png)

### İleri geçiş

- *Z*₁ = *W*₁*x* + *b*₁: ilk eleman 0,5·1 + (−1)·2 + 0,5 = −1; ikinci eleman 1·1 + 0,5·2 + 0 = 2. *Z*₁ = (−1, 2).
- *A*₁ = ReLU(*Z*₁) = (0, 2). Birinci birim negatif girdi aldı, kapalı.
- *Z*₂ = *W*₂*A*₁ + *b*₂: ilk eleman 1·0 + 0,5·2 = 1; ikinci eleman (−1)·0 + 1·2 = 2. *Z*₂ = (1, 2).
- Softmax: *e*¹ = 2,718282, *e*² = 7,389056, toplam 10,107338. *p* = (0,268941, 0,731059).
- Kayıp: *L* = −ln *p*₀ = −ln 0,268941 = 1,313262.

### Geri geçiş

![Türetme kartı: Geri geçiş](gorsel/tur-02.png)

*Türetme kartı: Geri geçiş (adımlar numaralı).*

### Güncelleme (*η* = 0,5)

- *W*₂ ← [(1, 0,5 + 0,731059); (−1, 1 − 0,731059)] = [(1, 1,231059); (−1, 0,268941)]; *b*₂ ← (0,365530, −0,365530).
- *W*₁ ← [(0,5, −1); (1 − 0,182765, 0,5 − 0,365530)] = [(0,5, −1); (0,817235, 0,134470)]; *b*₁ ← (0,5, −0,182765).

### Kayıp düştü mü?

Yeni ileri geçiş: *Z*₁ = (−1, 0,817235 + 2·0,134470 − 0,182765) = (−1, 0,903410); *A*₁ = (0, 0,903410). *Z*₂ = (0,365530 + 1,231059·0,903410, −0,365530 + 0,268941·0,903410) = (1,477683, −0,122564). Yeni olasılık *p*₀ = 0,832053. Yeni kayıp −ln 0,832053 = 0,183859. Kayıp 1,313'ten 0,184'e düştü. (*η* = 0,5 bu küçük örnek için büyük bir adımdır; gerçek eğitimde adımlar çok daha küçüktür.) Aşağıdaki ikinci kod bu sayıları üretir.

## Kod: sıfırdan

Kod, tek dosyada yedi parçadan oluşur.

- `iki_ay`: yapay veri. Sınıf 0 üst yarım daire, sınıf 1 kaydırılmış alt yarım daire; üstüne Gauss gürültüsü (*σ* = 0,2) eklenir. Veri tamamen kodla üretilir.
- `log_softmax`, `kayip`, `dogruluk`: kararlı kayıp (Ders 3) ve ölçüt.
- `baslat`: He ölçeğinde ilklendirme √(2/*d*ᵢₙ) (nedeni Ders 15'te türetilecek; şimdilik "ReLU ağlarında aktivasyon ölçeğini korur" bilgisi yeter). Çıkış katmanı 0,01 ile küçültülür: başlangıç kaybı ln 2'ye yakın olsun.
- `ileri`, `geri`: yukarıdaki tablolar satır satır. Her satırın yanında şekli yazılıdır.
- `gradyan_denetimi`: merkezi fark ve göreli hata.
- `egit`: dört adımlı döngü; her 50 epoch'ta doğrulama ölçümü.
- `hazirla` ve `main`: veriyi üret ve böl (300 eğitim, 200 doğrulama), parametreleri kur, denetle, eğit. Sabit tohum kullanıldığı için çıktı her çalıştırmada aynıdır.

Eğitim tam batch ile yapılır (300 örneğin hepsi her adımda). Mini-batch ve SGD Ders 9'da gelir.

```
import numpy as np

# ---------- Veri: iki ay (kodla üretilir) ----------
def iki_ay(n, gurultu, rng):
    t = rng.uniform(0, np.pi, n)                       # yarım daire üzerinde rastgele açı
    y = rng.integers(0, 2, n)                          # sınıf: 0 ya da 1
    x1 = np.where(y == 0, np.cos(t), 1 - np.cos(t))    # sınıf 0: üst ay; sınıf 1: kaydırılmış alt ay
    x2 = np.where(y == 0, np.sin(t), 0.5 - np.sin(t))
    X = np.stack([x1, x2], axis=1) + rng.normal(0, gurultu, (n, 2))
    return X, y

# ---------- Yardımcılar ----------
def log_softmax(z):
    z = z - z.max(axis=1, keepdims=True)               # kararlılık için en büyüğü çıkar
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))

def kayip(logit, y):
    # ortalama çapraz entropi: -log p_doğru, örnekler üzerinde ortalama
    return -log_softmax(logit)[np.arange(len(y)), y].mean()

def dogruluk(logit, y):
    return (logit.argmax(axis=1) == y).mean()

# ---------- Parametreler: 2 -> 16 -> 16 -> 2 ----------
def baslat(boyutlar, rng):
    P = {}
    for k in range(1, len(boyutlar)):
        d_in, d_out = boyutlar[k - 1], boyutlar[k]
        P[f"W{k}"] = rng.standard_normal((d_out, d_in)) * np.sqrt(2.0 / d_in)   # He ölçeği (Ders 15)
        P[f"b{k}"] = np.zeros(d_out)
    return P

# ---------- İleri geçiş ----------
def ileri(P, X):
    Z1 = X @ P["W1"].T + P["b1"]        # (N,2)  @ (2,16)  -> (N,16)
    A1 = np.maximum(Z1, 0)              # ReLU                (N,16)
    Z2 = A1 @ P["W2"].T + P["b2"]       # (N,16) @ (16,16) -> (N,16)
    A2 = np.maximum(Z2, 0)              # ReLU                (N,16)
    Z3 = A2 @ P["W3"].T + P["b3"]       # (N,16) @ (16,2)  -> (N,2)  logit
    return Z3, (X, Z1, A1, Z2, A2)      # geri geçiş için ara değerleri sakla

# ---------- Geri geçiş ----------
def geri(P, cache, logit, y):
    X, Z1, A1, Z2, A2 = cache
    N = len(y)
    G3 = np.exp(log_softmax(logit))     # p
    G3[np.arange(N), y] -= 1.0          # p - y (one-hot çıkarma)
    G3 /= N                             # 1/N: ortalama kayıp (Ders 7)             (N,2)
    g = {}
    g["W3"] = G3.T @ A2                 # (2,N) @ (N,16)  -> (2,16)
    g["b3"] = G3.sum(axis=0)            #                    (2,)
    dA2 = G3 @ P["W3"]                  # (N,2) @ (2,16)  -> (N,16)
    dZ2 = dA2 * (Z2 > 0)                # ReLU geri geçişi: maske                  (N,16)
    g["W2"] = dZ2.T @ A1                # (16,N) @ (N,16) -> (16,16)
    g["b2"] = dZ2.sum(axis=0)           #                    (16,)
    dA1 = dZ2 @ P["W2"]                 # (N,16) @ (16,16)-> (N,16)
    dZ1 = dA1 * (Z1 > 0)                #                                          (N,16)
    g["W1"] = dZ1.T @ X                 # (16,N) @ (N,2)  -> (16,2)
    g["b1"] = dZ1.sum(axis=0)           #                    (16,)
    return g

# ---------- Gradyan denetimi ----------
def gradyan_denetimi(P, X, y, h=1e-6):
    logit, cache = ileri(P, X)
    g = geri(P, cache, logit, y)
    sonuc = {}
    for ad, deger in P.items():
        sayisal = np.zeros_like(deger)
        for i in np.ndindex(*deger.shape):
            eski = deger[i]
            deger[i] = eski + h; fp = kayip(ileri(P, X)[0], y)
            deger[i] = eski - h; fm = kayip(ileri(P, X)[0], y)
            deger[i] = eski
            sayisal[i] = (fp - fm) / (2 * h)
        a = g[ad]
        sonuc[ad] = np.linalg.norm(a - sayisal) / (np.linalg.norm(a) + np.linalg.norm(sayisal) + 1e-12)
    return sonuc

# ---------- Eğitim ----------
def egit(P, Xe, ye, Xd, yd, lr, epoch, yaz=True):
    gecmis = []
    for e in range(epoch + 1):
        logit, cache = ileri(P, Xe)                  # 1) ileri
        L = kayip(logit, ye)                         # 2) kayıp
        if e % 50 == 0 or e == epoch:                # izleme (doğrulama: gradyan yok)
            ld = kayip(ileri(P, Xd)[0], yd)
            gecmis.append((e, L, ld, dogruluk(logit, ye), dogruluk(ileri(P, Xd)[0], yd)))
            if yaz:
                print(f"epoch {e:4d}  eğitim kaybı {L:.4f}  doğrulama kaybı {ld:.4f}  "
                      f"eğitim doğr. {gecmis[-1][3]:.3f}  doğrulama doğr. {gecmis[-1][4]:.3f}")
        g = geri(P, cache, logit, ye)                # 3) geri
        for ad in P:                                 # 4) güncelle: p <- p - lr * gradyan
            P[ad] -= lr * g[ad]
    return gecmis

def hazirla():
    rng = np.random.default_rng(0)                           # sabit tohum: sonuç her çalıştırmada aynı
    X, y = iki_ay(500, 0.2, rng)
    Xe, ye, Xd, yd = X[:300], y[:300], X[300:], y[300:]      # eğitim: 300, doğrulama: 200
    P = baslat([2, 16, 16, 2], rng)
    P["W3"] *= 0.01                                          # çıkış katmanını küçük başlat: başlangıç kaybı ~ log 2
    return P, Xe, ye, Xd, yd

def main():
    P, Xe, ye, Xd, yd = hazirla()
    print("şekiller:", Xe.shape, ye.shape, Xd.shape, yd.shape)
    print("parametre sayısı:", sum(v.size for v in P.values()))
    logit, _ = ileri(P, Xe)
    print(f"başlangıç kaybı {kayip(logit, ye):.4f}  (log 2 = {np.log(2):.4f})")

    hata = gradyan_denetimi(P, Xe[:8], ye[:8])              # 8 örnekle küçük denetim
    print("göreli gradyan hatası:", {k: f"{v:.1e}" for k, v in hata.items()})
    assert max(hata.values()) < 1e-6, "gradyan hatalı!"

    egit(P, Xe, ye, Xd, yd, lr=0.5, epoch=600)

if __name__ == "__main__":
    main()
```

Beklenen çıktı:

```
şekiller: (300, 2) (300,) (200, 2) (200,)
parametre sayısı: 354
başlangıç kaybı 0.6895  (log 2 = 0.6931)
göreli gradyan hatası: {'W1': '3.3e-08', 'b1': '3.3e-08', 'W2': '2.0e-08', 'b2': '3.6e-08', 'W3': '7.6e-11', 'b3': '2.1e-10'}
epoch    0  eğitim kaybı 0.6895  doğrulama kaybı 0.6896  eğitim doğr. 0.857  doğrulama doğr. 0.875
epoch   50  eğitim kaybı 0.1834  doğrulama kaybı 0.2159  eğitim doğr. 0.937  doğrulama doğr. 0.915
epoch  100  eğitim kaybı 0.1192  doğrulama kaybı 0.1440  eğitim doğr. 0.963  doğrulama doğr. 0.960
epoch  150  eğitim kaybı 0.0768  doğrulama kaybı 0.1104  eğitim doğr. 0.977  doğrulama doğr. 0.970
epoch  200  eğitim kaybı 0.0614  doğrulama kaybı 0.1058  eğitim doğr. 0.980  doğrulama doğr. 0.965
epoch  250  eğitim kaybı 0.0549  doğrulama kaybı 0.1077  eğitim doğr. 0.983  doğrulama doğr. 0.965
epoch  300  eğitim kaybı 0.0528  doğrulama kaybı 0.1102  eğitim doğr. 0.983  doğrulama doğr. 0.965
epoch  350  eğitim kaybı 0.0523  doğrulama kaybı 0.1133  eğitim doğr. 0.983  doğrulama doğr. 0.965
epoch  400  eğitim kaybı 0.0512  doğrulama kaybı 0.1168  eğitim doğr. 0.980  doğrulama doğr. 0.965
epoch  450  eğitim kaybı 0.0513  doğrulama kaybı 0.1193  eğitim doğr. 0.983  doğrulama doğr. 0.965
epoch  500  eğitim kaybı 0.0501  doğrulama kaybı 0.1214  eğitim doğr. 0.983  doğrulama doğr. 0.965
epoch  550  eğitim kaybı 0.0501  doğrulama kaybı 0.1241  eğitim doğr. 0.983  doğrulama doğr. 0.965
epoch  600  eğitim kaybı 0.0499  doğrulama kaybı 0.1257  eğitim doğr. 0.983  doğrulama doğr. 0.965
```

Çıktıyı oku:

- Parametre sayısı 354: Şekil 1 başlığındaki hesapla aynı.
- Başlangıç kaybı 0,6895 ≈ ln 2: çıkış küçük ilklendi.
- Gradyan denetimi: altı tensörün hatası 4·10⁻⁸ ve altında. `assert` geçti.
- Kayıp 0,69'dan 0,05'e iner. Doğrulama kaybı epoch 200'de (0,1058) en düşük; sonra 0,1257'ye çıkar. Doğrulama doğruluğu 0,965'te kalır. Şekil 4'ün sayıları bunlardır.
- Epoch 0'da bile eğitim doğruluğu 0,857: kayıp ln 2 olsa da logit'lerin işareti rastgele ağda bu tohumda tesadüfen ay yönüne denk gelmiş. Kayıp güveni, doğruluk sıralamayı ölçer. Başka tohumda bu sayı değişir.

### Elle örneğin kodu

Yukarıdaki kodu `mlp.py` olarak kaydet. Aşağıdaki betik, elle örneği aynı fonksiyonlarla (`log_softmax`, `kayip`) çözer.

```
import numpy as np
from mlp import log_softmax, kayip          # yukarıdaki kodu mlp.py olarak kaydet

# 2-2-2 küçük ağ, tek örnek (N=1), doğru sınıf 0
X = np.array([[1.0, 2.0]])
y = np.array([0])
P = {"W1": np.array([[0.5, -1.0], [1.0, 0.5]]), "b1": np.array([0.5, 0.0]),
     "W2": np.array([[1.0, 0.5], [-1.0, 1.0]]),  "b2": np.array([0.0, 0.0])}

def ileri2(P, X):
    Z1 = X @ P["W1"].T + P["b1"]
    A1 = np.maximum(Z1, 0)
    Z2 = A1 @ P["W2"].T + P["b2"]
    return Z2, (X, Z1, A1)

Z2, (X_, Z1, A1) = ileri2(P, X)
print("Z1 =", Z1, " A1 =", A1, " Z2 =", Z2)
p = np.exp(log_softmax(Z2))
print("p =", p, " L =", kayip(Z2, y))

G2 = p.copy(); G2[0, y[0]] -= 1                 # p - y  (N=1)
dW2 = G2.T @ A1; db2 = G2.sum(0)
dA1 = G2 @ P["W2"]
dZ1 = np.where(Z1 > 0, dA1, 0.0)           # ReLU maskesi
dW1 = dZ1.T @ X; db1 = dZ1.sum(0)
print("G2 =", G2, "\ndW2 =", dW2.tolist(), " db2 =", db2)
print("dA1 =", dA1, " dZ1 =", dZ1, "\ndW1 =", dW1.tolist(), " db1 =", db1)

lr = 0.5
for ad, g in (("W1", dW1), ("b1", db1), ("W2", dW2), ("b2", db2)):
    P[ad] = P[ad] - lr * g                      # güncelle
print("yeni W1 =", P["W1"].tolist(), " b1 =", P["b1"])
print("yeni W2 =", P["W2"].tolist(), " b2 =", P["b2"])
Z2n, (_, Z1n, A1n) = ileri2(P, X)
print("yeni Z1 =", Z1n, " yeni Z2 =", Z2n, " yeni p =", np.exp(log_softmax(Z2n)))
print("yeni kayıp =", kayip(Z2n, y))
```

Beklenen çıktı:

```
Z1 = [[-1.  2.]]  A1 = [[0. 2.]]  Z2 = [[1. 2.]]
p = [[0.26894142 0.73105858]]  L = 1.3132616875182228
G2 = [[-0.73105858  0.73105858]] 
dW2 = [[0.0, -1.4621171572600098], [0.0, 1.4621171572600098]]  db2 = [-0.73105858  0.73105858]
dA1 = [[-1.46211716  0.36552929]]  dZ1 = [[0.         0.36552929]] 
dW1 = [[0.0, 0.0], [0.36552928931500245, 0.7310585786300049]]  db1 = [0.         0.36552929]
yeni W1 = [[0.5, -1.0], [0.8172353553424988, 0.13447071068499755]]  b1 = [ 0.5        -0.18276464]
yeni W2 = [[1.0, 1.2310585786300048], [-1.0, 0.2689414213699951]]  b2 = [ 0.36552929 -0.36552929]
yeni Z1 = [[-1.          0.90341213]]  yeni Z2 = [[ 1.47768254 -0.12256435]]  yeni p = [[0.83205289 0.16794711]]
yeni kayıp = 0.18385927200612134
```

Her sayı elle hesapla aynıdır: *L* = 1,3133, *dW*₂, *dW*₁, yeni kayıp 0,1839.

## Sık yapılan hatalar

**Hata 1.** Parametreyi geri geçiş sırasında güncellemek (ör. *W*₃'ü hesaplayıp hemen güncelleyip sonra *dA*₂ = *G*₃*W*₃ hesaplamak) → *dA*₂ yeni *W*₃ ile hesaplanır; önceki katmanlara yanlış gradyan gider. Bu dersteki `gradyan_denetimi` bunu yakalar: `geri` parametreyi değiştirdiği için analitik ve sayısal gradyan farklı noktalarda hesaplanır; ilk durumda göreli hata 0,6 ile 1 arasında çıkar (*η* = 0,5 ile denendi). Denetimi atlarsan tek belirti eğitimin kötü gitmesidir. Düzeltme: önce bütün gradyanlar, sonra güncelleme.

**Hata 2.** Doğrulama kümesiyle güncelleme yapmak ya da doğrulamaya göre hiperparametreyi çok kez ayarlamak → doğrulama kaybı artık görülmemiş veriyi ölçmez; genelleme tahmini iyimser olur. Düzeltme: doğrulamada yalnız ileri geçiş ve kayıp; son raporu ayrı bir test kümesiyle ver (Ders 20).

**Hata 3.** Gradyan denetimini bir kez yapıp unutmak → sonra yeni bir katman ya da kayıp eklenir ve geri geçiş sessizce bozulur. Düzeltme: denetim bir test fonksiyonu olsun; her değişiklikte çalışsın.

**Hata 4.** Tüm ağırlıkları sıfır başlatmak → bir katmandaki bütün birimler aynı gradyanı alır; simetri hiç kırılmaz (Ders 15). Düzeltme: rastgele ilklendirme; sapma sıfır olabilir.

**Hata 5.** Yalnız doğruluğa bakmak → kayıp yükselirken doğruluk aynı kalabilir (Şekil 4). Düzeltme: ikisini birlikte izle; erken durdurmayı kayba göre yap.

**Hata 6.** Başlangıç kaybını kontrol etmemek → ln *C*'den çok farklıysa (ör. 2 sınıfta 3,5) ilklendirme ölçeği ya da kayıp hatalı. Düzeltme: eğitime başlamadan önce ilk kaybı yazdır ve ln *C* ile karşılaştır.

## Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar bu parçanın sonundaki Cevaplar bölümünde.

**Soru 1.** 784 → 128 → 64 → 10 boyutlu bir MLP'nin (her katmanda sapma var) toplam parametre sayısı kaçtır?

a) 109 184: yalnız ağırlık matrisleri sayılmış

b) 109 386: ağırlıklar ve sapmalar birlikte

c) 218 772: ağırlık sayısı iki kez sayılmış

d) 100 480: yalnız ilk katmanın parametreleri

**Soru 2.** *N* = 32 örnekli batch'te 20 → 50 → 10 boyutlu ağda (ReLU arada) son katmanın ağırlık gradyanı ∂*L*/∂*W*₂ hangi şekildedir? (*G*₂ şekli (32, 10), *A*₁ şekli (32, 50))

a) (50, 10): girdi boyutu önce gelir

b) (32, 50): batch ve gizli boyut kalır

c) (10, 50): *G*₂ᵀ*A*₁ sonucu

d) (32, 10): batch ve çıkış boyutu kalır

**Soru 3.** Gradyan denetiminde bir parametre tensörü için analitik gradyanın normu 0,50 ve sayısal gradyanın normu 0,55, farkın normu 0,05 çıktı. ‖*a* − *s*‖/(‖*a*‖ + ‖*s*‖) göreli hatası yaklaşık kaçtır ve ne anlama gelir?

a) 0,048: 10⁻² üstü, büyük olasılıkla geri geçişte hata var

b) 0,091: 10⁻¹'e yakın ama sayısal hata olarak kabul edilir

c) 0,100: ölçek farkıdır, denetim geçmiş sayılır

d) 0,050: 10⁻⁷ altı, denetim geçmiştir

**Soru 4.** Eğitim döngüsünde ağırlıklar yanlışlıkla doğrulama kümesinin gradyanıyla da güncellenirse en önemli sonuç ne olur?

a) Doğrulama kaybı hiç hesaplanamaz, çünkü ileri geçiş bozulur

b) Eğitim sürer ve sonuçlar bir tur için aynı kalır

c) Doğrulama kaybı her zaman eğitim kaybından yüksek çıkar

d) Doğrulama artık ayrı veri olmaz; genelleme tahmini iyimser çıkar

**Soru 5.** 10 sınıflı bir sınıflandırma ağı doğru ilklendirilmiş. Eğitimin ilk adımında (öğrenmeden önce) ortalama çapraz entropi kaybı yaklaşık ne olmalıdır?

a) 2,30: ln 10, tahminler yaklaşık eşit olasılıklı

b) 0,10: 1/*C*, sınıf başına olasılık

c) 1,00: doğru sınıfa tam olasılık verilmiş gibi

d) 10,0: sınıf sayısına eşit

## Kendin yap

1. **Kaynağa bakmadan yaz.** Katman sayısından bağımsız bir `MLP` sınıfı yaz: `boyutlar = [2, 16, 16, 16, 2]` gibi bir listeyi alsın; `ileri` ve `geri` bir döngüyle çalışsın (yukarıdaki dört satırlık örüntü). İki ay verisini yeniden üret, 4 katmanlı ağda gradyan denetimini çalıştır. Beklenen: bütün tensörlerde göreli hata 10⁻⁶'nın altı; doğrulama doğruluğu ≥ 0,93.
2. **Bozup ölç.** Üç ayrı deney yap ve her birinde gradyan denetiminin hatasını ve eğitim kaybını yaz: (a) `G3 /= N` satırını sil; (b) güncellemeyi geri geçiş içine al (*W*₃ hemen güncellensin); (c) bütün ağırlıkları sıfırla. Hangisini gradyan denetimi yakalar, hangisini yalnız eğitim eğrisi gösterir?
3. **Medium yazısı.** Başlık: "60 satır NumPy ile MLP: geri yayılımı elle yazıp gradyan denetimiyle doğrulamak". Şekil fikirleri: (1) epoch 0, 50, 200 ve 600'de karar sınırının yan yana dört küçük çizimi; (2) her satırında şekli yazılı ileri-geri geçiş tablosu; (3) doğrulama kaybının epoch 200'de dönüş yaptığı eğri ve "erken durdurma noktası" işareti.

## Parça özeti

- Elle örnekte kayıp tek adımda 1,313'ten 0,184'e düşer; kod aynı sayıları üretir.
- Kodda altı tensörün gradyan denetimi hatası 4·10⁻⁸ ve altındadır. Kayıp 0,69'dan 0,05'e iner; doğrulama kaybı epoch 200'de en düşüktür (0,1058).
- Parametreyi geri geçiş sırasında güncelleme, doğrulama kümesiyle eğitme ve başlangıç kaybını ln *C* ile karşılaştır.

## Cevaplar

### Kendini sına

**Soru 1: b)** Doğru: 109 386. Katman 1: 784·128 + 128 = 100 480. Katman 2: 128·64 + 64 = 8 256. Katman 3: 64·10 + 10 = 650. Toplam 100 480 + 8 256 + 650 = 109 386. 109 184 sapmalar (128 + 64 + 10 = 202) unutulunca çıkar.

**Soru 2: c)** Doğru: (10, 50). *W*₂ şekli (*D*ₒᵤₜ, *D*ᵢₙ) = (10, 50) ve gradyan aynı şekildedir. Çarpım *G*₂ᵀ*A*₁ = (10, 32)·(32, 50): iç boyut *N* = 32 toplanıp yok olur.

**Soru 3: a)** Doğru: 0,048. Payda 0,50 + 0,55 = 1,05; 0,05/1,05 = 0,0476. Bu 10⁻²'den büyüktür; formül büyük olasılıkla yanlış. 0,100 yalnız *a*'ya, 0,091 yalnız *s*'ye bölünce çıkar. 0,05 mutlak farktır; 10⁻⁷'nin çok üstündedir.

**Soru 4: d)** Doğru: doğrulama artık ayrı veri olmaz. Ağ bu örneklerden öğrendiyse doğrulama kaybı, görülmemiş veriyi değil, görülmüş veriyi ölçer; genelleme olduğundan iyi görünür. İleri geçiş bozulmaz ve kayıp rahatça hesaplanır; ama değeri yanıltıcıdır.

**Soru 5: a)** Doğru: 2,30. Çıktı logit'leri yaklaşık eşitse `p_c ≈ 1/10` ve *L* = −ln(1/10) = ln 10 = 2,303. 1/*C* = 0,1 olasılıktır, kayıp değil. 1,00 ve 10 hiçbir ilk durumu doğru betimlemez. Çok farklı bir ilk kayıp ilklendirme ya da kayıp hatasının işaretidir.

## Gezinme

- Önceki parça: Derin Öğrenme 3.08 · 1/2 — MLP'yi sıfırdan eğitmek: eğitim döngüsü, geri geçiş, gradyan denetimi (yakında)
- Sonraki ders: Derin Öğrenme 3.09 — Gradyan inişi, SGD ve mini-batch (yakında)
- Aşama dizini: [Derin Öğrenme 3 — Derin öğrenme çekirdeği: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-3/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Birincil kaynak

Kaynak 1: [Neural Networks: Zero to Hero (Karpathy)](https://karpathy.ai/zero-to-hero.html) — "Building makemore Part 4: Becoming a Backprop Ninja" videosu: elle geri yayılım ve gradyan karşılaştırması. "Building makemore Part 2: MLP" videosu: eğitim ve doğrulama ayrımı, kayıp eğrisi. [Video listesi](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ).

Kaynak 2: [nn-zero-to-hero (kod)](https://github.com/karpathy/nn-zero-to-hero) — videoların defterleri.

Kaynak 3: [Dive into Deep Learning](https://d2l.ai/) — 4. bölüm "Multilayer Perceptrons": 4.2 "Implementation" ve 4.3 "Backpropagation".

Kaynak 4: [Deep Learning (Goodfellow, Bengio, Courville)](https://www.deeplearningbook.org/) — Bölüm 6: ileri beslemeli ağlar ve geri yayılım.

Kaynak 5: [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/) — sığ ve derin ağlar bölümleri ile gradyanların hesabı.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
