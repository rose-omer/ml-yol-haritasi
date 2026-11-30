# Derin Öğrenme 3.06 · 2/2 — Matris biçiminde geri yayılım: elle örnek, kod, hatalar ve sınav

Derin Öğrenme Türkçe · Aşama 3 · Ders 06 · Parça 2/2 · Okuma süresi: yaklaşık 12 dk

**Ön koşul: **Bu dersin 1. parçası: VJP, doğrusal katmanın üç gradyanı, ReLU maskesi ve broadcast edilen sapmanın toplamı.

## Bu parçada

- Doğrusal katman, ReLU ve kare kayıptan oluşan 2×2 bir ağda ileri ve geri geçişi elle hesaplar, *dW*₀₀ = 8 sonucunu tek elemanı oynatarak sınarsın.
- NumPy kodunu okur; sayısal gradyan denetimini ve Jacobian'ın `I_N ⊗ W` yapısını çıktıda görürsün.
- Altı sık hatayı tanır, beş soruluk sınavla ve üç alıştırmayla kendini yoklarsın.

## Elle örnek

Ağ: tek doğrusal katman, ardından ReLU, ardından `L = ½ Σ_(n,j) (A_nj − T_nj)²` kaybı. *T* hedeftir. Sayılar:

![Formül: X = \begin{pmatrix} 1 & 2 \\ 3 & 4 \end{pmatrix},\quad W = \begin{pmatrix} 1 & 0 \\ -1 & 2 \end{pmatrix},\quad b = \begin{pmatrix} 0.5 \\ -3.5 \end{pmatrix},\quad T = \begin{pmatrix} 1 & 1 \\ 1 & 1 \end{pmatrix}.](gorsel/form-18.png)

Şekiller: *N* = 2, *D*ᵢₙ = 2, *D*ₒᵤₜ = 2. Bu örnekte indisler koddaki gibi 0'dan başlar: *Z*₀₀ ilk örneğin ilk çıktısıdır.

### İleri geçiş

Önce `Wᵀ = [[1, −1], [0, 2]]`. Her *Z*ₙⱼ = Σₖ *X*ₙₖ*W*ⱼₖ + *b*ⱼ:

- *Z*₀₀ = 1·1 + 2·0 + 0.5 = 1.5
- *Z*₀₁ = 1·(−1) + 2·2 + (−3.5) = −1 + 4 − 3.5 = −0.5
- *Z*₁₀ = 3·1 + 4·0 + 0.5 = 3.5
- *Z*₁₁ = 3·(−1) + 4·2 + (−3.5) = −3 + 8 − 3.5 = 1.5

Yani `Z = [[1.5, −0.5], [3.5, 1.5]]`. ReLU negatifi 0 yapar: `A = [[1.5, 0], [3.5, 1.5]]`. Kayıp:

![Formül: L = \tfrac12\big[(1.5-1)^2 + (0-1)^2 + (3.5-1)^2 + (1.5-1)^2\big] = \tfrac12\,[0.25 + 1 + 6.25 + 0.25] = \tfrac12 \cdot 7.75 = 3.875.](gorsel/form-19.png)

### Geri geçiş

![Türetme kartı: Geri geçiş](gorsel/tur-02.png)

*Türetme kartı: Geri geçiş (adımlar numaralı).*

### Bir elemanı doğrudan sınayalım

*W*₀₀'ı 1'den 1 + *h*'ye çıkar. Bu, *Z*₀₀ = *X*₀₀*W*₀₀ + … ifadesini *X*₀₀*h* = 1·*h*, *Z*₁₀ ifadesini *X*₁₀*h* = 3*h* kadar artırır. Başka *Z* değişmez. *A*₀₀ ve *A*₁₀ pozitif olduğu için ReLU'dan aynen geçer. Kayıp değişimi (birinci mertebe): *G*₀₀ᴬ·*h* + *G*₁₀ᴬ·3*h* = 0.5*h* + 2.5·3*h* = 8*h*. Türev 8. Formülün verdiği *dW*₀₀ = 8 ile aynı. Burada yaptığımız, 4(a)'daki toplamın elle açılmış hâlidir.

Kodun çıktısı aşağıda bu sayıları verir; kod ve elle hesap aynı değerlere varır.

## Kod: sıfırdan

Kod dört parçadan oluşur. (1) Katman sınıfları: her biri `forward` ve `backward` bilir. (2) Elle örneğin aynısı. (3) Merkezi farkla sayısal gradyan ve göreli hata. (4) Jacobian'ı bir kez kurup `I_N ⊗ W` olduğunu doğrulama ve belleğini hesaplama. Sonunda iki katmanlı ağın bütün parametre gradyanları denetlenir.

Göreli hata ‖*a* − *n*‖/(‖*a*‖ + ‖*n*‖) ile ölçülür; *a* analitik, *n* sayısal gradyandır. Float64 kullanılır; float32 ile *h* = 10⁻⁶ adımı yuvarlama gürültüsüne gömülür.

```
import numpy as np

# ---------- Katmanlar: her biri ileri ve geri geçişi bilir ----------
class Linear:
    def __init__(self, d_in, d_out, rng):
        # W şekli (d_out, d_in); sapma b şekli (d_out,)
        self.W = rng.standard_normal((d_out, d_in)) * 0.5
        self.b = rng.standard_normal(d_out) * 0.1

    def forward(self, X):                  # X: (N, d_in)
        self.X = X                         # geri geçiş için girdiyi sakla
        return X @ self.W.T + self.b       # (N, d_out); b, N satıra broadcast edilir

    def backward(self, G):                 # G = dL/dY: (N, d_out)
        self.dW = G.T @ self.X             # (d_out, N) @ (N, d_in) = (d_out, d_in)
        self.db = G.sum(axis=0)            # batch ekseni üzerinden topla: (d_out,)
        return G @ self.W                  # (N, d_out) @ (d_out, d_in) = (N, d_in)

class ReLU:
    def forward(self, Z):
        self.maske = (Z > 0)               # türev: Z > 0 ise 1, değilse 0
        return np.where(self.maske, Z, 0.0)

    def backward(self, G):                 # eleman bazlı: eleman eleman çarp
        return np.where(self.maske, G, 0.0)

def mse(A, T):
    # L = 1/2 * (tüm elemanların toplamı) (A - T)^2 ; dL/dA = A - T
    return 0.5 * np.sum((A - T) ** 2), A - T

# ---------- 1) Elle örnek: 2x2 ----------
X = np.array([[1., 2.], [3., 4.]])
W = np.array([[1., 0.], [-1., 2.]])
b = np.array([0.5, -3.5])
T = np.ones((2, 2))
lin = Linear(2, 2, np.random.default_rng(0))
lin.W, lin.b = W, b
relu = ReLU()
Z = lin.forward(X)
A = relu.forward(Z)
L, GA = mse(A, T)
GZ = relu.backward(GA)
GX = lin.backward(GZ)
print("Z =", Z.tolist())
print("A =", A.tolist(), " L =", L)
print("GA =", GA.tolist())
print("GZ =", GZ.tolist())
print("dW =", lin.dW.tolist())
print("db =", lin.db.tolist())
print("dX =", GX.tolist())

# ---------- 2) Sayısal gradyan (merkezi fark) ----------
def sayisal_grad(f, P, h=1e-6):
    g = np.zeros_like(P)
    it = np.nditer(P, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        eski = P[i]
        P[i] = eski + h; fp = f()          # f(p + h)
        P[i] = eski - h; fm = f()          # f(p - h)
        P[i] = eski                        # eski değeri geri koy
        g[i] = (fp - fm) / (2 * h)
    return g

def bagil_hata(a, n):
    return np.linalg.norm(a - n) / (np.linalg.norm(a) + np.linalg.norm(n) + 1e-12)

f = lambda: mse(relu.forward(lin.forward(X)), T)[0]
print("hata dW:", bagil_hata(lin.dW, sayisal_grad(f, lin.W)))
print("hata db:", bagil_hata(lin.db, sayisal_grad(f, lin.b)))
print("hata dX:", bagil_hata(GX, sayisal_grad(f, X)))

# ---------- 3) Jacobian'ı kur ve I_N (x) W olduğunu göster ----------
N, d_in, d_out = 3, 4, 2
rng = np.random.default_rng(1)
lin2 = Linear(d_in, d_out, rng)
X2 = rng.standard_normal((N, d_in))
J = np.zeros((N * d_out, N * d_in))        # satır: Y'nin elemanı, sütun: X'in elemanı
h = 1e-6
for k in range(N * d_in):
    Xp = X2.copy().reshape(-1); Xp[k] += h
    Xm = X2.copy().reshape(-1); Xm[k] -= h
    yp = lin2.forward(Xp.reshape(N, d_in)).reshape(-1)
    ym = lin2.forward(Xm.reshape(N, d_in)).reshape(-1)
    J[:, k] = (yp - ym) / (2 * h)
print("J şekli:", J.shape, " kron(I_N, W) ile fark:",
      np.abs(J - np.kron(np.eye(N), lin2.W)).max())
G2 = rng.standard_normal((N, d_out))
vjp = (J.T @ G2.reshape(-1)).reshape(N, d_in)   # J^T v : tam Jacobian ile
print("VJP = G @ W ile aynı mı:", np.allclose(vjp, G2 @ lin2.W))

# Tam Jacobian ne kadar bellek ister? (float32 = 4 bayt)
for n, di, do in [(64, 1024, 1024), (256, 4096, 4096)]:
    elemanlar = (n * do) * (n * di)
    print(f"N={n}, d_in={di}, d_out={do}: Jacobian {elemanlar:,} eleman = {elemanlar*4/2**30:.1f} GiB; "
          f"W yalnız {do*di*4/2**20:.1f} MiB")

# ---------- 4) İki katmanlı ağ: Linear-ReLU-Linear, sayısal denetim ----------
rng = np.random.default_rng(42)
N, d0, d1, d2 = 5, 4, 6, 3
l1, a1, l2 = Linear(d0, d1, rng), ReLU(), Linear(d1, d2, rng)
Xb = rng.standard_normal((N, d0))
Tb = rng.standard_normal((N, d2))

def ileri():
    return mse(l2.forward(a1.forward(l1.forward(Xb))), Tb)

L, G = ileri()
G = l2.backward(G)          # önce son katman
G = a1.backward(G)
G = l1.backward(G)
print("L =", round(L, 6))
for ad, analitik, parametre in [("l1.W", l1.dW, l1.W), ("l1.b", l1.db, l1.b),
                                ("l2.W", l2.dW, l2.W), ("l2.b", l2.db, l2.b)]:
    sayisal = sayisal_grad(lambda: ileri()[0], parametre)
    print(f"{ad}: şekil {analitik.shape}, göreli hata {bagil_hata(analitik, sayisal):.2e}")
```

Beklenen çıktı:

```
Z = [[1.5, -0.5], [3.5, 1.5]]
A = [[1.5, 0.0], [3.5, 1.5]]  L = 3.875
GA = [[0.5, -1.0], [2.5, 0.5]]
GZ = [[0.5, 0.0], [2.5, 0.5]]
dW = [[8.0, 11.0], [1.5, 2.0]]
db = [3.0, 0.5]
dX = [[0.5, 0.0], [2.0, 1.0]]
hata dW: 2.9682753986098275e-11
hata db: 6.988898348446749e-11
hata dX: 7.585723852945788e-11
J şekli: (6, 12)  kron(I_N, W) ile fark: 3.183514563076528e-11
VJP = G @ W ile aynı mı: True
N=64, d_in=1024, d_out=1024: Jacobian 4,294,967,296 eleman = 16.0 GiB; W yalnız 4.0 MiB
N=256, d_in=4096, d_out=4096: Jacobian 1,099,511,627,776 eleman = 4096.0 GiB; W yalnız 64.0 MiB
L = 6.207293
l1.W: şekil (6, 4), göreli hata 1.75e-10
l1.b: şekil (6,), göreli hata 6.99e-11
l2.W: şekil (3, 6), göreli hata 1.43e-10
l2.b: şekil (3,), göreli hata 1.23e-10
```

Çıktıyı oku:

- `GZ`, `dW`, `db`, `dX` değerleri elle örnekteki sayılarla aynıdır. (`-0.0` yoktur; `np.where` ile sıfır işareti temizlendi.)
- Göreli hatalar 10⁻¹⁰ mertebesindedir. Bu, formüllerin doğru olduğunu gösterir. Merkezi farkın kesme hatası *h*² ile orantılıdır, yani 10⁻¹² mertebesinde. Baskın olan yuvarlama hatasıdır: yaklaşık `ε_float64/h` ≈ 10⁻¹⁶/10⁻⁶ = 10⁻¹⁰.
- Jacobian ile `I_N ⊗ W` arasındaki fark 10⁻¹¹'dir: Şekil 1'deki blok yapı doğrulandı.
- VJP, *J*ᵀ*v* ile *GW* aynı sonucu verir. Biri 16 GiB'lık matris ister, öbürü yalnız *W*'yi kullanır.

## Sık yapılan hatalar

**Hata 1.** *dW* için `G.T @ X` yerine `X.T @ G` yazmak → sonuç (*D*ᵢₙ, *D*ₒᵤₜ) çıkar, yani *W*ᵀ şeklinde. *D*ᵢₙ = *D*ₒᵤₜ ise şekil denetimi geçer ama ağırlıklar gerçek gradyanın devriğiyle güncellenir. Düzeltme: sonucu `W.shape` ile karşılaştır ve sayısal gradyan denetimi yap.

**Hata 2.** `db`'yi yanlış eksende toplamak (`axis=1`) → şekil (*N*,) çıkar; *N* = *D*ₒᵤₜ olursa fark edilmez. Düzeltme: batch ekseni her zaman 0'dır; `G.sum(axis=0)`.

**Hata 3.** İleri geçişte `X`'i saklamamak ya da sonradan yerinde değiştirmek → `dW` yanlış veriyle hesaplanır. Düzeltme: `self.X = X` ile referans tut ve girdiyi yerinde değiştirme.

**Hata 4.** 1/*N* çarpanını hem kayıpta hem katmanlarda uygulamak → gradyan *N* kat küçük çıkar. Düzeltme: ortalamayı yalnız kaybın gradyanında bir kez uygula.

**Hata 5.** Gradyan denetiminde ReLU'nun kırılma noktasına (*Z* ≈ 0) denk gelmek → sayısal gradyan iki taraftaki farklı eğimleri karıştırır; göreli hata beklenmedik büyür. Düzeltme: rastgele girdilerde nadir olur; yine de çıkarsa *h*'yi küçült ya da başka tohum dene.

**Hata 6.** Sayısal gradyanı float32 ile *h* = 10⁻⁶ alarak yapmak → fark gürültüde kaybolur. Düzeltme: denetimi float64 ile yap.

## Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar bu parçanın sonundaki Cevaplar bölümünde.

**Soru 1.** Bir doğrusal katmanda *N* = 32, *D*ᵢₙ = 100, *D*ₒᵤₜ = 10 olsun. ∂*L*/∂*W* tensörünün şekli nedir?

a) (100, 10): girdi sayısı önce, çıktı sayısı sonra gelir

b) (32, 10): batch boyutu ve çıktı sayısı kalır

c) (10, 100): gradyan, W ile aynı şekilde olur

d) (32, 100): batch boyutu ve girdi sayısı kalır

**Soru 2.** *N* = 8, *D*ᵢₙ = 5, *D*ₒᵤₜ = 3 için *Y*'nin *X*'e göre tam Jacobian'ı kaç elemanlıdır?

a) 15 eleman: yalnız *D*ᵢₙ*D*ₒᵤₜ sayısı kadar

b) 64 eleman: *N* kare, örnekler arası çiftler kadar

c) 120 eleman: *ND*ᵢₙ*D*ₒᵤₜ kadar, yani W'nin N katı

d) 960 eleman: (*ND*ₒᵤₜ)×(*ND*ᵢₙ) = 24×40

**Soru 3.** ReLU'dan önce *Z* = (−1, 2, 0.5) ve yukarıdan gelen gradyan *G*ᴬ = (3, 4, 5) ise ∂*L*/∂*Z* nedir?

a) (3, 4, 5): gradyan aynen geçer, ReLU bir kapı değildir

b) (0, 4, 5): negatif girdiye ait gradyan sıfırlanır

c) (0, 8, 2.5): gradyan girdi değeriyle çarpılır

d) (−3, 4, 5): gradyan girdinin işaretini taşır

**Soru 4.** `G = [[1, 2], [3, 4], [5, 6]]` (*N* = 3, *D*ₒᵤₜ = 2) ise ∂*L*/∂*b* nedir?

a) (9, 12): sütunlar toplanır, çünkü her b\_j üç satıra kopyalandı

b) (3, 7, 11): satırlar toplanır, çünkü her örnek ayrı bir yoldur

c) (3, 4): son satır alınır, çünkü b yalnız son örneğe uygulanır

d) (1, 2): ilk satır alınır, çünkü b ilk örnekte tanımlanır

**Soru 5.** Tek örnek için `W = [[2, 0], [1, 3]]`, yukarıdan gelen gradyan *g* = (1, 2) ise ∂*L*/∂*x* nedir? (*y* = *Wx* + *b*)

a) (2, 7): *Wg*, yani *W* ile doğrudan çarpılır

b) (4, 6): *W*ᵀ*g*, yani *gW* satır çarpımı

c) (3, 5): *g*'nin elemanlarına W'nin köşegeni eklenir

d) (2, 6): *g* ile *W*'nin köşegeni eleman eleman çarpılır

## Kendin yap

1. **Kaynağa bakmadan yaz.** Boş bir dosyada `Linear` ve `ReLU` sınıflarını ve merkezi fark gradyan denetimini yeniden yaz. Girdi: *N* = 7, *D*ᵢₙ = 5, *D*ₒᵤₜ = 4, rastgele veri. Beklenen: üç gradyanın (dW, db, dX) göreli hatası 10⁻⁸'in altında. İpucu: önce şekilleri kâğıda yaz, sonra kodla.
2. **Bozup ölç.** `db` hesabını `G.sum(axis=1)`'e, sonra `dW`'yi `X.T @ G`'ye çevir. Her seferinde (a) *N* = *D*ₒᵤₜ iken, (b) *N* ≠ *D*ₒᵤₜ iken ne olduğunu yaz. Hangisinde şekil hatası alırsın, hangisinde yalnız sayısal denetim yakalar? Göreli hatayı tabloya yaz.
3. **Medium yazısı.** Başlık: "Geri yayılımı şekillerden okumak: nn.Linear'ın gradyanı neden G'nin devriği çarpı X". Şekil fikirleri: (1) köşegen bloklu Jacobian ve yanında 16 GiB / 4 MiB karşılaştırması; (2) üç matris çarpımının iç boyutlarını renklendiren şekil eşleme çizimi; (3) broadcast'in ileri ve geri hâlini yan yana gösteren küçük sayılı çizim.

## Parça özeti

- Elle örnekte *L* = 3,875. *db*, `G^Z` matrisinin sütun toplamıdır: 3 ve 0,5. *dW*₀₀ = 8 sonucu tek elemanın değişimiyle de çıkar.
- Kodda analitik ve sayısal gradyanın göreli hatası 10⁻¹⁰ mertebesindedir; baskın hata yuvarlamadır. Jacobian ile `I_N ⊗ W` arasındaki fark 10⁻¹¹'dir.
- `X.T @ G` ve `G.sum(axis=1)` hataları eşit boyutlarda şekil denetiminden geçer; onları yalnız sayısal gradyan denetimi yakalar.

## Cevaplar

### Kendini sına

**Soru 1: c)** Doğru: (10, 100). Gradyan, değişkenle aynı şekildedir; *W* şekli (*D*ₒᵤₜ, *D*ᵢₙ) olduğu için *G*ᵀ*X* çarpımı (10, 32)·(32, 100) = (10, 100) verir. (100, 10) *W*ᵀ'nin şeklidir. Batch boyutu *N* çarpımda iç boyut olarak toplanıp yok olur; sonuçta kalmaz.

**Soru 2: d)** Doğru: 960. Satır sayısı *Y*'nin eleman sayısı 8·3 = 24; sütun sayısı *X*'in eleman sayısı 8·5 = 40; 24·40 = 960. Bunların yalnız *ND*ᵢₙ*D*ₒᵤₜ = 120 tanesi sıfırdan farklıdır (köşegen bloklar). 15 yalnız *W*'nin eleman sayısıdır.

**Soru 3: b)** Doğru: (0, 4, 5). ReLU türevi *Z* > 0 için 1, aksi hâlde 0'dır; geri geçiş *G*ᴬ⊙𝟙[*Z* > 0]'dır. *Z*₁ = −1 negatif olduğundan o elemanın gradyanı 0 olur. Gradyan *Z* değeriyle çarpılmaz; yalnız türev ile çarpılır.

**Soru 4: a)** Doğru: (9, 12). 1 + 3 + 5 = 9 ve 2 + 4 + 6 = 12. Her *b*ⱼ ileri geçişte *N* = 3 satıra kopyalanır; geri geçişte üç yolun gradyanı toplanır, yani batch ekseni (eksen 0) boyunca toplam alınır. Satır toplamları *D*ₒᵤₜ yerine *N* uzunluklu vektör verir; şekil de uymaz.

**Soru 5: b)** Doğru: (4, 6). `∂L/∂x = Wᵀg = [[2, 1], [0, 3]]·(1, 2) = (2 + 2, 0 + 6) = (4, 6)`. (2, 7) *Wg* sonucudur: ileri geçiş *W* ile çarpar, geri geçiş *W*ᵀ ile çarpar. Eleman eleman çarpım yalnız eleman bazlı aktivasyonlarda geçerlidir.

## Gezinme

- Önceki parça: Derin Öğrenme 3.06 · 1/2 — Matris biçiminde geri yayılım: Jacobian, VJP ve doğrusal katman (yakında)
- Sonraki ders: Derin Öğrenme 3.07 — Softmax ve çapraz entropinin gradyanı (yakında)
- Aşama dizini: [Derin Öğrenme 3 — Derin öğrenme çekirdeği: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-3/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Birincil kaynak

Kaynak 1: [Neural Networks: Zero to Hero (Karpathy)](https://karpathy.ai/zero-to-hero.html) — "Building makemore Part 4: Becoming a Backprop Ninja" videosu; matris biçimli geri yayılımı elle yazar. Ders sayfasından ya da [video listesinden](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ) bul.

Kaynak 2: [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/) — gradyanların hesabı ve geri yayılım bölümü ("Gradients and initialization"). Matris biçimli geri yayılım orada tekrar edilir.

Kaynak 3: [Deep Learning (Goodfellow, Bengio, Courville)](https://www.deeplearningbook.org/) — Bölüm 6, geri yayılım alt bölümü; Jacobian ve vektör-Jacobian çarpımı genel hâliyle.

Kaynak 4: [CMU 10-414/714 Deep Learning Systems](https://dlsyscourse.org/) — otomatik türev dersleri; geri modun tensörler üzerinde nasıl kurulduğu.

Kaynak 5: [Dive into Deep Learning](https://d2l.ai/) — 4.3 "Backpropagation" (hesap grafı ve geri yayılım). Ağırlık şekli (*D*ᵢₙ, *D*ₒᵤₜ) olduğu için formüller bu dersteki formüllerin devriğidir.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
