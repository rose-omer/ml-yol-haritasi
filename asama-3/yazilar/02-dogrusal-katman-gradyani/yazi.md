Başlık: Doğrusal katmanın gradyanı: şekil eşleme ile matris türevi
Alt başlık: Geri geçiş 16 GiB'lık Jacobian'ı kurmadan, yalnız şekillere bakarak nasıl yazılır.
Etiketler: Deep Learning, Backpropagation, Linear Algebra, NumPy, Machine Learning
Kaynak dersler: Ders 6 (lessons/0006-matris-biciminde-geri-yayilim.html)
Kelime sayısı: yaklaşık 1427 (kod ve çıktı dahil; yalnız anlatım 1215; künye, Kaynaklar ve son not hariç)

---

# Doğrusal katmanın gradyanı: şekil eşleme ile matris türevi

64 örnek ve 1024 × 1024 boyutlu bir doğrusal katman için tam Jacobian matrisi 4.294.967.296 eleman tutar. float32 ile bu 16 GiB eder. Katmanın ağırlık matrisi W ise 4 MiB'tır. Geri geçiş bu tabloyu hiç kurmaz; yalnız iki matris çarpımı yapar.

![Üç matris çarpımı: dW = GᵀX, dX = GW, db = 1ᵀG; iç boyutlar eşleşir, dış boyutlar hedefin şeklini verir](gorsel/1-kapak.png)
*Her satırda iç boyut (turuncu) eşleşir; kalan dış boyutlar hedef gradyanın şeklini verir.*

## Skaler motor doğrudur ama yavaştır

Skaler bir otomatik türev motorunda her sayı bir Python nesnesidir. N = 64 ve D_in = D_out = 1024 olan bir doğrusal katman (linear layer) yaklaşık 67 milyon çarpma yapar. Skaler motor bunların her biri için bir nesne ve bir kapanış kurar. Optimize edilmiş matris çarpımı (BLAS ya da GPU çekirdeği) aynı işi nesne kurmadan, bellekte ardışık dizilmiş sayılar üzerinde yapar.

Çözüm, geri geçişi de matris çarpımı olarak yazmaktır. Sonuç, PyTorch'un `nn.Linear` geri geçişinin tam içeriğidir. Üç şey gerekir:

- Vektör girdili, vektör çıktılı bir fonksiyonun türevi nedir (Jacobian).
- Geri geçiş neden Jacobian'ı kurmaz, yalnız onunla bir vektör çarpar.
- Doğrusal katman, aktivasyon ve sapma için bu çarpımın matris biçimi nedir.

## Jacobian'ın çoğu sıfırdır

Bir fonksiyon n sayı alıp m sayı verirse, "hangi çıktı hangi girdiye ne kadar bağlı" sorusunun cevabı m × n kısmi türevden oluşan bir tablodur. Bu tabloya Jacobian matrisi (Jacobian matrix) denir.

Doğrusal katman için küçük bir örnek al: N = 3 örnek, D_in = 4, D_out = 2. Y altı sayıdan, X on iki sayıdan oluşur. Jacobian 6 × 12 olur. Şekilde görüldüğü gibi tablonun çoğu sıfırdır. yₙ yalnız xₙ'e bağlıdır; bu yüzden dolu olan yer, köşegen üzerindeki üç W bloğudur. 72 elemanın 24'ü dolu (%33). Genelde dolu oran 1/N'dir.

Gerçek boyutta tablo hesaplanamayacak kadar büyür. N = 256 ve D_in = D_out = 4096 için Jacobian 1.099.511.627.776 eleman, float32 ile 4096 GiB tutar. W yalnız 64 MiB'tır.

![Doğrusal katmanın Jacobian'ı: köşegen bloklar W, geri kalanı sıfır](gorsel/2-sezgi.png)
*N = 3, D_in = 4, D_out = 2 için 6 × 12 Jacobian: mavi bloklar W'dir, kalan yer sıfırdır.*

Geri geçişin hilesi şudur: ihtiyaç Jacobian'ın kendisi değil, onunla bir vektörün çarpımıdır. Kayıp skaler olduğundan her katmana "yukarıdan gelen gradyan" G = ∂L/∂Y ulaşır. Katman iki iş yapar: parametre gradyanlarını hesaplar ve ∂L/∂X'i önceki katmana verir. Bir kural bütün işi denetler: gradyan, ait olduğu değişkenle aynı şekildedir. ∂L/∂W, W ile aynı şekle sahiptir.

## Gradyanı şekillerden okumak

1. Vektör-Jacobian çarpımı (VJP). y = f(x) ve v = ∂L/∂y olsun. Çok değişkenli zincir kuralı ∂L/∂xⱼ = Σᵢ vᵢ Jᵢⱼ verir. Yani ∂L/∂x = Jᵀv. Geri geçişte bir katmanın işi budur.
2. Notasyon. X: (N, D_in), W: (D_out, D_in), b: (D_out,), Y = XWᵀ + b: (N, D_out), G = ∂L/∂Y: (N, D_out). Eleman düzeyinde Yₙⱼ = Σₖ Xₙₖ Wⱼₖ + bⱼ.
3. Ağırlık gradyanı. ∂Yₙ'ⱼ'/∂Wⱼₖ = δⱼ'ⱼ Xₙ'ₖ olur; δ, Kronecker deltasıdır ve toplamları çökertir. Zincir kuralının toplamı ∂L/∂Wⱼₖ = Σₙ Gₙⱼ Xₙₖ = (GᵀX)ⱼₖ verir.
4. Sapma ve girdi. bⱼ, N çıktıyı birden etkiler; gradyanlar toplanır: ∂L/∂b = Σₙ Gₙ,:. Girdi için ∂L/∂Xₙₖ = Σⱼ' Gₙⱼ' Wⱼ'ₖ = (GW)ₙₖ.
5. Şekil eşleme. Hedef şekli yaz: dW için (D_out, D_in). Parçaları listele: G (N, D_out), X (N, D_in). İç boyutlar eşleşsin, dış boyutlar hedefi versin: Gᵀ (D_out, N) · X (N, D_in). Bu bir denetimdir, ispat değil. N = D_in gibi eşit boyutlarda yanlış formül de şekil denetiminden geçer; bu yüzden 3. adımdaki indis türetmesi gerekir.

6. Broadcast. İleri geçişte b şekli (D_out,) iken XWᵀ şekli (N, D_out) olur; NumPy b'yi her satıra kopyalar. İleri geçişte bir eksen boyunca kopyalama varsa geri geçişte aynı eksen boyunca toplama vardır. 4. adımdaki sonuç budur.
7. Batch toplamı. dW = Σₙ gₙxₙᵀ; batch gradyanı, örnek başına gradyanların toplamıdır. Ortalama kayıpta 1/N çarpanı G'nin içinde bir kez bulunur. Katmanların içinde N'ye bölünmez.
8. Eleman bazlı aktivasyon. Çıktı yalnız kendi girdisine bağlıdır; Jacobian köşegendir. ∂L/∂Z = ∂L/∂A ⊙ φ'(Z); ⊙ eleman eleman çarpımdır. ReLU için φ'(z) = 1 (z > 0) ya da 0; gradyan maskeyle çarpılır. Matris çarpımı yoktur, maliyet O(ND)'dir.

Kaynak okurken dikkat: d2l.ai ağırlığı (D_in, D_out) şeklinde tutar ve Y = XW yazar. O düzende dW = XᵀG ve dX = GWᵀ çıkar. Bu yazı PyTorch'un `nn.Linear` düzenini kullanır; iki sonuç birbirinin devriğidir.

Görsel 3. ve 4. adımı indislerle özetler.

![Doğrusal katmanın ağırlık, sapma ve girdi gradyanının indislerle türetilmesi](gorsel/3-turetme.png)
*Kronecker deltası her toplamı çökertir; geriye üç matris çarpımı kalır.*

## Dört sayılı örnek

Ağ: doğrusal katman, ReLU, sonra L = ½ Σ (A − T)². X = [[1, 2], [3, 4]], W = [[1, 0], [−1, 2]], b = (0,5; −3,5), T = bütün elemanları 1.

- İleri: Z = [[1,5; −0,5], [3,5; 1,5]]. ReLU sonrası A = [[1,5; 0], [3,5; 1,5]]. L = ½ (0,25 + 1 + 6,25 + 0,25) = 3,875.
- Kayıptan A'ya: A − T = [[0,5; −1], [2,5; 0,5]].
- ReLU maskesi (Z > 0): Z₀₁ negatif olduğundan −1 silinir. Gᶻ = [[0,5; 0], [2,5; 0,5]].
- dW = GᶻᵀX = [[8; 11], [1,5; 2]]. Örnek: dW₀₀ = 0,5·1 + 2,5·3 = 8.
- db = Gᶻ'nin sütun toplamları = (3; 0,5).
- dX = Gᶻ W = [[0,5; 0], [2; 1]].

Doğrudan sınama: W₀₀'ı 1 + h yap. Z₀₀ 1·h, Z₁₀ 3·h artar. Kayıp 0,5h + 2,5·3h = 8h değişir. Türev 8; formülle aynı.

Maliyet de bu örnekten okunur. İleri geçişteki XWᵀ yaklaşık 2·N·D_in·D_out kayan nokta işlemi tutar. Geri geçişte iki matris çarpımı vardır: GᵀX ve GW. Her biri aynı büyüklüktedir; geri geçiş ileri geçişin yaklaşık iki katı iş yapar. İlk katmanda X veridir, ∂L/∂X hesaplanmaz. dW için X gerektiğinden ileri geçişte her katmanın girdisi saklanır. Bu aktivasyonlar batch boyutu ve derinlikle doğrusal büyür.

## 25 satırda katman

Kod, elle örneğin aynısıdır ve dW'yi merkezi farkla da hesaplar.

```python
import numpy as np
class Linear:
    def __init__(self, W, b): self.W, self.b = W, b
    def forward(self, X):
        self.X = X
        return X @ self.W.T + self.b      # b, N satıra broadcast edilir
    def backward(self, G):                # G = dL/dY: (N, D_out)
        self.dW = G.T @ self.X            # (D_out, N) @ (N, D_in)
        self.db = G.sum(axis=0)           # batch ekseninde topla
        return G @ self.W                 # dX: (N, D_in)

X, T = np.array([[1., 2.], [3., 4.]]), np.ones((2, 2))
lin = Linear(np.array([[1., 0.], [-1., 2.]]), np.array([0.5, -3.5]))
def kayip():
    A = np.maximum(lin.forward(X), 0.0)   # ReLU
    return 0.5 * np.sum((A - T) ** 2), A
L, A = kayip()
dX = lin.backward(np.where(A > 0, A - T, 0.0))   # ReLU maskesi
print("L =", L, " db =", lin.db.tolist(), " dX =", dX.tolist())
print("dW         =", lin.dW.tolist())
h, g = 1e-6, np.zeros((2, 2))             # merkezi fark
for i in np.ndindex(2, 2):
    e = lin.W[i]; lin.W[i] = e + h; fp = kayip()[0]
    lin.W[i] = e - h; fm = kayip()[0]; lin.W[i] = e; g[i] = (fp - fm) / (2 * h)
print("sayısal dW =", np.round(g, 6).tolist())
```

Çıktı:

```
L = 3.875  db = [3.0, 0.5]  dX = [[0.5, 0.0], [2.0, 1.0]]
dW         = [[8.0, 11.0], [1.5, 2.0]]
sayısal dW = [[8.0, 11.0], [1.5, 2.0]]
```

Tam dosya (iki katmanlı ağ, Jacobian kurulumu ve bellek hesabı) ders 6'dadır; Kaynaklar'a bak.

## Makinede ne çıktı

Ölçümler RTX 5070 Ti'li makinede, ama CPU'da alındı: Python 3.12, NumPy 2.5.5, float64, merkezi fark (h = 10⁻⁶). GPU kullanılmadı. Linear, ReLU, Linear ağında (N = 5, 4 → 6 → 3) dört parametrenin göreli hatası 10⁻¹⁰ mertebesinde çıktı. Merkezi farkın kesme hatası h² ile orantılıdır; yani 10⁻¹² mertebesindedir. Baskın olan yuvarlama hatasıdır: yaklaşık ε/h ≈ 10⁻¹⁶/10⁻⁶ = 10⁻¹⁰. Denetim float64 ile yapılır; float32'de h = 10⁻⁶ adımı yuvarlama gürültüsüne gömülür.

![Dört parametrenin sayısal gradyan hatası ve tam Jacobian ile W'nin bellek karşılaştırması](gorsel/4-olcum.png)
*En büyük göreli hata 1,75e-10 (l1.W); tam Jacobian 16,0 GiB, W 4,0 MiB.*

Küçük örnekte (N = 3, D_in = 4, D_out = 2) tam Jacobian şekli (6, 12) çıktı ve I_N ⊗ W ile farkı 3,18e-11 oldu. Jᵀv ile GW aynı sonucu verdi. İlki 16 GiB'lık matris ister, ikincisi yalnız W'yi kullanır. Formüllerin doğruluğu bu iki denetimle, indis türetmesine ek olarak, sayıyla da gösterilmiş oldu.

## Şekil denetimini geçen üç hata

1. Belirti: dW şekli (D_in, D_out) çıkıyor. Neden: `G.T @ X` yerine `X.T @ G`. D_in = D_out ise şekil denetimi geçer, ağırlıklar gradyanın devriğiyle güncellenir. Düzeltme: sonucu `W.shape` ile karşılaştır, sayısal gradyan denetimi yap.
2. Belirti: db şekli (N,) çıkıyor. Neden: yanlış eksende toplama (`axis=1`). N = D_out ise fark edilmez. Düzeltme: batch ekseni her zaman 0: `G.sum(axis=0)`.
3. Belirti: gradyan N kat küçük. Neden: 1/N çarpanı hem kayıpta hem katmanlarda uygulandı. Düzeltme: ortalamayı yalnız kaybın gradyanında bir kez uygula.

## Özet

- Geri geçiş Jacobian'ı kurmaz; Jᵀv'yi doğrudan matris çarpımıyla verir: dW = GᵀX, db = Σₙ Gₙ,:, dX = GW.
- Gradyanın şekli değişkenin şekliyle aynıdır; şekil eşleme denetimdir, ispat değildir.
- İleri geçişte kopyalama (broadcast) varsa geri geçişte aynı eksende toplama vardır.

## Kaynaklar

- [Neural Networks: Zero to Hero (Karpathy)](https://karpathy.ai/zero-to-hero.html): "Building makemore Part 4: Becoming a Backprop Ninja" videosu. [Video listesi](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ).
- [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/): "Gradients and initialization".
- [Deep Learning (Goodfellow, Bengio, Courville)](https://www.deeplearningbook.org/): Bölüm 6, geri yayılım.
- [CMU 10-414/714 Deep Learning Systems](https://dlsyscourse.org/): otomatik türev dersleri.
- [Dive into Deep Learning](https://d2l.ai/): Multilayer Perceptrons, "Backpropagation". Ağırlık şekli (D_in, D_out) olduğundan formüller buradakilerin devriğidir.
- Tam kod ve ders metni: [ml-yol-haritasi deposu](https://github.com/rose-omer/ml-yol-haritasi), `asama-3/lessons/0006-…`.

---

## Yayımlamadan önce (yazının parçası değil)

1. Kendi cümlelerinle düzelt: "Skaler motor doğrudur ama yavaştır" bölümü ve kanca. Kendi katmanını yazarken karşılaştığın şekil hatasını anlat.
2. Kendi ölçümünü ekle: skaler motor ile NumPy katmanının aynı boyutta (N = 64, 1024 × 1024) süre farkı. Derste bu süre yok.
3. Kontrol et: ölçüm CPU'da alındı. Depo bağlantısı `git remote`'tan alındı; dal adı yazılmadı.
