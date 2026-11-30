Başlık: Softmax ve çapraz entropinin gradyanı neden yalnız p − y
Alt başlık: Softmax'ın 3 × 3'lük Jacobian'ı ile çapraz entropinin 1/p bölmeleri birleşince tek satırlık sonuç kalır; ve bu sadelik NaN'ı da önler.
Etiketler: Deep Learning, Backpropagation, Softmax, Cross Entropy, NumPy
Kaynak dersler: Ders 3 (lessons/0003-kayip-fonksiyonlari.html), Ders 7 (lessons/0007-softmax-capraz-entropi-gradyani.html)
Kelime sayısı: yaklaşık 1407 (kod ve çıktı dahil; yalnız anlatım 1208; künye, Kaynaklar ve son not hariç)

---

# Softmax ve çapraz entropinin gradyanı neden yalnız p − y

Softmax'ın türevi 3 × 3'lük bir tablodur. Çapraz entropinin türevinde her yerde 1/pᵢ bölmesi vardır. İki karmaşık fonksiyon birleşince hepsi sadeleşir ve geriye tek satır kalır: ∂L/∂z = p − y. Tahmin eksi hedef.

![z = (2; 1; 0,1) için olasılık p, hedef y ve gradyan p − y çubukları](gorsel/1-kapak.png)
*Doğru sınıfın gradyanı negatiftir; yanlış sınıfların gradyanı pozitiftir; üç sayının toplamı 0'dır.*

## Ayrı türetirsen NaN alırsın

Her sınıflandırma ağının geri geçişi aynı yerden başlar: logit'lere (logit) göre kaybın gradyanı. Bu gradyan, ağın geri kalanına giden bütün öğrenme sinyalidir. Katman sayısı ne olursa olsun geri geçiş buradan başlar.

Softmax ve çapraz entropiyi (cross-entropy) ayrı ayrı türetip zincirleyebilirsin. İki sorun çıkar.

- Kalabalık: C sınıf için C × C Jacobian ve her yerde 1/pᵢ.
- Kırılganlık: pᵢ çok küçülünce 1/pᵢ taşar.

Bir örnek: z = (−1000, 0), doğru sınıf 0. exp(−1000) alttan taşar ve 0 olur; p = (0, 1). Kaybın p'ye türevi −1/0 = −∞ çıkar. Jacobian elemanı p₀(1 − p₀) = 0'dır. Çarpım −∞ · 0 = NaN verir. Birleşik formül hiç bölme içermez. Aynı girdide p − y = (−1, 1) çıkar ve kayıp 1000 olur. PyTorch kaybı `log_softmax` ile `nll_loss` birleşimi olarak hesaplar; ara adımda p ve 1/p bölmesi hiç oluşmaz.

İkinci sorun öğrenme sinyalidir. Sigmoid çıktısına MSE uygularsan ∂L/∂z = (p − y)·p(1 − p) olur. Model çok yanlış ve eminse (y = 1, z = −10) p(1 − p) ≈ 4,5·10⁻⁵ çarpanı gradyanı yok eder. Çapraz entropi bu çarpanı sadeleştirir. Yanlış olduğunda en çok öğrenir.

## Tablonun satır toplamı sıfırdır

Softmax C sayı alır ve C olasılık verir: pᵢ = e^zᵢ / S, S = Σ e^zₖ. Çıktılar pozitiftir ve toplamları 1'dir. Her logit'e aynı c eklenirse çıktı değişmez; e^c pay ve paydadan sadeleşir. Ölçekleme ise sonucu değiştirir. z = (2; 1; 0,1) için softmax(z/T): T = 0,5 iken (0,864; 0,117; 0,019), T = 1 iken (0,659; 0,242; 0,099), T = 2 iken (0,502; 0,304; 0,194).

Her çıktı her girdiye bağlıdır. Bir logit'i büyütürsen o sınıfın olasılığı artar; toplam 1 kaldığı için diğerleri azalır. Bu duyarlılık tablosu C × C'lik bir matristir. Şekil z = (2; 1; 0,1) için tabloyu gösterir. Köşegen pozitiftir: kendi logit'ini artırmak kendi olasılığını artırır. Köşegen dışı negatiftir. İki sınıfta softmax sigmoid'e iner: p₁ = σ(z₁ − z₀); yalnız logit farkı önemlidir. Her satırın toplamı 0'dır; çünkü bütün logit'ler birlikte artarsa p değişmez.

![z = (2; 1; 0,1) için softmax Jacobian'ı: köşegen pozitif, köşegen dışı negatif, satır toplamı 0](gorsel/2-sezgi.png)
*J = diag(p) − ppᵀ simetriktir ve J·1 = 0 olur.*

Kayıp ise doğru sınıfa verilen olasılığın −ln'idir. Olasılık 1'e yakınsa kayıp 0'a yakındır; 0'a yakınsa kayıp sonsuza gider. Birleşince gradyan tahmin eksi hedeftir. Doğru sınıfta negatiftir: o logit'i artırmak kaybı azaltır. Yanlış sınıflarda pozitiftir. Eğitim gradyanın tersine gider; doğru logit artar, yanlışlar azalır. Hata ne kadar büyükse itme o kadar güçlüdür. Doğru sınıfa p = 1 verirsen gradyan sıfır olur.

## Dört adımda sadeleşir

1. Softmax Jacobian'ı. Bölüm türevi kuralıyla i = j için ∂pᵢ/∂zᵢ = pᵢ(1 − pᵢ); i ≠ j için ∂pᵢ/∂zⱼ = −pᵢpⱼ. Tek formül: pᵢ(δᵢⱼ − pⱼ). Matris biçimi: diag(p) − ppᵀ.
2. Kaybın p'ye türevi. L = −Σ yᵢ ln pᵢ olduğundan ∂L/∂pᵢ = −yᵢ/pᵢ.
3. Zincir kuralı. ∂L/∂zⱼ = Σᵢ (∂L/∂pᵢ)(∂pᵢ/∂zⱼ). i = j terimi −yⱼ(1 − pⱼ) olur. i ≠ j terimleri pⱼ Σ yᵢ = pⱼ(1 − yⱼ) olur; çünkü Σ yᵢ = 1.
4. Topla: −yⱼ + yⱼpⱼ + pⱼ − pⱼyⱼ = pⱼ − yⱼ. 1/pᵢ bölmeleri pᵢ çarpanıyla sadeleşti.

Kısa yol da var. Log-olasılık ln pₖ = zₖ − ln S olur; ln S, log-sum-exp'tir. Çapraz entropi L = −ln p_c = ln S − z_c olur. Σ yᵢ = 1 olduğundan genel hâlde L = −Σ yᵢ zᵢ + ln S. Türev: −yⱼ + pⱼ. Bu türetme Σ yᵢ = 1 varsayar; toplam 1 değilse sonuç pⱼ Σ yᵢ − yⱼ olur.

Gradyan sınırlıdır. One-hot y için her bileşen [−1, 1] aralığındadır ve ‖p − y‖ ≤ √2 olur. Logit ne kadar büyük olursa olsun gradyan patlamaz. Başlangıç için bir sağlama testi de çıkar: bütün logit'ler eşitse p = 1/C ve kayıp ln C olur. 10 sınıflı bir ağın çıkış logit'leri küçükse ilk kayıp yaklaşık 2,303 olmalıdır.

İki not. Batch'te ortalama kayıp için G = (P − Y)/N olur; 1/N yalnız burada, bir kez uygulanır. Sigmoid ile ikili çapraz entropide de sonuç aynı biçimdedir. ∂L/∂p = (p − y)/(p(1 − p)) ve σ'(z) = p(1 − p) olduğundan çarpım ∂L/∂z = σ(z) − y verir.

![Softmax ve çapraz entropinin gradyanının dört adımda türetilmesi](gorsel/3-turetme.png)
*Çarpımlardaki yⱼpⱼ terimleri birbirini götürür ve p − y kalır.*

## Elle örnek: üç sınıf

z = (2; 1; 0,1), doğru sınıf 1: y = (1, 0, 0).

- Üstel değerler: e² = 7,389056; e¹ = 2,718282; e^0,1 = 1,105171. Toplam S = 11,212509.
- Softmax: p = (0,659001; 0,242433; 0,098566). Toplam 1.
- Kayıp: L = −ln 0,659001 = 0,417030.
- Gradyan: p − y = (−0,340999; 0,242433; 0,098566). Toplam 0.

Aynı sonucu Jacobian yolundan da bul. ∂L/∂p = −y/p = (−1,51745; 0; 0). J simetriktir; sonuç J'nin ilk sütununun −1,51745 katıdır. İlk sütun (0,224719; −0,159764; −0,064955). Çarpım (−0,340999; 0,242433; 0,098566) verir. Aynı vektör. Birleşik formül J'yi kurmadan bu sonucu verir. Hesap tek vektör çıkarmaktan ibarettir.

Batch için ikinci örnek: z = (0,5; 2,5; −1), doğru sınıf 2. p = (0,116115; 0,857977; 0,025909) ve kayıp 0,153178. Ortalama kayıp L = (0,417030 + 0,153178)/2 = 0,285104. Gradyan G = (P − Y)/N: örnek 1 için (−0,170499; 0,121216; 0,049283), örnek 2 için (0,058057; −0,071012; 0,012954).

## Yirmi üç satırda sınama

Kod Jacobian yolunu, birleşik formülü ve sayısal gradyanı karşılaştırır. Sonda z = (−1000, 0) için saf yol ve p − y yolu yan yana çalışır.

```python
import numpy as np

def log_softmax(z):
    z = z - z.max()                       # kaydırma: sonucu değiştirmez
    return z - np.log(np.exp(z).sum())
def softmax(z): return np.exp(log_softmax(z))
def kayip(z, y): return -(y * log_softmax(z)).sum()

z, y = np.array([2.0, 1.0, 0.1]), np.array([1.0, 0.0, 0.0])
p = softmax(z)
J = np.diag(p) - np.outer(p, p)           # softmax Jacobian'ı
sayisal = [(kayip(z + h, y) - kayip(z - h, y)) / 2e-6 for h in 1e-6 * np.eye(3)]
print("L            =", kayip(z, y))
print("p - y        =", np.round(p - y, 6))
print("J^T (-y/p)   =", np.round(J.T @ (-y / p), 6))
print("sayısal      =", np.round(sayisal, 6))
print("J @ 1 = 0 mı  :", np.allclose(J @ np.ones(3), 0))

zk, yk = np.array([-1000.0, 0.0]), np.array([1.0, 0.0])
with np.errstate(all="ignore"):
    e = np.exp(zk); pk = e / e.sum()      # exp(-1000) = 0
    print("saf yol      :", (np.diag(pk) - np.outer(pk, pk)).T @ (-yk / pk))
print("p - y yolu   :", softmax(zk) - yk, " L =", kayip(zk, yk))
```

Çıktı:

```
L            = 0.41703001627783354
p - y        = [-0.340999  0.242433  0.098566]
J^T (-y/p)   = [-0.340999  0.242433  0.098566]
sayısal      = [-0.340999  0.242433  0.098566]
J @ 1 = 0 mı  : True
saf yol      : [nan nan]
p - y yolu   : [-1.  1.]  L = 1000.0
```

## Makinede ne çıktı

Ölçümler RTX 5070 Ti'li makinede, ama CPU'da alındı: Python 3.12, NumPy 2.5.5; GPU kullanılmadı. Türetilen Jacobian ile sayısal Jacobian arasındaki en büyük fark 7,94e-11 çıktı. Saf yolda NaN çıkan girdide p − y yolu (−1, 1) verdi. Kayıp 1000'dir: doğru sınıfın logit'i diğerinden 1000 geridedir ve `log_softmax` bunu −∞ üretmeden hesaplar. Üç yol (p − y, Jᵀv ve sayısal gradyan) üç basamaktan fazla aynı sayıları verdi. Batch gradyanında her satır 1/2 ile ölçeklendi ve sayısal gradyan bunu doğruladı. Hedef etiketleri yumuşatılmış olsa da (Σ yᵢ = 1 kaldığı sürece) aynı formül geçerlidir.

![Doğru etiket y = 1 iken çapraz entropi ve sigmoid + MSE gradyanının logit'e göre eğrisi](gorsel/4-olcum.png)
*Çapraz entropi yanlış tahminde −1'e yaklaşır; sigmoid + MSE z ≪ 0 bölgesinde sıfıra gider.*

Aynı sadelik öğrenme sinyalini de korur. z = −10 ve y = 1 için çapraz entropi gradyanı −0,999955'tir. Sigmoid + MSE gradyanı −4,539e-05'tir; doygunluk onu öldürür.

## Sessizce bozan üç hata

1. Belirti: kayıp yavaş düşüyor, olasılıklar düzleşiyor, hata yok. Neden: modelin sonuna `softmax` konmuş ve `nn.CrossEntropyLoss` ile birlikte kullanılmış; softmax iki kez uygulandı. Düzeltme: kayba ham logit ver; softmax'ı yalnız çıkarımda ve olasılık göstermek için uygula. `CrossEntropyLoss` içinde zaten log-softmax vardır.
2. Belirti: kayıp `nan`. Neden: `np.log(softmax(z))`; p = 0 olunca `-inf` çıktı. Düzeltme: `log_softmax` kullan (log-sum-exp).
3. Belirti: gradyan yanlış, hedef toplamı 1 değil. Neden: Σ y ≠ 1 iken p − y kullanıldı. Gerçek gradyan p·Σ y − y'dir. Düzeltme: hedefi normalleştir; çok etiketli görevde sigmoid ve ikili çapraz entropi kullan.

## Özet

- Softmax ve çapraz entropi birleşince ∂L/∂z = p − y olur; batch ortalamasında (P − Y)/N.
- Birleşik formül bölme içermez: z = (−1000, 0) için saf yol NaN verir, p − y yolu (−1, 1).
- Aynı biçim sigmoid ve ikili çapraz entropi için de geçerlidir: σ(z) − y.

## Kaynaklar

- [Understanding Deep Learning (Prince)](https://udlbook.github.io/udlbook/): Bölüm 5, kayıp fonksiyonları; çok sınıflı çapraz entropi.
- [Deep Learning (Goodfellow, Bengio, Courville)](https://www.deeplearningbook.org/): Bölüm 3, Bölüm 4 (softmax taşma ve alt taşma), Bölüm 6 (softmax çıkış birimleri).
- [Dive into Deep Learning](https://d2l.ai/): 3.1 "Softmax Regression".
- [Neural Networks: Zero to Hero (Karpathy)](https://karpathy.ai/zero-to-hero.html): makemore videoları, "Becoming a Backprop Ninja". [Video listesi](https://www.youtube.com/playlist?list=PLAqhIrjkxbuWI23v9cThsA9GvCAUhRvKZ).
- Tam kod ve ders metinleri: [ml-yol-haritasi deposu](https://github.com/rose-omer/ml-yol-haritasi), `asama-3/lessons/0003-…` ve `0007-…`.

---

## Yayımlamadan önce (yazının parçası değil)

1. Kendi cümlelerinle düzelt: "Tablonun satır toplamı sıfırdır" bölümü. Softmax'ı ilk öğrendiğinde neyin yanlış anlaşıldığını kendi deneyimle anlat.
2. Kendi ölçümünü ekle: PyTorch'ta `F.cross_entropy` gradyanını (`logits.grad`) `softmax(z) − y` ile karşılaştır; ya da float32'de saf yolun NaN verdiği ilk logit ölçeğini bul. Derste float32 için z = (0, 200, 100) örneği ve bu iki ölçüm yoktur.
3. Kontrol et: Ders 3'ten yalnız softmax ve log-softmax özellikleri alındı; MSE, KL ve etiket yumuşatma bu yazıya sığmadı, ayrı yazı olabilir. Ölçümler CPU'da alındı. Depo bağlantısı `git remote`'tan alındı.
