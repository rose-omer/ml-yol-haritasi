# Derin Öğrenme 3.6 — PyTorch ve eğitim pratiği: tensör, eğitim döngüsü, AMP, DDP ve yeniden üretilebilirlik

Derin Öğrenme Türkçe · Aşama 3 · Ders 3.6 · Okuma süresi: yaklaşık 174 dk

**Bu dersin sonunda:**

- Bir tensörün depo, şekil, adım ve ofsetini yazar, view ile kopya farkını adım koşuluyla açıklar, özel bir autograd.Function yazıp gradcheck ile doğrularsın.
- nn.Module'ün parametre, buffer ve alt modülleri nasıl kaydettiğini açıklar, DataLoader argümanlarını sayarsın; kontrol noktasından devam eden bir eğitim ve doğrulama döngüsünü sıfırdan yazarsın.
- Öğrenmeyen bir ağı başlangıç kaybı, tek batch ezberi, gradyan normu, güncelleme/ağırlık oranı ve ölü birim oranıyla sırayla denetlersin.
- float32, float16 ve bfloat16'nın bit düzenini ve sınırlarını elle hesaplar, kayıp ölçeklemeyi sayıyla gösterir, autocast ve GradScaler ile döngü yazarsın.
- Darboğazı ölçerek bulur, channels\_last, pin\_memory ve torch.compile'ın ne zaman işe yaradığını açıklarsın.
- DDP iskeletini torchrun ile yazar, etkin batch boyutunu ve öğrenme oranını hesaplarsın; rastgelelik kaynaklarını sabitler, çok tohumla ortalama ± standart sapma raporlarsın.

## Bu derste

- Konu 1: PyTorch tensörü ve autograd iç yapısı
- Konu 2: nn.Module, DataLoader ve eğitim döngüsü
- Konu 3: Eğitim reçetesi ve hata ayıklama
- Konu 4: Karışık duyarlık (AMP)
- Konu 5: Performans: profil çıkarma, bellek biçimi, torch.compile
- Konu 6: Çok GPU'lu eğitim: DDP
- Konu 7: Deney takibi ve yeniden üretilebilirlik

## Konu 1: PyTorch tensörü ve autograd iç yapısı

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 3.2).** `Value` sınıfında gradyanlar neden `=` ile değil `+=` ile yazılır?

**Soru 2 (Ders 3.2).** Vektör-Jacobian çarpımı (VJP) nedir ve Jacobian'ın tamamı neden kurulmaz?

**Soru 3 (Ders 3.1).** Ters mod otomatik türev, skaler kayıp için ileri moddan neden ucuzdur?

### Neden gerekli

**Not.** Bu dersteki PyTorch kodu PyTorch 2.15.0 (yalnız CPU, Windows) ile çalıştırıldı; aşağıdaki çıktı gerçek çıktıdır. Hata mesajları ve `grad_fn` adları da bu sürümde ayrıca denendi. CUDA ile CPU karışınca çıkan cihaz hataları RTX 5070 Ti'de (PyTorch 2.15, CUDA 13.2) ayrıca denendi (bölüm 1b). Tensör depo adreslerini yazmadım: her çalıştırmada değişir.

PyTorch'u "NumPy ama GPU'da ve türevli" diye kullanabilirsin. Ama üç hata sınıfı bu görüşle açıklanmaz:

- **Sessiz kopya ve sessiz paylaşım.** `x.t()` kopya değildir; `view` ile yazdığın değer başka bir tensörde de değişir. Bazen de `reshape` sana sessizce kopya verir ve beklediğin yazma gerçekleşmez.
- **"one of the variables needed for gradient computation has been modified by an inplace operation".** Bu hata mesajı sürüm sayacını bilmeden anlaşılmaz.
- **Gradyan birikimi.** `zero_grad()` unutulduğunda eğitim neden bozulur? `.grad`'ın toplanması bir tasarım kararıdır; nedenini bilirsen gradyan biriktirme (accumulation, Konu 6) için de kullanırsın.

Ayrıca `autograd.Function` yazmayı bilmek, PyTorch'un bilmediği bir işlemi (özel bir CUDA çekirdeği, sayısal kararlı bir fonksiyon, bir yuvarlama işlemi) eğitime sokmanın yoludur.

### Sezgi

#### Tensör = depo + bir bakış açısı

Bir tensörün verisi tek boyutlu, düz bir bellek dizisidir: depo (storage). Tensör nesnesi bu diziye bakan bir pencere tarif eder:

- **shape:** her eksenin uzunluğu.
- **stride (adım):** bir eksende indeksi 1 artırınca depoda kaç *eleman* ilerlendiği. (NumPy adımı bayt cinsinden verir; PyTorch eleman cinsinden.)
- **storage\_offset:** tensörün ilk elemanının depodaki yeri.
- dtype ve device.

Transpoze, dilimleme ve `expand` yalnız bu üç sayıyı değiştirir. Veri kopyalanmaz. Şekil 1, aynı depoya iki farklı bakışı gösterir.

![Aynı depoya iki bakış: x ve x.t()](gorsel/k1-sek-01.png)

*Şekil 1. Hücre içi sayılar depodaki adreslerdir; renk hangi satıra ait olduğunu gösterir. x.t() depoyu kopyalamaz; yalnız şekil (4, 3) ve adım (1, 4) olur. Transpozede aynı renkler dikey dizilir: adres sırası artık bitişik değil.*

Şekil 2 dört dilimin depoda hangi hücrelere dokunduğunu gösterir. `expand` bütün satırlar için aynı hücrelere dokunur (adım 0).

![Dilimlerin depoda dokunduğu hücreler](gorsel/k1-sek-02.png)

*Şekil 2. Dilimin depoda dokunduğu hücreler (turuncu). Hiçbiri veri kopyalamaz: yalnız ofset, adım ve uzunluk değişir. Son satırda expand: depo 3 elemanlıdır; adım 0 olduğundan iki satır aynı hücreleri okur.*

#### Autograd = ileri geçişte kaydedilen bir fiş

Gradyan isteyen bir tensörle işlem yapınca PyTorch, işlemin sonucuna bir `grad_fn` (geri geçiş düğümü) iliştirir. Düğüm, geri geçişte gereken tensörleri saklar ve girdilerinin düğümlerine işaret eder. İleri geçişin sonunda elinde, sonuçtan girdilere giden bir zincir (graf) vardır. `backward()` bu zinciri tersten yürür. Graf *her ileri geçişte yeniden kurulur* (dinamik graf); bu yüzden Python `if` ve `for` kullanabilirsin.

![z=w·x+b, L=z² grafı: ileri değerler ve geri gradyanlar](gorsel/k1-sek-03.png)

*Şekil 3. Kodun 4. bölümündeki graf. İleri geçişte her düğüm bir grad\_fn olur; geri geçişte L̄ = 1 tohumdan başlayıp her düğümde yerel türevle çarpılır. Kodda x gradyan istemez; bu yüzden x.grad = None. w ve b yaprak; .grad'leri 28 ve 14.*

### Matematik: adım adım

#### 1. Adres formülü ve view koşulu

Simgeler: *k* boyut sayısı, *n*₁, …, *n*ₖ eksen uzunlukları, *s*₁, …, *s*ₖ adımlar, *o* ofset, *i*₁, …, *i*ₖ bir elemanın indeksleri.

![Formül: \text{adres}(i_1,\dots,i_k) = o + \sum_{j=1}^{k} i_j\,s_j](gorsel/k1-form-01.png)

![Türetme kartı: 1. Adres formülü ve view koşulu](gorsel/k1-tur-01.png)

*Türetme kartı: Adres formülü ve view koşulu (adımlar numaralı).*

**view hangi durumda mümkün?** `view(yeni şekil)`, depoyu kopyalamadan yalnız şekil ve adımı yeniden yazar. Bu her zaman mümkün değildir. İki bitişik ekseni (*n*ⱼ, *s*ⱼ) ve (*n*ⱼ₊₁, *s*ⱼ₊₁) tek eksene birleştirmek istiyoruz; birleşik eksen *n*ⱼ*n*ⱼ₊₁ uzunluğunda ve adımı *s*ⱼ₊₁ olmalı.

![Türetme kartı: 1. Adres formülü ve view koşulu](gorsel/k1-tur-02.png)

*Türetme kartı: Adres formülü ve view koşulu (adımlar numaralı, sonuç kutusu en altta).*

#### 1b. dtype ve device

**dtype** her elemanın türünü ve bayt boyutunu belirler. Bellek = eleman sayısı × `element_size()`. Örnek: 12 elemanlı float32 tensör 12·4 = 48 bayt; aynısı float16 ile 24 bayt; int64 ile 96 bayt.

- Python `int` listesi `int64`, Python `float` listesi `float32` (varsayılan) verir.
- **Tür yükseltme (type promotion):** iki tensör farklı türdeyse sonuç "daha geniş" türdedir: `int64 + float32 → float32`, `float16 + float32 → float32`, `float32 + float64 → float64`. Python sayısı (ör. `x * 2.5`) aynı kategorideki tensör türünü büyütmez: float32 tensör float32 kalır. `int` tensör `/ 2` gerçek bölmedir ve float32 verir.
- `t.to(torch.float16)` ya da `t.half()` *yeni bir depo* kurar (kopya); tür değişiminde view olmaz.
- **device:** tensörün yaşadığı yer (`cpu`, `cuda:0`). İki tensör farklı cihazdaysa işlem `RuntimeError` verir. CUDA ile CPU karışınca (PyTorch 2.15, CUDA 13.2, RTX 5070 Ti ile denendi) iki biçim görülür. Eleman bazlı işlemde: `Expected all tensors to be on the same device, but found at least two devices, cuda:0 and cpu!` Matris çarpımı, `Linear`, kayıp ve `torch.cat` içinde: `Expected all tensors to be on the same device, but got mat1 is on cpu, different from other tensors on cuda:0 (when checking argument in method wrapper_CUDA_addmm)` (`mat1` ve `wrapper_CUDA_addmm` işleme göre değişir). Tek istisna: 0 boyutlu (skaler) CPU tensörü, CUDA tensörle işleme girebilir. Ayrıca `cuda_tensör.numpy()` `TypeError` verir ("Use Tensor.cpu() to copy the tensor to host memory first"). `t.to("cuda")` veriyi cihazlar arası kopyalar ve yeni tensör döndürür; tensör zaten oradaysa kendisini döndürür.

#### 2. Geri geçiş motoru

Simgeler: *L* skaler kayıp, her düğüm *v*ᵢ = *f*ᵢ(girdiler). Ters mod otomatik türev (Ders 3.1, 3.2): her düğümde *v̄*ᵢ = ∂*L*/∂*v*ᵢ ("adjoint") hesaplanır.

![Türetme kartı: 2. Geri geçiş motoru](gorsel/k1-tur-03.png)

*Türetme kartı: Geri geçiş motoru (adımlar numaralı, sonuç kutusu en altta).*

#### 3. Sürüm sayacı: yerinde işlem neden tehlikeli?

Geri geçiş için bazı düğümler tensör *değerlerini* saklar. Örneğin *y* = *e*ˣ için *dy*/*dx* = *e*ˣ = *y*: düğüm çıktının kendisini saklar. *y* = *x*₁*x*₂ için ∂*y*/∂*x*₁ = *x*₂: çarpma girdileri saklar. Saklanan tensör sonradan yerinde değiştirilirse geri geçiş yanlış sayı üretirdi.

1. Her tensör (ve onun view'ları, `detach()` ürünü) bir *sürüm sayacı* paylaşır. Her yerinde işlem (`add_`, `mul_`, `x[i]=...`) sayacı 1 artırır.
2. Düğüm tensörü saklarken o anki sürümü de saklar.
3. Geri geçişte saklanan tensör açılırken (unpack) sayaç karşılaştırılır. Fark varsa hata atılır.

Her yerinde işlem hata vermez. Değiştirilen tensör geri geçişte kullanılmıyorsa (ör. *y* = 2*x*, sonra `y.add_(1)`; çarpma sabit 2'yi, toplama hiçbir şeyi saklamaz) sorun yoktur. Hata yalnız saklanan bir değer değişince çıkar. Gradyan isteyen *yaprak* tensöre, grad modu açıkken yerinde işlem uygulamak her zaman hata verir; eniyileyici ağırlık güncellemesini bu yüzden `torch.no_grad()` altında yapar.

![Sürüm sayacı: kayıtlı sürüm ile şimdiki sürüm uyuşmayınca hata](gorsel/k1-sek-04.png)

*Şekil 4. Sürüm sayacı zaman çizgisi. exp, geri geçiş için çıktıyı saklar ve o anki sürümü (0) kaydeder. add\_ sayacı 1 yapar. backward saklanan tensörü açarken iki sayı uyuşmaz ve hata atılır.*

#### 4. no\_grad, detach, inference\_mode

![Tablo](gorsel/k1-tab-01.png)

`model.eval()` bu araçların hiçbirini yapmaz: yalnız dropout ve BatchNorm gibi katmanların davranışını değiştirir (Konu 2). Doğrulamada ikisi birden gerekir: `model.eval()` ve `torch.no_grad()`.

`inference_mode` satırının dayanağı resmî belgedir: "Compared to `no_grad`, it removes additional overhead by disabling view tracking and version counter bumps" ve bu kipte üretilen tensörler autograd'ın kaydettiği işlemlerde kullanılamaz. Bu makinede (PyTorch 2.15) ölçüldü: inference tensöründe `y._version` okumak `RuntimeError: Inference tensors do not track version counter.` verir; onu `backward` gerektiren bir işleme sokmak `RuntimeError: Inference tensors cannot be saved for backward.` verir (mesajın devamı: `clone()` al ya da `no_grad` kullan). `no_grad` altında üretilen tensör ise normal tensördür: `is_inference()` `False`, `_version` 0.

#### 5. Özel autograd.Function ve gradcheck

PyTorch'un bilmediği bir işlem için ileri ve geri geçişi sen yazarsın. Belgeye göre (PyTorch 2.0 ve sonrası) önerilen biçim: `forward` (ctx'siz), `setup_context`, `backward`; hepsi `@staticmethod`; kullanım `Fonksiyon.apply(...)`.

1. `forward(girdiler)`: ileri hesabı yapar.
2. `setup_context(ctx, inputs, output)`: geri geçişte gerekenleri `ctx.save_for_backward(...)` ile (tensörler) ya da `ctx.sayi = ...` ile (tensör olmayanlar) saklar.
3. `backward(ctx, *grad_ciktilar)`: çıktı gradyanlarını alır, **her ileri girdisi için bir gradyan** döndürür; tensör olmayan ya da gradyan istemeyen girdi için `None`.

Örnek: *y* = *x*². Eleman bazlı olduğundan Jacobian köşegen: diag(2*x*). VJP: *x̄* = *ȳ*⊙2*x*. *k* çarpanlı *y* = *kx*² için *x̄* = 2*k* *x*⊙*ȳ*, *k* sayı olduğundan onun için `None`.

**gradcheck.** Yazdığın `backward`'ı sayısal türevle denetler. Girdinin her *j* bileşeni için merkezi fark `J_(·j)^(sayısal) ≈ (f(x + εe_j) − f(x − εe_j))/2ε` (Ders 3.1) hesaplanır ve çözümsel Jacobian ile karşılaştırılır. Koşul eleman başına: `|J^(çözümsel) − J^(sayısal)| ≤ atol + rtol|J^(sayısal)|`. Varsayılanlar (belge): `eps=1e-6`, `atol=1e-5`, `rtol=1e-3`.

![Türetme kartı: 5. Özel autograd.Function ve gradcheck](gorsel/k1-tur-04.png)

*Türetme kartı: Özel autograd.Function ve gradcheck (adımlar numaralı, sonuç kutusu en altta).*

#### 6. Dispatcher'a kısa bakış

`torch.add(a, b)` doğrudan bir toplama çekirdeği çalıştırmaz. İşlem bir *operatör* olarak (ör. `aten::add.Tensor`) dispatcher'a gider. Dispatcher, girdi tensörlerinin taşıdığı *dispatch anahtarları* kümesine (CPU ya da CUDA, autograd, autocast ve benzerleri) bakar ve en yüksek öncelikli anahtarın çekirdeğini çağırır. Autograd katmanı önce çalışır: grafa düğüm ekler, gereken tensörleri saklar ve işlemi bir alt katmana (gerçek hesabı yapan CPU ya da CUDA çekirdeği) yeniden gönderir. `no_grad` bu katmanın kayıt yapmasını kapatır. Karışık duyarlık (Konu 4) ve diğer özellikler de aynı mekanizmaya ayrı katmanlar olarak takılır. dtype seçimi ayrı bir adımdır: backend çekirdeği içinde dtype'a göre dallanılır. (Ayrıntı: ezyang'ın PyTorch internals yazısı. 2019 tarihli yazı eski yapıyı anlatır: önce autograd için "variable" dispatch'i, sonra cihaz ve düzene (layout) göre dinamik dispatch, en son çekirdek içinde dtype'a göre dallanma. Bugünkü dispatch anahtarı kümesi bu sırayı genelleştirir; autograd'ın backend'den önce çalışması değişmedi.)

![Dispatcher katmanları](gorsel/k1-sek-05.png)

*Şekil 5. Bir işlemin dispatcher içindeki yolu (kavramsal çizim). Her katman işini yapıp işlemi bir alt katmana yeniden gönderir; en altta gerçek hesabı backend çekirdeği yapar. no\_grad ve inference\_mode Autograd katmanındaki kaydı kapatır.*

### Elle örnek

#### Adres hesabı

*x* =`arange(12).reshape(3,4)`: depo (0, 1, 2, …, 11), *s* = (4, 1), *o* = 0. *t* = *x*ᵀ: *n* = (4, 3), *s* = (1, 4).

![Türetme kartı: Adres hesabı](gorsel/k1-tur-05.png)

*Türetme kartı: Adres hesabı (adımlar numaralı).*

#### Grafın geri geçişi

*w* = 3, *x* = 2, *b* = 1; *z* = *wx* + *b*; *L* = *z*². Ara düğüm *v* = *wx*.

![Türetme kartı: Grafın geri geçişi](gorsel/k1-tur-06.png)

*Türetme kartı: Grafın geri geçişi (adımlar numaralı).*

*y* = *x*·*x*, *x* = 3: `MulBackward0` iki girdi için de *x*'i verir. Katkılar toplanır: 3 + 3 = 6 = 2*x*. Döngüde zeroing yapmadan iki kez `(x*x).backward()` çağırırsan `x.grad` 6 sonra 12 olur.

#### gradcheck sayıları

*y* = *x*², *x* = 1,5, *ε* = 10⁻⁶: çözümsel 2*x* = 3,0. Sayısal: ((1,5 + 10⁻⁶)² − (1,5 − 10⁻⁶)²)/2·10⁻⁶ = 4·1,5·10⁻⁶/2·10⁻⁶ = 3,0. (Merkezi fark ikinci dereceden fonksiyonlar için tam doğrudur.) Fark 0, eşik içinde ⇒ `True`. `YanlisKare` için çözümsel 3*x* = 4,5 ve sayısal 3,0: fark 1,5 > 10⁻⁵ + 10⁻³·3 (kodda `YanlisKare` varsayılan `atol=1e-5` ile çağrılır) ⇒ `False`.

### Kod: PyTorch

Aşağıdaki dosya tek başına çalışır (yalnız `torch`). `tensor_autograd.py` olarak kaydet. CPU'da çalışır, GPU gerekmez.

```
import torch

# ======================= 1. depolama (storage), şekil, adım (stride) =======================
print("== 1. storage, shape, stride ==")
x = torch.arange(12, dtype=torch.float32).reshape(3, 4)        # 0..11, (3, 4) şeklinde

def ozet(ad, t):
    # shape: boyutlar; stride: her eksende 1 adım atınca depoda kaç ELEMAN ilerlenir; offset: başlangıç
    print(f"{ad:10s} shape={tuple(t.shape)} stride={t.stride()} offset={t.storage_offset()} bitişik={t.is_contiguous()}")

ozet("x", x)
ozet("x.t()", x.t())                       # transpoze: yalnız stride yer değiştirir, veri kopyalanmaz
ozet("x[1]", x[1])                         # 2. satır: offset 4
ozet("x[:, 1]", x[:, 1])                   # 2. sütun: stride 4 (satır atlar)
ozet("x[:, ::2]", x[:, ::2])               # her ikinci sütun: stride 2
ozet("expand", torch.tensor([1.0, 2.0, 3.0]).expand(2, 3))   # genişletme: stride 0 (aynı veri tekrar okunur)

# ======================= 2. view ve kopya =======================
print("== 2. view ve kopya ==")
t = x.t()
print("t, x ile aynı depoyu paylaşır:", t.untyped_storage().data_ptr() == x.untyped_storage().data_ptr())
v = x.view(2, 6)                           # view: yeni şekil/stride, AYNI depo
v[0, 0] = 100.0                            # view üzerinden yazmak x'i değiştirir
print("view üzerinden yazdım, x[0,0] =", x[0, 0].item())
x[0, 0] = 0.0                              # eski değere dön
try:
    t.view(12)                             # t'nin adımları tek eksene birleştirilemez
except RuntimeError:
    print("t.view(12) hata verdi: adımlar birleştirilemez")
r = t.reshape(12)                          # reshape: mümkünse view, değilse kopya (burada kopya)
print("reshape kopya yaptı mı:", r.untyped_storage().data_ptr() != x.untyped_storage().data_ptr())
c = t.contiguous()                         # bitişik düzene kopyalar
print("contiguous:", c.stride(), c.is_contiguous())
adres = t.storage_offset() + 2 * t.stride(0) + 1 * t.stride(1)   # t[2,1] için adres formülü
print("t[2,1] adresi:", adres, " değer:", t[2, 1].item(), " depodaki:", x.flatten()[adres].item())

# ======================= 3. dtype ve device =======================
print("== 3. dtype ve device ==")
a = torch.tensor([1, 2, 3])                # Python int  -> int64
b = torch.tensor([1.0, 2.0, 3.0])          # Python float -> float32 (varsayılan)
print(a.dtype, b.dtype, (a + b).dtype, (a / 2).dtype, b.device)
print(a.element_size(), b.element_size(), b.half().element_size())

# ======================= 4. requires_grad, grad_fn, yaprak, backward =======================
print("== 4. graf ve backward ==")
w = torch.tensor(3.0, requires_grad=True)
bs = torch.tensor(1.0, requires_grad=True)
xs = torch.tensor(2.0)                     # girdi: gradyan istenmiyor
z = w * xs + bs                            # graf burada kurulur (dinamik: her çalıştırmada yeniden)
L = z ** 2
print("z =", z.item(), " L =", L.item())
print("yaprak mı (w, xs, z, L):", w.is_leaf, xs.is_leaf, z.is_leaf, L.is_leaf)
print("grad_fn:", type(z.grad_fn).__name__, type(L.grad_fn).__name__)
L.backward()                               # dL/dw, dL/db yapraklarda .grad içine yazılır
print("dL/dw =", w.grad.item(), " dL/db =", bs.grad.item(), " xs.grad =", xs.grad)

# gradyan birikimi
w = torch.tensor(1.0, requires_grad=True)
for i in range(3):
    (w * 2).backward()                     # her seferinde yeni graf; .grad üzerine EKLENİR
    print("adım", i, "w.grad =", w.grad.item())
w.grad.zero_()                             # yerinde sıfırla
print("zero_ sonrası:", w.grad.item())

# skaler olmayan çıktı ve retain_graph
a = torch.tensor([1.0, 2.0], requires_grad=True)
y = a * a
try:
    y.backward()                           # vektör çıktı: bir "gradient" (vektör-Jacobian için v) gerekir
except RuntimeError as e:
    print("skaler değil hatası:", "scalar outputs" in str(e))
y.backward(torch.ones_like(y))             # v = (1, 1): a.grad = J^T v = 2a
print("a.grad =", a.grad.tolist())
a.grad = None                              # None'a çek (zero_grad(set_to_none=True) bunu yapar)
s = (a * a).sum()
s.backward(retain_graph=True)              # grafı sakla: saklanan tensörler silinmez
s.backward()                               # ikinci geri geçiş: gradyanlar birikir
print("iki backward sonrası a.grad =", a.grad.tolist())
try:
    s.backward()                           # saklanan tensörler artık silindi
except RuntimeError as e:
    print("üçüncü backward hatası:", "second time" in str(e))
a.grad = None
u = a * 3                                  # yaprak olmayan ara tensör
print("u yaprak mı:", u.is_leaf)
u.retain_grad()                            # yaprak olmayan tensörün .grad'ı için gerekir
u.sum().backward()
print("u.grad =", u.grad.tolist(), " a.grad =", a.grad.tolist())

# ======================= 5. no_grad, detach, inference_mode, yerinde işlem =======================
print("== 5. no_grad, detach, inference_mode, yerinde işlem ==")
x1 = torch.ones(3, requires_grad=True)
with torch.no_grad():
    y1 = x1 * 2                            # graf kurulmaz
d = x1.detach()                            # aynı depo, gradyan takibi yok
with torch.inference_mode():
    y2 = x1 * 2                            # no_grad'den de hafif; sonuç "inference tensörü"
print(y1.requires_grad, d.requires_grad, y2.requires_grad, y2.is_inference())
d[0] = 5.0                                 # detach edilen tensör depoyu paylaşır
print("detach depo paylaşır, x1 =", x1.tolist())

a2 = torch.tensor([0.5, 1.0], requires_grad=True)
b2 = a2.exp()                              # exp geri geçişte ÇIKTIYI kullanır (d exp = exp)
print("sürüm:", b2._version)
b2.add_(1)                                 # yerinde değişim: sürüm sayacı artar
print("sürüm:", b2._version)
try:
    b2.sum().backward()                    # saklanan sürüm 0, şimdiki sürüm 1: hata
except RuntimeError as e:
    print("sürüm hatası:", "modified by an inplace operation" in str(e))
try:
    a2.add_(1)                             # gradyan isteyen yaprağı yerinde değiştirmek yasak
except RuntimeError as e:
    print("yaprakta yerinde işlem hatası:", "leaf Variable" in str(e))

# ======================= 6. özel autograd.Function ve gradcheck =======================
print("== 6. özel Function ve gradcheck ==")
class Kare(torch.autograd.Function):
    @staticmethod
    def forward(x):                        # PyTorch 2.0+: ctx'siz biçim
        return x * x

    @staticmethod
    def setup_context(ctx, inputs, output):
        (x,) = inputs
        ctx.save_for_backward(x)           # geri geçişte lazım olan tensörleri buraya koy

    @staticmethod
    def backward(ctx, grad_cikti):         # grad_cikti = dL/dy; dönen = dL/dx (vektör-Jacobian çarpımı)
        (x,) = ctx.saved_tensors
        return grad_cikti * 2 * x          # y = x^2  =>  dy/dx = 2x (eleman bazlı)

class YanlisKare(torch.autograd.Function):
    @staticmethod
    def forward(x):
        return x * x

    @staticmethod
    def setup_context(ctx, inputs, output):
        (x,) = inputs
        ctx.save_for_backward(x)

    @staticmethod
    def backward(ctx, grad_cikti):
        (x,) = ctx.saved_tensors
        return grad_cikti * 3 * x          # kasıtlı hata: 2x yerine 3x

class OlcekliKare(torch.autograd.Function):
    @staticmethod
    def forward(x, k):                     # k tensör değil: sayı
        return k * x * x

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, k = inputs
        ctx.save_for_backward(x)
        ctx.k = k                          # tensör olmayanlar doğrudan ctx üzerine konur

    @staticmethod
    def backward(ctx, grad_cikti):
        (x,) = ctx.saved_tensors
        return grad_cikti * 2 * ctx.k * x, None   # girdi başına bir değer: x için gradyan, k için None

xd = torch.tensor([1.5, -2.0, 0.5], dtype=torch.double, requires_grad=True)   # gradcheck için double
print("gradcheck(Kare):", torch.autograd.gradcheck(Kare.apply, (xd,), eps=1e-6, atol=1e-4))
print("gradcheck(YanlisKare):", torch.autograd.gradcheck(YanlisKare.apply, (xd,), raise_exception=False))
OlcekliKare.apply(xd, 3.0).sum().backward()
print("OlcekliKare x.grad =", xd.grad.tolist())

# ======================= 7. dispatcher'a kısa bakış =======================
print("== 7. dispatcher ==")
print(torch.ops.aten.add.Tensor(torch.ones(2), torch.ones(2)).tolist())   # torch.add'in altındaki operatör
```

Gerçek çıktı (PyTorch 2.15.0+cpu; hata satırları yalnız "hata mesajı beklenen metni içeriyor mu" biçiminde yazdırılır, çünkü tam metin sürümden sürüme değişebilir). Windows konsolunda Türkçe karakter bozuk görünürse `set PYTHONUTF8=1` ile çalıştır:

```
== 1. storage, shape, stride ==
x          shape=(3, 4) stride=(4, 1) offset=0 bitişik=True
x.t()      shape=(4, 3) stride=(1, 4) offset=0 bitişik=False
x[1]       shape=(4,) stride=(1,) offset=4 bitişik=True
x[:, 1]    shape=(3,) stride=(4,) offset=1 bitişik=False
x[:, ::2]  shape=(3, 2) stride=(4, 2) offset=0 bitişik=False
expand     shape=(2, 3) stride=(0, 1) offset=0 bitişik=False
== 2. view ve kopya ==
t, x ile aynı depoyu paylaşır: True
view üzerinden yazdım, x[0,0] = 100.0
t.view(12) hata verdi: adımlar birleştirilemez
reshape kopya yaptı mı: True
contiguous: (3, 1) True
t[2,1] adresi: 6  değer: 6.0  depodaki: 6.0
== 3. dtype ve device ==
torch.int64 torch.float32 torch.float32 torch.float32 cpu
8 4 2
== 4. graf ve backward ==
z = 7.0  L = 49.0
yaprak mı (w, xs, z, L): True True False False
grad_fn: AddBackward0 PowBackward0
dL/dw = 28.0  dL/db = 14.0  xs.grad = None
adım 0 w.grad = 2.0
adım 1 w.grad = 4.0
adım 2 w.grad = 6.0
zero_ sonrası: 0.0
skaler değil hatası: True
a.grad = [2.0, 4.0]
iki backward sonrası a.grad = [4.0, 8.0]
üçüncü backward hatası: True
u yaprak mı: False
u.grad = [1.0, 1.0]  a.grad = [3.0, 3.0]
== 5. no_grad, detach, inference_mode, yerinde işlem ==
False False False True
detach depo paylaşır, x1 = [5.0, 1.0, 1.0]
sürüm: 0
sürüm: 1
sürüm hatası: True
yaprakta yerinde işlem hatası: True
== 6. özel Function ve gradcheck ==
gradcheck(Kare): True
gradcheck(YanlisKare): False
OlcekliKare x.grad = [9.0, -12.0, 3.0]
== 7. dispatcher ==
[2.0, 2.0]
```

Çıktıyı oku:

- `x.t()`: şekil (4, 3), adım (1, 4), bitişik değil; veri aynı depoda.
- `x[1]` ofset 4, `x[:,1]` ofset 1 ve adım 4. `expand` adım 0.
- `t.view(12)` hata verir; `reshape` kopya yapar; `contiguous` adımları (3, 1) yapar.
- `a / 2` int64 tensörde float32 verir (gerçek bölme).
- Gradyan: 28, 14, `None`; birikim 2, 4, 6.
- Sürüm sayacı 0 → 1; ardından geri geçişte sürüm hatası.
- `gradcheck`: doğru `backward` için `True`, 3x'li hatalı için `False`.

### Sık yapılan hatalar

**Hata 1.** `zero_grad()` unutmak. Belirti: kayıp düşmüyor ya da dalgalanıyor; `.grad` büyüyor. Neden: gradyanlar birikir. Düzeltme: her adımdan önce `optimizer.zero_grad()` (Konu 2).

**Hata 2.** `RuntimeError: Trying to backward through the graph a second time`. Neden: saklanan tensörler ilk `backward`'da serbest bırakıldı. Düzeltme: genelde her adımda ileri geçişi yeniden çalıştır; bir kayıp değerini adımlar arasında taşıyorsan `.detach()`; gerçekten iki kez geri yürüyeceksen `retain_graph=True`.

**Hata 3.** Kayıp günlüğüne `loss` tensörünü koymak. Belirti: bellek her adımda büyür. Neden: liste her adımın grafını canlı tutar. Düzeltme: `loss.item()` ya da `loss.detach()`.

**Hata 4.** Yerinde işlem. Belirti: "modified by an inplace operation" hatası; ya da yaprakta "a leaf Variable that requires grad is being used in an in-place operation". Düzeltme: yerinde olmayan karşılığı kullan (`x = x + 1`). Eniyileyici adımı gibi bilinçli ağırlık güncellemelerini `torch.no_grad()` içinde yap.

**Hata 5.** `view` yerine `reshape` beklenmedik kopya verir. Belirti: yazdığın değer orijinalde görünmüyor. Düzeltme: paylaşım istiyorsan `view` kullan (hata verirse paylaşım zaten mümkün değil).

**Hata 6.** `gradcheck`'i float32 girdiyle çalıştırmak. Belirti: doğru `backward` bile başarısız. Düzeltme: `dtype=torch.double`.

**Hata 7.** `backward`'tan yanlış sayıda değer döndürmek. Belirti: "returned an incorrect number of gradients". Düzeltme: `forward` kaç girdi aldıysa o kadar değer (gerekirse `None`).

**Hata 8.** Yaprak olmayan tensörün `.grad`'ına bakmak. Belirti: `None` (ve uyarı). Düzeltme: `retain_grad()`.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bitişik bir tensörün şekli (2, 3, 4). Eleman cinsinden adımları nedir?

a) (1, 2, 6) — her eksen bir önceki eksen kadar büyür

b) (12, 4, 1) — her adım sağdaki eksenlerin çarpımıdır

c) (24, 12, 4) — toplam eleman sayısına bölünerek

d) (4, 3, 2) — şeklin ters sırası alınarak

**Soru 2.** x = arange(12).reshape(3,4) ve t = x.t(). t[2, 1] elemanı depoda kaçıncı adreste durur (ofset 0)?

a) 9 (= 2·4 + 1, x'in adımlarıyla)

b) 5 (= 1·4 + 1, bu x[1, 1] elemanı)

c) 11 (= son elemanın adresi)

d) 6 (= 2·1 + 1·4, t'nin adımlarıyla)

**Soru 3.** x = torch.tensor(3.0, requires\_grad=True) iken (x\*x).backward() zero\_grad yapılmadan iki kez çalıştırılıyor (her seferinde yeni graf). x.grad kaçtır?

a) 6, ikinci çağrı birincinin üzerine yazar

b) 9, x'in karesi saklanıp kullanılır

c) 12, her çağrı 2x = 6 ekler

d) 18, 3·6 gibi bir çarpan eklenir

**Soru 4.** Hangi kod parçası geri geçişte "modified by an inplace operation" hatası verir? (x yaprak, requires\_grad=True)

a) y = x.exp(); y.mul\_(2); y.sum().backward()

b) y = x \* 2; y.add\_(1); y.sum().backward()

c) y = x.detach(); y.add\_(1) (graf kullanılmıyor)

d) with torch.no\_grad(): x.add\_(1) (eniyileyici adımı gibi)

**Soru 5.** Özel bir Function'ın forward'ı (x, k) alıyor; x tensör, k Python sayısı. backward kaç değer döndürmelidir?

a) 1: yalnız tensör girdi için gradyan

b) 2: x için gradyan, k için None

c) 3: ctx, x ve k için birer değer

d) 2: x için gradyan, k için sıfır tensörü

### Kendin yap

1. **Kaynağa bakmadan yaz.** `Sigmoid` adlı özel bir `autograd.Function` yaz (çıktıyı sakla, *x̄* = *ȳ* *y*(1 − *y*)). `gradcheck` ile double girdide `True` almalısın. Sonra `backward`'da *y*(1 − *y*) yerine *y* yaz ve `False` aldığını gör.
2. **Bozup ölç.** (a) `x.t().view(-1)`'i dene ve hata mesajını oku; (b) `v = x.view(...)` ile yazıp `x`'in değiştiğini göster; (c) yukarıdaki `exp` + `add_` örneğinde `_version` değerlerini yazdır ve `add_` yerine `b2 = b2 + 1` yap: hata kaybolur; (d) aynı şekil için `x.stride()` ile NumPy'ın `arr.strides` (bayt) değerlerini karşılaştır: bölme çarpanı `itemsize`.
3. **Medium yazısı.** Başlık: "PyTorch tensörü bir dizi değil, bir bakış açısıdır: stride, view ve sessiz kopya". Üç şekil fikri: (1) depo hücreleri ve transpozenin adres eşlemesi (kendi çizdiğin); (2) *z* = *wx* + *b* grafı, ileri değerler ve geri gradyanlar iki renkte; (3) sürüm sayacı zaman çizgisi: hatanın nerede doğduğu.

## Konu 2: nn.Module, DataLoader ve eğitim döngüsü

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Konu 1).** Bir adımda `zero_grad()` çağırmazsan `.grad`'a ne olur ve neden?

**Soru 2 (Ders 3.4).** BatchNorm eğitimde ve çıkarımda hangi istatistikle normalleştirir?

**Soru 3 (Ders 3.3).** Kosinüs çizelgesinin formülü nedir; epoch başında mı sonunda mı ilerletilir?

### Neden gerekli

**Not.** Bu dersteki kod PyTorch 2.15.0 (CPU, Windows) ile çalıştırıldı; aşağıdaki çıktı bu CPU koşusunun gerçek çıktısıdır. Aynı kod RTX 5070 Ti'de (PyTorch 2.15, CUDA 13.2, `pin_memory=True`, `non_blocking=True`) hatasız çalıştı; bölüm sonundaki not GPU çıktısını verir. `num_workers=2` (korumalı ve korumasız), `torch.load` varsayılanı, BatchNorm hareketli istatistiği ve hata mesajları da bu sürümde ayrıca denendi. Kayıp ve doğruluk sayıları son basamakta CPU ve sürüme göre oynayabilir.

Ders 3.2'de bir MLP'yi NumPy'la, her matrisi elle yöneterek eğittin. PyTorch bu işi üç nesneye böler:

- `nn.Module`: parametreleri ve alt katmanları *kaydeden* bir ağaç. Eniyileyiciye "hangi parametreler?", kayda "hangi durum?" sorusunu cevaplar.
- `Dataset` ve `DataLoader`: veriyi örnek örnek tarif eder, batch'ler, karıştırır, paralel yükler.
- Eğitim döngüsü: altı satır (sıfırla, ileri, kayıp, geri, güncelle, çizelge). Sıra değişirse sessiz hata çıkar.

Bu üç yapının her biri kendi hata sınıfını getirir: kaydedilmeyen parametre (eniyileyici hiçbir şeyi güncellemez), `eval()` unutmak, çizelgeyi yanlış zamanda ilerletmek, kontrol noktasında eniyileyici durumunu kaybetmek, Windows'ta işçi süreçlerinin ana betiği yeniden çalıştırması. Bu ders bunların hepsini kaynağından açıklar.

### Sezgi

#### Module = kayıt defterleri olan bir ağaç

`nn.Module` içinde üç sözlük vardır: `_parameters` (eğitilen tensörler), `_buffers` (eğitilmeyen ama durumun parçası olan tensörler) ve `_modules` (alt modüller). Bir özniteliğe atama yaptığında (`self.x = ...`) Module'ün `__setattr__`'ı değerin türüne bakar: `nn.Parameter` ise `_parameters`'a, `nn.Module` ise `_modules`'e gider. Düz bir tensör ya da Python listesi *kaydedilmez*. Şekil 1 örnek modelin ağacını ve `state_dict` anahtarlarını gösterir.

![MLP modül ağacı ve parametre sayıları](gorsel/k2-sek-01.png)

*Şekil 1. Kod bölümündeki modelin ağacı. Her kutu bir kayıt: parametreler eğitilir, buffer'lar eğitilmez ama state\_dict'e girer, alt modüller ağacı kurar. Sequential'ın çocukları 0, 1, 2, ... adlarını alır. Sayılar elle hesaplandı: 96 + 64 + 1056 + 99 = 1315.*

#### DataLoader = indeks akışından batch üretme hattı

Bir `DataLoader` veriyi değil *indeksleri* karıştırır. Sampler indeks üretir, batch sampler onları *B*'lik gruplara böler, her indeks için `dataset[i]` çağrılır, örnek listesi `collate_fn` ile tek bir batch tensörüne birleştirilir. `num_workers>0` ise bu iş ayrı süreçlerde yapılır. Şekil 2 hattı gösterir.

![DataLoader hattı: sampler, batch sampler, dataset, collate, pin memory](gorsel/k2-sek-02.png)

*Şekil 2. DataLoader hattı (kavramsal). Karıştırma örnekleri değil indeksleri karıştırır. Dataset yalnız tek örneği bilir; batch'i collate\_fn kurar. Mavi: indeks tarafı; turuncu: işçi tarafı; yeşil: ana süreç tarafı.*

![Tablo](gorsel/k2-tab-01.png)

#### Eğitim döngüsü = durum makinesi

Altı satırın sırasının nedeni, her satırın hangi duruma dokunduğudur: `.grad` (sıfırla ve doldur), graf (ileri geçişte kurulur, geri geçişte tüketilir), parametre (`step`), öğrenme oranı (çizelge). Şekil 3 sırayı ve her adımdaki durumu gösterir.

![Eğitim döngüsünün adım sırası ve her adımın dokunduğu durum](gorsel/k2-sek-03.png)

*Şekil 3. Eğitim döngüsü ve her adımın durumu. Sıra bozulursa: zero\_grad atlanırsa gradyan birikir; step backward'dan önce gelirse eski gradyanla güncellenir; sched.step opt.step'ten önce gelirse ilk oran atlanır.*

### Matematik: adım adım

#### 1. Batch sayısı ve son batch

Simgeler: *N* örnek sayısı, *B* batch boyutu.

![Türetme kartı: 1. Batch sayısı ve son batch](gorsel/k2-tur-01.png)

*Türetme kartı: Batch sayısı ve son batch (adımlar numaralı).*

Örnek *N* = 1000, *B* = 64: 1000/64 = 15,625. ⌈·⌉ = 16 batch (15 tam + son batch 1000 − 960 = 40). `drop_last=True` ile 15 batch; 40 örnek atılır. Şekil 4 batch boyutlarını gösterir.

![N=1000, B=64 için batch boyutları](gorsel/k2-sek-04.png)

*Şekil 4. N = 1000, B = 64: 15 tam batch (mavi) ve 40 örnekli son batch (turuncu). drop\_last=True son batch'i atar (⌊1000/64⌋ = 15 adım); False ise 16 adım atılır.*

#### 2. Epoch kaybı: batch ortalamalarının ağırlıklı ortalaması

`CrossEntropyLoss` varsayılan olarak *batch ortalaması* verir (`reduction='mean'`). Epoch kaybı için bu ortalamaları batch boyutlarıyla ağırlıklı ortala. Simgeler: `ℓ_b` *b*. batch'in ortalama kaybı, `n_b` boyutu.

![Formül: \bar L=\frac{\sum_b n_b\,\ell_b}{\sum_b n_b}](gorsel/k2-form-01.png)

Basit ortalama `(1/#b) Σ_b ℓ_b` yalnız tüm batch'ler aynı boyutluysa doğrudur. Örnek: boyutlar (4, 4, 2), ortalama kayıplar (1,0; 2,0; 5,0). Basit ortalama (1 + 2 + 5)/3 = 2,667. Doğrusu (4·1 + 4·2 + 2·5)/10 = 22/10 = 2,2. Kod bu yüzden `kayip.item()*len(yb)` toplar ve toplam örnek sayısına böler.

#### 3. BatchNorm hareketli ortalaması: `eval()` neden bu kadar önemli

Simgeler: *α* momentum (BatchNorm'da varsayılan 0,1; eniyileyici momentumuyla karışmasın), `μ_B` batch ortalaması, *μ̂*ₜ *t*. güncellemeden sonraki hareketli ortalama. Belgeye göre güncelleme:

![Formül: \hat\mu_t=(1-\alpha)\,\hat\mu_{t-1}+\alpha\,\mu_B](gorsel/k2-form-02.png)

![Türetme kartı: 3. BatchNorm hareketli ortalaması: eval() neden bu kadar önemli](gorsel/k2-tur-02.png)

*Türetme kartı: BatchNorm hareketli ortalaması: eval() neden bu kadar önemli (adımlar numaralı).*

Çıkarımda bu değer kullanılır. Eğitimin ilk onlarca adımında hareketli ortalama gerçek ortalamadan uzaktır; `eval()` doğruluğu bu yüzden başlarda `train()` doğruluğundan kötü olabilir. Bu bir hata değil; ortalama oturunca düzelir.

İkinci ayrıntı (belge): normalleştirmede batch'in *sapmalı* (böleni *B*) varyansı kullanılır; hareketli varyansa ise *sapmasız* (böleni *B* − 1) tahmin girer. Örnek *x* = (1, 2, 3, 4): ortalama 2,5; kareler toplamı 2,25 + 0,25 + 0,25 + 2,25 = 5. Sapmalı 5/4 = 1,25; sapmasız 5/3 = 1,667. İlk güncelleme (başlangıç varyansı 1): 0,9·1 + 0,1·1,667 = 1,0667.

![BatchNorm hareketli ortalamasının gerçek ortalamaya yaklaşması](gorsel/k2-sek-05.png)

*Şekil 5. α = 0,1 ile hareketli ortalama, gerçek ortalamanın 1 − 0,9ᵗ katıdır. Çizgi formül; noktalar özyinelemeli güncellemenin doğrudan hesabı (aynı değerler). t = 10'da yalnız %65'i oturmuştur.*

#### 4. Öğrenme oranı çizelgesi ve adım sırası

`CosineAnnealingLR(opt, T_max=T)`, epoch başına `sched.step()` ile (belgeye göre):

![Formül: \eta_t=\eta_{\min}+\tfrac12(\eta_{\max}-\eta_{\min})\Big(1+\cos\frac{\pi t}{T_{\max}}\Big),\qquad \eta_{\min}=0 \text{ varsayılan}](gorsel/k2-form-03.png)

Örnek: *η*ₘₐₓ = 0,01, *T* = 12. *t* = 0: 0,005·2 = 0,01. *t* = 3: cos(*π*/4) = 0,7071, 0,005·1,7071 = 0,008536. *t* = 6: cos(*π*/2) = 0, 0,005. *t* = 9: cos(3*π*/4) = −0,7071, 0,005·0,2929 = 0,001464. Epoch *e* (0'dan) sırasında oran *η*ₑ'dir; çünkü çizelge her epoch *sonunda* ilerler.

![CosineAnnealingLR, T_max=12, başlangıç 0,01](gorsel/k2-sek-06.png)

*Şekil 6. η\_t = 0,005 (1 + cos(π t / 12)). Noktalar epoch başlarında kullanılan oranlar: 0,010000; 0,009830; 0,009330; ...; 0,000170. Turuncu: epoch 5 sonunda (6 çizelge adımı sonra) yazılan kontrol noktası; devam eden eğitim 0,005 ile sürer.*

**Sıra kuralı.** Belgeye göre çizelge *eniyileyici adımından sonra* ilerletilir. Önce çizelgeyi ilerletirsen ilk oran değeri atlanır (PyTorch 1.1'den beri). Epoch başına ilerleyen çizelgede `sched.step()` epoch döngüsünün sonunda; adım başına ilerleyen çizelgede (ör. `OneCycleLR`, adım cinsinden tanımlanmış warmup) `opt.step()`'in hemen arkasında çağrılır. İkinci durumda *T*ₘₐₓ epoch değil toplam adımdır.

#### 5. Kontrol noktasında ne saklanır, neden?

Eğitimi kaldığın yerden sürdürmek için iterasyonun *bütün* durumu gerekir:

- **Model** `state_dict`: parametreler ve kalıcı buffer'lar (BatchNorm'un hareketli ortalamaları, girdi istatistikleri).
- **Eniyileyici** `state_dict`: Adam için her parametrenin *m* ve *v* tahminleri ve adım sayısı (Ders 3.3). Kaybedersen eniyileyici sıfırdan başlar: ilk adımlar bias düzeltmesiyle yine büyük atar ve eğitim sıçrar.
- **Çizelge** `state_dict`: kaçıncı adımda olduğu. Kaybedersen oran yeniden *η*₀'dan başlar.
- **Epoch** sayısı ve en iyi doğrulama değeri.
- (İsteğe bağlı) rastgelelik durumları: tam yeniden üretim için (Konu 7).

Yazma güvenliği: önce geçici dosyaya yaz, sonra `os.replace` ile asıl yola taşı. Yazma sırasında süreç ölürse eski dosya sağlam kalır. Yükleme: `torch.load(..., map_location=cihaz, weights_only=True)`. PyTorch 2.15 belgesinde `torch.load` imzası `weights_only=True` gösterir: varsayılan `True`'dur (belge sayfası hangi sürümde değiştiğini yazmaz). Belgeye göre `weights_only=True` yalnız tensör, temel Python türleri, sözlük ve `torch.serialization.add_safe_globals()` ile eklenen türleri yükler. Bu makinede denendi: kendi sınıfından bir nesne içeren dosya, `weights_only` verilmeden `UnpicklingError` ("Weights only load failed") verdi; `weights_only=False` ile yüklendi. Güvenmediğin bir dosyada `False` yapma (rastgele kod çalıştırabilir). Sıra: önce modeli cihaza taşı, sonra eniyileyiciyi kur, sonra durumu yükle.

![Kontrol noktasının içeriği ve yüklenişi](gorsel/k2-sek-07.png)

*Şekil 7. Kontrol noktası dört parça saklar. Yüklerken önce model cihaza taşınır, eniyileyici kurulur, sonra üç durum yüklenir. Birini unutmak eğitimi başka bir noktadan başlatır.*

#### 6. Windows'ta işçi süreçleri

`num_workers>0` iken her işçi ayrı bir süreçtir. Windows'ta başlatma yöntemi `spawn`'dır: yeni süreç sıfır bir Python yorumlayıcısı açar ve ana betiği *içe aktarır*. Betiğin en üst düzeyindeki her satır işçide de çalışır. Eğitim kodu korumasız duruyorsa işçi süreç eğitimi başlatmaya çalışır ve hata ya da sonsuz süreç çoğalması çıkar. Belgeye göre çözüm: ana kodu `if __name__ == "__main__":` altına koy; `Dataset`, `collate_fn` ve `worker_init_fn` dosya düzeyinde (korumanın dışında) tanımlı ve *picklelanabilir* olsun (lambda olmaz).

Ayrıca her epoch işçiler yeniden başlar (`persistent_workers=False` iken); Windows'ta bu başlatma pahalıdır. Veri bellekte bir tensörse `num_workers=0` çoğunlukla daha hızlıdır: indeksleme mikrosaniyeler sürer, süreçler arası kopyalama daha pahalıdır. Gerçek yük (dosya okuma, JPEG çözme, artırma) varsa işçi ekle. Bu bir ölçüm sorusudur (Konu 5).

### Elle örnek

#### Parametre sayısı

`Linear(girdi, çıktı)`: ağırlık çıktı×girdi, sapma çıktı.

![Türetme kartı: Parametre sayısı](gorsel/k2-tur-03.png)

*Türetme kartı: Parametre sayısı (adımlar numaralı).*

#### Bir epoch'un adımları

![Türetme kartı: Bir epoch'un adımları](gorsel/k2-tur-04.png)

*Türetme kartı: Bir epoch'un adımları (adımlar numaralı).*

#### Bir BatchNorm güncellemesi

*μ̂*₀ = 0, her batch `μ_B = 2`, *α* = 0,1: *μ̂*₁ = 0,2; *μ̂*₂ = 0,9·0,2 + 0,1·2 = 0,38; *μ̂*₃ = 0,9·0,38 + 0,2 = 0,542. Formül: 2 (1 − 0,9³) = 2·0,271 = 0,542. Tutuyor.

### Kod: PyTorch

Aşağıdaki dosya tek başına çalışır (yalnız `torch`, yapay veri, CPU'da çalışır, GPU varsa kullanır). `egitim.py` olarak kaydet. Kısa bir deney olduğu için birkaç saniyede biter.

```
import os
import tempfile

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

CALISAN = 0          # Windows'ta küçük bellek-içi veri için 0 en hızlısı; >0 ise aşağıdaki __main__ koruması şart
EPOCH = 12           # toplam epoch
KONTROL_EPOCH = 5    # bu epoch sonunda kontrol noktası yaz


# ---------------------- Dataset: tek örnek döndürür ----------------------
class NoktaVeri(Dataset):
    """3 sınıflı 2B Gauss kümeleri. Dosya düzeyinde tanımlı: spawn ile işçi süreçlerine aktarılabilir."""
    def __init__(self, n, tohum):
        g = torch.Generator().manual_seed(tohum)                       # bu veri kümesine özel rastgelelik
        merkez = torch.tensor([[-2.0, 0.0], [2.0, 0.0], [0.0, 3.0]])   # üç sınıf merkezi
        self.y = torch.randint(0, 3, (n,), generator=g)                # int64 etiketler
        self.x = merkez[self.y] + 1.2 * torch.randn(n, 2, generator=g) # merkez + gürültü

    def __len__(self):                                                  # DataLoader'ın örnek sayısını bilmesi için
        return len(self.y)

    def __getitem__(self, i):                                           # i. örnek: (girdi, etiket)
        return self.x[i], self.y[i]


# ---------------------- Module: parametre, buffer, alt modül ----------------------
class MLP(nn.Module):
    def __init__(self, girdi=2, gizli=32, sinif=3, p=0.1):
        super().__init__()                                              # önce üst sınıfı kur: kayıt sözlükleri burada açılır
        self.govde = nn.Sequential(                                     # alt modül: __setattr__ onu _modules'e kaydeder
            nn.Linear(girdi, gizli), nn.BatchNorm1d(gizli), nn.ReLU(), nn.Dropout(p),
            nn.Linear(gizli, gizli), nn.ReLU())
        self.kafa = nn.Linear(gizli, sinif)
        self.register_buffer("ort", torch.zeros(girdi))                 # buffer: eğitilmez, state_dict'e girer, .to() ile taşınır
        self.register_buffer("std", torch.ones(girdi))

    def forward(self, x):
        x = (x - self.ort) / self.std                                   # girdi standardizasyonu (buffer'lardaki istatistikle)
        return self.kafa(self.govde(x))                                 # logit döndür (softmax kayıp içinde)


def eniyileyici_kur(model, lr=1e-2):
    var = [p for p in model.parameters() if p.ndim >= 2]                # ağırlık matrisleri: sönüm uygula
    yok = [p for p in model.parameters() if p.ndim < 2]                 # sapma ve BatchNorm parametreleri: sönüm yok
    opt = torch.optim.AdamW([{"params": var, "weight_decay": 1e-2},
                             {"params": yok, "weight_decay": 0.0}], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCH)   # epoch başına bir adım
    return opt, sched, sum(p.numel() for p in var), sum(p.numel() for p in yok)


# ---------------------- eğitim ve doğrulama döngüleri ----------------------
def egit_epoch(model, yukleyici, kayip_fn, opt, cihaz):
    model.train()                                                       # dropout açık, BatchNorm batch istatistiğiyle
    toplam, dogru, n = 0.0, 0, 0
    for xb, yb in yukleyici:
        xb = xb.to(cihaz, non_blocking=True)                            # pin_memory + non_blocking: GPU'ya eşzamansız kopya
        yb = yb.to(cihaz, non_blocking=True)
        opt.zero_grad(set_to_none=True)                                 # 1) eski gradyanı temizle
        z = model(xb)                                                   # 2) ileri geçiş (graf kurulur)
        kayip = kayip_fn(z, yb)                                         # 3) skaler kayıp
        kayip.backward()                                                # 4) geri geçiş: .grad dolar
        opt.step()                                                      # 5) parametreleri güncelle
        toplam += kayip.item() * len(yb)                                # batch ortalamasını batch boyutuyla ağırlıkla
        dogru += (z.argmax(1) == yb).sum().item()
        n += len(yb)
    return toplam / n, dogru / n                                        # epoch ortalaması: toplam / örnek sayısı


@torch.no_grad()                                                        # doğrulamada graf kurma
def dogrula(model, yukleyici, kayip_fn, cihaz):
    model.eval()                                                        # dropout kapalı, BatchNorm hareketli ortalamayla
    toplam, dogru, n = 0.0, 0, 0
    for xb, yb in yukleyici:
        xb, yb = xb.to(cihaz), yb.to(cihaz)
        z = model(xb)
        toplam += kayip_fn(z, yb).item() * len(yb)
        dogru += (z.argmax(1) == yb).sum().item()
        n += len(yb)
    return toplam / n, dogru / n


# ---------------------- kontrol noktası ----------------------
def kaydet(yol, model, opt, sched, epoch, en_iyi):
    gecici = yol + ".tmp"
    torch.save({"epoch": epoch, "model": model.state_dict(), "opt": opt.state_dict(),
                "sched": sched.state_dict(), "en_iyi": en_iyi}, gecici)  # önce geçici dosyaya yaz
    os.replace(gecici, yol)                                             # sonra atomik taşı: yarım dosya kalmaz


def yukle(yol, model, opt, sched, cihaz):
    ck = torch.load(yol, map_location=cihaz, weights_only=True)         # yalnız tensör ve temel tür kabul eder
    model.load_state_dict(ck["model"])                                  # parametre + buffer'lar
    opt.load_state_dict(ck["opt"])                                      # Adam'ın m, v ve adım sayıları
    sched.load_state_dict(ck["sched"])                                  # çizelgenin kaçıncı adımda olduğu
    return ck["epoch"] + 1, ck["en_iyi"]                                # kaldığımız yerden: sonraki epoch


def calistir(model, opt, sched, egitim_y, dogrulama_y, kayip_fn, cihaz, bas, bit, yol, en_iyi=0.0):
    for e in range(bas, bit):
        lr = opt.param_groups[0]["lr"]                                  # bu epoch'ta kullanılacak oran
        tk, td = egit_epoch(model, egitim_y, kayip_fn, opt, cihaz)
        vk, vd = dogrula(model, dogrulama_y, kayip_fn, cihaz)
        sched.step()                                                    # opt.step()'ten SONRA, epoch sonunda
        en_iyi = max(en_iyi, vd)
        print(f"epoch {e+1:2d}/{EPOCH}  lr {lr:.6f}  eğitim {tk:.4f}/{td:.3f}  doğrulama {vk:.4f}/{vd:.3f}")
        if e == KONTROL_EPOCH:
            kaydet(yol, model, opt, sched, e, en_iyi)
            print(f"kontrol noktası yazıldı: epoch {e}")
    return en_iyi


def main():
    torch.manual_seed(0)
    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    egitim_v, dogrulama_v = NoktaVeri(1000, tohum=0), NoktaVeri(300, tohum=1)
    pin = cihaz == "cuda"                                               # pin_memory yalnız GPU'ya kopyayı hızlandırır
    egitim_y = DataLoader(egitim_v, batch_size=64, shuffle=True, drop_last=True, num_workers=CALISAN,
                          pin_memory=pin, generator=torch.Generator().manual_seed(0))
    dogrulama_y = DataLoader(dogrulama_v, batch_size=256, shuffle=False)
    print("eğitim batch sayısı:", len(egitim_y), " doğrulama batch sayısı:", len(dogrulama_y))
    xb, yb = next(iter(egitim_y))
    print("batch şekilleri:", tuple(xb.shape), xb.dtype, tuple(yb.shape), yb.dtype)

    model = MLP().to(cihaz)
    model.ort.copy_(egitim_v.x.mean(0))                                 # buffer'a eğitim istatistiğini yaz (yerinde, graf dışı)
    model.std.copy_(egitim_v.x.std(0))
    print("parametre sayısı:", sum(p.numel() for p in model.parameters()))
    print("tampon adları:", [n for n, _ in model.named_buffers()])
    print("state_dict anahtar sayısı:", len(model.state_dict()))

    opt, sched, n_var, n_yok = eniyileyici_kur(model)
    print("sönümlü:", n_var, " sönümsüz:", n_yok)
    kayip_fn = nn.CrossEntropyLoss()

    # train()/eval() farkı: aynı girdiyle iki çıktı
    m2 = MLP()
    girdi = torch.randn(8, 2)
    m2.train(); a1, a2 = m2(girdi), m2(girdi)
    print("train kipi: iki çıktı aynı mı:", torch.equal(a1, a2), " num_batches_tracked:", int(m2.govde[1].num_batches_tracked))
    m2.eval(); b1, b2 = m2(girdi), m2(girdi)
    print("eval kipi : iki çıktı aynı mı:", torch.equal(b1, b2), " num_batches_tracked:", int(m2.govde[1].num_batches_tracked))

    yol = os.path.join(tempfile.gettempdir(), "kontrol.pt")
    calistir(model, opt, sched, egitim_y, dogrulama_y, kayip_fn, cihaz, 0, EPOCH, yol)

    # kontrol noktasından devam: taze nesneler kur, durumu yükle, kalan epoch'ları çalıştır
    print("--- kontrol noktasından devam ---")
    model2 = MLP().to(cihaz)
    opt2, sched2, _, _ = eniyileyici_kur(model2)
    bas, en_iyi = yukle(yol, model2, opt2, sched2, cihaz)               # en iyi doğrulama değeri de kayıttan gelir
    print("sonraki epoch:", bas, " lr:", f"{opt2.param_groups[0]['lr']:.6f}",
          " eniyileyici durumu yüklü parametre sayısı:", len(opt2.state_dict()["state"]))
    calistir(model2, opt2, sched2, egitim_y, dogrulama_y, kayip_fn, cihaz, bas, EPOCH, yol, en_iyi)
    os.remove(yol)


if __name__ == "__main__":      # Windows'ta num_workers > 0 iken zorunlu: spawn işçileri bu dosyayı yeniden içe aktarır
    main()
```

**Çalıştırıldı.** Bu veri için en iyi olası doğruluk (Bayes), 2 milyon örnekli NumPy ölçümüne göre 0,895'tir. Ama doğrulama kümesi yalnız 300 örnektir ve Bayes sınıflandırıcısı bu kümede 0,910 alır; model 0,90 ile 0,92 arasında dolaşır. Yani 300 örnekte doğruluk ±0,02 oynar ve 0,895'i aşabilir. Epoch ortalaması eğitim kaybı (0,51) ln 3 ≈ 1,1'den çok düşüktür: ortalama, epoch boyunca düşen kaybı içerir; ln 3 yalnız ilk batch'in beklentisidir.

Gerçek çıktı (PyTorch 2.15.0+cpu):

```
eğitim batch sayısı: 15  doğrulama batch sayısı: 2
batch şekilleri: (64, 2) torch.float32 (64,) torch.int64
parametre sayısı: 1315
tampon adları: ['ort', 'std', 'govde.1.running_mean', 'govde.1.running_var', 'govde.1.num_batches_tracked']
state_dict anahtar sayısı: 13
sönümlü: 1184  sönümsüz: 131
train kipi: iki çıktı aynı mı: False  num_batches_tracked: 2
eval kipi : iki çıktı aynı mı: True  num_batches_tracked: 2
epoch  1/12  lr 0.010000  eğitim 0.5133/0.830  doğrulama 0.2617/0.907
epoch  2/12  lr 0.009830  eğitim 0.3543/0.882  doğrulama 0.2883/0.903
epoch  3/12  lr 0.009330  eğitim 0.3001/0.893  doğrulama 0.2454/0.917
epoch  4/12  lr 0.008536  eğitim 0.2751/0.904  doğrulama 0.2686/0.907
epoch  5/12  lr 0.007500  eğitim 0.2904/0.897  doğrulama 0.2477/0.917
epoch  6/12  lr 0.006294  eğitim 0.2828/0.894  doğrulama 0.2560/0.907
kontrol noktası yazıldı: epoch 5
epoch  7/12  lr 0.005000  eğitim 0.2913/0.889  doğrulama 0.2515/0.910
epoch  8/12  lr 0.003706  eğitim 0.2703/0.893  doğrulama 0.2514/0.910
epoch  9/12  lr 0.002500  eğitim 0.2656/0.901  doğrulama 0.2449/0.903
epoch 10/12  lr 0.001464  eğitim 0.2701/0.899  doğrulama 0.2494/0.913
epoch 11/12  lr 0.000670  eğitim 0.2973/0.882  doğrulama 0.2532/0.907
epoch 12/12  lr 0.000170  eğitim 0.2861/0.897  doğrulama 0.2498/0.910
--- kontrol noktasından devam ---
sonraki epoch: 6  lr: 0.005000  eniyileyici durumu yüklü parametre sayısı: 8
epoch  7/12  lr 0.005000  eğitim 0.2730/0.894  doğrulama 0.2517/0.910
epoch  8/12  lr 0.003706  eğitim 0.2923/0.890  doğrulama 0.2510/0.907
epoch  9/12  lr 0.002500  eğitim 0.2800/0.897  doğrulama 0.2460/0.910
epoch 10/12  lr 0.001464  eğitim 0.2635/0.905  doğrulama 0.2553/0.910
epoch 11/12  lr 0.000670  eğitim 0.2756/0.894  doğrulama 0.2506/0.910
epoch 12/12  lr 0.000170  eğitim 0.2659/0.897  doğrulama 0.2504/0.910
```

**GPU'da aynı kod.** Kod RTX 5070 Ti'de (`cihaz = "cuda"`, `pin_memory=True`, `non_blocking=True`) aynen çalıştırıldı. Yapısal çıktılar CPU çıktısıyla birebir aynıdır (batch sayıları, şekiller, 1315 parametre, 13 `state_dict` anahtarı, 1184/131 sönümlü/sönümsüz, kontrol noktasından devam: `lr 0.005000`, epoch 7). Kayıp ve doğruluk üçüncü ondalıkta farklıdır; GPU koşusunda epoch 1: eğitim 0.5094/0.831, doğrulama 0.2594/0.907; epoch 12: eğitim 0.2814/0.896, doğrulama 0.2491/0.910. `pin_memory`'nin etkisini ayrı bir denemeyle de baktım:

```
import torch
from torch.utils.data import DataLoader, TensorDataset
torch.manual_seed(0)
ds = TensorDataset(torch.randn(256, 2), torch.randint(0, 2, (256,)))
for pin in (False, True):
    dl = DataLoader(ds, batch_size=64, shuffle=False, pin_memory=pin)
    xb, yb = next(iter(dl))
    print(f"pin_memory={pin}: xb.is_pinned()={xb.is_pinned()}  yb.is_pinned()={yb.is_pinned()}")
xg = xb.to("cuda", non_blocking=True)
torch.cuda.synchronize()
print("GPU'ya kopya:", xg.device, "| değerler eşit:", torch.equal(xg.cpu(), xb))
```

```
pin_memory=False: xb.is_pinned()=False  yb.is_pinned()=False
pin_memory=True: xb.is_pinned()=True  yb.is_pinned()=True
GPU'ya kopya: cuda:0 | değerler eşit: True
```

Çıktıyı oku:

- `1315` parametre: elle hesapla aynı (bölüm "Elle örnek").
- Buffer adları: `ort`, `std` ve BatchNorm'un üç buffer'ı. Parametre değiller ama `state_dict`'te (13 anahtar) ve `.to(cihaz)` ile taşınırlar.
- `train` kipinde aynı girdiyle iki çıktı farklı (dropout) ve `num_batches_tracked` 2'ye çıkar; `eval` kipinde çıktılar aynı ve sayaç değişmez.
- Öğrenme oranları kosinüs formülüyle aynı: 0,010000 → 0,009830 → … → 0,000170.
- Kontrol noktası epoch 5'te yazıldı (çizelge o anda 6 adım ilerlemiş: oran 0,005). Devam kısmı epoch 7'den (indeks 6) başlar ve 0,005000 ile sürer. Eniyileyici durumu 8 parametre için yüklenir (bütün parametreler adım atmıştır).

**Çalıştırırken dikkat:** `CALISAN`'ı 2 yaparsan Windows'ta `spawn` devreye girer; koruma (`if __name__ == "__main__"`) olduğu için çalışır. Küçük bellek-içi veride yavaşladığını göreceksin.

#### Özel collate\_fn örneği (değişken uzunluk)

Her örnek farklı uzunluktaysa varsayılan `default_collate` tensörleri yığamaz (`torch.stack` şekil uyuşmazlığı hatası). Kendi `collate_fn`'ini yazarsın: örnek listesini alır, tek bir batch döndürür. Dosya düzeyinde tanımla (Windows).

```
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset


class DegiskenUzunluk(Dataset):
    """i. örnek: değeri (i+1) olan, uzunluğu farklı bir dizi ve bir etiket."""
    def __init__(self):
        self.uzunluklar = [3, 5, 2, 4]

    def __len__(self):
        return len(self.uzunluklar)

    def __getitem__(self, i):
        return torch.full((self.uzunluklar[i],), float(i + 1)), torch.tensor(i % 2)


def pad_collate(batch):                       # batch: [(dizi, etiket), ...] listesi
    xs, ys = zip(*batch)                      # dizileri ve etiketleri ayır
    uzunluk = torch.tensor([len(x) for x in xs])                      # gerçek uzunluklar (maske için lazım)
    X = pad_sequence(xs, batch_first=True, padding_value=0.0)         # en uzun diziye göre sıfırla doldur
    return X, uzunluk, torch.stack(ys)


if __name__ == "__main__":                    # Windows'ta işçi kullanırsan bu koruma şart
    yukleyici = DataLoader(DegiskenUzunluk(), batch_size=4, shuffle=False, collate_fn=pad_collate)
    X, uzunluk, y = next(iter(yukleyici))
    print(tuple(X.shape), uzunluk.tolist(), y.tolist())
    print(X.tolist())
    try:
        next(iter(DataLoader(DegiskenUzunluk(), batch_size=4)))       # varsayılan collate_fn: torch.stack dener
    except RuntimeError:
        print("varsayılan collate_fn: uzunluklar farklı, yığılamadı")
```

Beklenen çıktı (tamamı kesin):

```
(4, 5) [3, 5, 2, 4] [0, 1, 0, 1]
[[1.0, 1.0, 1.0, 0.0, 0.0], [2.0, 2.0, 2.0, 2.0, 2.0], [3.0, 3.0, 0.0, 0.0, 0.0], [4.0, 4.0, 4.0, 4.0, 0.0]]
varsayılan collate_fn: uzunluklar farklı, yığılamadı
```

### Sık yapılan hatalar

**Hata 1.** Alt modülleri Python listesine koymak: `self.katmanlar = [nn.Linear(...), ...]`. Belirti: `ValueError: optimizer got an empty parameter list` ya da parametre sayısı 0 çıkar; `.to(cihaz)` katmanları taşımaz. Neden: liste `_modules`'e kaydolmaz. Düzeltme: `nn.ModuleList` ya da `nn.Sequential`.

**Hata 2.** Düz tensörü öznitelik yapmak (`self.maske = torch.ones(3)`). Belirti: `state_dict`'te yok, `.to("cuda")`'dan sonra cihaz uyuşmazlığı hatası. Düzeltme: eğitilmeyen durum için `register_buffer`; eğitilen için `nn.Parameter`.

**Hata 3.** Doğrulamada `model.eval()` unutmak ya da eğitime dönerken `model.train()` unutmak. Belirti: doğrulama gürültülü ya da eğitim BatchNorm'u dondurulmuş gibi. Neden: `eval()` yalnız bu katmanların davranışını değiştirir. Düzeltme: her döngünün başında kipi açıkça ayarla (kodda öyle).

**Hata 4.** Doğrulamada `torch.no_grad()` unutmak. Belirti: bellek şişer, doğrulama yavaş. `eval()` gradyanı kapatmaz. Düzeltme: `@torch.no_grad()` ya da `with torch.inference_mode()`.

**Hata 5.** `scheduler.step()`'i `optimizer.step()`'ten önce çağırmak. Belirti: PyTorch uyarısı; ilk oran değeri atlanır. Düzeltme: epoch sonunda, ya da adım başına ilerleyen çizelgede `opt.step()`'ten hemen sonra.

**Hata 6.** Kontrol noktasına yalnız `model.state_dict()` koymak. Belirti: devam edince kayıp sıçrar, oran başa döner. Düzeltme: eniyileyici, çizelge ve epoch'u da sakla (kodda `kaydet`).

**Hata 7.** Windows'ta `num_workers>0` ile `if __name__ == "__main__":` koymamak. Belirti: `RuntimeError` ("An attempt has been made to start a new process before the current process has finished its bootstrapping phase" benzeri); ana süreçte ardından "DataLoader worker ... exited unexpectedly" (PyTorch 2.15, Windows, denendi) ya da süreç çoğalması. Düzeltme: koruma; `Dataset` ve `collate_fn` dosya düzeyinde.

**Hata 8.** Epoch kaybını batch kayıplarının basit ortalamasıyla hesaplamak. Belirti: son batch küçükse rapor hafif yanlış. Düzeltme: boyutla ağırlıkla (bölüm 2).

**Hata 9.** Eniyileyiciyi, model GPU'ya taşınmadan *önce* kurmak. Belirti: eniyileyici durumu yanlış cihazda ya da hata. Düzeltme: önce `model.to(cihaz)`, sonra eniyileyici.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** N = 1000 örnek, batch\_size = 64, drop\_last = True. Bir epoch'ta kaç optimizer adımı atılır?

a) 16 adım, son batch küçük de olsa kullanılır

b) 14 adım, son iki batch atılır

c) 15 adım, son 40 örnek bu epoch'ta kullanılmaz

d) 15,625 adım, kesirli sayı oluşur

**Soru 2.** Bir epoch'ta batch boyutları (4, 4, 2) ve batch ortalama kayıpları (1,0; 2,0; 5,0). Doğru epoch kaybı nedir?

a) 2,2 — (4·1 + 4·2 + 2·5) / 10

b) 2,67 — (1 + 2 + 5) / 3

c) 2,0 — ortanca batch kaybı

d) 3,0 — en büyük iki kaybın ortalaması

**Soru 3.** model.eval() çağrısı tam olarak ne yapar?

a) Gradyan hesabını kapatır; graf kurulmaz

b) Bütün ağırlıkları dondurur; eniyileyici adım atamaz

c) Modeli GPU'dan CPU'ya taşır ve belleği boşaltır

d) Dropout ve BatchNorm gibi katmanların kipini değiştirir

**Soru 4.** BatchNorm momentum = 0,1, running\_mean = 0 ile başlıyor. İlk eğitim batch'inin ortalaması 5. İlk güncellemeden sonra running\_mean nedir?

a) 5,0, çünkü yeni ortalama eskinin yerine geçer

b) 0,5, çünkü (1 − 0,1)·0 + 0,1·5

c) 4,5, çünkü (1 − 0,1)·5 eklenir

d) 0,05, çünkü momentum iki kez uygulanır

**Soru 5.** Windows'ta num\_workers = 2 ile DataLoader kullanan bir betik, if \_\_name\_\_ == "\_\_main\_\_": koruması olmadan hata veriyor. Neden?

a) DataLoader işçileri yalnız Linux'ta desteklenir; Windows'ta çalışmaz

b) Koruma, GPU belleğini işçi süreçler arasında paylaştırmak için gerekir

c) Windows spawn kullanır: işçi, ana betiği içe aktarıp üst düzey kodu çalıştırır

d) Koruma, pin\_memory'nin çalışması için Python'ca zorunlu kılınmıştır

### Kendin yap

1. **Kaynağa bakmadan yaz.** Kendi `Dataset` (yapay veri), `nn.Module` (2 gizli katmanlı MLP) ve altı satırlık eğitim döngüsünü yaz. Beklenen: parametre sayısını elle hesaplayıp `sum(p.numel() ...)` ile eşleştir; `len(DataLoader)`'i ⌈*N*/*B*⌉ ile eşleştir; kayıp epoch'larla düşer.
2. **Bozup ölç.** (a) Katmanları Python listesine koy ve `parameters()` sayısını yazdır; (b) doğrulamadan `model.eval()`'i sil ve aynı model için doğrulama kaybını iki kez ölç: farkı gör; (c) `sched.step()`'i `opt.step()`'ten önceye al ve uyarıyı oku; (d) kontrol noktasından eniyileyiciyi çıkarıp devam et: ilk epoch'ta kayıp sıçrar mı?
3. **Medium yazısı.** Başlık: "Eğitim döngüsünün altı satırı: sıra neden önemli". Üç şekil fikri: (1) altı adımın durum diyagramı (`.grad`, graf, parametre, oran); (2) `state_dict` anahtarlarının modül ağacından türemesi; (3) kendi ölçtüğün BatchNorm hareketli ortalamasının 1 − (1 − *α*)ᵗ eğrisine oturması.

## Konu 3: Eğitim reçetesi ve hata ayıklama

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 3.4).** 10 sınıflı bir softmax sınıflandırıcıyı rastgele ilklendirdin. Başlangıç kaybı yaklaşık kaç olmalı?

**Soru 2 (Konu 2).** `model.train()` ile `model.eval()` neyi değiştirir?

**Soru 3 (Ders 3.5).** Veri sızıntısı (data leakage) nedir? Belirtisi ne olur?

### Neden gerekli

Sinir ağı eğitimi çoğu zaman **sessizce** bozulur. Kod hata vermez. Kayıp düşer. Ama model olması gerekenden kötüdür.

Karpathy'nin "A Recipe for Training Neural Networks" yazısı iki saptamayla başlar. Birincisi: eğitim "sızıntılı bir soyutlamadır" (leaky abstraction). Bir kütüphane çağrısı ağı kendiliğinden çalıştırmaz. İkincisi: eğitim sessizce başarısız olur. Yazıdaki örnekler: yatay çevirme yaparken etiketleri de çevirmeyi unutmak; hedefi girdiye sızdıran bir bir-kayma hatası; kaybı değil gradyanı kırpmak gerekirken kaybı kırpmak.

Çözüm yöntemdir. Basit kurulumla başla. Her adımda tek bir şeyi doğrula. Karmaşıklığı sırayla ekle. Bu ders o sırayı ve her adımın sayısal ölçüsünü verir.

**Genel ilke.** Bir şeyi ölçmeden "ağ kötü" deme. Her belirtiyi bir sayıya bağla: başlangıç kaybı, gradyan normu, güncelleme/ağırlık oranı, ölü birim oranı.

### Sezgi

Reçete bir merdivendir. Alttaki basamak çalışmadan üsttekine çıkma. Şekil 1 sırayı gösterir.

![Eğitim reçetesinin altı adımı](gorsel/k3-sek-01.png)

*Şekil 1. Dersin altı adımı. Her kutu bir sonrakinin ön koşuludur. Karpathy'nin yazısındaki başlıklarla eşleşme aşağıdaki kutudadır.*

Eğitimi izlerken üç kaynak vardır: kayıp eğrisi, katman istatistikleri ve tek batch testi. Önce kayıp eğrisinin dört tipik biçimine bak.

![Dört tipik kayıp eğrisi: iyi, öğrenme oranı küçük, öğrenme oranı büyük, takılı](gorsel/k3-sek-02.png)

*Şekil 2. Dört kayıp eğrisi (şematik, ölçüm değil). Yeşil: sağlıklı düşüş. Mavi: öğrenme oranı çok küçük (yavaş). Turuncu: öğrenme oranı çok büyük (sıçrama). Mor: ln C'de takılı kalma.*

### Nasıl çalışır: adım adım

Altı adımın her birini sırayla işleriz. Her adımın sonunda neyi doğruladığını söylerim.

**Yazıyla eşleşme.** Karpathy'nin yazısında da altı başlık vardır, ama bölüşüm farklıdır: (1) Become one with the data, (2) Set up the end-to-end training/evaluation skeleton + get dumb baselines, (3) Overfit, (4) Regularize, (5) Tune, (6) Squeeze out the juice. Bu derste "başlangıç kaybını doğrula" ve "tek batch'e ezberlet" ayrı adımdır; yazıda ikisi de 2. başlığın alt maddesidir. Dersin 5. adımı yazının 3. ve 4. başlığını, dersin 6. adımı yazının 5. ve 6. başlığını birleştirir. "İnsan başarısı" ve "ağın hemen önünde çizdir" maddeleri yazıda 2. başlıktadır; burada veriyle ilgili oldukları için 1. adımdadır.

#### Adım 1: Veriyi tanı

- Binlerce örneğe gerçekten bak: görüntü, etiket, ham metin. Yinelenen, bozuk, yanlış etiketli örnek ara.
- Sınıf dağılımını say. Dengesiz mi?
- Aykırı örnekleri sırala ve incele; çoğu zaman veri ya da önişleme hatasını gösterir.
- Ağın yapacağı işi kendin yap: bu girdiden etiketi çıkarabiliyor musun? İnsan başarısı bir üst sınır fikri verir.
- Ağa giren veriyi *ağın hemen önünde* çizdir (`x, y = batch` satırından hemen sonra). Veri artırma ve önişleme hataları burada görünür.

#### Adım 2: Uçtan uca iskelet ve basit temel çizgi

- Yanlış yapması zor bir model kur: doğrusal sınıflandırıcı ya da küçük bir ağ.
- Tohumu sabitle (Konu 7). Veri artırmayı kapat. Değerlendirmeyi tam doğrulama kümesinde yap, batch'lerin düzleştirilmiş kaybıyla değil.
- **Temel çizgi (baseline):** hiçbir şey öğrenmeyen en iyi tahmin. Sınıflandırmada hep en sık sınıfı söyleyen model. Kayıp ölçütü olarak sınıf oranları `π_c` ile sabit tahminin kaybı `H(π) = −Σ_c π_c ln π_c` olur. Modelin bunu geçmesi gerekir.
- Girdiyi sıfırla ve eğit. Sonuç gerçek girdiyle eğitilenden kötü olmalı. Değilse model girdiyi kullanmıyordur.
- Karpathy'nin bu başlıktaki öteki maddeleri: oyuncak modelin kapasitesini biraz artırınca eğitim kaybı düşmeli; sabit bir test batch'inin tahminlerini eğitim boyunca çizdir (oynaklık öğrenme oranının çok büyük ya da küçük olduğunu gösterir); önce özel bir durumu çalışır yaz, sonra genelleştir ve aynı sonucu aldığını doğrula (önce döngülü kod, sonra vektörleştirme).

#### Adım 3: Başlangıç kaybını doğrula

*C* sınıflı, softmax ve çapraz entropili bir ağda, ilklendirme sonrası ilk batch'te tahmin kabaca düzgün dağılımdır: `p_c ≈ 1/C`. Doğru sınıfın kaybı:

![Formül: L_0 = -\ln \frac{1}{C} = \ln C](gorsel/k3-form-01.png)

![Türetme kartı: Adım 3: Başlangıç kaybını doğrula](gorsel/k3-tur-01.png)

*Türetme kartı: Adım 3: Başlangıç kaybını doğrula (adımlar numaralı).*

Örnekler: *C* = 10 için ln 10 = 2,3026. *C* = 1000 için ln 1000 = 6,9078.

**Okuma kuralı.** İlk kayıp ln *C*'den çok büyükse (ör. 10 sınıfta 25) son katmanın çıkışı çok büyüktür: son katmanın ağırlıklarını küçült (ilklendirme, Ders 3.4). ln *C*'den belirgin biçimde küçükse çoğu zaman etiket ya da veri sızıntısı vardır; çünkü şansın çok altına inen kayıp rastgele ağda beklenmez (küçük sapmalar olağandır: aşağıdaki çıktıda 1,6082 < 1,6094). (İstisna: sapmayı sınıf oranlarına kurduysan beklenen değer *H*(*π*)'dir.)

Regresyon ve dengesiz sınıflar için ince ayar: son katman sapmasını hedefin ortalamasına kur. Hedef ortalaması 50 ise çıkış sapmasını 50 yap. Pozitif:negatif oranı 1:10 ise sapmayı, başlangıç olasılığı 0,1 olacak biçimde kur (Karpathy'nin örneği; tam oran 1/11 ≈ 0,09 olur). Sigmoid çıkışta *σ*(*b*) = 0,1 için *b* = ln(0,1/0,9) ≈ −2,20 olur. Böylece ilk adımlar boşuna "ortalamayı bulmakla" geçmez.

#### Adım 4: Tek batch'e ezberlet

- Tek bir küçük batch al (2 ile 16 örnek yeterli). Düzenlileştirmeyi, veri artırmayı, dropout'u kapat.
- Bu batch üzerinde yüzlerce adım eğit. Kayıp sıfıra yaklaşmalı; tahmin ve etiket örtüşmeli.
- İnmiyorsa hat bozuktur. Hatalı olabilecekler: kayıp fonksiyonu, etiketler, veri yükleyici, öğrenme oranı, `optimizer.zero_grad()` eksikliği, parametrelerin eniyileyiciye verilmemesi.

Şekil 3 karar akışını gösterir.

![Tek batch testi karar akışı](gorsel/k3-sek-03.png)

*Şekil 3. Tek batch testi. "Hayır" yolu, hatanın eğitimin kendisinde (veri hattı ve düzenleme dışında) olduğunu gösterir.*

#### Adım 5: Önce aşırı öğren, sonra düzenlileştir

- Model eğitim kümesinde yüksek başarıya çıkamıyorsa kapasite ya da eniyileme sorunu vardır. Düzenlileştirme eklemek yardım etmez.
- Önce kapasiteyi artır; eğitim kaybı düşsün. Basit, kanıtlanmış bir mimariyle başla (ilgili bir makalede iş gören en basit mimari). Karmaşıklığı tek tek ekle; her eklemenin işe yaradığını doğrula.
- Adam için 3×10⁻⁴ güvenli bir başlangıç noktasıdır (Karpathy): Adam kötü öğrenme oranını daha çok bağışlar. Karpathy'ye göre iyi ayarlanmış SGD evrişimli ağlarda Adam'ı neredeyse her zaman az farkla geçer; ama SGD'nin iyi öğrenme oranı aralığı çok daha dardır.
- Öğrenme oranı çizelgesinin varsayılanına güvenme. Önce sabit oranla başla; azaltmayı en sona bırak.
- Sonra eğitim–doğrulama farkı büyürse düzenlileştir. Karpathy'nin sırası: daha çok gerçek veri (en iyi düzenlileştirici); veri artırma; önceden eğitilmiş ağdan başlama; daha küçük girdi boyutu; daha küçük model; daha küçük batch (BatchNorm istatistiği gürültülenir); dropout (az ve dikkatli; BatchNorm ile iyi geçinmez); ağırlık sönümü; erken durdurma; son olarak daha büyük model ve erken durdurma (Ders 3.5).

#### Adım 6: Ayarla

- Izgara (grid) araması yerine rastgele arama kullan. Ağ bazı hiperparametrelere çok daha duyarlıdır; ızgara aynı değeri tekrar tekrar dener, rastgele arama duyarlı eksende daha çok farklı değer dener. Google'ın Tuning Playbook'u keşif aşamasında noktaları daha düzgün yayan yarı rastgele (quasi-random) aramayı önerir.
- Öğrenme oranını logaritmik ölçekte tara (ör. 10⁻⁵ ile 10⁻¹ arası).
- Son aşamada (yazının "Squeeze out the juice" başlığı): topluluk (ensemble) ve daha uzun eğitim. Karpathy topluluğun doğruluğa yaklaşık %2 kattığını söyler. Ağlar çoğu zaman beklenenden uzun süre iyileşmeye devam eder.

#### İzlenecek istatistikler

**Gradyan normu.** Tüm parametre gradyanlarının tek vektör sayıldığı ℓ₂ normu:

![Formül: \lVert g \rVert = \sqrt{\sum_{k} \lVert g_k \rVert^2}](gorsel/k3-form-02.png)

*g*ₖ = *k*. parametre tensörünün gradyanı. Sağlıklı eğitimde norm düzgün biçimde azalır ya da dalgalanır. Ani sıçrama patlama başlangıcıdır (Ders 3.4). Katman katman sürekli 1e-6 gibi küçük değer kaybolan gradyanı gösterir (Ders 3.4).

**Güncelleme/ağırlık oranı.** Bir adımda ağırlığın ne kadar değiştiğini ağırlığın büyüklüğüne oranlarız:

![Formül: r = \frac{\lVert \Delta w \rVert}{\lVert w \rVert}](gorsel/k3-form-03.png)

![Türetme kartı: İzlenecek istatistikler](gorsel/k3-tur-02.png)

*Türetme kartı: İzlenecek istatistikler (adımlar numaralı).*

**Dikkat.** 10⁻³ bir kanun değil, kaba bir başlangıç ölçüsüdür. Mimariye, eniyileyiciye ve eğitim aşamasına göre değişir. Önemli olan katmanların birbirine göre oranıdır: biri diğerlerinden 100 kat küçük ya da büyükse bakmaya değer.

Şekil 4 oranı logaritmik eksende gösterir.

![Güncelleme ağırlık oranı için logaritmik eksen ve iyi bölge](gorsel/k3-sek-04.png)

*Şekil 4. Güncelleme/ağırlık oranı için logaritmik eksen. Yeşil bölge kaba hedef aralığıdır; sınırlar kesin değildir.*

**Aktivasyon histogramı ve ölü birim oranı.** Her katmanın çıkışının ortalamasına, standart sapmasına ve histogramına bak. Hepsi sıfıra yığılıyorsa sinyal kayboluyor; uç değerlere yığılıyorsa doygunluk var (Ders 3.1, 3.4).

ReLU için **ölü birim oranı**: tüm batch boyunca hiç ateşlenmeyen (çıkışı hep 0 olan) birimlerin oranı:

![Formül: \text{ölü oran} = \frac{\#\{\, j : h_{ij} = 0 \;\; \forall i \,\}}{J}](gorsel/k3-form-04.png)

*h*ᵢⱼ = *i*. örneğin *j*. birimdeki ReLU çıkışı; *J* = birim sayısı; *i* tüm batch örneklerini gezer. Oran yüksekse (özellikle başlangıçtan sonra yükseliyorsa) öğrenme oranı çok büyük olmuş ya da ilklendirme kötü olabilir (ölü ReLU, Ders 3.1).

#### Kayıp eğrisi teşhis tablosu

![Tablo](gorsel/k3-tab-01.png)

#### Sık hata: softmax'ı iki kez uygulamak

PyTorch'ta `nn.CrossEntropyLoss` logit bekler ve softmax'ı kendi içinde uygular. Modelin çıkışına softmax koyup sonra bu kayba verirsen softmax iki kez uygulanır. Ağ yine "öğrenir", ama kayıp eğrisi ve gradyan bozulur. Sayısal örneği "Elle örnek" bölümünde hesaplarız.

![Beş birimli ReLU katmanında beş örnek için ateşleme tablosu](gorsel/k3-sek-05.png)

*Şekil 5. Beş birimli bir ReLU katmanının beş örnekteki çıkışı. Satırı tümüyle 0 olan birim ölüdür: birim 2 ve birim 4. Ölü oran 2/5 = 0,4. Birim 1, 3 ve 5 bazı örneklerde 0 verir ama ölü değildir.*

### Elle örnek

#### Örnek 1: Başlangıç kaybı

5 sınıflı problem: ln 5 = 1,6094. Aşağıdaki NumPy kodu bunu doğrular. Son katman Kaiming ölçeğinde ilklendirilince ilk kayıp 1,7498; ölçeği 0,01 ile çarpınca 1,6082; ölçeği 10 ile çarpınca 18,1007 çıkar. Büyük çıkış ölçeği ilk kaybı şişirir; bu yüzden son katmanı küçük ilklendiririz.

#### Örnek 2: Güncelleme/ağırlık oranı

Bir katmanın ‖*w*‖ = 12,0, ‖*g*‖ = 0,5 ve *η* = 0,1 olsun (düz SGD).

![Türetme kartı: Örnek 2: Güncelleme/ağırlık oranı](gorsel/k3-tur-03.png)

*Türetme kartı: Örnek 2: Güncelleme/ağırlık oranı (adımlar numaralı).*

#### Örnek 3: Ölü birim oranı

Şekil 5'teki tabloda 5 birimden 2'sinin tüm satırı 0. Oran 2/5 = 0,4.

#### Örnek 4: Softmax'ı iki kez uygulamak

3 sınıflı logit *z* = [2, 0, −1], doğru sınıf 0.

![Türetme kartı: Örnek 4: Softmax'ı iki kez uygulamak](gorsel/k3-tur-04.png)

*Türetme kartı: Örnek 4: Softmax'ı iki kez uygulamak (adımlar numaralı).*

#### Örnek 5: Gerçek bir tek batch koşusu

Aşağıdaki NumPy koşusunda 16 örnek, 5 sınıf, rastgele etiket var. Rastgele etiketi ezberlemek için ağın gerçekten kapasitesi olmalı. Kayıp 1,93'ten 0,010'a iner. Güncelleme/ağırlık oranı başta 10⁻² civarındadır (log₁₀ = −2,00); kayıp ve gradyan küçüldükçe `10^(−3,8)`'e düşer. Düz SGD'de *r* = *η*‖*g*‖/‖*w*‖ olduğundan, gradyan küçülünce oranın düşmesi beklenir.

### Kod: sıfırdan

Önce NumPy: iki katmanlı ağ, tek batch, başlangıç kaybı, gradyan normu, güncelleme/ağırlık oranı, ölü birim oranı. Her şey elle yazılır; PyTorch gerekmez.

```
# Ders 26: tek batch testi, başlangıç kaybı, güncelleme/ağırlık oranı ve ölü birim oranı (yalnız NumPy)
import numpy as np

rng = np.random.default_rng(0)
N, D, H, C = 16, 20, 32, 5            # örnek, girdi, gizli birim, sınıf sayısı
X = rng.normal(size=(N, D))           # tek batch: 16 örnek
y = rng.integers(0, C, size=N)        # rastgele etiket: ezberlemek dışında çare yok

def log_softmax(z):
    z = z - z.max(axis=1, keepdims=True)                  # kaydırma: kararlılık
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))

def ilkle(son_olcek=1.0):
    # Kaiming ilklendirme (ReLU için); son katman son_olcek ile çarpılır
    W1 = rng.normal(0, np.sqrt(2.0 / D), size=(H, D)); b1 = np.zeros(H)
    W2 = rng.normal(0, np.sqrt(1.0 / H), size=(C, H)) * son_olcek; b2 = np.zeros(C)
    return [W1, b1, W2, b2]

def ileri_geri(P, X, y):
    W1, b1, W2, b2 = P
    a1 = X @ W1.T + b1                    # (N,H)
    h1 = np.maximum(a1, 0.0)              # ReLU
    z = h1 @ W2.T + b2                    # (N,C) logit
    lp = log_softmax(z)
    kayip = -lp[np.arange(len(y)), y].mean()
    dz = np.exp(lp); dz[np.arange(len(y)), y] -= 1.0; dz /= len(y)   # p - y, bölü N
    dW2 = dz.T @ h1; db2 = dz.sum(0)
    dh1 = dz @ W2; da1 = dh1 * (a1 > 0)
    dW1 = da1.T @ X; db1 = da1.sum(0)
    return kayip, [dW1, db1, dW2, db2], h1

# --- 1) Başlangıç kaybı: beklenen log C ---
print("log C                     :", round(float(np.log(C)), 4))
for olcek in (0.01, 1.0, 10.0):
    P = ilkle(olcek)
    k, _, _ = ileri_geri(P, X, y)
    print(f"ilk kayıp, son katman x{olcek:<5g}: {k:.4f}")

# --- 2) Tek batch'e ezberletme + izleme ---
P = ilkle(1.0)
lr = 0.1
print("\nadım  kayıp    gradyan_norm  güncelleme/ağırlık(W1)  ölü_birim_oranı")
for adim in range(1, 301):
    k, g, h1 = ileri_geri(P, X, y)
    if adim in (1, 2, 5, 10, 50, 100, 200, 300):
        gn = np.sqrt(sum((gi ** 2).sum() for gi in g))
        oran = lr * np.linalg.norm(g[0]) / np.linalg.norm(P[0])   # SGD: ||lr*g|| / ||w||
        olu = float(np.mean((h1 > 0).sum(axis=0) == 0))           # hiçbir örnekte ateşlenmeyen birim
        print(f"{adim:4d}  {k:.4f}   {gn:10.4f}    {oran:12.5f} (log10={np.log10(oran):6.2f})   {olu:.3f}")
    for p, gi in zip(P, g):
        p -= lr * gi
k, _, _ = ileri_geri(P, X, y)
print("son kayıp:", round(float(k), 6))

# --- 3) Elle örnek doğrulaması: iki kez softmax ---
z = np.array([[2.0, 0.0, -1.0]])
p = np.exp(log_softmax(z))
print("\nbir kez softmax p        :", np.round(p, 3))
print("kayıp (doğru sınıf 0)    :", round(float(-np.log(p[0, 0])), 3))
p2 = np.exp(log_softmax(p))
print("iki kez softmax p'       :", np.round(p2, 3))
print("kayıp (iki kez)          :", round(float(-np.log(p2[0, 0])), 3))
print("iki kez softmax kayıp tabanı (C=3) :", round(float(np.log((np.e + 2) / np.e)), 3))

# --- 4) Ölçek örneği: lr=0.1, ||w||=12, ||g||=0.5 ---
w_norm, g_norm, lr_ = 12.0, 0.5, 0.1
oran = lr_ * g_norm / w_norm
print("\nörnek oran:", round(oran, 5), "log10:", round(float(np.log10(oran)), 2))
print("C=10  log C:", round(float(np.log(10)), 4), "| C=1000  log C:", round(float(np.log(1000)), 4))
```

Bu kodun bu makinedeki çıktısı (NumPy, tohum 0):

```
log C                     : 1.6094
ilk kayıp, son katman x0.01 : 1.6082
ilk kayıp, son katman x1    : 1.7498
ilk kayıp, son katman x10   : 18.1007

adım  kayıp    gradyan_norm  güncelleme/ağırlık(W1)  ölü_birim_oranı
   1  1.9339       1.6123         0.00990 (log10= -2.00)   0.000
   2  1.6909       1.4115         0.00916 (log10= -2.04)   0.000
   5  1.2387       1.0207         0.00758 (log10= -2.12)   0.000
  10  0.8457       0.7550         0.00585 (log10= -2.23)   0.000
  50  0.1327       0.2022         0.00158 (log10= -2.80)   0.000
 100  0.0459       0.0830         0.00064 (log10= -3.19)   0.000
 200  0.0174       0.0351         0.00027 (log10= -3.57)   0.000
 300  0.0102       0.0215         0.00016 (log10= -3.80)   0.000
son kayıp: 0.010174

bir kez softmax p        : [[0.844 0.114 0.042]]
kayıp (doğru sınıf 0)    : 0.17
iki kez softmax p'       : [[0.518 0.25  0.232]]
kayıp (iki kez)          : 0.658
iki kez softmax kayıp tabanı (C=3) : 0.551

örnek oran: 0.00417 log10: -2.38
C=10  log C: 2.3026 | C=1000  log C: 6.9078
```

Şimdi PyTorch karşılığı. Forward hook'u (`register_forward_hook`) her ReLU'nun çıkışını yakalar. Gradyan normu için `clip_grad_norm_` sonsuz eşikle çağrılır; kırpma yapmaz, yalnız toplam normu döndürür.

```
# Ders 26 (PyTorch): tek batch testi + gradyan normu, güncelleme/ağırlık oranı ve ölü birim izleme
import math
import torch
from torch import nn


class Izleyici:
    """Forward hook ile ReLU çıktılarında ölü birim oranını, adım başına güncelleme/ağırlık oranını ölçer."""

    def __init__(self, model):
        self.model = model
        self.olu_oran = {}                                   # katman adı -> ölü birim oranı
        self.hist = {}                                       # katman adı -> aktivasyon histogramı (8 kutu)
        self.tutamaklar = []                                 # hook'ları sonra silmek için
        for ad, modul in model.named_modules():
            if isinstance(modul, nn.ReLU):                   # yalnız ReLU çıktılarına bak
                self.tutamaklar.append(modul.register_forward_hook(self._hook(ad)))

    def _hook(self, ad):
        def hook(modul, girdi, cikti):                       # forward hook imzası: (modül, girdiler, çıktı)
            with torch.no_grad():
                # eksen 0 batch: batch boyunca hiç ateşlenmeyen birim = ölü
                aktif = (cikti > 0).flatten(2).any(dim=2).any(dim=0) if cikti.dim() > 2 \
                    else (cikti > 0).any(dim=0)
                self.olu_oran[ad] = 1.0 - aktif.float().mean().item()
                self.hist[ad] = torch.histc(cikti.float().flatten(), bins=8).tolist()   # min-maks aralığını 8 kutuya böl
        return hook

    def gradyan_normu(self):
        # max_norm=inf: kırpma yapmaz, yalnız toplam normu döndürür
        return torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=float("inf")).item()

    def adim_oncesi(self):
        # güncellemeden önce ağırlıkların kopyasını al
        self.eski = {ad: p.detach().clone() for ad, p in self.model.named_parameters() if p.dim() > 1}

    def guncelleme_orani(self):
        # optimizer.step()'ten sonra çağır: ||delta w|| / ||w||, katman başına
        oran = {}
        for ad, p in self.model.named_parameters():
            if ad in self.eski:
                fark = (p.detach() - self.eski[ad]).norm()
                oran[ad] = (fark / p.detach().norm()).item()
        return oran

    def kapat(self):
        for t in self.tutamaklar:
            t.remove()


def tek_batch_testi(model, x, y, kayip_fn, adim=300, lr=1e-3):
    """Tek batch'e ezberletme: kayıp ~0'a inmiyorsa hat bozuktur (kod, veri ya da model)."""
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    iz = Izleyici(model)
    for i in range(1, adim + 1):
        opt.zero_grad(set_to_none=True)                      # eski gradyanı temizle
        kayip = kayip_fn(model(x), y)                        # ileri geçiş + kayıp
        kayip.backward()                                     # geri geçiş
        gn = iz.gradyan_normu()                              # kırpmadan normu oku
        iz.adim_oncesi()                                     # ağırlık kopyası
        opt.step()                                           # güncelle
        if i in (1, 10, 50, 100, adim):
            oran = {k: round(math.log10(v + 1e-12), 2) for k, v in iz.guncelleme_orani().items()}
            print(f"adım {i:4d} kayıp {kayip.item():.4f} grad_norm {gn:.3f} log10(güncelleme/ağırlık) {oran} ölü {iz.olu_oran}")
    print("son aktivasyon histogramları:", iz.hist)
    iz.kapat()
    return kayip.item()


if __name__ == "__main__":
    torch.manual_seed(0)
    C = 5
    model = nn.Sequential(nn.Linear(20, 32), nn.ReLU(), nn.Linear(32, C))
    x = torch.randn(16, 20)
    y = torch.randint(0, C, (16,))
    kayip_fn = nn.CrossEntropyLoss()                         # logit alır; softmax'ı içinde uygular

    with torch.no_grad():                                    # başlangıç kaybı: log C civarı mı?
        print("ilk kayıp:", kayip_fn(model(x), y).item(), "| log C:", math.log(C))
    son = tek_batch_testi(model, x, y, kayip_fn)
    print("son kayıp:", son)                                 # ~0 beklenir
```

Bu kodun CPU'daki çıktısı (PyTorch 2.15, yalnız CPU, tohum 0):

```
ilk kayıp: 1.6773625612258911 | log C: 1.6094379124341003
adım    1 kayıp 1.6774 grad_norm 0.780 log10(güncelleme/ağırlık) {'0.weight': -2.12, '2.weight': -2.0} ölü {'1': 0.0}
adım   10 kayıp 1.5561 grad_norm 0.725 log10(güncelleme/ağırlık) {'0.weight': -2.14, '2.weight': -2.02} ölü {'1': 0.0}
adım   50 kayıp 1.0832 grad_norm 0.592 log10(güncelleme/ağırlık) {'0.weight': -2.18, '2.weight': -2.07} ölü {'1': 0.0}
adım  100 kayıp 0.5626 grad_norm 0.472 log10(güncelleme/ağırlık) {'0.weight': -2.29, '2.weight': -2.22} ölü {'1': 0.0}
adım  300 kayıp 0.0372 grad_norm 0.072 log10(güncelleme/ağırlık) {'0.weight': -3.05, '2.weight': -3.0} ölü {'1': 0.0}
son aktivasyon histogramları: {'1': [337.0, 34.0, 39.0, 37.0, 30.0, 17.0, 10.0, 8.0]}
son kayıp: 0.0372241847217083
```

Kod CPU'da çalıştırıldı. Model ve veri `.cuda()` ile GPU'ya taşınarak da çalıştırıldı (RTX 5070 Ti, PyTorch 2.15, CUDA 13.2, Windows): satırlar CPU çıktısıyla aynı; yalnız son basamaklar farklı (ilk kayıp 1,67736268, son kayıp 0,03722419). Sayılar PyTorch sürümüne ve donanıma göre biraz değişebilir. Adam ile güncelleme/ağırlık oranı başta 10⁻² civarındadır (adım büyüklüğü *η* = 10⁻³ ve ‖*w*‖ küçük olduğu için); gradyan küçüldükçe 10⁻³'e iner.

### Sık yapılan hatalar

**Hata 1: Yanlış eksen.** Belirti: kayıp düşer ama sonuç kötü; ya da hata mesajı yok. Neden: `softmax(dim=...)` yanlış eksende; batch ile öznitelik eksenini karıştırmak; `view` ile eksenleri karıştırmak (eksen sırasını değiştirmek için `permute`/`transpose` gerekir). Denetim (Karpathy'nin "backprop ile bağımlılık çiz" testi): girdiye `requires_grad=True` ver; yalnız *i*. örneğin çıkışlarının toplamını geri yay. Girdi gradyanı yalnız *i*. örnekte sıfır dışı olmalı. Başka örneklerde de sıfır dışıysa batch örnekleri birbirine karışıyordur. (BatchNorm eğitim modunda örnekleri meşru olarak karıştırır; testi `eval()` modunda yap.)

**Hata 2: Softmax'ı iki kez uygulamak.** Belirti: kayıp tabanda takılır (3 sınıfta 0,551). Düzeltme: modelin çıkışı logit olsun; softmax yalnız kayıp içinde uygulansın.

**Hata 3: eval() unutmak.** Belirti: eğitimde iyi, doğrulamada garip dalgalı sonuç. Neden: dropout açık kalır ya da BatchNorm batch istatistiğiyle çalışır. Düzeltme: doğrulama öncesi `model.eval()`, ardından `torch.no_grad()`; eğitime dönünce `model.train()`.

**Hata 4: Veri sızıntısı.** Belirti: doğrulama başarısı gerçeğe aykırı yüksek. Neden: eğitim ve doğrulama örneklerinin kesişmesi; normalizasyon istatistiğinin tüm veriden hesaplanması; aynı kişinin ya da aynı sahnenin iki tarafa düşmesi. Düzeltme: bölmeyi gruba göre yap; istatistiği yalnız eğitimden hesapla.

**Hata 5: Etiket kayması.** Belirti: kayıp düşer, doğruluk şansa yakın kalır. Neden: `shuffle` yaparken girdi ve etiketi ayrı karıştırmak; veri artırma görüntüyü çevirirken kutu ya da maske etiketini çevirmemek; bir kaydırma hatası. Denetim: ağın hemen önünde örnek ve etiketi birlikte çizdir.

**Hata 6: zero\_grad eksik.** Belirti: kayıp önce düşer, sonra patlar; gradyan normu adım adım büyür. Neden: gradyanlar birikir (Konu 1). Düzeltme: her adımda `optimizer.zero_grad()`.

**Hata 7: Kaybı kırpmak.** Belirti: kırpma var ama patlama sürüyor. Neden: kırpılacak olan kayıp değil gradyandır. Düzeltme: `clip_grad_norm_` (Ders 3.4).

**Hata 8: Ayarı tek koşuya dayandırmak.** Belirti: bir koşuda iyi, tekrarında kötü. Neden: tohum farkı. Düzeltme: birden çok tohum (Konu 7).

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** 100 sınıflı bir problemde ilk adımda kayıp 87 çıkıyor. En olası neden hangisidir?

a) Ağ zaten çok iyi öğrenmiş; kayıp bu yüzden büyük görünüyor

b) Veri sızıntısı olmuş; doğrulama kümesi eğitime karışmış

c) Son katmanın çıkışları çok büyük; ağ başta güvenle yanlış tahmin ediyor

d) Öğrenme oranı çok küçük olduğu için ilk adım kaybı yükseltiyor

**Soru 2.** Tek batch testinde 300 adımdan sonra kayıp ln *C* civarında kalıyor. Bu neyi gösterir?

a) Eğitim hattında bir sorun var; tam veriye geçmeden önce düzeltilmeli

b) Model fazla büyük; düzenlileştirme eklemek gerekir

c) Normal bir sonuç; tam veride düşecektir

d) Veri artırma kapalı olduğu için model ezberleyemiyor

**Soru 3.** Bir katmanda log₁₀(Δ*w*/*w*) değeri −6 ölçülüyor; öteki katmanlarda −3 civarı. Ne düşünürsün?

a) Bu katman öteki katmanlardan iyi eğitilmiş; dokunma

b) Bu katmanın gradyanı patlıyor; kırpma eşiğini düşür

c) Sayı hatası; log10 değeri her zaman −3 çıkar

d) Bu katman neredeyse hiç güncellenmiyor; öğrenme oranı, ilklendirme ya da gradyan akışına bak

**Soru 4.** Çıkışına softmax konmuş bir model `nn.CrossEntropyLoss` ile eğitiliyor. Üç sınıfta kayıp 0,56 civarında takılır. Neden?

a) Öğrenme oranı çok küçük olduğu için kayıp bu değerde duruyor ve ilerlemiyor

b) Softmax iki kez uygulanıyor; kayıp ln((*e* + 2)/*e*) ≈ 0,551 tabanının altına inemiyor

c) Üç sınıflı problemlerde kayıp doğal olarak 0,56 civarına yakınsar ve orada kalır

d) Çapraz entropi 0,5'in altına yalnızca ikili sınıflandırma problemlerinde inebilir

**Soru 5.** Eğitim kaybı çok iyi, doğrulama kaybı eğitimden belirgin kötü ve artıyor. Reçeteye göre sıradaki adım nedir?

a) Öğrenme oranını büyüt ve eğitimi uzat

b) Modeli küçült ve eğitim kümesini daralt

c) Düzenlileştir: daha çok veri, veri artırma, ağırlık sönümü, erken durdurma

d) Tek batch testini yinele; hat bozuk olmalı

### Kendin yap

1. **Kaynağa bakmadan yaz:** iki katmanlı bir MLP için başlangıç kaybını, tek batch testini ve güncelleme/ağırlık oranını ölçen bir betik yaz. Beklenen: 10 sınıf için ilk kayıp ≈ 2,30; tek batch'te kayıp 0'a yakın; oranlar 10⁻⁴ ile 10⁻² arasında.
2. **Bozup ölç:** aynı ağın çıkışına bir `softmax` ekleyip `CrossEntropyLoss` ile eğit. Kayıp tabanını (ln((*e* + *C* − 1)/*e*)) hesapla ve ölçtüğünle karşılaştır. Sonra öğrenme oranını 100 kat artır; güncelleme/ağırlık oranının ve ölü birim oranının nasıl değiştiğini kaydet.
3. **Medium yazısı:** başlık önerisi: "Ağım neden öğrenmiyor? Altı ölçümle eğitim hata ayıklama". Üç şekil fikri: (a) reçetenin altı basamaklı merdiveni; (b) dört tipik kayıp eğrisi ve belirti–neden tablosu; (c) kendi ağından katman başına güncelleme/ağırlık oranının logaritmik eksende çizimi.

## Konu 4: Karışık duyarlık (AMP)

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 3.1).** log-sum-exp hilesi neden gerekir? Ne yapar?

**Soru 2 (Ders 3.4).** norm kırpma gradyanın yönünü değiştirir mi?

**Soru 3 (Konu 1).** bir float32 tensörün her elemanı kaç bayt tutar? float16 kaç bayt?

### Neden gerekli

Modern GPU'larda eğitim iki şeyle sınırlanır: bellek ve işlem hızı. Her sayıyı 32 bit yerine 16 bit tutarsan her tensör yarı yer kaplar. Matris çarpımı ve evrişim, 16 bitlik girdileri destekleyen donanım birimlerinde (NVIDIA'da tensör çekirdekleri) daha hızlı çalışabilir. Kazancın büyüklüğü donanıma ve modele bağlıdır; ölçmeden sayı verme (Konu 5).

Ama 16 bit iki şeyi bozar:

- **Aralık dar.** float16'nın en büyük sayısı 65504; en küçük normal sayısı yaklaşık 6,1×10⁻⁵. Küçük gradyanlar sıfıra düşer (alt taşma), büyük aktivasyonlar sonsuza çıkar (taşma).
- **Duyarlık düşük.** Yaklaşık 3 ondalık basamak. Büyük sayıya küçük sayı eklemek işe yaramaz: 1 + 10⁻⁴ = 1.

**Karışık duyarlık (mixed precision)** bu iki sorunu birlikte çözer: ağır işlemleri 16 bitte yap, hassas işlemleri ve ağırlıkları 32 bitte tut; float16 kullanırsan gradyanı *ölçekle* ki küçük değerler kaybolmasın.

### Sezgi

Üç format da bir sayıyı üç parçaya böler: işaret, üs (exponent), mantis (mantissa). Üs aralığı, mantis duyarlığı belirler. Şekil 1 bit düzenini gösterir.

![float32, float16 ve bfloat16 bit düzenleri](gorsel/k4-sek-01.png)

*Şekil 1. Üç formatın bit düzeni; genişlikler bit sayısıyla orantılıdır. bfloat16, float32'nin üs alanını korur ve mantisini 7 bite kırpar. float16 üsten 3 bit vazgeçip mantise verir.*

Şekil 2 aynı farkı sayı doğrusu üzerinde gösterir. Eksen log₁₀ |*x*|'tir; her çentik 10 kat büyüme demektir.

![Üç formatın temsil edebildiği aralıklar logaritmik eksende](gorsel/k4-sek-02.png)

*Şekil 2. Temsil edilebilen mutlak değer aralıkları. float16 dardır; 1e-9 ile 1e-4 arasındaki gradyanların büyük kısmı onun normal aralığının altında kalır, yaklaşık dörtte biri (kodda %27,1) sıfıra yuvarlanır. bfloat16 ve float32 aynı aralığı kapsar.*

Kayıp ölçekleme bu sorunu basit bir hileyle çözer: kaybı büyük bir *S* ile çarp, geri yay, gradyanları *S*'ye böl. Gradyanlar geri yayılırken float16'nın rahat aralığına kayar.

![Kayıp ölçekleme ile gradyan bölgesinin float16 aralığına kayması](gorsel/k4-sek-03.png)

*Şekil 3. Ölçekleme gradyan bölgesini sağa kaydırır (10 tabanında 4,82 basamak). Gradyanlar sıfıra düşen bölgeden normal aralığa gelir. Dikkat: ölçek çok büyükse bölgenin sağ ucu 65504'ü aşar ve taşma olur.*

### Matematik: adım adım

#### 1. Kayan noktalı sayının formülü

Bir sayı üç alanla kodlanır: işaret biti *s* (0 ya da 1), üs alanı *e* (işaretsiz tam sayı), mantis alanı *m* (işaretsiz tam sayı). *p* mantis bit sayısı, *b* üs sapması (bias). Üs *k* bitse *b* = 2ᵏ⁻¹ − 1.

**Normal sayı** (0 < *e* < *e*ₘₐₓ, *e*ₘₐₓ = üs alanının hepsi 1 hâli; bu değer sonsuz ve NaN için ayrılmıştır):

![Formül: x = (-1)^s \cdot 2^{\,e-b} \cdot \left(1 + \frac{m}{2^p}\right)](gorsel/k4-form-01.png)

**Altnormal sayı** (*e* = 0; sıfıra doğru kademeli küçülme):

![Formül: x = (-1)^s \cdot 2^{\,1-b} \cdot \frac{m}{2^p}](gorsel/k4-form-02.png)

Normal sayılarda baştaki "1" gizlidir; saklanmaz. Altnormalde gizli 1 yoktur; bu yüzden sıfıra yaklaştıkça duyarlık azalır.

![Tablo](gorsel/k4-tab-01.png)

**float16 sınırlarının türetilmesi.**

![Türetme kartı: 1. Kayan noktalı sayının formülü](gorsel/k4-tur-01.png)

*Türetme kartı: Kayan noktalı sayının formülü (adımlar numaralı).*

**eps ve yuvarlama hatası.** eps = 1 ile sonraki sayı arasındaki fark = 2⁻ᵖ. En yakına yuvarlamada göreli hata en çok *u* = 2⁻⁽ᵖ⁺¹⁾: float16'da 4,9×10⁻⁴, bfloat16'da 3,9×10⁻³, float32'de 6,0×10⁻⁸.

#### 2. Taşma, alt taşma, duyarlık kaybı

- **Taşma (overflow):** sonuç 65504'ü (daha kesin: 65520 ve üzerini) aşarsa float16'da ∞ olur. Örnek: 256×256 = 65536 taşar. *e*¹² = 162754,8 taşar; softmax'ın ham üsleri bu yüzden float32'de hesaplanır.
- **Alt taşma (underflow):** sonuç 2⁻²⁴'ün yarısına (≈ 2,98×10⁻⁸) eşit ya da ondan küçükse 0'a yuvarlanır (tam yarıda eşitlik çift sayıya, yani 0'a gider). 10⁻⁸ → 0. Aradaki bölgede (altnormal) sayı vardır ama duyarlık düşüktür: 10⁻⁶ float16'da 1,013×10⁻⁶ olur (%1,3 hata).
- **Duyarlık kaybı:** 1 + 10⁻⁴ float16'da 1 kalır, çünkü 1'in yanındaki aralık 9,77×10⁻⁴ ve 10⁻⁴ bunun yarısından küçüktür. 2048 + 1 de 2048 kalır: 2048'de sayılar arası fark 2'dir ve eşitlikte çift sayıya yuvarlanır.

> **Sonuç.** Ağırlık güncellemesi *ηg* çoğu zaman ağırlıktan çok küçüktür (ör. *w* = 1, *ηg* = 10⁻⁴). float16'da bu güncelleme kaybolur. Bu yüzden ana ağırlıklar (master weights) float32 tutulur.

#### 3. Kayıp ölçekleme: neden işe yarar

*S* pozitif bir sabit olsun. Ölçeklenmiş kayıp *L*′ = *S* *L*. Zincir kuralı doğrusaldır; sabit dışarı çıkar:

![Formül: \frac{\partial L'}{\partial \theta} = \frac{\partial (S L)}{\partial \theta} = S\,\frac{\partial L}{\partial \theta}](gorsel/k4-form-03.png)

![Türetme kartı: 3. Kayıp ölçekleme: neden işe yarar](gorsel/k4-tur-02.png)

*Türetme kartı: Kayıp ölçekleme: neden işe yarar (adımlar numaralı).*

**Sayısal örnek.** Gerçek gradyan *g* = 10⁻⁸. float16'ya doğrudan çevirirsen 10⁻⁸ < 2,98×10⁻⁸ olduğundan 0 olur.

![Türetme kartı: 3. Kayıp ölçekleme: neden işe yarar](gorsel/k4-tur-03.png)

*Türetme kartı: Kayıp ölçekleme: neden işe yarar (adımlar numaralı).*

**Ölçek çok büyükse.** En büyük gerçek gradyan 3 olsun. *S* = 65536 ise 3×65536 = 196608 > 65504: taşar, gradyan ∞ olur. Bu adımın güncellemesi atlanır, *S* yarıya iner:

![Türetme kartı: 3. Kayıp ölçekleme: neden işe yarar](gorsel/k4-tur-04.png)

*Türetme kartı: Kayıp ölçekleme: neden işe yarar (adımlar numaralı).*

Bu yüzden ölçek **dinamiktir**: inf/NaN görünce küçültülür; uzun süre sorun yoksa tekrar büyütülür (aşağıda).

#### 4. GradScaler adımları

`torch.amp.GradScaler` şu parametrelerle gelir (varsayılanlar): `init_scale=65536.0`, `growth_factor=2.0`, `backoff_factor=0.5`, `growth_interval=2000`, `enabled=True`. Bir eğitim adımı:

![Türetme kartı: 4. GradScaler adımları](gorsel/k4-tur-05.png)

*Türetme kartı: GradScaler adımları (adımlar numaralı).*

![GradScaler adım akışı](gorsel/k4-sek-04.png)

*Şekil 4. GradScaler adımları. Sorunsuz adım ölçeği zamanla büyütür; inf bulunan adım atlanır ve ölçeği yarıya indirir.*

#### 5. Neden `unscale_` kırpmadan önce?

Kırpma eşiği gerçek gradyan biriminde düşünülür (ör. norm 1,0). Ölçekli gradyanı kırparsan eşik anlamsızlaşır.

![Türetme kartı: 5. Neden unscale_ kırpmadan önce?](gorsel/k4-tur-06.png)

*Türetme kartı: Neden unscale\_ kırpmadan önce? (adımlar numaralı).*

Doğru sıra: `scale(loss).backward()` → `unscale_(opt)` → `clip_grad_norm_` → `step(opt)` → `update()`. PyTorch belgesinin gradyan kırpma örneği de bu sıradadır. Bu makinede ölçüldü (float16, *S* = 2¹⁶, 3 evrişimli küçük model, kırpma eşiği 1,0): `unscale_` çağrılmadan kırpılınca ölçekli norm 1117 idi, norm 1,0'a kırpıldı ve *S*'ye bölününce etkin gradyan normu 1,526×10⁻⁵ = 1/65536 çıktı. Doğru sırada gradyan normu 0,017 idi, eşiğin altında kaldı ve kırpma devreye girmedi. Belgeye göre `unscale_` her optimizer için bir `step` başına yalnız bir kez ve bütün gradyanlar biriktikten sonra çağrılır; iki kez çağırmak `RuntimeError` verir.

**Gradyan biriktirme ile AMP.** *k* mikro batch'i biriktirip tek adım atıyorsan (Konu 6) AMP örnekleri sayfasının sırası şudur:

![Türetme kartı: 5. Neden unscale_ kırpmadan önce?](gorsel/k4-tur-07.png)

*Türetme kartı: Neden unscale\_ kırpmadan önce? (adımlar numaralı).*

Birden çok kayıp varsa her birine ayrı `scaler.scale` uygula. Birden çok optimizer varsa her birine `scaler.step` çağır; `scaler.update()` o iterasyonda bütün optimizer'lar adım attıktan sonra bir kez çağrılır.

#### 6. bfloat16'da ölçekleme neden gerekmez?

bfloat16'nın üs alanı float32 ile aynıdır (8 bit). Aralığı float32 kadardır: en küçük normal sayı 1,18×10⁻³⁸. float32'de temsil edilen gradyanlar bfloat16'da da alt taşmaz. Kaybedilen şey duyarlıktır (mantis 7 bit, eps 7,8×10⁻³); aralık değil. Ölçeklemenin tek amacı aralık kaymasıdır; bu yüzden gerekmez. Belgede bunun karşılığı şudur: `torch.autocast` belgesindeki CPU eğitim örneği (bfloat16) `GradScaler` kullanmaz; AMP örnekleri sayfası ölçeklemeyi float16 gradyanlar için anlatır. "bfloat16'da ölçekleyici gerekmez" cümlesi belgede açıkça yazmaz; yukarıdaki aralık hesabından çıkar. Belge ayrıca bfloat16 ile önceden eğitilmiş çoğu modelin float16 aralığında (en çok 65504) çalışamadığını belirtir: bu modellerde gradyanlar alt taşma yerine taşar ve ölçek 1'in altına inebilir.

#### 7. `autocast` neyi hangi duyarlıkta yapar?

`torch.autocast` bir bağlam yöneticisidir. İçinde her işlemin girdilerini, işlemin listesine göre yeni türe çevirir. Parametrelerin kendisi float32 kalır; çevirme anlık yapılır. CUDA'da varsayılan tür float16, CPU'da bfloat16'dır. Şekil 5, PyTorch belgesindeki listelerin kısa özetidir.

![autocast: float16'da, float32'de ve en geniş türde çalışan işlemler](gorsel/k4-sek-05.png)

*Şekil 5. CUDA'da autocast listelerinden seçmeler (PyTorch belgesi, torch.amp). Liste sürümle değişebilir; tam liste için belgeye bak.*

- **float16'ya inenler:** matris çarpımı ve evrişim ailesi. Bunlar hesabın çoğunu yapar ve 16 bitte hızlanır.
- **float32'de kalanlar:** üstel ve logaritma (taşma, alt taşma riski), toplamlar ve normlar (çok sayıda terimin toplanmasında yuvarlama birikir), softmax ve kayıp fonksiyonları (duyarlık ve kararlılık gerekir), LayerNorm ve GroupNorm.
- `binary_cross_entropy` ve `nn.BCELoss` autocast altında hata verir; `binary_cross_entropy_with_logits` / `BCEWithLogitsLoss` kullan.
- Yalnız ileri geçişi ve kaybı `autocast` içine al; `backward()` dışarıda kalır. Geri geçiş işlemleri, karşılık gelen ileri işlemin türünde çalışır.

#### 8. Bellek ve hız: ne beklemeli?

- **Bellek.** Kalıcı tensörler (ağırlık, gradyan, Adam durumu) float32 kalır. Azalan kısım, geri geçiş için saklanan aktivasyonlardır; bunlar 16 bitte yarı boyuttadır. Ayrıca autocast ağırlıkların 16 bitlik kopyalarını önbellekte tutar. Toplam kazanç 2 kat değil; modele bağlıdır.
- **Örnek ölçüm** (bu makinede, bu modelde: 6 evrişim bloğu 3-64-64-128-128-256-256, BatchNorm + ReLU, batch 128, girdi 3×64×64, SGD momentum; RTX 5070 Ti, GPU canlı sistemle paylaşımlı; 30 adım × 3 tekrar, 10 adım ısınma, medyan). Tepe bellek (`max_memory_allocated`): float32 659 MiB, float16 ve bfloat16 346 MiB (yaklaşık yüzde 53). Adım süresi: float32 TF32 kapalı 27,5 ms; float32 TF32 açık 18,2 ms (cuDNN evrişimi PyTorch varsayılanında TF32 kullanır); float16 + GradScaler 12,4 ms; bfloat16 11,3 ms. TF32 açık float32'ye göre kazanç yaklaşık 1,5 kat (float16) ve 1,6 kat (bfloat16); TF32 kapalı float32'ye göre 2,2 ve 2,4 kat. Bu küçük modelde aktivasyonlar belleğe baskın olduğu için bellek neredeyse yarıya indi; ağırlığı baskın büyük modellerde kazanç daha az olur. "AMP kazancı" taban çizgisine bağlıdır: float32 TF32 açık mı kapalı mı diye yaz.
- **Hız.** Kazanç tensör çekirdeği olan GPU'da ve matris çarpımı/evrişim ağırlıklı modellerde belirir. Küçük modelde ya da veri yüklemesi sınırlıysa görünmeyebilir. Sayıyı kendi donanımında ölç (Konu 5).
- **Doğruluk.** Çoğu zaman aynıdır; ama doğrulayana kadar varsayma. Bir tohumlu koşuyu float32 ve AMP ile karşılaştır.

### Elle örnek

#### Örnek 1: 0,1'in bit düzeni (float16 ve bfloat16)

0,1 = 1,6×2⁻⁴ (çünkü 1,6/16 = 0,1).

![Türetme kartı: Örnek 1: 0,1'in bit düzeni (float16 ve bfloat16)](gorsel/k4-tur-08.png)

*Türetme kartı: Örnek 1: 0,1'in bit düzeni (float16 ve bfloat16) (adımlar numaralı).*

Aşağıdaki NumPy kodu bu üç sonucu aynen üretir.

#### Örnek 2: Bellek aritmetiği

Bir aktivasyon tensörü: şekil (32, 64, 112, 112).

![Türetme kartı: Örnek 2: Bellek aritmetiği](gorsel/k4-tur-09.png)

*Türetme kartı: Örnek 2: Bellek aritmetiği (adımlar numaralı).*

Bu bir hesap, ölçüm değil: tek tensörün boyutudur. Gerçek eğitim belleği ağırlık, gradyan, eniyileyici durumu, çalışma alanı ve önbellek de içerir.

#### Örnek 3: Ölçek dinamiği

Kodun 7. bölümü, `growth_interval=3` ile (yalnız öğretici; varsayılan 2000) bir benzetim yapar. Çıktı: ilk adımda *S* = 65536, tepe gradyan 1 olduğundan 65536 > 65504 taşar; adım atlanır, *S* = 32768. Sonraki üç sorunsuz adımdan sonra *S* tekrar 65536 olur. Adım 5'te tepe gradyan 2'dir: 2×65536 taşar; *S* yine yarıya iner. Ölçek, taşmanın eşiğinde gidip gelir.

### Kod: sıfırdan

Önce NumPy. Bit düzenini ayrıştırır, taşma ve alt taşmayı gösterir, kayıp ölçeklemeyi 1000 rastgele küçük gradyanla dener ve ölçek dinamiğini benzetir. bfloat16 NumPy'da yoktur; float32'nin üst 16 bitini yuvarlayarak biz üretiriz.

```
# Ders 27: float16 sınırları, bit düzeni ve kayıp ölçekleme (yalnız NumPy)
import warnings
import numpy as np

warnings.filterwarnings("ignore")   # float16 taşma uyarılarını sustur; sonucu kendimiz gösteriyoruz

# --- 1) Bit düzenini ayrıştır: işaret | üs | mantis ---
def bit_ayir(x, tur):
    if tur == "float16":
        b = int(np.float16(x).view(np.uint16)); toplam, us_bit, man_bit = 16, 5, 10
    elif tur == "float32":
        b = int(np.float32(x).view(np.uint32)); toplam, us_bit, man_bit = 32, 8, 23
    else:  # bfloat16: float32'nin üst 16 biti (yuvarlamalı kesme aşağıda)
        b = bf16_bit(x); toplam, us_bit, man_bit = 16, 8, 7
    s = format(b, "0{}b".format(toplam))
    return s[0], s[1:1 + us_bit], s[1 + us_bit:], hex(b)

def bf16_bit(x):
    # float32 bitlerini al; alt 16 biti en yakına (eşitlikte çifte) yuvarlayarak at
    b = int(np.float32(x).view(np.uint32))
    yuvarla = 0x7FFF + ((b >> 16) & 1)       # eşitlikte çift sayıya yuvarlama
    return ((b + yuvarla) >> 16) & 0xFFFF

def bf16_deger(x):
    # bfloat16'ya yuvarla, geri float32 olarak döndür
    b = np.uint32(bf16_bit(x)) << np.uint32(16)
    return np.array(b, dtype=np.uint32).view(np.float32)

for tur in ("float32", "float16", "bfloat16"):
    s, u, m, h = bit_ayir(0.1, tur)
    print(f"0.1 {tur:9s} işaret={s} üs={u} mantis={m} ({h})")

# --- 2) Aralık ve duyarlık tablosu ---
f16, f32 = np.finfo(np.float16), np.finfo(np.float32)
print("\nfloat16 : en büyük", float(f16.max), "| en küçük normal", float(f16.tiny),
      "| en küçük altnormal", 2.0 ** -24, "| eps", float(f16.eps))
print("float32 : en büyük", float(f32.max), "| en küçük normal", float(f32.tiny), "| eps", float(f32.eps))
print("bfloat16: en büyük", float(bf16_deger(3.3895e38)), "| en küçük normal", 2.0 ** -126, "| eps", 2.0 ** -7)

# --- 3) Taşma ---
print("\n-- Taşma (overflow) --")
print("float16(70000) =", np.float16(70000))
print("float16(256)*float16(256) =", np.float16(256) * np.float16(256))
print("exp(12) float32 =", np.exp(np.float32(12)), "| float16 =", np.exp(np.float16(12)))

# --- 4) Alt taşma ---
print("\n-- Alt taşma (underflow) --")
for v in (1e-4, 6.0e-5, 1e-6, 3e-8, 1e-8):
    print(f"float16({v:g}) = {float(np.float16(v)):.4g}")

# --- 5) Duyarlık kaybı: büyük sayıya küçük sayı eklemek ---
print("\n-- Duyarlık --")
print("float16: 1 + 0.0001 =", float(np.float16(1) + np.float16(0.0001)))
print("float16: 2048 + 1   =", float(np.float16(2048) + np.float16(1)))
print("float32: 1 + 0.0001 =", np.float32(1) + np.float32(0.0001))

# --- 6) Kayıp ölçekleme: küçük gradyanlar float16'da kaybolur ---
print("\n-- Kayıp ölçekleme --")
rng = np.random.default_rng(0)
grad = (10.0 ** rng.uniform(-9, -4, size=1000)).astype(np.float32)   # küçük gradyanlar
olcek = np.float32(2 ** 16)
dogrudan = grad.astype(np.float16)                                    # ölçeksiz dönüşüm
olcekli = (grad * olcek).astype(np.float16)                           # önce ölçekle
geri = olcekli.astype(np.float32) / olcek                             # float32'de ölçeği geri al
print("sıfıra düşen gradyan oranı, ölçeksiz :", float(np.mean(dogrudan == 0)))
print("sıfıra düşen gradyan oranı, ölçekli  :", float(np.mean(olcekli == 0)))
print("ölçekli yolda en büyük göreli hata    :", float(np.max(np.abs(geri - grad) / grad)))

# --- 7) Ölçek dinamiği (GradScaler mantığının sade benzetimi) ---
print("\n-- Ölçek güncelleme benzetimi (growth_interval=3, yalnız öğretici) --")
olcek, iyi_adim, buyume, kucul, aralik = 65536.0, 0, 2.0, 0.5, 3
gradyan_tepe = [1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0, 1.0, 1.0]   # her adımın en büyük gerçek gradyanı
for adim, g in enumerate(gradyan_tepe, 1):
    olcekli_g = g * olcek
    if olcekli_g > 65504.0:                      # float16'da inf olur
        durum = "inf: adım atlandı"
        olcek *= kucul
        iyi_adim = 0
    else:
        durum = "adım atıldı"
        iyi_adim += 1
        if iyi_adim == aralik:
            olcek *= buyume
            iyi_adim = 0
    print(f"adım {adim}: tepe gradyan*ölçek = {olcekli_g:9.1f} -> {durum}; yeni ölçek = {olcek:.0f}")
```

Bu kodun bu makinedeki çıktısı:

```
0.1 float32   işaret=0 üs=01111011 mantis=10011001100110011001101 (0x3dcccccd)
0.1 float16   işaret=0 üs=01011 mantis=1001100110 (0x2e66)
0.1 bfloat16  işaret=0 üs=01111011 mantis=1001101 (0x3dcd)

float16 : en büyük 65504.0 | en küçük normal 6.103515625e-05 | en küçük altnormal 5.960464477539063e-08 | eps 0.0009765625
float32 : en büyük 3.4028234663852886e+38 | en küçük normal 1.1754943508222875e-38 | eps 1.1920928955078125e-07
bfloat16: en büyük 3.3895313892515355e+38 | en küçük normal 1.1754943508222875e-38 | eps 0.0078125

-- Taşma (overflow) --
float16(70000) = inf
float16(256)*float16(256) = inf
exp(12) float32 = 162754.78 | float16 = inf

-- Alt taşma (underflow) --
float16(0.0001) = 0.0001
float16(6e-05) = 6.002e-05
float16(1e-06) = 1.013e-06
float16(3e-08) = 5.96e-08
float16(1e-08) = 0

-- Duyarlık --
float16: 1 + 0.0001 = 1.0
float16: 2048 + 1   = 2048.0
float32: 1 + 0.0001 = 1.0001

-- Kayıp ölçekleme --
sıfıra düşen gradyan oranı, ölçeksiz : 0.271
sıfıra düşen gradyan oranı, ölçekli  : 0.0
ölçekli yolda en büyük göreli hata    : 0.0004632804775610566

-- Ölçek güncelleme benzetimi (growth_interval=3, yalnız öğretici) --
adım 1: tepe gradyan*ölçek =   65536.0 -> inf: adım atlandı; yeni ölçek = 32768
adım 2: tepe gradyan*ölçek =   32768.0 -> adım atıldı; yeni ölçek = 32768
adım 3: tepe gradyan*ölçek =   32768.0 -> adım atıldı; yeni ölçek = 32768
adım 4: tepe gradyan*ölçek =   32768.0 -> adım atıldı; yeni ölçek = 65536
adım 5: tepe gradyan*ölçek =  131072.0 -> inf: adım atlandı; yeni ölçek = 32768
adım 6: tepe gradyan*ölçek =   32768.0 -> adım atıldı; yeni ölçek = 32768
adım 7: tepe gradyan*ölçek =   32768.0 -> adım atıldı; yeni ölçek = 32768
adım 8: tepe gradyan*ölçek =   32768.0 -> adım atıldı; yeni ölçek = 65536
adım 9: tepe gradyan*ölçek =   65536.0 -> inf: adım atlandı; yeni ölçek = 32768
```

Çıktıyı oku: ölçeksiz dönüşümde gradyanların yüzde 27,1'i sıfıra düşer; 2¹⁶ ile ölçeklenince hiçbiri düşmez ve geri alınan değerin göreli hatası 4,6×10⁻⁴ kalır (float16 yuvarlama sınırı 4,9×10⁻⁴).

**Gerçek modelde ölçüm** (bu makinede, bu modelde: 3 evrişim katmanı, MSE kaybı, batch 16, girdi 3×32×32, RTX 5070 Ti; hedef model çıkışına 10⁻³ ölçeğinde gürültü eklenerek gradyan küçük tutuldu). float16 + autocast, ölçeksiz: parametre gradyanı elemanlarının yüzde 73,4'ü sıfıra düştü; ilk evrişim katmanının gradyanının tamamı sıfır oldu. Kayıp 2¹⁶ ile ölçeklenince sıfıra düşen eleman olmadı. bfloat16'da ölçeksiz de sıfıra düşen olmadı. Uyarı: bfloat16 gradyanı sıfıra düşmedi ama duyarlığı düşüktür; bu denemede float32 gradyanına göre göreli hatası 15,5 çıktı (hedefe uzaklık 10⁻³, bfloat16'nın yuvarlama hatasından 7,8×10⁻³ küçük; uzaklık 10⁻¹ iken hata 0,16). "Ölçeksiz bfloat16 doğru gradyan verir" diye okuma.

Şimdi PyTorch AMP eğitim döngüsü. `torch.cuda.amp` eskidir; güncel API `torch.amp.GradScaler` ve `torch.autocast`'tır. GPU bfloat16'yı destekliyorsa ölçekleyici kapatılır.

```
# Ders 27 (PyTorch): AMP eğitim döngüsü; float16 + GradScaler ya da bfloat16 (ölçeksiz)
import torch
from torch import nn

cihaz = "cuda" if torch.cuda.is_available() else "cpu"
cuda_var = cihaz == "cuda"

# Hangi duyarlık? bfloat16 desteği varsa ölçekleme gerekmez; yoksa float16 + GradScaler
bf16 = cuda_var and torch.cuda.is_bf16_supported()
amp_dtype = torch.bfloat16 if bf16 else torch.float16
olcekleme = cuda_var and not bf16                     # yalnız float16'da GradScaler aç

torch.manual_seed(0)
model = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, 10)).to(cihaz)   # ağırlıklar float32 kalır
opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
kayip_fn = nn.CrossEntropyLoss()
olcekleyici = torch.amp.GradScaler(cihaz, enabled=olcekleme)   # enabled=False ise çağrılar işlem yapmaz

x = torch.randn(256, 64, device=cihaz)
y = torch.randint(0, 10, (256,), device=cihaz)

for adim in range(1, 101):
    opt.zero_grad(set_to_none=True)
    # autocast yalnız ileri geçişi ve kaybı sarar; backward dışarıda
    with torch.autocast(device_type=cihaz, dtype=amp_dtype, enabled=cuda_var):
        cikti = model(x)                              # Linear: float16/bfloat16'da çalışır
        kayip = kayip_fn(cikti, y)                    # cross_entropy: autocast float32'ye çıkarır
    olcekleyici.scale(kayip).backward()               # 1) kaybı ölçekle, 2) geri yay (gradyanlar ölçekli)
    olcekleyici.unscale_(opt)                         # 3) gradyanları gerçek ölçeğe döndür (float32 parametreler üzerinde)
    gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)   # kırpma, ölçek geri alındıktan sonra
    olcekleyici.step(opt)                             # 4) inf/NaN varsa opt.step() atlanır
    olcekleyici.update()                              # 5) ölçeği güncelle (inf: yarıya; uzun süre sorunsuz: ikiye)
    if adim % 25 == 0:
        olcek = olcekleyici.get_scale() if olcekleme else 1.0
        print(f"adım {adim:3d} kayıp {kayip.item():.4f} grad_norm {gn.item():.3f} ölçek {olcek}")

# Çıkarım: autocast yeterli, GradScaler gerekmez
model.eval()
with torch.no_grad(), torch.autocast(device_type=cihaz, dtype=amp_dtype, enabled=cuda_var):
    dogruluk = (model(x).argmax(dim=1) == y).float().mean().item()
print("doğruluk:", dogruluk)
```

Bu kodun CPU'daki çıktısı (PyTorch 2.15, yalnız CPU, tohum 0):

```
adım  25 kayıp 1.8739 grad_norm 0.305 ölçek 1.0
adım  50 kayıp 1.3591 grad_norm 0.337 ölçek 1.0
adım  75 kayıp 0.8466 grad_norm 0.298 ölçek 1.0
adım 100 kayıp 0.4560 grad_norm 0.228 ölçek 1.0
doğruluk: 0.99609375
```

Aynı kodun GPU'daki çıktısı (RTX 5070 Ti, PyTorch 2.15, CUDA 13.2, Windows). `torch.cuda.is_bf16_supported()` doğru döndüğü için kod bfloat16 yolunu seçer ve ölçekleyici kapalı kalır (ölçek 1,0):

```
adım  25 kayıp 1.8518 grad_norm 0.316 ölçek 1.0
adım  50 kayıp 1.3181 grad_norm 0.349 ölçek 1.0
adım  75 kayıp 0.7934 grad_norm 0.304 ölçek 1.0
adım 100 kayıp 0.4176 grad_norm 0.223 ölçek 1.0
doğruluk: 0.99609375
```

Float16 + GradScaler yolunu denemek için `bf16 = False` yazıldı (ikinci satırdaki koşul), geri kalan kod aynı. GPU çıktısı:

```
adım  25 kayıp 1.8514 grad_norm 0.316 ölçek 65536.0
adım  50 kayıp 1.3181 grad_norm 0.349 ölçek 65536.0
adım  75 kayıp 0.7939 grad_norm 0.304 ölçek 65536.0
adım 100 kayıp 0.4179 grad_norm 0.223 ölçek 65536.0
doğruluk: 0.99609375
```

Kod CPU'da ve GPU'da (RTX 5070 Ti, PyTorch 2.15, CUDA 13.2, Windows) çalıştırıldı. CPU'da `enabled=False` olduğundan döngü sıradan float32 eğitimidir; ölçek 1,0 görünür. GPU'da varsayılan yol bfloat16'dır; float16 + GradScaler zorlanınca ölçek 100 adımda 65536 kaldı (taşma olmadı; `growth_interval=2000` dolmadı). Ayrı bir denemede GPU'da `Linear` çıkışı float16, `cross_entropy` kaybı float32, parametre ve gradyan float32 çıktı; CPU'da `torch.autocast("cpu", dtype=torch.bfloat16)` ile `Linear` çıkışı bfloat16, kayıp float32 çıktı. `torch.autocast`, `torch.amp.GradScaler(device, enabled=...)`, `scale`, `unscale_`, `step`, `update`, `get_scale` docs.pytorch.org (torch.amp ve AMP örnekleri) ile karşılaştırıldı. Hız ve bellek için bu makinede ölçülmüş örnek sayılar "8. Bellek ve hız" bölümündedir; kendi GPU'nda yine ölç.

### Sık yapılan hatalar

**Hata 1: Kırpmadan önce unscale\_ yok.** Belirti: AMP'de eğitim yavaşlar ya da durur; kırpma her adımda devrededir. Neden: ölçekli gradyan kırpılır. Düzeltme: `scaler.unscale_(optimizer)`, sonra `clip_grad_norm_`.

**Hata 2: backward()'u autocast içine almak.** Belirti: çoğu zaman görünür bir hata yoktur; ama PyTorch belgesi autocast altında geri geçişi önermez. Neden: geri işlemler zaten karşılık gelen ileri işlemin türünde çalışır; autocast yalnız ileri geçişi ve kaybı sarmalıdır. Düzeltme: `backward()` bağlamın dışında.

**Hata 3: Kayıp NaN, ölçek sürekli düşüyor.** Belirti: `get_scale()` her adım yarıya iner; adımlar atlanır. Neden: gradyanlar gerçekten taşıyor ya da NaN üretiyor (öğrenme oranı, kötü veri, kararsız bir işlem). Ölçeği küçültmek yalnız ölçeklemenin yol açtığı taşmayı çözer; modelin kendi ürettiği inf/NaN'ı çözmez. Düzeltme: float32 ile aynı koşuyu dene; NaN oluşuyorsa AMP'nin dışında bir sorun vardır.

**Hata 4: float16'da BCELoss.** Belirti: autocast altında hata. Düzeltme: `BCEWithLogitsLoss` kullan; modelin son katmanına sigmoid koyma.

**Hata 5: Çıkarımda ölçekleyici.** Belirti: gereksiz kod. Düzeltme: çıkarımda yalnız `autocast` yeterli; `GradScaler` gradyan içindir.

**Hata 6: Her cihazda GradScaler'ı zorla açmak.** Belirti: işe yaramayan kod ve kod karışıklığı. PyTorch 2.15'te `torch.amp.GradScaler("cpu", enabled=True)` uyarı vermedi; `scale`, `step`, `update` hatasız çalıştı ve ölçek 65536,0 kaldı (denendi). bfloat16 ölçek gerektirmez. Düzeltme: `enabled` bayrağını cihaza ve türe bağla (örnek koddaki gibi).

**Hata 7: İlk adım atlanınca çizelge uyarısı.** Belirti: öğrenme oranı çizelgesinin "optimizer.step()'ten önce çağrıldı" uyarısı. Neden: ilk adımlarda ölçek büyük olduğu için taşma ve adım atlama olabilir; `optimizer.step()` atlanır ama çizelge ilerler. PyTorch 2.15'te (CUDA, `StepLR`) denendi: uyarı gerçekten çıkar (`Detected call of lr_scheduler.step() before optimizer.step()`), ama yalnız eğitimin ilk adımı atlanırsa ve yalnız bir kez. İlk adım sorunsuz, ikinci adım atlanırsa uyarı çıkmaz (ölçek 65536'dan 32768'e indi, uyarı sayısı 0). Taşmayı tetiklemek için kayıp elle 1e30 ile çarpıldı. Bu zararsızdır; çizelgeyi yine de `optimizer.step()`'ten sonra çağır.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** bfloat16, aynı 16 bit içinde float16'ya göre neyi takas eder?

a) Aralığı daraltır, duyarlığı artırır; küçük gradyanlar için daha güvenlidir

b) Duyarlığı azaltır, aralığı float32 düzeyine çıkarır; ölçekleme gereksizleşir

c) İşaret bitini atar; böylece mantise bir bit daha ayırır

d) Üs ve mantisi birbirinden bağımsız yapar; böylece taşma hiç olmaz

**Soru 2.** Kayıp ölçekleme için *S* neden 2'nin kuvveti seçilir?

a) Çünkü *S* 2'nin kuvveti olunca gradyanlar ne taşar ne alt taşar

b) Çünkü GPU yalnızca 2'nin kuvveti olan sayılarla çarpma yapabilir

c) Çünkü ölçek 2'nin kuvveti olunca geri yayılım daha az adım ister

d) Çünkü 2'nin kuvvetiyle çarpmak yalnız üs alanını değiştirir, mantis aynı kalır

**Soru 3.** AMP döngüsünde gradyan norm kırpması kullanıyorsun. Doğru sıra hangisidir?

a) scale(loss).backward() → unscale\_(opt) → clip\_grad\_norm\_ → step(opt) → update()

b) scale(loss).backward() → clip\_grad\_norm\_ → unscale\_(opt) → step(opt) → update()

c) clip\_grad\_norm\_ → scale(loss).backward() → unscale\_(opt) → update() → step(opt)

d) unscale\_(opt) → scale(loss).backward() → clip\_grad\_norm\_ → update() → step(opt)

**Soru 4.** GradScaler bir adımda gradyanlarda inf bulursa ne olur?

a) Ağırlıklar yarım adımla güncellenir ve ölçek aynı kalır

b) İnf değerler 0'a çevrilir, adım normal atılır ve ölçek ikiye katlanır

c) optimizer.step() atlanır, ağırlıklar değişmez ve ölçek yarıya iner

d) Eğitim hata verip durur; inf yönetimi elle yapılır

**Soru 5.** autocast ile bile ana ağırlıklar neden float32 tutulur?

a) Çünkü float16 ağırlıklar GPU belleğine sığmaz

b) Çünkü küçük güncellemeler (*ηg*) float16'da büyük ağırlığa eklenirken yuvarlanıp kaybolur

c) Çünkü matris çarpımı float32 ağırlık olmadan çalışmaz

d) Çünkü ağırlıklar hiçbir zaman çevrilemez; autocast onları atlar

### Kendin yap

1. **Kaynağa bakmadan yaz:** bir float16 sayıyı (ör. 0,3) elle bitlerine ayır ve NumPy ile doğrula. Beklenen: işaret 0, üs alanı −2 + 15 = 13, mantis 0,2×1024 ≈ 205; değer ≈ 0,30005.
2. **Bozup ölç:** NumPy kodunda ölçeği 2⁴, 2¹⁰, 2¹⁶, 2²⁴ yap. Her birinde (a) sıfıra düşen gradyan oranını, (b) inf olan gradyan oranını, (c) geri alınan gradyanın göreli hatasını yaz. Ölçek büyüdükçe önce alt taşma azalır, sonra taşma başlar: hangi ölçekte kırıldığını bul.
3. **Medium yazısı:** başlık önerisi: "float16'da gradyanlar nasıl kayboluyor? Kayıp ölçeklemeyi sıfırdan anlamak". Üç şekil fikri: (a) üç formatın bit düzeni; (b) log eksende aralıklar ve gradyan bölgesi; (c) ölçekleme öncesi ve sonrası gradyan histogramı.

## Konu 5: Performans: profil çıkarma, bellek biçimi, torch.compile

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Konu 1).** bir tensörün adımı (stride) nedir? `transpose` neden kopya üretmez?

**Soru 2 (Konu 2).** `DataLoader`'da `num_workers` ve `pin_memory` ne işe yarar?

**Soru 3 (Konu 4).** float16 eğitiminde gradyanı neden ölçekleriz?

### Neden gerekli

Bir eğitim yavaşsa en çok yapılan hata, tahminle hızlandırmaktır: "model büyük, o halde derleyeyim". Yavaşlık çoğu zaman başka yerdedir: veri yükleme, CPU–GPU aktarımı, Python yükü. Yanlış yeri hızlandırmak toplam süreyi neredeyse hiç değiştirmez.

Bunun sayısal nedeni Amdahl yasasıdır. Toplam sürenin *f* oranını oluşturan bir parçayı *s* kat hızlandırırsan toplam hızlanma:

![Formül: \text{hızlanma} = \frac{1}{(1-f) + f/s}](gorsel/k5-form-01.png)

*f* = hızlandırılan parçanın toplam süre içindeki payı (0 ile 1 arası). *s* = o parçanın kaç kat hızlandığı. Örnek: adımın %50'si veri bekleme, %10'u aktarım, %40'ı model olsun. Modeli 2 kat hızlandırırsan (*f* = 0,4, *s* = 2):

![Formül: \frac{1}{0{,}6 + 0{,}4/2} = \frac{1}{0{,}8} = 1{,}25](gorsel/k5-form-02.png)

Toplam hızlanma yalnız 1,25 kat. Veri yüklemeyi 2 kat hızlandırsaydın (*f* = 0,5): 1/(0,5 + 0,25) = 1,33 kat olurdu. Sıra önemlidir: önce ölç, sonra en büyük payı hızlandır.

### Sezgi

Bir eğitim adımı bir boru hattıdır. Darboğaz hattın en yavaş halkasıdır.

![Veri boru hattı: diskten GPU modeline](gorsel/k5-sek-01.png)

*Şekil 1. Bir eğitim adımının halkaları ve ölçüm bölümleri. Üç süre: veri yükleme, aktarım, hesap.*

GPU işleri **eşzamansızdır** (asynchronous). Python bir çekirdek (kernel) çağırınca GPU'ya "şunu yap" diye bir iş bırakır ve hemen ilerler. GPU işi arkada sürdürür. Bu yüzden zamanı doğrudan `time.perf_counter()` ile okursan yalnız işi *başlatma* süresini ölçersin.

![CPU ve GPU şeritlerinde eşzamansız çalışma; yanlış ve doğru zaman okuma noktaları](gorsel/k5-sek-02.png)

*Şekil 2. CPU üç çekirdeği hızla kuyruğa koyar ve ilerler. İlk kesikli çizgide saat okunursa GPU işi henüz bitmemiştir. Doğru okuma `synchronize`'dan sonradır.*

Bellek biçimi de hızı etkiler. Aynı tensör bellekte iki sırayla durabilir. Şekil 3, küçük bir tensörde farkı gösterir.

![NCHW ve channels_last bellek sıraları](gorsel/k5-sek-03.png)

*Şekil 3. Aynı 12 sayı iki bellek sırasında. channels\_last'ta bir pikselin bütün kanalları yan yana durur; evrişim çekirdekleri çoğu zaman bunu sever. Mantıksal şekil değişmez; yalnız adımlar değişir.*

### Nasıl çalışır: adım adım

#### 1. Darboğaz bulma sırası

Adım süresi, üst üste binme yoksa üç parçanın toplamıdır:

![Formül: T = t_{\text{veri}} + t_{\text{aktarım}} + t_{\text{hesap}}](gorsel/k5-form-03.png)

*t*ᵥₑᵣᵢ = eğitim döngüsünün veri yükleyiciden batch beklediği süre. `t_(aktarım)` = batch'in GPU'ya kopyalanma süresi. *t*ₕₑₛₐₚ = ileri geçiş, geri geçiş ve eniyileyici adımı. Sırayla şunları dene:

1. **Veri:** yalnız `for batch in loader: pass` döngüsünü zamanla. Model yok. Bu süre adım süresine yakınsa darboğaz veridir. `num_workers` artırınca düşüyor mu? Ayrıca döngü içinde `veri_bekleme` süresini ölç: `batch`'i alma anıyla önceki adımın bitişi arasındaki fark.
2. **Sentetik girdi:** aynı batch'i GPU'da hazır tutup modeli yalnız onunla çalıştır. Hız belirgin artıyorsa darboğaz veri hattıdır (okuma, artırma, aktarım).
3. **Aktarım:** `x.to(cihaz)` süresini `synchronize` ile ölç. `pin_memory` ve `non_blocking` burada etkilidir.
4. **Hesap:** model ileri-geri süresini CUDA olaylarıyla ölç. Burada `channels_last`, AMP (Konu 4), `torch.compile` devreye girer.
5. **İşlem düzeyi:** `torch.profiler` hangi işlemin ne kadar sürdüğünü gösterir.
6. **İpucu:** `nvidia-smi`'de GPU kullanımı düşük ve dalgalıysa GPU çoğu zaman iş bekliyor demektir; bu genellikle veri ya da CPU tarafı sorunudur.

#### 2. GPU zamanını doğru ölçmek

CUDA çağrıları eşzamansızdır (Şekil 2). İki doğru yol vardır:

- `torch.cuda.synchronize()`: GPU'nun kuyruktaki bütün işi bitirmesini bekler. Saat okumadan önce ve sonra çağır.
- CUDA olayları: `torch.cuda.Event(enable_timing=True)` ile `record()` çağır; sonra `synchronize()` yap; `başla.elapsed_time(bitir)` milisaniye verir. PyTorch'un `torch.compile` öğreticisi de zamanı bu yöntemle ölçer ve bunu en doğru yöntem olarak anar.

**Ölçüm** (RTX 5070 Ti; GPU başka işlerle paylaşımlı): 5 kez 4096×4096 float32 matris çarpımı `synchronize` olmadan 0,17 ms, `perf_counter` ile `synchronize` arasında 25,9 ms, CUDA olaylarıyla 24,7 ms ölçüldü (10 tekrar, 3 ısınma). Fark yaklaşık 150 kat.

**Dikkat.** `synchronize` hattı durdurur. Yalnız ölçerken kullan. Eğitim döngüsünde her adımda `loss.item()` ya da `.cpu()` çağırmak da örtük bir senkronizasyondur; GPU'nun önden gitmesini engeller. Ayar rehberinin listesindeki öteki örtük senkronizasyonlar: `print(cuda_tensor)`, `cuda_tensor.nonzero()`, CUDA tensörünün sonucuna bağlı Python `if`'i ve cihazlar arası kopyalar. Kaybı belli aralıklarla oku.

#### 3. Ölçüm yöntemi: ısınma, tekrar, ortalama, sapma

![Türetme kartı: 3. Ölçüm yöntemi: ısınma, tekrar, ortalama, sapma](gorsel/k5-tur-01.png)

*Türetme kartı: Ölçüm yöntemi: ısınma, tekrar, ortalama, sapma (adımlar numaralı).*

Hesap örneği (varsayımsal ölçümler, ms): 10,2; 9,8; 10,0; 10,4; 9,6.

![Türetme kartı: 3. Ölçüm yöntemi: ısınma, tekrar, ortalama, sapma](gorsel/k5-tur-02.png)

*Türetme kartı: Ölçüm yöntemi: ısınma, tekrar, ortalama, sapma (adımlar numaralı).*

#### 4. `channels_last`

Şekil (*N*, *C*, *H*, *W*) olan bir tensörün standart (NCHW) adımları (*CHW*, *HW*, *W*, 1)'dir. `channels_last` şekli aynı gösterir ama belleği (*N*, *H*, *W*, *C*) sırasında tutar. Adımlar:

![Formül: \text{NCHW: } (CHW,\ HW,\ W,\ 1) \qquad \text{channels\_last: } (HWC,\ 1,\ WC,\ C)](gorsel/k5-form-04.png)

Sayısal doğrulama (*N*, *C*, *H*, *W*) = (2, 3, 4, 5):

![Türetme kartı: 4. channels_last](gorsel/k5-tur-03.png)

*Türetme kartı: channels\_last (adımlar numaralı).*

Evrişim çekirdekleri (cuDNN) çoğu zaman NHWC düzeniyle daha verimli çalışır; PyTorch'un ayar rehberi, evrişimli ağlarda AMP ile birlikte `channels_last` kullanmayı önerir ve desteğin "deneysel" olduğunu belirtir. Kazanç modele ve donanıma bağlıdır; ölç.

- Kullanım: `model = model.to(memory_format=torch.channels_last)` ve `x = x.to(memory_format=torch.channels_last)`.
- Doğrulama: `x.is_contiguous(memory_format=torch.channels_last)`; `x.stride()`.
- İkisini birlikte yap: bu güvenli ve açık yoldur. Yalnız birini yaparsan bellek biçimi uyuşmayabilir ve katmanlar arasında dönüşüm (kopya) gerekebilir; ama bu kesin değildir, aşağıdaki ölçüme bak.

**Ölçüm** (bu makinede, bu modelde; genelleme yapma). Model: 6 evrişim bloğu (Conv-BatchNorm-ReLU, kanallar 3-64-64-128-128-256-256), girdi 128×3×64×64, SGD momentum, eğitim adımı, RTX 5070 Ti, GPU canlı sistemle paylaşımlı. Her ölçüm 3 tekrar × 40 adım, 15 adım ısınma; iki sıralamada tekrarlandı.

![Tablo](gorsel/k5-tab-01.png)

Yorum: bu makinede ve bu modelde channels\_last float32'de yaklaşık 4 kat yavaştı, bfloat16'da yaklaşık 1,5 kat hızlıydı. bfloat16'da yalnız modeli ya da yalnız girdiyi çevirmek, ikisini birden çevirmekle aynı hıza ulaştı: "yalnız birini yaparsan kazanç silinir" bu modelde ölçümle doğrulanmadı. Başka model, donanım ve sürümde sonuç değişebilir. Kural: channels\_last'ı açmadan önce kendi modelinde, kendi hesap türünde ölç.

#### 5. `cudnn.benchmark`

`torch.backends.cudnn.benchmark = True`: cuDNN, her *yeni* girdi yapılandırması için (şekil, tür, evrişim parametreleri) birkaç algoritmayı dener, en hızlısını seçer ve önbelleğe koyar. Girdi şekli sabitse ilk denemeden sonra hızlı algoritma kullanılır. Girdi şekli sürekli değişiyorsa her yeni şekil yeniden deneme maliyeti getirir; bu durumda kapat. PyTorch ayar rehberi bu otomatik seçimin deterministik olmayabileceğini de söyler (Konu 7).

**Ölçüm** (bu makinede, RTX 5070 Ti; 3 evrişimli küçük model 3-64-128-128, batch 16, ileri geçiş, her bayrak ayrı süreçte): `benchmark=True` ilk çağrıyı 81 ms'den 844 ms'ye çıkardı. Girdi boyutu her çağrıda değişince (64'ten 120'ye, 8'er adımla) her yeni boyutta 230-320 ms arama maliyeti çıktı; aynı boyutlar ikinci turda önbellekten geldi (1-4 ms). Kararlı hızda bu küçük modelde fark görünmedi (2,9 ms ikisinde de).

#### 6. `pin_memory` ve `non_blocking`

- Normal ("pageable") ana bellek işletim sistemi tarafından disk takasına alınabilir; GPU'nun DMA birimi ondan doğrudan okuyamaz. Sürücü önce geçici sabit belleğe kopyalar.
- **Sabitlenmiş (pinned, page-locked)** bellek takasa alınmaz. Kopya doğrudan yapılır ve eşzamansız olabilir.
- `DataLoader(pin_memory=True)` batch'leri sabitler. Sonra `x.to(cihaz, non_blocking=True)` çağrısı CPU'yu beklemeden döner; kopya GPU işleriyle üst üste binebilir.
- Bedel: sabit bellek takasa gidemez; çok kullanırsan sistem belleği sıkışır.
- `non_blocking`, sabitlenmemiş kaynakla anlamlı bir kazanç vermez. GPU'dan CPU'ya `non_blocking` kopyada veriyi okumadan önce senkronize et.

**Ölçüm** (bu makinede, RTX 5070 Ti; 64 MiB float32 tensör, GPU'ya kopya, medyan): sabitlenmemiş bellekten 7,5 ms (8,4 GB/s), sabitlenmişten 1,9 ms (32 GB/s); yaklaşık 3,8 kat. `non_blocking=True` sabitlenmiş kaynakla çağrıyı 0,1 ms'de CPU'ya döndürdü; sabitlenmemiş kaynakla çağrı yine yaklaşık 7,7 ms bekledi. GPU'dan sabitlenmiş bir CPU tensörüne `non_blocking` kopyada, `synchronize`'dan önce okunan değer eskiydi (başlangıç değeri -1,0 görüldü); sonra doğru değerler geldi.

#### 7. Küçük ama bedava ayarlar

- `optimizer.zero_grad(set_to_none=True)`: gradyanları sıfırlamak yerine `None` yapar; bellek yazma işlemini azaltır; geri geçiş gradyanı eklemek yerine doğrudan atar. (PyTorch ayar rehberi; sayısal davranışın sıfırlamadan farklı olduğunu not eder.) Güncel sürümlerde (2.15 dahil) `set_to_none=True` zaten varsayılandır.
- Doğrulamada `torch.no_grad()`.
- Bir `Conv2d`'in hemen ardından `BatchNorm2d` geliyorsa `bias=False`: BatchNorm ortalamayı çıkardığı için sapma işe yaramaz.
- Batch boyutunu belleğin elverdiği kadar büyüt.

#### 8. `torch.compile`

`torch.compile`, PyTorch kodunu çalışma anında (JIT) derleyip hızlı çekirdeklere çevirir. Kodun çoğu değişmez. Modül için `model = torch.compile(model)`; fonksiyon için `@torch.compile`.

![torch.compile boru hattı ve graf kırılması](gorsel/k5-sek-04.png)

*Şekil 4. torch.compile boru hattı. Kırılma hata değildir; kod yine doğru çalışır, ama kırılma noktasında optimizasyon fırsatı kaybolur.*

**Ne yapar?**

1. **İzleme (tracing):** TorchDynamo, Python kodunu çalıştırırken PyTorch işlemlerini bulur ve bir **graf** yakalar (graf yakalama). PyTorch öğreticisine göre izlenmesi zor kod hata ya da sessiz yanlışlık yerine *graf kırılması* üretir.
2. **Arka uç (backend):** yakalanan graf bir derleyiciye verilir. Varsayılan arka uç `inductor`'dur (`torch.compile` belgesi: "performans ile yük arasında iyi bir denge"). GPU'da kaynaştırılmış çekirdekler üretir.
3. **Kaynaştırma (fusion):** art arda gelen eleman bazlı işlemler tek çekirdekte birleşir. Öğreticiye göre hızlanmanın kaynakları Python yükünün ve GPU okuma/yazma trafiğinin azalmasıdır.

**Kaynaştırma neden hızlandırır?** Eleman bazlı işlemler bellek bant genişliğiyle sınırlıdır: işlem süresi hesaptan çok okuma/yazma miktarına bağlıdır. PyTorch ayar rehberindeki GELU yaklaşımını sayalım: *y* = 0,5 *x* (1 + erf(*x*/1,41421)). *N* elemanlı *x* için eager modda her işlem ayrı çekirdek:

![Türetme kartı: 8. torch.compile](gorsel/k5-tur-04.png)

*Türetme kartı: torch.compile (adımlar numaralı).*

Trafik oranı 11/2 = 5,5. Bu kuramsal bir üst sınırdır, ölçüm değildir: gerçek kazanç çekirdek başlatma yüküne, önbelleğe ve donanıma bağlıdır.

**Graf kırılması.** Bir çekirdeğin sonucu Python'a dönmeli ve bir `if` bu sonuca bağlıysa Dynamo grafı orada keser: öncesi derlenir, `if` Python'da çalışır, sonrası ayrı graf olur. Kırılma sayısı arttıkça kazanç azalır. Görmek için `torch._logging.set_logs(graph_breaks=True)`. Kırılmayı hata yapmak için `torch.compile(f, fullgraph=True)`: ilk kırılmada hata verir. PyTorch 2.15'te hem CPU hem CUDA tensörüyle, `backend="eager"` ile denendi: `print` çağrısı ve veriye bağlı `if y.sum() > 0` ikisi de `fullgraph=True` ile hata verdi (sırasıyla `Unsupported: Failed to trace builtin operator` ve `Unsupported: Data-dependent branching`); `torch._dynamo.explain` ikisinde de 1 kırılma, 2 graf saydı. `if x.sum().item() > 0` biçimi de `fullgraph=True` ile hata verdi (`UserError`, "data-dependent expression" iletisiyle). Veriye bağlı dalı graf içinde tutmak için öğretici `torch.cond`'u önerir.

**Yeniden derleme.** Derlenmiş kod, izleme sırasında yapılan varsayımlara (girdi şekli, tür, cihaz, `requires_grad` gibi) bağlıdır. Varsayım bozulursa yeniden derleme olur. Tipik örnek: son batch'in boyutu küçüktür. `dynamic` parametresi (belgeye göre): `None` (varsayılan) değişimi algılar ve daha dinamik biçimde yeniden derler; `True` baştan dinamik şekille derler; `False` hep özelleştirir. Yeniden derleme sayısını azaltmak için `drop_last=True` ve sabit şekil kullan.

**Modlar** (`mode` parametresi, belgeye göre):

![Tablo](gorsel/k5-tab-02.png)

**İlk çağrının yavaşlığı.** Derleme ilk çağrıda olur. PyTorch öğreticisinde basit bir fonksiyon için ilk derlenmiş çağrı yaklaşık 0,45 s, eager çağrı yaklaşık 0,04 s sürmüştür (öğreticinin kendi makinesinde; sayı sana ait değildir). Sonraki çağrılar derlenmiş koddan çalışır.

![Çağrı sayısına göre eager ve compile süresi, ısınma bölgesi](gorsel/k5-sek-05.png)

*Şekil 5. Şematik süre profili (ölçüm değil). Derleme yatırım gibidir: ilk çağrıda pahalıdır, ısındıktan sonra her çağrıda kazandırır.*

**Başa baş sayısı.** Derleme süresi `t_c`, eager çağrı süresi *t*ₑ, derlenmiş çağrı süresi `t_d` olsun. Derleme şu çağrı sayısından sonra kâr eder:

![Formül: n^{*} = \frac{t_c}{t_e - t_d}](gorsel/k5-form-05.png)

Varsayımsal örnek: `t_c = 40` s, *t*ₑ = 100 ms, `t_d = 60` ms. *n*\* = 40/0,04 = 1000 çağrı. Kısa bir deneyde derleme zarar verebilir; uzun bir eğitimde kâr eder.

**Gereksinimler ve notlar.**

- PyTorch öğreticisi, derleme için bir C++ derleyicisi (g++ gibi) ve Python geliştirme paketi gerektiğini söyler.
- Windows'ta C++ derleyicisi olarak MSVC (`cl`; Visual Studio Build Tools) gerekir ve `cl` PATH'te olmalıdır: `x64 Native Tools` komut isteminden ya da `vcvars64.bat` çalıştırdıktan sonra başlat. Bu makinede Build Tools 2022 kuruluydu ama `cl` PATH'te değildi; bu yüzden `torch.compile(model)` ilk çağrıda `InductorError: InvalidCxxCompiler: Compiler: cl is not found` hatası verdi. `vcvars64.bat` ortamında CPU'da varsayılan arka uçla derleme çalıştı (süreler Kod bölümünde). `torch.compile(..., backend="eager")` yalnız Dynamo izlemesini çalıştırır (C++ derlemesi yapmaz); hızlanma vermez, ama graf kırılmasını görmek için yeter.
- GPU'da varsayılan arka uç (inductor) Triton ister. Windows için PyTorch'un resmi tekerleğinde Triton yoktur. Bu makinede (RTX 5070 Ti, PyTorch 2.15 + CUDA 13.2, Windows 11) `torch.compile(model)` GPU modelinde ilk çağrıda `torch._inductor.exc.TritonMissing: Cannot find a working triton installation` hatası verdi (`cl` ortamdayken de). Anlamı: sorun derleyici değil, Triton paketinin yokluğudur; `mode="reduce-overhead"` da aynı hatayı verdi. Linux'ta Triton PyTorch ile kurulur ve GPU derlemesi çalışması beklenir; bu makinede Linux'ta ya da `triton-windows` ile denenmedi. Bu derste GPU'da derlenmiş hız ölçülmedi.
- `torch.compile(model)` bir sarmalayıcı döndürür; `state_dict()` anahtarları `_orig_mod.` önekiyle gelir. Kaydederken özgün modülün `state_dict`'ini kullan.
- Her adımda `torch.compile` çağırma; bir kez çağır, sonra kullan.
- Derlenmiş ve eager çıktılar küçük sayısal farklarla ayrılabilir (kaynaştırma toplama sırasını değiştirir; Konu 7).

#### 9. Bellek ölçümü

- `torch.cuda.reset_peak_memory_stats()` tepe sayacını sıfırlar.
- `torch.cuda.max_memory_allocated()`: başlangıçtan (ya da son sıfırlamadan) beri tensörlerin tuttuğu en yüksek bellek (bayt).
- `nvidia-smi`'de görünen değer bundan büyüktür: PyTorch'un önbellekleyen ayırıcısı (`max_memory_reserved`) ve CUDA bağlamı da yer tutar.
- Ölçümden önce ve sonra `synchronize`; aynı girdi şekli.

#### 10. Profil çıkarma

`torch.profiler.profile` işlem başına CPU ve CUDA süresini toplar. `key_averages().table(sort_by=...)` özet tablo verir: CPU için `cpu_time_total`, CUDA için `cuda_time_total` ile sırala. Çok uzun çalıştırma; birkaç adım yeter. İlk CUDA profil koşusu ek yük taşıyabilir.

### Elle örnek

#### Örnek 1: Amdahl

Adım: veri %50, aktarım %10, model %40. Model 2 kat hızlanırsa toplam 1/(0,6 + 0,2) = 1,25. Veri 2 kat hızlanırsa 1/(0,5 + 0,25) = 1,33. Aktarım 2 kat hızlanırsa 1/(0,9 + 0,05) = 1,05. En büyük pay en çok kazandırır.

#### Örnek 2: Ölçüm istatistiği

Yukarıdaki beş ölçüm: ortalama 10,0, sapma 0,32. İki yöntemin ortalamaları 10,0 ve 9,8 ise fark (0,2) sapmanın (0,32) altında: kazanç kanıtlanmadı. Bu kaba bir ölçüttür; ortalamaları standart hatayla karşılaştırmanın kesin yolu Konu 7'dedir.

#### Örnek 3: Adımlar

(2, 3, 4, 5) şekli için NCHW adımları (60, 20, 5, 1), channels\_last adımları (60, 1, 15, 3). Aşağıdaki NumPy kodu aynı sayıları üretir: `transpose(0,3,1,2)` bir görünüm verir (kopya yok); bellek (*N*, *H*, *W*, *C*) kalır.

#### Örnek 4: Kaynaştırma trafiği

GELU yaklaşımı: eager 11*N*, kaynaştırılmış 2*N* eleman hareketi: kuramsal oran 5,5.

#### Örnek 5: Derleme yatırımı

`t_c = 40` s, *t*ₑ = 100 ms, `t_d = 60` ms: başa baş 1000 çağrı. 300 adımlık bir deneme derlemeye değmez; 100 000 adımlık eğitim değer.

### Kod: sıfırdan

Önce NumPy: zaman ölçüm yardımcı fonksiyonu (ısınma, tekrar, ortalama, sapma, medyan) ve bellek biçimi adımları. Matris küçüktür (256×256); ağır iş yoktur. `sync` parametresi GPU'da `torch.cuda.synchronize` geçirmek içindir.

```
# Ders 28: zaman ölçüm yardımcısı ve bellek biçimi adımları (yalnız NumPy; küçük boyut)
import time
import numpy as np

def zaman_olc(fn, isinma=3, tekrar=10, sync=None):
    """fn()'i isinma kez çalıştırıp at, sonra tekrar kez ölç; (ortalama, sapma, medyan) milisaniye döndür.
    sync: GPU'da her ölçümün başında ve sonunda çağrılacak işlev (ör. torch.cuda.synchronize)."""
    for _ in range(isinma):          # ısınma: ilk çağrı derleme, önbellek, bellek ayırma yükü taşır
        fn()
    if sync: sync()                  # ısınma işleri bitsin
    sureler = []
    for _ in range(tekrar):
        if sync: sync()              # önceki işin bitmesini bekle
        t0 = time.perf_counter()
        fn()
        if sync: sync()              # bu işin bitmesini bekle; yoksa yalnız "başlatma" süresi ölçülür
        sureler.append((time.perf_counter() - t0) * 1000.0)
    s = np.array(sureler)
    return float(s.mean()), float(s.std(ddof=1)), float(np.median(s))

a = np.random.default_rng(0).normal(size=(256, 256)).astype(np.float32)
b = np.random.default_rng(1).normal(size=(256, 256)).astype(np.float32)
ort, sap, med = zaman_olc(lambda: a @ b, isinma=3, tekrar=10)
print(f"256x256 matmul: ortalama {ort:.3f} ms, sapma {sap:.3f} ms, medyan {med:.3f} ms (sayılar makineye göre değişir)")

# --- Bellek biçimi: NCHW ve NHWC (channels_last) adımları, eleman cinsinden ---
N, C, H, W = 2, 3, 4, 5
nchw = np.zeros((N, C, H, W), dtype=np.float32)
print("\nNCHW şekil", nchw.shape, "adım (eleman):", tuple(s // 4 for s in nchw.strides))
# channels_last: bellekte (N,H,W,C) sıralı tut, mantıksal şekli (N,C,H,W) göster
nhwc_bellek = np.zeros((N, H, W, C), dtype=np.float32)
cl = nhwc_bellek.transpose(0, 3, 1, 2)         # görünüm: kopya yok, yalnız adımlar değişir
print("channels_last şekil", cl.shape, "adım (eleman):", tuple(s // 4 for s in cl.strides))
print("aynı mantıksal şekil, farklı bellek sırası; sürekli mi? NCHW:", nchw.flags["C_CONTIGUOUS"],
      "| channels_last:", cl.flags["C_CONTIGUOUS"])

# (n=1, c=2, h=3, w=1) elemanının düz bellek adresi iki düzende
n, c, h, w = 1, 2, 3, 1
adres_nchw = n * (C * H * W) + c * (H * W) + h * W + w
adres_cl = n * (H * W * C) + h * (W * C) + w * C + c
print("eleman (1,2,3,1): NCHW adresi", adres_nchw, "| channels_last adresi", adres_cl)
```

Bu kodun bu makinedeki çıktısı. İlk satırdaki süre bu makineye aittir; başka makinede değişir.

```
256x256 matmul: ortalama 0.257 ms, sapma 0.117 ms, medyan 0.249 ms (sayılar makineye göre değişir)

NCHW şekil (2, 3, 4, 5) adım (eleman): (60, 20, 5, 1)
channels_last şekil (2, 3, 4, 5) adım (eleman): (60, 1, 15, 3)
aynı mantıksal şekil, farklı bellek sırası; sürekli mi? NCHW: True | channels_last: False
eleman (1,2,3,1): NCHW adresi 116 | channels_last adresi 110
```

Şimdi PyTorch: aynı yardımcı fonksiyon CUDA olaylarıyla, bellek ölçümü, `channels_last`, `cudnn.benchmark`, `torch.compile`, `pin_memory` ve profil. Model ve girdi küçüktür.

```
# Ders 28 (PyTorch): zaman ölçümü, bellek ölçümü, channels_last, cudnn.benchmark, torch.compile
import statistics
import time
import torch
from torch import nn

cihaz = "cuda" if torch.cuda.is_available() else "cpu"
cuda_var = cihaz == "cuda"


def zaman_olc(fn, isinma=3, tekrar=10):
    """fn()'in süresini ms olarak ölç; (ortalama, sapma, medyan) döndür. GPU'da CUDA olayları kullanılır."""
    for _ in range(isinma):                              # ısınma: derleme, cudnn seçimi, bellek ayırma burada biter
        fn()
    if cuda_var:
        torch.cuda.synchronize()                         # ısınma işleri bitsin
    sureler = []
    for _ in range(tekrar):
        if cuda_var:
            basla = torch.cuda.Event(enable_timing=True)   # GPU zaman damgası
            bitir = torch.cuda.Event(enable_timing=True)
            basla.record()                               # GPU kuyruğuna "başla" işareti koy
            fn()
            bitir.record()                               # GPU kuyruğuna "bitir" işareti koy
            torch.cuda.synchronize()                     # bitene kadar bekle; yoksa elapsed_time hata verir
            sureler.append(basla.elapsed_time(bitir))    # milisaniye
        else:
            t0 = time.perf_counter()
            fn()
            sureler.append((time.perf_counter() - t0) * 1000.0)
    return statistics.mean(sureler), statistics.stdev(sureler), statistics.median(sureler)


def bellek_olc(fn):
    """fn()'in GPU tepe belleğini MiB olarak döndür (CPU'da None)."""
    if not cuda_var:
        return None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()                 # tepe sayacını sıfırla
    fn()
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 2 ** 20   # tensörlerin tuttuğu en çok bellek (bayt -> MiB)


# Küçük evrişimli model: ölçüm hafif kalsın
model = nn.Sequential(
    nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
    nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
    nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(16, 10),
).to(cihaz)
x = torch.randn(8, 3, 32, 32, device=cihaz)

if cuda_var:
    torch.backends.cudnn.benchmark = True                # girdi şekli sabitse en hızlı evrişim algoritmasını seç

def ileri():
    with torch.no_grad():
        model(x)

print("eager      :", zaman_olc(ileri))

# --- channels_last: model ve girdi aynı bellek biçiminde olmalı ---
model_cl = model.to(memory_format=torch.channels_last)   # Module.to yerinde çalışır: model de değişir
x_cl = x.to(memory_format=torch.channels_last)
print("adımlar NCHW:", x.stride(), "| channels_last:", x_cl.stride())
print("channels_last mi:", x_cl.is_contiguous(memory_format=torch.channels_last))

def ileri_cl():
    with torch.no_grad():
        model_cl(x_cl)

print("channels_last:", zaman_olc(ileri_cl))

# --- torch.compile: ilk çağrı derleme süresini içerir; ısınmadan sonra ölç ---
derli = torch.compile(model_cl)                          # varsayılan: inductor arka ucu, mode=None
def ileri_derli():
    with torch.no_grad():
        derli(x_cl)

t0 = time.perf_counter(); ileri_derli()                  # ilk çağrı: izleme + derleme
if cuda_var: torch.cuda.synchronize()
print("ilk compile çağrısı (ms):", (time.perf_counter() - t0) * 1000.0)
print("compile    :", zaman_olc(ileri_derli))           # ısınmış çağrılar
# mode seçenekleri: "default", "reduce-overhead" (CUDA graph), "max-autotune"
# derli2 = torch.compile(model_cl, mode="max-autotune")   # derleme çok daha uzun sürer

# --- graf kırılmasını görmek için: fullgraph=True ilk kırılmada hata verir ---
# torch._logging.set_logs(graph_breaks=True)             # kırılmaları günlüğe yaz
# torch.compile(model_cl, fullgraph=True)(x_cl)

# --- bellek ---
print("tepe bellek MiB:", bellek_olc(ileri))

# --- veri aktarımı: pin_memory ve non_blocking ---
if cuda_var:
    ana = torch.randn(1024, 1024).pin_memory()           # sabitlenmiş (page-locked) ana bellek
    gpu = ana.to(cihaz, non_blocking=True)               # eşzamansız kopya: CPU beklemeden devam eder
    torch.cuda.synchronize()                             # kopyanın bittiğinden emin ol

# --- profil: hangi işlem zaman yiyor? ---
from torch.profiler import profile, ProfilerActivity
etkinlik = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if cuda_var else [])
with profile(activities=etkinlik, record_shapes=True) as prof:
    ileri()
sirala = "cuda_time_total" if cuda_var else "cpu_time_total"
print(prof.key_averages().table(sort_by=sirala, row_limit=8))
```

PyTorch kodunun CPU'daki çıktısı (PyTorch 2.15, yalnız CPU, 2 iş parçacığı, Windows; MSVC ortamı `vcvars64.bat` ile kurulu, boş derleme önbelleği, `TORCHINDUCTOR_COMPILE_THREADS=1`). Süreler bu makineye aittir, ölçüm gürültülüdür ve kazanç kanıtı değildir:

```
eager      : (0.3882099932525307, 0.06332155911453051, 0.3654999891296029)
adımlar NCHW: (3072, 1024, 32, 1) | channels_last: (3072, 1, 96, 3)
channels_last mi: True
channels_last: (0.7593499962240458, 0.21586996742919648, 0.7171500183176249)
ilk compile çağrısı (ms): 55235.5019999668
compile    : (0.5153600010089576, 0.12778845194948563, 0.4753500106744468)
tepe bellek MiB: None
-----------------------------  ------------  ------------  ------------  ------------  ------------  ------------
                         Name    Self CPU %      Self CPU   CPU total %     CPU total  CPU time avg    # of Calls
-----------------------------  ------------  ------------  ------------  ------------  ------------  ------------
                 aten::conv2d         0.58%      46.700us        49.33%       3.975ms       1.988ms             2
            aten::convolution         2.95%     237.600us        48.75%       3.929ms       1.964ms             2
           aten::_convolution         5.13%     413.500us        45.80%       3.691ms       1.846ms             2
    aten::adaptive_avg_pool2d        12.46%       1.004ms        28.84%       2.324ms       2.324ms             1
             aten::contiguous         4.69%     377.700us        21.19%       1.708ms       1.708ms             1
                   aten::relu         4.90%     394.500us        20.43%       1.647ms     823.350us             2
     aten::mkldnn_convolution        18.76%       1.511ms        19.48%       1.570ms     784.950us             2
                  aten::clone         4.54%     366.100us        16.51%       1.330ms       1.330ms             1
-----------------------------  ------------  ------------  ------------  ------------  ------------  ------------
Self CPU time total: 8.059ms
```

Aynı kodun GPU'daki çıktısı (RTX 5070 Ti, PyTorch 2.15, CUDA 13.2, Windows). `torch.compile` satırında çalışma durur:

```
eager      : (0.42800959572196007, 0.23022256769698352, 0.3959039896726608)
adımlar NCHW: (3072, 1024, 32, 1) | channels_last: (3072, 1, 96, 3)
channels_last mi: True
channels_last: (0.3301376044750214, 0.14479596383191948, 0.294512003660202)
torch._inductor.exc.TritonMissing: Cannot find a working triton installation. Either the package is not installed or it is too old. More information on installing Triton can be found at: https://github.com/triton-lang/triton
```

CPU'da kod hatasız çalıştı. Bu makinede MSVC Build Tools kuruludur ama `cl` PATH'te değildir; `vcvars64.bat` ortamında `torch.compile` varsayılan arka uçla (inductor) CPU'da derlendi. İlk çağrı boş önbellekle 55 s sürdü (ayrı bir denemede, aynı model ve girdi, soğuk önbellekle 40,6 s, sıcak önbellekle 6,7 s ölçüldü). Derlenmiş çağrı bu küçük modelde eager'dan hızlı değildi (medyan 0,48 ms ve 0,37 ms; sapma ortalamanın büyük bir kesri). Küçük bir eleman bazlı fonksiyonda (GELU yaklaşımı, 1 milyon eleman) derlenmiş çağrı daha hızlıydı (medyan 0,129 ms ve 0,553 ms: yaklaşık 4,3 kat; ayrı denemede). GPU'da varsayılan arka uç çalışmadı: Windows için PyTorch tekerleğinde Triton yoktur ve `import triton` bulunamaz. `cl` ortamdayken de aynı hata çıktı. Bu, Windows'a özgü bir kurulum sınırıdır; Linux'ta Triton PyTorch ile gelir ve `torch.compile`'ın GPU'da çalışması beklenir, ama bu makinede Linux'ta denenmedi. GPU'da derlenmiş hız bu makinede ölçülmedi; topluluk paketi `triton-windows` kurulmadı. Aynı kurulumda `backend="eager"`, `"aot_eager"` ve `"cudagraphs"` GPU'da çalıştı (ilk çağrı sırasıyla yaklaşık 189, 265 ve 469 ms) ama derlenmiş hız vermez. GPU'ya özgü öteki konular (`synchronize`, `channels_last`, `cudnn.benchmark`, `pin_memory`) ayrı betiklerle ölçüldü; sonuçlar ilgili bölümlerdeki "Ölçüm" notlarındadır. API'ler docs.pytorch.org belgeleriyle karşılaştırıldı (torch.compile öğreticisi ve API sayfası, ayar rehberi, profiler tarifi).

### Sık yapılan hatalar

**Hata 1: synchronize olmadan GPU zamanı.** Belirti: ölçülen süre gülünç derecede kısa. Neden: yalnız çekirdek başlatma süresini ölçtün (Şekil 2). Düzeltme: `torch.cuda.synchronize()` ya da CUDA olayları.

**Hata 2: İlk çağrıyı ölçmek.** Belirti: çok yavaş, çok değişken ölçüm. Neden: derleme, `cudnn.benchmark` seçimi, bellek ayırma. Düzeltme: ısınma çağrıları at.

**Hata 3: Tek koşuyla karar vermek.** Belirti: aynı kod bir gün hızlı, bir gün yavaş. Neden: gürültü. Düzeltme: tekrar, ortalama ± sapma, medyan; farkı sapmayla karşılaştır.

**Hata 4: Değişken şekille cudnn.benchmark = True.** Belirti: eğitim yavaşlar, her yeni boyutta duraklama. Düzeltme: şekli sabitle (pad, `drop_last`) ya da bayrağı kapat.

**Hata 5: channels\_last'ı yalnız modele uygulamak.** Belirti: kazanç yok ya da yavaşlama olabilir (bellek biçimi uyuşmazsa). Düzeltme: güvenli yol, model ve girdi ikisi de `channels_last`. Bu makinede, bu modelde bfloat16'da yalnız birini çevirmek de ikisini çevirmek kadar hızlıydı; float32'de ise üç birleşimin hepsi NCHW'den yavaştı. Her zaman ölç.

**Hata 6: non\_blocking kopyadan sonra hemen okumak.** Belirti: GPU'dan CPU'ya `non_blocking` kopyada eski ya da yarım veri (bu makinede sabitlenmiş hedefte -1,0 başlangıç değeri okundu). Düzeltme: okumadan önce senkronize et.

**Hata 7: Her adımda .item().** Belirti: GPU kullanımı düşük. Neden: örtük senkronizasyon. Düzeltme: kaybı belli aralıklarla (ör. 50 adımda bir) oku.

**Hata 8: Derlenmiş modelin state\_dict'ini doğrudan kaydetmek.** Belirti: yüklemede anahtar uyuşmazlığı (`_orig_mod.` öneki). Düzeltme: özgün modülden kaydet.

**Hata 9: Peak belleği sıfırlamamak.** Belirti: `max_memory_allocated` öncekinden büyük çıkıyor. Düzeltme: ölçümden önce `reset_peak_memory_stats()`.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Bir GPU işlemini `time.perf_counter()` ile ölçüp 0,2 ms buluyorsun; işlem aslında 15 ms sürüyor. En olası neden hangisidir?

a) perf\_counter GPU'da yanlış çalışır; her zaman çok küçük değer verir

b) GPU işlemleri ilk çağrıda her zaman çok hızlı çalışır

c) CUDA çağrıları eşzamansızdır; saat yalnızca çekirdeği başlatma süresini ölçtü

d) İşlem bellek ayırdığı için süre ölçümden sonra eklenir

**Soru 2.** Eğitim adımının %50'si veri bekleme, %50'si modeldir (aktarım ihmal, üst üste binme yok). `torch.compile` modeli 2 kat hızlandırırsa toplam hızlanma yaklaşık nedir?

a) 2 kat; toplam süre modelin hızıyla belirlenir

b) Yaklaşık 1,33 kat; veri bekleme aynı kalır

c) Yaklaşık 1,5 kat; iki parçanın ortalaması alınır

d) Hiç değişmez; compile veri hattını da yavaşlatır

**Soru 3.** `cudnn.benchmark = True` iken her batch'te girdi boyutu değişiyor. Ne gözlenir?

a) Her batch daha hızlı çalışır; çünkü cuDNN her seferinde en iyi algoritmayı bulur

b) Sonuçlar deterministik olur; çünkü algoritma sabitlenir

c) Hiçbir etkisi olmaz; bayrak yalnız bellek kullanımını değiştirir

d) Her yeni şekil için algoritma denemesi yinelenir; eğitim yavaşlayabilir

**Soru 4.** `torch.compile` ile sarılmış modelin ilk iterasyonu eager'den kat kat yavaş. Doğru yorum hangisidir?

a) Beklenen davranış: ilk çağrı izleme ve derleme içerir; ölçümü ısınma sonrasında yap

b) Derleme başarısız olmuştur; model eager'e düşmüştür

c) Model yanlış yazılmıştır; compile her çağrıda ek yük bindirmemelidir

d) GPU bellek yetersizdir; batch boyutunu küçültmek gerekir

**Soru 5.** Evrişimli bir modelde `channels_last` kullanmak istiyorsun. En güvenli uygulama hangisidir?

a) Yalnız girdiyi `channels_last` yap; modelin biçimine bakma

b) Yalnız modeli `channels_last` yap; girdi şekli zaten aynıdır

c) Hem modeli hem girdiyi `channels_last` yap, sonra kendi hesap türünde ölç

d) Tensörü `view` ile (N,H,W,C)'ye çevir; aynı etkiyi verir

### Kendin yap

1. **Kaynağa bakmadan yaz:** `zaman_olc(fn, isinma, tekrar)` fonksiyonunu yaz; ortalama, sapma ve medyan döndürsün. NumPy matmul (256×256) ile dene. Beklenen: sapma ortalamanın küçük bir kesri; ısınma 0 iken ilk ölçüm diğerlerinden büyük çıkabilir.
2. **Bozup ölç:** `tekrar` sayısını 1, 5, 50 yap. Sapmanın ve medyan ile ortalama farkının nasıl değiştiğini yaz. Sonra ısınmayı 0 yap ve ilk ölçümün ne kadar saptığını kaydet. PyTorch ve GPU'n varsa `synchronize`'ı çıkarıp farkı gör.
3. **Medium yazısı:** başlık önerisi: "Eğitimim neden yavaş? GPU'da zamanı doğru ölçmek ve darboğazı bulmak". Üç şekil fikri: (a) eşzamansız CPU ve GPU şeritleri ve yanlış/doğru saat okuması; (b) boru hattının üç süresi ve Amdahl hızlanma grafiği; (c) NCHW ve channels\_last bellek sırası.

## Konu 6: Çok GPU'lu eğitim: DDP

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Ders 3.3).** mini-batch gradyanı gerçek gradyanın neden yansız tahminidir? Batch boyutu *B* arttıkça varyans nasıl değişir?

**Soru 2 (Ders 3.3).** doğrusal ölçekleme kuralı nedir? Neden warmup ile birlikte kullanılır?

**Soru 3 (Ders 3.4).** BatchNorm küçük batch'te neden bozulur?

### Neden gerekli

Tek GPU iki durumda yetmez: eğitim çok uzun sürer ya da batch belleğe sığmaz. İkisinde de çözüm, işi birkaç GPU'ya bölmektir.

**Veri paralelliği** (data parallelism) en yaygın yoldur. Her GPU modelin *tam bir kopyasını* tutar. Batch'i parçalara böl; her GPU kendi parçasının gradyanını hesaplar. Gradyanları ortala. Hepsi aynı güncellemeyi yapar; kopyalar özdeş kalır.

Zorluk iki yerdedir. Birincisi iletişim: gradyanları GPU'lar arası taşımak zaman alır. İkincisi doğruluk: parçalar, sayma, karıştırma, istatistik ve kayıt dikkatle yönetilmezse sonuç tek GPU'dakinden sessizce sapar. Bu ders ikisini de ele alır.

### Sezgi

![Üç GPU'da veri paralelliği: parçalar, kopyalar, all-reduce](gorsel/k6-sek-01.png)

*Şekil 1. Veri paralelliği: parçala, ayrı ayrı hesapla, gradyanları ortala, aynı güncellemeyi yap.*

**All-reduce** ("herkes toplasın, herkes sonucu alsın") iletişim işlemidir. Basit yol bütün gradyanları bir GPU'ya yollayıp toplamaktır; o GPU darboğaz olur. Halka (ring) yöntemi yükü herkese eşit paylaştırır: vektörü *K* parçaya böl, parçaları halkada dolaştır.

![Dört GPU'lu halka all-reduce](gorsel/k6-sek-02.png)

*Şekil 2. Halka all-reduce (K = 4). Her GPU yalnız sağ komşusuna gönderir. Toplam gönderim süreç sayısına çok az bağlıdır; *K* büyüdükçe 2*S*'ye yaklaşır (*S* = gradyan vektörünün boyutu).*

DDP gradyanları tek seferde değil, **kovalar** (bucket) hâlinde ortalar. Geri geçiş son katmandan başlar; bir kovanın gradyanları hazır olunca onun all-reduce'u başlar ve öteki katmanların geri geçişiyle aynı anda sürer. PyTorch belgesine göre kova başına varsayılan boyut 25 MiB'dir (`bucket_cap_mb`) ve kova indirgemesi geri geçişle örtüşebilir.

Bu düzen bir varsayıma dayanır: her parametre her iterasyonda bir gradyan alır. DDP, bir kovanın bütün gradyanları hazır olunca onu indirger. İleri geçişte kullanılmayan bir parametre varsa (ör. bir dal yalnız bazı girdilerde çalışıyorsa) onun gradyanı hiç gelmez ve kova tamamlanmaz. `find_unused_parameters` (varsayılan `False`) bunun içindir: `True` olunca DDP her ileri geçişten sonra çıktıdan başlayarak autograd grafını gezer ve gradyan almayacak parametreleri baştan "hazır" işaretler. Bedeli her iterasyonda bu taramadır; yalnız gerçekten kullanılmayan parametre varsa aç. `False` iken kullanılmayan parametre olursa DDP uygulamada bir sonraki iterasyonda "önceki iterasyonun indirgemesi bitmedi" türünden bir hata verir. Ayrıca DDP ile sardıktan sonra modelin parametrelerini değiştirme: DDP gradyan indirgeme işlevlerini kurulurken parametrelere bağlar.

![Geri geçiş ve kova all-reduce'unun üst üste binmesi](gorsel/k6-sek-03.png)

*Şekil 3. Kovalı all-reduce, geri geçişle üst üste biner. Kova 1, katman 3'ün gradyanı hazır olur olmaz yola çıkar; sonraki katmanlar hesaplanırken iletişim sürer. Örtüşme olmasaydı iletişim hesap bittikten sonra başlar ve adım uzardı (sağdaki çizgi). Süreler ölçek değildir.*

### Matematik: adım adım

#### 1. Gradyan ortalaması neden tam batch gradyanıdır?

*K* süreç (GPU), her birinde *b* örnek. Toplam *N* = *K* *b* örnek. ℓᵢ(*θ*) = *i*. örneğin kaybı, *θ* = parametreler. Kayıp, batch ortalamasıdır:

![Formül: L(\theta) = \frac{1}{N}\sum_{i=1}^{N} \ell_i(\theta)](gorsel/k6-form-01.png)

Gradyan doğrusaldır; toplamın türevi türevlerin toplamıdır:

![Formül: g = \nabla L = \frac{1}{N}\sum_{i=1}^{N} \nabla \ell_i](gorsel/k6-form-02.png)

Süreç *r*'nin parçası ℬ*r* (*b* örnek). Süreç *r*, kendi ortalama kaybının gradyanını hesaplar:

![Formül: g_r = \frac{1}{b}\sum_{i \in \mathcal{B}_r} \nabla \ell_i](gorsel/k6-form-03.png)

![Türetme kartı: 1. Gradyan ortalaması neden tam batch gradyanıdır?](gorsel/k6-tur-01.png)

*Türetme kartı: Gradyan ortalaması neden tam batch gradyanıdır? (adımlar numaralı, sonuç kutusu en altta).*

**Parçalar eşit değilse** (*n*ᵣ örnek) doğru gradyan ağırlıklı ortalamadır: *g* = Σᵣ(*n*ᵣ/*N*) *g*ᵣ. Düz ortalama küçük parçanın örneklerine fazla ağırlık verir. Örnek: 6 ve 2 örnek. Düz ortalamada her örneğin ağırlığı: rank 0'daki örnekler 1/2·1/6 = 1/12, rank 1'dekiler 1/2·1/2 = 1/4: üç kat. Bu yüzden eğitimde parçalar eşit olmalıdır (aşağıdaki `DistributedSampler` bunu sağlar).

Not: PyTorch belgesi, gradyanların ortalanması nedeniyle kayıp *toplam* ise (ortalama değil) *K* süreçte *b*'lik batch'lerle hesaplanan gradyanın, tek süreçte *Kb*'lik batch'le hesaplanandan *K* kat küçük olacağını söyler (belge bu sayılar için *M* ve *N* harflerini kullanır). Kaybı ortalama olarak tanımla.

#### 2. Halka all-reduce: ne kadar veri taşınır?

Her süreçte *S* elemanlı bir vektör *v*ᵣ olsun. Hedef: her süreçte Σᵣ *v*ᵣ.

![Türetme kartı: 2. Halka all-reduce: ne kadar veri taşınır?](gorsel/k6-tur-02.png)

*Türetme kartı: Halka all-reduce: ne kadar veri taşınır? (adımlar numaralı).*

Karşılaştırma: bütün süreçler vektörünü tek bir sürece yollarsa o süreç (*K* − 1)*S* eleman alır; yük *K* ile büyür. Halka yöntemi bu darboğazı kaldırır. Gerçek kütüphane (NCCL) topolojiye göre farklı algoritmalar seçebilir; mantık aynıdır.

#### 3. `DataParallel` neden önerilmez?

`DataParallel` belgesi açıkça "tek düğümde bile çok GPU'lu eğitim için DDP kullanılması önerilir" der. PyTorch belgelerine göre `DataParallel` tek süreçli ve çok iş parçacıklıdır, yalnız tek makinede çalışır. DDP'ye göre genellikle yavaştır; nedenler: Python'un GIL'i (iş parçacıkları arasında çekişme), her iterasyonda modelin yeniden kopyalanması ve girdilerin dağıtılması, çıktıların toplanması. DDP süreç başına bir GPU kullanır: GIL yok, model bir kez kopyalanır, gradyan iletişimi geri geçişle örtüşür. Çok makineli eğitimi de yalnız DDP destekler. Yeni kodda DDP kullan.

#### 4. Kavramlar: rank, world size, süreç grubu

![Tablo](gorsel/k6-tab-01.png)

Kural: **süreç başına bir GPU**. PyTorch DDP öğreticisi GPU'ların DDP süreçleri arasında paylaşılamayacağını söyler. DDP oluşturulurken parametre ve tamponları senkronlar (öğreticiye göre rank 0'dan yayınlar); bu yüzden süreçlerin başlangıç ağırlıkları aynıdır. Windows'ta öğreticiye göre yalnız Gloo arka ucu desteklenir. Bu makinede doğrulandı: PyTorch 2.15 + CUDA 13.2 Windows tekerleğinde NCCL yoktur; Gloo ise CPU tensörleriyle çalıştı, CUDA tensörüyle `all_reduce` süreci çökertti (Not'a bak).

#### 5. `DistributedSampler` ve `set_epoch`

Her sürecin veri kümesinin ayrık bir alt kümesini görmesi gerekir. `DistributedSampler` bunu yapar. *n* örnek, *K* süreç için:

![Türetme kartı: 5. DistributedSampler ve set_epoch](gorsel/k6-tur-03.png)

*Türetme kartı: DistributedSampler ve set\_epoch (adımlar numaralı).*

Örnek (Şekil 4): *n* = 10, *K* = 4, karıştırma yok. *m* = 3, toplam 12; ekstra indeksler 0 ve 1. Süreç 0: 0, 4, 8; süreç 1: 1, 5, 9; süreç 2: 2, 6, 0\*; süreç 3: 3, 7, 1\* (^\* = tekrar). Bu yüzden doğrulama metriğini sampler ile hesaplarsan iki örnek iki kez sayılır; fark küçüktür ama sıfır değildir. Kesin doğrulama için örnek sayısına göre düzelt ya da doğrulamayı tek süreçte yap.

![On indeksin dört sürece bölüşümü ve dolgu](gorsel/k6-sek-04.png)

*Şekil 4. DistributedSampler bölüşümü (n=10, K=4, karıştırma yok). Her süreç 3 örnek alır. Yıldızlı iki indeks dolgudur; 0 ve 1 numaralı örnekler bir epoch'ta iki kez görülür.*

#### 6. Etkin batch boyutu ve öğrenme oranı

Her süreçte `batch_size` *b* (süreç başına). *K* süreç. Gradyan biriktirme adımı *a* (aşağıda). Bir eniyileyici adımına giren örnek sayısı:

![Formül: B_{\text{etkin}} = b \cdot K \cdot a](gorsel/k6-form-04.png)

Doğrusal ölçekleme kuralı (Ders 3.3): temel batch *B*₀ için iyi bulunmuş öğrenme oranı *η*₀ ise yeni oran *η* = *η*₀·*B*ₑₜₖᵢₙ/*B*₀. Örnek: *b* = 32, *K* = 4, *a* = 2 ise *B*ₑₜₖᵢₙ = 256. Temel *η*₀ = 0,1 (*B*₀ = 64 için): *η* = 0,1×256/64 = 0,4. Bu bir *başlangıç noktasıdır*, kanun değildir; çok büyük batch'te bozulur. Warmup ile birlikte kullan. Kuralın bilinen kaynağı Goyal ve ark. (2017, "Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour", arXiv:1706.02677): ResNet-50'yi momentumlu SGD, doğrusal ölçekleme ve kademeli warmup ile 8192'lik batch'e kadar doğruluk kaybı olmadan eğittiler; daha büyük batch'te doğruluk düştü. Kural SGD için türetildi; Adam türü eniyileyicilerde aynı biçimde geçerli olduğunu varsayma.

#### 7. SyncBatchNorm

DDP'de BatchNorm her süreçte yalnız o sürecin *b* örneğinin istatistiğini kullanır. *b* küçükse istatistik gürültülüdür (Ders 3.4). `SyncBatchNorm` istatistiği bütün süreçlerin örnekleri üzerinden hesaplar. Matematik (eşit parçalar):

![Türetme kartı: 7. SyncBatchNorm](gorsel/k6-tur-04.png)

*Türetme kartı: SyncBatchNorm (adımlar numaralı).*

Bedel: her BatchNorm katmanında ek iletişim. PyTorch belgesi: yalnız DDP ile ve süreç başına tek GPU ile kullanılır; `BatchNorm*D` katmanlarını DDP ile sarmadan önce `SyncBatchNorm.convert_sync_batchnorm(model)` ile dönüştür; senkronizasyon yalnız eğitimde olur, `eval()` modunda kapanır.

#### 8. Kayıt, günlük ve kaydetme: yalnız rank 0

- Her süreç aynı kodu çalıştırır. `print` ve günlükleme `rank == 0` ile sınırlanmazsa çıktı K kez tekrarlanır.
- Kontrol noktasını yalnız rank 0 kaydeder; aksi hâlde K süreç aynı dosyaya yazar. Kaydetmeden sonra `dist.barrier()`: öbür süreçler kayıt bitmeden devam etmesin (DDP öğreticisi bu deseni kullanır).
- DDP sarmalayıcısı parametre anahtarlarına `module.` öneki ekler. Kaydederken `model.module.state_dict()` kullan; yüklerken `map_location` ver (öğretici: aksi hâlde her süreç aynı cihaza yükleyebilir).
- **Dikkat:** `all_reduce` ve `barrier` gibi toplu işlemler *bütün* süreçlerde çağrılmalıdır. Yalnız rank 0'da çağırırsan program sonsuza kadar bekler (kilitlenir).

#### 9. Ölçümleri süreçler arası toplama

Her süreç yalnız kendi parçasının kaybını görür. Raporlanacak değer tüm verinin ortalamasıdır. Ortalamaların ortalaması, parçalar eşit değilse yanlıştır. Doğrusu: ağırlıklı toplam ve sayıyı topla, sonra böl:

![Formül: \bar\ell = \frac{\sum_r \ell_r\, n_r}{\sum_r n_r}](gorsel/k6-form-05.png)

ℓᵣ = süreç *r*'nin ortalama kaybı, *n*ᵣ = örnek sayısı. Örnek: ℓ₀ = 0,50 (*n*₀ = 32), ℓ₁ = 0,70 (*n*₁ = 16). Ortalamaların ortalaması 0,60 yanlış; doğrusu (0,50·32 + 0,70·16)/48 = 27,2/48 = 0,5667. Kodda: `t = tensor([toplam, adet]); dist.all_reduce(t, op=SUM); t[0]/t[1]`. Doğruluk için "doğru sayısı" ve "toplam sayı" aynı biçimde toplanır.

#### 10. `torchrun` ile başlatma

`torchrun`, her GPU için bir süreç açar ve `RANK`, `LOCAL_RANK`, `WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT` ortam değişkenlerini ayarlar (torchrun belgesi). Tek makine, *K* GPU:

```
torchrun --standalone --nnodes=1 --nproc-per-node=4 egitim.py
```

Betikte `dist.init_process_group(backend="nccl")` bu değişkenleri okur; `RANK` ve `WORLD_SIZE`'ı elle verme ve sabit kodlama. `device_ids=[LOCAL_RANK]` ile DDP'yi sar. Çok makinede her makinede `torchrun` çalıştırılır ve bir rendezvous uç noktası verilir (DDP öğreticisi). Windows'ta yalnız `gloo` arka ucu kullanılabilir; bu makinede o da yalnız CPU'da çalıştı.

**Deneme ortamı.** `torchrun` süreçler arası iletişim için yerel TCP bağlantıları kurar ve kendi seçtiği ek portları açar; derslerin yazıldığı makine başka işlerle paylaşımlı olduğu için `torchrun` orada denenmedi. Çok süreçli deneme yine de yapılabilir: iki süreç, `torch.multiprocessing.spawn`, `gloo`, yalnız CPU ve tek boş yüksek port (`MASTER_PORT=29511`) ile çalıştı; sonuçlar aşağıdaki Not'tadır. Kodu önce tek süreçle çalıştır (aşağıdaki iskelet bunu destekler). Çok GPU'lu eğitimi Linux ya da WSL2 ve NCCL ile, uygun bir makinede yap.

#### 11. Gradyan biriktirme (accumulation)

Büyük etkin batch'i belleğe sığdıramıyorsan *a* küçük mikro-batch'in gradyanını biriktirip tek adım at. Her mikro-batch kaybını *a*'ya böl:

![Formül: g = \sum_{j=1}^{a} \nabla \frac{L_j}{a} = \frac{1}{a}\sum_{j=1}^{a} \nabla L_j](gorsel/k6-form-06.png)

*L*ⱼ = *j*. mikro-batch'in ortalama kaybı. Mikro-batch'ler eşit boyutluysa bu, birleşik batch'in ortalama gradyanıdır (bölüm 1'deki aynı hesap). PyTorch gradyanları `.grad`'da zaten biriktirir (Konu 1); bu yüzden `zero_grad` yalnız etkin adımdan sonra çağrılır.

- DDP'de her mikro-batch'in `backward`'ı all-reduce başlatır. Gereksiz iletişimi önlemek için ilk *a* − 1 mikro-batch'te `with model.no_sync():` kullan; ileri geçiş de bağlamın içinde olmalıdır (DDP belgesi). Son mikro-batch'te normal çağır.
- AMP ile (Konu 4): `scaler.step` ve `scaler.update` yalnız etkin adımda çağrılır; PyTorch AMP örnekleri bunu açıkça söyler.
- Öğrenme oranı çizelgesi etkin adım başına ilerler.
- BatchNorm istatistikleri mikro-batch başınadır; biriktirme büyük batch'in BatchNorm davranışını *birebir* taklit etmez.

![İki GPU ve iki mikro-adımla etkin batch kutuları](gorsel/k6-sek-05.png)

*Şekil 5. İki GPU ve iki mikro-adım: bir eniyileyici adımı 128 örnek görür. İlk mikro-adımda iletişim atlanır; ikinci mikro-adımda gradyanlar ortalanır ve eniyileyici çalışır.*

### Elle örnek

#### Örnek 1: Gradyan ortalaması

Dört örneğin gradyanları (tek parametre, sayısal oyuncak): 1, 3, 5, 7. İki GPU, her birinde iki örnek.

![Türetme kartı: Örnek 1: Gradyan ortalaması](gorsel/k6-tur-05.png)

*Türetme kartı: Örnek 1: Gradyan ortalaması (adımlar numaralı).*

#### Örnek 2: Halka all-reduce, *K* = 3, *S* = 3

Vektörler: *v*₀ = [1, 2, 3], *v*₁ = [10, 20, 30], *v*₂ = [100, 200, 300]. Hedef: hepsinde [111, 222, 333]. Parça = tek eleman.

![Tablo](gorsel/k6-tab-02.png)

RS = reduce-scatter, AG = all-gather. Her adımda her süreç 1 eleman gönderdi; toplam 4 adım × 1 = 4 eleman. Formül: 2(*K* − 1)/*K*·*S* = 2·2/3·3 = 4. ✓

#### Örnek 3: Sampler

Şekil 4: *n* = 10, *K* = 4: *m* = 3, toplam 12, ekstra 0 ve 1. `drop_last=True` ile *m* = ⌈(10 − 4)/4⌉ = 2, toplam 8; ilk 8 indeks: süreç 0: 0, 4; süreç 1: 1, 5; süreç 2: 2, 6; süreç 3: 3, 7. İndeks 8 ve 9 o epoch'ta atılır.

#### Örnek 4: Etkin batch ve lr

*b* = 32, *K* = 4, *a* = 2 → 256. Temel *η*₀ = 0,1 (*B*₀ = 64) → *η* = 0,4. *K* = 1 (tek GPU), *a* = 8 ile aynı etkin batch 256 elde edilir; ama BatchNorm istatistiği *b* = 32 örnekten hesaplanır, 256'dan değil.

#### Örnek 5: Ölçüm toplama

ℓ₀ = 0,50 (32 örnek), ℓ₁ = 0,70 (16 örnek): doğru ortalama 0,5667, düz ortalama 0,60 (yanlış).

### Kod: sıfırdan

Önce NumPy: GPU gerekmeden aynı fikirleri sınar. İçeriği: (1) *K* parçanın gradyan ortalamasının tam batch gradyanına eşitliği, (2) eşit olmayan parça, (3) gradyan biriktirme eşitliği, (4) halka all-reduce benzetimi, (5) sampler bölüşümü, (6) ölçüm toplama, (7) etkin batch.

```
# Ders 29: veri paralelliği benzetimi: gradyan ortalaması, halka all-reduce, örnekleyici bölüşümü, ölçüm toplama (yalnız NumPy)
import math
import numpy as np

# --- 1) Parçaların gradyan ortalaması = tüm batch gradyanı (doğrusal regresyon, kayıp = ortalama kare hata) ---
rng = np.random.default_rng(0)
N, D, K = 8, 3, 4                                  # toplam örnek, öznitelik, GPU (süreç) sayısı
X, y, w = rng.normal(size=(N, D)), rng.normal(size=N), rng.normal(size=D)

def gradyan(Xp, yp, w):
    r = Xp @ w - yp                                # kalıntı
    return 2.0 * Xp.T @ r / len(yp)                # d/dw ortalama (r^2)

g_tam = gradyan(X, y, w)                           # tek GPU, 8 örnek
parcalar = np.array_split(np.arange(N), K)         # her "GPU"ya 2 örnek
g_rank = [gradyan(X[i], y[i], w) for i in parcalar]
g_ort = np.mean(g_rank, axis=0)                    # all-reduce sonrası: ortalama
print("tam batch gradyanı     :", np.round(g_tam, 6))
print("rank gradyanları ortalaması:", np.round(g_ort, 6))
print("en büyük fark          :", float(np.abs(g_tam - g_ort).max()))

# parçalar eşit değilse (6+2 gibi) düz ortalama tam batch gradyanını vermez
p2 = [np.arange(0, 6), np.arange(6, 8)]            # 6 + 2 örnek
g_esitsiz = np.mean([gradyan(X[i], y[i], w) for i in p2], axis=0)
print("eşitsiz parça, düz ortalama farkı:", float(np.abs(g_tam - g_esitsiz).max()))

# --- 2) Gradyan biriktirme: 2 mikro-batch, her kayıp 1/2 ile bölünür ---
mb = np.array_split(np.arange(N), 2)
g_bir = sum(gradyan(X[i], y[i], w) / 2 for i in mb)
print("biriktirme farkı        :", float(np.abs(g_tam - g_bir).max()))

# --- 3) Halka (ring) all-reduce benzetimi: K süreç, her süreçte K parçalı vektör ---
def halka_all_reduce(vektorler):
    K = len(vektorler)
    parca = [np.array_split(v.copy(), K) for v in vektorler]       # parca[r][c]: süreç r'nin c. parçası
    # Aşama 1: reduce-scatter, K-1 adım. Adım s'de süreç r, (r - s) mod K. parçasını sağ komşuya gönderir
    for s in range(K - 1):
        gonder = [(r, (r - s) % K, parca[r][(r - s) % K].copy()) for r in range(K)]
        for r, c, veri in gonder:
            parca[(r + 1) % K][c] += veri                          # alıcı toplar
    # şimdi süreç r, (r + 1) mod K. parçanın tam toplamına sahip
    # Aşama 2: all-gather, K-1 adım: tam toplanmış parçalar halkada dolaşır
    for s in range(K - 1):
        gonder = [(r, (r + 1 - s) % K, parca[r][(r + 1 - s) % K].copy()) for r in range(K)]
        for r, c, veri in gonder:
            parca[(r + 1) % K][c] = veri                           # alıcı üzerine yazar
    return [np.concatenate(p) for p in parca]

v = [rng.normal(size=8) for _ in range(K)]                          # her süreçte 8 sayılık gradyan
sonuc = halka_all_reduce(v)
beklenen = np.sum(v, axis=0)
print("\nhalka all-reduce doğru mu? :", all(np.allclose(s, beklenen) for s in sonuc))
S_boy = 8
print("süreç başına gönderilen eleman: ", 2 * (K - 1) * (S_boy // K), "= 2(K-1)/K * S =", 2 * (K - 1) / K * S_boy)

# --- 4) DistributedSampler bölüşümü (mantığın benzetimi, karıştırma yok) ---
def bolustur(n, K, drop_last):
    if drop_last and n % K != 0:
        num_samples = math.ceil((n - K) / K)
    else:
        num_samples = math.ceil(n / K)
    toplam = num_samples * K
    idx = list(range(n))
    if not drop_last:
        idx += (idx * math.ceil((toplam - n) / n))[: toplam - n] if toplam > n else []   # eksik kadar başa dön
    else:
        idx = idx[:toplam]
    return [idx[r:toplam:K] for r in range(K)]

print("\n10 örnek, 4 süreç, drop_last=False:", bolustur(10, 4, False))
print("10 örnek, 4 süreç, drop_last=True :", bolustur(10, 4, True))

# --- 5) Ölçüm toplama: ortalamaların ortalaması yanlış ---
kayip_rank = [0.50, 0.70]; n_rank = [32, 16]
yanlis = float(np.mean(kayip_rank))
dogru = sum(l * n for l, n in zip(kayip_rank, n_rank)) / sum(n_rank)
print("\nortalamaların ortalaması:", round(yanlis, 4), "| ağırlıklı doğru ortalama:", round(dogru, 4))

# --- 6) Etkin batch ve öğrenme oranı ölçekleme ---
b, k, a = 32, 4, 2
etkin = b * k * a
print("etkin batch =", b, "*", k, "*", a, "=", etkin, "| doğrusal ölçekleme: lr = 0.1 * etkin/64 =", 0.1 * etkin / 64)
```

Bu kodun bu makinedeki çıktısı:

```
tam batch gradyanı     : [-0.113863  0.633759 -0.490245]
rank gradyanları ortalaması: [-0.113863  0.633759 -0.490245]
en büyük fark          : 5.551115123125783e-17
eşitsiz parça, düz ortalama farkı: 0.3680697060023934
biriktirme farkı        : 0.0

halka all-reduce doğru mu? : True
süreç başına gönderilen eleman:  12 = 2(K-1)/K * S = 12.0

10 örnek, 4 süreç, drop_last=False: [[0, 4, 8], [1, 5, 9], [2, 6, 0], [3, 7, 1]]
10 örnek, 4 süreç, drop_last=True : [[0, 4], [1, 5], [2, 6], [3, 7]]

ortalamaların ortalaması: 0.6 | ağırlıklı doğru ortalama: 0.5667
etkin batch = 32 * 4 * 2 = 256 | doğrusal ölçekleme: lr = 0.1 * etkin/64 = 0.4
```

Şimdi PyTorch DDP iskeleti. Aynı dosya tek süreçte (`python ddp_iskelet.py`), `torchrun` ile çok süreçte çalışacak biçimde yazıldı: `RANK` ortam değişkeni yoksa dağıtık mod kapalıdır.

```
# Ders 29 (PyTorch): DDP eğitim iskeleti. Tek GPU, CPU ya da torchrun ile çok GPU'da aynı dosya çalışır.
# Çok GPU:  torchrun --standalone --nproc-per-node=2 ddp_iskelet.py
# Tek süreç: python ddp_iskelet.py
import contextlib
import os

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset


def kur():
    """Süreç grubunu kur; (dagitik, rank, yerel_rank, dunya, cihaz) döndür."""
    dagitik = "RANK" in os.environ and "WORLD_SIZE" in os.environ     # torchrun bunları ayarlar
    if not dagitik:
        cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return False, 0, 0, 1, cihaz
    rank = int(os.environ["RANK"])                    # küresel sıra no
    yerel = int(os.environ["LOCAL_RANK"])             # bu makinedeki sıra no = GPU numarası
    dunya = int(os.environ["WORLD_SIZE"])             # toplam süreç sayısı
    if torch.cuda.is_available():
        torch.cuda.set_device(yerel)                  # bu süreç yalnız kendi GPU'sunu kullansın
        cihaz = torch.device("cuda", yerel)
        backend = "nccl"                              # GPU için önerilen arka uç
    else:
        cihaz = torch.device("cpu")
        backend = "gloo"                              # CPU (ve Windows) için
    dist.init_process_group(backend=backend)          # RANK, WORLD_SIZE, MASTER_* ortam değişkenlerini okur
    return True, rank, yerel, dunya, cihaz


def toplam_ortalama(deger_toplami, adet, cihaz, dagitik):
    """Ölçümleri süreçler arasında doğru ortalamaya çevir: toplam / toplam adet."""
    t = torch.tensor([deger_toplami, adet], dtype=torch.float64, device=cihaz)
    if dagitik:
        dist.all_reduce(t, op=dist.ReduceOp.SUM)      # her süreç aynı toplamı alır
    return (t[0] / t[1]).item()


def main():
    dagitik, rank, yerel, dunya, cihaz = kur()
    ana = rank == 0                                   # yazdırma ve kaydetme yalnız rank 0'da
    torch.manual_seed(0)                              # aynı başlangıç ağırlıkları (DDP zaten rank 0'dan yayınlar)

    # --- Yapay veri ---
    X = torch.randn(1000, 20)
    y = (X[:, 0] + X[:, 1] > 0).long()
    veri = TensorDataset(X, y)
    ornekleyici = DistributedSampler(veri, shuffle=True, drop_last=True) if dagitik else None
    yukleyici = DataLoader(veri, batch_size=32,       # batch_size SÜREÇ BAŞINA: etkin batch = 32 * dunya * biriktirme
                           shuffle=ornekleyici is None, sampler=ornekleyici, drop_last=True)

    # --- Model ---
    model = nn.Sequential(nn.Linear(20, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Linear(64, 2))
    if dagitik and cihaz.type == "cuda":
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)   # DDP'den ÖNCE dönüştür (yalnız GPU'da)
    model = model.to(cihaz)
    if dagitik:
        model = DDP(model, device_ids=[yerel] if cihaz.type == "cuda" else None)

    biriktirme = 2                                    # gradyan biriktirme adımı
    temel_lr = 1e-3                                   # süreç başına tek 32'lik batch için seçilmiş oran (varsayım)
    lr = temel_lr * dunya * biriktirme                # doğrusal ölçekleme: etkin batch = 32 * dunya * biriktirme (kaba başlangıç; warmup ile birlikte kullan)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    kayip_fn = nn.CrossEntropyLoss()

    for epoch in range(3):
        if ornekleyici is not None:
            ornekleyici.set_epoch(epoch)              # her epoch'ta farklı karıştırma; yoksa hep aynı sıra
        model.train()
        toplam_kayip, adet = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i, (xb, yb) in enumerate(yukleyici):
            xb, yb = xb.to(cihaz, non_blocking=True), yb.to(cihaz, non_blocking=True)
            son_mikro = (i + 1) % biriktirme == 0
            # son mikro-batch dışında gradyan eşitlemesini kapat: all-reduce yalnız etkin adımda çalışır
            baglam = model.no_sync() if (dagitik and not son_mikro) else contextlib.nullcontext()
            with baglam:
                kayip = kayip_fn(model(xb), yb)
                (kayip / biriktirme).backward()       # mikro-batch ortalamalarının ortalaması = büyük batch ortalaması
            toplam_kayip += kayip.item() * len(yb)    # ölçüm için gerçek (bölünmemiş) kayıp
            adet += len(yb)
            if son_mikro:                                 # etkin adım; batch sayısı biriktirmeye bölünmezse artan mikro-batch epoch sonunda atılır
                opt.step()
                opt.zero_grad(set_to_none=True)
        ort = toplam_ortalama(toplam_kayip, adet, cihaz, dagitik)   # tüm süreçlerin ortak ortalaması
        if ana:
            print(f"epoch {epoch} kayıp {ort:.4f} (dünya {dunya}, etkin batch {32 * dunya * biriktirme})")

    # --- Kaydet: yalnız rank 0; DDP sarmalayıcısını atmak için .module ---
    if ana:
        durum = model.module.state_dict() if dagitik else model.state_dict()
        torch.save(durum, "kontrol_noktasi.pt")
    if dagitik:
        dist.barrier()                                # kaydetme bitmeden öbür süreçler ilerlemesin
        dist.destroy_process_group()                  # temiz kapanış


if __name__ == "__main__":
    main()
```

İskeletin tek süreçteki (dağıtık olmayan yol) CPU çıktısı (PyTorch 2.15, yalnız CPU, `python ddp_iskelet.py`):

```
epoch 0 kayıp 0.6257 (dünya 1, etkin batch 64)
epoch 1 kayıp 0.4794 (dünya 1, etkin batch 64)
epoch 2 kayıp 0.3782 (dünya 1, etkin batch 64)
```

Dağıtık olmayan yol (`RANK` yok) hem CPU'da hem GPU'da (RTX 5070 Ti, PyTorch 2.15, CUDA 13.2, Windows) çalıştırıldı; ikisinde de kayıplar aynı: 0.6257 / 0.4794 / 0.3782. Dağıtık yol Windows'ta `torch.multiprocessing.spawn` ile iki süreç, `gloo`, CPU olarak çalıştırıldı (`init_process_group`, `DDP` sarmalama, `no_sync`, `all_reduce`, `barrier` çalıştı; yalnız rank 0 kaydetti, kayıt anahtarlarında `module.` öneki yok). İki süreçli epoch kayıpları: 0.6282 / 0.4805 / 0.3660 (etkin batch 128, öğrenme oranı iki kat; tek süreçle bire bir eşleşmesi beklenmez). Başka denemeler iki süreçli CPU/gloo ile yapıldı: (1) farklı tohumla kurulan iki modelin ağırlıkları DDP sarmalamasından sonra rank 0'ınkine eşitlendi; (2) yerel gradyanlar farklıyken (en büyük fark 0,63) DDP gradyanları iki rankta aynıydı ve yerel gradyanların ortalamasıyla 3×10⁻⁸ içinde uyuştu; (3) BatchNorm'suz küçük bir MLP'de tek süreç (batch 32) ve iki süreç (2×16) 48 adım boyunca kayıp eğrilerini 1,2×10⁻⁷ içinde eşleştirdi; BatchNorm eklenince (SyncBatchNorm olmadan) eğriler ayrıştı (kayıp farkı 0,08'e çıktı), çünkü BatchNorm süreç başına 16 örneğin istatistiğini kullanır; (4) `no_sync` ile ilk mikro-adımdan sonra rankların gradyanları farklıydı (iletişim atlandı), son adımda aynıydı; ileri geçiş `no_sync` dışında kalınca iletişim atlanmadı (sonuç sayısal olarak yine doğruydu); (5) `DistributedSampler`: Şekil 4'teki bölüşüm, dolgu, `drop_last`, `set_epoch` etkisi ve "sampler ile `shuffle` birlikte verilemez" hatası (`ValueError: sampler option is mutually exclusive with shuffle`) doğrulandı; (6) ağırlıklı ortalama 0,5667 çıktı. CPU'da `SyncBatchNorm` ile eğitim kipinde ileri geçiş `ValueError: SyncBatchNorm layers only work with GPU modules` verdi (`eval()` kipinde hata yok); iskeletin dönüşümü yalnız `cuda` cihazında yapması bu yüzden gereklidir.  **Denenemeyen kısım (GPU'da çok süreçli DDP).** Bu kurulumda (Windows, PyTorch 2.15 + CUDA 13.2) NCCL yoktur: `torch.distributed.is_nccl_available()` `False` döner ve iskeletin GPU dalı `RuntimeError: Distributed package doesn't have NCCL built in` verir. `gloo` ile CUDA tensörü üzerinde `all_reduce` ya da DDP geri geçişi süreci çökertti (çıkış kodu 0xC0000005, erişim ihlali). `SyncBatchNorm` dönüşümü ve GPU ileri geçişi `world_size=1` ile çalıştı, geri geçişte süreç çöktü. Bu yüzden GPU üzerinde çok süreçli DDP bu makinede doğrulanmadı: bu kısım Linux (ya da WSL2) ve NCCL gerektirir. `torchrun` komutu da bu makinede denenmedi. API'ler docs.pytorch.org belgeleriyle karşılaştırıldı (DDP öğreticisi, `DistributedDataParallel`, `SyncBatchNorm`, torchrun). `--nproc-per-node` yazımı torchrun belgesindeki biçimdir.

### Sık yapılan hatalar

**Hata 1: set\_epoch yok.** Belirti: her epoch aynı örnek sırası. Düzeltme: her epoch başında `sampler.set_epoch(epoch)`.

**Hata 2: Sampler ile shuffle=True.** Belirti: `DataLoader` hata verir (sampler ve shuffle birlikte verilemez). Düzeltme: karıştırmayı sampler'a bırak: `shuffle=False` ya da `sampler` verirken `shuffle` verme.

**Hata 3: Yalnız rank 0'da toplu işlem.** Belirti: program takılır; zaman aşımı (varsayılan 30 dakika) dolunca `RuntimeError: Timed out waiting ... for recv operation to complete` ile ölür (PyTorch 2.15, gloo; 6 saniyelik zaman aşımıyla, yalnız rank 0 `all_reduce` çağırınca denendi: 6,0 s sonra hata). Neden: `all_reduce`, `barrier` gibi çağrıları bütün süreçler yapmalıdır. Düzeltme: koşulu yalnız yazdırma ve kaydetme için kullan.

**Hata 4: Her sürecin kaydetmesi.** Belirti: bozuk ya da yarım dosya. Düzeltme: yalnız rank 0 kaydeder, ardından `barrier`.

**Hata 5: Ortalamaların ortalaması.** Belirti: raporlanan kayıp tek GPU'dakinden farklı. Düzeltme: ağırlıklı toplam ve sayıyı `all_reduce` et, sonra böl.

**Hata 6: Etkin batch'i unutup öğrenme oranını değiştirmemek.** Belirti: GPU sayısını artırınca sonuç kötüleşir. Düzeltme: *B*ₑₜₖᵢₙ = *b* *K* *a* hesapla; ölçeklemeyi ve warmup'ı düşün.

**Hata 7: SyncBatchNorm'ı DDP'den sonra dönüştürmek.** Neden: dönüşüm BatchNorm katmanlarını yeni parametreli `SyncBatchNorm` katmanlarıyla değiştirir; DDP ise gradyan indirgemesini sarma anındaki parametrelere bağlamıştır. Belge dönüşümü DDP'den önce yapmayı şart koşar. Düzeltme: `convert_sync_batchnorm` DDP sarmasından önce.

**Hata 8: DDP sarmalayıcısının anahtarlarını karıştırmak.** Belirti: yüklemede "module." önek uyuşmazlığı. Düzeltme: `model.module.state_dict()` ile kaydet.

**Hata 9: Doğrulama sayısının sampler dolgusundan kayması.** Belirti: doğrulama doğruluğu hafifçe farklı. Neden: sampler dolgu için örnekleri tekrar eder (Şekil 4). Düzeltme: doğrulamada yinelenenleri say ya da tek süreçte değerlendir.

**Hata 10: no\_sync dışında biriktirme.** Belirti: eğitim çalışır ama yavaş. Neden: her mikro-batch'te gereksiz all-reduce. Düzeltme: son mikro-batch dışında `no_sync()`.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** İki GPU'da biri 6, diğeri 2 örnek işliyor (kayıplar ortalama). Gradyanların düz ortalaması neden tam batch gradyanını vermez?

a) Küçük parçadaki örnekler daha fazla ağırlık alır; doğru sonuç ağırlıklı ortalamadır

b) Düz ortalama her zaman tam batch gradyanını verir; sorun yoktur

c) Büyük parçadaki örnekler daha fazla ağırlık alır; gradyan şişer

d) Gradyan doğrusal değildir; parçaların ortalaması hiçbir zaman eşit olmaz

**Soru 2.** Eğitimde `sampler.set_epoch(epoch)` çağrısını unuttun. Ne olur?

a) Dolgu indeksleri eklenmez; son batch eksik kalır

b) Süreçler farklı örnek alır ve gradyanlar birbirini götürür

c) Karıştırma her epoch'ta aynı sırayı üretir; model her epoch aynı örnek dizisini görür

d) İletişim başlamaz; program kilitlenir

**Soru 3.** SyncBatchNorm hangi durumda en çok işe yarar?

a) Süreç başına batch büyükse; istatistik zaten çok iyidir ve dönüşüm ek kazanç sağlar

b) Süreç başına batch çok küçükse; istatistiği bütün süreçlerden hesaplamak gürültüyü azaltır

c) Model yalnız çıkarımda kullanılıyorsa; eval modunda senkronizasyon çalışır

d) Tek GPU'da eğitirken; sync işlemi bellek kullanımını düşürür

**Soru 4.** *b* = 32, 8 GPU, gradyan biriktirme 4. Temel *η*₀ = 0,1 (batch 256 için). Doğrusal ölçekleme ile başlangıç öğrenme oranı nedir?

a) 0,1; öğrenme oranı batch boyutundan bağımsızdır

b) 0,2; yalnız GPU sayısıyla çarpılır

c) 0,8; GPU sayısıyla çarpılır

d) 0,4; etkin batch 1024'tür, oran 4 kat artar

**Soru 5.** DDP, `DataParallel`'e göre neden genellikle daha hızlıdır?

a) Gradyanlar hiç iletilmez; her GPU bağımsız eğitir

b) Süreç başına bir GPU kullanır: GIL çekişmesi yok, model bir kez kopyalanır, iletişim geri geçişle örtüşür

c) Daha büyük sayı türü kullanır; bu yüzden işlemler hızlanır

d) Batch'i dört kat küçültür; böylece her adım kısalır

### Kendin yap

1. **Kaynağa bakmadan yaz:** NumPy'da *K* parçaya bölünmüş bir doğrusal regresyon gradyanı için "ortalama gradyan = tam batch gradyanı" doğrulamasını yaz. Beklenen: fark 10⁻¹⁶ mertebesinde. Sonra parçaları eşitsiz (6+2) yap; farkın büyüdüğünü ve ağırlıklı ortalamayla kapandığını göster.
2. **Bozup ölç:** halka all-reduce benzetimini *K* = 2, 4, 8, 16 için çalıştır; süreç başına gönderilen eleman sayısını 2(*K* − 1)/*K*·*S* formülüyle karşılaştır. Sonra "hepsi rank 0'a gönder" yönteminin rank 0'a gelen eleman sayısını (*K* − 1)*S* olarak hesapla ve ikisini yan yana yaz.
3. **Medium yazısı:** başlık önerisi: "İki GPU'da eğitim neden aynı sonucu verir? DDP'yi sıfırdan anlamak". Üç şekil fikri: (a) veri paralelliği ve all-reduce şeması; (b) halka all-reduce'un adım adım tablosu; (c) `DistributedSampler` bölüşümü ve dolgu.

## Konu 7: Deney takibi ve yeniden üretilebilirlik

### Önce hatırla

Önceki derslerden üç soru. Cevabı açmadan önce kâğıda yaz.

**Soru 1 (Konu 2).** kontrol noktasına (checkpoint) hangi dört şeyi koyarsın?

**Soru 2 (Konu 6).** `DistributedSampler`'da `set_epoch` neden gerekir?

**Soru 3 (Konu 5).** `cudnn.benchmark = True` sonuçların tekrarlanabilirliğini neden etkileyebilir?

### Neden gerekli

Aynı kodu iki kez çalıştırdın: doğrulama doğruluğu %91,2 ve %90,7. Yeni bir yöntemi denedin: %91,4. Yöntem işe yaradı mı, yoksa fark tohum gürültüsü mü? Tohumu sabitlemeden ve birden çok koşu yapmadan bu soruya cevap veremezsin.

Yeniden üretilebilirlik (reproducibility) dört iş görür:

- **Hata ayıklama:** hata her çalıştırmada aynı yerde çıkmazsa onu izlemek çok zordur.
- **Karşılaştırma:** iki yöntemi karşılaştırırken gürültüyü ölçmen gerekir.
- **Güven:** altı ay sonra "bu sonucu nasıl aldım?" sorusuna cevap bulursun.
- **Paylaşım:** Medium yazısı okuyan biri kodunu çalıştırınca benzer sonucu görmelidir.

İki ayrı hedef var. **Bit düzeyinde tekrar:** aynı makine, aynı yazılım, aynı tohum, aynı sonuç. **İstatistiksel tekrar:** farklı tohumlarda sonucun ortalaması ve yayılımı benzer. İlkini hata ayıklarken, ikincisini rapor yazarken kullan. PyTorch belgesi tam tekrarın PyTorch sürümleri, commit'ler ve platformlar arasında garanti edilmediğini açıkça söyler; CPU ile GPU sonuçları da aynı tohumla farklı çıkabilir.

### Sezgi

Bir eğitim koşusunda rastgelelik tek yerden gelmez. Hepsini bulup sabitlemen gerekir.

![Eğitim sonucunu etkileyen rastgelelik kaynakları](gorsel/k7-sek-01.png)

*Şekil 1. Rastgelelik kaynakları. Mavi: tohumla sabitlenenler. Turuncu: tohumla tek başına sabitlenemeyenler (donanım, çekirdek sırası, algoritma seçimi, işçiler, bölme). Yeşil: sonuç.*

Neden "aynı tohum" bazen yetmez? Kayan noktalı toplama *birleşmeli değildir*: (*a* + *b*) + *c* ile *a* + (*b* + *c*) farklı sonuç verebilir. GPU, binlerce iş parçacığıyla toplarken sırayı çalıştırmadan çalıştırmaya değiştirebilir.

![float32'de toplama sırasının sonucu değiştirmesi](gorsel/k7-sek-02.png)

*Şekil 2. Aynı üç sayı, iki toplama sırası, iki sonuç (0 ve 1). GPU'da paralel toplamanın sırası değişirse son bitler değişir; eğitim boyunca bu fark büyüyebilir.*

İyi bir deney bir klasördür: her koşu kendi klasörüne ne çalıştığını ve ne çıktığını yazar.

![Bir çalışma klasörünün içeriği](gorsel/k7-sek-03.png)

*Şekil 3. Çalışma klasörü düzeni. Ad: zaman damgası, deney adı, tohum. Bir koşunun bütün kaydı tek yerde durur.*

### Nasıl çalışır: adım adım

#### 1. Rastgelelik kaynakları ve nasıl sabitlenir

![Tablo](gorsel/k7-tab-01.png)

#### 2. Tohum sabitleme fonksiyonu

Fonksiyon yaşam döngüsünün başında, *model ve DataLoader oluşturulmadan önce* bir kez çağrılır. İçindeki sıra şöyle:

1. `random.seed(s)` ve `np.random.seed(s)`.
2. `torch.manual_seed(s)`. Belgeye göre CPU ve CUDA üreteçlerini tohumlar; çok GPU için `torch.cuda.manual_seed_all(s)` açık çağrısı zararsızdır.
3. Deterministik mod istenirse: `CUBLAS_WORKSPACE_CONFIG` ortam değişkenini (`:16:8` ya da `:4096:2`; PyTorch'un RNN belgesindeki örnek değerler. NVIDIA cuBLAS belgesi `:16:8` (başarımı sınırlayabilir) ve `:4096:8` (GPU belleğinde yaklaşık 24 MiB ek yer) değerlerini verir) CUDA başlamadan önce kur; `cudnn.benchmark = False`, `cudnn.deterministic = True`, `torch.use_deterministic_algorithms(True)`.

**Bu makinede ölçüldü** (RTX 5070 Ti, PyTorch 2.15 + CUDA 13.2, Windows; genelleme yapma: bu sürümde ve bu modellerde). `CUBLAS_WORKSPACE_CONFIG` bu kurulumda gerekmedi: `use_deterministic_algorithms(True)` değişken kurulu olmadan da `torch.mm`'de hata vermedi ve koşular bit düzeyinde aynı çıktı; değişkeni CUDA başlamadan önce, sonra ya da ilk matris çarpımından sonra kurmak hiçbir sonucu değiştirmedi. PyTorch belgesi CUDA 10.2 ve üstü için değişkeni önerir; eski CUDA sürümleri bu makinede denenmedi. Kendi kurulumunda hata alırsan değişkeni CUDA başlamadan önce kur. Aşağıdaki `tohum_sabitle(0, True)` CUDA başlamadan önce çağrılınca `CUBLAS_WORKSPACE_CONFIG=:16:8`, `cudnn.benchmark=False`, `cudnn.deterministic=True`, deterministik mod ve `warn_only` kuruldu. `tohum_sabitle(s, False)` yalnız bayrakları açar; daha önce açılmış deterministik modu kapatmaz.

**İşçi tohumu.** DataLoader her işçiye `base_seed + worker_id` tohumunu verir (PyTorch belgesi). `base_seed` ana süreçte, verilen `generator`'dan ya da global üreteçten gelir. Bu yüzden iki ayrı şey gerekir:

- `generator`: `g = torch.Generator(); g.manual_seed(s)`. Karıştırma sırasını ve `base_seed`'i sabitler.
- `worker_init_fn`: işçi içinde NumPy ve `random`'a tohum verir: `tohum = torch.initial_seed() % 2**32; np.random.seed(tohum); random.seed(tohum)`. `% 2**32` NumPy tohumunun 32 bite sığması içindir. Belge de başka kütüphanelerin tohumunu `worker_init_fn` içinde `torch.initial_seed()` ya da `get_worker_info().seed` ile vermeyi önerir.

Windows'ta işçi süreçleri `spawn` ile başlar; `worker_init_fn` picklable olmalıdır (lambda olmaz) ve betik `if __name__ == "__main__":` altında çalışmalıdır (Konu 2).

#### 3. Deterministik algoritmalar ve bedeli

`torch.use_deterministic_algorithms(True)` PyTorch'a mümkün olan her yerde deterministik algoritma kullandırır. Belgeye göre:

- Deterministik karşılığı olan işlemler (ör. bazı CUDA evrişimleri) o karşılığa geçer.
- Karşılığı olmayan işlem `RuntimeError` fırlatır. `warn_only=True` ile hata yerine uyarı verir; ama o işlem yine deterministik olmayan yolla çalışır. Bu makinede (PyTorch 2.15 + CUDA 13.2) şu işlemler hata verdi: `torch.bincount(weights=...)`, `nn.AdaptiveAvgPool2d` geri geçişi, `Tensor.put_(accumulate=True)`, `ctc_loss` geri geçişi ve 2B `nll_loss`. İleti biçimi: `... does not have a deterministic implementation, but you set 'torch.use_deterministic_algorithms(True)'. You can turn off determinism just for this operation, or you can use the 'warn_only=True' option ...`. `index_add_`, `scatter_add_`, `index_put_(accumulate=True)`, `F.interpolate(mode='bilinear')` geri geçişi, `embedding_bag`, `conv2d` ve `MaxPool2d` deterministik karşılıklarına geçtiği için hata vermedi. `warn_only=True` ile `bincount(weights=...)` hata yerine `UserWarning` verdi.
- Deterministik mod açıkken `torch.empty` gibi ilklendirilmemiş bellek döndüren işlemlerin çıktısı bilinen bir değerle doldurulur (`torch.utils.deterministic.fill_uninitialized_memory`, varsayılan `True`). Bu da yavaşlatır; program ilklendirilmemiş belleği hiç okumuyorsa kapatılabilir.
- Deterministik işlemler genellikle daha yavaştır. Belge bunu açıkça söyler; ayrıca bu ayarın tek başına bit düzeyinde tekrar için yetmeyebileceğini ve sonuçların PyTorch sürümleri, commit'ler ve platformlar arasında tekrarlanmayacağını belirtir.
- `torch.backends.cudnn.deterministic` yalnız cuDNN evrişimlerini etkiler; `use_deterministic_algorithms` daha geniştir. `cudnn.benchmark` ayrı bir bayraktır.

**Ölçüm** (bu makinede: RTX 5070 Ti, PyTorch 2.15 + CUDA 13.2, Windows; bu sürümde ve bu iki küçük modelde; genelleme yapma). Aynı tohum, aynı veri, her koşu ayrı süreçte, 5 + 100 adım SGD momentum, son parametrelerin SHA-256 özeti karşılaştırıldı. İki model: Conv-BatchNorm-ReLU ×3 + Linear ("düz") ve aynısına `max_pool2d` + `F.interpolate(mode="bilinear")` eklenmiş hâli ("yukarı örnekleme"; bilinear geri geçişi atomik toplama kullanır).

![Tablo](gorsel/k7-tab-02.png)

Yani `cudnn.deterministic` tek başına atomik toplama içeren modelde yetmedi; `use_deterministic_algorithms(True)` iki modelde de koşuları bit düzeyinde aynı yaptı (`CUBLAS_WORKSPACE_CONFIG` kurulu olsa da olmasa da). Süre bedeli: düz modelde yaklaşık %10 ile %30 (gürültü düzeyinde; GPU canlı sistemle paylaşımlı), yukarı örnekleme modelinde yaklaşık 2,3 ile 3,2 kat yavaşlama (iki ayrı ölçüm turunda 100 adımlık ortalama). Bedel modele bağlıdır.

Pratik tavsiye: **hata ayıklarken** deterministik modu aç (aynı hata aynı yerde çıksın). **Rapor için** hızdan vazgeçme; birden çok tohumla koş ve dağılımı bildir (bölüm 7).

#### 4. Yapılandırma kaydı

Bir koşunun sonucunu yeniden üretmek için şunlar gerekir:

1. **Config dosyası:** bütün hiperparametreler tek yapıda (JSON/YAML ya da bir `dataclass`): öğrenme oranı, batch, epoch, model genişliği, tohum.
2. **Komut satırı:** tam çağrı (`sys.argv`). Komut satırından gelen bir değer config'i ezmiş olabilir.
3. **Git commit:** `git rev-parse HEAD`. Çalışma ağacı temiz değilse (`git status --porcelain` boş değilse) bunu da kaydet: "kirli" bir koşu tam commit'ten üretilemez.
4. **Ortam sürümleri:** Python, NumPy, PyTorch, CUDA (`torch.version.cuda`), cuDNN (`torch.backends.cudnn.version()`), GPU adı, işletim sistemi. İstersen `pip freeze` çıktısı.
5. **Veri sürümü:** veri dosyalarının adı, boyutu ya da bir karma değeri; bölmenin tohumu.

#### 5. Deney günlüğü: neler kaydedilir

- **Her koşu için:** config, tohum, komut, git commit ve kirli bayrağı, ortam, başlangıç ve bitiş zamanı, süre.
- **Epoch başına:** eğitim kaybı, doğrulama kaybı ve metriği, öğrenme oranı, gradyan normu (Konu 3). JSONL formatı uygundur: her satır bağımsız bir JSON nesnesi, dosya sonuna eklenir; yarım kalan koşuda da okunur.
- **Sonunda:** en iyi epoch ve seçim ölçütü, doğrulama sonucu, test sonucu (yalnız bir kez; Ders 3.5), kontrol noktası yolu.
- **İnsan notu:** hipotez ("ağırlık sönümünü artırınca doğrulama açığı küçülür"), beklenti, gerçek sonuç, karar. Bir defterde sırayla yaz; altı ay sonra neden denediğini hatırlarsın.

![Deney yaşam döngüsü: yapılandırmadan yazıya](gorsel/k7-sek-04.png)

*Şekil 4. Deney yaşam döngüsü. Her adım bir önceki adımın kaydına dayanır.*

#### 6. Çok tohumla ortalama ve standart sapma

Bir koşunun sonucu rastgele bir örnektir. *n* tohumla *x*₁, …, *x*ₙ elde ettin. Üç sayı raporla:

![Formül: \bar x = \frac{1}{n}\sum_{i=1}^{n} x_i \qquad s = \sqrt{\frac{\sum_{i=1}^{n}(x_i-\bar x)^2}{n-1}} \qquad \text{SE} = \frac{s}{\sqrt{n}}](gorsel/k7-form-01.png)

*x̄* = ortalama. *s* = örneklem standart sapması: tohumdan tohuma yayılım. *n* − 1 paydası (Bessel düzeltmesi) ortalamayı da örnekten tahmin ettiğimiz içindir; NumPy'da `np.std(x, ddof=1)`. SE = standart hata: ortalamanın kendisinin belirsizliği; √*n* ile küçülür, *s* ise *n* arttıkça küçülmez.

Örnek (varsayımsal doğruluklar, %): 91,2; 90,8; 91,6; 90,9; 91,5.

![Türetme kartı: 6. Çok tohumla ortalama ve standart sapma](gorsel/k7-tur-01.png)

*Türetme kartı: Çok tohumla ortalama ve standart sapma (adımlar numaralı).*

**İki yöntemi karşılaştırma.** A yönteminin sonuçları yukarıdaki beş sayı. B yöntemi (varsayımsal): 91,5; 91,1; 91,9; 91,3; 91,7; *x̄* = 91,5, *s* = 0,316. Ortalamalar arası fark 0,3; standart sapmalar ≈ 0,35 ve 0,32. Fark, tohumlar arası yayılımla aynı büyüklükte (Şekil 5): "B daha iyi" iddiası bu veriyle kanıtlanmış sayılmaz. Daha çok tohum ya da eşleştirilmiş karşılaştırma gerekir.

![İki yöntemin beşer tohumlu sonuçları, ortalama ve standart sapma bantları](gorsel/k7-sek-05.png)

*Şekil 5. Hipotetik beşer tohum. Bantlar büyük ölçüde örtüşür: ortalamalar 0,3 farklı olsa da yayılım aynı büyüklüktedir.*

**Hangisi ne zaman?** *s*, tek bir koşunun ne kadar oynayabileceğini söyler: "bu yöntemi bir kez koşarsan sonuç bu kadar oynar". SE, ortalamanın ne kadar oynayabileceğini söyler: iki ortalamayı karşılaştırırken kullanılır. Bağımsız iki grubun ortalama farkının standart hatası:

![Formül: \text{SE}_{B-A} = \sqrt{\frac{s_A^2}{n_A} + \frac{s_B^2}{n_B}}](gorsel/k7-form-02.png)

![Türetme kartı: 6. Çok tohumla ortalama ve standart sapma](gorsel/k7-tur-02.png)

*Türetme kartı: Çok tohumla ortalama ve standart sapma (adımlar numaralı).*

**Eşleştirilmiş karşılaştırma.** Aynı tohumda iki yöntemi koşarsan (aynı bölme, aynı veri sırası) tohumdan gelen ortak gürültü kısmen sönebilir. Bu durumda iki grup bağımsız değildir; yukarıdaki formül yerine farkların kendisine bakılır. Her tohum için farkı *d*ᵢ = *x*ᵢᴮ − *x*ᵢᴬ al; *d̄*, `s_d` (yine *n* − 1 paydalı) ve `SE_d = s_d/√n` hesapla. Yukarıdaki varsayımsal veride *d* = 0,3; 0,3; 0,3; 0,4; 0,2: *d̄* = 0,3, `s_d = 0,071`, `SE_d = 0,032`. Oran `d̄/SE_d = 9,5` (eşleştirilmiş *t*, serbestlik *n* − 1 = 4; %5 iki yönlü eşik 2,776, yani yaklaşık 2,78; aynı sayısal yöntemle hesaplandı); fark tutarlı. Bu örnek bilerek kurulmuştur: gerçekte tohum, iki yöntemde hep aynı gürültüyü üretmez, eşleştirme yarar sağlamayabilir. Yine de farkı tohum tohum yan yana yaz.

**Kaç tohum?** En az 3, tercihen 5 ve üzeri. *n* küçükken *s* kendisi de gürültülüdür; "±" yaklaşık bir fikir verir, kesin değildir.

#### 7. Karşılaştırmada adil olma

- **Aynı bütçe:** adım sayısı, epoch, FLOP ya da duvar saati süresi. Hangisini sabit tuttuğunu yaz. Daha pahalı yöntem daha uzun koşuyorsa kazanç yöntemden değil süreden gelir.
- **Aynı ayar çabası:** A için 50 öğrenme oranı denedin, B için 3 denedin ve A kazandıysa bu adil değildir. Her yöntem için aynı sayıda deneme ve aynı arama uzayı kullan (Tuning Playbook).
- **Aynı veri ve bölme:** aynı eğitim/doğrulama/test bölünmesi; aynı önişleme; aynı değerlendirme kodu.
- **Ayarı doğrulamada yap, testte değil:** test kümesi yalnız son raporda bir kez kullanılır (Ders 3.5, Konu 3).
- **Güçlü temel çizgi:** önerdiğin yöntemi, ayarlanmış bir temel çizgiyle karşılaştır; varsayılan ayarlı bir temel çizgi zayıf rakiptir.
- **Aynı tohum sayısı:** her yöntem için *n* aynı.
- **Başarısız koşuları sakla:** ıraksayan ya da NaN veren koşuları sessizce atma; sayıyı raporla.

#### 8. Ablation tablosu kurmak

Ablation (söküm deneyi), bir yöntemin hangi bileşeninin ne kadar katkı yaptığını ölçer. Yöntem: **tam model** bir satırdır. Sonra her seferde *yalnız bir* bileşeni çıkar (ya da temel çizgiye ekle) ve her satırı aynı bütçe, aynı ayar ve aynı tohum sayısıyla koş.

![Tablo](gorsel/k7-tab-03.png)

- Tablo biçimidir; sayıları kendi koşularından doldur. Burada uydurma sayı yok.
- Bileşenler etkileşebilir: A tek başına çıkarılınca küçük, B ile birlikte çıkarılınca büyük kayıp olabilir. Bu yüzden 5. satır gibi birleşik satırlar ekle.
- Δ sütununu yaz; ama Δ, *s*'den küçükse ("fark gürültü içinde") belirt.
- Her çıkarmada çıkarılan bileşenin yerine konması gereken bir şey olabilir (ör. warmup yoksa öğrenme oranını yeniden ayarla); aksi hâlde "bileşen yok" değil "kötü ayar" ölçersin. Bu da adil karşılaştırmanın parçasıdır.

#### 9. Sonuçları Medium yazısına taşımak

![Türetme kartı: 9. Sonuçları Medium yazısına taşımak](gorsel/k7-tur-03.png)

*Türetme kartı: Sonuçları Medium yazısına taşımak (adımlar numaralı).*

### Elle örnek

#### Örnek 1: Toplama sırası

*a* = 10⁸, *b* = 1, *c* = −10⁸, float32. float32'de 10⁸ civarında ardışık sayılar 2²⁶ ≤ 10⁸ < 2²⁷ olduğundan 2²⁶⁻²³ = 8 aralıklıdır.

![Türetme kartı: Örnek 1: Toplama sırası](gorsel/k7-tur-04.png)

*Türetme kartı: Örnek 1: Toplama sırası (adımlar numaralı).*

#### Örnek 2: İstatistik

Bölüm 6'daki hesap: 91,2 ± 0,35 (*n* = 5), SE 0,16.

#### Örnek 3: İşçi tohumu

*g* üretecinden base\\_seed = 1000 çekildiğini varsayalım (örnek sayı). İşçiler 0, 1, 2, 3 için PyTorch tohumları 1000, 1001, 1002, 1003 olur. `seed_worker` her işçide bu torch tohumundan NumPy ve `random` tohumunu türetir: işçiler farklı, ama koşudan koşuya aynı tohumları alır. `generator` verilmezse `base_seed` global üreteçten çekilir ve global üreteç tohumlandıysa yine sabit olur; bağımsız bir `generator` bunu veri hattına özel yapar ve başka yerdeki rastgele çağrılardan korur.

#### Örnek 4: Çalışma klasörü

Kod, `runs/2026-11-30_14-05-12_deneme_s0/` gibi bir klasör açar; `config.json`, `ortam.json`, `metrikler.jsonl` yazar. Aşağıdaki kod geçici bir klasörde dener ve siler.

### Kod: sıfırdan

Tek dosya. Kod bu makinede CPU'da ve GPU ortamında (RTX 5070 Ti, PyTorch 2.15, CUDA 13.2, Windows) çalıştırıldı. PyTorch bulunamazsa `tohum_sabitle` yalnız Python ve NumPy'ı tohumlar. İçerik: `tohum_sabitle`, `isci_tohumu`, `Yapilandirma` ve komut satırı, git ve ortam kaydı, çalışma klasörü, JSONL metrik yazımı, çok tohumlu rapor.

```
# Ders 30: tohum sabitleme, çalışma klasörü, yapılandırma kaydı, çok tohumlu rapor
# PyTorch yüklü değilse ilgili satırlar atlanır; bu dosya yalnız NumPy ile de çalışır.
import argparse
import dataclasses
import importlib
import json
import os
import platform
import random
import subprocess
import sys
import tempfile
import time

import numpy as np


def tohum_sabitle(tohum, deterministik=False):
    """Bütün rastgelelik kaynaklarını tek tohumdan kur. Torch varsa onu da kur."""
    os.environ["PYTHONHASHSEED"] = str(tohum)        # yalnız alt süreçlere etkir; bu süreç zaten başladı
    random.seed(tohum)                               # Python rastgele sayıları
    np.random.seed(tohum)                            # NumPy global üreteci
    try:
        torch = importlib.import_module("torch")
    except ImportError:
        return None                                  # torch yok: burada biter
    torch.manual_seed(tohum)                         # CPU ve CUDA üreteçleri
    torch.cuda.manual_seed_all(tohum)                # çok GPU için açık çağrı (zararsız)
    if deterministik:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")   # CUDA başlamadan önce kurulmalı
        torch.backends.cudnn.benchmark = False       # algoritma seçimi sabit
        torch.backends.cudnn.deterministic = True    # cuDNN evrişimleri deterministik
        torch.use_deterministic_algorithms(True, warn_only=True)   # deterministiği olmayan işlem uyarı verir
    return torch


def isci_tohumu(isci_no):
    """DataLoader worker_init_fn: her işçinin NumPy ve random tohumunu torch'un işçi tohumundan türet."""
    torch = importlib.import_module("torch")
    tohum = torch.initial_seed() % 2 ** 32           # NumPy tohumu 32 bite sığmalı
    np.random.seed(tohum)
    random.seed(tohum)


@dataclasses.dataclass
class Yapilandirma:
    ad: str = "deneme"
    tohum: int = 0
    lr: float = 1e-3
    batch: int = 64
    epoch: int = 10


def komut_satiri(argv=None):
    p = argparse.ArgumentParser()
    for alan in dataclasses.fields(Yapilandirma):
        p.add_argument("--" + alan.name, type=alan.type, default=alan.default)
    return Yapilandirma(**vars(p.parse_args(argv)))


def git_bilgisi():
    def calistir(*a):
        return subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout.strip()
    try:
        return {"commit": calistir("rev-parse", "HEAD"), "kirli": bool(calistir("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "kirli": None}        # git yok ya da depo değil: yine de kaydet


def ortam_bilgisi():
    bilgi = {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__}
    try:
        torch = importlib.import_module("torch")
        bilgi.update(torch=torch.__version__, cuda=torch.version.cuda,
                     cudnn=torch.backends.cudnn.version(),
                     gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except ImportError:
        bilgi["torch"] = None
    return bilgi


def calisma_klasoru(kok, cfg):
    ad = time.strftime("%Y-%m-%d_%H-%M-%S") + f"_{cfg.ad}_s{cfg.tohum}"
    yol = os.path.join(kok, ad)
    os.makedirs(yol, exist_ok=False)                  # aynı ada ikinci kez yazma: üstüne yazmayı engelle
    with open(os.path.join(yol, "config.json"), "w", encoding="utf-8") as f:
        json.dump({**dataclasses.asdict(cfg), "komut": sys.argv}, f, indent=2, ensure_ascii=False)
    with open(os.path.join(yol, "ortam.json"), "w", encoding="utf-8") as f:
        json.dump({**ortam_bilgisi(), "git": git_bilgisi()}, f, indent=2, ensure_ascii=False)
    return yol


def metrik_yaz(yol, epoch, **degerler):
    with open(os.path.join(yol, "metrikler.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({"epoch": epoch, **degerler}) + "\n")   # her satır bağımsız JSON


def deney(cfg):
    """Oyuncak deney: tohuma bağlı sahte doğruluk üretir (gerçek eğitimin yerine geçer)."""
    tohum_sabitle(cfg.tohum)
    return 91.2 + 0.4 * np.random.randn()


if __name__ == "__main__":
    # 1) Aynı tohum aynı sayıyı verir
    tohum_sabitle(0); a = (random.random(), float(np.random.rand()))
    tohum_sabitle(0); b = (random.random(), float(np.random.rand()))
    print("aynı tohum aynı sayı mı:", a == b)

    # 2) Kayan noktada toplama sırası sonucu değiştirir
    x = [np.float32(1e8), np.float32(1.0), np.float32(-1e8)]
    print("(1e8 + 1) + (-1e8) =", float((x[0] + x[1]) + x[2]), "| (1e8 + (-1e8)) + 1 =", float((x[0] + x[2]) + x[1]))

    # 2b) Aynı 1 milyon sayı, iki farklı sırayla ardışık toplanır (cumsum sırayla toplar)
    x = np.random.default_rng(0).normal(size=1_000_000).astype(np.float32)
    ileri = np.cumsum(x, dtype=np.float32)[-1]
    geri = np.cumsum(x[::-1], dtype=np.float32)[-1]
    print("ileri sıra:", float(ileri), "| geri sıra:", float(geri), "| float64 (referans):", float(x.astype(np.float64).sum()))

    # 3) Çalışma klasörü ve kayıt (geçici klasörde)
    with tempfile.TemporaryDirectory() as kok:
        cfg = komut_satiri([])                       # test için boş komut satırı
        yol = calisma_klasoru(kok, cfg)
        metrik_yaz(yol, 1, kayip=0.9, dogruluk=71.0)
        print("kaydedilen dosyalar:", sorted(os.listdir(yol)))

    # 4) Birden çok tohumla ortalama ve standart sapma
    sonuclar = np.array([deney(Yapilandirma(tohum=s)) for s in range(5)])
    ort, sd = sonuclar.mean(), sonuclar.std(ddof=1)  # ddof=1: örneklem standart sapması (n-1)
    print("tohum sonuçları:", np.round(sonuclar, 2))
    print(f"rapor: {ort:.2f} ± {sd:.2f} (n=5 tohum, ± standart sapma); standart hata = {sd / np.sqrt(5):.2f}")
```

Bu kodun bu makinedeki çıktısı. "Tohum sonuçları" oyuncak `deney` fonksiyonundan gelir (gerçek eğitim değildir; tohuma bağlı sahte doğruluk üretir).

```
aynı tohum aynı sayı mı: True
(1e8 + 1) + (-1e8) = 0.0 | (1e8 + (-1e8)) + 1 = 1.0
ileri sıra: 998.5642700195312 | geri sıra: 998.5414428710938 | float64 (referans): 998.5706627697155
kaydedilen dosyalar: ['config.json', 'metrikler.jsonl', 'ortam.json']
tohum sonuçları: [91.91 91.85 91.03 91.92 91.22]
rapor: 91.58 ± 0.42 (n=5 tohum, ± standart sapma); standart hata = 0.19
```

Çıktıyı oku: aynı tohum aynı sayıları verir; toplama sırası 0 ya da 1 verir; 1 milyon float32 sayının iki sırayla toplamı kesin float64 değerinden ve birbirinden farklıdır; klasörde üç dosya oluşur; 5 tohumun özeti ortalama ± sapma biçiminde yazılır.

Şimdi PyTorch'a özgü iki parça: `DataLoader` için `seed_worker` ve `generator`, ve deterministik mod.

```
# Ders 30 (PyTorch): DataLoader işçi tohumu, üreteç ve deterministik mod
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


def seed_worker(worker_id):
    # Her işçinin torch tohumu, ana üretecin base_seed'i + worker_id'dir; NumPy ve random'a elle aktar
    tohum = torch.initial_seed() % 2 ** 32       # NumPy tohumu 32 bite sığmalı
    np.random.seed(tohum)
    random.seed(tohum)


def yukleyici_olustur(veri, tohum, batch=16, isci=2):
    g = torch.Generator()                         # karıştırma ve base_seed için ayrı üreteç
    g.manual_seed(tohum)
    return DataLoader(veri, batch_size=batch, shuffle=True, num_workers=isci,
                      worker_init_fn=seed_worker, generator=g)   # Windows'ta isci>0 için if __name__ == "__main__" gerekir


if __name__ == "__main__":
    veri = TensorDataset(torch.arange(64).float().unsqueeze(1))
    a = [b[0].flatten().tolist() for b in yukleyici_olustur(veri, tohum=0)]   # birinci koşu
    b = [b[0].flatten().tolist() for b in yukleyici_olustur(veri, tohum=0)]   # aynı tohumla ikinci koşu
    print("aynı tohum, aynı sıra mı:", a == b)

    # Deterministik mod: deterministiği olmayan işlem varsa uyarı ver (warn_only=True) ya da hata ver (False)
    torch.use_deterministic_algorithms(True, warn_only=True)
    print("deterministik mod açık mı:", torch.are_deterministic_algorithms_enabled())
```

Bu kodun CPU'daki çıktısı (PyTorch 2.15, yalnız CPU, Windows; `num_workers=2` ile `spawn`):

```
aynı tohum, aynı sıra mı: True
deterministik mod açık mı: True
```

İki kod bloğu da CPU'da ve GPU ortamında (RTX 5070 Ti, PyTorch 2.15, CUDA 13.2, Windows) çalıştırıldı; çıktılar aynı. GPU'ya özgü kısımlar (CUBLAS değişkeni, CUDA üreteçleri, cuDNN bayrakları, deterministik mod) bölüm 2 ve 3'teki "Ölçüm" notlarında anlatıldı. Ayrıca `tohum_sabitle(0, True)` GPU ortamında CUDA başlamadan önce çağrıldı ve `CUBLAS_WORKSPACE_CONFIG=:16:8` ile deterministik mod kuruldu; torch dalı çalıştı (`cudnn.deterministic=True`, `benchmark=False`, deterministik mod açık); iki işçili `DataLoader` iki koşuda aynı NumPy ve `random` değerlerini üretti. `torch.manual_seed`, `torch.use_deterministic_algorithms(True, warn_only=True)`, `cudnn` bayrakları ve `DataLoader(worker_init_fn=..., generator=...)` docs.pytorch.org "Reproducibility" notu ve API belgeleriyle karşılaştırıldı. `CUBLAS_WORKSPACE_CONFIG` için `:16:8` ve `:4096:2` değerleri `torch.nn.RNN` belgesindeki uyarıdan alındı; kendi CUDA sürümün için güncel PyTorch ve NVIDIA belgesine bak.

### Sık yapılan hatalar

**Hata 1: Tohumu çok geç sabitlemek.** Belirti: aynı tohum, farklı sonuç. Neden: model ve DataLoader tohumdan önce oluşturulmuş. Düzeltme: `tohum_sabitle` programın en başında.

**Hata 2: Yalnız torch.manual\_seed.** Belirti: NumPy tabanlı artırma ve işçiler tekrarlanmıyor. Düzeltme: `random`, NumPy, işçi tohumu ve `generator`.

**Hata 3: Deterministik modun garanti sandığı yer.** Belirti: farklı makinede ya da sürümde farklı sonuç. Neden: belge, sürümler ve platformlar arasında tam tekrar vaat etmez. Düzeltme: sürümleri kaydet; çok tohumla raporla.

**Hata 4: Tek tohumla sonuç bildirmek.** Belirti: "iyileşme" tekrarlanamıyor. Düzeltme: en az 3 ila 5 tohum; ortalama ± sd, *n* ile.

**Hata 5: ± ne demek yazmamak.** Belirti: okuyucu sd mi SE mi bilmiyor. Düzeltme: "± standart sapma, n=5" yaz.

**Hata 6: Ayarı test kümesinde yapmak.** Belirti: raporlanan sonuç iyimser. Düzeltme: ayar doğrulamada; test bir kez.

**Hata 7: Temel çizgiyi ayarlamamak.** Belirti: yöntem "çok iyi" görünüyor. Düzeltme: temel çizgiye aynı sayıda deneme ver.

**Hata 8: Commit ve ortam kaydı yok.** Belirti: altı ay sonra sonucu üretemiyorsun. Düzeltme: `config.json` ve `ortam.json` her koşuda; "kirli" bayrağını işaretle.

**Hata 9: Birleşik etkiyi atlamak.** Belirti: ablation'da her bileşen "az önemli" görünüyor ama hepsi birlikte çok önemli. Düzeltme: birleşik çıkarma satırları.

### Kendini sına

Beş soru. Cevap anahtarı ve açıklamalar yazının sonundaki Cevaplar bölümünde.

**Soru 1.** Aynı tohum, aynı kod ve aynı GPU ile iki koşu küçük farklarla ayrılıyor. Hangisi en olası açıklamadır?

a) Tohum yalnız bir kez etki eder; ikinci koşuda otomatik silinir

b) GPU'lar her çalıştırmada rastgele ağırlık seçer

c) PyTorch tohumu CUDA üreteçlerine hiçbir zaman uygulamaz

d) Bazı CUDA işlemlerinde toplama sırası değişir ve kayan nokta toplaması birleşmeli değildir

**Soru 2.** A yöntemi 91,2 ± 0,35 (n=5), B yöntemi 91,5 ± 0,32 (n=5, ± standart sapma). Ne söylersin?

a) Fark tohumlar arası yayılım kadar; B'nin daha iyi olduğu bu veriyle kanıtlanmadı

b) B kesin olarak daha iyi; ortalaması daha yüksek

c) A kesin olarak daha iyi; standart sapması daha büyük

d) Karşılaştırma imkânsız; ortalama ve sapma birlikte yorumlanamaz

**Soru 3.** DataLoader'a hem `worker_init_fn` hem `generator` vermenin amacı nedir?

a) İşçi sayısını otomatik ayarlamak ve belleği azaltmak

b) Veriyi GPU'ya daha hızlı taşımak

c) İşçi içindeki NumPy/random artırmalarını ve karıştırma sırasını tekrarlanabilir kılmak

d) Bütün işçilerin tam olarak aynı tohumu kullanmasını sağlamak

**Soru 4.** `torch.use_deterministic_algorithms(True)` açılınca ne beklersin?

a) Bütün işlemler daha hızlı çalışır; çünkü rastgelelik azalır

b) Bazı işlemler yavaşlar; deterministik karşılığı olmayan işlem hata verir (ya da `warn_only` ile uyarır)

c) Farklı PyTorch sürümlerinde ve platformlarda aynı bit düzeyinde sonuç garantisi

d) DataLoader işçileri otomatik tohumlanır ve karıştırma sabitlenir

**Soru 5.** Yöntem A için 50 öğrenme oranı denendi, yöntem B için 3. A, B'yi geçti. Bu karşılaştırma hakkında ne dersin?

a) Adil: A daha çok deneme yaptığı için daha iyi ayarlandı ve bu bir erdemdir

b) Adil: sonuç yalnızca ortalamaya bakılarak yorumlanır

c) Adil değil: yalnız B'nin tohum sayısı artırılırsa düzelir

d) Adil değil: ayar çabası eşit olmalı; fark yöntemden değil ayardan gelebilir

### Kendin yap

1. **Kaynağa bakmadan yaz:** `tohum_sabitle(s)`, `calisma_klasoru(kok, cfg)` ve `metrik_yaz` fonksiyonlarını yaz. Beklenen: aynı tohumla iki çağrı aynı sayıları verir; klasörde `config.json`, `ortam.json` ve `metrikler.jsonl` oluşur.
2. **Bozup ölç:** 1 milyon `float32` sayıyı rastgele 5 farklı sırada ardışık topla ve `float64` referansla farkı yaz. Farkın sırayla değiştiğini göster. Sonra oyuncak `deney` fonksiyonunu *n* = 3, 5, 10, 30 tohumla çalıştır; *s* ve SE'nin nasıl değiştiğini (SE küçülür, *s* yaklaşık sabit kalır) yaz.
3. **Medium yazısı:** başlık önerisi: "Aynı tohum, farklı sonuç: yeniden üretilebilir deney nasıl kurulur?". Üç şekil fikri: (a) rastgelelik kaynakları haritası; (b) toplama sırasının sonucu değiştirdiği örnek; (c) iki yöntemin çok tohumlu nokta dizisi ve ortalama ± sapma bantları.

## Cevaplar

### Konu 1: PyTorch tensörü ve autograd iç yapısı

#### Önce hatırla

**Soru 1.** Bir değişken ifadede birden çok yerde kullanılabilir (ör. *y* = *x*·*x*). Toplam türev, her yoldan gelen katkıların toplamıdır. `=` kullansan son yolun katkısı öncekini ezerdi. PyTorch aynı nedenle yaprakların `.grad`'ını toplar (bu derste `zero_grad` gereği buradan çıkar).

**Soru 2.** *y* = *f*(*x*), *J* = ∂*y*/∂*x*. VJP, *v*ᵀ*J* ya da *J*ᵀ*v* hesabıdır; *v* çıktı tarafından gelen gradyandır. Geri geçişte her düğüm yalnız bu çarpımı yapar. *J* tam kurulursa `n_(çıktı)×n_(girdi)` bellek ve işlem gerekir; elemanbazlı işlemlerde *J* köşegendir ve çarpım tek bir eleman çarpımına iner.

**Soru 3.** Ters mod, bütün girdilere göre gradyanı tek geri geçişle verir (maliyet ileri geçişin birkaç katı). İleri mod her girdi için ayrı geçiş ister. Kayıp tek bir sayı, parametre milyonlarca olduğundan ters mod seçilir.

#### Kendini sına

**Soru 1: b)** Doğru: (12, 4, 1). s\_j = n\_{j+1}···n\_k: s\_3 = 1, s\_2 = 4, s\_1 = 3·4 = 12. Birinci seçenek sütun öncelikli (Fortran) düzenin adımlarıdır; PyTorch varsayılanı değil. Üçüncü seçenek gerçek bir adım dizisi değil. Dördüncü şeklin sadece ters sırası.

**Soru 2: d)** Doğru: 6. t için shape (4, 3), stride (1, 4): adres = 0 + 2·1 + 1·4 = 6. Bu, x[1, 2] ile aynı elemandır (1·4 + 2·1 = 6). 9, x'in adımlarını t'ye uygulamak olurdu. 5 ve 11 formüle uymayan sayılardır.

**Soru 3: c)** Doğru: 12. d(x·x)/dx = 2x = 6; yaprakta .grad toplanır: 6 + 6 = 12. Birinci seçenek üzerine yazmayı varsayar (gerçekte eklenir). 9 ve 18 ilgisiz sayılardır.

**Soru 4: a)** Doğru: birinci. exp geri geçişte çıktısını saklar (d exp = exp); mul\_ çıktıyı yerinde değiştirir; sürüm 0 → 1; backward hata verir. İkincide mul yalnız sabit 2'yi, add hiçbir şey saklamaz; y'nin değeri geri geçişte gerekmez, hata yok. Üçüncüde graf yok. Dördüncüde no\_grad içinde yerinde işlem kayıt dışıdır; bilinçli güncelleme budur.

**Soru 5: b)** Doğru: 2 (x için gradyan, k için None). backward, forward'ın her girdisi için bir değer döndürmelidir; tensör olmayan girdi için None. 1 değer eksik olurdu ve hata verir. ctx dönüş değeri değil, ilk argümandır. Sıfır tensörü yerine None verilir; sıfır tensörü k'nın tensör olduğunu ima ederdi.

### Konu 2: nn.Module, DataLoader ve eğitim döngüsü

#### Önce hatırla

**Soru 1.** Yaprak tensörün `.grad`'ı her `backward()`'da *üstüne eklenir*. Gradyanlar birikir; güncelleme yanlış büyüklükte ve yanlış yönde olur. `zero_grad(set_to_none=True)` `.grad`'ı `None` yapar; bir sonraki `backward` yeniden atar.

**Soru 2.** Eğitimde batch ortalaması ve varyansıyla; aynı anda hareketli ortalamaları günceller. Çıkarımda (`eval()`) eğitimde biriken hareketli ortalama ve varyansı kullanır. Bu yüzden `model.eval()` unutulursa doğrulama sonuçları batch'e bağlı olur.

**Soru 3.** *η*ₜ = *η*ₘᵢₙ + (1/2)(*η*ₘₐₓ − *η*ₘᵢₙ)(1 + cos(*πt*/*T*)). Adım sayacı *t* bir birim ilerleyince oran değişir. Epoch başına ilerletiliyorsa epoch sonunda, adım başına ilerletiliyorsa her `optimizer.step()`'ten sonra.

#### Kendini sına

**Soru 1: c)** Doğru: 15. ⌊1000/64⌋ = 15; 15·64 = 960 örnek kullanılır, 40 örnek atılır. 16, drop\_last=False durumudur (son batch 40 örnekli). 14 formüle uymaz. Adım sayısı tam sayıdır.

**Soru 2: a)** Doğru: 2,2. Kayıp batch ortalamasıdır; epoch ortalaması için her ortalama örnek sayısıyla ağırlıklanır: 22/10 = 2,2. 2,67 basit ortalamadır; küçük son batch'e fazla ağırlık verir. Ortanca ve "en büyük iki" ölçütün tanımıyla ilgisizdir.

**Soru 3: d)** Doğru: son seçenek. eval() self.training bayrağını alt modüllere de yayarak False yapar; Dropout kapanır, BatchNorm hareketli istatistikleri kullanır. Gradyanı kapatan torch.no\_grad ya da inference\_mode'dur. Ağırlıkları dondurmak requires\_grad\_(False) işidir. Cihaz taşıma .to().

**Soru 4: b)** Doğru: 0,5. Güncelleme x̂ ← (1 − α)·x̂ + α·x\_batch = 0,9·0 + 0,1·5 = 0,5. Eniyileyici momentumunun aksine burada α yeni değerin ağırlığıdır. 5,0 α = 1 olurdu. 4,5 formülü yanlış terime uygular. 0,05 ortada olmayan bir ikinci çarpandır.

**Soru 5: c)** Doğru: spawn. Windows'ta yeni süreç ana modülü içe aktarır; korumasız eğitim kodu her işçide de başlar. İşçiler Windows'ta desteklenir (birinci seçenek yanlış). Koruma GPU belleğiyle ya da pin\_memory ile ilgili değil.

### Konu 3: Eğitim reçetesi ve hata ayıklama

#### Önce hatırla

**Soru 1.** Yaklaşık ln 10 ≈ 2,30. İlklendirme iyiyse çıkış hemen hemen düzgün dağılımdır: her sınıfa 1/10 verir. Kayıp −ln(1/10) = ln 10 olur.

**Soru 2.** Yalnız modu değiştiren katmanların davranışını: dropout eğitimde maske uygular, çıkarımda uygulamaz; BatchNorm eğitimde batch istatistiğini kullanır, çıkarımda hareketli ortalamaları kullanır. Ağırlıklar ve gradyan hesabı aynı kalır.

**Soru 3.** Test (ya da doğrulama) bilgisinin eğitime karışmasıdır. Belirti: doğrulama başarısı gerçekçi olmayacak kadar iyidir, ama gerçek veride model çöker.

#### Kendini sına

**Soru 1: c)** Beklenen ilk kayıp ln 100 ≈ 4,6. 87 bunun çok üstündedir: logitler büyük ve yanlış sınıfa güvenli. Çözüm son katmanın ölçeğini küçültmektir. Sızıntı kaybı ln *C*'nin altına iter, üstüne değil. Öğrenme oranı henüz hiç adım atılmamış ilk kaybı etkilemez.

**Soru 2: a)** Küçük bir batch'i ezberlemek en kolay görevdir. Ezberleyemeyen hat bozuktur: kayıp, etiket, eniyileyici ya da öğrenme oranı. Düzenlileştirme ezberi zorlaştırır, kolaylaştırmaz. Veri artırma testte zaten kapalı olmalıdır; kapalı olması ezberi bozmaz.

**Soru 3: d)** Oran 10⁻⁶ ise güncelleme ağırlığın milyonda biridir; katman fiilen donmuştur. Patlama oranı büyütür, küçültmez. Oran sabit değildir; katmanlar arası 1000 kat fark bir uyarıdır.

**Soru 4: b)** İlk softmax çıkışı [0, 1] aralığındadır. İkinci softmax bu sayıları üs alınca en fazla *e* kat fark eder. Doğru sınıfın en yüksek olasılığı *e*/(*e* + 2) = 0,576 olur ve kayıp bundan aşağı inemez. Öğrenme oranı tabanı belirlemez. Üç sınıflı genel bir yakınsama değeri yoktur.

**Soru 5: c)** Eğitim kaybı düşükse hat çalışıyor; sorun genelleme açığıdır. Reçete: önce aşırı öğren, sonra düzenlileştir. Öğrenme oranını büyütmek açığı büyütür. Eğitim kümesini daraltmak aşırı öğrenmeyi artırır. Tek batch testi hattı sınar; burada hat sağlamdır.

### Konu 4: Karışık duyarlık (AMP)

#### Önce hatırla

**Soru 1.** *e*ᶻ büyük *z* için taşar. Hile, *z*'den en büyük değeri çıkarır: `ln Σ e^(z_i) = m + ln Σ e^(z_i−m)`. Sonuç matematiksel olarak aynıdır; üsler artık en çok *e*⁰ = 1 olur ve taşmaz.

**Soru 2.** Hayır. Norm eşiği *τ*'yu aşarsa gradyan *τ*/‖*g*‖ ile çarpılır: yalnız uzunluk kısalır, yön korunur.

**Soru 3.** float32: 4 bayt. float16: 2 bayt. Bellek = eleman sayısı × eleman başına bayt (storage'ın dtype'ı belirler).

#### Kendini sına

**Soru 1: b)** bfloat16'da üs 8 bit, mantis 7 bittir. Aralık float32 kadardır (en büyük ≈ 3,4×10³⁸); duyarlık float16'dan düşüktür (eps 7,8×10⁻³ karşısında 9,8×10⁻⁴). İşaret biti atılmaz. Taşma yine olabilir; yalnız eşik çok yüksektir.

**Soru 2: d)** İkili kayan noktada 2ᵏ ile çarpma üs alanına *k* eklemektir. Mantis bitleri değişmez; aralıkta kaldığı sürece yeni yuvarlama hatası oluşmaz. Taşmayı *S*'nin değeri belirler, kuvvet olması değil. Donanım her sayıyla çarpabilir. Adım sayısı ölçekten etkilenmez.

**Soru 3: a)** Kırpma eşiği gerçek gradyan biriminde anlamlıdır; bu yüzden önce *S*'ye bölünür (unscale\_), sonra kırpılır. Ölçekli gradyanı kırparsan neredeyse her adımda eşiği aşar ve etkin gradyanı çok küçültürsün (Bölüm 5'teki örnekte yaklaşık 52 000 kat). Gradyan henüz yokken unscale\_ çağırmak anlamsızdır. update() her zaman step()'ten sonra gelir.

**Soru 4: c)** scaler.step() inf/NaN görünce optimizer.step()'i çağırmaz; scaler.update() ölçeği backoff\_factor (0,5) ile küçültür. Böylece bir sonraki denemede taşma olasılığı azalır. Sonsuzları sıfırlayıp ilerlemek ağırlığı bozar. Kod durmaz; bu işleme tasarım gereği hazırdır.

**Soru 5: b)** Örnek: *w* = 1, güncelleme 10⁻⁴. float16'da 1 + 10⁻⁴ = 1; güncelleme yok olur. float32'de ağırlık güncellenir. Bellek ana neden değildir. autocast ağırlıkları işlem anında 16 bite çevirir; çevirme mümkündür ve matris çarpımı bu kopyalarla çalışır.

### Konu 5: Performans: profil çıkarma, bellek biçimi, torch.compile

#### Önce hatırla

**Soru 1.** Adım, bir eksende bir eleman ilerlemek için depolamada atlanan eleman sayısıdır. `transpose` aynı depolamayı paylaşır; yalnız şekil ve adım demetini yer değiştirir. Veri yerinde kalır; bu yüzden sonuç genellikle "contiguous" değildir.

**Soru 2.** `num_workers` veriyi ayrı süreçlerde hazırlar; eğitim ve veri okuma üst üste biner. `pin_memory=True` batch'i sabitlenmiş (page-locked) ana belleğe koyar; GPU'ya kopya hızlanır ve eşzamansız olabilir.

**Soru 3.** Küçük gradyanlar float16'nın alt sınırının (≈ 6×10⁻⁵ normal, 6×10⁻⁸ altnormal) altına düşüp sıfır olur. Kaybı *S* ile çarpmak gradyanları aralığa kaydırır; sonra float32'de *S*'ye bölünür.

#### Kendini sına

**Soru 1: c)** Python çekirdeği kuyruğa bırakıp hemen ilerler; GPU işi arkada sürer. Okumadan önce `torch.cuda.synchronize()` gerekir (ya da CUDA olayları). perf\_counter her yerde doğrudur; yanlış olan, neyi ölçtüğüdür. İlk çağrı genellikle daha yavaştır, hızlı değil.

**Soru 2: b)** Amdahl: 1/((1 − 0,5) + 0,5/2) = 1/0,75 = 1,33. Hızlanan parça yalnız toplamın yarısıdır. 2 kat olması için bütün adım hızlanmalıdır. Ortalama almak yanlış bir modeldir. compile veri hattını yavaşlatmaz; sadece ona dokunmaz.

**Soru 3: d)** benchmark, her yeni yapılandırma için algoritmaları dener ve sonucu önbelleğe koyar. Şekil sürekli değişirse deneme maliyeti tekrar tekrar ödenir. Bayrak deterministik olmayan seçimler yapabilir; belge bunu uyarır. Bayrak bellek değil hız ayarıdır.

**Soru 4: a)** Derleme ilk çağrıda yapılır. Sonraki çağrılar derlenmiş koddan çalışır. Başarısız derleme hata ya da graf kırılması üretir, sessiz bir yavaşlama değil. Bellek yetersizliği ayrı bir hata olarak görünür. Kısa denemelerde derleme yatırımı geri dönmeyebilir (başa baş sayısı).

**Soru 5: c)** Biçim uyumsuzsa çekirdekler girdiyi katmanlar arasında kopyalayarak dönüştürebilir. Bu makinedeki ölçümde (bu model, bfloat16) yalnız birini çevirmek de aynı hızı verdi; yani "kazanç silinir" kesin değildir. Yine de ikisini birlikte çevirmek açık ve güvenlidir. Aynı ölçümde float32'de channels\_last yaklaşık 4 kat yavaştı: açmadan önce ölç. Mantıksal şekil (N,C,H,W) kalır; yalnız bellek sırası değişir. `view` ile (N,H,W,C)'ye çevirmek şekli değiştirir ve sonraki katmanlar yanlış eksende çalışır; doğru araç `.to(memory_format=...)`'tır.

### Konu 6: Çok GPU'lu eğitim: DDP

#### Önce hatırla

**Soru 1.** Örnekler bağımsız ve aynı dağılımdan seçildiği için mini-batch gradyanının beklenen değeri tam batch gradyanına eşittir. Varyans 1/*B* ile azalır.

**Soru 2.** Batch boyutu *k* kat artarsa öğrenme oranı da *k* kat artırılır. Büyük öğrenme oranıyla başlangıçta eğitim kararsız olabilir; doğrusal warmup oranı küçükten hedefe kademeli çıkarır.

**Soru 3.** Ortalama ve varyans batch'ten tahmin edilir; birkaç örnekle tahmin gürültülüdür. Eğitimde gürültülü istatistik, çıkarımda hareketli ortalamalarla uyuşmaz.

#### Kendini sına

**Soru 1: a)** Düz ortalamada her sürecin ağırlığı 1/2'dir; bir sürecin içindeki örnek ağırlığı 1/(2*n*ᵣ) olur. Rank 1'deki örnekler (1/4) rank 0'dakilerden (1/12) üç kat ağırlık alır. Doğrusu Σ(*n*ᵣ/*N*)*g*ᵣ. Gradyan, kayıp toplamına göre doğrusaldır; eşit parçalarda ortalama doğrudur.

**Soru 2: c)** Sampler'ın karıştırma sırası tohuma ve epoch numarasına bağlıdır. set\_epoch çağrılmazsa epoch sabit kalır ve sıra tekrarlanır (belge bunu açıkça söyler). Dolgu karıştırmadan bağımsızdır. Gradyan iletişimi sampler'dan bağımsızdır; kilitlenmez.

**Soru 3: b)** Küçük yerel batch'te ortalama ve varyans tahmini gürültülüdür. SyncBatchNorm istatistiği *Kb* örnekten hesaplar. Büyük yerel batch'te kazanç azdır ve her katmanda iletişim maliyeti vardır. Belgeye göre senkronizasyon yalnız eğitimdedir ve yalnız DDP ile çalışır.

**Soru 4: d)** *B*ₑₜₖᵢₙ = 32·8·4 = 1024. *η* = 0,1·1024/256 = 0,4. Yalnız GPU sayısıyla çarpmak biriktirmeyi unutmaktır. Bu bir başlangıç noktasıdır; warmup ile kullan ve gerekirse ayarla.

**Soru 5: b)** DataParallel tek süreçli ve çok iş parçacıklıdır; GIL, her iterasyonda model kopyalama ve girdi/çıktı dağıtımı yavaşlatır. DDP gradyanları all-reduce ile ortalar (iletişim vardır) ve kovalı yapı sayesinde geri geçişle örtüşür. DDP sayı türünü ya da batch'i kendiliğinden değiştirmez.

### Konu 7: Deney takibi ve yeniden üretilebilirlik

#### Önce hatırla

**Soru 1.** Model `state_dict`'i, eniyileyici durumu, çizelge durumu ve epoch numarası. Eniyileyici ve çizelge olmadan eğitime kaldığı yerden devam edilemez (ör. Adam momentleri kaybolur).

**Soru 2.** Karıştırma sırası tohuma ve epoch numarasına bağlıdır. Çağrılmazsa her epoch aynı sırayla gelir.

**Soru 3.** cuDNN her yeni girdi yapılandırması için algoritmaları dener ve en hızlısını seçer. Seçim zamanlamaya bağlıdır ve koşudan koşuya değişebilir; farklı algoritma farklı sayısal sonuç verebilir. PyTorch ayar rehberi bu otomatik seçimin deterministik olmayabileceğini belirtir.

#### Kendini sına

**Soru 1: d)** Atomik toplama gibi işlemlerde iş parçacıklarının sırası çalıştırmadan çalıştırmaya değişebilir; kayan noktalı toplama birleşmeli olmadığı için son bitler farklı çıkar. Deterministik mod bu işlemlerin deterministik karşılıklarını seçer. `manual_seed` CPU ve CUDA üreteçlerini tohumlar; tohum silinmez; ağırlık seçimi tohumla kurulur.

**Soru 2: a)** Ortalama farkı 0,3; standart sapmalar 0,3 düzeyinde. Bu örtüşme, farkın tohum gürültüsü olabileceğini gösterir. Daha çok tohum ya da eşleştirilmiş karşılaştırma gerekir. Standart sapma büyüklüğü hangi yöntemin iyi olduğunu söylemez. Ortalama ve sapma birlikte yorumlanır; imkânsız değildir.

**Soru 3: c)** generator, karıştırma sırasını ve işçilere dağıtılan base\_seed'i sabitler. worker\_init\_fn, işçi içinde NumPy ve random gibi kütüphanelere tohum verir. Amaç tekrar edilebilirliktir; hız ya da bellek ayarı değildir. İşçilerin *farklı* tohum alması istenir (aynı olması aynı artırmaları üretir).

**Soru 4: b)** Belgeye göre deterministik işlemler genellikle daha yavaştır ve karşılığı olmayan işlem RuntimeError fırlatır. Sürümler ve platformlar arasında tekrar garanti edilmez. DataLoader için ayrıca worker\_init\_fn ve generator gerekir.

**Soru 5: d)** Karşılaştırmada bütçe ve ayar çabası eşit olmalıdır. A'nın 50 denemesi B'nin 3 denemesinden daha iyi bir öğrenme oranı bulmuş olabilir; fark yöntemden değil ayardan gelir. Tohum sayısını artırmak ayar eşitsizliğini gidermez.

## Ders özeti

- Tensör, depo üzerine bir bakıştır: şekil, adım ve ofset. Transpoze ve dilimleme veriyi kopyalamaz; adres = *o* + Σ *i*ⱼ*s*ⱼ. Autograd her ileri geçişte graf kurar; gradyanlar yapraklarda birikir ve yerinde işlem sürüm sayacını artırır.
- nn.Module yalnız parametre, buffer ve alt modül olarak kaydedilenleri tanır. DataLoader indeksleri karıştırır; epoch kaybı batch boyutlarıyla ağırlıklı ortalanır (4, 4, 2 boyutlarında 2,2). Kontrol noktası model, eniyileyici, çizelge ve epoch'u saklar.
- Eğitim sessizce bozulur; her belirtiyi bir sayıya bağla. *C* sınıflı problemde başlangıç kaybı ln *C* olmalıdır (*C* = 5 için 1,6094). Önce tek batch'i ezberlet, sonra düzenlileştir, en son ayarla.
- float16'da en büyük sayı 65504'tür; 1 + 10⁻⁴ yine 1 kalır. Kayıp ölçekleme küçük gradyanı aralığa taşır, ana ağırlıklar float32 kalır. bfloat16'nın üs alanı float32 ile aynıdır, bu yüzden ölçekleme gerekmez.
- Önce ölç, sonra hızlandır: Amdahl'a göre en büyük pay en çok kazandırır. Ölçümde ısınma, tekrar ve sapma kullan. torch.compile derleme süresini ister; 300 adımlık deneme değmez, 100 000 adımlık eğitim değer.
- DDP'de her GPU modelin tam kopyasını tutar ve gradyanlar ortalanır; sonuç tek büyük batch ile aynıdır. Etkin batch *B* = *b*·*K*·*a* olur (32·4·2 = 256); doğrusal ölçekleme ile *η* = 0,4 başlangıç noktası verir.
- Yeniden üretilebilirlik için bütün rastgelelik kaynaklarını sabitle ve yapılandırmayı kaydet. Tek koşu bir örnektir; çok tohumla ortalama ± standart sapma raporla (91,2 ± 0,35, *n* = 5). Karşılaştırmada bütçe ve ayar çabası eşit olmalıdır.

## Gezinme

- Önceki ders: Derin Öğrenme 3.5 — Genelleme (yakında)
- Sonraki ders: yok
- Aşama dizini: [Derin Öğrenme 3 — Derin öğrenme çekirdeği: dizin](https://rose-omer.github.io/ml-yol-haritasi/asama-3/index.html)
- Kod (depo): [https://github.com/rose-omer/ml-yol-haritasi](https://github.com/rose-omer/ml-yol-haritasi)

## Kaynaklar

Kaynak 1: [PyTorch internals (ezyang)](http://blog.ezyang.com/2019/05/pytorch-internals/) — Konu 1: tensör, depo, adım, dispatch bölümleri ve kısa bir autograd bölümü (sürüm sayacını anlatmaz); bu dersin 1. ve 6. bölümü. Konu 5: tensör, adım ve bellek düzeni arka planı.

Kaynak 2: [CMU 10-414/714 Deep Learning Systems](https://dlsyscourse.org/) — Konu 1: otomatik türev ve hesap grafı dersleri (tensör düzeni ve autograd tasarımı).

Kaynak 3: [micrograd (Karpathy)](https://github.com/karpathy/micrograd) — Konu 1: Ders 3.2'nin motoruyla karşılaştır: aynı fikir, skaler düzeyde.

Kaynak 4: [Dive into Deep Learning](https://d2l.ai/) — Konu 2: PyTorch sürümünde 5. bölüm "Computation" (adres yolu `chapter_builders-guide`; eski adı "Builders' Guide"): katmanlar ve modüller, parametre yönetimi, dosya okuma ve yazma; ve her bölümdeki eğitim döngüleri.

Kaynak 5: [Neural Networks: Zero to Hero (Karpathy)](https://karpathy.ai/zero-to-hero.html) — Konu 2: makemore videolarındaki eğitim döngüsü ve BatchNorm bölümü; döngünün elle yazılmış hâli. Konu 3: ilklendirme ve izleme dersleri.

Kaynak 6: [A Recipe for Training Neural Networks (Karpathy)](http://karpathy.github.io/2019/04/25/recipe/) — Konu 3: tamamı; ders bu sırayı izler. Konu 7: tohumu sabitleme ve basit başlangıç.

Kaynak 7: [Deep Learning Tuning Playbook](https://github.com/google-research/tuning_playbook) — Konu 3: deney yürütme ve ayar bölümleri. Konu 4: eğitim kararlılığı notları. Konu 7: deney yürütme, ayar çabası ve karşılaştırma.

Kaynak 8: [PyTorch belgesi: torch.amp](https://docs.pytorch.org/docs/2.15/amp.html) — Konu 4: autocast ve GradScaler, işlem listeleri.

Kaynak 9: [PyTorch belgesi: Automatic Mixed Precision examples](https://docs.pytorch.org/docs/2.15/notes/amp_examples.html) — Konu 4: kırpma ve biriktirme örnekleri.

Kaynak 10: [Introduction to torch.compile](https://docs.pytorch.org/tutorials/intermediate/torch_compile_tutorial.html) — Konu 5: tamamı; graf kırılması ve zaman ölçümü bölümleri.

Kaynak 11: [torch.compile API belgesi](https://docs.pytorch.org/docs/2.15/generated/torch.compile.html) — Konu 5: `mode`, `dynamic`, `fullgraph` parametreleri.

Kaynak 12: [Performance Tuning Guide](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html) — Konu 5: cudnn.benchmark, channels\_last, pin\_memory, zero\_grad.

Kaynak 13: [Profiler tarifi](https://docs.pytorch.org/tutorials/recipes/recipes/profiler_recipe.html) — Konu 5: `torch.profiler` kullanımı.

Kaynak 14: [Getting Started with Distributed Data Parallel](https://docs.pytorch.org/tutorials/intermediate/ddp_tutorial.html) — Konu 6: tamamı; kurulum, kontrol noktası ve torchrun bölümleri.

Kaynak 15: [DistributedDataParallel belgesi](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html) — Konu 6: kova, `no_sync`, `find_unused_parameters`.

Kaynak 16: [torchrun belgesi](https://docs.pytorch.org/docs/2.15/elastic/run.html) — Konu 6: ortam değişkenleri ve kullanım.

Kaynak 17: [torch.utils.data belgesi](https://docs.pytorch.org/docs/2.15/data.html) — Konu 6: `DistributedSampler` ve `set_epoch`. Konu 7: işçi tohumlama, `generator`.

Kaynak 18: [SyncBatchNorm belgesi](https://docs.pytorch.org/docs/2.15/generated/torch.nn.SyncBatchNorm.html) — Konu 6: dönüşüm ve kısıtlar.

Kaynak 19: [PyTorch notu: Reproducibility](https://docs.pytorch.org/docs/2.15/notes/randomness.html) — Konu 7: tohumlar, deterministik algoritmalar, DataLoader.

Kaynak 20: [torch.use\_deterministic\_algorithms](https://docs.pytorch.org/docs/2.15/generated/torch.use_deterministic_algorithms.html) — Konu 7: `warn_only`, bedel.

Takıldığın adımı yorumlara yaz; ders numarasını ve adımı belirt.
